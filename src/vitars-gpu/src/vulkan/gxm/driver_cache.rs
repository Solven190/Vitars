//! The driver pipeline cache, persisted across runs.
//!
//! Every pipeline this renderer creates goes through one
//! `VkPipelineCache`, so the driver keeps the compiled form
//! of each guest program it has seen. That cache used to die
//! with the renderer: every launch recompiled every pipeline
//! a title touched, which is the long pre-game stall a
//! mature emulator does not have. With a cache directory the
//! cache data is loaded as initial data at creation and
//! written back as pipelines accumulate and again at drop,
//! so a later launch hands the driver its own compiled work.
//!
//! The file is the driver's own bytes, uninterpreted except
//! for the header the Vulkan specification defines: a file
//! whose header does not name this exact device (vendor,
//! device and pipeline-cache UUID) is rejected whole and
//! never reaches the driver, because incompatible initial
//! data is only required to be ignored, and a driver that
//! instead misreads it would take the title down. Writes
//! are atomic (temporary file, fsync, rename), so a kill
//! mid-save leaves the previous cache, never a torn one.
//! Every failure here costs compile time only: the renderer
//! runs on an empty or null cache exactly as before.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ash::vk;

use super::*;

/// File name inside the cache directory.
const CACHE_FILE: &str = "vitars-pipeline-cache.bin";
/// Largest cache file loaded or written. A title's compiled
/// pipelines are megabytes; past this the file is not ours
/// to trust or to keep growing in the user's cache.
const CACHE_CAP_BYTES: u64 = 64 * 1024 * 1024;
/// New pipelines that earn a mid-run save on their own: a
/// loading screen compiling a burst persists it without
/// waiting for the timer or a clean drop.
const SAVE_AFTER_PIPELINES: u64 = 32;
/// Longest a smaller dirty count waits for its save. The
/// save itself is a driver copy plus a file write on a
/// writer thread, so this bounds both to rare events.
const SAVE_AFTER: Duration = Duration::from_secs(10);
/// `VkPipelineCacheHeaderVersionOne` size in bytes.
const HEADER_BYTES: usize = 32;

/// The device a cache file must name: vendor, device and
/// pipeline-cache UUID from the physical device properties.
pub(super) type CacheIdentity = (u32, u32, [u8; vk::UUID_SIZE]);

/// Persistence state for one renderer's driver cache.
pub(super) struct DriverCacheStore {
    path: PathBuf,
    identity: CacheIdentity,
    /// Bytes handed to the driver as initial data; zero on
    /// a cold, rejected or unreadable file.
    loaded_bytes: usize,
    /// `pipelines_created` at the last save, so only work
    /// compiled since then earns the next one.
    saved_pipelines: u64,
    last_save: Instant,
    /// The mid-run writer, joined before the next save and
    /// at drop so writes never race each other.
    writer: Option<std::thread::JoinHandle<()>>,
}

/// Create the renderer's driver pipeline cache, loading the
/// persisted data in `cache_dir` where one is given and the
/// knob allows it. A failed creation with initial data
/// retries empty; a failed empty creation keeps the null
/// cache pipelines were created with before persistence.
pub(super) fn create_driver_cache(
    device: &Device,
    cache_dir: Option<&Path>,
) -> (vk::PipelineCache, Option<DriverCacheStore>) {
    let mut store = cache_dir.and_then(|dir| {
        if !vitars_platform::knobs::flag_or("VITARS_PIPELINE_CACHE", true) {
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache persistence off (VITARS_PIPELINE_CACHE=0)"
            );
            return None;
        }
        Some(DriverCacheStore {
            path: dir.join(CACHE_FILE),
            identity: device.pipeline_cache_identity(),
            loaded_bytes: 0,
            saved_pipelines: 0,
            last_save: Instant::now(),
            writer: None,
        })
    });
    let initial = store.as_mut().and_then(|store| {
        let data = load(&store.path, store.identity)?;
        store.loaded_bytes = data.len();
        Some(data)
    });
    let handle = device.handle();
    let create = |initial: Option<&[u8]>| {
        let mut info = vk::PipelineCacheCreateInfo::default();
        if let Some(data) = initial {
            info = info.initial_data(data);
        }
        // SAFETY: the create info and the initial data it
        // borrows outlive the call, and the device is the
        // one this renderer is created for.
        unsafe { handle.create_pipeline_cache(&info, None) }
    };
    let cache = match create(initial.as_deref()) {
        Ok(cache) => cache,
        Err(error) if initial.is_some() => {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache creation with {} loaded bytes failed ({error:?}); retrying empty",
                initial.as_ref().map_or(0, Vec::len)
            );
            if let Some(store) = &mut store {
                store.loaded_bytes = 0;
            }
            create(None).unwrap_or(vk::PipelineCache::null())
        }
        Err(_) => vk::PipelineCache::null(),
    };
    if cache == vk::PipelineCache::null() {
        // Nothing to persist through; do not keep a store
        // whose saves would name a null cache.
        store = None;
    }
    (cache, store)
}

/// Read and header-validate the persisted cache. `None` is
/// a cold start for every reason, each logged with the
/// values that decided it.
fn load(path: &Path, identity: CacheIdentity) -> Option<Vec<u8>> {
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache cold (no file at {})",
                path.display()
            );
            return None;
        }
        Err(error) => {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache unreadable at {} ({error}); starting cold",
                path.display()
            );
            return None;
        }
    };
    if metadata.len() > CACHE_CAP_BYTES {
        tracing::warn!(
            target: "vitars::gxm",
            "gxm vulkan: driver pipeline cache rejected: {} bytes at {} over the {} byte cap; starting cold",
            metadata.len(),
            path.display(),
            CACHE_CAP_BYTES
        );
        return None;
    }
    let data = match std::fs::read(path) {
        Ok(data) => data,
        Err(error) => {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache unreadable at {} ({error}); starting cold",
                path.display()
            );
            return None;
        }
    };
    match validate_header(&data, identity) {
        Ok(()) => {
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache loaded {} bytes from {}",
                data.len(),
                path.display()
            );
            Some(data)
        }
        Err(why) => {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache rejected: {why}; starting cold"
            );
            None
        }
    }
}

/// The header check: the file must be a version-one cache
/// header naming this device exactly. Anything else is
/// another device's, another driver's or a torn write's
/// bytes, and none of it reaches the driver.
fn validate_header(data: &[u8], identity: CacheIdentity) -> Result<(), String> {
    let (vendor_id, device_id, uuid) = identity;
    if data.len() < HEADER_BYTES {
        return Err(format!(
            "short file: {} bytes, the header alone needs {HEADER_BYTES}",
            data.len()
        ));
    }
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    let (header_size, header_version, file_vendor, file_device) =
        (word(0), word(4), word(8), word(12));
    if header_size as usize != HEADER_BYTES {
        return Err(format!(
            "header size {header_size}, expected {HEADER_BYTES}"
        ));
    }
    if header_version != vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32 {
        return Err(format!(
            "header version {header_version}, expected {}",
            vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        ));
    }
    if file_vendor != vendor_id {
        return Err(format!(
            "vendor {file_vendor:#x}, this device is {vendor_id:#x}"
        ));
    }
    if file_device != device_id {
        return Err(format!(
            "device {file_device:#x}, this device is {device_id:#x}"
        ));
    }
    if data[16..HEADER_BYTES] != uuid {
        return Err("pipeline cache UUID does not name this device".to_string());
    }
    Ok(())
}

/// Write `data` to `path` atomically: a temporary sibling
/// is written and fsynced, renamed over the cache, and the
/// directory fsynced, so a kill anywhere leaves either the
/// old cache or the new one whole.
fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let written = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return written;
    }
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

impl DriverCacheStore {
    /// Bytes loaded as initial data at creation.
    #[cfg(test)]
    pub(super) fn loaded_bytes(&self) -> usize {
        self.loaded_bytes
    }

    fn join_writer(&mut self) {
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }

    /// The driver's current cache bytes, header-checked
    /// before they are trusted to disk. `None` logs why.
    fn extract(
        &mut self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        pipelines_created: u64,
    ) -> Option<Vec<u8>> {
        // SAFETY: the cache was created on this device and
        // the caller holds the renderer's own thread, the
        // one that creates pipelines through it, so the
        // host access is externally synchronised.
        let data = match unsafe { device.get_pipeline_cache_data(cache) } {
            Ok(data) => data,
            Err(error) => {
                tracing::warn!(
                    target: "vitars::gxm",
                    "gxm vulkan: driver pipeline cache data read failed ({error:?}); not saving"
                );
                self.last_save = Instant::now();
                return None;
            }
        };
        if data.len() as u64 > CACHE_CAP_BYTES {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache is {} bytes, over the {} byte cap; not saving",
                data.len(),
                CACHE_CAP_BYTES
            );
            self.saved_pipelines = pipelines_created;
            self.last_save = Instant::now();
            return None;
        }
        if let Err(why) = validate_header(&data, self.identity) {
            tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache data failed its own header check ({why}); not saving"
            );
            self.saved_pipelines = pipelines_created;
            self.last_save = Instant::now();
            return None;
        }
        Some(data)
    }

    /// Mid-run save, due only where pipelines compiled since
    /// the last save earn it. The driver copy happens here,
    /// on the pipeline-creating thread; the file write goes
    /// to a writer thread so the frame never waits on disk.
    pub(super) fn save_if_due(
        &mut self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        pipelines_created: u64,
    ) {
        let dirty = pipelines_created.saturating_sub(self.saved_pipelines);
        if dirty == 0
            || (dirty < SAVE_AFTER_PIPELINES && self.last_save.elapsed() < SAVE_AFTER)
        {
            return;
        }
        let Some(data) = self.extract(device, cache, pipelines_created) else {
            return;
        };
        self.join_writer();
        let path = self.path.clone();
        let bytes = data.len();
        let spawned = std::thread::Builder::new()
            .name("vitars-pipeline-cache".to_string())
            .spawn(move || match write_atomic(&path, &data) {
                Ok(()) => tracing::info!(
                    target: "vitars::gxm",
                    "gxm vulkan: driver pipeline cache saved {bytes} bytes to {}",
                    path.display()
                ),
                Err(error) => tracing::warn!(
                    target: "vitars::gxm",
                    "gxm vulkan: driver pipeline cache save to {} failed ({error})",
                    path.display()
                ),
            });
        match spawned {
            Ok(writer) => {
                self.writer = Some(writer);
                self.saved_pipelines = pipelines_created;
            }
            // No writer thread: stay dirty, so the final
            // save at drop still writes this work.
            Err(error) => tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache writer could not start ({error}); saving at drop instead"
            ),
        }
        self.last_save = Instant::now();
    }

    /// Final save at drop, synchronous: the renderer and
    /// its cache go away right after, so the write must
    /// land before this returns. Nothing compiled and
    /// nothing loaded is nothing to write.
    pub(super) fn save_final(
        &mut self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        pipelines_created: u64,
    ) {
        self.join_writer();
        if pipelines_created == self.saved_pipelines {
            return;
        }
        let Some(data) = self.extract(device, cache, pipelines_created) else {
            return;
        };
        match write_atomic(&self.path, &data) {
            Ok(()) => tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache saved {} bytes to {}",
                data.len(),
                self.path.display()
            ),
            Err(error) => tracing::warn!(
                target: "vitars::gxm",
                "gxm vulkan: driver pipeline cache save to {} failed ({error})",
                self.path.display()
            ),
        }
        self.saved_pipelines = pipelines_created;
        self.last_save = Instant::now();
    }
}

impl GxmState {
    /// The mid-run persistence check, at a chain or scene
    /// begin where no submission is in flight and every
    /// pipeline compiled so far is in the driver cache.
    pub(super) fn save_driver_cache_if_due(&mut self) {
        if let Some(store) = &mut self.driver_cache {
            store.save_if_due(
                &self.device,
                self.pipeline_cache,
                self.pipelines_created,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(identity: CacheIdentity) -> Vec<u8> {
        let (vendor_id, device_id, uuid) = identity;
        let mut data = Vec::new();
        for word in [
            HEADER_BYTES as u32,
            vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32,
            vendor_id,
            device_id,
        ] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.extend_from_slice(&uuid);
        data.extend_from_slice(&[7; 64]);
        data
    }

    #[test]
    fn only_this_devices_header_validates() {
        let identity = (0x13b5, 0x7093, [3; vk::UUID_SIZE]);
        let good = header(identity);
        assert!(validate_header(&good, identity).is_ok());
        assert!(
            validate_header(&good[..10], identity)
                .unwrap_err()
                .contains("short file")
        );
        for (at, name) in [
            (0, "header size"),
            (4, "header version"),
            (8, "vendor"),
            (12, "device"),
            (16, "UUID"),
        ] {
            let mut bad = good.clone();
            bad[at] ^= 0xff;
            let why = validate_header(&bad, identity).unwrap_err();
            assert!(why.contains(name), "{why} should name {name}");
        }
    }

    #[test]
    fn atomic_write_replaces_whole_and_leaves_no_temporary() {
        let dir =
            std::env::temp_dir()
                .join(format!("vitars-driver-cache-write-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(CACHE_FILE);
        write_atomic(&path, b"first").expect("first write");
        write_atomic(&path, b"second whole").expect("second write");
        assert_eq!(std::fs::read(&path).expect("read back"), b"second whole");
        let names: Vec<_> = std::fs::read_dir(&dir)
            .expect("list dir")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(names.len(), 1, "only the cache file remains: {names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
