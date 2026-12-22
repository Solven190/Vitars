use super::*;

impl VitaState {
    /// Delete a file from the virtual filesystem, reporting whether it was there.
    /// Used by `sceAppUtilSaveDataDataRemove`, whose whole job is that the deletion is
    /// real: a title that removes a save slot and re-reads it must see it gone.
    pub fn remove_file(&mut self, path: &str) -> bool {
        let key = vfs_key(path);
        self.fs.originals.remove(&key);
        let gone = self.fs.files.remove(&key).is_some();
        // A DELETION is a change to the save, and it is the one that suffers most from
        // being missed: an unwritten write is progress the guest can make again, while an
        // unwritten delete leaves the old container on disk and the file the title just
        // removed comes back at the next reload. `sceAppUtilSaveDataDataRemove` is the
        // guest path here. Gated on the mount like every other site.
        if gone {
            self.fs.touch(&key);
        }
        gone
    }

    /// Total bytes the virtual filesystem holds under a mount (e.g. `savedata0:`),
    /// which is what a quota query has to report as USED.
    pub fn mount_used_bytes(&self, mount: &str) -> usize {
        let prefix = vfs_key(mount.trim_end_matches('/'));
        self.fs
            .files
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .map(|(_, v)| v.len())
            .sum()
    }

    /// A fresh index for the next `scePhotoExportFromData`, so successive exports land
    /// in distinct files instead of overwriting one another.
    pub fn next_photo_export_index(&mut self) -> u32 {
        let i = self.photo_exports;
        self.photo_exports += 1;
        i
    }

    /// Move the heap allocation cursor to `addr`. A multi-module linked title
    /// (see [`crate::link`]) fills far more than the default 1 MiB below the heap,
    /// so the host must set this above the whole image (`LinkedProgram::alloc_base`)
    /// before the run, or allocations would overwrite guest code.
    pub fn set_alloc_base(&mut self, addr: u32) {
        self.arena.set_cursor(addr);
        // The fallback SA bank is placed HERE, before a single guest instruction runs, and
        // never moves. That is what lets its address live in the host-mirror block: the
        // mirror's contract is that a slot cannot change while guest code is running, and a
        // pointer fixed before the run trivially satisfies it. Allocating it lazily at the
        // first `sceGxmSetUniformDataF` would put a host call inside that contract for no
        // gain. See [`Self::sa_bank`].
        self.ensure_sa_bank();
    }

    /// Place the fallback SA bank if it is not placed yet, and return it.
    ///
    /// Called from [`Self::set_alloc_base`], which every real host calls before the guest
    /// runs - so on a real run the bank is a constant from before frame zero, which is what
    /// the mirror slot's contract wants. The lazy arm is for a harness that stands a
    /// `VitaState` up without an arena base and then uses it (the conformance cube does);
    /// there the slot goes 0 -> address once, and a resume that read the stale 0 simply
    /// ran the handler, which is this same code.
    pub(super) fn ensure_sa_bank(&mut self) -> u32 {
        if self.sa_bank == 0 {
            self.sa_bank = self.galloc(SA_BANK_BYTES, 16);
        }
        self.sa_bank
    }

    /// Guest address of the fallback SA bank, or 0 if the arena could not place one.
    ///
    /// Read by [`crate::vita::mirror::snapshot`] into the slot the inlined
    /// `sceGxmSetUniformDataF` reads it from.
    pub fn sa_bank(&self) -> u32 {
        self.sa_bank
    }

    /// Clear the bank for a new scene: zero the prefix anything wrote and reset the
    /// high-water mark.
    ///
    /// Only the prefix, because that is all a reader can see and all a later write can
    /// leave a hole in - `set_uniforms` fills the gap between the old high-water mark and
    /// its own start by RELYING on this being zero, which is the same thing the `Vec`
    /// this replaced got from `resize(end, 0.0)`.
    pub(super) fn clear_sa_bank(&mut self, ctx: &mut GuestCtx) {
        let bank = self.sa_bank;
        if bank == 0 {
            return;
        }
        let len = ctx.read_u32(bank);
        for i in 0..len.min(MAX_DEFAULT_UNIFORM_REGS) {
            ctx.write_u32(bank + SA_BANK_DATA + i * 4, 0);
        }
        ctx.write_u32(bank, 0);
    }

    /// The floats the bank holds, up to its high-water mark - what a draw with no default
    /// uniform buffer bound reads as its SA bank.
    pub(super) fn sa_bank_floats(&self, ctx: &GuestCtx) -> Vec<f32> {
        let bank = self.sa_bank;
        if bank == 0 {
            return Vec::new();
        }
        let len = ctx.read_u32(bank).min(MAX_DEFAULT_UNIFORM_REGS) as usize;
        ctx.read_f32s(bank + SA_BANK_DATA, len)
    }

    /// The same bank as BYTES - see `record_draw`'s vertex bank read for why both forms
    /// exist and why neither is derived from the other.
    pub(super) fn sa_bank_bytes(&self, ctx: &GuestCtx) -> Arc<[u8]> {
        let bank = self.sa_bank;
        if bank == 0 {
            return crate::capture::no_bytes();
        }
        let len = ctx.read_u32(bank).min(MAX_DEFAULT_UNIFORM_REGS) as usize;
        self.sa_bank_snapshot(ctx, bank + SA_BANK_DATA, len * 4)
    }

    /// One draw's SA bank bytes at `addr`, identity-stable
    /// while the guest leaves them alone - see
    /// `TextureSnapshots::get_or_read_sa_bank`.
    ///
    /// NOT BEHIND THE RESOLVER, on the mem-window precedent:
    /// when the snapshot lock is held by the flip-time read,
    /// reading the bank straight out of guest memory costs
    /// less than the wait on the guest thread, and the bytes
    /// are the same either way - only the identity is fresh
    /// that draw.
    pub(super) fn sa_bank_snapshot(&self, ctx: &GuestCtx, addr: u32, len: usize) -> Arc<[u8]> {
        if len == 0 {
            return crate::capture::no_bytes();
        }
        let mut snaps = match self.texture_snapshots.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                crate::perf::note_hit(crate::perf::Phase::SnapsLockWait);
                return ctx.read_bytes_arc(addr, len);
            }
        };
        crate::perf::snaps_taken(crate::site!());
        for _ in 0..self
            .snaps_frames_pending
            .swap(0, std::sync::atomic::Ordering::AcqRel)
        {
            snaps.begin_frame();
        }
        snaps.get_or_read_sa_bank(ctx, addr, len)
    }

    // SceIoFilemgr virtual filesystem

    /// Put a whole file into the virtual filesystem at once. The guest can then
    /// `sceIoOpen`/`sceIoRead` it.
    ///
    /// Two callers, and the second is why this marks the save dirty. The first is the
    /// LOADER preloading a title's own read-only data before a run - `app0:`, which
    /// [`is_persisted_mount`] rejects, so `touch` is a no-op there. The second is a
    /// GUEST SAVE: `sceAppUtilSaveDataDataSave` writes a whole file per entry and lands
    /// here, and that is the API a title's autosave uses rather than
    /// `sceIoOpen`/`Write`/`Close`. Without the `touch` it wrote into the file table
    /// while [`VitaState::game_data_dirty`] stayed false, so the container was never
    /// written and the run's progress was gone at the next reload - the file was there,
    /// the whole time, and nothing asked for it to be saved.
    pub fn add_file(&mut self, path: &str, bytes: Vec<u8>) {
        self.add_file_with_mtime(path, bytes, None);
    }

    /// Put a whole file into the virtual filesystem at once, with a known
    /// modification time in unix microseconds (`None` = age unknown). The
    /// loader uses the plain form for a title's own files: their container
    /// carries no times, and stamping them with load time would make every
    /// shipped copy nearly equal and destroy the real ordering NEWER exists to
    /// compare. A re-add clears a mtime a backing recorded for the key: the
    /// bytes are new, the old age is stale.
    pub fn add_file_with_mtime(&mut self, path: &str, bytes: Vec<u8>, mtime_us: Option<i64>) {
        let key = vfs_key(path);
        self.fs
            .originals
            .insert(key.clone(), original_spelling(path));
        self.fs.files.insert(key.clone(), bytes);
        match mtime_us {
            Some(t) => {
                self.fs.mtimes.insert(key.clone(), t);
            }
            None => {
                self.fs.mtimes.remove(&key);
            }
        }
        self.fs.touch(&key);
        // An archive arrives as an ordinary file, so this is where a resident one is
        // mounted. `mount_archives` ignores a key it has already seen, so re-adding a file
        // does not re-parse it. See [`crate::psarc`].
        if key.ends_with(".psarc") {
            self.fs.mount_archives(&[key]);
        }
    }

    /// Serve the guest's read-only files from `backing` instead of loading them.
    ///
    /// A retail container is over a gigabyte, so a host with the title on disk
    /// installs a backing here rather than holding every asset in memory. Leaving
    /// this unset keeps every file resident, which is what an in-process host
    /// with a small fixture should do.
    ///
    /// Call before the guest runs. Anything already added with [`add_file`](Self::add_file)
    /// stays resident and wins over a backed key of the same name.
    pub fn set_file_backing(&mut self, backing: Box<dyn FileBacking>) {
        self.fs.set_backing(backing);
    }

    /// Install one add-on: its files, served by `backing` under their paths relative to the
    /// add-on's own root, appear at `addcont0:/<dir>/...`, and `sceAppUtilDrmOpen(dir)` then
    /// reports it entitled.
    ///
    /// `dir` is the add-on's directory name - the 16-character label at the end of its
    /// content id (`XX0000-ABCD12345_00-<dir>`), which is what a device names its folder
    /// under `ux0:addcont/<title id>/` and what a title lists `addcont0:` to find. Call
    /// before the guest runs, after the title's own backing.
    pub fn add_addcont(&mut self, dir: &str, backing: Box<dyn FileBacking>) {
        self.note_addcont(dir);
        self.fs.set_backing(Box::new(MountedBacking::new(
            &format!("addcont0:/{dir}"),
            backing,
        )));
    }

    /// Record the add-on `dir` as installed when its files are already served under
    /// `addcont0:/<dir>/` by a backing installed some other way (one storage reader
    /// serving a title and its add-ons together).
    pub fn note_addcont(&mut self, dir: &str) {
        if !self.has_addcont(dir) {
            self.addcont.push(dir.to_string());
        }
    }

    /// Whether the add-on `dir` is installed - case-insensitively, as the device's FAT is.
    pub fn has_addcont(&self, dir: &str) -> bool {
        self.addcont.iter().any(|d| d.eq_ignore_ascii_case(dir))
    }

    /// Read back a file's current bytes (a write target after the run, for tests).
    ///
    /// Resident files only, by design: this exists to inspect what a run WROTE, and a
    /// write always makes its file resident. A borrowed slice cannot be served from a
    /// backing without materialising the file, and doing that silently on an inspection
    /// call would hide the very residency this seam exists to avoid.
    pub fn file_bytes(&self, path: &str) -> Option<&[u8]> {
        self.fs.files.get(&vfs_key(path)).map(|v| v.as_slice())
    }

    /// sceIoOpen: returns a new fd or a negative errno.
    ///
    /// The guest path is resolved through the FIOS2 overlays first, as the
    /// kernel overlay layer does for an ordinary open: a title that
    /// registers an overlay and then opens the remapped path through
    /// SceIo (or a system service opening on its behalf, as the movie
    /// player does) reaches the overlay copy. A write access mode
    /// resolves with write intent, so a writable overlay creates in its
    /// `src` instead of the shadowed tree. Internal system paths do not
    /// come through here - they read the raw table (`read_file`,
    /// `list_dir`) - so trophy/LiveArea/save data under an overlaid
    /// prefix is never redirected.
    pub fn io_open(&mut self, path: &str, flags: u32) -> i32 {
        let intent = if flags & super::files::SCE_O_WRONLY != 0 {
            FiosResolveIntent::Write
        } else {
            FiosResolveIntent::Read
        };
        let resolved = self.fios_resolve_with_intent(path, 0, u8::MAX, intent);
        // An exclusive create promises the name did not exist. Write
        // resolution lands in a writable overlay's src, so without this
        // check a name only in the shadowed tree would be silently
        // shadowed instead of refused - the seen-name rule mkdir and
        // rename-onto already apply. When both resolves agree, the
        // table's own exclusive check decides.
        if flags & super::files::SCE_O_CREAT != 0 && flags & super::files::SCE_O_EXCL != 0 {
            let seen = self.fios_resolve(path, 0, u8::MAX);
            if seen != resolved && (self.fs.size_of(&seen).is_some() || self.io_is_dir(&seen)) {
                let err = super::files::SCE_ERROR_ERRNO_EEXIST;
                self.journal(|| format!("open {path:?} {flags:#x} -> {err}"));
                return err;
            }
        }
        self.io_open_resolved(&resolved, flags)
    }

    /// Open an already-resolved (or deliberately raw) path: the body of
    /// [`Self::io_open`] under the overlay resolution.
    fn io_open_resolved(&mut self, path: &str, flags: u32) -> i32 {
        // `tty0:` IS THE CONSOLE. A newer newlib does not ask the kernel for its standard
        // descriptors (`sceKernelGetStdout`), it OPENS them: `sceIoOpen("tty0:", O_RDONLY)` for
        // stdin and `O_WRONLY` twice for stdout and stderr. Refused as a missing file, a C
        // program's `printf` had no descriptor to write to and printed nothing, silently. A
        // write open is the captured console stream; a read open is stdin, which holds nothing.
        // Each open is its own descriptor, as on the console: a C library that keeps a table
        // of them reads a small reserved number as an empty slot.
        // SceLibc's openStdio opens `tty1:` (stdout) and `tty2:` (stderr)
        // beside `tty0:` (stdin); refusing them loses every assert and
        // malloc-corruption message the guest prints before aborting.
        if ["tty0:", "tty1:", "tty2:", "tty3:"]
            .iter()
            .any(|tty| path.trim_end_matches('/').eq_ignore_ascii_case(tty))
        {
            return self.fs.open_console(flags);
        }
        // A create or a truncate is a write even before any bytes arrive: the
        // file is new, or its contents are gone, so its age is now. Asked of
        // the table directly, not through `io_size`: that call journals a
        // "getstat" line, and an open is not a getstat.
        let key = vfs_key(path);
        let existed = self.fs.has(&key) || self.fs.is_dir(&key);
        let fd = self.fs.open(path, flags);
        if fd >= 0
            && (!existed
                || flags & super::files::SCE_O_TRUNC != 0
                    && flags & super::files::SCE_O_WRONLY != 0)
        {
            let now = self.guest_wall_us() as i64;
            self.fs.set_mtime(path, now);
        }
        tracing::trace!(target: "vitars::io", path, flags = format_args!("{flags:#x}"), fd, "open");
        io_journal::push(|| {
            format!(
                "f{} t{:#x} open {path:?} {flags:#x} -> {fd}",
                self.cur_frame, self.current
            )
        });
        fd
    }

    /// One [`io_journal`] line, prefixed with the frame and the calling thread - for the
    /// file-layer handlers outside this impl (the FIOS2 overlays).
    pub fn journal(&self, line: impl FnOnce() -> String) {
        io_journal::push(|| format!("f{} t{:#x} {}", self.cur_frame, self.current, line()));
    }

    /// The path behind `fd` for a journal line, or `?`.
    pub(super) fn journal_path(&self, fd: i32) -> String {
        self.fs
            .open
            .get(&fd)
            .map(|o| o.path.clone())
            .unwrap_or_else(|| "?".into())
    }

    /// sceIoRead: read up to `len` bytes; None on a bad/unreadable fd.
    pub fn io_read(&mut self, fd: i32, len: usize) -> Option<Vec<u8>> {
        let at = self.fs.open.get(&fd).map(|o| o.cursor as u64);
        let r = self.fs.read(fd, len);
        let path = self
            .fs
            .open
            .get(&fd)
            .map(|o| o.path.clone())
            .unwrap_or_default();
        tracing::trace!(target: "vitars::io", fd, len, path, got = r.as_ref().map(|d| d.len()).unwrap_or(0), "read");
        io_journal::push(|| {
            format!(
                "f{} t{:#x} read fd{fd} {path:?} @{} len {len} -> {}",
                self.cur_frame,
                self.current,
                at.map_or("?".into(), |a| a.to_string()),
                io_journal::result(&r)
            )
        });
        r
    }

    /// sceIoPread: positioned read at `offset` that leaves the cursor untouched.
    pub fn io_pread(&mut self, fd: i32, offset: u64, len: usize) -> Option<Vec<u8>> {
        let r = self.fs.pread(fd, offset, len);
        io_journal::push(|| {
            format!(
                "f{} t{:#x} pread fd{fd} {:?} @{offset} len {len} -> {}",
                self.cur_frame,
                self.current,
                self.journal_path(fd),
                io_journal::result(&r)
            )
        });
        // Traced like `read`, and with the first bytes, because THIS is the call a title's
        // own archive layer uses and it was the one read the log could not see. Two engines
        // making the identical pread and then taking different branches is a difference in
        // the BYTES, and nothing else in the engine could show that: the arguments match, the
        // call count matches, and the divergence appears several thousand calls later.
        if tracing::enabled!(target: "vitars::io", tracing::Level::TRACE) {
            let path = self
                .fs
                .open
                .get(&fd)
                .map(|o| o.path.clone())
                .unwrap_or_default();
            let head: Vec<String> = r
                .as_ref()
                .map(|d| d.iter().take(16).map(|b| format!("{b:02x}")).collect())
                .unwrap_or_default();
            tracing::trace!(
                target: "vitars::io",
                fd, offset, len, path,
                got = r.as_ref().map(|d| d.len()).unwrap_or(0),
                head = head.join(""),
                "pread"
            );
        }
        r
    }

    /// sceIoPwrite: positioned write at `offset` that leaves the cursor untouched.
    pub fn io_pwrite(&mut self, fd: i32, offset: u64, bytes: &[u8]) -> Option<usize> {
        let n = self.fs.pwrite(fd, offset, bytes)?;
        self.stamp_write(fd);
        Some(n)
    }

    /// Stamp the file behind `fd` with the guest wall clock: a write is what
    /// makes a file newer, and NEWER has to see it. The guest clock, never the
    /// host wall: host time would make two runs of the same guest differ.
    fn stamp_write(&mut self, fd: i32) {
        if let Some(path) = self.io_fd_path(fd) {
            let now = self.guest_wall_us() as i64;
            self.fs.set_mtime(&path, now);
        }
    }

    /// sceIoWrite: fd 1/2 go to the captured console; other fds to the vfs.
    /// Returns the byte count written (always the full length for the console).
    pub fn io_write(&mut self, fd: i32, bytes: &[u8]) -> Option<usize> {
        match fd {
            FD_STDOUT => {
                self.capture.stdout.extend_from_slice(bytes);
                Some(bytes.len())
            }
            FD_STDERR => {
                self.capture.stderr.extend_from_slice(bytes);
                Some(bytes.len())
            }
            // A `tty0:` descriptor is the console, captured like fd 1.
            _ if self.fs.open.get(&fd).is_some_and(|o| o.console) => {
                self.capture.stdout.extend_from_slice(bytes);
                Some(bytes.len())
            }
            _ => {
                let n = self.fs.write(fd, bytes)?;
                self.stamp_write(fd);
                Some(n)
            }
        }
    }

    /// sceIoLseek/sceIoLseek32: new absolute position or a negative errno.
    pub fn io_lseek(&mut self, fd: i32, offset: i64, whence: i32) -> i64 {
        let pos = self.fs.lseek(fd, offset, whence);
        io_journal::push(|| {
            format!(
                "f{} t{:#x} lseek fd{fd} {:?} {offset} whence {whence} -> {pos}",
                self.cur_frame,
                self.current,
                self.journal_path(fd)
            )
        });
        pos
    }

    /// sceIoClose: 0 or a negative errno.
    ///
    /// Egress ledger: if the descriptor being closed was a writable file under a
    /// persisted mount (`savedata0:`/`ux0:`), record a [`SaveWrite`](crate::capture::EgressKind::SaveWrite)
    /// with the path, final size, and an ASCII preview - the title-agnostic,
    /// human-readable "the game persisted state" signal a conformance check reads.
    /// Close is the natural commit point (the whole file is present by then).
    pub fn io_close(&mut self, fd: i32) -> i32 {
        if let Some(of) = self.fs.open.get(&fd)
            && of.writable
            && is_persisted_mount(&of.path)
        {
            let path = of.path.clone();
            if let Some(data) = self.fs.files.get(&path) {
                let ev = crate::capture::EgressEvent {
                    frame: self.cur_frame,
                    kind: crate::capture::EgressKind::SaveWrite {
                        path,
                        bytes: data.len(),
                        ascii: crate::capture::ascii_preview(data, 96),
                    },
                };
                self.capture.egress.push(ev);
            }
        }
        let path = self.journal_path(fd);
        let r = self.fs.close(fd);
        io_journal::push(|| {
            format!(
                "f{} t{:#x} close fd{fd} {path:?} -> {r}",
                self.cur_frame, self.current
            )
        });
        r
    }

    /// Record a [`SaveWrite`](crate::capture::EgressKind::SaveWrite) for a file the guest
    /// wrote WHOLE, rather than through `open`/`write`/`close`.
    ///
    /// `io_close` is the commit point for the descriptor path and cannot see this one:
    /// `sceAppUtilSaveDataDataSave` hands over a buffer per file and never opens anything,
    /// so a title whose autosave uses it wrote its progress with the ledger recording
    /// nothing - and the ledger is what a save check reads, so a conformance
    /// run for such a title could not show that it saved at all.
    ///
    /// Gated on the mount, like every other exportable-state site: a title rewriting one of
    /// its own shipped assets is not a save.
    pub fn record_save_write(&mut self, path: &str) {
        let key = vfs_key(path);
        if !is_persisted_mount(&key) {
            return;
        }
        let Some(data) = self.fs.files.get(&key) else {
            return;
        };
        let ev = crate::capture::EgressEvent {
            frame: self.cur_frame,
            kind: crate::capture::EgressKind::SaveWrite {
                path: key,
                bytes: data.len(),
                ascii: crate::capture::ascii_preview(data, 96),
            },
        };
        self.capture.egress.push(ev);
    }

    // the guest's own saved state

    /// Whether the guest has changed anything that would survive a restart, since the
    /// flag was last cleared. One bool over three stores, so a persistence layer can ask
    /// every frame and pay nothing on the frames where the answer is no.
    pub fn game_data_dirty(&self) -> bool {
        self.fs.dirty() || self.savedata.dirty() || self.trophies.dirty() || self.safe_memory_dirty
    }

    /// Copy `len` bytes of safe memory from `offset` (zeroes where the title never wrote).
    /// The caller has range-checked against [`SAFE_MEMORY_SIZE`].
    pub fn safe_memory_read(&self, offset: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        if let Some(src) = self.safe_memory.get(offset..offset + len) {
            out.copy_from_slice(src);
        }
        out
    }

    /// Write `bytes` into safe memory at `offset`, leaving the rest of it alone.
    pub fn safe_memory_write(&mut self, offset: usize, bytes: &[u8]) {
        if self.safe_memory.is_empty() {
            self.safe_memory = vec![0u8; SAFE_MEMORY_SIZE];
        }
        self.safe_memory[offset..offset + bytes.len()].copy_from_slice(bytes);
        self.safe_memory_dirty = true;
    }

    /// Clear the flag - call after the container has actually been written out, never
    /// before, or a flush that fails takes the record of the change with it.
    pub fn clear_game_data_dirty(&mut self) {
        self.fs.clear_dirty();
        self.savedata.clear_dirty();
        self.trophies.clear_dirty();
        self.safe_memory_dirty = false;
    }

    /// Everything this run has saved, as a portable container's worth of state.
    ///
    /// The installed title is NOT in here and cannot be: see
    /// [`FileTable::collect_game_data`] and [`is_persisted_mount`].
    pub fn game_data(&self) -> crate::gamedata::GameData {
        let mut data = self.fs.collect_game_data();
        data.slots = self.savedata.all();
        data.trophies = self.trophies.all_unlocked();
        data.safe_memory = self.safe_memory.clone();
        data
    }

    /// Put a previously exported container back, BEFORE the guest runs.
    ///
    /// Returns a one-line report of what landed. Applying this to a running guest would
    /// change files it may already hold descriptors on, so the caller is expected to do it
    /// at setup; nothing here enforces that, because there is no point at which this crate
    /// can tell.
    pub fn restore_game_data(&mut self, data: &crate::gamedata::GameData) -> String {
        let files = self.fs.restore_game_data(data);
        for (mount, id, param) in &data.slots {
            self.savedata.put(mount, *id, param.clone());
        }
        let trophies = self.trophies.restore_unlocked(&data.trophies);
        // A container from somewhere else may carry a different size; keep what fits.
        if !data.safe_memory.is_empty() {
            let n = data.safe_memory.len().min(SAFE_MEMORY_SIZE);
            self.safe_memory_write(0, &data.safe_memory[..n]);
        }
        // A restore is not a change TO be saved - what was just read in is already in the
        // container it came from - so the dirty flags the puts above set are cleared here.
        // Leaving them set would make the first tick of every run rewrite storage.
        self.clear_game_data_dirty();
        format!(
            "restored {files} file(s) ({} bytes), {} dir(s), {} slot(s), {trophies} trophy/ies",
            data.bytes(),
            data.dirs.len(),
            data.slots.len()
        )
    }

    // FIOS2 path overlays

    /// Register an overlay, returning its id, or `None` for an invalid record
    /// (see [`FiosOverlays`]).
    #[inline]
    pub fn fios_overlay_add(&mut self, overlay: FiosOverlay) -> Option<i32> {
        self.fios_overlays.add(overlay)
    }

    /// The overlay with this id, if it is still registered.
    #[inline]
    pub fn fios_overlay(&self, id: i32) -> Option<&FiosOverlay> {
        self.fios_overlays.get(id)
    }

    /// Replace a registered overlay's configuration, keeping its id.
    #[inline]
    pub fn fios_overlay_modify(
        &mut self,
        id: i32,
        new_value: FiosOverlay,
    ) -> Result<(), FiosOverlayModifyError> {
        self.fios_overlays.modify(id, new_value)
    }

    /// Unregister an overlay. Returns whether the id resolved.
    #[inline]
    pub fn fios_overlay_remove(&mut self, id: i32) -> bool {
        self.fios_overlays.remove(id)
    }

    /// The ids of every overlay whose `order` falls in `[min_order, max_order]`, in
    /// application order.
    pub fn fios_overlay_ids(&self, min_order: u8, max_order: u8) -> Vec<i32> {
        self.fios_overlays
            .in_orders(min_order, max_order)
            .map(|o| o.id)
            .collect()
    }

    /// Whether the calling thread has switched overlay resolution off for itself.
    #[inline]
    pub fn fios_overlay_disabled(&self) -> bool {
        self.fios_overlays.disabled_for(self.current)
    }

    /// Switch overlay resolution on or off for the calling thread. Returns the
    /// previous setting, which is what a caller saves to restore.
    #[inline]
    pub fn fios_overlay_set_disabled(&mut self, disabled: bool) -> bool {
        self.fios_overlays.set_disabled_for(self.current, disabled)
    }

    /// The lowest overlay order that applies for the calling thread: a
    /// thread that disabled application overlays keeps the privileged
    /// orders, so its supplied minimum is replaced with 0x80.
    fn effective_min_order(&self, min_order: u8) -> u8 {
        if self.fios_overlay_disabled() {
            0x80
        } else {
            min_order
        }
    }

    /// Resolve `path` through the registered overlays whose `order` is in
    /// `[min_order, max_order]` for a READ, returning the path the filesystem
    /// should actually see. See [`Self::fios_resolve_with_intent`].
    pub fn fios_resolve(&self, path: &str, min_order: u8, max_order: u8) -> String {
        self.fios_resolve_with_intent(path, min_order, max_order, FiosResolveIntent::Read)
    }

    /// Resolve `path` through the registered overlays whose `order` is in
    /// `[min_order, max_order]`, returning the path the filesystem should
    /// actually see.
    ///
    /// Each overlay whose `dst` is a path prefix of the current path can rewrite
    /// that prefix to its `src`. Matching is on the normalized spelling
    /// (backslashes folded, `..` resolved inside the mount), so a path cannot
    /// climb into or out of an overlay. What decides whether it rewrites is the
    /// overlay TYPE:
    ///
    /// - `OPAQUE` replaces unconditionally: `src` stands in for `dst` whether or
    ///   not anything is there, which is what makes it opaque - the original is
    ///   hidden.
    /// - `TRANSLUCENT` checks `src` first and falls back to `dst`, so the
    ///   rewrite only takes when the file is really present in the overlay.
    /// - `WRITABLE` reads like `TRANSLUCENT`, but a WRITE resolve always lands
    ///   in `src`: falling back to `dst` would write into the tree the overlay
    ///   exists to shadow, and the new file would never appear in `src`.
    /// - `NEWER` picks whichever copy has the later modification time, comparing
    ///   the EFFECTIVE mtime - the `sceIoChstat` override when one is set, else
    ///   the stored real mtime (host ingest or guest write). A tie, or a missing
    ///   mtime on either side, keeps `dst`: vitasdk's wording is "use the source
    ///   path when it is newer ...; otherwise use the destination path", so a
    ///   copy that is not strictly newer never wins. When only one copy exists,
    ///   that copy wins.
    ///
    /// Overlays compose: a rewritten path is fed to the next overlay in order, so
    /// a chain of them behaves as a stack.
    ///
    /// A thread that disabled application overlays skips orders
    /// 0x00..=0x7F only: privileged orders 0x80..=0xFF remain active,
    /// and the supplied `min_order` is replaced with 0x80.
    pub fn fios_resolve_with_intent(
        &self,
        path: &str,
        min_order: u8,
        max_order: u8,
        intent: FiosResolveIntent,
    ) -> String {
        let mut cur = normalize_overlay_path(path);
        let min_order = self.effective_min_order(min_order);
        for o in self.fios_overlays.in_orders(min_order, max_order) {
            let Some(rest) = strip_path_prefix(&cur, &o.dst) else {
                continue;
            };
            // A mount-root src (`ux0:/`) keeps its slash through
            // normalization; trimming it here keeps the candidate
            // single-slashed (`ux0:/file`, never `ux0://file`).
            let candidate = format!(
                "{}{rest}",
                normalize_overlay_path(&o.src).trim_end_matches('/')
            );
            // Raw table lookups: existence here is about the candidate
            // itself, and routing it back through overlay resolution
            // would re-walk overlays this walk is already composing.
            let exists = |p: &str| self.fs.size_of(p).is_some() || self.io_is_dir(p);
            cur = match o.kind {
                SCE_FIOS_OVERLAY_TYPE_OPAQUE => candidate,
                SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT => {
                    if exists(&candidate) { candidate } else { cur }
                }
                SCE_FIOS_OVERLAY_TYPE_WRITABLE => match intent {
                    FiosResolveIntent::Write => candidate,
                    FiosResolveIntent::Read => {
                        if exists(&candidate) { candidate } else { cur }
                    }
                },
                SCE_FIOS_OVERLAY_TYPE_NEWER => {
                    match (exists(&cur), exists(&candidate)) {
                        (true, true) => {
                            let dst_mtime = self.io_mtime_us(&cur);
                            let src_mtime = self.io_mtime_us(&candidate);
                            match (dst_mtime, src_mtime) {
                                (Some(dst), Some(src)) if src > dst => candidate,
                                _ => cur,
                            }
                        }
                        (false, true) => candidate,
                        _ => cur,
                    }
                }
                // Registration rejects undefined types, so this cannot be reached
                // through the guest surface; leave the path alone if it ever is.
                _ => cur,
            };
        }
        cur
    }

    /// The `sceIoChstat` mtime override recorded for `path` in unix microseconds,
    /// if one was set and its fields are a valid date. An invalid override is
    /// unknowable, not old: NEWER falls through to the stored real mtime.
    fn io_mtime_override_us(&self, path: &str) -> Option<i64> {
        let raw = self.io_stat_override(path)?.times[2]?;
        crate::vita::services::rtc::datetime_raw_to_unix_us(&raw)
    }

    /// The file's EFFECTIVE mtime in unix microseconds: the chstat override when
    /// one is set, else the stored real mtime (host ingest or guest write).
    /// `None` when neither exists - the age is unknown, and NEWER treats unknown
    /// as never-newer rather than old.
    pub(crate) fn io_mtime_us(&self, path: &str) -> Option<i64> {
        self.io_mtime_override_us(path)
            .or_else(|| self.fs.mtime_of(path))
    }

    /// int sceIoMkdir: create a directory (see [`FileTable::mkdir`]).
    ///
    /// The guest path resolves through the FIOS2 overlays with write
    /// intent, as a creating open does: a directory made under a
    /// writable overlay appears in its `src`, not in the shadowed tree.
    pub fn io_mkdir(&mut self, path: &str) -> i32 {
        let resolved = self.fios_resolve_with_intent(path, 0, u8::MAX, FiosResolveIntent::Write);
        // A directory the guest already sees at this name is EEXIST,
        // even when write resolution lands elsewhere (a writable
        // overlay whose src does not hold it yet).
        let seen = self.fios_resolve(path, 0, u8::MAX);
        if seen != resolved && (self.fs.size_of(&seen).is_some() || self.io_is_dir(&seen)) {
            return super::files::SCE_ERROR_ERRNO_EEXIST;
        }
        let ret = self.fs.mkdir(&resolved);
        if ret == 0 {
            let now = self.guest_wall_us() as i64;
            self.fs.set_mtime(&resolved, now);
        }
        ret
    }

    /// int sceIoRmdir: remove an empty directory (see [`FileTable::rmdir`]).
    ///
    /// Resolves for a read, so the directory removed is the copy the
    /// guest's stats and opens see; a write resolve would miss a
    /// directory that exists only in the shadowed tree.
    pub fn io_rmdir(&mut self, path: &str) -> i32 {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        self.fs.rmdir(&resolved)
    }

    /// int sceIoRemove: delete a file (see [`FileTable::remove`]).
    /// Read-resolved for the same reason as [`Self::io_rmdir`]: the
    /// copy deleted is the one the guest sees, and a shadowed copy
    /// underneath it resurfaces.
    pub fn io_remove(&mut self, path: &str) -> i32 {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        self.fs.remove(&resolved)
    }

    /// int sceIoRename: move a file or directory subtree (see [`FileTable::rename`]).
    ///
    /// The source resolves for a read (the copy the guest sees moves)
    /// and the destination for a write (the new name is created where
    /// a creating open would create it).
    pub fn io_rename(&mut self, old: &str, new: &str) -> i32 {
        // Renaming a path onto itself is a no-op, overlay or not:
        // resolving the two ends with different intents would otherwise
        // turn it into a move between trees.
        if vfs_key(old) == vfs_key(new) {
            return 0;
        }
        let old = self.fios_resolve(old, 0, u8::MAX);
        let new_resolved =
            self.fios_resolve_with_intent(new, 0, u8::MAX, FiosResolveIntent::Write);
        // As in mkdir: a destination the guest already sees is EEXIST,
        // even when write resolution lands in an empty src.
        let seen = self.fios_resolve(new, 0, u8::MAX);
        if seen != new_resolved && (self.fs.size_of(&seen).is_some() || self.io_is_dir(&seen)) {
            return super::files::SCE_ERROR_ERRNO_EEXIST;
        }
        self.fs.rename(&old, &new_resolved)
    }

    /// int sceIoChstat: apply the selected status fields to a path.
    ///
    /// Read-resolved, so the override is recorded on the copy a later
    /// `sceIoGetstat` stats and reads it back from. A directory that
    /// exists only through the overlay merge records its override on
    /// the resolved spelling, as enumeration reports it.
    pub fn io_chstat(&mut self, path: &str, over: FileStatOverride) -> i32 {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        if self.fs.size_of(&resolved).is_none()
            && !self.io_is_dir(&resolved)
            && let Some(virtual_dir) = self.io_virtual_dir(path)
        {
            return self.fs.chstat_virtual_dir(&virtual_dir, over);
        }
        self.fs.chstat(&resolved, over)
    }

    /// Chstat the directory a live directory descriptor names: the
    /// FIOS2 directory handle's form. The handle's path was resolved
    /// when it opened, and a purely virtual directory records its
    /// override on that path, as its stat already answers for it.
    /// `None` when `fd` names no live directory descriptor.
    pub(crate) fn io_chstat_dir(&mut self, fd: i32, over: FileStatOverride) -> Option<i32> {
        let (path, virtual_dir) = self
            .fs
            .open_dirs
            .get(&fd)
            .map(|d| (d.path.clone(), d.virtual_dir))?;
        Some(if virtual_dir {
            self.fs.chstat_virtual_dir(&path, over)
        } else {
            self.fs.chstat(&path, over)
        })
    }

    pub fn io_chstat_fd(&mut self, fd: i32, over: FileStatOverride) -> i32 {
        self.fs.chstat_fd(fd, over)
    }

    /// The chstat overrides recorded for a path, if any.
    pub fn io_stat_override(&self, path: &str) -> Option<&FileStatOverride> {
        self.fs.stat_override(path)
    }

    /// Whether a path names a directory (explicit or implied by its contents).
    pub fn io_is_dir(&self, path: &str) -> bool {
        // The explicit app0 root is a directory; a bare empty path is not.
        path.trim_end_matches('/').eq_ignore_ascii_case("app0:")
            || self.fs.is_dir(&vfs_key(path))
    }

    /// The resolved spelling of `path` when it names a directory that
    /// exists only through the FIOS2 overlay merge: enumeration lists
    /// and opens it, but no physical copy sits at the resolved path.
    /// `None` for a physical file or directory and for a name the
    /// merge does not show. Settled by the enumeration model itself,
    /// so stat and chstat agree with the listing by construction.
    pub(crate) fn io_virtual_dir(&self, path: &str) -> Option<String> {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        if self.fs.size_of(&resolved).is_some() || self.io_is_dir(&resolved) {
            return None;
        }
        match self.merged_listing(path, 0, u8::MAX) {
            Some((_, resolved_dir, true)) => Some(resolved_dir),
            _ => None,
        }
    }

    /// Whether `fd` is a live DIRECTORY descriptor.
    pub fn io_dir_is_open(&self, fd: i32) -> bool {
        self.fs.open_dirs.contains_key(&fd)
    }

    /// The path a live directory descriptor was opened on.
    pub fn io_dir_path(&self, fd: i32) -> Option<String> {
        self.fs.open_dirs.get(&fd).map(|d| d.path.clone())
    }

    /// The path behind a live file/console descriptor, if `fd` is one.
    pub fn io_fd_path(&self, fd: i32) -> Option<String> {
        self.fs.open.get(&fd).map(|o| o.path.clone())
    }

    /// What kind of descriptor `fd` is and the path behind it, for a handler
    /// that must tell a bad descriptor from a real one it cannot serve.
    /// `None` when `fd` names nothing live.
    pub fn io_fd_description(&self, fd: i32) -> Option<(&'static str, String)> {
        match fd {
            0 => Some(("stdin", "tty0:".into())),
            FD_STDOUT => Some(("stdout", "tty0:".into())),
            FD_STDERR => Some(("stderr", "tty0:".into())),
            _ => {
                if let Some(o) = self.fs.open.get(&fd) {
                    Some((if o.console { "console" } else { "file" }, o.path.clone()))
                } else {
                    self.fs
                        .open_dirs
                        .get(&fd)
                        .map(|d| ("directory", d.path.clone()))
                }
            }
        }
    }

    /// sceIoDopen: open a directory listing through the FIOS2 overlays,
    /// merged across every tree the overlays make visible.
    pub fn io_dopen(&mut self, path: &str) -> i32 {
        self.io_dopen_range(path, 0, u8::MAX)
    }

    /// `sceIoDopen` bounded to overlays whose `order` is in
    /// `[min_order, max_order]` - the FIOS2 directory handle's form.
    ///
    /// The listing is the merged namespace, not one resolved tree: a
    /// translucent or writable overlay shows the union of `src` and the
    /// shadowed tree, an opaque overlay shows `src` only, and a newer
    /// overlay shows both with each duplicate reporting its newer copy.
    /// Candidate names are gathered from every tree a resolve could land
    /// in, then each name is settled by resolving the child path itself,
    /// so the entry's kind and size always describe the copy an open of
    /// that name would read. Internal discovery (`list_dir`) stays raw.
    pub(crate) fn io_dopen_range(&mut self, path: &str, min_order: u8, max_order: u8) -> i32 {
        let fd = self.dopen_merged(path, min_order, max_order);
        tracing::trace!(target: "vitars::io", path, fd, "dopen");
        io_journal::push(|| {
            format!(
                "f{} t{:#x} dopen {path:?} -> {fd}",
                self.cur_frame, self.current
            )
        });
        fd
    }

    fn dopen_merged(&mut self, path: &str, min_order: u8, max_order: u8) -> i32 {
        let effective_min = self.effective_min_order(min_order);
        if self
            .fios_overlays
            .in_orders(effective_min, max_order)
            .next()
            .is_none()
        {
            return self.fs.dopen(path);
        }
        match self.merged_listing(path, min_order, max_order) {
            Some((entries, resolved_dir, virtual_dir)) => {
                self.fs.dopen_entries(entries, &resolved_dir, virtual_dir)
            }
            None => super::files::SCE_ERROR_ERRNO_ENOENT,
        }
    }

    /// The merged listing of `path` through the overlays in
    /// `[min_order, max_order]`: its entries, the resolved directory
    /// they hang from, and whether that directory exists only through
    /// the merge. `None` when the winning copy is a file or nothing
    /// exists at all. The one enumeration model: opening, stat and
    /// chstat all settle a name through here.
    fn merged_listing(
        &self,
        path: &str,
        min_order: u8,
        max_order: u8,
    ) -> Option<(Vec<DirEntry>, String, bool)> {
        let min_order = self.effective_min_order(min_order);
        let overlays: Vec<FiosOverlay> = self
            .fios_overlays
            .in_orders(min_order, max_order)
            .cloned()
            .collect();
        if overlays.is_empty() {
            return None;
        }
        // Every physical directory a child resolve could land in, by
        // branching each tree through the overlays in application order:
        // opaque replaces its tree, the other kinds keep both sides.
        let mut layers: Vec<String> = vec![normalize_overlay_path(path)];
        for o in &overlays {
            let mut next: Vec<String> = Vec::new();
            for layer in &layers {
                match strip_path_prefix(layer, &o.dst) {
                    Some(rest) => {
                        let candidate = format!(
                            "{}{rest}",
                            normalize_overlay_path(&o.src).trim_end_matches('/')
                        );
                        next.push(candidate);
                        if o.kind != SCE_FIOS_OVERLAY_TYPE_OPAQUE {
                            next.push(layer.clone());
                        }
                    }
                    None => next.push(layer.clone()),
                }
            }
            // Dedup by spelling, not vfs key: `data` and `app0:data` are
            // one tree to the filesystem but different prefixes to a
            // later overlay, and dropping either spelling can hide a
            // descendant overlay registered under it.
            let mut seen = std::collections::HashSet::new();
            next.retain(|layer| seen.insert(layer.to_ascii_lowercase()));
            // Bound the branching: alternating mount-root overlays double
            // the layer count per registration, and a title must not be
            // able to hang enumeration by registering dozens of them.
            // Real titles register a handful; past the cap the listing
            // may omit trees from the latest overlays rather than stall.
            next.truncate(128);
            layers = next;
        }
        // Candidate child names: every layer's children, plus the first
        // component of any overlay registered below the listed directory
        // (its `src` subtree can introduce a name the shadowed parent
        // does not hold). Keyed lowercased, as lookups are.
        // The shadowed tree itself always survives the cap: it is the
        // fallback every translucent resolve can still land on.
        let base = normalize_overlay_path(path);
        if !layers.iter().any(|l| vfs_key(l) == vfs_key(&base)) {
            layers.push(base);
        }
        let listing = self.fs.listing_entries();
        let dir_keys = self.fs.dir_keys(&listing);
        let is_dir = |p: &str| {
            p.trim_end_matches('/').eq_ignore_ascii_case("app0:")
                || dir_keys.contains(vfs_key(p).trim_end_matches('/'))
        };
        let mut candidates: std::collections::BTreeMap<
            String,
            (Option<String>, Vec<(String, DirEntry)>, Vec<String>),
        > = std::collections::BTreeMap::new();
        for layer in &layers {
            for entry in self.fs.dir_children_from(&listing, layer) {
                candidates
                    .entry(entry.name.to_ascii_lowercase())
                    .or_default()
                    .1
                    .push((layer.clone(), entry));
            }
        }
        for o in &overlays {
            for base in std::iter::once(path).chain(layers.iter().map(String::as_str)) {
                if let Some(rest) = strip_path_prefix(&o.dst, base)
                    && let Some(comp) = rest.strip_prefix('/').and_then(|r| r.split('/').next())
                    && !comp.is_empty()
                {
                    let cand = candidates.entry(comp.to_ascii_lowercase()).or_default();
                    cand.0.get_or_insert_with(|| comp.to_string());
                    // The descendant spelled in the guest namespace, so
                    // settling can resolve it even when the overlay was
                    // registered under a layer's physical prefix.
                    let tail = &rest[1 + comp.len()..];
                    let guest = if path.ends_with(':') {
                        format!("{path}{comp}{tail}")
                    } else if path.trim_end_matches('/').is_empty() {
                        format!("{comp}{tail}")
                    } else {
                        format!("{}/{comp}{tail}", path.trim_end_matches('/'))
                    };
                    cand.2.push(guest);
                }
            }
        }
        // Settle each candidate by resolving the child itself: a name
        // whose winning copy does not exist (hidden by an opaque overlay,
        // or introduced by one whose src is absent) is not listed, and a
        // duplicate reports the winning copy's kind and size.
        let mut entries: Vec<DirEntry> = Vec::new();
        for (introduced, copies, descendants) in candidates.into_values() {
            let spelling = introduced
                .clone()
                .or_else(|| copies.first().map(|(_, e)| e.name.clone()))
                .unwrap_or_default();
            let child = if path.ends_with(':') {
                format!("{path}{spelling}")
            } else if path.trim_end_matches('/').is_empty() {
                spelling.clone()
            } else {
                format!("{}/{spelling}", path.trim_end_matches('/'))
            };
            let resolved = self.fios_resolve(&child, min_order, max_order);
            let mut entry_is_dir = is_dir(&resolved);
            let size = self.fs.size_of(&resolved);
            if !entry_is_dir && size.is_none() {
                // A virtual intermediate directory: nothing physical sits
                // at the child, but a descendant overlay below it resolves
                // to something real, so the child is traversable and must
                // be listed. Settling through the descendant's own
                // resolve keeps an opaque ancestor hiding it.
                let virtual_dir = descendants.iter().any(|dst| {
                    strip_path_prefix(dst, &child).is_some_and(|rest| rest.starts_with('/'))
                        && {
                            let target = self.fios_resolve(dst, min_order, max_order);
                            is_dir(&target) || self.fs.size_of(&target).is_some()
                        }
                });
                if !virtual_dir {
                    continue;
                }
                entry_is_dir = true;
            }
            // The winning copy's own spelling when it came from a listed
            // layer; otherwise the guest-side name that introduced it.
            let parent = vfs_key(&resolved)
                .rsplit_once('/')
                .map(|(p, _)| p.to_string())
                .unwrap_or_default();
            let name = copies
                .iter()
                .find(|(layer, _)| vfs_key(layer).trim_end_matches('/') == parent)
                .map(|(_, e)| e.name.clone())
                .unwrap_or(spelling);
            entries.push(DirEntry {
                name,
                is_dir: entry_is_dir,
                size: if entry_is_dir { 0 } else { size.unwrap_or(0) },
                path: resolved,
            });
        }
        let resolved_dir = self.fios_resolve(path, min_order, max_order);
        let dir_is_dir = is_dir(&resolved_dir);
        // The winning copy is a file, or nothing exists at all: no listing.
        // A merged listing with entries opens even when the parent itself
        // exists only through a descendant overlay.
        if (!dir_is_dir && self.fs.size_of(&resolved_dir).is_some())
            || (entries.is_empty() && !dir_is_dir)
        {
            return None;
        }
        Some((entries, resolved_dir, !dir_is_dir))
    }

    /// sceIoDread: the next entry of an open directory. `None` = bad descriptor,
    /// `Some(None)` = end of listing.
    pub fn io_dread(&mut self, fd: i32) -> Option<Option<DirEntry>> {
        let r = self.fs.dread(fd);
        let name = match &r {
            Some(Some(e)) => e.name.clone(),
            Some(None) => "<end>".into(),
            None => "<badfd>".into(),
        };
        tracing::trace!(target: "vitars::io", fd, name, "dread");
        r
    }

    /// sceIoDclose: 0 or a negative errno.
    pub fn io_dclose(&mut self, fd: i32) -> i32 {
        self.fs.dclose(fd)
    }

    /// File size for sceIoGetstat, or None if the path does not exist.
    /// The guest path is resolved through the FIOS2 overlays first, as
    /// in [`Self::io_open`], so a stat and the open that follows it name
    /// the same copy.
    pub fn io_size(&self, path: &str) -> Option<u64> {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        self.io_size_raw(&resolved)
    }

    /// File size of an already-resolved (or deliberately raw) path: the
    /// body of [`Self::io_size`] under the overlay resolution. The
    /// getstat handler resolves once and stats through here, so the
    /// size, mtime, overrides and directory answer all describe the
    /// same resolved copy instead of re-walking the overlays per field.
    pub fn io_size_raw(&self, path: &str) -> Option<u64> {
        let r = self.fs.size_of(path);
        tracing::trace!(target: "vitars::io", path, size = r.unwrap_or(u64::MAX), found = r.is_some(), "getstat");
        io_journal::push(|| {
            format!(
                "f{} t{:#x} getstat {path:?} -> {r:?}",
                self.cur_frame, self.current
            )
        });
        r
    }

    /// The size of the file behind an open descriptor (for sceIoGetstatByFd).
    pub fn io_size_fd(&self, fd: i32) -> Option<u64> {
        // The console holds no bytes, but it is a valid descriptor to stat.
        let console = self.fs.open.get(&fd).is_some_and(|o| o.console);
        let r = if console { Some(0) } else { self.fs.size_of_fd(fd) };
        io_journal::push(|| {
            format!(
                "f{} t{:#x} getstat fd{fd} {:?} -> {r:?}",
                self.cur_frame,
                self.current,
                self.journal_path(fd)
            )
        });
        r
    }

    /// The whole contents of a file by its RAW path, or `None` if it does
    /// not exist. Internal system data (trophy, LiveArea template, save
    /// data, the photo library) reads through here so an overlay a title
    /// registered over its prefix never redirects it; a service handed a
    /// guest path reads through [`Self::read_guest_file`] instead.
    pub fn read_file(&self, path: &str) -> Option<Vec<u8>> {
        self.fs.read_all(path)
    }

    /// The whole contents of the file a GUEST path names, resolved through
    /// the FIOS2 overlays for a read as [`Self::io_open`] resolves, or
    /// `None` if the copy the guest sees does not exist. For one-shot
    /// whole-file services (a user font, a photo export source, a
    /// screenshot overlay, a LiveArea replacement source): the title
    /// named the path, so it means the copy its own opens would reach.
    pub fn read_guest_file(&self, path: &str) -> Option<Vec<u8>> {
        let resolved = self.fios_resolve(path, 0, u8::MAX);
        self.fs.read_all(&resolved)
    }

    /// The entries directly under `path`, for a host call that must DISCOVER a name
    /// rather than being handed one - a system service resolving the running title's
    /// own data, where the console knows the name from the installed package and we
    /// only have the package's layout. Empty if the directory does not exist.
    pub fn list_dir(&mut self, path: &str) -> Vec<DirEntry> {
        let fd = self.fs.dopen(path);
        if fd < 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        while let Some(Some(e)) = self.fs.dread(fd) {
            out.push(e);
        }
        self.fs.dclose(fd);
        out
    }

    /// Whether a savedata slot exists (SceAppUtil metadata layer).
    pub fn savedata_slot_exists(&self, mount: &str, slot_id: u32) -> bool {
        self.savedata.contains(mount, slot_id)
    }

    /// Create or overwrite a savedata slot's param blob.
    pub fn savedata_slot_put(&mut self, mount: &str, slot_id: u32, param: Vec<u8>) {
        self.savedata.put(mount, slot_id, param);
    }

    /// The stored param blob for a savedata slot, cloned for the caller to write back
    /// into guest memory (`None` if the slot was never created).
    pub fn savedata_slot_get(&self, mount: &str, slot_id: u32) -> Option<Vec<u8>> {
        self.savedata.get(mount, slot_id).map(<[u8]>::to_vec)
    }

    /// Remove a savedata slot; returns whether it existed.
    pub fn savedata_slot_remove(&mut self, mount: &str, slot_id: u32) -> bool {
        self.savedata.remove(mount, slot_id)
    }
}

pub(crate) enum CaptureWaitKind {
    Photo {
        path: String,
        bytes: Vec<u8>,
        out_path: u32,
        pad: [u8; 3],
    },
    Screenshot,
}

pub(crate) struct CaptureWaiter {
    thid: i32,
    token: u64,
    kind: CaptureWaitKind,
    success: i32,
    failure: i32,
    deadline: std::time::Instant,
    next_check: std::time::Instant,
    cancelling: bool,
}

const CAPTURE_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
const CAPTURE_RECHECK: std::time::Duration = std::time::Duration::from_millis(10);

impl VitaState {
    pub(crate) fn capture_park(
        &mut self,
        token: u64,
        kind: CaptureWaitKind,
        success: i32,
        failure: i32,
    ) {
        let now = std::time::Instant::now();
        self.forget_capture_waiter(self.current);
        self.capture_waiters.push(CaptureWaiter {
            thid: self.current,
            token,
            kind,
            success,
            failure,
            deadline: now + CAPTURE_WAIT,
            next_check: now + CAPTURE_RECHECK,
            cancelling: false,
        });
        self.park_for_us(10_000);
    }

    pub fn has_capture_waiters(&self) -> bool {
        !self.capture_waiters.is_empty()
    }

    pub fn forget_capture_waiter(&mut self, thid: i32) {
        let mut i = 0;
        while i < self.capture_waiters.len() {
            if self.capture_waiters[i].thid == thid {
                let waiter = self.capture_waiters.remove(i);
                self.world.abandon_capture(waiter.token);
            } else {
                i += 1;
            }
        }
    }

    pub fn pump_capture_waiters(&mut self) {
        if self.capture_waiters.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let mut i = 0;
        while i < self.capture_waiters.len() {
            let mut waiter = self.capture_waiters.remove(i);
            let outcome = if now < waiter.next_check && now < waiter.deadline {
                None
            } else if let Some(success) = self.world.capture_outcome(waiter.token) {
                Some(success)
            } else if !waiter.cancelling && now >= waiter.deadline {
                waiter.cancelling = true;
                waiter.deadline = now + CAPTURE_WAIT;
                waiter.next_check = now;
                match self.world.cancel_capture(waiter.token) {
                    crate::world::CaptureCancel::Outcome(success) => Some(success),
                    crate::world::CaptureCancel::InProgress => {
                        waiter.next_check = now + CAPTURE_RECHECK;
                        None
                    }
                }
            } else if waiter.cancelling && now >= waiter.deadline {
                Some(self.world.abandon_capture(waiter.token))
            } else if waiter.cancelling {
                waiter.next_check = now + CAPTURE_RECHECK;
                match self.world.cancel_capture(waiter.token) {
                    crate::world::CaptureCancel::Outcome(success) => Some(success),
                    crate::world::CaptureCancel::InProgress => None,
                }
            } else {
                waiter.next_check = now + CAPTURE_RECHECK;
                None
            };
            match outcome {
                Some(success) => {
                    let thid = waiter.thid;
                    self.sleep_waiters.retain(|&(t, _)| t != thid);
                    self.wall_waiters.retain(|&(t, _)| t != thid);
                    note_next_wall_park(&self.wall_waiters);
                    if success
                        && let CaptureWaitKind::Photo {
                            path,
                            bytes,
                            out_path,
                            pad,
                        } = waiter.kind
                    {
                        // The captured image is a guest-authored file: its age is
                        // now, the same guest-wall stamp as the immediate
                        // completion in `photo_export_store`.
                        let now = self.guest_wall_us() as i64;
                        self.add_file_with_mtime(&path, bytes, Some(now));
                        if out_path != 0 {
                            let mut buf = path.into_bytes();
                            buf.push(0);
                            self.pending_stat_writes
                                .extend(super::net::word_writes(out_path, &buf, pad));
                        }
                    }
                    let code = if success {
                        waiter.success
                    } else {
                        waiter.failure
                    };
                    self.pending_resume_codes.push((thid, code as u32));
                    push_wake!(self, thid);
                }
                None => {
                    self.capture_waiters.insert(i, waiter);
                    i += 1;
                }
            }
        }
        let thids: Vec<i32> = self.capture_waiters.iter().map(|w| w.thid).collect();
        if wall_parks_served()
            && let Some(now_us) = host_wall_us()
        {
            for thid in thids {
                match self.wall_waiters.iter_mut().find(|(t, _)| *t == thid) {
                    Some(entry) => {
                        if entry.1 <= now_us {
                            entry.1 = now_us.saturating_add(10_000);
                        }
                    }
                    None => self
                        .wall_waiters
                        .push((thid, now_us.saturating_add(10_000))),
                }
            }
            note_next_wall_park(&self.wall_waiters);
        } else {
            let now_us = self.virtual_us;
            for thid in thids {
                match self.sleep_waiters.iter_mut().find(|(t, _)| *t == thid) {
                    Some(entry) => {
                        if entry.1 <= now_us {
                            entry.1 = now_us.saturating_add(10_000);
                        }
                    }
                    None => self
                        .sleep_waiters
                        .push((thid, now_us.saturating_add(10_000))),
                }
            }
        }
    }
}
