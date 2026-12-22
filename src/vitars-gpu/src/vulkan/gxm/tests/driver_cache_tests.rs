use super::*;

/// The driver pipeline cache persists across renderers: a cold
/// renderer draws, its cache lands in the cache directory on
/// drop, and a warm renderer on the same directory loads those
/// bytes and draws the identical picture. A file whose header
/// does not name this device is rejected whole and the draw
/// still lands, then the drop rewrites a valid file. Hosts
/// without Vulkan skip.
#[test]
fn the_driver_pipeline_cache_persists_across_renderers() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let dir = std::env::temp_dir()
        .join(format!("vitars-driver-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("cache dir");
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Three pipeline shapes: solid, blended and textured,
    // so the persisted cache holds more than one compile.
    let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    let scenes = [
        red,
        scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]),
        scene(vec![textured_draw(2, 0.0, 1.0)]),
    ];
    let draw_set = |renderer: &mut GxmSceneRenderer| {
        let started = std::time::Instant::now();
        for (index, scene) in scenes.iter().enumerate() {
            let pixels = drawn(
                renderer
                    .draw_scene(&device, scene, clear)
                    .expect("scene"),
            );
            if index == 0 {
                assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
            }
        }
        started.elapsed()
    };

    // Cold: nothing to load, the pipelines compile, and the
    // drop persists the driver's cache beside the directory.
    let mut cold = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(cold.driver_cache_loaded_bytes(), 0);
    let cold_draw = draw_set(&mut cold);
    drop(cold);
    let file = dir.join("vitars-pipeline-cache.bin");
    let saved = std::fs::read(&file).expect("persisted pipeline cache");
    assert!(saved.len() >= 32, "cache file is {} bytes", saved.len());
    assert_eq!(
        u32::from_le_bytes(saved[0..4].try_into().unwrap()),
        32,
        "header size"
    );
    assert_eq!(
        u32::from_le_bytes(saved[4..8].try_into().unwrap()),
        1,
        "header version"
    );

    // Warm: the same bytes load as initial data and the
    // picture is identical.
    let mut warm = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(warm.driver_cache_loaded_bytes(), saved.len());
    let warm_draw = draw_set(&mut warm);
    drop(warm);
    eprintln!(
        "driver cache: {} bytes persisted; cold draw {cold_draw:?}, warm draw {warm_draw:?}",
        saved.len()
    );

    // A header naming another vendor is rejected whole; the
    // draw still lands and the drop rewrites a valid file.
    let mut foreign = saved.clone();
    foreign[8] ^= 0xff;
    std::fs::write(&file, &foreign).expect("foreign cache");
    let mut rejected = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(rejected.driver_cache_loaded_bytes(), 0);
    draw_set(&mut rejected);
    drop(rejected);
    let rewritten = std::fs::read(&file).expect("rewritten pipeline cache");
    assert_eq!(&rewritten[8..12], &saved[8..12], "vendor id restored");

    // A truncated file is rejected the same way.
    std::fs::write(&file, &saved[..10]).expect("truncated cache");
    let mut truncated = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(truncated.driver_cache_loaded_bytes(), 0);
    draw_set(&mut truncated);
    drop(truncated);

    let _ = std::fs::remove_dir_all(&dir);
}
