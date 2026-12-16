//! Stamp the executable's icon on Windows. Nothing else is embedded: the
//! desktop binary is the whole product.

use std::path::Path;

fn main() {
    embed_windows_icon();
}

/// The executable's icon, Windows only, from `assets/icon.ico` (the same
/// picture `assets/icon.png` carries for the window class).
fn embed_windows_icon() {
    let ico = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/icon.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    #[cfg(windows)]
    {
        if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon(&ico.to_string_lossy());
            if let Err(e) = res.compile() {
                println!("cargo:warning=vitaslop-desktop: could not embed the icon: {e}");
            }
        }
    }
    #[cfg(not(windows))]
    let _ = ico;
}
