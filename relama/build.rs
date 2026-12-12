//! Windows-only build step: embeds assets/relama.ico into the exe's resource section,
//! so Explorer / the taskbar / Alt-Tab show Relama's relay-loop logo.
//!
//! Uses the embed-resource crate, which picks the right resource compiler for the
//! toolchain (rc.exe on MSVC, windres on GNU/minGW) and links the resource correctly.
//! A native (macOS/Linux) build skips this — non-Windows targets don't use PE resources.
//!
//! The ico is rendered from assets/relama.svg; after changing the logo, run
//! assets/build-icon.sh to regenerate it.

use std::path::{Path, PathBuf};

fn main() {
    // Only add the icon for Windows targets: other platforms don't use PE resources.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=assets/relama.ico");

    let ico = Path::new("assets/relama.ico");
    if !ico.exists() {
        panic!("missing assets/relama.ico; run assets/build-icon.sh to generate it");
    }

    // Both rc.exe and windres consume a .rc; the icon resource ID is 1
    // (Explorer picks the first icon group). Paths are normalized to forward
    // slashes: both compilers accept them on Windows, avoiding escapes.
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo should set OUT_DIR"));
    let rc = out_dir.join("relama.rc");
    let path = ico.display().to_string().replace('\\', "/");
    std::fs::write(&rc, format!("1 ICON \"{path}\"\n"))
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", rc.display()));

    // CompilationResult is #[must_use]; the call panics internally on failure,
    // so the only meaningful outcome here is "embedded".
    let _ = embed_resource::compile(&rc, embed_resource::NONE);
}
