//! Build steps:
//!
//! 1. Version stamp (all targets): bakes the crate version plus the short git hash
//!    into RELAMA_VERSION, so `relama --version` prints e.g. `0.1.0 (1a2b3c4)`.
//!    Release exes are copied to the Windows box by hand, so the hash shows at a
//!    glance which build is deployed.
//!
//! 2. Windows-only resource embedding: assets/relama.ico becomes the exe icon (Explorer /
//!    the taskbar / Alt-Tab show Relama's relay-loop logo), and a VERSIONINFO block gives
//!    the exe a file/product version, so Explorer's Details pane stops showing blanks.
//!    Uses the embed-resource crate, which picks the right resource compiler for the
//!    toolchain (rc.exe on MSVC, windres on GNU/minGW) and links the resource correctly.
//!    Non-Windows targets don't use PE resources, so they skip this.
//!
//! The ico is rendered from assets/relama.svg; after changing the logo, run
//! assets/build-icon.sh to regenerate it.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // Re-run triggers for the version stamp. Emitting any rerun-if-changed turns
    // off cargo's default (re-run when any package file changes), so the stamp's
    // two inputs are watched explicitly: Cargo.toml for version bumps, and the
    // git index for commits — a commit updates .git/index without touching any
    // working-tree file, so without this "edit → commit → rebuild" would keep
    // the stale hash. (git status also refreshes the index; the re-run is just
    // one cheap git call, and the stamp value only changes on real commits.)
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=assets/relama.ico");
    if let Some(index) = git_index_path() {
        println!("cargo:rerun-if-changed={}", index.display());
    }

    stamp_version();

    // Only add the icon for Windows targets: other platforms don't use PE resources.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let ico = Path::new("assets/relama.ico");
    if !ico.exists() {
        panic!("missing assets/relama.ico; run assets/build-icon.sh to generate it");
    }

    // Both rc.exe and windres consume a .rc. Resource names are scoped per type,
    // so the icon (type ICON, id 1 — Explorer picks the first icon group) and the
    // version resource (type VERSIONINFO, name VS_VERSION_INFO = 1) coexist.
    // Paths are normalized to forward slashes: both compilers accept them on
    // Windows, avoiding escapes.
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo should set OUT_DIR"));
    let rc = out_dir.join("relama.rc");
    let path = ico.display().to_string().replace('\\', "/");
    std::fs::write(&rc, resource_script(&path))
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", rc.display()));

    // CompilationResult is #[must_use]; the call panics internally on failure,
    // so the only meaningful outcome here is "embedded".
    let _ = embed_resource::compile(&rc, embed_resource::NONE);
}

/// The .rc script: a VERSIONINFO block plus the icon. VS_VERSION_INFO is defined
/// here instead of pulled from winver.h, so the script needs no SDK headers —
/// rc.exe and windres both preprocess #defines. The numeric FILEVERSION fields
/// must be plain numbers, so only the dotted crate version goes there; the git
/// hash stays in `--version` (RELAMA_VERSION). Language/codepage 0x0409/0x04b0
/// (English, UTF-16) matches the ASCII-only strings below.
fn resource_script(ico_path: &str) -> String {
    let version = std::env::var("CARGO_PKG_VERSION").expect("cargo sets CARGO_PKG_VERSION");
    let mut nums = [0u16; 4];
    for (slot, part) in nums.iter_mut().zip(version.split('.').take(4)) {
        *slot = part.parse().unwrap_or(0);
    }
    format!(
        r#"#define VS_VERSION_INFO 1

VS_VERSION_INFO VERSIONINFO
 FILEVERSION {n0},{n1},{n2},{n3}
 PRODUCTVERSION {n0},{n1},{n2},{n3}
 FILEFLAGSMASK 0x3fL
 FILEFLAGS 0x0L
 FILEOS 0x40004L
 FILETYPE 0x1L
 FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "CompanyName", "swordfly"
            VALUE "FileDescription", "Relama"
            VALUE "FileVersion", "{version}"
            VALUE "InternalName", "relama"
            VALUE "LegalCopyright", "Copyright (c) 2026 swordfly"
            VALUE "OriginalFilename", "relama.exe"
            VALUE "ProductName", "Relama"
            VALUE "ProductVersion", "{version}"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END

1 ICON "{ico}"
"#,
        ico = ico_path,
        n0 = nums[0],
        n1 = nums[1],
        n2 = nums[2],
        n3 = nums[3],
        version = version,
    )
}

/// Bakes "0.1.0 (1a2b3c4)" into RELAMA_VERSION for main.rs. When git info is
/// unavailable (e.g. building from a source export without .git), falls back to
/// the plain crate version.
fn stamp_version() {
    let ver = std::env::var("CARGO_PKG_VERSION").expect("cargo sets CARGO_PKG_VERSION");
    let hash = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|h| !h.is_empty());
    let version = match hash {
        Some(h) => format!("{ver} ({h})"),
        None => ver,
    };
    println!("cargo:rustc-env=RELAMA_VERSION={version}");
}

/// Absolute path of the git index file, watched by cargo so commits re-run the
/// build script. None outside a git checkout (or in a worktree, where .git is
/// a file) — the stamp then just won't refresh on commits.
fn git_index_path() -> Option<PathBuf> {
    let top = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let root = String::from_utf8_lossy(&top.stdout).trim().to_string();
    let index = Path::new(&root).join(".git").join("index");
    index.is_file().then_some(index)
}
