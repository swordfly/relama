//! File archive of relama's own output: console stays as before, the same line is appended to the log file (with a UTC timestamp).
//! Model logs don't go through here — they live in a per-model in-memory ring buffer, viewed in the Web UI.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

static FILE: Mutex<Option<File>> = Mutex::new(None);

/// When starting, rotate to <name>.1 (overwriting the old .1) if this size is exceeded, to avoid unbounded growth
const ROTATE_BYTES: u64 = 8 * 1024 * 1024;

/// Open the log file (append); failure is not fatal — the caller degrades to console-only
pub fn init(path: &Path) -> std::io::Result<()> {
    if let Ok(meta) = path.metadata() {
        if meta.len() > ROTATE_BYTES {
            let mut rolled = path.as_os_str().to_os_string();
            rolled.push(".1");
            let _ = std::fs::rename(path, Path::new(&rolled));
        }
    }
    let f = OpenOptions::new().create(true).append(true).open(path)?;
    if let Ok(mut g) = FILE.lock() {
        *g = Some(f);
    }
    file_line(&format!(
        "==== relama started pid={} ====",
        std::process::id()
    ));
    Ok(())
}

/// Append one line; silently skipped when not init
pub fn file_line(s: &str) {
    if let Ok(mut g) = FILE.lock() {
        if let Some(f) = g.as_mut() {
            let _ = writeln!(f, "{} {s}", utc_now());
        }
    }
}

pub fn out(s: String) {
    println!("{s}");
    file_line(&s);
}

pub fn err(s: String) {
    eprintln!("{s}");
    file_line(&s);
}

/// UTC "2026-12-08T06:33:05Z"; hand-written civil_from_days (Hinnant's algorithm), no chrono dependency
fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d) = civil_from_days((secs / 86400) as i64);
    let sod = secs % 86400;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

/// UTC "2026-12-08" from unix seconds (date only; for archive-event timestamps)
pub fn utc_date(secs: u64) -> String {
    let (y, m, d) = civil_from_days((secs / 86400) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

pub fn civil_from_days(z0: i64) -> (i64, u32, u32) {
    let z = z0 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_from_days_anchors() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(59), (1970, 3, 1)); // 1970 is not a leap year
        assert_eq!(civil_from_days(10957), (2000, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }

    #[test]
    fn utc_now_shape() {
        let s = utc_now();
        assert_eq!(s.len(), 20);
        assert!(s.ends_with('Z'));
        assert_eq!(&s[4..5], "-");
    }
}
