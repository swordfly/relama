//! Sleep-prevention hold (opt-in via the yaml `keepAwake` knob, default "off"):
//! - "always": an idle-sleep prevention is held for the process lifetime — insurance against
//!   *unexpected* idle sleep (a timer reset by an update or OEM tool, another app's non-forced
//!   sleep request).
//! - "idle" (activity-aware): the hold is up while a request is in flight or one arrived within
//!   `keepAwakeIdleMinutes`; a watchdog releases it afterwards, and then the OS standby timer
//!   decides when the machine sleeps (the timer must be > 0 for auto-sleep to happen — relama
//!   never forces sleep itself). Overnight-task pattern: work → hold; task done + idle grace →
//!   release → the box sleeps.
//!
//! Manual forced sleeps (`rundll32 powrprof.dll,SetSuspendState`, lid close, power button) are
//! never blocked — that stays the user's call. Display sleep is deliberately not held — a dark
//! screen during idle is fine; only the system going to sleep is the risk (it kills in-flight
//! model loads and tune runs). Acquisition failure only warns, never aborts.
//!
//! Windows note: `SetThreadExecutionState` is a *per-thread* flag and holders OR together across
//! threads, so a guard must be created AND dropped on one thread — idle mode therefore runs the
//! guard on a dedicated holder thread, and "release" = that thread exits (the OS drops its
//! execution state with the thread). macOS/Linux assertions are process-scoped, so the thread is
//! just a carrier there.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::KeepAwakeMode;
use crate::slog;
use keepawake::KeepAwake;

/// Watchdog tick (seconds): how often idle mode re-evaluates hold vs release.
const WATCHDOG_SECS: u64 = 15;

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// What the holder thread is told to do. Release makes the thread drop its guard and exit.
enum HolderMsg {
    Acquire,
    Release,
}

/// The hold the process owns, per `keepAwake` mode.
pub enum Hold {
    /// Lifetime hold (always mode, tune): RAII — dropped when the binder drops or the
    /// process dies. The payload is never read; holding it IS the effect.
    #[allow(dead_code)]
    Lifetime(KeepAwake),
    /// Activity-aware hold (idle mode): shared state + watchdog task; the OS guard lives on
    /// the holder thread it spawns.
    Idle(Arc<AwakeState>),
}

/// Start the hold for the configured mode. `None` = off (or the lifetime acquisition failed,
/// which is warned about inside).
pub fn start(mode: KeepAwakeMode, idle_minutes: u64) -> Option<Hold> {
    match mode {
        KeepAwakeMode::Off => None,
        KeepAwakeMode::Always => acquire_lifetime().map(Hold::Lifetime),
        KeepAwakeMode::Idle => {
            let st = AwakeState::new(idle_minutes);
            st.spawn_watchdog();
            Some(Hold::Idle(st))
        }
    }
}

/// Lifetime hold (any non-off mode during a tune run — a tune IS one continuous task):
/// RAII guard, dropped when the binder drops or the process dies.
pub fn acquire_lifetime() -> Option<KeepAwake> {
    match keepawake::Builder::default()
        .idle(true)
        .reason("relama is running")
        .app_name("relama")
        .create()
    {
        Ok(guard) => {
            slog::out("[relama] keep-awake: idle-sleep hold active until relama exits (verify: powercfg /requests, pmset -g assertions, systemd-inhibit --list)".to_string());
            Some(guard)
        }
        Err(e) => {
            slog::err(format!(
                "[relama] keep-awake hold failed — the system may still idle-sleep: {e}"
            ));
            None
        }
    }
}

/// Activity state for idle mode: shared with the proxy (touch/guard per request) and the
/// watchdog task (release decision).
pub struct AwakeState {
    /// Requests being processed right now (RAII guards); > 0 never releases.
    in_flight: AtomicUsize,
    /// Last request activity (unix secs): handler entry, stream start, and every streamed
    /// chunk refresh it.
    last_activity: AtomicU64,
    /// Grace period in seconds (keepAwakeIdleMinutes × 60).
    idle_secs: u64,
    /// Holder-thread sender; `Some` = we believe the OS hold is up. Release takes the sender
    /// (the thread exits); re-acquire spawns a fresh one.
    holder: Mutex<Option<Sender<HolderMsg>>>,
}

impl AwakeState {
    fn new(idle_minutes: u64) -> Arc<Self> {
        let st = Arc::new(Self {
            in_flight: AtomicUsize::new(0),
            // grace counts from process start: covers preload and the first model load,
            // which happen before any request arrives
            last_activity: AtomicU64::new(now_secs()),
            idle_secs: idle_minutes.saturating_mul(60),
            holder: Mutex::new(None),
        });
        if st.ensure_held() {
            slog::out(format!(
                "[relama] keep-awake (idle): hold acquired at startup — releases after {idle_minutes} min without requests; the OS standby timer then owns sleep (must be > 0 for auto-sleep)"
            ));
        }
        st
    }

    fn lock_holder(&self) -> MutexGuard<'_, Option<Sender<HolderMsg>>> {
        self.holder.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Spawn a holder thread and ask it to acquire. Returns the sender on success (the
    /// caller stores it in its slot); `None` on failure (warned inside; retried on the next
    /// touch/tick).
    fn acquire_holder(&self) -> Option<Sender<HolderMsg>> {
        let (tx, rx) = channel();
        let spawned = std::thread::Builder::new()
            .name("relama-keepawake".into())
            .spawn(move || holder_loop(rx));
        match spawned {
            Ok(_) if tx.send(HolderMsg::Acquire).is_ok() => Some(tx),
            // thread died before the send landed; retry on the next touch/tick
            Ok(_) => None,
            Err(e) => {
                slog::err(format!(
                    "[relama] keep-awake: cannot spawn the holder thread: {e}"
                ));
                None
            }
        }
    }

    /// Ensure the hold is up. Returns true when this call transitioned released→held (call
    /// sites log the transition; the thread itself only logs acquisition failures).
    fn ensure_held(&self) -> bool {
        let mut slot = self.lock_holder();
        if slot.is_some() {
            return false;
        }
        match self.acquire_holder() {
            Some(tx) => {
                *slot = Some(tx);
                true
            }
            None => false,
        }
    }

    /// Mark activity: refresh the idle clock and ensure the hold is up. The synchronous
    /// re-acquire closes the race where a request arrives just after the watchdog released.
    pub fn touch(&self) {
        self.last_activity.store(now_secs(), Ordering::Relaxed);
        if self.ensure_held() {
            slog::out("[relama] keep-awake: activity — sleep hold re-acquired".to_string());
        }
    }

    /// RAII in-flight marker: the watchdog never releases while any guard is alive (covers
    /// hot-swap model loads and long handler work before the first chunk flows).
    pub fn guard(self: &Arc<Self>) -> FlightGuard {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        FlightGuard(Some(Arc::clone(self)))
    }

    fn spawn_watchdog(self: &Arc<Self>) {
        let st = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(WATCHDOG_SECS)).await;
                st.watchdog_step();
            }
        });
    }

    /// One watchdog evaluation: decide and act under the holder lock. Release takes the
    /// sender — the holder thread drops the guard on its own thread and exits, and the OS
    /// clears its execution state with the thread.
    fn watchdog_step(&self) {
        let mut slot = self.lock_holder();
        let elapsed = now_secs().saturating_sub(self.last_activity.load(Ordering::Relaxed));
        if should_hold(
            self.in_flight.load(Ordering::Relaxed),
            elapsed,
            self.idle_secs,
        ) {
            // backup re-acquire (touch is the fast path; this covers a failed one) — under
            // the same lock as the release decision, so a request arriving mid-decision
            // cannot be released out from under it
            if slot.is_none() {
                if let Some(tx) = self.acquire_holder() {
                    *slot = Some(tx);
                    slog::out("[relama] keep-awake: activity — sleep hold re-acquired".to_string());
                }
            }
        } else if let Some(tx) = slot.take() {
            let _ = tx.send(HolderMsg::Release);
            slog::out(format!(
                "[relama] keep-awake: idle {} min — sleep hold released; the system may now idle-sleep per its standby timer",
                self.idle_secs / 60
            ));
        }
    }
}

/// The release decision, pure so it is testable: hold while work is in flight or the idle
/// clock is inside the grace period.
fn should_hold(in_flight: usize, elapsed_secs: u64, idle_secs: u64) -> bool {
    in_flight > 0 || elapsed_secs < idle_secs
}

/// Owns the OS guard on ONE thread (Windows' execution state is per-thread). Release = drop
/// the guard here and exit, so the OS clears the thread's state with it. When the channel
/// closes (process shutting down), the guard drops and the thread ends too.
fn holder_loop(rx: Receiver<HolderMsg>) {
    let mut guard: Option<KeepAwake> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            HolderMsg::Acquire => {
                if guard.is_none() {
                    match keepawake::Builder::default()
                        .idle(true)
                        .reason("relama is working")
                        .app_name("relama")
                        .create()
                    {
                        Ok(g) => guard = Some(g),
                        Err(e) => slog::err(format!(
                            "[relama] keep-awake hold failed — the system may still idle-sleep: {e}"
                        )),
                    }
                }
            }
            HolderMsg::Release => return, // guard drops on this thread; thread exit is the release
        }
    }
    drop(guard);
}

/// RAII in-flight marker held by the proxy for the duration of a request. Dropped when the
/// handler returns; the streaming phase is covered by per-chunk touches instead.
pub struct FlightGuard(Option<Arc<AwakeState>>);

impl Drop for FlightGuard {
    fn drop(&mut self) {
        if let Some(st) = self.0.take() {
            st.in_flight.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_hold_rules() {
        // in-flight work always holds, however stale the idle clock is
        assert!(should_hold(1, 999_999, 1800));
        assert!(should_hold(3, 0, 0));
        // activity within the grace period holds
        assert!(should_hold(0, 1799, 1800));
        // idle past the grace period releases (boundary is inclusive)
        assert!(!should_hold(0, 1800, 1800));
        assert!(!should_hold(0, 999_999, 1800));
        // zero grace: release as soon as nothing is in flight
        assert!(!should_hold(0, 0, 0));
    }

    #[test]
    fn flight_guard_tracks_in_flight() {
        let st = AwakeState::new(30);
        assert_eq!(st.in_flight.load(Ordering::Relaxed), 0);
        let g1 = st.guard();
        let g2 = st.guard();
        assert_eq!(st.in_flight.load(Ordering::Relaxed), 2);
        drop(g1);
        assert_eq!(st.in_flight.load(Ordering::Relaxed), 1);
        drop(g2);
        assert_eq!(st.in_flight.load(Ordering::Relaxed), 0);
    }
}
