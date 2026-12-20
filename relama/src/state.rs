use std::sync::Arc;

use crate::manager::Manager;
use crate::power::AwakeState;

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<Manager>,
    pub listen_addr: String,
    /// Config file path (the Smart Params "Apply" button writes back to it)
    pub config_path: String,
    /// Sleep-prevention state in `keepAwake: idle` mode: the proxy touches it per request
    /// and holds a flight guard while a request is in flight. None when keepAwake is
    /// off or always (a lifetime hold needs no per-request tracking).
    pub awake: Option<Arc<AwakeState>>,
}
