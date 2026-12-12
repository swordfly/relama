use std::sync::Arc;

use crate::manager::Manager;

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<Manager>,
    pub listen_addr: String,
    /// Config file path (the Smart Params "Apply" button writes back to it)
    pub config_path: String,
}
