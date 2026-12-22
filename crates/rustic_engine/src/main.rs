mod app;
mod assets;
mod panels;
mod viewport;

use app::EngineApp;
use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let mut app = EngineApp::default();

    let event_loop = EventLoop::new().expect("failed to create winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    if let Err(err) = event_loop.run_app(&mut app) {
        eprintln!("event loop error: {err}");
    }
}