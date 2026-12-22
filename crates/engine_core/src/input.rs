use std::collections::HashSet;
use std::time::Instant;
use winit::keyboard::KeyCode;

#[derive(Default)]
pub struct Input {
    held_keys: HashSet<KeyCode>,
    just_pressed_keys: HashSet<KeyCode>,
    pub mouse_pos: (f64, f64),
    pub scroll_delta_y: f32,
}

impl Input {
    pub fn press_key(&mut self, key: KeyCode) {
        if self.held_keys.insert(key) {
            self.just_pressed_keys.insert(key);
        }
    }

    pub fn release_key(&mut self, key: KeyCode) {
        self.held_keys.remove(&key);
    }

    pub fn release_all(&mut self) {
        self.held_keys.clear();
        self.just_pressed_keys.clear();
        self.scroll_delta_y = 0.0;
    }

    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.held_keys.contains(&key)
    }

    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.just_pressed_keys.contains(&key)
    }

    pub fn begin_frame(&mut self) {
        self.just_pressed_keys.clear();
        self.scroll_delta_y = 0.0;
    }
}

pub struct FrameClock {
    last_tick: Instant,
}

impl Default for FrameClock {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameClock {
    pub fn new() -> Self {
        Self {
            last_tick: Instant::now(),
        }
    }

    pub fn tick(&mut self) -> f32 {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().min(0.1);
        self.last_tick = now;
        dt
    }
}