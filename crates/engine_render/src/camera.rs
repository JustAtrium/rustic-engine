use glam::{Mat4, Vec3};

pub struct Camera3D {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.6, 6.5),
            yaw: -std::f32::consts::FRAC_PI_2,
            pitch: -0.26,
            fov_y_rad: 55.0_f32.to_radians(),
            near: 0.1,
            far: 450.0,
        }
    }
}

impl Camera3D {
    pub fn forward(&self) -> Vec3 {
        let (sin_p, cos_p) = self.pitch.sin_cos();
        let (sin_y, cos_y) = self.yaw.sin_cos();
        Vec3::new(cos_p * cos_y, sin_p, cos_p * sin_y).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }

    pub fn look_at(&mut self, target: Vec3) {
        let dir = (target - self.position).normalize_or_zero();
        if dir.length_squared() > 0.0 {
            self.pitch = dir.y.clamp(-0.99, 0.99).asin();
            self.yaw = dir.z.atan2(dir.x);
        }
    }

    pub fn focus_on(&mut self, center: Vec3, radius: f32) {
        let r = radius.max(0.25);
        let dist = (r / (self.fov_y_rad * 0.5).sin()).max(2.0);
        let fwd = self.forward();
        self.position = center - fwd * dist;
    }

    pub fn orbit_around(&mut self, target: Vec3, delta_yaw: f32, delta_pitch: f32) {
        let offset = self.position - target;
        let local = Vec3::new(
            offset.dot(self.right()),
            offset.dot(self.up()),
            offset.dot(self.forward()),
        );
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-1.45, 1.45);
        self.position =
            target + self.right() * local.x + self.up() * local.y + self.forward() * local.z;
    }

    pub fn pan(&mut self, right_delta: f32, up_delta: f32) {
        self.position += self.right() * right_delta + self.up() * up_delta;
    }

    pub fn zoom_toward(&mut self, target: Vec3, amount: f32) {
        let to_target = target - self.position;
        let dist = to_target.length();
        if dist > 0.05 {
            let step = (dist * amount).clamp(-dist * 0.5, (dist - 0.15).max(0.0));
            self.position += to_target.normalize() * step;
        } else {
            self.position += self.forward() * amount;
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.01), self.near, self.far)
    }
}
