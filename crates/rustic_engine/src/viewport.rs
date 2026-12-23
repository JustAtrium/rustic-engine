use crate::app::EngineApp;
use crate::assets::asset_id_from_path;
use crate::panels::GizmoMode;
use engine_core::Transform3D;
use engine_render::gizmo_world_scale;
use glam::{Mat4, Quat, Vec2, Vec3};
use winit::keyboard::KeyCode;

pub(crate) struct GizmoDrag {
    pub node_id: u64,
    pub axis: usize,
    mode: GizmoMode,
    start: Transform3D,
    origin: Vec3,
    axis_dir: Vec3,
    handle_len: f32,
    start_cursor: egui::Pos2,
    edge_tangent: Option<Vec2>,
    undo_pushed: bool,
}

pub(crate) fn axis_param(origin: Vec3, axis: Vec3, ro: Vec3, rd: Vec3) -> Option<f32> {
    let b = axis.dot(rd);
    let denom = 1.0 - b * b;
    if denom < 1e-4 {
        return None;
    }
    let w = origin - ro;
    Some((b * rd.dot(w) - axis.dot(w)) / denom)
}

fn plane_hit(ro: Vec3, rd: Vec3, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let denom = rd.dot(normal);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (point - ro).dot(normal) / denom;
    (t >= 0.0).then(|| ro + rd * t)
}

impl<'a> EngineApp<'a> {
    pub(crate) fn gizmo_frame(&self) -> Option<(Vec3, [Vec3; 3])> {
        if self.editor.gizmo_mode == GizmoMode::None {
            return None;
        }
        let node = self.editor.scene.selected_node().filter(|n| n.visible)?;
        let origin = self.node_world_matrix(node.id).transform_point3(Vec3::ZERO);
        let local = self.editor.gizmo_local || self.editor.gizmo_mode == GizmoMode::Scale;
        let rot = if local {
            self.editor.scene.world_rotation(node.id)
        } else {
            Quat::IDENTITY
        };
        Some((origin, [rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z]))
    }

    fn project_to_screen(&self, p: Vec3, vp: egui::Rect) -> Option<Vec2> {
        let aspect = vp.width().max(1.0) / vp.height().max(1.0);
        let clip = self.camera.proj_matrix(aspect) * self.camera.view_matrix() * p.extend(1.0);
        (clip.w > 1e-4).then(|| {
            Vec2::new(
                vp.min.x + (clip.x / clip.w * 0.5 + 0.5) * vp.width(),
                vp.min.y + (0.5 - clip.y / clip.w * 0.5) * vp.height(),
            )
        })
    }

    pub(crate) fn begin_gizmo_drag(&mut self, axis: usize, cursor: egui::Pos2, vp: egui::Rect) {
        let Some((origin, axes)) = self.gizmo_frame() else {
            return;
        };
        let Some(node) = self.editor.scene.selected_node() else {
            return;
        };
        let ppp = self
            .egui_overlay
            .as_ref()
            .map(|o| o.egui_ctx.pixels_per_point())
            .unwrap_or(1.0);
        let axis_dir = axes[axis];
        let handle_len = gizmo_world_scale(&self.camera, origin, vp.height() * ppp);

        let to_cam = (self.camera.position - origin).normalize_or_zero();
        let mut edge_tangent = None;
        if self.editor.gizmo_mode == GizmoMode::Rotate && to_cam.dot(axis_dir).abs() < 0.2 {
            let radial = (to_cam - axis_dir * to_cam.dot(axis_dir)).normalize_or_zero();
            let p = origin + radial * handle_len * 0.85;
            let q = p + axis_dir.cross(radial) * handle_len * 0.05;
            if let (Some(a), Some(b)) =
                (self.project_to_screen(p, vp), self.project_to_screen(q, vp))
            {
                edge_tangent = Some((b - a).normalize_or_zero());
            }
        }

        self.drag = Some(GizmoDrag {
            node_id: node.id,
            axis,
            mode: self.editor.gizmo_mode,
            start: node.transform.clone(),
            origin,
            axis_dir,
            handle_len,
            start_cursor: cursor,
            edge_tangent,
            undo_pushed: false,
        });
    }

    pub(crate) fn update_gizmo_drag(&mut self, cursor: egui::Pos2, vp: egui::Rect) {
        let uniform = self.shift_held();
        let snap = self.ctrl_held();
        let snap_step = self.editor.snap_step;
        let snap_angle_rad = self.editor.snap_angle_deg.to_radians();

        let Some(drag) = self.drag.as_ref() else {
            return;
        };
        let (Some((ro0, rd0)), Some((ro1, rd1))) = (
            self.ray_through(drag.start_cursor, vp),
            self.ray_through(cursor, vp),
        ) else {
            return;
        };
        let (id, axis, start) = (drag.node_id, drag.axis, &drag.start);
        let along = || {
            Some(
                axis_param(drag.origin, drag.axis_dir, ro1, rd1)?
                    - axis_param(drag.origin, drag.axis_dir, ro0, rd0)?,
            )
        };
        let parent = self
            .editor
            .scene
            .nodes
            .iter()
            .find(|n| n.id == id)
            .and_then(|n| n.parent);
        let mut next = start.clone();

        match drag.mode {
            GizmoMode::Move => {
                let Some(mut dist) = along() else { return };
                if snap && snap_step > 0.0 {
                    dist = (dist / snap_step).round() * snap_step;
                }
                let parent_world =
                    parent.map_or(Mat4::IDENTITY, |p| self.editor.scene.world_matrix(p));
                if parent_world.determinant().abs() < 1e-8 {
                    return;
                }
                let local = parent_world
                    .inverse()
                    .transform_vector3(drag.axis_dir * dist);
                next.position = (Vec3::from_array(start.position) + local).to_array();
            }
            GizmoMode::Rotate => {
                let mut angle = if let Some(t) = drag.edge_tangent {
                    let d = cursor - drag.start_cursor;
                    Vec2::new(d.x, d.y).dot(t) * 0.01
                } else {
                    let (Some(h0), Some(h1)) = (
                        plane_hit(ro0, rd0, drag.origin, drag.axis_dir),
                        plane_hit(ro1, rd1, drag.origin, drag.axis_dir),
                    ) else {
                        return;
                    };
                    let (a, b) = (h0 - drag.origin, h1 - drag.origin);
                    if a.length_squared() < 1e-8 || b.length_squared() < 1e-8 {
                        return;
                    }
                    a.cross(b).dot(drag.axis_dir).atan2(a.dot(b))
                };
                if snap && snap_angle_rad > 0.0 {
                    angle = (angle / snap_angle_rad).round() * snap_angle_rad;
                }
                let delta = Quat::from_axis_angle(drag.axis_dir, angle);
                let parent_rot =
                    parent.map_or(Quat::IDENTITY, |p| self.editor.scene.world_rotation(p));
                next.set_rotation(parent_rot.inverse() * delta * parent_rot * start.rotation());
            }
            GizmoMode::Scale => {
                let Some(dist) = along() else { return };
                let factor = (1.0 + dist / drag.handle_len.max(1e-4)).max(0.01);
                for i in 0..3 {
                    if uniform || i == axis {
                        let mut s = start.scale[i] * factor;
                        if snap && snap_step > 0.0 {
                            s = (s / snap_step).round() * snap_step;
                        }
                        next.scale[i] = s.max(0.001);
                    }
                }
            }
            GizmoMode::None => return,
        }

        if !drag.undo_pushed {
            if cursor.distance(drag.start_cursor) < 1.0 {
                return;
            }
            self.editor.undo.push_snapshot(&self.editor.scene);
            if let Some(d) = self.drag.as_mut() {
                d.undo_pushed = true;
            }
        }
        if let Some(node) = self.editor.scene.nodes.iter_mut().find(|n| n.id == id) {
            node.transform = next;
        }
        self.mark_dirty();
    }

    pub(crate) fn node_world_matrix(&self, node_id: u64) -> Mat4 {
        let mut model = self.editor.scene.world_matrix(node_id);
        if self.editor.auto_spin_selected && self.editor.scene.selected_id == Some(node_id) {
            model *= Mat4::from_rotation_y(self.elapsed * 0.9);
        }
        model
    }

    pub(crate) fn world_aabb_from_local(model: Mat4, (bmin, bmax): (Vec3, Vec3)) -> (Vec3, Vec3) {
        let corners = [
            Vec3::new(bmin.x, bmin.y, bmin.z),
            Vec3::new(bmax.x, bmin.y, bmin.z),
            Vec3::new(bmin.x, bmax.y, bmin.z),
            Vec3::new(bmax.x, bmax.y, bmin.z),
            Vec3::new(bmin.x, bmin.y, bmax.z),
            Vec3::new(bmax.x, bmin.y, bmax.z),
            Vec3::new(bmin.x, bmax.y, bmax.z),
            Vec3::new(bmax.x, bmax.y, bmax.z),
        ];
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let wc = model.transform_point3(c);
            wmin = wmin.min(wc);
            wmax = wmax.max(wc);
        }
        (wmin, wmax)
    }

    pub(crate) fn focus_selection_or_origin(&mut self) {
        if let Some(node) = self.editor.scene.selected_node() {
            let model = self.node_world_matrix(node.id);
            let local_bounds = node
                .asset_path
                .as_deref()
                .and_then(|p| self.renderer.as_ref()?.mesh_bounds(asset_id_from_path(p)))
                .unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5)));
            let (wmin, wmax) = Self::world_aabb_from_local(model, local_bounds);
            let center = (wmin + wmax) * 0.5;
            let radius = ((wmax - wmin) * 0.5).length().max(0.5);
            self.camera.focus_on(center, radius);
        } else {
            self.camera.look_at(Vec3::ZERO);
        }
    }

    pub(crate) fn cycle_selection(&mut self, reverse: bool) {
        let count = self.editor.scene.nodes.len();
        if count == 0 {
            return;
        }
        let next_idx = match self.editor.scene.selected_id {
            None => {
                if reverse {
                    count - 1
                } else {
                    0
                }
            }
            Some(cur_id) => {
                let pos = self
                    .editor
                    .scene
                    .nodes
                    .iter()
                    .position(|n| n.id == cur_id)
                    .unwrap_or(0);
                if reverse {
                    pos.checked_sub(1).unwrap_or(count - 1)
                } else {
                    (pos + 1) % count
                }
            }
        };
        let next_id = self.editor.scene.nodes[next_idx].id;
        self.editor.scene.select_single(Some(next_id));
        self.editor.selected_file = None;
    }

    pub(crate) fn update_camera(&mut self, dt: f32) {
        let wants_keyboard = self
            .egui_overlay
            .as_ref()
            .map(|o| o.egui_ctx.wants_keyboard_input())
            .unwrap_or(false);

        if wants_keyboard || self.ctrl_held() {
            self.pending_mouse_delta = (0.0, 0.0);
            self.pending_scroll = 0.0;
            return;
        }

        if self.input.is_key_just_pressed(KeyCode::KeyF) {
            self.focus_selection_or_origin();
        }
        if self.input.is_key_just_pressed(KeyCode::Tab) {
            self.cycle_selection(self.shift_held());
        }
        if !self.right_dragging && self.drag.is_none() {
            if self.input.is_key_just_pressed(KeyCode::KeyW) {
                self.editor.gizmo_mode = GizmoMode::Move;
            }
            if self.input.is_key_just_pressed(KeyCode::KeyE) {
                self.editor.gizmo_mode = GizmoMode::Rotate;
            }
            if self.input.is_key_just_pressed(KeyCode::KeyR) {
                self.editor.gizmo_mode = GizmoMode::Scale;
            }
        }
        let target = self
            .editor
            .scene
            .selected_node()
            .map(|n| self.node_world_matrix(n.id).transform_point3(Vec3::ZERO))
            .unwrap_or(Vec3::ZERO);

        let (dx, dy) = self.pending_mouse_delta;
        if self.right_dragging && (dx.abs() > 0.0 || dy.abs() > 0.0) {
            let sens = 0.0032;
            if self.alt_held() {
                self.camera.orbit_around(target, -(dx as f32) * sens, -(dy as f32) * sens);
            } else {
                self.camera.yaw += (dx as f32) * sens;
                self.camera.pitch = (self.camera.pitch - (dy as f32) * sens).clamp(-1.45, 1.45);
            }
        } else if self.middle_dragging && (dx.abs() > 0.0 || dy.abs() > 0.0) {
            if self.alt_held() || self.shift_held() {
                let orbit_sens = 0.005;
                self.camera.orbit_around(
                    target,
                    -(dx as f32) * orbit_sens,
                    -(dy as f32) * orbit_sens,
                );
            } else {
                let pan_sens = 0.015;
                self.camera.pan(-(dx as f32) * pan_sens, (dy as f32) * pan_sens);
            }
        }
        self.pending_mouse_delta = (0.0, 0.0);

        if self.pending_scroll.abs() > 0.0 {
            let zoom_factor = if self.shift_held() { 0.25 } else { 0.12 };
            self.camera.zoom_toward(target, self.pending_scroll * zoom_factor);
            self.pending_scroll = 0.0;
        }

        let turn_speed = 1.8;
        if self.input.is_key_down(KeyCode::ArrowLeft) {
            self.camera.yaw -= turn_speed * dt;
        }
        if self.input.is_key_down(KeyCode::ArrowRight) {
            self.camera.yaw += turn_speed * dt;
        }
        if self.input.is_key_down(KeyCode::ArrowUp) {
            self.camera.pitch = (self.camera.pitch + turn_speed * dt).clamp(-1.45, 1.45);
        }
        if self.input.is_key_down(KeyCode::ArrowDown) {
            self.camera.pitch = (self.camera.pitch - turn_speed * dt).clamp(-1.45, 1.45);
        }

        let forward = self.camera.forward().normalize_or_zero();
        let right = self.camera.right().normalize_or_zero();

        let mut move_dir = Vec3::ZERO;
        let flying = self.right_dragging;
        let held = |k: KeyCode| flying && self.input.is_key_down(k);
        if held(KeyCode::KeyW) {
            move_dir += forward;
        }
        if held(KeyCode::KeyS) {
            move_dir -= forward;
        }
        if held(KeyCode::KeyD) {
            move_dir += right;
        }
        if held(KeyCode::KeyA) {
            move_dir -= right;
        }
        if held(KeyCode::KeyC) {
            move_dir += Vec3::Y;
        }
        if held(KeyCode::KeyZ) {
            move_dir -= Vec3::Y;
        }

        let speed = if self.shift_held() { 20.0 } else { 8.0 };
        if move_dir.length_squared() > 0.0 {
            self.camera.position += move_dir.normalize() * speed * dt;
        }
    }

    pub(crate) fn ray_hit_distance(
        ray_origin_world: Vec3,
        ray_dir_world: Vec3,
        model: Mat4,
        local_bounds: (Vec3, Vec3),
    ) -> Option<f32> {
        if model.determinant().abs() < 1e-10 {
            return None;
        }
        let inv = model.inverse();
        let ray_origin = inv.transform_point3(ray_origin_world);
        let ray_dir = inv.transform_vector3(ray_dir_world);
        let bmin = local_bounds.0 - Vec3::splat(0.01);
        let bmax = local_bounds.1 + Vec3::splat(0.01);

        let mut tmin = f32::NEG_INFINITY;
        let mut tmax = f32::INFINITY;
        for axis in 0..3 {
            let (o, d) = (ray_origin[axis], ray_dir[axis]);
            if d.abs() < 1e-8 {
                if o < bmin[axis] || o > bmax[axis] {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t1 = (bmin[axis] - o) * inv_d;
                let mut t2 = (bmax[axis] - o) * inv_d;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            }
        }
        if tmax < 0.0 {
            return None;
        }
        Some(if tmin >= 0.0 { tmin } else { tmax })
    }

    pub(crate) fn pick_node(&self, ro: Vec3, rd: Vec3) -> Option<u64> {
        let renderer = self.renderer.as_ref()?;
        self.editor
            .scene
            .nodes
            .iter()
            .filter(|n| n.visible)
            .filter_map(|n| {
                let mesh_id = asset_id_from_path(n.asset_path.as_deref()?);
                let model = self.node_world_matrix(n.id);
                let dist = renderer.raycast_mesh(mesh_id, model, ro, rd)?;
                Some((n.id, dist))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
    }

    pub(crate) fn pointer_points(&self) -> egui::Pos2 {
        let ppp = self
            .egui_overlay
            .as_ref()
            .map(|o| o.egui_ctx.pixels_per_point())
            .unwrap_or(1.0);
        egui::pos2(
            self.input.mouse_pos.0 as f32 / ppp,
            self.input.mouse_pos.1 as f32 / ppp,
        )
    }

    pub(crate) fn cursor_ray_world(&self, cursor: egui::Pos2, vp_rect: egui::Rect) -> Option<(Vec3, Vec3)> {
        if !vp_rect.contains(cursor) {
            return None;
        }
        self.ray_through(cursor, vp_rect)
    }

    pub(crate) fn ray_through(&self, cursor: egui::Pos2, vp_rect: egui::Rect) -> Option<(Vec3, Vec3)> {
        let w = vp_rect.width().max(1.0);
        let h = vp_rect.height().max(1.0);
        let (x, y) = (cursor.x, cursor.y);
        let ndc_x = ((x - vp_rect.min.x) / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((y - vp_rect.min.y) / h) * 2.0;

        let forward = self.camera.forward().normalize_or_zero();
        let right = self.camera.right().normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let aspect = w / h;
        let half_tan = (self.camera.fov_y_rad * 0.5).tan();

        let dir = (forward
            + right * (ndc_x * aspect * half_tan)
            + up * (ndc_y * half_tan))
            .normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        Some((self.camera.position, dir))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_drag_finds_point_under_cursor() {
        let ro = Vec3::new(2.0, 3.0, 8.0);
        let target = Vec3::new(1.5, 0.0, 0.0);
        let t = axis_param(Vec3::ZERO, Vec3::X, ro, (target - ro).normalize()).unwrap();
        assert!((t - 1.5).abs() < 1e-4, "{t}");
        assert!(axis_param(Vec3::ZERO, Vec3::Z, ro, -Vec3::Z).is_none());
    }
}
