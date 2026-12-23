use wgpu::util::DeviceExt;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::num::NonZeroU64;
use std::sync::Arc;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlendState, Buffer, BufferAddress, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor,
    CompareFunction, DepthBiasState, DepthStencilState, Device, DeviceDescriptor, Extent3d,
    Features, FragmentState, FrontFace, Instance, InstanceDescriptor, Limits, LoadOp, MultisampleState,
    Operations, PipelineCompilationOptions, PipelineLayoutDescriptor, PolygonMode, PowerPreference,
    PresentMode, PrimitiveState, PrimitiveTopology, Queue, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState,
    StoreOp, Surface, SurfaceConfiguration, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, TextureViewDescriptor, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexState, VertexStepMode,
};
use winit::window::Window;

use crate::camera::Camera3D;
use crate::mesh::{
    build_cube_geometry, build_cylinder_geometry, build_plane_geometry, build_sphere_geometry,
    compute_mesh_bounds, MeshGpu, MeshVertex, RenderableMesh, BUILTIN_CUBE_MESH_ID,
    BUILTIN_CYLINDER_MESH_ID, BUILTIN_PLANE_MESH_ID, BUILTIN_SPHERE_MESH_ID, DEFAULT_MATERIAL_ID,
};

pub const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
pub const SAMPLE_COUNT: u32 = 4;
const MASK_FORMAT: TextureFormat = TextureFormat::R8Unorm;
const MAX_MESH_RENDERABLES: usize = 256;
const SHADER_SRC: &str = include_str!("shaders.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GizmoMode {
    Move,
    Rotate,
    Scale,
}

#[derive(Clone, Copy, Debug)]
pub struct SceneGizmo3D {
    pub origin: Vec3,
    pub mode: GizmoMode,
    pub screen_size_fraction: f32,
    pub hovered_axis: Option<usize>,
    pub active_axis: Option<usize>,
    pub axes: [Vec3; 3],
}

pub fn gizmo_world_scale(camera: &Camera3D, origin: Vec3, viewport_h_px: f32) -> f32 {
    compute_constant_screen_scale(camera, origin, viewport_h_px, GIZMO_SCREEN_FRACTION)
}

pub const GIZMO_SCREEN_FRACTION: f32 = 0.14;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlaneVertex {
    position: [f32; 3],
}

impl PlaneVertex {
    const ATTRIBUTES: [VertexAttribute; 1] = [VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: VertexFormat::Float32x3,
    }];

    fn layout() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<PlaneVertex>() as BufferAddress,
            step_mode: VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GizmoVertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

impl GizmoVertex {
    const ATTRIBUTES: [VertexAttribute; 2] = [
        VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: VertexFormat::Float32x2,
        },
        VertexAttribute {
            offset: 8,
            shader_location: 1,
            format: VertexFormat::Float32x4,
        },
    ];

    fn layout() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<GizmoVertex>() as BufferAddress,
            step_mode: VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

use engine_core::{EnvironmentSettings, MaterialData};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos_and_fade: [f32; 4],
    sun_dir_and_energy: [f32; 4],
    sun_color_and_pad: [f32; 4],
    ambient_color_and_energy: [f32; 4],
    shadow_params: [f32; 4],
}

fn light_view_proj_matrix(camera_pos: Vec3, sun_dir: Vec3) -> Mat4 {
    let center = Vec3::new(camera_pos.x, 0.0, camera_pos.z);
    let up = if sun_dir.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
    let view = Mat4::look_at_rh(center + sun_dir * 40.0, center, up);
    let proj = Mat4::orthographic_rh(-16.0, 16.0, -16.0, 16.0, 1.0, 90.0);
    proj * view
}

#[derive(Default, Clone, Copy)]
pub struct MaterialTextures<'b> {
    pub albedo: Option<(u32, u32, &'b [u8])>,
    pub metallic: Option<(u32, u32, &'b [u8])>,
    pub roughness: Option<(u32, u32, &'b [u8])>,
    pub emission: Option<(u32, u32, &'b [u8])>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    albedo_and_use_tex: [f32; 4],
    metallic_roughness_em_energy: [f32; 4],
    emission_and_pad: [f32; 4],
    uv_scale_offset: [f32; 4],
}

pub struct MaterialGpu {
    pub uniform_buffer: Buffer,
    pub bind_group: BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyUniform {
    inv_view_proj: [[f32; 4]; 4],
    sky_top: [f32; 4],
    sky_horizon: [f32; 4],
    ground_horizon: [f32; 4],
    ground_bottom: [f32; 4],
    sun_dir_and_curve: [f32; 4],
    sun_color_and_energy: [f32; 4],
}

fn sun_direction_from_angles(azimuth_deg: f32, elevation_deg: f32) -> Vec3 {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let cos_el = el.cos();
    Vec3::new(cos_el * az.sin(), el.sin(), cos_el * az.cos()).normalize()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ModelUniform {
    model: [[f32; 4]; 4],
}

fn push_tri_2d(out: &mut Vec<GizmoVertex>, a: [f32; 2], b: [f32; 2], c: [f32; 2], col: [f32; 4]) {
    out.push(GizmoVertex { position: a, color: col });
    out.push(GizmoVertex { position: b, color: col });
    out.push(GizmoVertex { position: c, color: col });
}

fn push_thick_segment_2d(
    out: &mut Vec<GizmoVertex>,
    a: [f32; 2],
    b: [f32; 2],
    half_thick_x: f32,
    half_thick_y: f32,
    col: [f32; 4],
) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-6 {
        return;
    }
    let nx = (-dy / len) * half_thick_x;
    let ny = (dx / len) * half_thick_y;

    let p0 = [a[0] + nx, a[1] + ny];
    let p1 = [b[0] + nx, b[1] + ny];
    let p2 = [b[0] - nx, b[1] - ny];
    let p3 = [a[0] - nx, a[1] - ny];

    push_tri_2d(out, p0, p1, p2, col);
    push_tri_2d(out, p0, p2, p3, col);
}

fn push_disc_2d(
    out: &mut Vec<GizmoVertex>,
    center: [f32; 2],
    rx: f32,
    ry: f32,
    col: [f32; 4],
    segments: usize,
) {
    for i in 0..segments {
        let a0 = (i as f32 / segments as f32) * TAU;
        let a1 = ((i + 1) as f32 / segments as f32) * TAU;
        let p0 = [center[0] + a0.cos() * rx, center[1] + a0.sin() * ry];
        let p1 = [center[0] + a1.cos() * rx, center[1] + a1.sin() * ry];
        push_tri_2d(out, center, p0, p1, col);
    }
}

fn push_box_2d(
    out: &mut Vec<GizmoVertex>,
    center: [f32; 2],
    hx: f32,
    hy: f32,
    col: [f32; 4],
) {
    let p0 = [center[0] - hx, center[1] - hy];
    let p1 = [center[0] + hx, center[1] - hy];
    let p2 = [center[0] + hx, center[1] + hy];
    let p3 = [center[0] - hx, center[1] + hy];
    push_tri_2d(out, p0, p1, p2, col);
    push_tri_2d(out, p0, p2, p3, col);
}

fn push_glyph_strokes_2d(
    out: &mut Vec<GizmoVertex>,
    ch: char,
    center: [f32; 2],
    w: f32,
    h: f32,
    thick_x: f32,
    thick_y: f32,
    col: [f32; 4],
) {
    let hw = w * 0.5;
    let hh = h * 0.5;
    let l = center[0] - hw;
    let r = center[0] + hw;
    let t = center[1] + hh;
    let b = center[1] - hh;

    match ch {
        'X' => {
            push_thick_segment_2d(out, [l, t], [r, b], thick_x, thick_y, col);
            push_thick_segment_2d(out, [r, t], [l, b], thick_x, thick_y, col);
        }
        'Y' => {
            push_thick_segment_2d(out, [l, t], [center[0], center[1]], thick_x, thick_y, col);
            push_thick_segment_2d(out, [r, t], [center[0], center[1]], thick_x, thick_y, col);
            push_thick_segment_2d(out, [center[0], center[1]], [center[0], b], thick_x, thick_y, col);
        }
        'Z' => {
            push_thick_segment_2d(out, [l, t], [r, t], thick_x, thick_y, col);
            push_thick_segment_2d(out, [r, t], [l, b], thick_x, thick_y, col);
            push_thick_segment_2d(out, [l, b], [r, b], thick_x, thick_y, col);
        }
        _ => {}
    }
}

struct AxisKnob {
    pos_view: Vec3,
    screen_xy: [f32; 2],
    is_positive: bool,
    bright_col: [f32; 4],
    dark_col: [f32; 4],
    letter: Option<char>,
}

fn build_axis_gizmo_vertices_in_rect(
    camera: &Camera3D,
    viewport_px: [f32; 4],
    window_px: [f32; 2],
) -> Vec<GizmoVertex> {
    let [vx, vy, vw, _vh] = viewport_px;
    let mut verts = Vec::with_capacity(900);
    let center_px_x = (vx + vw - 92.0).max(vx + 64.0);
    let center_px_y = (vy + 68.0).max(vy + 64.0);
    let arm_px = 34.0_f32;
    let win_w = window_px[0].max(1.0);
    let win_h = window_px[1].max(1.0);

    let to_screen = |v: Vec3| -> [f32; 2] {
        let px = center_px_x + v.x * arm_px;
        let py = center_px_y - v.y * arm_px;
        [(px / win_w) * 2.0 - 1.0, 1.0 - (py / win_h) * 2.0]
    };

    let specs: [(Vec3, bool, [f32; 4], [f32; 4], Option<char>); 6] = [
        (Vec3::X, true, [0.92, 0.24, 0.34, 1.0], [0.46, 0.11, 0.16, 1.0], Some('X')),
        (Vec3::NEG_X, false, [0.92, 0.24, 0.34, 1.0], [0.46, 0.11, 0.16, 1.0], None),
        (Vec3::Y, true, [0.54, 0.88, 0.14, 1.0], [0.24, 0.42, 0.06, 1.0], Some('Y')),
        (Vec3::NEG_Y, false, [0.54, 0.88, 0.14, 1.0], [0.24, 0.42, 0.06, 1.0], None),
        (Vec3::Z, true, [0.24, 0.58, 0.96, 1.0], [0.10, 0.26, 0.48, 1.0], Some('Z')),
        (Vec3::NEG_Z, false, [0.24, 0.58, 0.96, 1.0], [0.10, 0.26, 0.48, 1.0], None),
    ];

    let cam_forward = camera.forward().normalize_or_zero();
    let cam_right = camera.right().normalize_or_zero();
    let cam_up = cam_right.cross(cam_forward).normalize_or_zero();

    let mut knobs: Vec<AxisKnob> = specs
        .iter()
        .map(|(dir, is_pos, bright, dark, letter)| {
            let pv = Vec3::new(dir.dot(cam_right), dir.dot(cam_up), -dir.dot(cam_forward));
            AxisKnob {
                pos_view: pv,
                screen_xy: to_screen(pv),
                is_positive: *is_pos,
                bright_col: *bright,
                dark_col: *dark,
                letter: *letter,
            }
        })
        .collect();

    knobs.sort_by(|a, b| {
        a.pos_view
            .z
            .partial_cmp(&b.pos_view.z)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let px_to_ndc = |px: f32, py: f32| -> [f32; 2] { [(px / win_w) * 2.0 - 1.0, 1.0 - (py / win_h) * 2.0] };
    let center_ndc = px_to_ndc(center_px_x, center_px_y);
    let px_radius_ndc = |r_px: f32| -> [f32; 2] { [(r_px / win_w) * 2.0, (r_px / win_h) * 2.0] };

    let cap_r = px_radius_ndc(3.0);
    push_disc_2d(&mut verts, center_ndc, cap_r[0], cap_r[1], [0.72, 0.76, 0.84, 0.95], 16);

    let stem_r = px_radius_ndc(1.2);
    let outer_r = px_radius_ndc(8.5);
    let inner_r = px_radius_ndc(5.0);
    let glyph_r = px_radius_ndc(5.2);
    let glyph_stroke = px_radius_ndc(1.1);
    for k in &knobs {
        let stem_col = if k.is_positive { k.bright_col } else { k.dark_col };
        push_thick_segment_2d(&mut verts, center_ndc, k.screen_xy, stem_r[0], stem_r[1], stem_col);

        if k.is_positive {
            push_disc_2d(&mut verts, k.screen_xy, outer_r[0], outer_r[1], k.bright_col, 24);
            if let Some(ch) = k.letter {
                push_glyph_strokes_2d(
                    &mut verts,
                    ch,
                    k.screen_xy,
                    glyph_r[0],
                    glyph_r[1],
                    glyph_stroke[0],
                    glyph_stroke[1],
                    [0.14, 0.06, 0.08, 1.0],
                );
            }
        } else {
            push_disc_2d(&mut verts, k.screen_xy, outer_r[0], outer_r[1], k.bright_col, 24);
            push_disc_2d(&mut verts, k.screen_xy, inner_r[0], inner_r[1], k.dark_col, 20);
        }
    }
    verts
}

fn compute_constant_screen_scale(
    camera: &Camera3D,
    origin: Vec3,
    viewport_h_px: f32,
    screen_fraction: f32,
) -> f32 {
    let dist = (origin - camera.position).length().max(0.05);
    let half_tan = (camera.fov_y_rad * 0.5).tan().max(0.05);
    let world_height_at_dist = 2.0 * dist * half_tan;
    let frac = screen_fraction.clamp(0.04, 0.45);
    let vh = viewport_h_px.max(1.0);
    (world_height_at_dist * frac).max(12.0 * world_height_at_dist / vh)
}

fn project_world_to_ndc(view_proj: Mat4, p: Vec3) -> Option<[f32; 2]> {
    let clip: Vec4 = view_proj * p.extend(1.0);
    if clip.w <= 0.0001 {
        return None;
    }
    Some([clip.x / clip.w, clip.y / clip.w])
}

fn ndc_to_full_window_ndc(
    ndc: [f32; 2],
    viewport_px: [f32; 4],
    window_px: [f32; 2],
) -> [f32; 2] {
    let [vx, vy, vw, vh] = viewport_px;
    let win_w = window_px[0].max(1.0);
    let win_h = window_px[1].max(1.0);
    let px = vx + (ndc[0] * 0.5 + 0.5) * vw;
    let py = vy + (0.5 - ndc[1] * 0.5) * vh;
    [(px / win_w) * 2.0 - 1.0, 1.0 - (py / win_h) * 2.0]
}

fn highlight_color(col: [f32; 4], is_highlighted: bool) -> [f32; 4] {
    if !is_highlighted {
        return col;
    }
    [
        (col[0] * 1.35 + 0.18).min(1.0),
        (col[1] * 1.35 + 0.18).min(1.0),
        (col[2] * 1.35 + 0.18).min(1.0),
        1.0,
    ]
}

fn push_world_segment_2d(
    out: &mut Vec<GizmoVertex>,
    view_proj: Mat4,
    a: Vec3,
    b: Vec3,
    half_thick_ndc: [f32; 2],
    col: [f32; 4],
) {
    if let (Some(sa), Some(sb)) = (project_world_to_ndc(view_proj, a), project_world_to_ndc(view_proj, b)) {
        push_thick_segment_2d(out, sa, sb, half_thick_ndc[0], half_thick_ndc[1], col);
    }
}

fn push_world_circle_ring(
    out: &mut Vec<GizmoVertex>,
    view_proj: Mat4,
    center: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    radius: f32,
    segments: usize,
    half_thick_ndc: [f32; 2],
    col: [f32; 4],
) {
    let mut prev: Option<[f32; 2]> = None;
    let mut first: Option<[f32; 2]> = None;

    for i in 0..segments {
        let theta = (i as f32 / segments as f32) * TAU;
        let pt = center + (u_axis * theta.cos() + v_axis * theta.sin()) * radius;
        if let Some(s) = project_world_to_ndc(view_proj, pt) {
            if i == 0 {
                first = Some(s);
            }
            if let Some(p) = prev {
                push_thick_segment_2d(out, p, s, half_thick_ndc[0], half_thick_ndc[1], col);
            }
            prev = Some(s);
        } else {
            prev = None;
        }
    }

    if let (Some(p), Some(f)) = (prev, first) {
        push_thick_segment_2d(out, p, f, half_thick_ndc[0], half_thick_ndc[1], col);
    }
}

fn push_world_arrow_tip(
    out: &mut Vec<GizmoVertex>,
    view_proj: Mat4,
    _origin: Vec3,
    axis: Vec3,
    tip_pos: Vec3,
    head_len: f32,
    head_radius: f32,
    col: [f32; 4],
) {
    let ref_up = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let side1 = axis.cross(ref_up).normalize_or_zero();
    let side2 = axis.cross(side1).normalize_or_zero();
    let base = tip_pos - axis * head_len;

    let n_cone = 12;
    for i in 0..n_cone {
        let a0 = (i as f32 / n_cone as f32) * TAU;
        let a1 = ((i + 1) as f32 / n_cone as f32) * TAU;
        let p0 = base + (side1 * a0.cos() + side2 * a0.sin()) * head_radius;
        let p1 = base + (side1 * a1.cos() + side2 * a1.sin()) * head_radius;
        if let (Some(s_tip), Some(s0), Some(s1)) = (
            project_world_to_ndc(view_proj, tip_pos),
            project_world_to_ndc(view_proj, p0),
            project_world_to_ndc(view_proj, p1),
        ) {
            push_tri_2d(out, s_tip, s0, s1, col);
        }
    }
}

fn build_scene_gizmo_vertices(
    camera: &Camera3D,
    view_proj: Mat4,
    gizmo: SceneGizmo3D,
    viewport_px: [f32; 4],
    window_px: [f32; 2],
) -> Vec<GizmoVertex> {
    let mut out = Vec::with_capacity(2048);
    let [_vx, _vy, vw, vh] = viewport_px;

    let px_thick_ndc = |px: f32| -> [f32; 2] {
        [(px / vw.max(1.0)) * 2.0, (px / vh.max(1.0)) * 2.0]
    };

    let scale = compute_constant_screen_scale(camera, gizmo.origin, vh, gizmo.screen_size_fraction);
    let stem_thick = px_thick_ndc(1.6);
    let ring_thick = px_thick_ndc(2.1);

    let col_x = [0.95, 0.24, 0.34, 1.0];
    let col_y = [0.56, 0.90, 0.14, 1.0];
    let col_z = [0.22, 0.58, 0.98, 1.0];
    let col_center = [0.22, 0.92, 0.98, 1.0];
    let col_outer = [0.85, 0.88, 0.93, 0.72];

    let [ax, ay, az] = gizmo.axes;
    let axes = [
        (ax, ay, az, col_x),
        (ay, az, ax, col_y),
        (az, ax, ay, col_z),
    ];

    match gizmo.mode {
        GizmoMode::Move => {
            let arm_len = scale * 0.95;
            let head_len = scale * 0.22;
            let head_rad = scale * 0.065;
            for (axis_idx, (dir, _u, _v, base_col)) in axes.iter().enumerate() {
                let is_hi = gizmo.hovered_axis == Some(axis_idx) || gizmo.active_axis == Some(axis_idx);
                let col = highlight_color(*base_col, is_hi);
                let end = gizmo.origin + *dir * arm_len;
                push_world_segment_2d(out.as_mut(), view_proj, gizmo.origin, end, stem_thick, col);
                push_world_arrow_tip(
                    &mut out,
                    view_proj,
                    gizmo.origin,
                    *dir,
                    end,
                    head_len,
                    head_rad,
                    col,
                );
            }
            if let Some(c_ndc) = project_world_to_ndc(view_proj, gizmo.origin) {
                let b = px_thick_ndc(4.2);
                push_box_2d(&mut out, c_ndc, b[0], b[1], col_center);
            }
        }
        GizmoMode::Rotate => {
            let ring_radius = scale * 0.85;
            for (axis_idx, (_dir, u, v, base_col)) in axes.iter().enumerate() {
                if let Some(active) = gizmo.active_axis {
                    if active != axis_idx {
                        continue;
                    }
                }
                let is_hi = gizmo.hovered_axis == Some(axis_idx) || gizmo.active_axis == Some(axis_idx);
                let col = highlight_color(*base_col, is_hi);
                push_world_circle_ring(
                    &mut out,
                    view_proj,
                    gizmo.origin,
                    *u,
                    *v,
                    ring_radius,
                    56,
                    ring_thick,
                    col,
                );
            }
            if gizmo.active_axis.is_none() {
                let cam_fwd = camera.forward().normalize_or_zero();
                let cam_right = camera.right().normalize_or_zero();
                let cam_up = cam_right.cross(cam_fwd).normalize_or_zero();
                push_world_circle_ring(
                    &mut out,
                    view_proj,
                    gizmo.origin,
                    cam_right,
                    cam_up,
                    ring_radius * 1.14,
                    64,
                    px_thick_ndc(1.3),
                    col_outer,
                );
            }
            if let Some(c_ndc) = project_world_to_ndc(view_proj, gizmo.origin) {
                let b = px_thick_ndc(3.5);
                push_box_2d(&mut out, c_ndc, b[0], b[1], col_center);
            }
        }
        GizmoMode::Scale => {
            let arm_len = scale * 0.95;
            for (axis_idx, (dir, _u, _v, base_col)) in axes.iter().enumerate() {
                let is_hi = gizmo.hovered_axis == Some(axis_idx) || gizmo.active_axis == Some(axis_idx);
                let col = highlight_color(*base_col, is_hi);
                let end = gizmo.origin + *dir * arm_len;
                push_world_segment_2d(out.as_mut(), view_proj, gizmo.origin, end, stem_thick, col);
                if let Some(e_ndc) = project_world_to_ndc(view_proj, end) {
                    let h = px_thick_ndc(4.5);
                    push_box_2d(&mut out, e_ndc, h[0], h[1], col);
                }
            }
            if let Some(c_ndc) = project_world_to_ndc(view_proj, gizmo.origin) {
                let b = px_thick_ndc(4.5);
                push_box_2d(&mut out, c_ndc, b[0], b[1], col_center);
            }
        }
    }

    for v in &mut out {
        v.position = ndc_to_full_window_ndc(v.position, viewport_px, window_px);
    }

    out
}

fn create_depth_texture(device: &Device, width: u32, height: u32) -> TextureView {
    let desc = TextureDescriptor {
        label: Some("Depth Texture"),
        size: Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: SAMPLE_COUNT,
        dimension: TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    };
    device
        .create_texture(&desc)
        .create_view(&TextureViewDescriptor::default())
}

struct OutlineTargets {
    msaa_view: TextureView,
    resolved_view: TextureView,
    bind_group: BindGroup,
}

fn create_outline_targets(
    device: &Device,
    width: u32,
    height: u32,
    layout: &BindGroupLayout,
) -> OutlineTargets {
    let make = |sample_count: u32, usage: TextureUsages| {
        device
            .create_texture(&TextureDescriptor {
                label: Some("Outline Mask"),
                size: Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: TextureDimension::D2,
                format: MASK_FORMAT,
                usage,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    };
    let msaa_view = make(SAMPLE_COUNT, TextureUsages::RENDER_ATTACHMENT);
    let resolved_view = make(
        1,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
    );
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Outline Mask Bind Group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&resolved_view),
        }],
    });
    OutlineTargets {
        msaa_view,
        resolved_view,
        bind_group,
    }
}

fn create_msaa_color_texture(
    device: &Device,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> TextureView {
    let desc = TextureDescriptor {
        label: Some("MSAA Color Texture"),
        size: Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: SAMPLE_COUNT,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    };
    device
        .create_texture(&desc)
        .create_view(&TextureViewDescriptor::default())
}

pub struct Renderer<'a> {
    pub surface: Surface<'a>,
    pub device: Device,
    pub queue: Queue,
    pub config: SurfaceConfiguration,
    msaa_view: TextureView,
    depth_view: TextureView,
    camera_buffer: Buffer,
    camera_bind_group: BindGroup,
    model_bind_group_layout: BindGroupLayout,
    mesh_model_buffer: Buffer,
    mesh_model_bind_group: BindGroup,
    mesh_model_stride: u64,
    mesh_model_capacity: usize,
    outline_model_buffer: Buffer,
    outline_model_bind_group: BindGroup,
    mask_pipeline: RenderPipeline,
    outline_pipeline: RenderPipeline,
    outline_bind_group_layout: BindGroupLayout,
    outline_targets: OutlineTargets,
    grid_model_buffer: Buffer,
    grid_model_bind_group: BindGroup,
    mesh_pipeline: RenderPipeline,
    pub meshes: HashMap<u64, MeshGpu>,
    grid_pipeline: RenderPipeline,
    grid_vertex_buffer: Buffer,
    grid_index_buffer: Buffer,
    grid_index_count: u32,
    gizmo_2d_pipeline: RenderPipeline,
    gizmo_2d_vertex_buffer: Buffer,
    gizmo_2d_capacity: usize,
    pub grid_fade_distance: f32,
    sky_buffer: Buffer,
    sky_bind_group: BindGroup,
    sky_pipeline: RenderPipeline,
    shadow_view: TextureView,
    shadow_bind_group: BindGroup,
    shadow_pipeline: RenderPipeline,
    material_bind_group_layout: BindGroupLayout,
    albedo_sampler: wgpu::Sampler,
    default_white_view: TextureView,
    materials: HashMap<u64, MaterialGpu>,
}

impl<'a> Renderer<'a> {
    pub fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = Instance::new(InstanceDescriptor::default());
        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("failed to create surface: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no suitable GPU adapter found".to_string())?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &DeviceDescriptor {
                label: Some("Rustic Device"),
                required_features: Features::empty(),
                required_limits: Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .map_err(|e| format!("failed to create GPU device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&PresentMode::Mailbox) {
            PresentMode::Mailbox
        } else {
            PresentMode::Fifo
        };
        let alpha_mode = caps.alpha_modes[0];

        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let msaa_view = create_msaa_color_texture(&device, width, height, format);
        let depth_view = create_depth_texture(&device, width, height);

        let camera_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Camera Bind Group Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let model_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Model Bind Group Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ModelUniform>() as u64),
                },
                count: None,
            }],
        });

        let camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Camera Uniform Buffer"),
            size: std::mem::size_of::<CameraUniform>() as BufferAddress,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let model_size = std::mem::size_of::<ModelUniform>() as u64;
        let mesh_model_stride = model_size.div_ceil(align) * align;
        let mesh_model_capacity = MAX_MESH_RENDERABLES;

        let mesh_model_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Dynamic Mesh Model Buffer"),
            size: mesh_model_stride * mesh_model_capacity as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mesh_model_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Dynamic Mesh Model Bind Group"),
            layout: &model_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &mesh_model_buffer,
                    offset: 0,
                    size: NonZeroU64::new(model_size),
                }),
            }],
        });

        let outline_model_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Outline Model Buffer"),
            size: model_size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let outline_model_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Outline Model Bind Group"),
            layout: &model_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: outline_model_buffer.as_entire_binding(),
            }],
        });

        let grid_model_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Grid Model Buffer"),
            size: model_size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grid_model_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Grid Model Bind Group"),
            layout: &model_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: grid_model_buffer.as_entire_binding(),
            }],
        });

        let shader_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Engine Shaders"),
            source: ShaderSource::Wgsl(SHADER_SRC.into()),
        });

        let sky_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Sky Bind Group Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let sky_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Sky Uniform Buffer"),
            size: std::mem::size_of::<SkyUniform>() as BufferAddress,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sky_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Sky Bind Group"),
            layout: &sky_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: sky_buffer.as_entire_binding(),
            }],
        });

        let msaa_state = MultisampleState {
            count: SAMPLE_COUNT,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let sky_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Sky Pipeline Layout"),
            bind_group_layouts: &[&sky_bind_group_layout],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&sky_pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_sky"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: CompareFunction::Always,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        let shadow_texture = device.create_texture(&TextureDescriptor {
            label: Some("Sun Shadow Map"),
            size: Extent3d {
                width: 4096,
                height: 4096,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Comparison Sampler"),
            compare: Some(CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Shadow Bind Group Layout"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            });
        let shadow_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Shadow Bind Group"),
            layout: &shadow_bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let material_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Material Bind Group Layout"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        let albedo_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Albedo Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let white_tex = device.create_texture(&TextureDescriptor {
            label: Some("Default White Texture"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &white_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let default_white_view = white_tex.create_view(&TextureViewDescriptor::default());

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Engine Pipeline Layout"),
            bind_group_layouts: &[&camera_bind_group_layout, &model_bind_group_layout],
            push_constant_ranges: &[],
        });

        let mesh_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Mesh Pipeline Layout"),
            bind_group_layouts: &[
                &camera_bind_group_layout,
                &model_bind_group_layout,
                &shadow_bind_group_layout,
                &material_bind_group_layout,
            ],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Shadow Map Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_shadow"),
                buffers: &[MeshVertex::layout()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: CompareFunction::LessEqual,
                stencil: StencilState::default(),
                bias: DepthBiasState {
                    constant: 1,
                    slope_scale: 1.2,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mesh_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Mesh Pipeline"),
            layout: Some(&mesh_pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_mesh"),
                buffers: &[MeshVertex::layout()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_mesh"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        let mask_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Outline Mask Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_mask"),
                buffers: &[MeshVertex::layout()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_mask"),
                targets: &[Some(ColorTargetState {
                    format: MASK_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        let outline_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Outline Bind Group Layout"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

        let outline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Outline Pipeline Layout"),
            bind_group_layouts: &[&outline_bind_group_layout],
            push_constant_ranges: &[],
        });

        let outline_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Outline Composite Pipeline"),
            layout: Some(&outline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_outline"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_outline"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let outline_targets =
            create_outline_targets(&device, width, height, &outline_bind_group_layout);

        let mut meshes = HashMap::new();
        let (cube_verts, cube_indices) = build_cube_geometry();
        meshes.insert(
            BUILTIN_CUBE_MESH_ID,
            Self::upload_mesh(&device, &queue, &cube_verts, &cube_indices),
        );

        let (sphere_verts, sphere_indices) = build_sphere_geometry(20, 32);
        meshes.insert(
            BUILTIN_SPHERE_MESH_ID,
            Self::upload_mesh(&device, &queue, &sphere_verts, &sphere_indices),
        );

        let (plane_verts, plane_indices) = build_plane_geometry();
        meshes.insert(
            BUILTIN_PLANE_MESH_ID,
            Self::upload_mesh(&device, &queue, &plane_verts, &plane_indices),
        );

        let (cyl_verts, cyl_indices) = build_cylinder_geometry(28);
        meshes.insert(
            BUILTIN_CYLINDER_MESH_ID,
            Self::upload_mesh(&device, &queue, &cyl_verts, &cyl_indices),
        );

        let grid_extent = 2500.0_f32;
        let grid_verts = [
            PlaneVertex { position: [-grid_extent, 0.0, -grid_extent] },
            PlaneVertex { position: [grid_extent, 0.0, -grid_extent] },
            PlaneVertex { position: [grid_extent, 0.0, grid_extent] },
            PlaneVertex { position: [-grid_extent, 0.0, grid_extent] },
        ];
        let grid_indices: [u16; 6] = [0, 2, 1, 0, 3, 2];

        let grid_vertex_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Grid Vertex Buffer"),
            size: std::mem::size_of_val(&grid_verts) as BufferAddress,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&grid_vertex_buffer, 0, bytemuck::bytes_of(&grid_verts));

        let grid_index_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Grid Index Buffer"),
            size: std::mem::size_of_val(&grid_indices) as BufferAddress,
            usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&grid_index_buffer, 0, bytemuck::bytes_of(&grid_indices));

        let grid_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Grid Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_grid"),
                buffers: &[PlaneVertex::layout()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_grid"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        let gizmo_2d_capacity = 8192;
        let gizmo_2d_vertex_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("2D Axis & Scene Gizmo Buffer"),
            size: (gizmo_2d_capacity * std::mem::size_of::<GizmoVertex>()) as BufferAddress,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let gizmo_2d_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("2D Axis & Scene Gizmo Layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let gizmo_2d_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("2D Axis & Scene Gizmo Pipeline"),
            layout: Some(&gizmo_2d_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vs_gizmo_2d"),
                buffers: &[GizmoVertex::layout()],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fs_gizmo_2d"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: CompareFunction::Always,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        let mut renderer = Self {
            surface,
            device,
            queue,
            config,
            msaa_view,
            depth_view,
            camera_buffer,
            camera_bind_group,
            model_bind_group_layout,
            mesh_model_buffer,
            mesh_model_bind_group,
            mesh_model_stride,
            mesh_model_capacity,
            outline_model_buffer,
            outline_model_bind_group,
            mask_pipeline,
            outline_pipeline,
            outline_bind_group_layout,
            outline_targets,
            grid_model_buffer,
            grid_model_bind_group,
            mesh_pipeline,
            meshes,
            grid_pipeline,
            grid_vertex_buffer,
            grid_index_buffer,
            grid_index_count: grid_indices.len() as u32,
            gizmo_2d_pipeline,
            gizmo_2d_vertex_buffer,
            gizmo_2d_capacity,
            grid_fade_distance: 110.0,
            sky_buffer,
            sky_bind_group,
            sky_pipeline,
            shadow_view,
            shadow_bind_group,
            shadow_pipeline,
            material_bind_group_layout,
            albedo_sampler,
            default_white_view,
            materials: HashMap::new(),
        };
        renderer.upsert_material(
            DEFAULT_MATERIAL_ID,
            &MaterialData::default(),
            MaterialTextures::default(),
        );
        Ok(renderer)
    }

    fn upload_mesh(
        device: &Device,
        queue: &Queue,
        vertices: &[MeshVertex],
        indices: &[u32],
    ) -> MeshGpu {
        let (bounds_min, bounds_max) = compute_mesh_bounds(vertices);

        let vertex_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Mesh Vertex Buffer"),
            size: (vertices.len() * std::mem::size_of::<MeshVertex>()).max(4) as BufferAddress,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !vertices.is_empty() {
            queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(vertices));
        }

        let index_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Mesh Index Buffer"),
            size: (indices.len() * std::mem::size_of::<u32>()).max(4) as BufferAddress,
            usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !indices.is_empty() {
            queue.write_buffer(&index_buffer, 0, bytemuck::cast_slice(indices));
        }

        let positions = vertices.iter().map(|v| Vec3::from_array(v.position)).collect();
        MeshGpu {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            bounds_min,
            bounds_max,
            positions,
            indices: indices.to_vec(),
        }
    }

    pub fn has_mesh(&self, mesh_id: u64) -> bool {
        self.meshes.contains_key(&mesh_id)
    }

    pub fn mesh_bounds(&self, mesh_id: u64) -> Option<(Vec3, Vec3)> {
        self.meshes.get(&mesh_id).map(|m| (m.bounds_min, m.bounds_max))
    }

        pub fn raycast_mesh(
        &self,
        mesh_id: u64,
        model: Mat4,
        ray_origin: Vec3,
        ray_dir: Vec3,
    ) -> Option<f32> {
        let mesh = self.meshes.get(&mesh_id)?;
        let inv = model.inverse();
        let local_o = inv.transform_point3(ray_origin);
        let local_d = inv.transform_vector3(ray_dir);
        if local_d.length_squared() <= 1e-10 {
            return None;
        }

        let inv_d = Vec3::new(
            if local_d.x.abs() > 1e-8 { 1.0 / local_d.x } else { 1e8 },
            if local_d.y.abs() > 1e-8 { 1.0 / local_d.y } else { 1e8 },
            if local_d.z.abs() > 1e-8 { 1.0 / local_d.z } else { 1e8 },
        );
        let t1 = (mesh.bounds_min - local_o) * inv_d;
        let t2 = (mesh.bounds_max - local_o) * inv_d;
        let tmin = t1.min(t2).max_element();
        let tmax = t1.max(t2).min_element();
        if tmax < 0.0 || tmin > tmax {
            return None;
        }

        let mut best_world_t: Option<f32> = None;
        for tri in mesh.indices.chunks_exact(3) {
            let Some(&v0) = mesh.positions.get(tri[0] as usize) else { continue };
            let Some(&v1) = mesh.positions.get(tri[1] as usize) else { continue };
            let Some(&v2) = mesh.positions.get(tri[2] as usize) else { continue };

            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = local_d.cross(e2);
            let a = e1.dot(h);
            if a.abs() <= 1e-7 {
                continue;
            }
            let f = 1.0 / a;
            let s = local_o - v0;
            let u = f * s.dot(h);
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = f * local_d.dot(q);
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t_local = f * e2.dot(q);
            if t_local > 0.0 {
                let world_hit = model.transform_point3(local_o + local_d * t_local);
                let world_t = (world_hit - ray_origin).dot(ray_dir);
                if world_t > 0.0 && best_world_t.is_none_or(|b| world_t < b) {
                    best_world_t = Some(world_t);
                }
            }
        }
        best_world_t
    }

    pub fn insert_mesh(&mut self, mesh_id: u64, vertices: &[MeshVertex], indices: &[u32]) {
        if vertices.is_empty() || indices.is_empty() {
            return;
        }
        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Dynamic Vertex Buffer"),
            contents: bytemuck::cast_slice(vertices),
            usage: BufferUsages::VERTEX,
        });
        let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Dynamic Index Buffer"),
            contents: bytemuck::cast_slice(indices),
            usage: BufferUsages::INDEX,
        });
        let (bounds_min, bounds_max) = compute_mesh_bounds(vertices);
        let positions = vertices.iter().map(|v| Vec3::from_array(v.position)).collect();
        self.meshes.insert(
            mesh_id,
            MeshGpu {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                bounds_min,
                bounds_max,
                positions,
                indices: indices.to_vec(),
            },
        );
    }

    fn upload_rgba_view(&self, label: &str, data: Option<(u32, u32, &[u8])>, srgb: bool) -> Option<TextureView> {
        let (w, h, pixels) = data?;
        let tex = self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: if srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            },
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * w.max(1)),
                rows_per_image: Some(h.max(1)),
            },
            Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
        );
        Some(tex.create_view(&TextureViewDescriptor::default()))
    }

    pub fn upsert_material(
        &mut self,
        material_id: u64,
        mat: &MaterialData,
        textures: MaterialTextures<'_>,
    ) {
        let em_tex_bit = if textures.emission.is_some() { 1.0 } else { 0.0 };
        let em_add_bit = if mat.emission_add { 2.0 } else { 0.0 };
        let uniform = MaterialUniform {
            albedo_and_use_tex: [
                mat.albedo_color[0],
                mat.albedo_color[1],
                mat.albedo_color[2],
                if textures.albedo.is_some() { 1.0 } else { 0.0 },
            ],
            metallic_roughness_em_energy: [
                mat.metallic,
                mat.roughness,
                mat.emission_energy,
                if textures.metallic.is_some() { 1.0 } else { 0.0 },
            ],
            emission_and_pad: [
                mat.emission_color[0],
                mat.emission_color[1],
                mat.emission_color[2],
                em_tex_bit + em_add_bit,
            ],
            uv_scale_offset: [
                mat.uv_scale[0],
                mat.uv_scale[1],
                mat.uv_offset[0],
                mat.uv_offset[1],
            ],
        };

        let albedo_custom = self.upload_rgba_view("Albedo Tex", textures.albedo, true);
        let metallic_custom = self.upload_rgba_view("Metallic Tex", textures.metallic, false);
        let roughness_custom = self.upload_rgba_view("Roughness Tex", textures.roughness, false);
        let emission_custom = self.upload_rgba_view("Emission Tex", textures.emission, true);

        let albedo_view = albedo_custom.as_ref().unwrap_or(&self.default_white_view);
        let metallic_view = metallic_custom.as_ref().unwrap_or(&self.default_white_view);
        let roughness_view = roughness_custom.as_ref().unwrap_or(&self.default_white_view);
        let emission_view = emission_custom.as_ref().unwrap_or(&self.default_white_view);

        let uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Material Uniform Buffer"),
            contents: bytemuck::bytes_of(&uniform),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("Material Bind Group"),
            layout: &self.material_bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.albedo_sampler),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(metallic_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(roughness_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(emission_view),
                },
            ],
        });
        self.materials.insert(
            material_id,
            MaterialGpu {
                uniform_buffer,
                bind_group,
            },
        );
    }

    fn ensure_mesh_model_capacity(&mut self, required: usize) {
        if required <= self.mesh_model_capacity {
            return;
        }
        let mut new_cap = self.mesh_model_capacity.max(1);
        while new_cap < required {
            new_cap *= 2;
        }
        let model_size = std::mem::size_of::<ModelUniform>() as u64;
        self.mesh_model_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Dynamic Mesh Model Buffer"),
            size: self.mesh_model_stride * new_cap as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.mesh_model_bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("Dynamic Mesh Model Bind Group"),
            layout: &self.model_bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.mesh_model_buffer,
                    offset: 0,
                    size: NonZeroU64::new(model_size),
                }),
            }],
        });
        self.mesh_model_capacity = new_cap;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.msaa_view = create_msaa_color_texture(&self.device, width, height, self.config.format);
            self.depth_view = create_depth_texture(&self.device, width, height);
            self.outline_targets =
                create_outline_targets(&self.device, width, height, &self.outline_bind_group_layout);
        }
    }

    pub fn render_scene_in_rect(
        &mut self,
        camera: &Camera3D,
        renderables: &[RenderableMesh],
        selected_outline: Option<(Mat4, u64)>,
        resolve_view: &TextureView,
        viewport_px: [f32; 4],
    ) -> Result<(), String> {
        self.render_scene_in_rect_with_gizmo(
            camera,
            &EnvironmentSettings::default(),
            renderables,
            selected_outline,
            resolve_view,
            viewport_px,
            None,
        )
    }

    pub fn render_scene_in_rect_with_gizmo(
        &mut self,
        camera: &Camera3D,
        env: &EnvironmentSettings,
        renderables: &[RenderableMesh],
        selected_outline: Option<(Mat4, u64)>,
        resolve_view: &TextureView,
        viewport_px: [f32; 4],
        scene_gizmo: Option<SceneGizmo3D>,
    ) -> Result<(), String> {
        let [vx, vy, vw, vh] = viewport_px;
        let surface_w = self.config.width as f32;
        let surface_h = self.config.height as f32;
        let vx = vx.floor().clamp(0.0, surface_w - 1.0);
        let vy = vy.floor().clamp(0.0, surface_h - 1.0);
        let vw = vw.round().clamp(1.0, surface_w - vx);
        let vh = vh.round().clamp(1.0, surface_h - vy);
        let scissor = [vx as u32, vy as u32, vw as u32, vh as u32];
        let aspect = vw / vh;
        let view_proj = camera.proj_matrix(aspect) * camera.view_matrix();

        let draw_count = renderables.len();
        if draw_count > 0 {
            self.ensure_mesh_model_capacity(draw_count);
        }
        for (idx, item) in renderables[..draw_count].iter().enumerate() {
            let model_u = ModelUniform {
                model: item.model.to_cols_array_2d(),
            };
            let offset = (idx as u64) * self.mesh_model_stride;
            self.queue
                .write_buffer(&self.mesh_model_buffer, offset, bytemuck::bytes_of(&model_u));
        }

        let outline_model = if let Some((sel_model, _)) = selected_outline {
            let outline_u = ModelUniform {
                model: sel_model.to_cols_array_2d(),
            };
            self.queue
                .write_buffer(&self.outline_model_buffer, 0, bytemuck::bytes_of(&outline_u));
            true
        } else {
            false
        };

        let grid_model = Mat4::from_translation(Vec3::new(camera.position.x, 0.0, camera.position.z));
        let grid_uniform = ModelUniform {
            model: grid_model.to_cols_array_2d(),
        };
        self.queue
            .write_buffer(&self.grid_model_buffer, 0, bytemuck::bytes_of(&grid_uniform));

        let win_px = [self.config.width as f32, self.config.height as f32];
        let mut gizmo_verts = build_axis_gizmo_vertices_in_rect(camera, [vx, vy, vw, vh], win_px);
        if let Some(gz) = scene_gizmo {
            gizmo_verts.extend(build_scene_gizmo_vertices(
                camera,
                view_proj,
                gz,
                [vx, vy, vw, vh],
                win_px,
            ));
        }
        let draw_gizmo_count = gizmo_verts.len().min(self.gizmo_2d_capacity) as u32;
        if draw_gizmo_count > 0 {
            self.queue.write_buffer(
                &self.gizmo_2d_vertex_buffer,
                0,
                bytemuck::cast_slice(&gizmo_verts[..draw_gizmo_count as usize]),
            );
        }

        let sun_dir = sun_direction_from_angles(env.sun_azimuth_deg, env.sun_elevation_deg);
        let light_vp = light_view_proj_matrix(camera.position, sun_dir);
        let cam_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            camera_pos_and_fade: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                self.grid_fade_distance,
            ],
            sun_dir_and_energy: [sun_dir.x, sun_dir.y, sun_dir.z, env.sun_energy],
            sun_color_and_pad: [env.sun_color[0], env.sun_color[1], env.sun_color[2], 0.0],
            ambient_color_and_energy: [
                env.ambient_color[0],
                env.ambient_color[1],
                env.ambient_color[2],
                env.ambient_energy,
            ],
            shadow_params: [if env.shadows_enabled { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        let sky_uniform = SkyUniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            sky_top: [env.sky_top_color[0], env.sky_top_color[1], env.sky_top_color[2], 1.0],
            sky_horizon: [env.sky_horizon_color[0], env.sky_horizon_color[1], env.sky_horizon_color[2], 1.0],
            ground_horizon: [env.ground_horizon_color[0], env.ground_horizon_color[1], env.ground_horizon_color[2], 1.0],
            ground_bottom: [env.ground_bottom_color[0], env.ground_bottom_color[1], env.ground_bottom_color[2], 1.0],
            sun_dir_and_curve: [sun_dir.x, sun_dir.y, sun_dir.z, env.sky_curve],
            sun_color_and_energy: [env.sun_color[0], env.sun_color[1], env.sun_color[2], env.sun_energy],
        };
        self.queue
            .write_buffer(&self.sky_buffer, 0, bytemuck::bytes_of(&sky_uniform));

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("3D Scene Encoder"),
            });

        {
            let mut spass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shadow Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if env.shadows_enabled {
                spass.set_pipeline(&self.shadow_pipeline);
                spass.set_bind_group(0, &self.camera_bind_group, &[]);
                for (idx, item) in renderables[..draw_count].iter().enumerate() {
                    if !item.cast_shadow {
                        continue;
                    }
                    let Some(gpu_mesh) = self.meshes.get(&item.mesh_id) else {
                        continue;
                    };
                    let dyn_offset = ((idx as u64) * self.mesh_model_stride) as u32;
                    spass.set_bind_group(1, &self.mesh_model_bind_group, &[dyn_offset]);
                    spass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                    spass.set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    spass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                }
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("3D Main Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.msaa_view,
                    resolve_target: Some(resolve_view),
                    ops: Operations {
                        load: LoadOp::Clear(Color {
                            r: 0.062,
                            g: 0.072,
                            b: 0.096,
                            a: 1.0,
                        }),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
    
            if env.sky_enabled {
                pass.set_pipeline(&self.sky_pipeline);
                pass.set_bind_group(0, &self.sky_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }

            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(2, &self.shadow_bind_group, &[]);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            for (idx, item) in renderables[..draw_count].iter().enumerate() {
                let Some(gpu_mesh) = self.meshes.get(&item.mesh_id) else {
                    continue;
                };
                let dyn_offset = ((idx as u64) * self.mesh_model_stride) as u32;
                pass.set_bind_group(1, &self.mesh_model_bind_group, &[dyn_offset]);
                                let mat_bg = self
                    .materials
                    .get(&item.material_id)
                    .or_else(|| self.materials.get(&DEFAULT_MATERIAL_ID))
                    .map(|m| &m.bind_group);
                if let Some(bg) = mat_bg {
                    pass.set_bind_group(3, bg, &[]);
                }
                pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
            }

            pass.set_pipeline(&self.grid_pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_bind_group(1, &self.grid_model_bind_group, &[0]);
            pass.set_vertex_buffer(0, self.grid_vertex_buffer.slice(..));
            pass.set_index_buffer(self.grid_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..self.grid_index_count, 0, 0..1);

            if draw_gizmo_count > 0 {
                pass.set_viewport(
                    0.0,
                    0.0,
                    self.config.width as f32,
                    self.config.height as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(0, 0, self.config.width, self.config.height);
                pass.set_pipeline(&self.gizmo_2d_pipeline);
                pass.set_vertex_buffer(0, self.gizmo_2d_vertex_buffer.slice(..));
                pass.draw(0..draw_gizmo_count, 0..1);
            }
        }

        let selected_mesh = selected_outline
            .filter(|_| outline_model)
            .and_then(|(_, id)| self.meshes.get(&id));
        if let Some(gpu_mesh) = selected_mesh {
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Outline Mask Pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &self.outline_targets.msaa_view,
                        resolve_target: Some(&self.outline_targets.resolved_view),
                        ops: Operations {
                            load: LoadOp::Clear(Color::TRANSPARENT),
                            store: StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
                pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
                pass.set_pipeline(&self.mask_pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_bind_group(1, &self.outline_model_bind_group, &[0]);
                pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
            }

            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Outline Composite Pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: resolve_view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
            pass.set_pipeline(&self.outline_pipeline);
            pass.set_bind_group(0, &self.outline_targets.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}
