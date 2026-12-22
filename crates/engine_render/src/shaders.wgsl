struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_pos_and_fade: vec4<f32>,
};

struct ModelUniform {
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var<uniform> model_u: ModelUniform;

struct MeshVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct MeshVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_mesh(in: MeshVertexInput) -> MeshVertexOutput {
    let world_pos = model_u.model * vec4<f32>(in.position, 1.0);
    var out: MeshVertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    let c0 = model_u.model[0].xyz;
    let c1 = model_u.model[1].xyz;
    let c2 = model_u.model[2].xyz;
    let cof = mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    out.world_normal = normalize(cof * in.normal) * sign(dot(c0, cross(c1, c2)));
    out.color = in.color;
    return out;
}

@fragment
fn fs_mesh(in: MeshVertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let key_dir = normalize(vec3<f32>(0.58, 0.78, 0.24));
    let rim_dir = normalize(vec3<f32>(-0.60, 0.35, -0.70));
    let view_dir = normalize(camera.camera_pos_and_fade.xyz - in.world_pos);

    let ndotl = max(dot(n, key_dir), 0.0);
    let rim = pow(max(1.0 - max(dot(n, view_dir), 0.0), 0.0), 3.5) * max(dot(n, rim_dir), 0.0);
    let hemi = mix(0.14, 0.34, n.y * 0.5 + 0.5);
    let lit = in.color * (hemi + ndotl * 0.78) + vec3<f32>(0.25, 0.42, 0.78) * rim * 0.5;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn vs_mask(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return camera.view_proj * model_u.model * vec4<f32>(position, 1.0);
}

@fragment
fn fs_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}

@group(0) @binding(0)
var mask: texture_2d<f32>;

const OUTLINE_RADIUS: i32 = 3;

@vertex
fn vs_outline(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_outline(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(mask));
    let p = vec2<i32>(pos.xy);
    let center = textureLoad(mask, p, 0).r;
    if (center >= 0.999) {
        discard;
    }
    var near = 0.0;
    for (var y = -OUTLINE_RADIUS; y <= OUTLINE_RADIUS; y++) {
        for (var x = -OUTLINE_RADIUS; x <= OUTLINE_RADIUS; x++) {
            if (x * x + y * y <= OUTLINE_RADIUS * OUTLINE_RADIUS + 1) {
                let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), size - 1);
                near = max(near, textureLoad(mask, q, 0).r);
            }
        }
    }
    let alpha = near * (1.0 - center);
    if (alpha <= 0.0) {
        discard;
    }
    return vec4<f32>(1.0, 0.72, 0.25, alpha);
}

struct GridVertexInput {
    @location(0) position: vec3<f32>,
};

struct GridVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_grid(in: GridVertexInput) -> GridVertexOutput {
    let world_pos = model_u.model * vec4<f32>(in.position, 1.0);
    var out: GridVertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    return out;
}

fn sharp_grid_cell(coord: vec2<f32>, spacing: f32, pixel_width: f32) -> f32 {
    let p = coord / spacing;
    let deriv = max(fwidth(p), vec2<f32>(0.0001));
    let dist_px = abs(fract(p - 0.5) - 0.5) / deriv;
    let d = min(dist_px.x, dist_px.y);
    return select(0.0, 1.0, d <= pixel_width);
}

@fragment
fn fs_grid(in: GridVertexOutput) -> @location(0) vec4<f32> {
    let cam_pos = camera.camera_pos_and_fade.xyz;
    let base_fade = max(camera.camera_pos_and_fade.w, 10.0);
    let height_factor = clamp(abs(cam_pos.y) * 14.0, 0.0, 900.0);
    let outer_radius = clamp(base_fade * 1.4 + height_factor, 80.0, 1400.0);
    let inner_radius = outer_radius * 0.22;

    let to_frag = in.world_pos - cam_pos;
    let view_dir = normalize(to_frag);
    let horizon_fade = smoothstep(0.015, 0.18, abs(view_dir.y));

    let world_dist = length(to_frag.xz);
    let world_fade = (1.0 - smoothstep(inner_radius, outer_radius, world_dist)) * horizon_fade;
    if (world_fade <= 0.001) {
        discard;
    }

    let minor = sharp_grid_cell(in.world_pos.xz, 1.0, 0.55) * 0.28;
    let major = sharp_grid_cell(in.world_pos.xz, 10.0, 0.85) * 0.62;
    let grid_alpha = max(minor, major);

    let x_deriv = clamp(fwidth(in.world_pos.z), 0.025, 6.0);
    let z_deriv = clamp(fwidth(in.world_pos.x), 0.025, 6.0);
    let x_px = abs(in.world_pos.z) / x_deriv;
    let z_px = abs(in.world_pos.x) / z_deriv;

    let on_x = 1.0 - smoothstep(0.35, 0.95, x_px);
    let on_z = 1.0 - smoothstep(0.35, 0.95, z_px);

    var color = vec3<f32>(0.22, 0.25, 0.31);
    var alpha = grid_alpha;

    if (on_x > 0.02) {
        color = mix(color, vec3<f32>(0.95, 0.14, 0.20), on_x);
        alpha = max(alpha, on_x * 0.95);
    }
    if (on_z > 0.02) {
        color = mix(color, vec3<f32>(0.14, 0.46, 0.98), on_z);
        alpha = max(alpha, on_z * 0.95);
    }
    if (on_x > 0.25 && on_z > 0.25) {
        color = vec3<f32>(0.95, 0.88, 0.20);
        alpha = 1.0;
    }

    return vec4<f32>(color, clamp(alpha * world_fade, 0.0, 1.0));
}

struct Gizmo2DInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct Gizmo2DOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_gizmo_2d(in: Gizmo2DInput) -> Gizmo2DOutput {
    var out: Gizmo2DOutput;
    out.clip_position = vec4<f32>(in.position, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_gizmo_2d(in: Gizmo2DOutput) -> @location(0) vec4<f32> {
    return in.color;
}