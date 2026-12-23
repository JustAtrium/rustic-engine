struct CameraUniform {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos_and_fade: vec4<f32>,
    sun_dir_and_energy: vec4<f32>,
    sun_color_and_pad: vec4<f32>,
    ambient_color_and_energy: vec4<f32>,
    shadow_params: vec4<f32>,
};

struct ModelUniform {
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var<uniform> model_u: ModelUniform;

@group(2) @binding(0)
var shadow_map: texture_depth_2d;

@group(2) @binding(1)
var shadow_sampler: sampler_comparison;

struct MaterialUniform {
    albedo_and_use_tex: vec4<f32>,
    metallic_roughness_em_energy: vec4<f32>,
    emission_and_tex_flags: vec4<f32>,
    uv_scale_offset: vec4<f32>,
};

@group(3) @binding(0)
var<uniform> material: MaterialUniform;

@group(3) @binding(1)
var albedo_tex: texture_2d<f32>;

@group(3) @binding(2)
var albedo_sampler: sampler;

@group(3) @binding(3)
var metallic_tex: texture_2d<f32>;

@group(3) @binding(4)
var roughness_tex: texture_2d<f32>;

@group(3) @binding(5)
var emission_tex: texture_2d<f32>;

struct MeshVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

struct MeshVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return camera.light_view_proj * model_u.model * vec4<f32>(position, 1.0);
}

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
    out.uv = in.uv;
    return out;
}

const POISSON_16: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216),
    vec2<f32>( 0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870),
    vec2<f32>( 0.34495938,  0.29387760),
    vec2<f32>(-0.91588581,  0.45771432),
    vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543,  0.27676845),
    vec2<f32>( 0.97484398,  0.75648379),
    vec2<f32>( 0.44323325, -0.97511554),
    vec2<f32>( 0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023),
    vec2<f32>( 0.79197514,  0.19090188),
    vec2<f32>(-0.24188840,  0.99706507),
    vec2<f32>(-0.81409955,  0.91437590),
    vec2<f32>( 0.19984126,  0.78641367),
    vec2<f32>( 0.14383161, -0.14100790)
);

fn calc_shadow(world_pos: vec3<f32>, normal: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    if (camera.shadow_params.x < 0.5) {
        return 1.0;
    }
    let ndotl = max(dot(normal, light_dir), 0.0);
    let normal_offset = normal * (0.025 * (1.0 - ndotl));
    let light_clip = camera.light_view_proj * vec4<f32>(world_pos + normal_offset, 1.0);
    let proj = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }
    let bias = max(0.0008 * (1.0 - ndotl), 0.00025);
    let spread = 1.75 / vec2<f32>(textureDimensions(shadow_map));
    var sum = 0.0;
    for (var i = 0; i < 16; i++) {
        sum += textureSampleCompare(shadow_map, shadow_sampler, uv + POISSON_16[i] * spread, depth - bias);
    }
    return sum / 16.0;
}

@fragment
fn fs_mesh(in: MeshVertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let key_dir = normalize(camera.sun_dir_and_energy.xyz);
    let sun_energy = camera.sun_dir_and_energy.w;
    let sun_col = camera.sun_color_and_pad.rgb;
    let amb_col = camera.ambient_color_and_energy.rgb;
    let amb_energy = camera.ambient_color_and_energy.w;

    let uv = in.uv * material.uv_scale_offset.xy + material.uv_scale_offset.zw;
    let tex_sample = textureSample(albedo_tex, albedo_sampler, uv).rgb;
    let base_tex = select(vec3<f32>(1.0), tex_sample, material.albedo_and_use_tex.w > 0.5);
    let base_color = in.color * material.albedo_and_use_tex.rgb * base_tex;

    let m_tex = textureSample(metallic_tex, albedo_sampler, uv).b;
    let r_tex = textureSample(roughness_tex, albedo_sampler, uv).g;
    let e_tex = textureSample(emission_tex, albedo_sampler, uv).rgb;

    let m_mult = select(1.0, m_tex, material.metallic_roughness_em_energy.w > 0.5);
    let em_flags = u32(round(material.emission_and_tex_flags.w));
    let has_e_tex = (em_flags & 1u) != 0u;
    let is_em_add = (em_flags & 2u) != 0u;

    let r_mult = select(1.0, r_tex, material.metallic_roughness_em_energy.y > 0.0 && r_tex < 0.999);

    let metallic = clamp(material.metallic_roughness_em_energy.x * m_mult, 0.0, 1.0);
    let roughness = clamp(material.metallic_roughness_em_energy.y * r_mult, 0.04, 1.0);
    let em_energy = material.metallic_roughness_em_energy.z;

    let rim_dir = normalize(vec3<f32>(-key_dir.x, 0.35, -key_dir.z));
    let view_dir = normalize(camera.camera_pos_and_fade.xyz - in.world_pos);
    let half_dir = normalize(key_dir + view_dir);

    let ndotl = max(dot(n, key_dir), 0.0);
    let ndoth = max(dot(n, half_dir), 0.0);
    let shadow = calc_shadow(in.world_pos, n, key_dir);

    let shininess = mix(128.0, 4.0, roughness * roughness);
    let spec_strength = mix(0.04, 0.9, metallic) + (1.0 - roughness) * 0.35;
    let spec_tint = mix(vec3<f32>(1.0), base_color, metallic);
    let spec = pow(ndoth, shininess) * spec_strength * ndotl * shadow;

    let diffuse_weight = 1.0 - metallic * 0.75;
    let rim = pow(max(1.0 - max(dot(n, view_dir), 0.0), 0.0), 3.5) * max(dot(n, rim_dir), 0.0) * shadow;
    let hemi = mix(0.45, 1.0, n.y * 0.5 + 0.5) * amb_col * amb_energy;

    let sampled_e = select(vec3<f32>(0.0), e_tex, has_e_tex);
    let em_base = select(
        material.emission_and_tex_flags.rgb * select(vec3<f32>(1.0), e_tex, has_e_tex),
        material.emission_and_tex_flags.rgb + sampled_e,
        is_em_add
    );
    let emission = em_base * em_energy;

    let lit = base_color * diffuse_weight * (hemi + sun_col * (ndotl * sun_energy * shadow))
        + sun_col * spec_tint * spec * sun_energy
        + amb_col * rim * 0.35
        + emission;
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

    let minor = sharp_grid_cell(in.world_pos.xz, 1.0, 0.75) * 0.28;
    let major = sharp_grid_cell(in.world_pos.xz, 10.0, 1.0) * 0.62;
    let grid_alpha = max(minor, major);

    let x_deriv = clamp(fwidth(in.world_pos.z), 0.025, 6.0);
    let z_deriv = clamp(fwidth(in.world_pos.x), 0.025, 6.0);
    let x_px = abs(in.world_pos.z) / x_deriv;
    let z_px = abs(in.world_pos.x) / z_deriv;

    let on_x = select(0.0, 1.0, x_px <= 0.85);
    let on_z = select(0.0, 1.0, z_px <= 0.85);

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

struct SkyUniform {
    inv_view_proj: mat4x4<f32>,
    sky_top: vec4<f32>,
    sky_horizon: vec4<f32>,
    ground_horizon: vec4<f32>,
    ground_bottom: vec4<f32>,
    sun_dir_and_curve: vec4<f32>,
    sun_color_and_energy: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> sky: SkyUniform;

struct SkyVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyVertexOutput {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    let ndc = uv * 2.0 - 1.0;
    var out: SkyVertexOutput;
    out.clip_position = vec4<f32>(ndc, 0.9999, 1.0);
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_sky(in: SkyVertexOutput) -> @location(0) vec4<f32> {
    let near_h = sky.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_h = sky.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far_h.xyz / far_h.w - near_h.xyz / near_h.w);

    let curve = max(sky.sun_dir_and_curve.w, 0.05);
    var col: vec3<f32>;
    if (dir.y >= 0.0) {
        let t = pow(clamp(dir.y, 0.0, 1.0), curve);
        let horizon_blend = smoothstep(0.0, 0.04, dir.y);
        let base_horizon = mix(sky.ground_horizon.rgb, sky.sky_horizon.rgb, horizon_blend);
        col = mix(base_horizon, sky.sky_top.rgb, t);
    } else {
        let t = pow(clamp(-dir.y, 0.0, 1.0), 0.35);
        col = mix(sky.ground_horizon.rgb, sky.ground_bottom.rgb, t);
    }

    let sun_dir = normalize(sky.sun_dir_and_curve.xyz);
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_disc = smoothstep(0.9988, 0.9996, sun_dot);
    let sun_halo = pow(sun_dot, 16.0) * 0.28;
    let sun_contrib = sky.sun_color_and_energy.rgb * sky.sun_color_and_energy.w * (sun_disc * 2.5 + sun_halo);

    return vec4<f32>(clamp(col + sun_contrib, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}