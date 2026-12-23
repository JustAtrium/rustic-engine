use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::f32::consts::TAU;
use wgpu::{Buffer, BufferAddress, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};

pub const BUILTIN_CUBE_MESH_ID: u64 = 1;
pub const BUILTIN_SPHERE_MESH_ID: u64 = 2;
pub const BUILTIN_PLANE_MESH_ID: u64 = 3;
pub const BUILTIN_CYLINDER_MESH_ID: u64 = 4;
pub const DEFAULT_MATERIAL_ID: u64 = 0;

pub struct MeshGpu {
    pub vertex_buffer: Buffer,
    pub index_buffer: Buffer,
    pub index_count: u32,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct RenderableMesh {
    pub mesh_id: u64,
    pub material_id: u64,
    pub model: Mat4,
    pub cast_shadow: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub uv: [f32; 2],
}

impl MeshVertex {
    const ATTRIBUTES: [VertexAttribute; 4] = [
        VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: VertexFormat::Float32x3,
        },
        VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: VertexFormat::Float32x3,
        },
        VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: VertexFormat::Float32x3,
        },
        VertexAttribute {
            offset: 36,
            shader_location: 3,
            format: VertexFormat::Float32x2,
        },
    ];

    pub fn layout() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as BufferAddress,
            step_mode: VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

pub fn build_cube_geometry() -> (Vec<MeshVertex>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4], [f32; 3]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]],
            [0.16, 0.46, 0.96],
        ),
        (
            [0.0, 0.0, -1.0],
            [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]],
            [0.12, 0.34, 0.80],
        ),
        (
            [1.0, 0.0, 0.0],
            [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]],
            [0.10, 0.76, 0.42],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]],
            [0.95, 0.58, 0.08],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]],
            [0.72, 0.80, 0.96],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]],
            [0.10, 0.13, 0.20],
        ),
    ];
    let quad_uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (face_idx, (normal, corners, color)) in faces.iter().enumerate() {
        let base = (face_idx * 4) as u32;
        for (corner_idx, pos) in corners.iter().enumerate() {
            vertices.push(MeshVertex {
                position: *pos,
                normal: *normal,
                color: *color,
                uv: quad_uvs[corner_idx],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    (vertices, indices)
}

pub fn build_sphere_geometry(lat_segments: u32, lon_segments: u32) -> (Vec<MeshVertex>, Vec<u32>) {
    let radius = 0.5_f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for lat in 0..=lat_segments {
        let v = lat as f32 / lat_segments as f32;
        let theta = v * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        for lon in 0..=lon_segments {
            let u = lon as f32 / lon_segments as f32;
            let phi = u * TAU;
            let nx = sin_t * phi.cos();
            let ny = cos_t;
            let nz = sin_t * phi.sin();
            let color = [
                0.35 + 0.45 * (nx * 0.5 + 0.5),
                0.45 + 0.40 * (ny * 0.5 + 0.5),
                0.65 + 0.30 * (nz * 0.5 + 0.5),
            ];
            vertices.push(MeshVertex {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                color,
                uv: [u, v],
            });
        }
    }

    let stride = lon_segments + 1;
    for lat in 0..lat_segments {
        for lon in 0..lon_segments {
            let i0 = lat * stride + lon;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;

            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    (vertices, indices)
}

pub fn build_plane_geometry() -> (Vec<MeshVertex>, Vec<u32>) {
    let half = 0.5_f32;
    let color = [0.42, 0.68, 0.88];
    let mut vertices = vec![
        MeshVertex {
            position: [-half, 0.0, -half],
            normal: [0.0, 1.0, 0.0],
            color,
            uv: [0.0, 0.0],
        },
        MeshVertex {
            position: [half, 0.0, -half],
            normal: [0.0, 1.0, 0.0],
            color,
            uv: [1.0, 0.0],
        },
        MeshVertex {
            position: [half, 0.0, half],
            normal: [0.0, 1.0, 0.0],
            color,
            uv: [1.0, 1.0],
        },
        MeshVertex {
            position: [-half, 0.0, half],
            normal: [0.0, 1.0, 0.0],
            color,
            uv: [0.0, 1.0],
        },
    ];
    let mut indices = vec![0, 2, 1, 0, 3, 2];

    let under: Vec<MeshVertex> = vertices
        .iter()
        .map(|v| MeshVertex {
            normal: [0.0, -1.0, 0.0],
            ..*v
        })
        .collect();
    vertices.extend(under);
    indices.extend_from_slice(&[4, 5, 6, 4, 6, 7]);

    (vertices, indices)
}

pub fn build_cylinder_geometry(segments: u32) -> (Vec<MeshVertex>, Vec<u32>) {
    let radius = 0.5_f32;
    let half_h = 0.5_f32;
    let side_color = [0.85, 0.52, 0.24];
    let top_color = [0.92, 0.72, 0.38];
    let bot_color = [0.38, 0.44, 0.56];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=segments {
        let u = i as f32 / segments as f32;
        let angle = u * TAU;
        let x = angle.cos();
        let z = angle.sin();
        let normal = [x, 0.0, z];

        vertices.push(MeshVertex {
            position: [x * radius, -half_h, z * radius],
            normal,
            color: side_color,
            uv: [u, 1.0],
        });
        vertices.push(MeshVertex {
            position: [x * radius, half_h, z * radius],
            normal,
            color: side_color,
            uv: [u, 0.0],
        });
    }

    for i in 0..segments {
        let base = i * 2;
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
    }

    let top_center_idx = vertices.len() as u32;
    vertices.push(MeshVertex {
        position: [0.0, half_h, 0.0],
        normal: [0.0, 1.0, 0.0],
        color: top_color,
        uv: [0.5, 0.5],
    });
    let top_ring_start = vertices.len() as u32;
    for i in 0..=segments {
        let angle = (i as f32 / segments as f32) * TAU;
        vertices.push(MeshVertex {
            position: [angle.cos() * radius, half_h, angle.sin() * radius],
            normal: [0.0, 1.0, 0.0],
            color: top_color,
            uv: [angle.cos() * 0.5 + 0.5, angle.sin() * 0.5 + 0.5],
        });
    }
    for i in 0..segments {
        indices.extend_from_slice(&[top_center_idx, top_ring_start + i + 1, top_ring_start + i]);
    }

    let bot_center_idx = vertices.len() as u32;
    vertices.push(MeshVertex {
        position: [0.0, -half_h, 0.0],
        normal: [0.0, -1.0, 0.0],
        color: bot_color,
        uv: [0.5, 0.5],
    });
    let bot_ring_start = vertices.len() as u32;
    for i in 0..=segments {
        let angle = (i as f32 / segments as f32) * TAU;
        vertices.push(MeshVertex {
            position: [angle.cos() * radius, -half_h, angle.sin() * radius],
            normal: [0.0, -1.0, 0.0],
            color: bot_color,
            uv: [angle.cos() * 0.5 + 0.5, angle.sin() * 0.5 + 0.5],
        });
    }
    for i in 0..segments {
        indices.extend_from_slice(&[bot_center_idx, bot_ring_start + i, bot_ring_start + i + 1]);
    }

    (vertices, indices)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LegacyMeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
}

pub fn parse_binary_mesh_blob(bytes: &[u8]) -> Result<(Vec<MeshVertex>, Vec<u32>), String> {
    if bytes.len() < 8 {
        return Err("binary mesh too short for header".to_string());
    }
    let v_count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let i_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let i_bytes_len = i_count
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "binary mesh header is too large".to_string())?;

    let v44_len = v_count.checked_mul(std::mem::size_of::<MeshVertex>());
    let v36_len = v_count.checked_mul(std::mem::size_of::<LegacyMeshVertex>());

    let (vertices, idx_offset) = if let Some(v_bytes_len) = v44_len
        .filter(|l| l.checked_add(i_bytes_len).and_then(|n| n.checked_add(8)) == Some(bytes.len()))
    {
        let verts = bytes[8..8 + v_bytes_len]
            .chunks_exact(std::mem::size_of::<MeshVertex>())
            .map(bytemuck::pod_read_unaligned)
            .collect();
        (verts, 8 + v_bytes_len)
    } else if let Some(v_bytes_len) = v36_len
        .filter(|l| l.checked_add(i_bytes_len).and_then(|n| n.checked_add(8)) == Some(bytes.len()))
    {
        let verts = bytes[8..8 + v_bytes_len]
            .chunks_exact(std::mem::size_of::<LegacyMeshVertex>())
            .map(|chunk| {
                let lv: LegacyMeshVertex = bytemuck::pod_read_unaligned(chunk);
                MeshVertex {
                    position: lv.position,
                    normal: lv.normal,
                    color: lv.color,
                    uv: [0.0, 0.0],
                }
            })
            .collect();
        (verts, 8 + v_bytes_len)
    } else {
        return Err("binary mesh byte length mismatch".to_string());
    };

    let indices: Vec<u32> = bytes[idx_offset..]
        .chunks_exact(std::mem::size_of::<u32>())
        .map(bytemuck::pod_read_unaligned)
        .collect();
    if indices.iter().any(|&i| i as usize >= v_count) {
        return Err("binary mesh has an index past the last vertex".to_string());
    }
    Ok((vertices, indices))
}

pub fn compute_mesh_bounds(vertices: &[MeshVertex]) -> (Vec3, Vec3) {
    if vertices.is_empty() {
        return (Vec3::splat(-0.5), Vec3::splat(0.5));
    }
    let mut min_v = Vec3::from_array(vertices[0].position);
    let mut max_v = min_v;
    for v in &vertices[1..] {
        let p = Vec3::from_array(v.position);
        min_v = min_v.min(p);
        max_v = max_v.max(p);
    }
    (min_v, max_v)
}