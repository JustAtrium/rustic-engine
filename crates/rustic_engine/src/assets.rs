use engine_core::MaterialData;
use engine_render::{
    parse_binary_mesh_blob, MeshVertex, BUILTIN_CUBE_MESH_ID, BUILTIN_CYLINDER_MESH_ID,
    BUILTIN_PLANE_MESH_ID, BUILTIN_SPHERE_MESH_ID,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

pub const BOX_MESH_REF: &str = "builtin://box";
pub const SPHERE_MESH_REF: &str = "builtin://sphere";
pub const PLANE_MESH_REF: &str = "builtin://plane";
pub const CYLINDER_MESH_REF: &str = "builtin://cylinder";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshLoadState {
    Pending,
    Loaded,
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct FileItem {
    pub name: String,
    pub rel_path: String,
    pub full_path: PathBuf,
    pub is_dir: bool,
    pub extension: Option<String>,
}

pub fn collect_project_files(root: &Path, dir: &Path, out: &mut Vec<FileItem>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut list: Vec<_> = entries.flatten().collect();
    list.sort_by_key(|e| {
        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
        (!is_dir, e.file_name().to_string_lossy().to_lowercase())
    });

    for entry in list {
        let name = entry.file_name().to_string_lossy().to_string();
        let internal = [".bak", ".tmp", ".autosave"].iter().any(|x| name.ends_with(x));
        if name == "target" || name == ".git" || internal {
            continue;
        }
        let path = entry.path();
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let extension = if is_dir {
            None
        } else {
            path.extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
        };

        out.push(FileItem {
            name,
            rel_path: rel,
            full_path: path.clone(),
            is_dir,
            extension,
        });

        if is_dir {
            collect_project_files(root, &path, out);
        }
    }
}

pub fn read_raw_bytes(path: &Path) -> io::Result<Vec<u8>> {
    fs::read(path)
}

pub fn read_utf8_text(path: &Path) -> io::Result<String> {
    fs::read_to_string(path)
}

pub fn asset_id_from_path(asset_ref: &str) -> u64 {
    match asset_ref {
        "builtin://cube" | BOX_MESH_REF => BUILTIN_CUBE_MESH_ID,
        SPHERE_MESH_REF => BUILTIN_SPHERE_MESH_ID,
        PLANE_MESH_REF => BUILTIN_PLANE_MESH_ID,
        CYLINDER_MESH_REF => BUILTIN_CYLINDER_MESH_ID,
        _ => {
            let mut hasher = DefaultHasher::new();
            asset_ref.hash(&mut hasher);
            let h = hasher.finish();
            if h <= BUILTIN_CYLINDER_MESH_ID {
                h.wrapping_add(100)
            } else {
                h
            }
        }
    }
}

pub fn mesh_label_for_ref(asset_ref: Option<&str>) -> &'static str {
    match asset_ref {
        None => "None",
        Some("builtin://cube") | Some(BOX_MESH_REF) => "Box",
        Some(SPHERE_MESH_REF) => "Sphere",
        Some(PLANE_MESH_REF) => "Plane",
        Some(CYLINDER_MESH_REF) => "Cylinder",
        Some(_) => "Custom Mesh",
    }
}

pub struct ImportedSubMesh {
    pub name: String,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub material: Option<MaterialData>,
}

pub struct LoadRequest {
    pub asset_ref: String,
    pub mesh_id: u64,
    pub full_path: PathBuf,
    pub res_root: PathBuf,
    pub spawn_children_for_node: Option<u64>,
}

pub struct LoadResult {
    pub asset_ref: String,
    pub mesh_id: u64,
    pub spawn_children_for_node: Option<u64>,
    pub parsed: Result<Vec<ImportedSubMesh>, String>,
}

pub struct BackgroundMeshQueue {
    tx: Sender<LoadRequest>,
    rx: Receiver<LoadResult>,
    queued: HashSet<u64>,
}

pub fn base_mesh_ref(asset_ref: &str) -> &str {
    asset_ref.split('#').next().unwrap_or(asset_ref)
}

pub fn submesh_index_from_ref(asset_ref: &str) -> usize {
    asset_ref
        .split_once('#')
        .and_then(|(_, idx)| idx.parse::<usize>().ok())
        .unwrap_or(0)
}

pub fn is_supported_mesh_ref(asset_ref: &str) -> bool {
    let lower = base_mesh_ref(asset_ref).to_ascii_lowercase();
    [".rmsh", ".obj", ".glb", ".gltf", ".fbx"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn save_imported_texture(res_root: &Path, file_name: &str, bytes: &[u8]) -> Option<String> {
    let tex_dir = res_root.join("textures");
    let _ = fs::create_dir_all(&tex_dir);
    let safe_name: String = file_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '.' { c } else { '_' })
        .collect();
    let dest = tex_dir.join(&safe_name);
    fs::write(&dest, bytes).ok()?;
    Some(format!("res://textures/{safe_name}"))
}

fn load_mesh_file(path: &Path, res_root: &Path) -> Result<Vec<ImportedSubMesh>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "rmsh" => {
            let (vertices, indices) = read_raw_bytes(path)
                .map_err(|e| format!("read error: {e}"))
                .and_then(|bytes| parse_binary_mesh_blob(&bytes))?;
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Mesh".to_string());
            Ok(vec![ImportedSubMesh {
                name,
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                vertices,
                indices,
                material: None,
            }])
        }
        "obj" => load_obj_mesh(path, res_root),
        "glb" | "gltf" => load_gltf_mesh(path, res_root),
        "fbx" => load_fbx_mesh(path, res_root),
        _ => Err(format!("unsupported mesh format: .{ext}")),
    }
}

fn load_obj_mesh(path: &Path, res_root: &Path) -> Result<Vec<ImportedSubMesh>, String> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let (models, mtls_res) =
        tobj::load_obj(path, &opts).map_err(|e| format!("OBJ load error: {e}"))?;
    let mtls = mtls_res.unwrap_or_default();
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut parts = Vec::new();
    let default_col = [1.0, 1.0, 1.0];

    for (idx, m) in models.into_iter().enumerate() {
        let mesh = m.mesh;
        let v_count = mesh.positions.len() / 3;
        let has_normals = mesh.normals.len() == mesh.positions.len();
        let has_colors = mesh.vertex_color.len() == mesh.positions.len();
        let has_uvs = mesh.texcoords.len() >= v_count * 2;
        let mut vertices = Vec::with_capacity(v_count);
        for i in 0..v_count {
            vertices.push(MeshVertex {
                position: [
                    mesh.positions[i * 3],
                    mesh.positions[i * 3 + 1],
                    mesh.positions[i * 3 + 2],
                ],
                normal: if has_normals {
                    [
                        mesh.normals[i * 3],
                        mesh.normals[i * 3 + 1],
                        mesh.normals[i * 3 + 2],
                    ]
                } else {
                    [0.0, 1.0, 0.0]
                },
                color: if has_colors {
                    [
                        mesh.vertex_color[i * 3],
                        mesh.vertex_color[i * 3 + 1],
                        mesh.vertex_color[i * 3 + 2],
                    ]
                } else {
                    default_col
                },
                uv: if has_uvs {
                    [mesh.texcoords[i * 2], mesh.texcoords[i * 2 + 1]]
                } else {
                    [0.0, 0.0]
                },
            });
        }
        let mat = mesh.material_id.and_then(|mid| mtls.get(mid)).map(|src| {
            let mut md = MaterialData::default();
            if let Some(d) = src.diffuse {
                md.albedo_color = d;
            }
            if let Some(ref tex_rel) = src.diffuse_texture {
                let src_tex = base_dir.join(tex_rel);
                if let (Ok(bytes), Some(fname)) = (fs::read(&src_tex), src_tex.file_name()) {
                    md.albedo_texture =
                        save_imported_texture(res_root, &fname.to_string_lossy(), &bytes);
                }
            }
            md
        });
        if !vertices.is_empty() && !mesh.indices.is_empty() {
            let name = if m.name.trim().is_empty() {
                format!("Part_{}", idx + 1)
            } else {
                m.name
            };
            parts.push(ImportedSubMesh {
                name,
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                vertices,
                indices: mesh.indices,
                material: mat,
            });
        }
    }
    if parts.is_empty() {
        return Err("OBJ contained no triangles".to_string());
    }
    Ok(parts)
}

fn save_gltf_image(
    res_root: &Path,
    stem: &str,
    img_idx: usize,
    img: &gltf::image::Data,
) -> Option<String> {
    let (w, h) = (img.width, img.height);
    let rgba = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => img
            .pixels
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        gltf::image::Format::R8 => img.pixels.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        gltf::image::Format::R8G8 => img
            .pixels
            .chunks_exact(2)
            .flat_map(|c| [c[0], c[1], 0, 255])
            .collect(),
        _ => return None,
    };
    let buf = image::RgbaImage::from_raw(w, h, rgba)?;
    let mut png_bytes = Vec::new();
    let enc = image::codecs::png::PngEncoder::new_with_quality(
        &mut png_bytes,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::NoFilter,
    );
    buf.write_with_encoder(enc).ok()?;
    save_imported_texture(res_root, &format!("{stem}_tex_{img_idx}.png"), &png_bytes)
}

fn load_gltf_mesh(path: &Path, res_root: &Path) -> Result<Vec<ImportedSubMesh>, String> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("glTF load error: {e}"))?;
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "gltf".to_string());
    let mut saved_imgs: Vec<Option<String>> = vec![None; images.len()];
    let mut get_img = |tex: gltf::texture::Texture<'_>| -> Option<String> {
        let idx = tex.source().index();
        if saved_imgs[idx].is_none() {
            saved_imgs[idx] = save_gltf_image(res_root, &stem, idx, &images[idx]);
        }
        saved_imgs[idx].clone()
    };

    let mut parts = Vec::new();
    let default_col = [1.0, 1.0, 1.0];

    for (m_idx, mesh) in doc.meshes().enumerate() {
        let base_name = mesh
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("Mesh_{}", m_idx + 1));
        let prim_count = mesh.primitives().len();

        for (p_idx, prim) in mesh.primitives().enumerate() {
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_default();
            let colors: Vec<[f32; 3]> = reader
                .read_colors(0)
                .map(|c| c.into_rgb_f32().collect())
                .unwrap_or_default();
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect())
                .unwrap_or_default();

            for (i, pos) in positions.enumerate() {
                vertices.push(MeshVertex {
                    position: pos,
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    color: colors.get(i).copied().unwrap_or(default_col),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                });
            }
            if let Some(read_idx) = reader.read_indices() {
                indices.extend(read_idx.into_u32());
            } else {
                indices.extend(0..(vertices.len() as u32));
            }
            if vertices.is_empty() || indices.is_empty() {
                continue;
            }

            let gmat = prim.material();
            let pbr = gmat.pbr_metallic_roughness();
            let bc = pbr.base_color_factor();
            let mut md = MaterialData {
                albedo_color: [bc[0], bc[1], bc[2]],
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                emission_color: gmat.emissive_factor(),
                emission_energy: if gmat.emissive_texture().is_some() { 1.0 } else { 0.0 },
                ..Default::default()
            };
            if let Some(info) = pbr.base_color_texture() {
                md.albedo_texture = get_img(info.texture());
            }
            if let Some(info) = pbr.metallic_roughness_texture() {
                let t = get_img(info.texture());
                md.metallic_texture = t.clone();
                md.roughness_texture = t;
            }
            if let Some(info) = gmat.emissive_texture() {
                md.emission_texture = get_img(info.texture());
            }

            let part_name = if prim_count > 1 {
                let mat_label = gmat.name().unwrap_or("Mat");
                format!("{base_name}_{mat_label}_{}", p_idx + 1)
            } else {
                base_name.clone()
            };
            parts.push(ImportedSubMesh {
                name: part_name,
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                vertices,
                indices,
                material: Some(md),
            });
        }
    }
    if parts.is_empty() {
        return Err("glTF contained no triangles".to_string());
    }
    Ok(parts)
}

fn load_fbx_mesh(path: &Path, res_root: &Path) -> Result<Vec<ImportedSubMesh>, String> {
    let path_str = path
        .to_str()
        .ok_or_else(|| "invalid UTF-8 in FBX path".to_string())?;
    let scene = ufbx::load_file(path_str, ufbx::LoadOpts::default())
        .map_err(|e| format!("FBX load error: {}", e.description))?;
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "fbx".to_string());
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut parts = Vec::new();
    let default_col = [1.0, 1.0, 1.0];

    let extract_fbx_mat = |fmat: &ufbx::Material, tag: &str| -> MaterialData {
        let mut md = MaterialData::default();
        let c = fmat.pbr.base_color.value_vec4;
        md.albedo_color = [c.x as f32, c.y as f32, c.z as f32];
        md.metallic = (fmat.pbr.metalness.value_vec4.x as f32).clamp(0.0, 1.0);
        md.roughness = (fmat.pbr.roughness.value_vec4.x as f32).clamp(0.04, 1.0);
        let save_tex = |tex: &ufbx::Texture, suffix: &str| -> Option<String> {
            if !tex.content.is_empty() {
                save_imported_texture(res_root, &format!("{stem}_{tag}_{suffix}.png"), &tex.content)
            } else if !tex.relative_filename.is_empty() {
                let p = base_dir.join(tex.relative_filename.as_ref());
                let bytes = fs::read(&p).ok()?;
                let fname = p.file_name()?;
                save_imported_texture(res_root, &fname.to_string_lossy(), &bytes)
            } else {
                None
            }
        };
        if let Some(ref tex) = fmat.pbr.base_color.texture {
            md.albedo_texture = save_tex(tex, "albedo");
        }
        if let Some(ref tex) = fmat.pbr.metalness.texture {
            md.metallic_texture = save_tex(tex, "metal");
        }
        if let Some(ref tex) = fmat.pbr.roughness.texture {
            md.roughness_texture = save_tex(tex, "rough");
        }
        if let Some(ref tex) = fmat.pbr.emission_color.texture {
            md.emission_texture = save_tex(tex, "emit");
            md.emission_energy = 1.0;
        }
        md
    };

    for (m_idx, mesh) in scene.meshes.iter().enumerate() {
        let raw_name = mesh.element.name.as_ref();
        let base_name = if raw_name.is_empty() {
            format!("Mesh_{}", m_idx + 1)
        } else {
            raw_name.to_string()
        };
        let uv_map = if mesh.vertex_uv.exists {
            Some(&mesh.vertex_uv)
        } else {
            mesh.uv_sets.first().map(|s| &s.vertex_uv)
        };
        let mat_groups = if mesh.material_parts.is_empty() {
            vec![None]
        } else {
            mesh.material_parts.iter().map(Some).collect()
        };
        let multi_mat = mat_groups.len() > 1;

        for (g_idx, part_opt) in mat_groups.into_iter().enumerate() {
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut tri_buf = vec![0u32; mesh.max_face_triangles * 3];

            let face_indices: Vec<u32> = if let Some(mp) = part_opt {
                mp.face_indices.as_ref().to_vec()
            } else {
                (0..mesh.faces.len() as u32).collect()
            };

            for fi in face_indices {
                let face = mesh.faces[fi as usize];
                let num_tris = mesh.triangulate_face(&mut tri_buf, face);
                for &corner in &tri_buf[..(num_tris as usize) * 3] {
                    let c = corner as usize;
                    let p = mesh.vertex_position[c];
                    let n = if mesh.vertex_normal.exists {
                        mesh.vertex_normal[c]
                    } else {
                        ufbx::Vec3 {
                            x: 0.0,
                            y: 1.0,
                            z: 0.0,
                        }
                    };
                    let col = if mesh.vertex_color.exists {
                        let vc = mesh.vertex_color[c];
                        [vc.x as f32, vc.y as f32, vc.z as f32]
                    } else {
                        default_col
                    };
                    let uv = if let Some(uvm) = uv_map {
                        let t = uvm[c];
                        [t.x as f32, 1.0 - t.y as f32]
                    } else {
                        [0.0, 0.0]
                    };
                    let idx = vertices.len() as u32;
                    vertices.push(MeshVertex {
                        position: [p.x as f32, p.y as f32, p.z as f32],
                        normal: [n.x as f32, n.y as f32, n.z as f32],
                        color: col,
                        uv,
                    });
                    indices.push(idx);
                }
            }

            if vertices.is_empty() || indices.is_empty() {
                continue;
            }

            let fmat_opt = part_opt
                .and_then(|mp| mesh.materials.get(mp.index as usize))
                .or_else(|| mesh.materials.first());
            let part_mat = fmat_opt.map(|fm| extract_fbx_mat(fm, &format!("fbx_{m_idx}_{g_idx}")));
            let part_name = if multi_mat {
                let mlabel = fmat_opt
                    .map(|fm| fm.element.name.as_ref())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Mat");
                format!("{base_name}_{mlabel}_{}", g_idx + 1)
            } else {
                base_name.clone()
            };

            parts.push(ImportedSubMesh {
                name: part_name,
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                vertices,
                indices,
                material: part_mat,
            });
        }
    }
    if parts.is_empty() {
        return Err("FBX contained no triangles".to_string());
    }
    Ok(parts)
}

impl BackgroundMeshQueue {
    pub fn new() -> Self {
        let (tx, req_rx) = mpsc::channel::<LoadRequest>();
        let (res_tx, rx) = mpsc::channel::<LoadResult>();

        thread::spawn(move || {
            while let Ok(req) = req_rx.recv() {
                let parsed = load_mesh_file(&req.full_path, &req.res_root);
                let _ = res_tx.send(LoadResult {
                    asset_ref: req.asset_ref,
                    mesh_id: req.mesh_id,
                    spawn_children_for_node: req.spawn_children_for_node,
                    parsed,
                });
            }
        });

        Self {
            tx,
            rx,
            queued: HashSet::new(),
        }
    }

    pub fn enqueue_once(
        &mut self,
        asset_ref: String,
        mesh_id: u64,
        full_path: PathBuf,
        res_root: PathBuf,
        spawn_children_for_node: Option<u64>,
    ) {
        if self.queued.insert(mesh_id) {
            let _ = self.tx.send(LoadRequest {
                asset_ref,
                mesh_id,
                full_path,
                res_root,
                spawn_children_for_node,
            });
        }
    }

    pub fn drain_ready(&mut self) -> Vec<LoadResult> {
        let mut ready = Vec::new();
        while let Ok(item) = self.rx.try_recv() {
            self.queued.remove(&item.mesh_id);
            ready.push(item);
        }
        ready
    }
}
