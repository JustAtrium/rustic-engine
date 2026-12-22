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

pub struct LoadRequest {
    pub mesh_id: u64,
    pub full_path: PathBuf,
}

pub struct LoadResult {
    pub mesh_id: u64,
    pub parsed: Result<(Vec<MeshVertex>, Vec<u32>), String>,
}

pub struct BackgroundMeshQueue {
    tx: Sender<LoadRequest>,
    rx: Receiver<LoadResult>,
    queued: HashSet<u64>,
}

impl BackgroundMeshQueue {
    pub fn new() -> Self {
        let (tx, req_rx) = mpsc::channel::<LoadRequest>();
        let (res_tx, rx) = mpsc::channel::<LoadResult>();

        thread::spawn(move || {
            while let Ok(req) = req_rx.recv() {
                let parsed = read_raw_bytes(&req.full_path)
                    .map_err(|e| format!("read error: {e}"))
                    .and_then(|bytes| parse_binary_mesh_blob(&bytes));
                let _ = res_tx.send(LoadResult {
                    mesh_id: req.mesh_id,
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

    pub fn enqueue_once(&mut self, mesh_id: u64, full_path: PathBuf) {
        if self.queued.insert(mesh_id) {
            let _ = self.tx.send(LoadRequest { mesh_id, full_path });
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