use crate::assets::{
    asset_id_from_path, collect_project_files, read_utf8_text, BackgroundMeshQueue, MeshLoadState,
    BOX_MESH_REF,
};
use crate::panels::{DialogMode, EditorState, GizmoMode as PanelGizmoMode};
use crate::viewport::GizmoDrag;
use egui_wgpu::Renderer as EguiWgpuRenderer;
use egui_winit::State as EguiWinitState;
use engine_core::{FrameClock, Input, SceneNode, SceneTree, Transform3D};
use engine_render::{
    gizmo_world_scale, Camera3D, GizmoMode as RenderGizmoMode, RenderableMesh, Renderer,
    SceneGizmo3D, GIZMO_SCREEN_FRACTION,
};
use glam::Vec3;
use std::f32::consts::TAU;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

pub(crate) struct EguiOverlay {
    pub(crate) egui_ctx: egui::Context,
    pub(crate) winit_state: EguiWinitState,
    pub(crate) wgpu_renderer: EguiWgpuRenderer,
}

#[derive(Clone)]
pub(crate) enum PendingAction {
    New,
    Open(PathBuf),
    Quit,
}

const AUTOSAVE_SECONDS: f32 = 30.0;

pub struct EngineApp<'a> {
    pub(crate) window: Option<Arc<Window>>,
    pub(crate) renderer: Option<Renderer<'a>>,
    pub(crate) egui_overlay: Option<EguiOverlay>,
    pub(crate) clock: FrameClock,
    pub(crate) input: Input,
    pub(crate) camera: Camera3D,
    pub(crate) editor: EditorState,
    pub(crate) mesh_queue: BackgroundMeshQueue,
    pub(crate) elapsed: f32,
    pub(crate) fps_smoothed: f32,
    pub(crate) right_dragging: bool,
    pub(crate) middle_dragging: bool,
    pub(crate) drag: Option<GizmoDrag>,
    pub(crate) hovered_gizmo_axis: Option<usize>,
    pub(crate) pending_mouse_delta: (f64, f64),
    pub(crate) pending_scroll: f32,
    pub(crate) project_root: PathBuf,
    pub(crate) left_dock_w: f32,
    pub(crate) right_dock_w: f32,
    pub(crate) bottom_dock_h: f32,
    pub(crate) tree_split_ratio: f32,
    pub(crate) active_scene_name: String,
    pub(crate) scene_path: Option<PathBuf>,
    pub(crate) saved_nodes: Vec<SceneNode>,
    autosaved_nodes: Vec<SceneNode>,
    autosave_timer: f32,
    pub(crate) recovery: Option<PathBuf>,
    pub(crate) pending: Option<PendingAction>,
    pub(crate) after_save: Option<PendingAction>,
    pub(crate) quit_requested: bool,
}

fn resolve_project_root() -> PathBuf {
    if let Some(p) = std::env::var_os("RUSTIC_PROJECT") {
        return PathBuf::from(p);
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("res").is_dir() || cwd.join("Cargo.toml").is_file() {
            return cwd;
        }
    }
    resolve_exe_root()
}

fn has_scene(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|d| {
        d.flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "rscene"))
    })
}

fn copy_missing(from: &Path, to: &Path) {
    let _ = fs::create_dir_all(to);
    for entry in fs::read_dir(from).into_iter().flatten().flatten() {
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if src.is_dir() {
            copy_missing(&src, &dst);
        } else if !dst.exists() {
            let _ = fs::copy(src, dst);
        }
    }
}

pub(crate) fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let mut file = fs::File::create(&tmp)?;
    file.write_all(data)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn resolve_exe_root() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(|p| p.parent())
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
        })
}

impl<'a> Default for EngineApp<'a> {
    fn default() -> Self {
        let root = resolve_project_root();
        let old_res = resolve_exe_root().join("res");
        let migrate = old_res != root.join("res")
            && has_scene(&old_res)
            && !has_scene(&root.join("res"));
        if migrate {
            copy_missing(&old_res, &root.join("res"));
        }

        let mut app = Self {
            window: None,
            renderer: None,
            egui_overlay: None,
            clock: FrameClock::new(),
            input: Input::default(),
            camera: Camera3D::default(),
            editor: EditorState::new(&root),
            mesh_queue: BackgroundMeshQueue::new(),
            elapsed: 0.0,
            fps_smoothed: 60.0,
            right_dragging: false,
            middle_dragging: false,
            drag: None,
            hovered_gizmo_axis: None,
            pending_mouse_delta: (0.0, 0.0),
            pending_scroll: 0.0,
            project_root: root,
            left_dock_w: 220.0,
            right_dock_w: 240.0,
            bottom_dock_h: 170.0,
            tree_split_ratio: 0.45,
            active_scene_name: "untitled".to_string(),
            scene_path: None,
            saved_nodes: Vec::new(),
            autosaved_nodes: Vec::new(),
            autosave_timer: 0.0,
            recovery: None,
            pending: None,
            after_save: None,
            quit_requested: false,
        };
        app.editor.console.info(format!("Project folder: {}", app.project_root.display()));
        if migrate {
            app.editor.console.info(format!(
                "Copied your old scenes from {} (originals left there)",
                old_res.display()
            ));
        }
        app.load_layout();
        app.load_default_scene_if_present();
        app
    }
}

pub(crate) fn sanitize_scene_name(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .trim_end_matches(".rscene")
        .chars()
        .map(|c| {
            if c.is_control() || "/\\:*?\"<>|".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches(|c| c == '.' || c == ' ');
    if cleaned.is_empty() {
        "main".to_string()
    } else {
        cleaned.to_string()
    }
}

fn map_gizmo_mode(mode: PanelGizmoMode) -> Option<RenderGizmoMode> {
    match mode {
        PanelGizmoMode::Move => Some(RenderGizmoMode::Move),
        PanelGizmoMode::Rotate => Some(RenderGizmoMode::Rotate),
        PanelGizmoMode::Scale => Some(RenderGizmoMode::Scale),
        PanelGizmoMode::None => None,
    }
}

fn point_to_segment_dist(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-5 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

impl<'a> EngineApp<'a> {
    pub(crate) fn resource_root(&self) -> PathBuf {
        let dir = self.project_root.join("res");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub(crate) fn resolve_res_path(&self, asset_ref: &str) -> PathBuf {
        if let Some(rel) = asset_ref.strip_prefix("res://") {
            self.resource_root().join(rel)
        } else {
            self.project_root.join(asset_ref)
        }
    }

    pub(crate) fn layout_file_path(&self) -> PathBuf {
        self.project_root.join(".rustic_layout.cfg")
    }

    pub(crate) fn scene_file_path_for(&self, name: &str) -> PathBuf {
        let safe = sanitize_scene_name(name);
        self.resource_root().join(format!("{safe}.rscene"))
    }

    pub(crate) fn open_dialog(&mut self, mode: DialogMode) {
        let res = self.resource_root();
        let folder = self
            .scene_path
            .as_deref()
            .and_then(Path::parent)
            .and_then(|d| d.strip_prefix(&res).ok())
            .map(Path::to_path_buf)
            .unwrap_or_default();
        self.editor.save_name_draft = match (mode, &self.scene_path) {
            (DialogMode::Open, _) => String::new(),
            (DialogMode::Save, Some(_)) => format!("{}.rscene", self.active_scene_name),
            (DialogMode::Save, None) => {
                let root = self.editor.scene.nodes.iter().find(|n| n.parent.is_none());
                let name = root.map_or("main".to_string(), |n| n.name.to_lowercase().replace(' ', "_"));
                format!("{}.rscene", sanitize_scene_name(&name))
            }
        };
        self.editor.dialog.open_at(folder);
        self.after_save = None;
        self.editor.dialog_mode = mode;
        self.editor.dialog_error = None;
        self.editor.overwrite_armed = None;
        self.editor.save_popup_open = true;
    }

    pub(crate) fn dialog_dir(&self) -> PathBuf {
        self.resource_root().join(&self.editor.dialog.dir)
    }

    pub(crate) fn modal_open(&self) -> bool {
        self.editor.save_popup_open || self.pending.is_some() || self.recovery.is_some()
    }

    pub(crate) fn save_current(&mut self) {
        if self.recovery.is_some() {
            return;
        }
        match self.scene_path.clone() {
            Some(path) => {
                self.save_to(&path);
            }
            None => self.open_dialog(DialogMode::Save),
        }
    }

    pub(crate) fn save_to(&mut self, path: &Path) -> bool {
        let serialized = self.editor.scene.serialize_scene();
        let result = path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| {
                if fs::read(path).is_ok_and(|old| old != serialized.as_bytes()) {
                    fs::copy(path, with_suffix(path, ".bak"))?;
                }
                write_atomic(path, serialized.as_bytes())
            });
        match result {
            Ok(()) => {
                if self.recovery.is_none() {
                    self.discard_autosave();
                }
                self.set_current_file(Some(path.to_path_buf()));
                self.saved_nodes = self.editor.scene.nodes.clone();
                self.editor.scene_dirty = false;
                self.refresh_files(false);
                self.editor
                    .console
                    .info(format!("Saved scene to {}", path.display()));
                true
            }
            Err(e) => {
                let msg = format!("Failed to save scene to {}: {e}", path.display());
                eprintln!("{msg}");
                self.editor.console.error(msg);
                false
            }
        }
    }

    fn set_current_file(&mut self, path: Option<PathBuf>) {
        self.active_scene_name = path
            .as_deref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "untitled".to_string());
        self.scene_path = path;
        self.save_layout();
    }

    fn autosave_path(&self) -> PathBuf {
        match &self.scene_path {
            Some(p) => with_suffix(p, ".autosave"),
            None => self.resource_root().join(".untitled.autosave"),
        }
    }

    pub(crate) fn discard_autosave(&mut self) {
        let _ = fs::remove_file(self.autosave_path());
        self.autosaved_nodes.clear();
        self.recovery = None;
    }

    fn offer_recovery(&mut self) {
        let path = self.autosave_path();
        self.recovery = path.exists().then_some(path);
    }

    pub(crate) fn restore_autosave(&mut self) {
        let Some(path) = self.recovery.take() else {
            return;
        };
        match read_utf8_text(&path)
            .map_err(|e| e.to_string())
            .and_then(|t| SceneTree::deserialize_scene(&t))
        {
            Ok(tree) => {
                self.editor.undo.push_snapshot(&self.editor.scene);
                self.editor.scene = tree;
                self.editor.console.info("Restored autosave (not saved yet)");
            }
            Err(e) => self
                .editor
                .console
                .error(format!("Autosave could not be read: {e}")),
        }
    }

    fn tick_persistence(&mut self, dt: f32) {
        self.editor.scene_dirty = self.editor.scene.nodes != self.saved_nodes;
        if !self.editor.scene_dirty && !self.autosaved_nodes.is_empty() {
            self.discard_autosave();
        }
        self.autosave_timer += dt;
        if self.autosave_timer < AUTOSAVE_SECONDS {
            return;
        }
        self.autosave_timer = 0.0;
        if self.editor.scene_dirty
            && self.recovery.is_none()
            && self.drag.is_none()
            && self.editor.scene.nodes != self.autosaved_nodes
        {
            let data = self.editor.scene.serialize_scene();
            match write_atomic(&self.autosave_path(), data.as_bytes()) {
                Ok(()) => self.autosaved_nodes = self.editor.scene.nodes.clone(),
                Err(e) => self.editor.console.warn(format!("Autosave failed: {e}")),
            }
        }
    }

    pub(crate) fn request(&mut self, action: PendingAction) {
        self.editor.save_popup_open = false;
        if self.editor.scene.nodes != self.saved_nodes {
            self.pending = Some(action);
        } else {
            self.perform(action);
        }
    }

    pub(crate) fn perform(&mut self, action: PendingAction) {
        self.pending = None;
        self.drag = None;
        match action {
            PendingAction::New => {
                self.editor.scene = SceneTree::default();
                self.editor.undo.clear();
                self.saved_nodes.clear();
                self.recovery = None;
                self.set_current_file(None);
                self.editor.console.info("New empty scene");
            }
            PendingAction::Open(path) => self.load_scene_from_path(&path),
            PendingAction::Quit => {
                self.save_layout();
                self.quit_requested = true;
            }
        }
    }

    pub(crate) fn hit_test_gizmo_axis(&self, cursor: egui::Pos2, vp_rect: egui::Rect) -> Option<usize> {
        let (origin, [ax, ay, az]) = self.gizmo_frame()?;
        if !vp_rect.contains(cursor) {
            return None;
        }

        let ppp = self
            .egui_overlay
            .as_ref()
            .map(|o| o.egui_ctx.pixels_per_point())
            .unwrap_or(1.0);
        let cursor_px = egui::pos2(cursor.x * ppp, cursor.y * ppp);
        let vx = vp_rect.min.x * ppp;
        let vy = vp_rect.min.y * ppp;
        let vw = vp_rect.width() * ppp;
        let vh = vp_rect.height() * ppp;
        if vw <= 1.0 || vh <= 1.0 {
            return None;
        }

        let view_proj = self.camera.proj_matrix(vw / vh) * self.camera.view_matrix();
        let project_px = |p: Vec3| -> Option<egui::Pos2> {
            let clip = view_proj * p.extend(1.0);
            if clip.w <= 0.0001 {
                return None;
            }
            let ndc_x = clip.x / clip.w;
            let ndc_y = clip.y / clip.w;
            Some(egui::pos2(
                vx + (ndc_x * 0.5 + 0.5) * vw,
                vy + (0.5 - ndc_y * 0.5) * vh,
            ))
        };

        let scale = gizmo_world_scale(&self.camera, origin, vh);

        let axes = [(ax, ay, az), (ay, az, ax), (az, ax, ay)];

        let mut best: Option<(usize, f32)> = None;
        let threshold_px = 14.0;

        match self.editor.gizmo_mode {
            PanelGizmoMode::Rotate => {
                let ring_radius = scale * 0.85;
                let segments = 64;
                for (axis_idx, (_dir, u, v)) in axes.iter().enumerate() {
                    let mut prev_pt: Option<egui::Pos2> = None;
                    let mut first_pt: Option<egui::Pos2> = None;
                    for i in 0..segments {
                        let theta = (i as f32 / segments as f32) * TAU;
                        let wp = origin + (*u * theta.cos() + *v * theta.sin()) * ring_radius;
                        let Some(sp) = project_px(wp) else {
                            prev_pt = None;
                            continue;
                        };
                        if i == 0 {
                            first_pt = Some(sp);
                        }
                        if let Some(pp) = prev_pt {
                            let d = point_to_segment_dist(cursor_px, pp, sp);
                            if d <= threshold_px && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((axis_idx, d));
                            }
                        }
                        prev_pt = Some(sp);
                    }
                    if let (Some(pp), Some(fp)) = (prev_pt, first_pt) {
                        let d = point_to_segment_dist(cursor_px, pp, fp);
                        if d <= threshold_px && best.is_none_or(|(_, bd)| d < bd) {
                            best = Some((axis_idx, d));
                        }
                    }
                }
            }
            PanelGizmoMode::Move | PanelGizmoMode::Scale => {
                let p0 = project_px(origin)?;
                let arm_len = scale * 0.95;
                for (axis_idx, (dir, _u, _v)) in axes.iter().enumerate() {
                    let Some(p1) = project_px(origin + *dir * arm_len) else {
                        continue;
                    };
                    let d = point_to_segment_dist(cursor_px, p0, p1);
                    if d <= threshold_px && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((axis_idx, d));
                    }
                }
            }
            PanelGizmoMode::None => {}
        }

        best.map(|(idx, _)| idx)
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.editor.scene_dirty = true;
    }

    pub(crate) fn refresh_files(&mut self, log_message: bool) {
        let res_dir = self.resource_root();
        self.editor.files.clear();
        collect_project_files(&res_dir, &res_dir, &mut self.editor.files);
        self.editor
            .mesh_states
            .retain(|_, state| !matches!(state, MeshLoadState::Failed(_)));
        if log_message {
            self.editor
                .console
                .info(format!("Indexed {} res:// entries", self.editor.files.len()));
        }
    }

    pub(crate) fn load_layout(&mut self) {
        let path = self.layout_file_path();
        let Ok(content) = read_utf8_text(&path) else {
            return;
        };
        for line in content.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            if k == "favorite" {
                self.editor.dialog.favorites.push(PathBuf::from(v));
            } else if k == "recent" {
                self.editor.dialog.recent.push(PathBuf::from(v));
            } else if k == "last_scene" {
                let p = self.project_root.join(v);
                self.scene_path = p.is_file().then_some(p);
            } else if let Ok(val) = v.trim().parse::<f32>() {
                match k.trim() {
                    "left_dock_w" => self.left_dock_w = val,
                    "right_dock_w" => self.right_dock_w = val,
                    "bottom_dock_h" => self.bottom_dock_h = val,
                    "tree_split_ratio" => self.tree_split_ratio = val,
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn save_layout(&self) {
        let mut data = format!(
            "left_dock_w={:.2}\nright_dock_w={:.2}\nbottom_dock_h={:.2}\ntree_split_ratio={:.4}\n",
            self.left_dock_w, self.right_dock_w, self.bottom_dock_h, self.tree_split_ratio
        );
        if let Some(p) = &self.scene_path {
            let rel = p.strip_prefix(&self.project_root).unwrap_or(p);
            data.push_str(&format!("last_scene={}\n", rel.display()));
        }
        for dir in &self.editor.dialog.favorites {
            data.push_str(&format!("favorite={}\n", dir.display()));
        }
        for dir in &self.editor.dialog.recent {
            data.push_str(&format!("recent={}\n", dir.display()));
        }
        let _ = fs::write(self.layout_file_path(), data);
    }

    pub(crate) fn load_scene_from_path(&mut self, path: &Path) {
        let loaded = read_utf8_text(path)
            .map_err(|e| e.to_string())
            .and_then(|text| SceneTree::deserialize_scene(&text));
        match loaded {
            Ok(tree) => {
                self.saved_nodes = tree.nodes.clone();
                self.editor.scene = tree;
                self.editor.scene_dirty = false;
                self.editor.undo.clear();
                self.drag = None;
                self.set_current_file(Some(path.to_path_buf()));
                self.offer_recovery();
                self.editor
                    .console
                    .info(format!("Loaded scene {}", path.display()));
            }
            Err(err) => {
                self.editor
                    .console
                    .error(format!("Could not load {}: {err}", path.display()));
            }
        }
    }

    pub(crate) fn load_default_scene_if_present(&mut self) {
        if self.scene_path.is_none() && self.autosave_path().exists() {
            self.offer_recovery();
            return;
        }
        let path = self
            .scene_path
            .take()
            .unwrap_or_else(|| self.scene_file_path_for("main"));
        if path.exists() {
            self.load_scene_from_path(&path);
        } else {
            self.offer_recovery();
        }
    }

    pub(crate) fn load_scene_file(&mut self) {
        match self.scene_path.clone() {
            Some(path) => self.request(PendingAction::Open(path)),
            None => self
                .editor
                .console
                .info("This scene has not been saved yet"),
        }
    }

    pub(crate) fn new_empty_scene(&mut self) {
        self.request(PendingAction::New);
    }

    pub(crate) fn ctrl_held(&self) -> bool {
        self.input.is_key_down(KeyCode::ControlLeft)
            || self.input.is_key_down(KeyCode::ControlRight)
    }

    pub(crate) fn shift_held(&self) -> bool {
        self.input.is_key_down(KeyCode::ShiftLeft) || self.input.is_key_down(KeyCode::ShiftRight)
    }

    pub(crate) fn alt_held(&self) -> bool {
        self.input.is_key_down(KeyCode::AltLeft) || self.input.is_key_down(KeyCode::AltRight)
    }

    pub(crate) fn run_console_command(&mut self, raw: &str) {
        let cmd = raw.trim();
        if cmd.is_empty() {
            return;
        }
        self.editor.console.info(format!("> {cmd}"));
        let mut parts = cmd.splitn(2, char::is_whitespace);
        let verb = parts.next().unwrap_or("").to_lowercase();
        let arg = parts.next().unwrap_or("").trim();

        match verb.as_str() {
            "help" => {
                self.editor.console.info(
                    "Commands: help, new_scene, clear, reset_cam, focus, spawn_node, save_scene [name], load_scene [name], refresh_files, undo, redo (save_scene with no name saves the current file)",
                );
            }
            "new_scene" => {
                self.new_empty_scene();
            }
            "clear" => {
                self.editor.console.clear();
            }
            "reset_cam" => {
                self.camera = Camera3D::default();
                self.editor.console.info("Camera reset to default transform");
            }
            "focus" => {
                self.focus_selection_or_origin();
                self.editor.console.info("Camera focused on selection or origin");
            }
            "spawn_node" => {
                self.editor.undo.push_snapshot(&self.editor.scene);
                let idx = self.editor.scene.nodes.len() + 1;
                let parent = self.editor.scene.nodes.first().map(|n| n.id);
                let id = self.editor.scene.add_node_with_asset(
                    format!("Box_{idx}"),
                    "MeshInstance3D",
                    parent,
                    Transform3D {
                        position: [(idx as f32) * 1.5, 0.5, 0.0],
                        rotation_deg: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                    },
                    Some(BOX_MESH_REF.to_string()),
                );
                self.editor.scene.select_single(Some(id));
                self.mark_dirty();
                self.editor.console.info(format!("Spawned Box_{idx} (id={id})"));
            }
            "save_scene" => {
                if arg.is_empty() {
                    self.save_current();
                } else {
                    let p = self.scene_file_path_for(arg);
                    if p.exists() && self.scene_path.as_ref() != Some(&p) {
                        self.editor.console.warn(format!(
                            "{} already exists; use Save As to overwrite it",
                            p.display()
                        ));
                    } else {
                        self.save_to(&p);
                    }
                }
            }
            "load_scene" => {
                if arg.is_empty() {
                    self.load_scene_file();
                } else {
                    let p = self.scene_file_path_for(arg);
                    self.request(PendingAction::Open(p));
                }
            }
            "refresh_files" => {
                self.refresh_files(true);
            }
            "undo" => {
                if self.editor.undo.undo(&mut self.editor.scene) {
                    self.mark_dirty();
                    self.editor.console.info("Undid last scene change");
                } else {
                    self.editor.console.info("Nothing to undo");
                }
            }
            "redo" => {
                if self.editor.undo.redo(&mut self.editor.scene) {
                    self.mark_dirty();
                    self.editor.console.info("Redid scene change");
                } else {
                    self.editor.console.info("Nothing to redo");
                }
            }
            _ => {
                self.editor
                    .console
                    .warn(format!("Unknown command '{cmd}' (type 'help')"));
            }
        }
    }
}

impl<'a> ApplicationHandler for EngineApp<'a> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes().with_title("Rustic Engine");
            if let Ok(win) = event_loop.create_window(attrs) {
                let win = Arc::new(win);
                match Renderer::new(win.clone()) {
                    Ok(renderer) => {
                        let egui_ctx = egui::Context::default();
                        let viewport_id = egui_ctx.viewport_id();
                        let winit_state = EguiWinitState::new(
                            egui_ctx.clone(),
                            viewport_id,
                            win.as_ref(),
                            Some(win.scale_factor() as f32),
                            None,
                            None,
                        );
                        let wgpu_renderer = EguiWgpuRenderer::new(
                            &renderer.device,
                            renderer.config.format,
                            None,
                            1,
                            false,
                        );
                        self.egui_overlay = Some(EguiOverlay {
                            egui_ctx,
                            winit_state,
                            wgpu_renderer,
                        });
                        self.renderer = Some(renderer);
                        self.window = Some(win.clone());
                        win.request_redraw();
                    }
                    Err(err) => {
                        eprintln!("failed to initialize renderer: {err}");
                        self.window = Some(win);
                    }
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let (Some(win), Some(overlay)) = (&self.window, &mut self.egui_overlay) {
            let _ = overlay.winit_state.on_window_event(win.as_ref(), &event);
        }

        let wants_keyboard = self
            .egui_overlay
            .as_ref()
            .map(|o| o.egui_ctx.wants_keyboard_input())
            .unwrap_or(false);

        match event {
            WindowEvent::CloseRequested => {
                self.request(PendingAction::Quit);
                if self.quit_requested || self.renderer.is_none() {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.input.release_all();
                self.right_dragging = false;
                self.middle_dragging = false;
                self.drag = None;
                self.hovered_gizmo_axis = None;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let in_viewport = self
                    .egui_overlay
                    .as_ref()
                    .and_then(|o| {
                        o.egui_ctx.data(|d| {
                            d.get_temp::<egui::Rect>(egui::Id::new("viewport_rect"))
                        })
                    })
                    .map(|r| r.contains(self.pointer_points()))
                    .unwrap_or(true);
                if in_viewport {
                    let lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 48.0,
                    };
                    self.input.scroll_delta_y += lines;
                    self.pending_scroll += lines;
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let in_viewport = self
                    .egui_overlay
                    .as_ref()
                    .and_then(|o| {
                        o.egui_ctx.data(|d| {
                            d.get_temp::<egui::Rect>(egui::Id::new("viewport_rect"))
                        })
                    })
                    .map(|r| r.contains(self.pointer_points()))
                    .unwrap_or(true);

                if button == MouseButton::Right {
                    if state == ElementState::Pressed && in_viewport {
                        self.right_dragging = true;
                        self.middle_dragging = false;
                        self.drag = None;
                        self.pending_mouse_delta = (0.0, 0.0);
                    } else if state == ElementState::Released {
                        self.right_dragging = false;
                        self.pending_mouse_delta = (0.0, 0.0);
                    }
                } else if button == MouseButton::Middle {
                    if state == ElementState::Pressed && in_viewport {
                        self.middle_dragging = true;
                        self.right_dragging = false;
                        self.drag = None;
                        self.pending_mouse_delta = (0.0, 0.0);
                    } else if state == ElementState::Released {
                        self.middle_dragging = false;
                        self.pending_mouse_delta = (0.0, 0.0);
                    }
                } else if button == MouseButton::Left
                    && !self.right_dragging
                    && !self.middle_dragging
                {
                    if state == ElementState::Pressed {
                        let vp_opt = self.egui_overlay.as_ref().and_then(|o| {
                            o.egui_ctx
                                .data(|d| d.get_temp::<egui::Rect>(egui::Id::new("viewport_rect")))
                        });
                        let pointer = self.pointer_points();
                        let over_popup = self.egui_overlay.as_ref().is_some_and(|o| {
                            o.egui_ctx
                                .layer_id_at(pointer)
                                .is_some_and(|l| l.order != egui::Order::Background)
                        });
                        if let Some(vp_rect) = vp_opt.filter(|_| !over_popup && !self.modal_open()) {
                            if let Some(hit_axis) = self.hit_test_gizmo_axis(pointer, vp_rect) {
                                self.begin_gizmo_drag(hit_axis, pointer, vp_rect);
                            } else if let Some((ro, rd)) = self.cursor_ray_world(pointer, vp_rect) {
                                let picked = self.pick_node(ro, rd);
                                self.editor.scene.select_single(picked);
                                self.editor.selected_file = None;
                            }
                        }
                    } else if state == ElementState::Released {
                        self.drag = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let prev = self.input.mouse_pos;
                if (self.right_dragging || self.middle_dragging) && (prev.0 != 0.0 || prev.1 != 0.0)
                {
                    self.pending_mouse_delta.0 += position.x - prev.0;
                    self.pending_mouse_delta.1 += position.y - prev.1;
                }
                self.input.mouse_pos = (position.x, position.y);

                let vp_opt = self.egui_overlay.as_ref().and_then(|o| {
                    o.egui_ctx
                        .data(|d| d.get_temp::<egui::Rect>(egui::Id::new("viewport_rect")))
                });
                if let Some(vp_rect) = vp_opt {
                    self.hovered_gizmo_axis =
                        self.hit_test_gizmo_axis(self.pointer_points(), vp_rect);
                } else {
                    self.hovered_gizmo_axis = None;
                }

                if let Some(vp_rect) = vp_opt {
                    self.update_gizmo_drag(self.pointer_points(), vp_rect);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => match state {
                ElementState::Pressed => {
                    self.input.press_key(code);
                    let ctrl = self.ctrl_held();
                    if code == KeyCode::Escape {
                        if self.pending.is_some() {
                            self.pending = None;
                        } else if self.editor.save_popup_open {
                            self.editor.save_popup_open = false;
                        } else if !wants_keyboard {
                            self.editor.scene.select_single(None);
                        }
                    } else if self.modal_open() || self.drag.is_some() {
                    } else if ctrl && code == KeyCode::KeyS {
                        if self.shift_held() {
                            self.open_dialog(DialogMode::Save);
                        } else {
                            self.save_current();
                        }
                    } else if ctrl && code == KeyCode::KeyO {
                        self.open_dialog(DialogMode::Open);
                    } else if wants_keyboard {
                    } else if ctrl && (code == KeyCode::KeyZ || code == KeyCode::KeyY) {
                        let redo = code == KeyCode::KeyY || self.shift_held();
                        let changed = if redo {
                            self.editor.undo.redo(&mut self.editor.scene)
                        } else {
                            self.editor.undo.undo(&mut self.editor.scene)
                        };
                        if changed {
                            self.mark_dirty();
                        }
                    } else if !ctrl && !self.right_dragging {
                        if code == KeyCode::KeyQ {
                            self.editor.gizmo_mode = PanelGizmoMode::None;
                            self.hovered_gizmo_axis = None;
                        } else if code == KeyCode::KeyT {
                            self.editor.gizmo_local = !self.editor.gizmo_local;
                        }
                    }
                }
                ElementState::Released => self.input.release_key(code),
            },
            WindowEvent::RedrawRequested => {
                let dt = self.clock.tick();
                self.elapsed += dt;
                self.tick_persistence(dt);
                if dt > 0.0001 {
                    let instant_fps = 1.0 / dt;
                    self.fps_smoothed = self.fps_smoothed * 0.9 + instant_fps * 0.1;
                }

                if !wants_keyboard && !self.modal_open() {
                    self.update_camera(dt);
                } else {
                    self.pending_mouse_delta = (0.0, 0.0);
                    self.pending_scroll = 0.0;
                }

                let mut renderables: Vec<RenderableMesh> = Vec::new();
                let mut selected_model: Option<glam::Mat4> = None;
                let mut selected_mesh_id: Option<u64> = None;

                for node in &self.editor.scene.nodes {
                    if !node.visible {
                        continue;
                    }
                    let model = self.node_world_matrix(node.id);
                    if self.editor.scene.selected_id == Some(node.id) && node.asset_path.is_some() {
                        selected_model = Some(model);
                        selected_mesh_id = node.asset_path.as_deref().map(asset_id_from_path);
                    }
                    if let Some(asset_ref) = &node.asset_path {
                        let mesh_id = asset_id_from_path(asset_ref);
                        renderables.push(RenderableMesh { mesh_id, model });
                    }
                }

                if let (Some(win), Some(mut renderer), Some(mut overlay)) = (
                    self.window.clone(),
                    self.renderer.take(),
                    self.egui_overlay.take(),
                ) {
                    for done in self.mesh_queue.drain_ready() {
                        match done.parsed {
                            Ok((verts, indices)) => {
                                renderer.insert_mesh(done.mesh_id, &verts, &indices);
                                self.editor
                                    .mesh_states
                                    .insert(done.mesh_id, MeshLoadState::Loaded);
                            }
                            Err(err) => {
                                self.editor
                                    .mesh_states
                                    .insert(done.mesh_id, MeshLoadState::Failed(err.clone()));
                                self.editor.console.warn(format!("Mesh load failed: {err}"));
                            }
                        }
                    }

                    for item in &renderables {
                        let failed = matches!(
                            self.editor.mesh_states.get(&item.mesh_id),
                            Some(MeshLoadState::Failed(_))
                        );
                        if !failed && !renderer.has_mesh(item.mesh_id) {
                            if let Some(node) = self.editor.scene.nodes.iter().find(|n| {
                                n.asset_path
                                    .as_deref()
                                    .map(|a| asset_id_from_path(a) == item.mesh_id)
                                    .unwrap_or(false)
                            }) {
                                if let Some(asset_ref) = &node.asset_path {
                                    if asset_ref.ends_with(".rmsh") {
                                        self.editor
                                            .mesh_states
                                            .insert(item.mesh_id, MeshLoadState::Pending);
                                        self.mesh_queue.enqueue_once(
                                            item.mesh_id,
                                            self.resolve_res_path(asset_ref),
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let selected_outline = match (selected_model, selected_mesh_id) {
                        (Some(m), Some(mid)) => Some((m, mid)),
                        _ => None,
                    };

                    let raw_input = overlay.winit_state.take_egui_input(win.as_ref());
                    let ctx = overlay.egui_ctx.clone();
                    ctx.begin_pass(raw_input);
                    self.build_editor_ui(&ctx);
                    let full_output = ctx.end_pass();

                    overlay.winit_state.handle_platform_output(
                        win.as_ref(),
                        full_output.platform_output.clone(),
                    );

                    for (id, delta) in &full_output.textures_delta.set {
                        overlay.wgpu_renderer.update_texture(
                            &renderer.device,
                            &renderer.queue,
                            *id,
                            delta,
                        );
                    }

                    let paint_jobs = ctx
                        .tessellate(full_output.shapes, full_output.pixels_per_point);
                    let screen_desc = egui_wgpu::ScreenDescriptor {
                        size_in_pixels: [renderer.config.width, renderer.config.height],
                        pixels_per_point: full_output.pixels_per_point,
                    };

                    let ppp = full_output.pixels_per_point;
                    let vp_px = ctx
                        .data(|d| d.get_temp::<egui::Rect>(egui::Id::new("viewport_rect")))
                        .map(|r| {
                            [
                                (r.min.x * ppp).max(0.0),
                                (r.min.y * ppp).max(0.0),
                                (r.width() * ppp).max(1.0),
                                (r.height() * ppp).max(1.0),
                            ]
                        })
                        .unwrap_or([
                            0.0,
                            0.0,
                            renderer.config.width as f32,
                            renderer.config.height as f32,
                        ]);

                    match renderer.surface.get_current_texture() {
                        Ok(frame) => {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());

                            let scene_gizmo = self.gizmo_frame().and_then(|(origin, axes)| {
                                map_gizmo_mode(self.editor.gizmo_mode).map(|mode| SceneGizmo3D {
                                    origin,
                                    mode,
                                    screen_size_fraction: GIZMO_SCREEN_FRACTION,
                                    hovered_axis: self.hovered_gizmo_axis,
                                    active_axis: self.drag.as_ref().map(|d| d.axis),
                                    axes,
                                })
                            });

                            if let Err(err) = renderer.render_scene_in_rect_with_gizmo(
                                &self.camera,
                                &renderables,
                                selected_outline,
                                &view,
                                vp_px,
                                scene_gizmo,
                            ) {
                                eprintln!("{err}");
                            }

                            let mut encoder = renderer.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("egui overlay encoder"),
                                },
                            );
                            let _user_cmds = overlay.wgpu_renderer.update_buffers(
                                &renderer.device,
                                &renderer.queue,
                                &mut encoder,
                                &paint_jobs,
                                &screen_desc,
                            );
                            {
                                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("egui render pass"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Load,
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                overlay.wgpu_renderer.render(
                                    &mut pass.forget_lifetime(),
                                    &paint_jobs,
                                    &screen_desc,
                                );
                            }
                            renderer.queue.submit(std::iter::once(encoder.finish()));
                            frame.present();
                        }
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            renderer.resize(renderer.config.width, renderer.config.height);
                        }
                        Err(err) => {
                            eprintln!("surface error: {err}");
                        }
                    }

                    for id in &full_output.textures_delta.free {
                        overlay.wgpu_renderer.free_texture(id);
                    }

                    self.renderer = Some(renderer);
                    self.egui_overlay = Some(overlay);
                }

                self.input.begin_frame();
                if self.quit_requested {
                    event_loop.exit();
                }
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}
