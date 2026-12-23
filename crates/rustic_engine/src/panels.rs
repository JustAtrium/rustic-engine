use crate::app::{sanitize_scene_name, EngineApp, PendingAction};
use crate::assets::{
    asset_id_from_path, collect_project_files, mesh_label_for_ref, read_utf8_text, FileItem,
    MeshLoadState, BOX_MESH_REF, CYLINDER_MESH_REF, PLANE_MESH_REF, SPHERE_MESH_REF,
};
use egui::{Color32, RichText, ScrollArea, Ui};
use engine_core::{ConsoleLog, LogLevel, MaterialData, SceneTree, Transform3D, UndoHistory};
use engine_render::{
    build_cube_geometry, build_cylinder_geometry, build_plane_geometry, build_sphere_geometry,
    parse_binary_mesh_blob, Camera3D, BUILTIN_CUBE_MESH_ID, BUILTIN_CYLINDER_MESH_ID,
    BUILTIN_PLANE_MESH_ID, BUILTIN_SPHERE_MESH_ID,
};
use glam::Vec3;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

const MIN_DOCK_W: f32 = 210.0;
const MIN_INSPECTOR_W: f32 = 285.0;
const MIN_VIEWPORT_W: f32 = 220.0;
const MIN_BOTTOM_H: f32 = 84.0;
const MIN_VIEWPORT_H: f32 = 140.0;
const MIN_TREE_PANE_H: f32 = 76.0;
const SPLITTER_THICKNESS: f32 = 6.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BottomTab {
    Console,
    Debug,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    None,
    Move,
    Rotate,
    Scale,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DialogMode {
    Save,
    Open,
}

pub struct EditorState {
    pub scene: SceneTree,
    pub undo: UndoHistory,
    pub console: ConsoleLog,
    pub files: Vec<FileItem>,
    pub selected_file: Option<FileItem>,
    pub bottom_tab: BottomTab,
    pub gizmo_mode: GizmoMode,
    pub save_popup_open: bool,
    pub save_name_draft: String,
    pub dialog: FileDialog,
    pub file_filter: String,
    pub console_filter: String,
    pub inspector_filter: String,
    pub command_input: String,
    pub show_grid_info: bool,
    pub auto_spin_selected: bool,
    pub mesh_states: HashMap<u64, MeshLoadState>,
    pub scene_dirty: bool,
    pub gizmo_local: bool,
    pub dialog_mode: DialogMode,
    pub dialog_error: Option<String>,
    pub overwrite_armed: Option<PathBuf>,
    pub inspector_editing: bool,
    pub snap_step: f32,
    pub snap_angle_deg: f32,
    pub renaming_node: Option<(u64, String)>,
    pub importing_label: Option<String>,
    pub texture_previews: HashMap<PathBuf, (egui::TextureHandle, [usize; 2])>,
    pub material_cache: HashMap<String, MaterialData>,
    pub dirty_materials: HashSet<String>,
    pub renaming_file: Option<(PathBuf, String)>,
}

impl EditorState {
    pub fn new(project_root: &Path) -> Self {
        let mut console = ConsoleLog::default();
        console.info("Editor initialized");
        console.info(
            "Controls: RMB look, MMB pan (Shift/Alt+MMB orbit), Wheel zoom, Q off, W/E/R gizmo mode, T global/local, RMB+WASD fly, Tab select, Ctrl+S save, Ctrl+Shift+S save as, Ctrl+O open",
        );

        let res_dir = project_root.join("res");
        let _ = fs::create_dir_all(&res_dir);

        let mut files = Vec::new();
        collect_project_files(&res_dir, &res_dir, &mut files);

        let mut mesh_states = HashMap::new();
        mesh_states.insert(BUILTIN_CUBE_MESH_ID, MeshLoadState::Loaded);
        mesh_states.insert(BUILTIN_SPHERE_MESH_ID, MeshLoadState::Loaded);
        mesh_states.insert(BUILTIN_PLANE_MESH_ID, MeshLoadState::Loaded);
        mesh_states.insert(BUILTIN_CYLINDER_MESH_ID, MeshLoadState::Loaded);

        Self {
            scene: SceneTree::default(),
            undo: UndoHistory::default(),
            console,
            files,
            selected_file: None,
            bottom_tab: BottomTab::Console,
            gizmo_mode: GizmoMode::Move,
            save_popup_open: false,
            save_name_draft: "main".to_string(),
            dialog: FileDialog::default(),
            file_filter: String::new(),
            console_filter: String::new(),
            inspector_filter: String::new(),
            command_input: String::new(),
            show_grid_info: true,
            auto_spin_selected: false,
            mesh_states,
            scene_dirty: false,
            gizmo_local: false,
            dialog_mode: DialogMode::Save,
            dialog_error: None,
            overwrite_armed: None,
            inspector_editing: false,
            snap_step: 1.0,
            snap_angle_deg: 15.0,
            renaming_node: None,
            importing_label: None,
            texture_previews: HashMap::new(),
            material_cache: HashMap::new(),
            dirty_materials: HashSet::new(),
            renaming_file: None,
        }
    }

    pub fn clamp_layout(
        total_w: f32,
        total_h: f32,
        left_w: &mut f32,
        right_w: &mut f32,
        bottom_h: &mut f32,
        tree_ratio: &mut f32,
    ) {
        let total_splitters_w = SPLITTER_THICKNESS * 2.0;
        let available_side_sum = (total_w - MIN_VIEWPORT_W - total_splitters_w).max(0.0);

        let topbar_and_margins_h = 44.0;
        let max_bottom = (total_h - MIN_VIEWPORT_H - topbar_and_margins_h)
            .max(MIN_BOTTOM_H)
            .min(total_h * 0.65);
        *bottom_h = bottom_h.clamp(MIN_BOTTOM_H.min(max_bottom), max_bottom);

        let max_left = (available_side_sum - MIN_INSPECTOR_W)
            .max(MIN_DOCK_W)
            .min(total_w * 0.45);
        *left_w = left_w.clamp(MIN_DOCK_W.min(max_left), max_left);

        let max_right = (available_side_sum - *left_w)
            .max(MIN_INSPECTOR_W)
            .min(total_w * 0.45);
        *right_w = right_w.clamp(MIN_INSPECTOR_W.min(max_right), max_right);

        *tree_ratio = tree_ratio.clamp(0.2, 0.8);
    }
}

const ACCENT: Color32 = Color32::from_rgb(112, 186, 250);
const DIM: Color32 = Color32::from_rgb(170, 170, 170);
const DLG_BG: Color32 = Color32::from_rgb(45, 45, 45);
const DLG_WELL: Color32 = Color32::from_rgb(32, 32, 32);

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum SortBy {
    #[default]
    NameAsc,
    NameDesc,
    Newest,
    Oldest,
}

#[derive(Default)]
pub struct FileDialog {
    pub dir: PathBuf,
    path_text: String,
    history: Vec<PathBuf>,
    history_pos: usize,
    pub favorites: Vec<PathBuf>,
    pub recent: Vec<PathBuf>,
    list_view: bool,
    show_hidden: bool,
    filter_open: bool,
    filter: String,
    sort: SortBy,
    all_files: bool,
    new_folder: Option<String>,
    pub select_name: bool,
    thumbs: HashMap<PathBuf, (SystemTime, Arc<Thumb>)>,
}

impl FileDialog {
    pub fn open_at(&mut self, dir: PathBuf) {
        self.history = vec![dir.clone()];
        self.history_pos = 0;
        self.filter.clear();
        self.new_folder = None;
        self.select_name = true;
        self.show(dir);
    }

    fn show(&mut self, dir: PathBuf) {
        self.path_text = res_label(&dir);
        self.dir = dir;
    }

    fn go(&mut self, dir: PathBuf) {
        if dir != self.dir {
            self.history.truncate(self.history_pos + 1);
            self.history.push(dir.clone());
            self.history_pos += 1;
            self.show(dir);
        }
    }

    fn step(&mut self, delta: isize) {
        if let Some(pos) = self.history_pos.checked_add_signed(delta) {
            if let Some(dir) = self.history.get(pos).cloned() {
                self.history_pos = pos;
                self.show(dir);
            }
        }
    }

    pub fn remember(&mut self, dir: PathBuf) {
        self.recent.retain(|d| d != &dir);
        self.recent.insert(0, dir);
        self.recent.truncate(8);
    }
}

fn res_label(dir: &Path) -> String {
    format!("res://{}", dir.to_string_lossy().replace('\\', "/"))
}

fn parse_res_path(text: &str) -> Option<PathBuf> {
    let rel = text.trim();
    let rel = rel.strip_prefix("res://").unwrap_or(rel).trim_matches('/');
    let path = PathBuf::from(rel);
    path.components()
        .all(|c| matches!(c, Component::Normal(_)))
        .then_some(path)
}

struct Thumb {
    tris: Vec<([egui::Vec2; 3], Color32)>,
}

fn build_thumb(scene_path: &Path, res_root: &Path) -> Thumb {
    let mut world: Vec<([Vec3; 3], [f32; 3])> = Vec::new();
    let tree = read_utf8_text(scene_path)
        .ok()
        .and_then(|t| SceneTree::deserialize_scene(&t).ok());
    for node in tree.iter().flat_map(|t| t.nodes.iter()) {
        let (Some(asset), true) = (node.asset_path.as_deref(), node.visible) else {
            continue;
        };
        let geometry = match asset_id_from_path(asset) {
            BUILTIN_CUBE_MESH_ID => Some(build_cube_geometry()),
            BUILTIN_SPHERE_MESH_ID => Some(build_sphere_geometry(8, 12)),
            BUILTIN_PLANE_MESH_ID => Some(build_plane_geometry()),
            BUILTIN_CYLINDER_MESH_ID => Some(build_cylinder_geometry(12)),
            _ => asset
                .strip_prefix("res://")
                .and_then(|rel| fs::read(res_root.join(rel)).ok())
                .and_then(|b| parse_binary_mesh_blob(&b).ok()),
        };
        let (Some((verts, indices)), Some(tree)) = (geometry, tree.as_ref()) else {
            continue;
        };
        let model = tree.world_matrix(node.id);
        for tri in indices.chunks_exact(3).take(6000usize.saturating_sub(world.len())) {
            let p = |i: u32| model.transform_point3(Vec3::from_array(verts[i as usize].position));
            world.push(([p(tri[0]), p(tri[1]), p(tri[2])], verts[tri[0] as usize].color));
        }
    }

    let points = || world.iter().flat_map(|(t, _)| t.iter().copied());
    let lo = points().fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let hi = points().fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    let center = (lo + hi) * 0.5;
    let view = Vec3::new(1.0, 0.8, 1.2).normalize();
    let right = Vec3::Y.cross(view).normalize();
    let up = view.cross(right);
    let flat = |p: Vec3| egui::vec2((p - center).dot(right), -(p - center).dot(up));
    let extent = points()
        .map(flat)
        .fold(0.001_f32, |m, v| m.max(v.x.abs()).max(v.y.abs()));

    let mut tris: Vec<(f32, [egui::Vec2; 3], Color32)> = world
        .iter()
        .filter_map(|(t, color)| {
            let normal = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
            if normal.dot(view) <= 0.0 {
                return None;
            }
            let light = 0.45 + 0.55 * normal.dot(Vec3::new(0.4, 0.9, 0.3).normalize()).max(0.0);
            let shade = |c: f32| (c * light * 255.0).clamp(0.0, 255.0) as u8;
            Some((
                (t[0] + t[1] + t[2]).dot(view),
                [0, 1, 2].map(|i| flat(t[i]) / extent * 0.85),
                Color32::from_rgb(shade(color[0]), shade(color[1]), shade(color[2])),
            ))
        })
        .collect();
    tris.sort_by(|a, b| a.0.total_cmp(&b.0));
    Thumb {
        tris: tris.into_iter().map(|(_, t, c)| (t, c)).collect(),
    }
}

fn paint_thumb(painter: &egui::Painter, rect: egui::Rect, thumb: &Thumb) {
    painter.rect_filled(rect, 2.0, Color32::from_rgb(62, 66, 74));
    let mut mesh = egui::Mesh::default();
    for (tri, color) in &thumb.tris {
        let base = mesh.vertices.len() as u32;
        for v in tri {
            mesh.colored_vertex(rect.center() + *v * rect.width() * 0.5, *color);
        }
        mesh.add_triangle(base, base + 1, base + 2);
    }
    painter.add(mesh);
}

#[derive(Clone, Copy)]
enum Icon {
    Back,
    Forward,
    Up,
    Down,
    Reload,
    Star,
    NewFolder,
    Folder,
    File,
    Scene,
    Eye,
    Grid,
    List,
    Funnel,
    Sort,
}

fn paint_icon(p: &egui::Painter, c: egui::Pos2, s: f32, icon: Icon, col: Color32) {
    let at = |x: f32, y: f32| c + egui::vec2(x, y) * s;
    let stroke = egui::Stroke::new((s * 0.14).max(1.3), col);
    let line = |pts: &[(f32, f32)]| {
        p.add(egui::Shape::line(
            pts.iter().map(|&(x, y)| at(x, y)).collect(),
            stroke,
        ));
    };
    let block = |x0: f32, y0: f32, x1: f32, y1: f32| {
        p.rect_filled(egui::Rect::from_min_max(at(x0, y0), at(x1, y1)), 1.0, col);
    };
    match icon {
        Icon::Back => line(&[(0.25, -0.5), (-0.25, 0.0), (0.25, 0.5)]),
        Icon::Forward => line(&[(-0.25, -0.5), (0.25, 0.0), (-0.25, 0.5)]),
        Icon::Up => {
            line(&[(0.0, 0.55), (0.0, -0.5)]);
            line(&[(-0.4, -0.1), (0.0, -0.5), (0.4, -0.1)]);
        }
        Icon::Down => {
            line(&[(0.0, -0.55), (0.0, 0.5)]);
            line(&[(-0.4, 0.1), (0.0, 0.5), (0.4, 0.1)]);
        }
        Icon::Reload => {
            let arc = (0..=20)
                .map(|i| {
                    let a = 0.6 + i as f32 / 20.0 * 5.0;
                    at(a.cos() * 0.5, a.sin() * 0.5)
                })
                .collect();
            p.add(egui::Shape::line(arc, stroke));
            line(&[(0.15, -0.45), (0.45, -0.35), (0.5, -0.65)]);
        }
        Icon::Star => {
            let pts: Vec<_> = (0..=10)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::PI / 5.0 - std::f32::consts::FRAC_PI_2;
                    let r = if i % 2 == 0 { 0.62 } else { 0.27 };
                    at(a.cos() * r, a.sin() * r)
                })
                .collect();
            p.add(egui::Shape::line(pts, stroke));
        }
        Icon::Folder | Icon::NewFolder => {
            block(-0.6, -0.45, -0.05, -0.2);
            block(-0.6, -0.3, 0.6, 0.45);
            if matches!(icon, Icon::NewFolder) {
                let plus = egui::Stroke::new(stroke.width, DLG_BG);
                p.line_segment([at(-0.2, 0.08), at(0.2, 0.08)], plus);
                p.line_segment([at(0.0, -0.12), at(0.0, 0.28)], plus);
            }
        }
        Icon::File => line(&[
            (-0.4, -0.55),
            (0.15, -0.55),
            (0.4, -0.3),
            (0.4, 0.55),
            (-0.4, 0.55),
            (-0.4, -0.55),
        ]),
        Icon::Scene => {
            block(-0.55, -0.1, 0.55, 0.5);
            line(&[(-0.55, -0.3), (0.5, -0.55)]);
        }
        Icon::Eye => {
            line(&[(-0.6, 0.0), (-0.25, -0.33), (0.25, -0.33), (0.6, 0.0)]);
            line(&[(-0.6, 0.0), (-0.25, 0.33), (0.25, 0.33), (0.6, 0.0)]);
            p.circle_filled(c, s * 0.17, col);
        }
        Icon::Grid => {
            for (x, y) in [(-0.55, -0.55), (0.08, -0.55), (-0.55, 0.08), (0.08, 0.08)] {
                block(x, y, x + 0.47, y + 0.47);
            }
        }
        Icon::List => {
            for y in [-0.4, 0.0, 0.4] {
                block(-0.55, y - 0.08, -0.35, y + 0.08);
                block(-0.18, y - 0.08, 0.55, y + 0.08);
            }
        }
        Icon::Funnel => line(&[
            (-0.55, -0.45),
            (0.55, -0.45),
            (0.12, 0.05),
            (0.12, 0.55),
            (-0.12, 0.4),
            (-0.12, 0.05),
            (-0.55, -0.45),
        ]),
        Icon::Sort => {
            line(&[(-0.3, -0.5), (-0.3, 0.5), (-0.55, 0.22)]);
            for (y, w) in [(-0.4, 0.15), (0.0, 0.35), (0.4, 0.55)] {
                line(&[(0.0, y), (w, y)]);
            }
        }
    }
}

fn icon_button(ui: &mut Ui, icon: Icon, tip: &str, on: bool, enabled: bool) -> bool {
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(24.0, 24.0), sense);
    if on || (enabled && resp.hovered()) {
        ui.painter()
            .rect_filled(rect, 4.0, Color32::from_rgb(66, 66, 66));
    }
    let col = match (enabled, on) {
        (false, _) => Color32::from_rgb(95, 95, 95),
        (true, true) => ACCENT,
        (true, false) => Color32::from_rgb(215, 215, 215),
    };
    paint_icon(ui.painter(), rect.center(), 13.0, icon, col);
    resp.on_hover_text(tip).clicked()
}

struct Entry {
    name: String,
    path: PathBuf,
    is_dir: bool,
    modified: SystemTime,
}

fn list_entries(dir: &Path, dialog: &FileDialog) -> Vec<Entry> {
    let filter = dialog.filter.to_lowercase();
    let mut out: Vec<Entry> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| {
            let meta = e.metadata().ok();
            Entry {
                name: e.file_name().to_string_lossy().into_owned(),
                path: e.path(),
                is_dir: meta.as_ref().is_some_and(|m| m.is_dir()),
                modified: meta
                    .and_then(|m| m.modified().ok())
                    .unwrap_or(SystemTime::UNIX_EPOCH),
            }
        })
        .filter(|e| dialog.show_hidden || !e.name.starts_with('.'))
        .filter(|e| {
            let internal = [".bak", ".tmp", ".autosave"].iter().any(|x| e.name.ends_with(x));
            e.is_dir || (!internal && (dialog.all_files || e.name.ends_with(".rscene")))
        })
        .filter(|e| !dialog.filter_open || e.name.to_lowercase().contains(&filter))
        .collect();
    out.sort_by(|a, b| {
        let by_name = a.name.to_lowercase().cmp(&b.name.to_lowercase());
        b.is_dir.cmp(&a.is_dir).then_with(|| match dialog.sort {
            SortBy::NameAsc => by_name,
            SortBy::NameDesc => by_name.reverse(),
            SortBy::Newest => b.modified.cmp(&a.modified),
            SortBy::Oldest => a.modified.cmp(&b.modified),
        })
    });
    out
}

fn folder_row(ui: &mut Ui, dir: &Path, selected: bool) -> bool {
    let name = dir
        .file_name()
        .map_or_else(|| "/".to_string(), |n| n.to_string_lossy().into_owned());
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 22.0), egui::Sense::click());
    if selected || resp.hovered() {
        ui.painter()
            .rect_filled(rect, 3.0, Color32::from_rgb(66, 66, 66));
    }
    let icon_at = egui::pos2(rect.min.x + 12.0, rect.center().y);
    paint_icon(ui.painter(), icon_at, 13.0, Icon::Folder, ACCENT);
    ui.painter().with_clip_rect(rect).text(
        egui::pos2(rect.min.x + 26.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        name,
        egui::FontId::proportional(13.0),
        Color32::from_rgb(220, 220, 220),
    );
    resp.on_hover_text(res_label(dir)).clicked()
}

fn well() -> egui::Frame {
    egui::Frame::none()
        .fill(DLG_WELL)
        .rounding(4.0)
        .inner_margin(egui::Margin::same(6.0))
}

impl<'a> EngineApp<'a> {
    pub(crate) fn draw_save_scene_popup(&mut self, ctx: &egui::Context) {
        if !self.editor.save_popup_open {
            return;
        }
        let mode = self.editor.dialog_mode;
        let res_root = self.resource_root();
        let current_dir = self.dialog_dir();
        let entries = list_entries(&current_dir, &self.editor.dialog);
        let size = (ctx.screen_rect().size() - egui::vec2(40.0, 70.0))
            .min(egui::vec2(860.0, 540.0))
            .max(egui::vec2(560.0, 320.0));

        let mut confirm = false;
        let mut cancel = false;
        let mut go: Option<PathBuf> = None;
        let mut layout_changed = false;
        let name_id = egui::Id::new("scene_dialog_name");

        let title = match mode {
            DialogMode::Save => "Save Scene As...",
            DialogMode::Open => "Open Scene",
        };
        let frame = egui::Frame::window(&ctx.style())
            .fill(DLG_BG)
            .rounding(8.0)
            .inner_margin(egui::Margin::same(10.0));

        egui::Window::new(title)
            .id(egui::Id::new("scene_browser"))
            .title_bar(false)
            .resizable(false)
            .collapsible(false)
            .frame(frame)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                let v = ui.visuals_mut();
                v.extreme_bg_color = DLG_WELL;
                v.widgets.inactive.weak_bg_fill = Color32::from_rgb(58, 58, 58);
                v.widgets.hovered.weak_bg_fill = Color32::from_rgb(74, 74, 74);
                ui.set_width(size.x);
                let top = ui.cursor().min.y;

                ui.horizontal(|ui| {
                    ui.label(RichText::new(title).size(14.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("✖").clicked() {
                            cancel = true;
                        }
                    });
                });
                ui.separator();

                ui.horizontal(|ui| {
                    let d = &mut self.editor.dialog;
                    if icon_button(ui, Icon::Back, "Back", false, d.history_pos > 0) {
                        d.step(-1);
                    }
                    let can_forward = d.history_pos + 1 < d.history.len();
                    if icon_button(ui, Icon::Forward, "Forward", false, can_forward) {
                        d.step(1);
                    }
                    let has_parent = !d.dir.as_os_str().is_empty();
                    if icon_button(ui, Icon::Up, "Parent folder", false, has_parent) {
                        go = d.dir.parent().map(Path::to_path_buf);
                    }
                    ui.label("Path:");
                    let width = (ui.available_width() - 96.0).max(80.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut d.path_text)
                            .desired_width(width)
                            .margin(egui::Margin::symmetric(8.0, 4.0)),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        match parse_res_path(&d.path_text) {
                            Some(p) if res_root.join(&p).is_dir() => go = Some(p),
                            _ => self.editor.dialog_error = Some("No such folder".into()),
                        }
                    }
                    if icon_button(ui, Icon::Reload, "Refresh", false, true) {
                        d.thumbs.clear();
                        d.show(d.dir.clone());
                    }
                    let fav = d.favorites.contains(&d.dir);
                    if icon_button(ui, Icon::Star, "Favorite this folder", fav, true) {
                        if fav {
                            d.favorites.retain(|f| f != &d.dir);
                        } else {
                            d.favorites.push(d.dir.clone());
                        }
                        layout_changed = true;
                    }
                    if icon_button(ui, Icon::NewFolder, "New folder", d.new_folder.is_some(), true) {
                        d.new_folder = match d.new_folder {
                            Some(_) => None,
                            None => Some("new_folder".into()),
                        };
                    }
                });

                let new_folder_name = self.editor.dialog.new_folder.clone();
                if let Some(mut name) = new_folder_name {
                    ui.horizontal(|ui| {
                        ui.label("Folder name:");
                        let resp = ui.text_edit_singleline(&mut name);
                        let enter = resp.lost_focus()
                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        self.editor.dialog.new_folder = Some(name.clone());
                        if ui.button("Create").clicked() || enter {
                            let made = current_dir.join(sanitize_scene_name(&name));
                            match fs::create_dir(&made) {
                                Ok(()) => {
                                    go = made.strip_prefix(&res_root).ok().map(Path::to_path_buf);
                                    self.editor.dialog.new_folder = None;
                                    self.refresh_files(false);
                                }
                                Err(e) => {
                                    self.editor.dialog_error =
                                        Some(format!("Could not create folder: {e}"));
                                }
                            }
                        }
                    });
                }

                let footer = 84.0
                    + if self.editor.overwrite_armed.is_some()
                        || self.editor.dialog_error.is_some()
                    {
                        20.0
                    } else {
                        0.0
                    };
                let body_h = (size.y - (ui.cursor().min.y - top) - footer).max(120.0);

                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(160.0, body_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.set_width(160.0);
                            let d = &mut self.editor.dialog;
                            let selected = d.favorites.iter().position(|f| f == &d.dir);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Favorites:").color(DIM));
                                let up = selected.is_some_and(|i| i > 0);
                                if icon_button(ui, Icon::Up, "Move up", false, up) {
                                    let i = selected.unwrap_or(0);
                                    d.favorites.swap(i, i - 1);
                                    layout_changed = true;
                                }
                                let down = selected.is_some_and(|i| i + 1 < d.favorites.len());
                                if icon_button(ui, Icon::Down, "Move down", false, down) {
                                    let i = selected.unwrap_or(0);
                                    d.favorites.swap(i, i + 1);
                                    layout_changed = true;
                                }
                            });
                            let half = ((body_h - 66.0) * 0.55).max(30.0);
                            for (id, height, dirs) in [
                                ("favorites", half, d.favorites.clone()),
                                ("recent", (body_h - 66.0 - half).max(30.0), d.recent.clone()),
                            ] {
                                if id == "recent" {
                                    ui.label(RichText::new("Recent:").color(DIM));
                                }
                                well().show(ui, |ui| {
                                    ui.set_width(148.0);
                                    ui.set_height(height - 12.0);
                                    ScrollArea::vertical().id_salt(id).show(ui, |ui| {
                                        for dir in &dirs {
                                            if folder_row(ui, dir, dir == &d.dir) {
                                                go = Some(dir.clone());
                                            }
                                        }
                                    });
                                });
                            }
                        },
                    );

                    let width = ui.available_width();
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, body_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.set_width(width);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Directories & Files:").color(DIM));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| self.draw_view_buttons(ui),
                                );
                            });
                            let mut used = 34.0;
                            if self.editor.dialog.filter_open {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.editor.dialog.filter)
                                        .hint_text("Filter by name")
                                        .desired_width(width),
                                );
                                used += 24.0;
                            }
                            well().show(ui, |ui| {
                                ui.set_width(width - 12.0);
                                ui.set_height(body_h - used - 12.0);
                                ScrollArea::vertical()
                                    .id_salt("scene_files")
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        self.draw_entries(
                                            ui,
                                            &entries,
                                            &res_root,
                                            &mut go,
                                            &mut confirm,
                                        );
                                    });
                            });
                        },
                    );
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("File:");
                    let width = (ui.available_width() - 236.0).max(80.0);
                    let out = egui::TextEdit::singleline(&mut self.editor.save_name_draft)
                        .id(name_id)
                        .desired_width(width)
                        .margin(egui::Margin::symmetric(8.0, 4.0))
                        .show(ui);
                    if self.editor.dialog.select_name {
                        self.editor.dialog.select_name = false;
                        out.response.request_focus();
                        let stem = self.editor.save_name_draft.trim_end_matches(".rscene");
                        let mut state = out.state;
                        state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                            egui::text::CCursor::new(0),
                            egui::text::CCursor::new(stem.chars().count()),
                        )));
                        state.store(ui.ctx(), name_id);
                    }
                    if out.response.lost_focus()
                        && ui.input(|i| i.key_pressed(egui::Key::Enter))
                    {
                        confirm = true;
                    }
                    let all = &mut self.editor.dialog.all_files;
                    egui::ComboBox::from_id_salt("scene_type")
                        .width(200.0)
                        .selected_text(if *all { "All Files (*)" } else { "Scenes (*.rscene)" })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(all, false, "Scenes (*.rscene)");
                            ui.selectable_value(all, true, "All Files (*)");
                        });
                });
                if self.editor.overwrite_armed.is_some() {
                    ui.colored_label(
                        Color32::from_rgb(245, 195, 75),
                        "That file exists. Press Replace to overwrite it.",
                    );
                } else if let Some(err) = &self.editor.dialog_error {
                    ui.colored_label(Color32::from_rgb(240, 95, 105), err);
                }

                ui.add_space(8.0);
                let label = match mode {
                    DialogMode::Open => "Open",
                    DialogMode::Save if self.editor.overwrite_armed.is_some() => "Replace",
                    DialogMode::Save => "Save",
                };
                ui.horizontal(|ui| {
                    let button = egui::vec2(108.0, 30.0);
                    let gap = ((size.x - button.x * 2.0) / 3.0).max(8.0);
                    ui.add_space(gap);
                    if ui.add_sized(button, egui::Button::new(label)).clicked() {
                        confirm = true;
                    }
                    ui.add_space(gap - ui.spacing().item_spacing.x * 2.0);
                    if ui.add_sized(button, egui::Button::new("Cancel")).clicked() {
                        cancel = true;
                    }
                });
            });

        if layout_changed {
            self.save_layout();
        }
        if let Some(dir) = go {
            self.editor.dialog.go(dir);
            self.editor.dialog_error = None;
            self.editor.overwrite_armed = None;
        }
        if cancel {
            self.editor.save_popup_open = false;
        } else if confirm {
            self.confirm_dialog();
        }
    }

    fn draw_view_buttons(&mut self, ui: &mut Ui) {
        let d = &mut self.editor.dialog;
        let sort = ui.menu_button("Sort", |ui| {
            for (value, label) in [
                (SortBy::NameAsc, "Name (A-Z)"),
                (SortBy::NameDesc, "Name (Z-A)"),
                (SortBy::Newest, "Newest first"),
                (SortBy::Oldest, "Oldest first"),
            ] {
                if ui.radio_value(&mut d.sort, value, label).clicked() {
                    ui.close_menu();
                }
            }
        });
        let at = egui::pos2(sort.response.rect.min.x - 8.0, sort.response.rect.center().y);
        paint_icon(ui.painter(), at, 13.0, Icon::Sort, Color32::from_rgb(215, 215, 215));
        ui.add_space(14.0);
        if icon_button(ui, Icon::Funnel, "Filter", d.filter_open, true) {
            d.filter_open = !d.filter_open;
        }
        if icon_button(ui, Icon::List, "List view", d.list_view, true) {
            d.list_view = true;
        }
        if icon_button(ui, Icon::Grid, "Thumbnail view", !d.list_view, true) {
            d.list_view = false;
        }
        ui.add_space(10.0);
        if icon_button(ui, Icon::Eye, "Show hidden files", d.show_hidden, true) {
            d.show_hidden = !d.show_hidden;
        }
    }

    fn draw_entries(
        &mut self,
        ui: &mut Ui,
        entries: &[Entry],
        res_root: &Path,
        go: &mut Option<PathBuf>,
        confirm: &mut bool,
    ) {
        if entries.is_empty() {
            ui.label(RichText::new("This folder has no scenes yet").color(DIM));
            return;
        }
        let list = self.editor.dialog.list_view;
        let cell = if list {
            egui::vec2(ui.available_width(), 22.0)
        } else {
            egui::vec2(96.0, 92.0)
        };
        ui.horizontal_wrapped(|ui| {
            for entry in entries {
                let (rect, resp) = ui.allocate_exact_size(cell, egui::Sense::click());
                if !ui.is_rect_visible(rect) {
                    continue;
                }
                let selected = !entry.is_dir && entry.name == self.editor.save_name_draft;
                if selected || resp.hovered() {
                    let fill = if selected {
                        Color32::from_rgb(62, 84, 108)
                    } else {
                        Color32::from_rgb(58, 58, 58)
                    };
                    ui.painter().rect_filled(rect, 4.0, fill);
                }

                let is_scene = entry.name.ends_with(".rscene");
                let icon = if entry.is_dir {
                    Icon::Folder
                } else if is_scene {
                    Icon::Scene
                } else {
                    Icon::File
                };
                let tint = if entry.is_dir { ACCENT } else { DIM };
                let (text_at, align) = if list {
                    let at = egui::pos2(rect.min.x + 12.0, rect.center().y);
                    paint_icon(ui.painter(), at, 13.0, icon, tint);
                    (at + egui::vec2(14.0, 0.0), egui::Align2::LEFT_CENTER)
                } else {
                    let preview = egui::Rect::from_center_size(
                        egui::pos2(rect.center().x, rect.min.y + 36.0),
                        egui::vec2(64.0, 64.0),
                    );
                    if is_scene && !entry.is_dir {
                        let cached = self
                            .editor
                            .dialog
                            .thumbs
                            .get(&entry.path)
                            .filter(|(time, _)| *time == entry.modified)
                            .map(|(_, t)| t.clone());
                        let thumb = cached.unwrap_or_else(|| {
                            let t = Arc::new(build_thumb(&entry.path, res_root));
                            self.editor
                                .dialog
                                .thumbs
                                .insert(entry.path.clone(), (entry.modified, t.clone()));
                            t
                        });
                        paint_thumb(ui.painter(), preview, &thumb);
                        let badge = preview.left_top() + egui::vec2(-6.0, 7.0);
                        paint_icon(ui.painter(), badge, 13.0, Icon::Scene, Color32::WHITE);
                    } else {
                        paint_icon(ui.painter(), preview.center(), 44.0, icon, tint);
                    }
                    (
                        egui::pos2(rect.center().x, rect.max.y - 10.0),
                        egui::Align2::CENTER_CENTER,
                    )
                };
                let label = if !list && entry.name.chars().count() > 14 {
                    format!("{}...", entry.name.chars().take(12).collect::<String>())
                } else {
                    entry.name.clone()
                };
                ui.painter().text(
                    text_at,
                    align,
                    label,
                    egui::FontId::proportional(13.0),
                    Color32::from_rgb(220, 220, 220),
                );

                let resp = resp.on_hover_text(&entry.name);
                if resp.clicked() && !entry.is_dir && entry.name.ends_with(".rscene") {
                    self.editor.save_name_draft = entry.name.clone();
                    self.editor.overwrite_armed = None;
                }
                if resp.double_clicked() {
                    if entry.is_dir {
                        *go = entry.path.strip_prefix(res_root).ok().map(Path::to_path_buf);
                    } else if entry.name.ends_with(".rscene") {
                        *confirm = true;
                    }
                }
            }
        });
    }

    fn confirm_dialog(&mut self) {
        let name = self.editor.save_name_draft.trim().to_string();
        if name.is_empty() || name == ".rscene" {
            self.editor.dialog_error = Some("Enter a file name".into());
            return;
        }
        let path = self
            .dialog_dir()
            .join(format!("{}.rscene", sanitize_scene_name(&name)));
        let folder = self.editor.dialog.dir.clone();
        match self.editor.dialog_mode {
            DialogMode::Open => {
                if path.is_file() {
                    self.editor.dialog.remember(folder);
                    self.request(PendingAction::Open(path));
                    self.save_layout();
                } else {
                    self.editor.dialog_error = Some("No such scene".into());
                }
            }
            DialogMode::Save => {
                let is_current = self.scene_path.as_ref() == Some(&path);
                if path.exists() && !is_current && self.editor.overwrite_armed.as_ref() != Some(&path)
                {
                    self.editor.overwrite_armed = Some(path);
                } else if self.save_to(&path) {
                    self.editor.save_popup_open = false;
                    self.editor.dialog.remember(folder);
                    self.save_layout();
                    if let Some(action) = self.after_save.take() {
                        self.perform(action);
                    }
                } else {
                    self.editor.dialog_error = Some("Save failed, see Output".into());
                }
            }
        }
    }

    pub(crate) fn draw_prompts(&mut self, ctx: &egui::Context) {
        let window = |title: &str| {
            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        };

        if let Some(action) = self.pending.clone() {
            window("Unsaved changes").show(ctx, |ui| {
                ui.label(format!("Save changes to '{}' first?", self.active_scene_name));
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        match self.scene_path.clone() {
                            Some(path) => {
                                if self.save_to(&path) {
                                    self.perform(action.clone());
                                }
                            }
                            None => {
                                self.pending = None;
                                self.open_dialog(DialogMode::Save);
                                self.after_save = Some(action.clone());
                            }
                        }
                    }
                    if ui.button("Don't Save").clicked() {
                        self.discard_autosave();
                        self.perform(action.clone());
                    }
                    if ui.button("Cancel").clicked() {
                        self.pending = None;
                    }
                });
            });
        } else if self.recovery.is_some() {
            window("Recover unsaved work?").show(ctx, |ui| {
                ui.label("An autosave with unsaved changes was found.");
                ui.horizontal(|ui| {
                    if ui.button("Restore").clicked() {
                        self.restore_autosave();
                    }
                    if ui.button("Delete autosave").clicked() {
                        self.discard_autosave();
                    }
                });
            });
        }
        let any_pending = self
            .editor
            .mesh_states
            .values()
            .any(|s| matches!(s, MeshLoadState::Pending));
        if any_pending || self.editor.importing_label.is_some() {
            let msg = self
                .editor
                .importing_label
                .as_deref()
                .unwrap_or("Importing 3D asset...");
            egui::Window::new("Importing")
                .title_bar(false)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new(msg).strong());
                    });
                });
        }
    }

    pub(crate) fn draw_scene_tree(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let _ = ui.selectable_label(true, RichText::new("Tree").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("+ Mesh").clicked() {
                    self.editor.undo.push_snapshot(&self.editor.scene);
                    let idx = self.editor.scene.nodes.len() + 1;
                    let parent_id = self.editor.scene.selected_id;
                    let id = self.editor.scene.add_node_with_asset(
                        format!("MeshInstance3D_{idx}"),
                        "MeshInstance3D",
                        parent_id,
                        Transform3D::default(),
                        Some(BOX_MESH_REF.to_string()),
                    );
                    self.editor.scene.select_single(Some(id));
                    self.mark_dirty();
                    self.editor.console.info(format!("Added MeshInstance3D_{idx}"));
                }
                if ui.small_button("+ Env").clicked() {
                    self.editor.undo.push_snapshot(&self.editor.scene);
                    let idx = self.editor.scene.nodes.len() + 1;
                    let parent_id = self.editor.scene.selected_id;
                    let id = self.editor.scene.add_node_with_asset(
                        format!("WorldEnvironment_{idx}"),
                        "WorldEnvironment",
                        parent_id,
                        Transform3D::default(),
                        None,
                    );
                    self.editor.scene.select_single(Some(id));
                    self.mark_dirty();
                    self.editor.console.info(format!("Added WorldEnvironment_{idx}"));
                }
                if ui.small_button("+ Node").clicked() {
                    self.editor.undo.push_snapshot(&self.editor.scene);
                    let idx = self.editor.scene.nodes.len() + 1;
                    let parent_id = self.editor.scene.selected_id;
                    let id = self.editor.scene.add_node_with_asset(
                        format!("MeshInstance3D_{idx}"),
                        "MeshInstance3D",
                        parent_id,
                        Transform3D::default(),
                        Some(BOX_MESH_REF.to_string()),
                    );
                    self.editor.scene.select_single(Some(id));
                    self.mark_dirty();
                    self.editor.console.info(format!("Added Node3D_{idx}"));
                }
            });
        });

        if let Some(sel_id) = self.editor.scene.selected_id {
            if let Some(sel_idx) = self.editor.scene.nodes.iter().position(|n| n.id == sel_id) {
                ui.horizontal(|ui| {
                    if ui.small_button("Duplicate").clicked() {
                        self.editor.undo.push_snapshot(&self.editor.scene);
                        let src = self.editor.scene.nodes[sel_idx].clone();
                        let mut dup_pos = src.transform.position;
                        dup_pos[0] += 1.25;
                        let new_id = self.editor.scene.add_node_with_asset(
                            format!("{}_Copy", src.name),
                            &src.kind,
                            src.parent,
                            Transform3D {
                                position: dup_pos,
                                rotation_deg: src.transform.rotation_deg,
                                scale: src.transform.scale,
                            },
                            src.asset_path.clone(),
                        );
                        self.editor.scene.select_single(Some(new_id));
                        self.mark_dirty();
                        self.editor.console.info(format!("Duplicated node {}", src.name));
                    }
                    if ui.small_button("Delete").clicked() {
                        self.editor.undo.push_snapshot(&self.editor.scene);
                        let removed_name = self.editor.scene.nodes[sel_idx].name.clone();
                        self.editor.scene.remove_node(sel_id);
                        self.mark_dirty();
                        self.editor.console.info(format!("Deleted node {removed_name}"));
                    }
                });

                if self.editor.scene.selected_id != Some(sel_id) {
                    return;
                }
                let current_parent = self.editor.scene.nodes[sel_idx].parent;
                let parent_candidates: Vec<_> = self
                    .editor
                    .scene
                    .nodes
                    .iter()
                    .filter(|n| n.id != sel_id)
                    .map(|n| (n.id, n.name.clone()))
                    .collect();

                ui.horizontal(|ui| {
                    ui.label(RichText::new("Parent").small().weak());
                    let cur_label = parent_candidates
                        .iter()
                        .find(|(id, _)| Some(*id) == current_parent)
                        .map(|(_, name)| name.as_str())
                        .unwrap_or("<Root>");
                    egui::ComboBox::from_id_salt("node_parent_combo")
                        .selected_text(cur_label)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(current_parent.is_none(), "<Root>")
                                .clicked()
                            {
                                self.editor.undo.push_snapshot(&self.editor.scene);
                                if self.editor.scene.reparent(sel_id, None) {
                                    self.mark_dirty();
                                } else {
                                    let _ = self.editor.undo.undo(&mut self.editor.scene);
                                    self.editor.console.warn("Could not detach node to <Root>");
                                }
                            }
                            for (pid, pname) in &parent_candidates {
                                if ui
                                    .selectable_label(current_parent == Some(*pid), pname)
                                    .clicked()
                                {
                                    self.editor.undo.push_snapshot(&self.editor.scene);
                                    if self.editor.scene.reparent(sel_id, Some(*pid)) {
                                        self.mark_dirty();
                                    } else {
                                        let _ = self.editor.undo.undo(&mut self.editor.scene);
                                        self.editor.console.warn(format!(
                                            "Invalid reparent target '{pname}' (cycle or self)"
                                        ));
                                    }
                                }
                            }
                        });
                });
            }
        }

        ui.separator();


        let selected = self.editor.scene.selected_id;
        let hierarchy = self.editor.scene.ordered_hierarchy();
        let mut commit_rename: Option<(u64, String)> = None;
        let mut cancel_rename = false;
        let mut reparent_op: Option<(u64, Option<u64>)> = None;

        ScrollArea::vertical()
            .id_salt("scene_tree_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (node_id, depth) in &hierarchy {
                    let Some(node) = self
                        .editor
                        .scene
                        .nodes
                        .iter()
                        .find(|n| n.id == *node_id)
                        .cloned()
                    else {
                        continue;
                    };
                    let indent = (*depth as f32) * 14.0;
                    ui.horizontal(|ui| {
                        ui.add_space(indent);
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                        let is_selected = selected == Some(node.id);
                        let row_w = ui.available_width().max(24.0);

                        if let Some((ren_id, ref mut draft)) = self.editor.renaming_node {
                            if ren_id == node.id {
                                let resp = ui.add(
                                    egui::TextEdit::singleline(draft).desired_width(row_w),
                                );
                                resp.request_focus();
                                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                    cancel_rename = true;
                                } else if ui.input(|i| i.key_pressed(egui::Key::Enter))
                                    || resp.lost_focus()
                                {
                                    commit_rename = Some((ren_id, draft.clone()));
                                }
                                return;
                            }
                        }

                        let label = if *depth > 0 {
                            format!("└ {}", node.name)
                        } else {
                            node.name.clone()
                        };
                        let resp = ui
                            .with_layout(
                                egui::Layout::top_down_justified(egui::Align::LEFT),

                                |ui| {
                                    ui.add(
                                        egui::Button::new(label)
                                            .selected(is_selected)
                                            .frame(is_selected)
                                            .min_size(egui::vec2(row_w, 20.0)),
                                    )
                                },
                            )
                            .inner
                            .interact(egui::Sense::click_and_drag());

                        if resp.clicked() {
                            self.editor.scene.select_single(Some(node.id));
                            self.editor.selected_file = None;
                        }
                        if resp.double_clicked() {
                            self.editor.renaming_node = Some((node.id, node.name.clone()));
                        }
                        if resp.drag_started() {
                            egui::DragAndDrop::set_payload(ui.ctx(), node.id);
                        }
                        if let Some(dragged_id) = egui::DragAndDrop::payload::<u64>(ui.ctx()) {
                            if *dragged_id != node.id && resp.hovered() {
                                ui.painter().rect_stroke(
                                    resp.rect,
                                    2.0,
                                    egui::Stroke::new(1.5, Color32::from_rgb(120, 185, 255)),
                                );
                                if ui.input(|i| i.pointer.any_released()) {
                                    reparent_op = Some((*dragged_id, Some(node.id)));
                                }
                            }
                        }
                    });
                }

                let remaining_h = ui.available_height().max(28.0);
                let (bg_rect, bg_resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width().max(24.0), remaining_h),
                    egui::Sense::click(),
                );
                if bg_resp.clicked() {
                    self.editor.scene.select_single(None);
                }
                if let Some(dragged_id) = egui::DragAndDrop::payload::<u64>(ui.ctx()) {
                    if bg_resp.hovered() {
                        ui.painter().rect_stroke(
                            bg_rect,
                            2.0,
                            egui::Stroke::new(1.0, Color32::from_rgb(100, 160, 230)),
                        );
                        if ui.input(|i| i.pointer.any_released()) {
                            reparent_op = Some((*dragged_id, None));
                        }
                    }
                }
            });

        if let Some((child_id, new_parent)) = reparent_op {
            self.editor.undo.push_snapshot(&self.editor.scene);
            if self.editor.scene.reparent(child_id, new_parent) {
                self.mark_dirty();
            } else {
                let _ = self.editor.undo.undo(&mut self.editor.scene);
            }
        }

        if cancel_rename {
            self.editor.renaming_node = None;
        } else if let Some((id, new_name)) = commit_rename {
            self.editor.renaming_node = None;
            let trimmed = new_name.trim();
            if !trimmed.is_empty() {
                if let Some(n) = self.editor.scene.nodes.iter().find(|n| n.id == id) {
                    if n.name != trimmed {
                        self.editor.undo.push_snapshot(&self.editor.scene);
                        if let Some(n_mut) =
                            self.editor.scene.nodes.iter_mut().find(|n| n.id == id)
                        {
                            n_mut.name = trimmed.to_string();
                        }
                        self.mark_dirty();
                    }
                }
            }
        }
    }

    pub(crate) fn draw_filesystem(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.strong("FileSystem");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Refresh").clicked() {
                    self.refresh_files(true);
                }
                ui.label(
                    RichText::new(format!("{}", self.editor.files.len()))
                        .small()
                        .weak(),
                );
            });
        });
        ui.add_space(3.0);
        egui::Frame::none()
            .fill(Color32::from_rgb(28, 32, 39))
            .inner_margin(egui::Margin::symmetric(6.0, 3.0))
            .rounding(3.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("<>  res://").monospace().small());
            });
        ui.add_space(3.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.editor.file_filter)
                .hint_text("Filter Files")
                .desired_width(ui.available_width()),
        );
        ui.separator();

        let filter = self.editor.file_filter.to_lowercase();
        let files_snapshot = self.editor.files.clone();
        let selected_path = self.editor.selected_file.as_ref().map(|f| f.full_path.clone());

        if files_snapshot.is_empty() {
            ui.label("No files indexed");
            return;
        }

        let mut commit_file_rename: Option<(PathBuf, String)> = None;
        let mut cancel_file_rename = false;

        ScrollArea::vertical()
            .id_salt("filesystem_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for item in &files_snapshot {
                    if !filter.is_empty() && !item.name.to_lowercase().contains(&filter) {
                        continue;
                    }
                    let depth = item.rel_path.matches('/').count();
                    ui.horizontal(|ui| {
                        ui.add_space((depth as f32) * 10.0);
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                        let (icon, col) = if item.is_dir {
                            ("▸", Color32::from_rgb(138, 180, 248))
                        } else {
                            match item.extension.as_deref() {
                                Some("rscene") => ("❖", Color32::from_rgb(120, 210, 255)),
                                Some("rs") | Some("toml") | Some("txt") => {
                                    ("◆", Color32::from_rgb(129, 201, 149))
                                }
                                Some("glb") | Some("gltf") | Some("obj") | Some("rmsh") => {
                                    ("◈", Color32::from_rgb(245, 185, 85))
                                }
                                Some("png") => ("▣", Color32::from_rgb(185, 145, 245)),
                                _ => ("•", Color32::from_rgb(189, 198, 214)),
                            }
                        };

                        if let Some((ref ren_path, ref mut draft)) = self.editor.renaming_file {
                            if ren_path == &item.full_path {
                                let resp = ui.add(
                                    egui::TextEdit::singleline(draft)
                                        .desired_width(ui.available_width().max(60.0)),
                                );
                                resp.request_focus();
                                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                    cancel_file_rename = true;
                                } else if ui.input(|i| i.key_pressed(egui::Key::Enter))
                                    || resp.lost_focus()
                                {
                                    commit_file_rename = Some((ren_path.clone(), draft.clone()));
                                }
                                return;
                            }
                        }

                        let row_w = ui.available_width().max(24.0);
                        let is_sel = selected_path.as_ref() == Some(&item.full_path);
                        let text = RichText::new(format!("{icon} {}", item.name)).color(col);
                        let resp = ui
                            .with_layout(
                                egui::Layout::top_down_justified(egui::Align::LEFT),

                                |ui| {
                                     ui.add(
                                        egui::Button::new(text)
                                            .selected(is_sel)
                                            .frame(is_sel)
                                            .min_size(egui::vec2(row_w, 20.0)),
                                    )
                                },
                            )
                            .inner
                            .interact(egui::Sense::click_and_drag());

                        if resp.drag_started() {
                            egui::DragAndDrop::set_payload(ui.ctx(), item.full_path.clone());
                        }
                        if item.is_dir {
                            if let Some(drag_path) =
                                egui::DragAndDrop::payload::<PathBuf>(ui.ctx())
                            {
                                if *drag_path != item.full_path && resp.hovered() {
                                    ui.painter().rect_stroke(
                                        resp.rect,
                                        2.0,
                                        egui::Stroke::new(1.5, Color32::from_rgb(120, 185, 255)),
                                    );
                                    if ui.input(|i| i.pointer.any_released()) {
                                        if let Some(fname) = drag_path.file_name() {
                                            let dest = item.full_path.join(fname);
                                            if fs::rename(&*drag_path, &dest).is_ok() {
                                                self.editor.selected_file = None;
                                                self.refresh_files(false);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if resp.clicked() {
                            self.editor.selected_file = Some(item.clone());
                            if matches!(
                                item.extension.as_deref(),
                                Some("rmsh") | Some("obj") | Some("glb") | Some("gltf") | Some("fbx")
                            ) {
                                self.editor.undo.push_snapshot(&self.editor.scene);
                                if let Some(node) = self.editor.scene.selected_node_mut() {
                                    node.asset_path = Some(format!("res://{}", item.rel_path));
                                    self.editor.scene_dirty = true;
                                } else {
                                    let _ = self.editor.undo.undo(&mut self.editor.scene);
                                }
                            }
                        }
                        if resp.double_clicked() && !item.is_dir {
                            match item.extension.as_deref() {
                                Some("rscene") => {
                                    self.request(PendingAction::Open(item.full_path.clone()));
                                }
                                Some("txt") => {
                                    if let Ok(text) = read_utf8_text(&item.full_path) {
                                        let preview =
                                            text.lines().take(5).collect::<Vec<_>>().join(" | ");
                                        self.editor
                                            .console
                                            .info(format!("{}: {preview}", item.rel_path));
                                    }
                                }
                                Some("rmsh") => {
                                    self.editor
                                        .console
                                        .info(format!("Assigned/queued mesh res://{}", item.rel_path));
                                }
                                _ => {}
                            }
                        }
                    });
                }
            });

        if cancel_file_rename {
            self.editor.renaming_file = None;
        } else if let Some((old_path, new_name)) = commit_file_rename {
            self.editor.renaming_file = None;
            let trimmed = new_name.trim();
            if !trimmed.is_empty() {
                if let Some(parent) = old_path.parent() {
                    let new_path = parent.join(trimmed);
                    if new_path != old_path {
                        match fs::rename(&old_path, &new_path) {
                            Ok(()) => {
                                self.editor.selected_file = None;
                                self.refresh_files(false);
                                self.editor.console.info(format!("Renamed to {trimmed}"));
                            }
                            Err(e) => {
                                self.editor.console.error(format!("Rename failed: {e}"));
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn draw_inspector(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.strong("Inspector");
            ui.add_space(8.0);
            ui.label(RichText::new("Signals").color(Color32::from_rgb(145, 155, 170)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new("••").weak());
            });
        });
        ui.add_space(4.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.editor.inspector_filter)
                .hint_text("Filter Properties")
                .desired_width(ui.available_width()),
        );
        ui.separator();

        let mut edited = false;
        let before = self.editor.scene.clone();
        let mesh_states_snapshot = self.editor.mesh_states.clone();
        let prop_filter = self.editor.inspector_filter.trim().to_lowercase();
        let matches_prop = |keys: &[&str]| -> bool {
            prop_filter.is_empty() || keys.iter().any(|k| k.contains(&prop_filter))
        };

        let res_root = self.resource_root();
        if let Some(node) = self.editor.scene.selected_node_mut() {
            egui::Frame::none()
                .fill(Color32::from_rgb(44, 52, 66))
                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                .rounding(3.0)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&node.name)
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(245, 140, 145)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(&node.kind).small().weak());
                        });
                    });
                });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if matches_prop(&["visible", "show", "hide"])
                    && ui.checkbox(&mut node.visible, "Visible").changed()
                {
                    edited = true;
                }
                if node.kind != "WorldEnvironment"
                    && matches_prop(&["shadow", "cast"])
                    && ui.checkbox(&mut node.cast_shadow, "Cast Shadow").changed()
                {
                    edited = true;
                }
            });

            if matches_prop(&["mesh", "box", "shape", "asset", "path", "rmsh", "status"]) {
                egui::Frame::none()
                    .fill(Color32::from_rgb(38, 44, 54))
                    .inner_margin(egui::Margin::same(6.0))
                    .rounding(3.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Mesh")
                                .strong()
                                .color(Color32::from_rgb(245, 185, 85)),
                        );
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Shape").small().weak());
                            let current_label = mesh_label_for_ref(node.asset_path.as_deref());
                            egui::ComboBox::from_id_salt("node_mesh_shape_combo")
                                .selected_text(current_label)
                                .show_ui(ui, |ui| {
                                    for (option_label, target_ref) in [
                                        ("None", None),
                                        ("Box", Some(BOX_MESH_REF)),
                                        ("Sphere", Some(SPHERE_MESH_REF)),
                                        ("Plane", Some(PLANE_MESH_REF)),
                                        ("Cylinder", Some(CYLINDER_MESH_REF)),
                                    ] {
                                        let selected_opt = match target_ref {
                                            None => node.asset_path.is_none(),
                                            Some(BOX_MESH_REF) => matches!(
                                                node.asset_path.as_deref(),
                                                Some("builtin://cube") | Some(BOX_MESH_REF)
                                            ),
                                            Some(other) => node.asset_path.as_deref() == Some(other),
                                        };
                                        if ui.selectable_label(selected_opt, option_label).clicked() {
                                            node.asset_path = target_ref.map(str::to_string);
                                            if target_ref.is_some() && node.kind == "Node3D" {
                                                node.kind = "MeshInstance3D".to_string();
                                            }
                                            edited = true;
                                        }
                                    }
                                });
                        });

                        let mut asset_buf = node.asset_path.clone().unwrap_or_default();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Resource").small().weak());
                            if ui.text_edit_singleline(&mut asset_buf).changed() {
                                let trimmed = asset_buf.trim().to_string();
                                node.asset_path = if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(trimmed)
                                };
                                edited = true;
                            }
                        });

                        if let Some(asset_ref) = &node.asset_path {
                            let mesh_id = asset_id_from_path(asset_ref);
                            let (status_label, status_col) = match mesh_states_snapshot.get(&mesh_id) {
                                Some(MeshLoadState::Pending) => (
                                    "Mesh: Pending...".to_string(),
                                    Color32::from_rgb(245, 195, 75),
                                ),
                                Some(MeshLoadState::Loaded) => {
                                    ("Mesh: Loaded".to_string(), Color32::from_rgb(129, 201, 149))
                                }
                                Some(MeshLoadState::Failed(err)) => (
                                    format!("Mesh: Failed ({err})"),
                                    Color32::from_rgb(240, 95, 105),
                                ),
                                None if asset_ref == "builtin://cube"
                                    || asset_ref == BOX_MESH_REF =>
                                {
                                    (
                                        "Mesh: Box (Ready)".to_string(),
                                        Color32::from_rgb(129, 201, 149),
                                    )
                                }
                                None => (
                                    "Mesh: Unloaded".to_string(),
                                    Color32::from_rgb(175, 185, 200),
                                ),
                            };
                            ui.label(RichText::new(status_label).small().color(status_col));
                        }
                    });
            }

            if node.kind != "WorldEnvironment"
                && matches_prop(&[
                    "material", "rmat", "albedo", "texture", "metallic", "roughness", "emission",
                    "uv",
                ])
            {
                let available_rmats: Vec<String> = self
                    .editor
                    .files
                    .iter()
                    .filter(|f| !f.is_dir && f.extension.as_deref() == Some("rmat"))
                    .map(|f| format!("res://{}", f.rel_path))
                    .collect();
                let available_textures: Vec<String> = self
                    .editor
                    .files
                    .iter()
                    .filter(|f| {
                        !f.is_dir
                            && matches!(
                                f.extension.as_deref(),
                                Some("png") | Some("jpg") | Some("jpeg") | Some("webp")
                            )
                    })
                    .map(|f| format!("res://{}", f.rel_path))
                    .collect();

                ui.add_space(4.0);
                egui::Frame::none()
                    .fill(Color32::from_rgb(38, 44, 54))
                    .inner_margin(egui::Margin::same(6.0))
                    .rounding(3.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Material (.rmat)")
                                    .strong()
                                    .color(Color32::from_rgb(195, 145, 250)),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("+ New .rmat").clicked() {
                                    let mat_dir = res_root.join("materials");
                                    let _ = std::fs::create_dir_all(&mat_dir);
                                    let safe_name: String = node
                                        .name
                                        .chars()
                                        .map(|c| {
                                            if c.is_ascii_alphanumeric() || c == '_' {
                                                c
                                            } else {
                                                '_'
                                            }
                                        })
                                        .collect();
                                    let rel = format!("materials/{}.rmat", safe_name.to_lowercase());
                                    let mat_ref = format!("res://{rel}");
                                    let default_mat = MaterialData::default();
                                    let _ = std::fs::write(
                                        res_root.join(&rel),
                                        default_mat.serialize_rmat(),
                                    );
                                    self.editor
                                        .material_cache
                                        .insert(mat_ref.clone(), default_mat);
                                    self.editor.dirty_materials.insert(mat_ref.clone());
                                    node.material_path = Some(mat_ref);
                                    edited = true;
                                }
                            });
                        });
                        ui.add_space(4.0);

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Slot").small().weak());
                            let current_mat_label =
                                node.material_path.as_deref().unwrap_or("None (Default)");
                            egui::ComboBox::from_id_salt("node_material_combo")
                                .selected_text(current_mat_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            node.material_path.is_none(),
                                            "None (Default)",
                                        )
                                        .clicked()
                                    {
                                        node.material_path = None;
                                        edited = true;
                                    }
                                    for rmat in &available_rmats {
                                        let sel =
                                            node.material_path.as_deref() == Some(rmat.as_str());
                                        if ui.selectable_label(sel, rmat).clicked() {
                                            node.material_path = Some(rmat.clone());
                                            self.editor.dirty_materials.insert(rmat.clone());
                                            edited = true;
                                        }
                                    }
                                });
                        });

                        if let Some(mat_ref) = node.material_path.clone() {
                            if !self.editor.material_cache.contains_key(&mat_ref) {
                                let stripped = mat_ref.strip_prefix("res://").unwrap_or(&mat_ref);
                                let loaded = read_utf8_text(&res_root.join(stripped))
                                    .ok()
                                    .and_then(|t| MaterialData::deserialize_rmat(&t).ok())
                                    .unwrap_or_default();
                                self.editor
                                    .material_cache
                                    .insert(mat_ref.clone(), loaded);
                                self.editor.dirty_materials.insert(mat_ref.clone());
                            }

                            if let Some(mat) = self.editor.material_cache.get_mut(&mat_ref) {
                                let mut mat_changed = false;
                                ui.add_space(4.0);

                             ui.horizontal(|ui| {
                                 ui.label(RichText::new("Albedo").small().weak());
                                 if ui.color_edit_button_rgb(&mut mat.albedo_color).changed() {
                                     mat_changed = true;
                                 }
                             });

                             ui.horizontal(|ui| {
                                 ui.label(RichText::new("Texture").small().weak());
                                 let tex_label =
                                     mat.albedo_texture.as_deref().unwrap_or("None");
                                 egui::ComboBox::from_id_salt("mat_albedo_tex_combo")
                                     .selected_text(tex_label)
                                     .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    mat.albedo_texture.is_none(),
                                                    "None",
                                                )
                                                .clicked()
                                            {
                                                mat.albedo_texture = None;
                                                mat_changed = true;
                                            }
                                            for tex in &available_textures {
                                                let sel = mat.albedo_texture.as_deref()
                                                    == Some(tex.as_str());
                                                if ui.selectable_label(sel, tex).clicked() {
                                                    mat.albedo_texture = Some(tex.clone());
                                                    mat_changed = true;
                                                }
                                            }
                                        });
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Metallic").small().weak());
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut mat.metallic)
                                                .speed(0.01)
                                                .range(0.0..=1.0),
                                        )
                                        .changed()
                                    {
                                        mat_changed = true;
                                    }
                                    ui.label(RichText::new("Rough").small().weak());
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut mat.roughness)
                                                .speed(0.01)
                                                .range(0.04..=1.0),
                                        )
                                        .changed()
                                    {
                                        mat_changed = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Metal Tex").small().weak());
                                    let m_label =
                                        mat.metallic_texture.as_deref().unwrap_or("None");
                                    egui::ComboBox::from_id_salt("mat_metal_tex_combo")
                                        .selected_text(m_label)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    mat.metallic_texture.is_none(),
                                                    "None",
                                                )
                                                .clicked()
                                            {
                                                mat.metallic_texture = None;
                                                mat_changed = true;
                                            }
                                            for tex in &available_textures {
                                                let sel = mat.metallic_texture.as_deref()
                                                    == Some(tex.as_str());
                                                if ui.selectable_label(sel, tex).clicked() {
                                                    mat.metallic_texture = Some(tex.clone());
                                                    mat_changed = true;
                                                }
                                            }
                                        });
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Rough Tex").small().weak());
                                    let r_label =
                                        mat.roughness_texture.as_deref().unwrap_or("None");
                                    egui::ComboBox::from_id_salt("mat_rough_tex_combo")
                                        .selected_text(r_label)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    mat.roughness_texture.is_none(),
                                                    "None",
                                                )
                                                .clicked()
                                            {
                                                mat.roughness_texture = None;
                                                mat_changed = true;
                                            }
                                            for tex in &available_textures {
                                                let sel = mat.roughness_texture.as_deref()
                                                    == Some(tex.as_str());
                                                if ui.selectable_label(sel, tex).clicked() {
                                                    mat.roughness_texture = Some(tex.clone());
                                                    mat_changed = true;
                                                }
                                            }
                                        });
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Emission").small().weak());
                                    if ui.color_edit_button_rgb(&mut mat.emission_color).changed()
                                    {
                                        mat_changed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut mat.emission_energy)
                                                .speed(0.05)
                                                .range(0.0..=10.0)
                                                .prefix("Energy "),
                                        )
                                        .changed()
                                    {
                                        mat_changed = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Emit Tex").small().weak());
                                    let e_label =
                                        mat.emission_texture.as_deref().unwrap_or("None");
                                    egui::ComboBox::from_id_salt("mat_emit_tex_combo")
                                        .selected_text(e_label)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    mat.emission_texture.is_none(),
                                                    "None",
                                                )
                                                .clicked()
                                            {
                                                mat.emission_texture = None;
                                                mat_changed = true;
                                            }
                                            for tex in &available_textures {
                                                let sel = mat.emission_texture.as_deref()
                                                    == Some(tex.as_str());
                                                if ui.selectable_label(sel, tex).clicked() {
                                                    mat.emission_texture = Some(tex.clone());
                                                    mat_changed = true;
                                                }
                                            }
                                        });
                                });

                                                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Emit Mode").small().weak());
                                    if ui
                                        .selectable_label(!mat.emission_add, "Multiply")
                                        .clicked()
                                        && mat.emission_add
                                    {
                                        mat.emission_add = false;
                                        mat_changed = true;
                                    }
                                    if ui
                                        .selectable_label(mat.emission_add, "Add")
                                        .clicked()
                                        && !mat.emission_add
                                    {
                                        mat.emission_add = true;
                                        mat_changed = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("UV Scale").small().weak());
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut mat.uv_scale[0])
                                                .speed(0.05)
                                                .prefix("X "),
                                        )
                                        .changed()
                                    {
                                        mat_changed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut mat.uv_scale[1])
                                                .speed(0.05)
                                                .prefix("Y "),
                                        )
                                        .changed()
                                    {
                                        mat_changed = true;
                                    }
                                });

                                if mat_changed {
                                    self.editor.dirty_materials.insert(mat_ref.clone());
                                    let stripped =
                                        mat_ref.strip_prefix("res://").unwrap_or(&mat_ref);
                                    let _ = std::fs::write(
                                        res_root.join(stripped),
                                        mat.serialize_rmat(),
                                    );
                                }
                            }
                        }
                    });
            }

            let show_pos = matches_prop(&["transform", "position", "pos", "x", "y", "z"]);
            let show_rot = matches_prop(&["transform", "rotation", "rot", "rx", "ry", "rz"]);
            let show_scale = matches_prop(&["transform", "scale", "sx", "sy", "sz"]);
            let ctrl = ui.input(|i| i.modifiers.ctrl);

            if show_pos || show_rot || show_scale {
                ui.separator();
                egui::Frame::none()
                    .fill(Color32::from_rgb(38, 44, 54))
                    .inner_margin(egui::Margin::same(6.0))
                    .rounding(3.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Transform")
                                .strong()
                                .color(Color32::from_rgb(130, 195, 255)),
                        );
                        ui.add_space(4.0);

                                                fn row_well<F: FnOnce(&mut Ui)>(ui: &mut Ui, add_contents: F) {
                            egui::Frame::none()
                                .fill(Color32::from_rgb(28, 32, 39))
                                .inner_margin(egui::Margin::symmetric(6.0, 4.0))
                                .rounding(3.0)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    add_contents(ui);
                                });
                        }

                        let axis_colors = [
                            Color32::from_rgb(240, 120, 130),
                            Color32::from_rgb(145, 225, 135),
                            Color32::from_rgb(125, 185, 255),
                        ];

                        if show_pos {
                            row_well(ui, |ui| {
                                ui.label(RichText::new("Position").small().weak());
                                ui.add_space(2.0);
                                ui.columns(3, |cols| {
                                    for (axis_idx, label) in ["X", "Y", "Z"].iter().enumerate() {
                                        cols[axis_idx].horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            ui.label(
                                                RichText::new(*label)
                                                    .strong()
                                                    .color(axis_colors[axis_idx]),
                                            );
                                            let w = ui.available_width();
                                            let resp = ui.add_sized(
                                                [w, 18.0],
                                                egui::DragValue::new(
                                                    &mut node.transform.position[axis_idx],
                                                )
                                                .speed(0.05),
                                            );
                                            if resp.changed() {
                                                if ctrl && self.editor.snap_step > 0.0 {
                                                    let s = self.editor.snap_step;
                                                    node.transform.position[axis_idx] =
                                                        (node.transform.position[axis_idx] / s).round() * s;
                                                }
                                                edited = true;
                                            }
                                        });
                                    }
                                });
                            });
                        }

                        if show_rot {
                            ui.add_space(4.0);
                            row_well(ui, |ui| {
                                ui.label(RichText::new("Rotation").small().weak());
                                ui.add_space(2.0);
                                ui.columns(3, |cols| {
                                    for (axis_idx, label) in ["X", "Y", "Z"].iter().enumerate() {
                                        cols[axis_idx].horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            ui.label(
                                                RichText::new(*label)
                                                    .strong()
                                                    .color(axis_colors[axis_idx]),
                                            );
                                            let w = ui.available_width();
                                            let resp = ui.add_sized(
                                                [w, 18.0],
                                                egui::DragValue::new(
                                                    &mut node.transform.rotation_deg[axis_idx],
                                                )
                                                .speed(0.5)
                                                .suffix("°"),
                                            );
                                            if resp.changed() {
                                                if ctrl && self.editor.snap_angle_deg > 0.0 {
                                                    let a = self.editor.snap_angle_deg;
                                                    node.transform.rotation_deg[axis_idx] =
                                                        (node.transform.rotation_deg[axis_idx] / a).round() * a;
                                                }
                                                edited = true;
                                            }
                                        });
                                    }
                                });
                            });
                        }

                        if show_scale {
                            ui.add_space(4.0);
                            row_well(ui, |ui| {
                                ui.label(RichText::new("Scale").small().weak());
                                ui.add_space(2.0);
                                ui.columns(3, |cols| {
                                    for (axis_idx, label) in ["X", "Y", "Z"].iter().enumerate() {
                                        cols[axis_idx].horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            ui.label(
                                                RichText::new(*label)
                                                    .strong()
                                                    .color(axis_colors[axis_idx]),
                                            );
                                            let w = ui.available_width();
                                            let resp = ui.add_sized(
                                                [w, 18.0],
                                                egui::DragValue::new(
                                                    &mut node.transform.scale[axis_idx],
                                                )
                                                .speed(0.05)
                                                .range(0.001..=10_000.0),
                                            );
                                            if resp.changed() {
                                                if ctrl && self.editor.snap_step > 0.0 {
                                                    let s = self.editor.snap_step;
                                                    node.transform.scale[axis_idx] =
                                                        ((node.transform.scale[axis_idx] / s).round() * s).max(0.001);
                                                }
                                                edited = true;
                                            }
                                        });
                                    }
                                });
                            });
                        }
                    });
                }
            }

        if self
            .editor
            .scene
            .selected_node()
            .is_some_and(|n| n.kind == "WorldEnvironment")
        {
            ui.separator();
            let env = &mut self.editor.scene.environment;
            egui::Frame::none()
                .fill(Color32::from_rgb(38, 44, 54))
                .inner_margin(egui::Margin::same(6.0))
                .rounding(3.0)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("Environment (Procedural Sky)")
                            .strong()
                            .color(Color32::from_rgb(130, 195, 255)),
                    );
                    ui.add_space(4.0);

                    if ui
                        .checkbox(&mut env.sky_enabled, "Enable Procedural Sky")
                        .changed()
                    {
                        edited = true;
                    }
                    if ui
                        .checkbox(&mut env.shadows_enabled, "Enable Sun Shadows")
                        .changed()
                    {
                        edited = true;
                    }
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Sky Top").small().weak());
                        if ui.color_edit_button_rgb(&mut env.sky_top_color).changed() {
                            edited = true;
                        }
                        ui.label(RichText::new("Horizon").small().weak());
                        if ui
                            .color_edit_button_rgb(&mut env.sky_horizon_color)
                            .changed()
                        {
                            edited = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ground").small().weak());
                        if ui
                            .color_edit_button_rgb(&mut env.ground_horizon_color)
                            .changed()
                        {
                            edited = true;
                        }
                        ui.label(RichText::new("Bottom").small().weak());
                        if ui
                            .color_edit_button_rgb(&mut env.ground_bottom_color)
                            .changed()
                        {
                            edited = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Sky Curve").small().weak());
                        if ui
                            .add(
                                egui::DragValue::new(&mut env.sky_curve)
                                    .speed(0.01)
                                    .range(0.05..=2.0),
                            )
                            .changed()
                        {
                            edited = true;
                        }
                    });

                    ui.separator();
                    ui.label(
                        RichText::new("Sun & Ambient Light")
                            .strong()
                            .color(Color32::from_rgb(245, 195, 95)),
                    );
                    ui.add_space(2.0);

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Azimuth").small().weak());
                        if ui
                            .add(
                                egui::DragValue::new(&mut env.sun_azimuth_deg)
                                    .speed(1.0)
                                    .range(-180.0..=180.0)
                                    .suffix("°"),
                            )
                            .changed()
                        {
                            edited = true;
                        }
                        ui.label(RichText::new("Elevation").small().weak());
                        if ui
                            .add(
                                egui::DragValue::new(&mut env.sun_elevation_deg)
                                    .speed(1.0)
                                    .range(-90.0..=90.0)
                                    .suffix("°"),
                            )
                            .changed()
                        {
                            edited = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Sun").small().weak());
                        if ui.color_edit_button_rgb(&mut env.sun_color).changed() {
                            edited = true;
                        }
                        if ui
                            .add(
                                egui::DragValue::new(&mut env.sun_energy)
                                    .speed(0.02)
                                    .range(0.0..=5.0)
                                    .prefix("Energy "),
                            )
                            .changed()
                        {
                            edited = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ambient").small().weak());
                        if ui.color_edit_button_rgb(&mut env.ambient_color).changed() {
                            edited = true;
                        }
                        if ui
                            .add(
                                egui::DragValue::new(&mut env.ambient_energy)
                                    .speed(0.02)
                                    .range(0.0..=3.0)
                                    .prefix("Energy "),
                            )
                            .changed()
                        {
                            edited = true;
                        }
                    });
                });
        }

        if let Some(file) = self.editor.selected_file.clone() {
            let is_img = matches!(
                file.extension.as_deref(),
                Some("png") | Some("jpg") | Some("jpeg") | Some("webp")
            );
            if is_img {
                ui.separator();
                egui::Frame::none()
                    .fill(Color32::from_rgb(38, 44, 54))
                    .inner_margin(egui::Margin::same(6.0))
                    .rounding(3.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Texture Preview")
                                .strong()
                                .color(Color32::from_rgb(185, 145, 245)),
                        );
                        ui.label(RichText::new(format!("res://{}", file.rel_path)).small().weak());
                        ui.add_space(4.0);

                        if !self.editor.texture_previews.contains_key(&file.full_path) {
                            if let Ok(img) = image::open(&file.full_path) {
                                let rgba = img.to_rgba8();
                                let size = [rgba.width() as usize, rgba.height() as usize];
                                let color_img = egui::ColorImage::from_rgba_unmultiplied(
                                    size,
                                    rgba.as_raw(),
                                );
                                let handle = ui.ctx().load_texture(
                                    format!("tex_preview_{}", file.rel_path),
                                    color_img,
                                    egui::TextureOptions::NEAREST,
                                );
                                self.editor
                                    .texture_previews
                                    .insert(file.full_path.clone(), (handle, size));
                            }
                        }

                        if let Some((handle, [w, h])) =
                            self.editor.texture_previews.get(&file.full_path)
                        {
                            ui.label(RichText::new(format!("{w} × {h} px")).small().weak());
                            ui.add_space(4.0);
                            let max_w = ui.available_width().max(32.0);
                            let aspect = (*h as f32) / (*w as f32).max(1.0);
                            let disp_h = (max_w * aspect).min(220.0);
                            let disp_w = disp_h / aspect.max(0.001);
                            ui.image((handle.id(), egui::vec2(disp_w, disp_h)));
                        } else {
                            ui.colored_label(
                                Color32::from_rgb(240, 95, 105),
                                "Could not decode image",
                            );
                        }
                    });
            }
        }

        if edited {
            if !self.editor.inspector_editing {
                self.editor.undo.push_snapshot(&before);
                self.editor.inspector_editing = true;
            }
            self.mark_dirty();
        }
        let ctx = ui.ctx();
        if !ctx.input(|i| i.pointer.any_down()) && ctx.memory(|m| m.focused()).is_none() {
            self.editor.inspector_editing = false;
        }
    }

    pub(crate) fn draw_bottom_tabs(&mut self, ui: &mut Ui) {
        let tab_strip_h = 26.0;
        let body_h = (ui.available_height() - tab_strip_h - 4.0).max(24.0);

        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| match self.editor.bottom_tab {
                BottomTab::Console => {
                    ui.horizontal(|ui| {
                        ui.label("Filter Messages");
                        ui.text_edit_singleline(&mut self.editor.console_filter);
                        if ui.small_button("Clear").clicked() {
                            self.editor.console.clear();
                        }
                    });
                    ui.separator();

                    let filter = self.editor.console_filter.to_lowercase();
                    let cmd_row_h = 26.0;
                    let scroll_h = (ui.available_height() - cmd_row_h).max(16.0);
                    ScrollArea::vertical()
                        .id_salt("console_log_scroll")
                        .min_scrolled_height(scroll_h)
                        .max_height(scroll_h)
                        .auto_shrink([false, false])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for entry in &self.editor.console.entries {
                                if !filter.is_empty()
                                    && !entry.message.to_lowercase().contains(&filter)
                                {
                                    continue;
                                }
                                let color = match entry.level {
                                    LogLevel::Info => Color32::from_rgb(205, 214, 226),
                                    LogLevel::Warn => Color32::from_rgb(245, 195, 75),
                                    LogLevel::Error => Color32::from_rgb(240, 95, 105),
                                };
                                ui.colored_label(color, &entry.message);
                            }
                        });

                    let mut submitted = false;
                    ui.horizontal(|ui| {
                        ui.label(">");
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.editor.command_input)
                                .hint_text("help, new_scene, save_scene [name], load_scene [name], spawn_node, undo, redo..."),
                        );
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            submitted = true;
                            resp.request_focus();
                        }
                        if ui.small_button("Run").clicked() {
                            submitted = true;
                        }
                    });
                    if submitted {
                        let cmd = std::mem::take(&mut self.editor.command_input);
                        self.run_console_command(&cmd);
                    }
                }
                BottomTab::Debug => {
                    ui.horizontal(|ui| {
                        ui.label(format!("FPS: {:.1}", self.fps_smoothed));
                        ui.separator();
                        ui.label(format!("Nodes: {}", self.editor.scene.nodes.len()));
                        ui.separator();
                        ui.label(format!(
                            "Cam Pos: ({:.2}, {:.2}, {:.2})",
                            self.camera.position.x, self.camera.position.y, self.camera.position.z
                        ));
                        ui.separator();
                        ui.label(format!(
                            "Yaw/Pitch: ({:.1}°, {:.1}°)",
                            self.camera.yaw.to_degrees(),
                            self.camera.pitch.to_degrees()
                        ));
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.editor.auto_spin_selected, "Auto-spin Selected");
                        ui.checkbox(&mut self.editor.show_grid_info, "Show Viewport Help");
                        if ui.button("Save As...").clicked() {
                            self.open_dialog(DialogMode::Save);
                        }
                        if ui.button("Reload").clicked() {
                            self.load_scene_file();
                        }
                        if ui.button("New Empty").clicked() {
                            self.new_empty_scene();
                        }
                        if ui.button("Reset Camera").clicked() {
                            self.camera = Camera3D::default();
                        }
                        if ui.button("Focus Target (F)").clicked() {
                            self.focus_selection_or_origin();
                        }
                    });
                }
            },
        );

        egui::Frame::none()
            .fill(Color32::from_rgb(28, 32, 39))
            .inner_margin(egui::Margin::symmetric(4.0, 2.0))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.editor.bottom_tab, BottomTab::Console, "Output");
                    ui.selectable_value(&mut self.editor.bottom_tab, BottomTab::Debug, "Debugger");
                    if self.editor.scene_dirty {
                        ui.label(
                            RichText::new("* Unsaved")
                                .small()
                                .color(Color32::from_rgb(245, 195, 75)),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("Rustic 0.4.3").small().weak());
                    });
                });
            });
    }

    pub(crate) fn apply_godot_theme(&self, ctx: &egui::Context) {
        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        style.spacing.window_margin = egui::Margin::same(6.0);
        style.visuals.dark_mode = true;
        style.visuals.panel_fill = Color32::from_rgb(36, 41, 49);
        style.visuals.window_fill = Color32::from_rgb(36, 41, 49);
        style.visuals.extreme_bg_color = Color32::from_rgb(24, 28, 34);
        style.visuals.faint_bg_color = Color32::from_rgb(44, 50, 60);
        style.visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(36, 41, 49);
        style.visuals.widgets.noninteractive.fg_stroke =
            egui::Stroke::new(1.0_f32, Color32::from_rgb(212, 218, 228));
        style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(48, 55, 66);
        style.visuals.widgets.inactive.fg_stroke =
            egui::Stroke::new(1.0_f32, Color32::from_rgb(205, 212, 224));
        style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(62, 72, 88);
        style.visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
        style.visuals.widgets.active.bg_fill = Color32::from_rgb(76, 132, 206);
        style.visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
        style.visuals.selection.bg_fill = Color32::from_rgb(68, 122, 196);
        style.visuals.selection.stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
        ctx.set_style(style);
    }

    pub(crate) fn build_editor_ui(&mut self, ctx: &egui::Context) {
        self.apply_godot_theme(ctx);

        let total_w = ctx
            .screen_rect()
            .width()
            .max(MIN_DOCK_W * 2.0 + MIN_VIEWPORT_W);
        let total_h = ctx
            .screen_rect()
            .height()
            .max(MIN_BOTTOM_H + MIN_VIEWPORT_H);
        EditorState::clamp_layout(
            total_w,
            total_h,
            &mut self.left_dock_w,
            &mut self.right_dock_w,
            &mut self.bottom_dock_h,
            &mut self.tree_split_ratio,
        );

        egui::TopBottomPanel::top("top_menubar")
            .frame(
                egui::Frame::none()
                    .fill(Color32::from_rgb(29, 33, 40))
                    .inner_margin(egui::Margin::symmetric(8.0, 3.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let scene_label = if self.editor.scene_dirty {
                        format!("{}*", self.active_scene_name)
                    } else {
                        self.active_scene_name.clone()
                    };
                    if ui
                        .button(RichText::new("Save (Ctrl+S)").color(Color32::from_rgb(210, 216, 226)))
                        .clicked()
                    {
                        self.save_current();
                    }
                    if ui.button("Save As").clicked() {
                        self.open_dialog(DialogMode::Save);
                    }
                    if ui.button("Open").clicked() {
                        self.open_dialog(DialogMode::Open);
                    }
                    if ui
                        .button(RichText::new("New").color(Color32::from_rgb(210, 216, 226)))
                        .clicked()
                    {
                        self.new_empty_scene();
                    }
                    if ui
                        .button(RichText::new("Reload").color(Color32::from_rgb(210, 216, 226)))
                        .clicked()
                    {
                        self.load_scene_file();
                    }
                    ui.label(
                        RichText::new(format!("{scene_label}.rscene"))
                            .small()
                            .weak(),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Reset Cam").clicked() {
                            self.camera = Camera3D::default();
                        }
                        if ui.small_button("Focus (F)").clicked() {
                            self.focus_selection_or_origin();
                        }
                        if self.editor.show_grid_info {
                            ui.label(
                                RichText::new(format!("FPS: {:.0}", self.fps_smoothed))
                                    .small()
                                    .weak(),
                            );
                        }
                    });
                });
            });

        egui::SidePanel::left("left_dock")
            .exact_width(self.left_dock_w)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(Color32::from_rgb(33, 38, 46))
                    .inner_margin(egui::Margin::same(4.0)),
            )
            .show(ctx, |ui| {
                let inner_h = ui.available_height();
                let split_h = SPLITTER_THICKNESS;
                let usable_h = (inner_h - split_h).max(MIN_TREE_PANE_H * 2.0);
                let min_ratio = (MIN_TREE_PANE_H / usable_h).clamp(0.15, 0.45);
                let max_ratio = (1.0 - min_ratio).max(min_ratio);
                self.tree_split_ratio = self.tree_split_ratio.clamp(min_ratio, max_ratio);

                let top_h = (usable_h * self.tree_split_ratio).max(MIN_TREE_PANE_H);
                let bot_h = (usable_h - top_h).max(MIN_TREE_PANE_H);

                egui::Frame::group(ui.style())
                    .fill(Color32::from_rgb(38, 44, 53))
                    .inner_margin(egui::Margin::same(4.0))
                    .show(ui, |ui| {
                        ui.set_min_height((top_h - 8.0).max(24.0));
                        ui.set_max_height((top_h - 8.0).max(24.0));
                        self.draw_scene_tree(ui);
                    });

                let (v_split_rect, v_split_resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), split_h),
                    egui::Sense::drag(),
                );
                if v_split_resp.hovered() || v_split_resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
                }
                if v_split_resp.dragged() {
                    let next_ratio = self.tree_split_ratio
                        + v_split_resp.drag_delta().y / usable_h.max(1.0);
                    self.tree_split_ratio = next_ratio.clamp(min_ratio, max_ratio);
                }
                ui.painter().rect_filled(
                    v_split_rect,
                    2.0,
                    if v_split_resp.hovered() || v_split_resp.dragged() {
                        Color32::from_rgb(95, 155, 235)
                    } else {
                        Color32::from_rgb(56, 63, 76)
                    },
                );

                egui::Frame::group(ui.style())
                    .fill(Color32::from_rgb(35, 40, 48))
                    .inner_margin(egui::Margin::same(4.0))
                    .show(ui, |ui| {
                        ui.set_min_height((bot_h - 8.0).max(24.0));
                        ui.set_max_height((bot_h - 8.0).max(24.0));
                        self.draw_filesystem(ui);
                    });
            });

        egui::SidePanel::left("left_splitter")
            .exact_width(SPLITTER_THICKNESS)
            .resizable(false)
            .frame(egui::Frame::none().fill(Color32::from_rgb(29, 33, 40)))
            .show(ctx, |ui| {
                let (r, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::drag());
                if resp.hovered() || resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
                if resp.dragged() {
                    self.left_dock_w += resp.drag_delta().x;
                    EditorState::clamp_layout(
                        total_w,
                        total_h,
                        &mut self.left_dock_w,
                        &mut self.right_dock_w,
                        &mut self.bottom_dock_h,
                        &mut self.tree_split_ratio,
                    );
                }
                ui.painter().rect_filled(
                    r,
                    0.0,
                    if resp.hovered() || resp.dragged() {
                        Color32::from_rgb(95, 155, 235)
                    } else {
                        Color32::from_rgb(56, 63, 76)
                    },
                );
            });

        egui::SidePanel::right("right_inspector")
            .exact_width(self.right_dock_w)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(Color32::from_rgb(35, 40, 48))
                    .inner_margin(egui::Margin::same(6.0)),
            )
            .show(ctx, |ui| {
                self.draw_inspector(ui);
            });

        egui::SidePanel::right("right_splitter")
            .exact_width(SPLITTER_THICKNESS)
            .resizable(false)
            .frame(egui::Frame::none().fill(Color32::from_rgb(29, 33, 40)))
            .show(ctx, |ui| {
                let (r, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::drag());
                if resp.hovered() || resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
                if resp.dragged() {
                    self.right_dock_w -= resp.drag_delta().x;
                    EditorState::clamp_layout(
                        total_w,
                        total_h,
                        &mut self.left_dock_w,
                        &mut self.right_dock_w,
                        &mut self.bottom_dock_h,
                        &mut self.tree_split_ratio,
                    );
                }
                ui.painter().rect_filled(
                    r,
                    0.0,
                    if resp.hovered() || resp.dragged() {
                        Color32::from_rgb(95, 155, 235)
                    } else {
                        Color32::from_rgb(56, 63, 76)
                    },
                );
            });

        egui::TopBottomPanel::bottom("bottom_dock")
            .exact_height(self.bottom_dock_h)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(Color32::from_rgb(33, 38, 46))
                    .inner_margin(egui::Margin::same(6.0)),
            )
            .show(ctx, |ui| {
                let (bar_rect, bar_resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), SPLITTER_THICKNESS),
                    egui::Sense::drag(),
                );
                if bar_resp.hovered() || bar_resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
                }
                if bar_resp.dragged() {
                    self.bottom_dock_h -= bar_resp.drag_delta().y;
                    EditorState::clamp_layout(
                        total_w,
                        total_h,
                        &mut self.left_dock_w,
                        &mut self.right_dock_w,
                        &mut self.bottom_dock_h,
                        &mut self.tree_split_ratio,
                    );
                }
                ui.painter().rect_filled(
                    bar_rect,
                    2.0,
                    if bar_resp.hovered() || bar_resp.dragged() {
                        Color32::from_rgb(95, 155, 235)
                    } else {
                        Color32::from_rgb(58, 66, 80)
                    },
                );
                self.draw_bottom_tabs(ui);
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::TRANSPARENT))
            .show(ctx, |ui| {
                egui::TopBottomPanel::top("viewport_topbar")
                    .frame(
                        egui::Frame::none()
                            .fill(Color32::from_rgb(38, 44, 53))
                            .inner_margin(egui::Margin::symmetric(6.0, 4.0)),
                    )
                    .show_inside(ui, |ui| {
                        ui.horizontal(|ui| {
                            let _ = ui.selectable_label(true, RichText::new("Perspective").strong());
                            ui.separator();
                            ui.selectable_value(
                                &mut self.editor.gizmo_mode,
                                GizmoMode::None,
                                "Gizmo Off (Q)",
                            );
                            ui.selectable_value(
                                &mut self.editor.gizmo_mode,
                                GizmoMode::Move,
                                "Move (W)",
                            );
                            ui.selectable_value(
                                &mut self.editor.gizmo_mode,
                                GizmoMode::Rotate,
                                "Rotate (E)",
                            );
                            ui.selectable_value(
                                &mut self.editor.gizmo_mode,
                                GizmoMode::Scale,
                                "Scale (R)",
                            );
                            ui.separator();
                            let space = if self.editor.gizmo_local { "Local (T)" } else { "Global (T)" };
                            if ui.button(space).clicked() {
                                self.editor.gizmo_local = !self.editor.gizmo_local;
                            }
                                                        ui.separator();
                            ui.label(RichText::new("Snap (Ctrl):").small().weak());
                            ui.add(
                                egui::DragValue::new(&mut self.editor.snap_step)
                                    .speed(0.05)
                                    .range(0.01..=100.0)
                                    .prefix("Step "),
                            );
                            ui.add(
                                egui::DragValue::new(&mut self.editor.snap_angle_deg)
                                    .speed(1.0)
                                    .range(1.0..=180.0)
                                    .suffix("°"),
                            );
                        });
                    });

                let rect = ui.available_rect_before_wrap();
                ctx.data_mut(|d| d.insert_temp(egui::Id::new("viewport_rect"), rect));
            });

        self.draw_save_scene_popup(ctx);
        self.draw_prompts(ctx);
    }
}
