use glam::{EulerRot, Mat4, Quat, Vec3};

pub const SCENE_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq)]
pub struct Transform3D {
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for Transform3D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform3D {
    pub fn rotation(&self) -> Quat {
        Quat::from_euler(
            EulerRot::YXZ,
            self.rotation_deg[1].to_radians(),
            self.rotation_deg[0].to_radians(),
            self.rotation_deg[2].to_radians(),
        )
    }

    pub fn set_rotation(&mut self, q: Quat) {
        let (y, x, z) = q.normalize().to_euler(EulerRot::YXZ);
        self.rotation_deg = [x.to_degrees(), y.to_degrees(), z.to_degrees()];
    }

    pub fn to_local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            self.rotation(),
            Vec3::from_array(self.position),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaterialData {
    pub albedo_color: [f32; 3],
    pub albedo_texture: Option<String>,
    pub metallic: f32,
    pub metallic_texture: Option<String>,
    pub roughness: f32,
    pub roughness_texture: Option<String>,
    pub emission_color: [f32; 3],
    pub emission_energy: f32,
    pub emission_texture: Option<String>,
    pub emission_add: bool,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            albedo_color: [1.0, 1.0, 1.0],
            albedo_texture: None,
            metallic: 0.0,
            metallic_texture: None,
            roughness: 0.55,
            roughness_texture: None,
            emission_color: [0.0, 0.0, 0.0],
            emission_energy: 0.0,
            emission_texture: None,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            emission_add: false,
        }
    }
}

impl MaterialData {
    pub fn serialize_rmat(&self) -> String {
        let tex = self.albedo_texture.as_deref().unwrap_or("");
        let m_tex = self.metallic_texture.as_deref().unwrap_or("");
        let r_tex = self.roughness_texture.as_deref().unwrap_or("");
        let e_tex = self.emission_texture.as_deref().unwrap_or("");
        format!(
            "albedo_color={},{},{}\nalbedo_texture={}\nmetallic={}\nmetallic_texture={}\nroughness={}\nroughness_texture={}\nemission_color={},{},{}\nemission_energy={}\nemission_texture={}\nemission_add={}\nuv_scale={},{}\nuv_offset={},{}\n",
            self.albedo_color[0], self.albedo_color[1], self.albedo_color[2],
            escape_field(tex),
            self.metallic,
            escape_field(m_tex),
            self.roughness,
            escape_field(r_tex),
            self.emission_color[0], self.emission_color[1], self.emission_color[2],
            self.emission_energy,
            escape_field(e_tex),
            self.emission_add,
            self.uv_scale[0], self.uv_scale[1],
            self.uv_offset[0], self.uv_offset[1],
        )
    }

    pub fn deserialize_rmat(text: &str) -> Result<Self, String> {
        let mut mat = Self::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k.trim() {
                "albedo_color" => {
                    if let Some(c) = parse_vec3(v.trim()) {
                        mat.albedo_color = c;
                    }
                }
                "albedo_texture" => {
                    let s = unescape_field(v.trim());
                    mat.albedo_texture = if s.is_empty() { None } else { Some(s) };
                }
                "metallic" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        mat.metallic = val.clamp(0.0, 1.0);
                    }
                }
                "metallic_texture" => {
                    let s = unescape_field(v.trim());
                    mat.metallic_texture = if s.is_empty() { None } else { Some(s) };
                }
                "roughness" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        mat.roughness = val.clamp(0.02, 1.0);
                    }
                }
                "roughness_texture" => {
                    let s = unescape_field(v.trim());
                    mat.roughness_texture = if s.is_empty() { None } else { Some(s) };
                }
                "emission_color" => {
                    if let Some(c) = parse_vec3(v.trim()) {
                        mat.emission_color = c;
                    }
                }
                "emission_energy" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        mat.emission_energy = val.max(0.0);
                    }
                }
                "emission_texture" => {
                    let s = unescape_field(v.trim());
                    mat.emission_texture = if s.is_empty() { None } else { Some(s) };
                }
                "emission_add" => {
                    if let Ok(val) = v.trim().parse::<bool>() {
                        mat.emission_add = val;
                    }
                }
                "uv_scale" => {
                    if let Some(uv) = parse_vec2(v.trim()) {
                        mat.uv_scale = uv;
                    }
                }
                "uv_offset" => {
                    if let Some(uv) = parse_vec2(v.trim()) {
                        mat.uv_offset = uv;
                    }
                }
                _ => {}
            }
        }
        Ok(mat)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneNode {
    pub id: u64,
    pub name: String,
    pub kind: String,
    pub visible: bool,
    pub cast_shadow: bool,
    pub parent: Option<u64>,
    pub transform: Transform3D,
    pub asset_path: Option<String>,
    pub material_path: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentSettings {
    pub sky_enabled: bool,
    pub shadows_enabled: bool,
    pub sky_top_color: [f32; 3],
    pub sky_horizon_color: [f32; 3],
    pub ground_horizon_color: [f32; 3],
    pub ground_bottom_color: [f32; 3],
    pub sky_curve: f32,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub sun_color: [f32; 3],
    pub sun_energy: f32,
    pub ambient_color: [f32; 3],
    pub ambient_energy: f32,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            sky_enabled: true,
            shadows_enabled: true,
            sky_top_color: [0.16, 0.34, 0.62],
            sky_horizon_color: [0.55, 0.68, 0.84],
            ground_horizon_color: [0.24, 0.25, 0.28],
            ground_bottom_color: [0.08, 0.09, 0.11],
            sky_curve: 0.25,
            sun_azimuth_deg: 25.0,
            sun_elevation_deg: 48.0,
            sun_color: [1.0, 0.96, 0.88],
            sun_energy: 1.0,
            ambient_color: [0.24, 0.34, 0.52],
            ambient_energy: 0.35,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SceneTree {
    pub nodes: Vec<SceneNode>,
    pub selected_id: Option<u64>,
    pub selected_ids: Vec<u64>,
    pub environment: EnvironmentSettings,
    next_id: u64,
}

impl Default for SceneTree {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            selected_id: None,
            selected_ids: Vec::new(),
            environment: EnvironmentSettings::default(),
            next_id: 1,
        }
    }
}

impl SceneTree {
    pub fn select_single(&mut self, id: Option<u64>) {
        self.selected_id = id;
        self.selected_ids.clear();
        if let Some(nid) = id {
            self.selected_ids.push(nid);
        }
    }

    pub fn toggle_select(&mut self, id: u64) {
        if let Some(pos) = self.selected_ids.iter().position(|&x| x == id) {
            self.selected_ids.remove(pos);
            if self.selected_id == Some(id) {
                self.selected_id = self.selected_ids.last().copied();
            }
        } else {
            self.selected_ids.push(id);
            self.selected_id = Some(id);
        }
    }

    pub fn add_node(
        &mut self,
        name: impl Into<String>,
        kind: impl Into<String>,
        parent: Option<u64>,
        transform: Transform3D,
    ) -> u64 {
        self.add_node_with_asset(name, kind, parent, transform, None)
    }

    pub fn add_node_with_asset(
        &mut self,
        name: impl Into<String>,
        kind: impl Into<String>,
        parent: Option<u64>,
        transform: Transform3D,
        asset_path: Option<String>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.push(SceneNode {
            id,
            name: name.into(),
            kind: kind.into(),
            visible: true,
            cast_shadow: true,
            parent,
            transform,
            asset_path,
            material_path: None,
        });
        id
    }

    pub fn world_matrix(&self, node_id: u64) -> Mat4 {
        let mut mat = Mat4::IDENTITY;
        let mut current = Some(node_id);
        let mut guard = 0;
        while let Some(id) = current {
            if guard > 128 {
                break;
            }
            guard += 1;
            let Some(node) = self.nodes.iter().find(|n| n.id == id) else {
                break;
            };
            mat = node.transform.to_local_matrix() * mat;
            current = node.parent;
        }
        mat
    }

    pub fn is_descendant(&self, candidate_child: u64, potential_ancestor: u64) -> bool {
        if candidate_child == potential_ancestor {
            return true;
        }
        let mut cur = self
            .nodes
            .iter()
            .find(|n| n.id == candidate_child)
            .and_then(|n| n.parent);
        let mut guard = 0;
        while let Some(pid) = cur {
            if guard > 128 {
                break;
            }
            guard += 1;
            if pid == potential_ancestor {
                return true;
            }
            cur = self.nodes.iter().find(|n| n.id == pid).and_then(|n| n.parent);
        }
        false
    }

    pub fn world_rotation(&self, node_id: u64) -> Quat {
        let mut rot = Quat::IDENTITY;
        let mut current = Some(node_id);
        let mut guard = 0;
        while let Some(id) = current {
            let Some(node) = self.nodes.iter().find(|n| n.id == id) else {
                break;
            };
            rot = node.transform.rotation() * rot;
            current = node.parent;
            guard += 1;
            if guard > 128 {
                break;
            }
        }
        rot.normalize()
    }

    pub fn reparent(&mut self, node_id: u64, new_parent: Option<u64>) -> bool {
        if Some(node_id) == new_parent {
            return false;
        }
        if let Some(np) = new_parent {
            if self.is_descendant(np, node_id) {
                return false;
            }
        }
        let world = self.world_matrix(node_id);
        let parent_world = new_parent.map_or(Mat4::IDENTITY, |p| self.world_matrix(p));
        let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) else {
            return false;
        };
        node.parent = new_parent;
        if parent_world.determinant().abs() > 1e-8 {
            let (scale, rot, pos) =
                (parent_world.inverse() * world).to_scale_rotation_translation();
            node.transform.position = pos.to_array();
            node.transform.scale = scale.to_array();
            node.transform.set_rotation(rot);
        }
        true
    }

    pub fn remove_node(&mut self, node_id: u64) -> bool {
        let Some(parent) = self.nodes.iter().find(|n| n.id == node_id).map(|n| n.parent) else {
            return false;
        };
        let children: Vec<u64> = self
            .nodes
            .iter()
            .filter(|n| n.parent == Some(node_id))
            .map(|n| n.id)
            .collect();
        for child in children {
            self.reparent(child, parent);
        }
        self.nodes.retain(|n| n.id != node_id);
        if self.selected_id == Some(node_id) {
            self.selected_id = None;
        }
        self.selected_ids.retain(|&s| s != node_id);
        true
    }

    pub fn is_descendant_of(&self, node_id: u64, potential_ancestor_id: u64) -> bool {
        let mut cur = Some(node_id);
        while let Some(id) = cur {
            if id == potential_ancestor_id {
                return true;
            }
            cur = self.nodes.iter().find(|n| n.id == id).and_then(|n| n.parent);
        }
        false
    }

    pub fn reparent_node(&mut self, node_id: u64, new_parent: Option<u64>) -> bool {
        if let Some(pid) = new_parent {
            if pid == node_id || self.is_descendant_of(pid, node_id) {
                return false;
            }
            if !self.nodes.iter().any(|n| n.id == pid) {
                return false;
            }
        }
        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node_id) {
            if node.parent != new_parent {
                node.parent = new_parent;
                return true;
            }
        }
        false
    }

    pub fn ordered_hierarchy(&self) -> Vec<(u64, usize)> {
        fn visit(
            nodes: &[SceneNode],
            parent: Option<u64>,
            depth: usize,
            out: &mut Vec<(u64, usize)>,
        ) {
            for n in nodes {
                if n.parent == parent {
                    out.push((n.id, depth));
                    visit(nodes, Some(n.id), depth + 1, out);
                }
            }
        }
        let mut out = Vec::with_capacity(self.nodes.len());
        visit(&self.nodes, None, 0, &mut out);
        out
    }
    
    pub fn move_node_in_list(&mut self, from_idx: usize, to_idx: usize) {
        if from_idx < self.nodes.len() && to_idx < self.nodes.len() && from_idx != to_idx {
            let item = self.nodes.remove(from_idx);
            self.nodes.insert(to_idx, item);
        }
    }

    pub fn selected_node(&self) -> Option<&SceneNode> {
        let sel = self.selected_id?;
        self.nodes.iter().find(|n| n.id == sel)
    }

    pub fn selected_node_mut(&mut self) -> Option<&mut SceneNode> {
        let sel = self.selected_id?;
        self.nodes.iter_mut().find(|n| n.id == sel)
    }

    pub fn serialize_scene(&self) -> String {
        let mut out = format!(
            "version={SCENE_VERSION}\nselected={}\n",
            self.selected_id.unwrap_or(0)
        );
        let e = &self.environment;
        out.push_str(&format!(
            "env|{}|{},{},{}|{},{},{}|{},{},{}|{},{},{}|{}|{}|{}|{},{},{}|{}|{},{},{}|{}|{}\n",
            e.sky_enabled,
            e.sky_top_color[0], e.sky_top_color[1], e.sky_top_color[2],
            e.sky_horizon_color[0], e.sky_horizon_color[1], e.sky_horizon_color[2],
            e.ground_horizon_color[0], e.ground_horizon_color[1], e.ground_horizon_color[2],
            e.ground_bottom_color[0], e.ground_bottom_color[1], e.ground_bottom_color[2],
            e.sky_curve,
            e.sun_azimuth_deg,
            e.sun_elevation_deg,
            e.sun_color[0], e.sun_color[1], e.sun_color[2],
            e.sun_energy,
            e.ambient_color[0], e.ambient_color[1], e.ambient_color[2],
            e.ambient_energy,
            e.shadows_enabled,
        ));
        for n in &self.nodes {
            let parent_str = n.parent.map(|p| p.to_string()).unwrap_or_default();
            let asset_str = n.asset_path.as_deref().unwrap_or("");
            let mat_str = n.material_path.as_deref().unwrap_or("");
            out.push_str(&format!(
                "node|{}|{}|{}|{}|{}|{}|{}|{}|{},{},{}|{},{},{}|{},{},{}\n",
                n.id,
                escape_field(&n.name),
                escape_field(&n.kind),
                n.visible,
                n.cast_shadow,
                parent_str,
                escape_field(asset_str),
                escape_field(mat_str),
                n.transform.position[0],
                n.transform.position[1],
                n.transform.position[2],
                n.transform.rotation_deg[0],
                n.transform.rotation_deg[1],
                n.transform.rotation_deg[2],
                n.transform.scale[0],
                n.transform.scale[1],
                n.transform.scale[2],
            ));
        }
        out
    }

    fn detach_broken_parents(&mut self) {
        for i in 0..self.nodes.len() {
            let id = self.nodes[i].id;
            let mut cur = self.nodes[i].parent;
            let mut steps = 0;
            while let Some(pid) = cur {
                match self.nodes.iter().find(|n| n.id == pid) {
                    Some(p) if pid != id && steps <= self.nodes.len() => cur = p.parent,
                    _ => {
                        self.nodes[i].parent = None;
                        break;
                    }
                }
                steps += 1;
            }
        }
    }

    pub fn deserialize_scene(content: &str) -> Result<Self, String> {
        let mut nodes = Vec::new();
        let mut selected_id: Option<u64> = None;
        let mut environment = EnvironmentSettings::default();
        let mut max_id = 0_u64;

        for (line_idx, line) in content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("version=") {
                let v = rest.parse::<u32>().map_err(|_| "bad version line".to_string())?;
                if v > SCENE_VERSION {
                    return Err(format!("scene version {v} is newer than this editor"));
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("selected=") {
                let v = rest.parse::<u64>().unwrap_or(0);
                selected_id = if v == 0 { None } else { Some(v) };
                continue;
            }
            if let Some(rest) = line.strip_prefix("env|") {
                let p: Vec<&str> = rest.split('|').collect();
                if p.len() >= 12 {
                    environment.sky_enabled = p[0].parse().unwrap_or(true);
                    if let Some(c) = parse_vec3(p[1]) { environment.sky_top_color = c; }
                    if let Some(c) = parse_vec3(p[2]) { environment.sky_horizon_color = c; }
                    if let Some(c) = parse_vec3(p[3]) { environment.ground_horizon_color = c; }
                    if let Some(c) = parse_vec3(p[4]) { environment.ground_bottom_color = c; }
                    if let Ok(v) = p[5].parse() { environment.sky_curve = v; }
                    if let Ok(v) = p[6].parse() { environment.sun_azimuth_deg = v; }
                    if let Ok(v) = p[7].parse() { environment.sun_elevation_deg = v; }
                    if let Some(c) = parse_vec3(p[8]) { environment.sun_color = c; }
                    if let Ok(v) = p[9].parse() { environment.sun_energy = v; }
                    if let Some(c) = parse_vec3(p[10]) { environment.ambient_color = c; }
                    if let Ok(v) = p[11].parse() { environment.ambient_energy = v; }
                    if p.len() >= 13 {
                        environment.shadows_enabled = p[12].parse().unwrap_or(true);
                    }
                }
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            if !(10..=12).contains(&parts.len()) || parts[0] != "node" {
                return Err(format!("invalid scene line {}", line_idx + 1));
            }
            let has_shadow_col = parts.len() >= 11;
            let has_mat_col = parts.len() == 12;
            let off = usize::from(has_shadow_col) + usize::from(has_mat_col);
            let id = parts[1]
                .parse::<u64>()
                .map_err(|_| format!("invalid node id at line {}", line_idx + 1))?;
            let name = unescape_field(parts[2]);
            let kind = unescape_field(parts[3]);
            let visible = parts[4].parse::<bool>().unwrap_or(true);
            let cast_shadow = if has_shadow_col {
                parts[5].parse::<bool>().unwrap_or(true)
            } else {
                true
            };
            let p_idx = if has_shadow_col { 6 } else { 5 };
            let parent = if parts[p_idx].is_empty() {
                None
            } else {
                Some(
                    parts[p_idx]
                        .parse::<u64>()
                        .map_err(|_| format!("invalid parent id at line {}", line_idx + 1))?,
                )
            };
            let asset_path = if parts[p_idx + 1].is_empty() {
                None
            } else {
                Some(unescape_field(parts[p_idx + 1]))
            };
            let material_path = if has_mat_col && !parts[p_idx + 2].is_empty() {
                Some(unescape_field(parts[p_idx + 2]))
            } else {
                None
            };
            let pos = parse_vec3(parts[7 + off])
                .ok_or_else(|| format!("bad pos at line {}", line_idx + 1))?;
            let rot = parse_vec3(parts[8 + off])
                .ok_or_else(|| format!("bad rot at line {}", line_idx + 1))?;
            let scl = parse_vec3(parts[9 + off])
                .ok_or_else(|| format!("bad scale at line {}", line_idx + 1))?;
            max_id = max_id.max(id);
            nodes.push(SceneNode {
                id,
                name,
                kind,
                visible,
                cast_shadow,
                parent,
                transform: Transform3D {
                    position: pos,
                    rotation_deg: rot,
                    scale: scl,
                },
                asset_path,
                material_path,
            });
        }

        let valid_sel = selected_id.filter(|id| nodes.iter().any(|n| n.id == *id));
        let selected_ids = valid_sel.into_iter().collect();
        let mut tree = Self {
            nodes,
            selected_id: valid_sel,
            selected_ids,
            environment,
            next_id: max_id + 1,
        };
        tree.detach_broken_parents();
        Ok(tree)
    }
}

#[derive(Default)]
pub struct UndoHistory {
    undo_stack: Vec<SceneTree>,
    redo_stack: Vec<SceneTree>,
}

impl UndoHistory {
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    pub fn push_snapshot(&mut self, tree: &SceneTree) {
        self.undo_stack.push(tree.clone());
        if self.undo_stack.len() > 100 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, current: &mut SceneTree) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(current.clone());
        *current = prev;
        true
    }

    pub fn redo(&mut self, current: &mut SceneTree) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(current.clone());
        *current = next;
        true
    }
}

fn escape_field(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('|', "\\p")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('p') => out.push('|'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split(',');
    let a = it.next()?.trim().parse::<f32>().ok()?;
    let b = it.next()?.trim().parse::<f32>().ok()?;
    let c = it.next()?.trim().parse::<f32>().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some([a, b, c])
}
#[cfg(test)]
mod tests {
    use super::*;

    fn tf(position: [f32; 3], rotation_deg: [f32; 3], scale: [f32; 3]) -> Transform3D {
        Transform3D { position, rotation_deg, scale }
    }

    #[test]
    fn rotation_round_trips() {
        for r in [[30.0, 40.0, 50.0], [-80.0, 170.0, 10.0], [90.0, 25.0, 0.0]] {
            let a = tf([0.0; 3], r, [1.0; 3]);
            let mut b = a.clone();
            b.set_rotation(a.rotation());
            assert!(a.rotation().dot(b.rotation()).abs() > 0.9999, "{r:?} {:?}", b.rotation_deg);
        }
    }

    #[test]
    fn reparent_and_delete_keep_world_position() {
        let mut t = SceneTree::default();
        let p = t.add_node("p", "Node3D", None, tf([3.0, 1.0, 0.0], [0.0, 90.0, 0.0], [2.0; 3]));
        let c = t.add_node("c", "Node3D", None, tf([1.0, 2.0, 3.0], [10.0, 0.0, 0.0], [1.0; 3]));
        let before = t.world_matrix(c);
        assert!(t.reparent(c, Some(p)));
        assert!(t.world_matrix(c).abs_diff_eq(before, 1e-4));
        assert!(t.remove_node(p));
        assert!(t.world_matrix(c).abs_diff_eq(before, 1e-4));
    }

    #[test]
    fn save_format_round_trips_and_reads_old_files() {
        let mut t = SceneTree::default();
        t.add_node("a|b\\c\nd", "Node3D", None, Transform3D::default());
        let back = SceneTree::deserialize_scene(&t.serialize_scene()).unwrap();
        assert_eq!(back.nodes, t.nodes);
        let old = "selected=1\nnode|1|x|Node3D|true|||0,0,0|0,0,0|1,1,1\n";
        assert_eq!(SceneTree::deserialize_scene(old).unwrap().nodes.len(), 1);
        assert!(SceneTree::deserialize_scene("version=99\n").is_err());
    }
}

fn parse_vec2(s: &str) -> Option<[f32; 2]> {
    let mut it = s.split(',');
    let x = it.next()?.trim().parse::<f32>().ok()?;
    let y = it.next()?.trim().parse::<f32>().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some([x, y])
}
