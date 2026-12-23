# Rustic Engine

A lightweight 3D scene editor built in pure Rust with `wgpu`, `winit` and `egui`. Ships as a single **~9 MB** executable that launches in milliseconds and bootstraps its own `res/` folder on startup.

> `v0.4.3` release. Scripting and play mode are not implemented yet.

![Rustic Engine Viewport](screenshots/editor.png)

## Quick Start

No Rust toolchain is required to try the editor:

1. Download `rustic_engine.exe` from the [Releases](https://github.com) page.
2. Place it in any folder and run it—it will automatically generate its `res/` project folder on first launch.

## Features

### Viewport & Environment
- Lit primitives (`Box`, `Sphere`, `Plane`, `Cylinder`), custom `.rmsh` meshes, and imported 3D models (`.glb`, `.fbx`, and more)
- Procedural sky, sun azimuth/elevation/energy, ambient lighting, and sun shadows (`+ Env`)
- Per-object visibility and shadow casting toggles (`Visible`, `Cast Shadow`)
- Move, rotate and scale gizmos, with global or local axes for move and rotate (scale is always local)
- Configurable grid step snapping (`1.00`) and angle snapping (`15°`)
- Selection outline, infinite ground grid with axis lines and a 3D orientation gizmo

### Materials & Assets
- PBR `.rmat` material editor with Albedo, Texture, Metallic, Roughness, Metal/Rough textures, Emission (`Multiply` / `Add`), and UV scale
- Texture and model importing into `res/` with live texture preview and dimensions in the Inspector
- FileSystem tree (`res://`) with filtering and refresh

### Editor & Scenes
- Scene tree with parent/child transforms, quick `+ Node`, `+ Env`, and `+ Mesh` creation, duplicate, delete and an inspector
- Reparenting or deleting a node keeps objects where they are in the world
- Undo and redo
- Scene saving/loading (`.rscene`), output console and debugger dock
- Persistent editor layout

### Scenes
- Scene browser with thumbnails, Favorites, Recent folders, grid/list view, filtering and sorting
- Prompts before overwriting a file or discarding unsaved changes
- Autosave every 30 seconds, with crash recovery
- The previous version of a scene is kept as `.rscene.bak`
- Reopens the last scene on startup

## Controls

### Camera

| Input | Action |
| --- | --- |
| Right-drag | Look around |
| Right-drag + `W` `A` `S` `D` | Fly |
| Right-drag + `C` / `Z` | Fly up / down |
| `Shift` while flying | Sprint |
| `Alt` + right-drag | Orbit selection |
| Middle-drag | Pan |
| `Shift` or `Alt` + middle-drag | Orbit selection |
| Mouse wheel | Zoom (faster with `Shift`) |
| Arrow keys | Look around |
| `F` | Focus selection (or look at the origin) |

### Selection and gizmos

| Input | Action |
| --- | --- |
| Left-click | Select a mesh |
| `Tab` / `Shift+Tab` | Next / previous node |
| `Q` | Gizmo off |
| `W` / `E` / `R` | Move / rotate / scale |
| `T` | Toggle global / local axes |
| `Ctrl` while transforming | Snap move / rotate to grid & angle steps |
| `Shift` while scaling | Scale all axes together |
| `Esc` | Close dialog or deselect |

### Files and history

| Input | Action |
| --- | --- |
| `Ctrl+S` | Save |
| `Ctrl+Shift+S` | Save As |
| `Ctrl+O` | Open |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` or `Ctrl+Shift+Z` | Redo |

## Console commands

`help`, `new_scene`, `clear`, `reset_cam`, `focus`, `spawn_node`, `save_scene [name]`, `load_scene [name]`, `refresh_files`, `undo`, `redo`

## Project folder

Scenes and assets live in `res/`. The editor picks the project folder in this order:

1. The `RUSTIC_PROJECT` environment variable
2. The current directory, if it contains `res/` or `Cargo.toml`
3. The folder containing the executable

To use a custom mesh, put a `.rmsh` or supported model file in `res/`, select a node, then click the file in the FileSystem panel.

## Build and run

```bash
cargo build --release -p rustic_engine
cargo run --release -p rustic_engine