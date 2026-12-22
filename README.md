# Rustic Engine

A 3D scene editor built in Rust with `wgpu`, `winit` and `egui`.

> Early in development. Scripting and play mode are not implemented yet.

## Features

### Viewport
- Lit primitives (`Box`, `Sphere`, `Plane`, `Cylinder`) and custom `.rmsh` meshes
- Move, rotate and scale gizmos, with global or local axes for move and rotate (scale is always local)
- Selection outline and infinite ground grid with axis lines

### Editor
- Scene tree with parent/child transforms, duplicate, delete and an inspector
- Reparenting or deleting a node keeps objects where they are in the world
- Undo and redo
- Resource browser (`res://`), output console and debugger dock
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

To use a custom mesh, put a `.rmsh` file in `res/`, select a node, then click the file in the FileSystem panel.

## Build and run

```bash
cargo build --release -p rustic_engine
cargo run --release -p rustic_engine
```

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.