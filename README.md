# Collision Rendering: project page

Project page for **Collision Rendering: GPU-Accelerated Trajectory Planning on Sparse Voxel Radiance Fields with Risk-Bounded Collision Checking** (Purdue University, School of Mechanical Engineering).

Served with GitHub Pages from `master` at https://purduelamm.github.io/CollisionRendering_page/.

## Local preview

```
python -m http.server 8000
```

Then open http://localhost:8000.

## 3D trajectory viewer

`static/js/scene_viewer.js` (three.js, loaded from jsDelivr) shows the planned trajectories in `static/3d/`.
Regenerate those files from the ground-truth meshes and the final planning runs with:

```
pip install numpy trimesh DracoPy
python tools/export_3d_scenes.py <dataset_dir> <final_runs_dir> static/3d
```

`<dataset_dir>` holds `<scene>/scene_mesh.ply`, and `<final_runs_dir>` holds `<scene>/ours/run_XXXX_result.json`.
Meshes are kept at full resolution and Draco-compressed (three.js decodes them with DRACOLoader). The Statues dataset is stored y-down, and the viewer flips it for display.

## Robot arm video

`static/videos/arm_shelf.mp4` is rendered off screen with pyvista, reusing `visualize_arm_paths.py` from the arm experiments folder:

```
pip install numpy trimesh pyvista matplotlib
python tools/render_arm_video.py <arm_experiments_dir> static/videos/arm_shelf.mp4 --azimuth -145 --dolly 1.0
```

ffmpeg must be on PATH. To preview a single frame, add `--frame 0.5` and give a `.png` output path instead of the `.mp4`.

## Planning step-by-step video

`static/videos/planning_steps.mp4` replays one logged planning query: A* with its collision queries (opacity and upper-bound images, O/X verdict), then the B-spline trajectory optimization.
It is rendered from a trace folder written by the planner's `--trace-dir` logging (`meta.json`, `events.jsonl`, `img/`, `opt/`, see the README inside the trace):

```
pip install numpy pyvista pillow matplotlib
python tools/render_planning_video.py <trace_dir> <dataset_dir>/stonehenge/scene_mesh.ply static/videos/planning_steps.mp4
```

Add `--list` to print the timeline, or `--preview 13 118` with an output folder instead of the `.mp4` to save single states as PNGs.

## Open TODOs

- Add a venue line and update the BibTeX after acceptance.
- Add simulation rollout videos (placeholder comment in `index.html`).

## Credits

Built on the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template), adapted from [Nerfies](https://nerfies.github.io). Licensed under [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/).
