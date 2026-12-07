"""Export scene meshes (Draco-compressed GLB) and planned trajectories (JSON) for the 3D viewer.

Usage:
    python tools/export_3d_scenes.py <dataset_dir> <final_runs_dir> <out_dir>

<dataset_dir>     folder with <scene>/scene_mesh.ply (ground-truth meshes)
<final_runs_dir>  folder with <scene>/ours/run_XXXX_result.json
<out_dir>         e.g. static/3d

Meshes are kept at full resolution (simplification breaks thin geometry such as
the Pavilion roof tiles) and compressed with Draco (KHR_draco_mesh_compression).

Requires: numpy, trimesh, DracoPy
"""
import glob
import json
import os
import struct
import sys

import DracoPy
import numpy as np
import trimesh

SCENES = ["forest", "stonehenge", "statues", "pavilion"]
DEFAULT_RGB = np.array([176, 170, 160], dtype=np.uint8)
QUANTIZATION_BITS = 16
COMPRESSION_LEVEL = 10


def write_draco_glb(dst, verts, faces, rgb):
    """Write a single-mesh GLB whose primitive is Draco-compressed (POSITION + COLOR_0)."""
    draco = DracoPy.encode(
        verts.astype(np.float32),
        faces.astype(np.uint32),
        quantization_bits=QUANTIZATION_BITS,
        compression_level=COMPRESSION_LEVEL,
        colors=rgb.astype(np.uint8),
    )
    # DracoPy stores colors first (unique id 0) and positions second (unique id 1). Check, then map.
    ids = {a["attribute_type"]: a["unique_id"] for a in DracoPy.decode(draco).attributes}
    pos_id, col_id = ids[0], ids[2]  # draco: 0 = POSITION, 2 = COLOR

    pad = (4 - len(draco) % 4) % 4
    bin_chunk = draco + b"\x00" * pad
    gltf = {
        "asset": {"version": "2.0", "generator": "export_3d_scenes.py"},
        "extensionsUsed": ["KHR_draco_mesh_compression"],
        "extensionsRequired": ["KHR_draco_mesh_compression"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "COLOR_0": 1},
                "indices": 2,
                "mode": 4,
                "extensions": {"KHR_draco_mesh_compression": {
                    "bufferView": 0,
                    "attributes": {"POSITION": pos_id, "COLOR_0": col_id},
                }},
            }],
        }],
        "accessors": [
            {"componentType": 5126, "count": int(len(verts)), "type": "VEC3",
             "min": verts.min(0).tolist(), "max": verts.max(0).tolist()},
            {"componentType": 5121, "normalized": True, "count": int(len(verts)), "type": "VEC3"},
            {"componentType": 5125, "count": int(faces.size), "type": "SCALAR"},
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(draco)}],
        "buffers": [{"byteLength": len(bin_chunk)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_chunk)
    with open(dst, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk)


def export_mesh(src, dst):
    mesh = trimesh.load(src, process=False)
    has_color = mesh.visual.kind == "vertex"
    rgb = np.asarray(mesh.visual.vertex_colors)[:, :3] if has_color else np.tile(DEFAULT_RGB, (len(mesh.vertices), 1))
    # Merge duplicate vertices but keep per-vertex colors aligned.
    merged = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_colors=np.c_[rgb, np.full(len(rgb), 255)], process=True)
    verts = np.asarray(merged.vertices, dtype=np.float32)
    faces = np.asarray(merged.faces, dtype=np.uint32)
    rgb = np.asarray(merged.visual.vertex_colors)[:, :3]
    write_draco_glb(dst, verts, faces, rgb)
    return len(mesh.faces), len(faces), merged.bounds.tolist()


def export_paths(run_dir, dst):
    paths = []
    radius = None
    for f in sorted(glob.glob(os.path.join(run_dir, "run_*_result.json"))):
        d = json.load(open(f))
        if d.get("status") != "success":
            continue
        radius = d.get("effective_robot_radius", radius)
        paths.append([[round(c, 4) for c in p] for p in d["final_trajectory"]])
    json.dump({"radius": radius, "paths": paths}, open(dst, "w"), separators=(",", ":"))
    return len(paths), radius


def main():
    dataset_dir, runs_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    for s in SCENES:
        nf0, nf1, bounds = export_mesh(os.path.join(dataset_dir, s, "scene_mesh.ply"), os.path.join(out_dir, f"{s}.glb"))
        n, r = export_paths(os.path.join(runs_dir, s, "ours"), os.path.join(out_dir, f"{s}_paths.json"))
        size = os.path.getsize(os.path.join(out_dir, f"{s}.glb")) / 1e6
        print(f"{s}: faces {nf0} -> {nf1}, {size:.2f} MB, {n} paths, radius {r}, bounds {np.round(bounds, 2).tolist()}")


if __name__ == "__main__":
    main()
