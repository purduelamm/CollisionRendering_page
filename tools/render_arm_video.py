"""Render a side-by-side video of the UR10e following planned trajectories (Out-in and In-out-in).

Reuses the URDF kinematics and trial selection from experiments/arm/visualize_arm_paths.py
(median-length successful trial per task, as in the paper figure).

Usage:
    python tools/render_arm_video.py <arm_experiments_dir> <out.mp4> [--seconds 8] [--camera PX PY PZ FX FY FZ UX UY UZ]

Requires: numpy, trimesh, pyvista, matplotlib, and ffmpeg on PATH.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyvista as pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm_dir', help='folder holding visualize_arm_paths.py and <task>/ours/*.npz')
    ap.add_argument('out')
    ap.add_argument('--seconds', type=float, default=8.0, help='duration of each motion (both panels)')
    ap.add_argument('--hold', type=float, default=1.0, help='pause at start and goal (s)')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--size', nargs=2, type=int, default=[1600, 720])
    ap.add_argument('--trial', nargs='*', help='override trial per task, e.g. outin=3 inoutin=10')
    ap.add_argument('--camera', nargs=9, type=float)
    ap.add_argument('--azimuth', type=float, default=35.0)
    ap.add_argument('--elevation', type=float, default=20.0)
    ap.add_argument('--dolly', type=float, default=0.9)
    ap.add_argument('--frame', type=float, help='render one PNG at this phase in [0,1] instead of a video')
    args = ap.parse_args()

    sys.path.insert(0, args.arm_dir)
    import visualize_arm_paths as vap
    from matplotlib import colormaps

    robot = vap.Robot(vap.DEFAULT_URDF)
    scene = pv.read(vap.DEFAULT_SCENE)
    trials = vap.parse_trials(args.trial)
    tasks = []
    for key, title in vap.TASKS:
        t = vap.Task(robot, os.path.join(args.arm_dir, key, 'ours', 'render_plan_trials_trajectories.npz'),
                     title, trials.get(key))
        print(f'{key}: trial {t.trial}, joint-space length {t.length:.2f} rad')
        tasks.append(t)

    arm_color = '#5b2a9e'
    path_cmap = colormaps['YlOrRd']
    pl = pv.Plotter(shape=(1, len(tasks)), off_screen=True, window_size=args.size, border=False)
    pl.enable_depth_peeling(number_of_peels=8)
    arm_actors, ee_actors = [], []
    for c, task in enumerate(tasks):
        pl.subplot(0, c)
        pl.add_mesh(scene, color=(0.85, 0.85, 0.85), opacity=0.35, smooth_shading=True, ambient=0.35)
        pl.add_mesh(pv.wrap(robot.static_mesh()), color='#808080', smooth_shading=True)
        # faint start and goal poses for context
        for k, col in ((0, '#c9c3d6'), (len(task.states) - 1, '#c9c3d6')):
            pl.add_mesh(pv.wrap(robot.pose_mesh(dict(zip(task.names, task.states[k])))), color=col,
                        opacity=0.25, smooth_shading=True)
        pl.add_text(task.title, position='upper_edge', font_size=16, color='black')
        arm_actors.append(None)
        ee_actors.append(None)
    pl.link_views()
    pl.set_background('white')
    if args.camera:
        pl.camera_position = [args.camera[0:3], args.camera[3:6], args.camera[6:9]]
    else:
        pl.camera_position = 'xz'
        pl.camera.azimuth = args.azimuth
        pl.camera.elevation = args.elevation
        pl.reset_camera()
        pl.camera.Dolly(args.dolly)

    def state_at(task, u):
        """Joint state at fraction u of joint-space arc length (constant joint speed)."""
        s = u * task.length
        i = int(np.clip(np.searchsorted(task.s, s) - 1, 0, len(task.s) - 2))
        w = 0.0 if task.s[i + 1] == task.s[i] else (s - task.s[i]) / (task.s[i + 1] - task.s[i])
        return (1 - w) * task.states[i] + w * task.states[i + 1], i

    def draw(u):
        for c, task in enumerate(tasks):
            pl.subplot(0, c)
            q, i = state_at(task, u)
            if arm_actors[c] is not None:
                pl.remove_actor(arm_actors[c], render=False)
            if ee_actors[c] is not None:
                pl.remove_actor(ee_actors[c], render=False)
            arm_actors[c] = pl.add_mesh(pv.wrap(robot.pose_mesh(dict(zip(task.names, q)))), color=arm_color,
                                        smooth_shading=True, specular=0.3, ambient=0.25)
            ee_now = robot.fk(dict(zip(task.names, q)))['tool0'][:3, 3]
            pts = np.vstack([task.ee[: i + 1], ee_now])
            if len(pts) >= 2 and np.linalg.norm(pts[-1] - pts[0]) > 1e-6:
                line = pv.lines_from_points(pts)
                line['u'] = np.linspace(0, u, len(pts))
                ee_actors[c] = pl.add_mesh(line.tube(radius=0.012), scalars='u', cmap=path_cmap, clim=[0, 1],
                                           show_scalar_bar=False, smooth_shading=True)
            else:
                ee_actors[c] = None

    if args.frame is not None:
        draw(args.frame)
        pl.screenshot(args.out)
        print('saved', args.out)
        return

    n_move = int(round(args.seconds * args.fps))
    n_hold = int(round(args.hold * args.fps))
    phases = [0.0] * n_hold + list(np.linspace(0, 1, n_move)) + [1.0] * n_hold
    tmp = tempfile.mkdtemp()
    try:
        for f, u in enumerate(phases):
            draw(u)
            pl.screenshot(os.path.join(tmp, f'{f:05d}.png'))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(args.fps), '-i', os.path.join(tmp, '%05d.png'),
                        '-c:v', 'libx264', '-preset', 'slow', '-crf', '24', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', args.out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('saved', args.out, f'({len(phases)} frames)')


if __name__ == '__main__':
    main()
