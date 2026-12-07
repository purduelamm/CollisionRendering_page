"""Render the step-by-step planning video (A* search, then B-spline trajectory optimization).

Input is a trace folder written by the planner's `--trace-dir` logging (meta.json, events.jsonl, img/, opt/).
Left: 3D scene (pyvista, off screen). Right: the collision query being checked, its rendered opacity and its
upper-bound image, the free/occupied verdict, and during optimization the highest-opacity samples and the costs.

Usage:
    python tools/render_planning_video.py <trace_dir> <scene_mesh.ply> static/videos/planning_steps.mp4
    python tools/render_planning_video.py <trace_dir> <mesh> preview_dir --preview 5 40 120   # PNGs of timeline states
    python tools/render_planning_video.py <trace_dir> <mesh> x --list                         # print the timeline

Requires: numpy, pyvista, pillow, matplotlib, and ffmpeg on PATH.
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
LW = 880                     # width of the 3D panel
RW = W - LW                  # width of the info panel
GREEN = (34, 139, 58)
RED = (205, 38, 38)
ORANGE = (230, 126, 34)
INK = (25, 25, 30)
MUTED = (110, 110, 120)
FONT_DIR = 'C:/Windows/Fonts' if os.name == 'nt' else '/usr/share/fonts/truetype/dejavu'
CMAP = colormaps['inferno']
TRAJ_CMAP = colormaps['YlOrRd']


def font(size, bold=False, sym=False):
    names = (['seguisym.ttf'] if sym else ['segoeuib.ttf'] if bold else ['segoeui.ttf']) + \
            ['DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']
    for n in names:
        try:
            return ImageFont.truetype(os.path.join(FONT_DIR, n), size)
        except OSError:
            continue
    return ImageFont.load_default()


def hexcol(rgb):
    return '#%02x%02x%02x' % rgb


# ---------------------------------------------------------------- trace

def load_trace(trace_dir):
    meta = json.load(open(os.path.join(trace_dir, 'meta.json')))
    events = []
    with open(os.path.join(trace_dir, 'events.jsonl')) as f:
        for line in f:
            head = line[:60]
            # optimizer-phase hard checks (~50k, mostly cache hits) are summarized by opt_verify
            if '"type": "check"' in head and '"phase": "astar"' not in head:
                continue
            events.append(json.loads(line))
    return meta, events


@lru_cache(maxsize=256)
def load16(path):
    return np.flipud(np.asarray(Image.open(path), dtype=np.float64) / 65535.0)  # row 0 looks down: flip


def opacity_rgb(v, tau=None):
    """Log-scaled colormap (1e-4 .. 1) so that small bound values stay visible. Optional contour at tau."""
    d = np.clip((np.log10(np.maximum(v, 1e-12)) + 4.0) / 4.0, 0.0, 1.0)
    rgb = (CMAP(d)[..., :3] * 255).astype(np.uint8)
    if tau is not None:
        m = v > tau
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        edge |= np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
        rgb[edge] = (80, 220, 255)
    return Image.fromarray(rgb)


# ---------------------------------------------------------------- timeline

def build_timeline(meta, events, fps):
    """List of states. Each state: dict(kind, upto=index of last applied event, n=frames, ...)."""
    s = lambda sec: max(1, int(round(sec * fps)))
    tl = [dict(kind='title', upto=-1, n=s(3.0))]
    plain_shown, rendered_shown, batch = 0, 0, []

    def flush(i):
        if batch:
            tl.append(dict(kind='batch', upto=i, check=batch[-1], count=len(batch), n=s(0.1)))
            batch.clear()

    opt_start = None
    for i, e in enumerate(events):
        if e['phase'] != 'astar':
            opt_start = i
            break
        t = e['type']
        if t == 'search':
            flush(i - 1)
            tl.append(dict(kind='search', upto=i, search=e, n=s(0.9 if e['search_index'] <= 2 else 0.35)))
        elif t == 'check':
            if e['render_status'] == 'rendered':
                flush(i - 1)
                tl.append(dict(kind='check', upto=i, check=e, n=s(2.0 if rendered_shown < 3 else 0.9)))
                rendered_shown += 1
            elif plain_shown < 8:
                flush(i - 1)
                tl.append(dict(kind='check', upto=i, check=e, n=s(0.45)))
                plain_shown += 1
            else:
                batch.append(e)
                if len(batch) == 4:
                    flush(i)
        elif t == 'astar_done':
            flush(i - 1)
            tl.append(dict(kind='astar_done', upto=i, n=s(2.5)))
    # optimizer
    iters = {}
    verifies = {}
    opt_init = None
    done_idx = None
    for i in range(opt_start, len(events)):
        e = events[i]
        if e['type'] == 'opt_init':
            opt_init = (i, e)
        elif e['type'] == 'opt_iter':
            iters[e['iter']] = (i, e)
        elif e['type'] == 'opt_verify':
            verifies.setdefault(e['iter'], []).append((i, e))
        elif e['type'] == 'opt_done':
            done_idx = (i, e)
    tl.append(dict(kind='opt_intro', upto=opt_init[0], n=s(2.5), cam_move=True))
    for k in sorted(iters):
        i, it = iters[k]
        att = verifies.get(k, [])
        if k < 3:
            tl.append(dict(kind='opt_iter', upto=i, it=it, attempts=att, shown=0, n=s(1.4)))
            for a_i, (vi, v) in enumerate(att):
                tl.append(dict(kind='opt_attempt', upto=vi, it=it, attempts=att, shown=a_i + 1, v=v,
                               n=s(0.8)))
        else:
            vi, v = att[-1]
            tl.append(dict(kind='opt_attempt', upto=vi, it=it, attempts=att, shown=len(att), v=v, n=s(0.45)))
    tl.append(dict(kind='opt_done', upto=done_idx[0], done=done_idx[1], n=s(1.2), cam_back=True))
    tl.append(dict(kind='opt_done', upto=done_idx[0], done=done_idx[1], n=s(3.0)))
    return tl


# ---------------------------------------------------------------- 3D scene

class Scene:
    def __init__(self, meta, events, mesh_path, view_yaw=-45.0):
        self.view_yaw = view_yaw
        self.meta, self.events = meta, events
        self.pl = pv.Plotter(off_screen=True, window_size=(LW, H), border=False)
        self.pl.set_background('white')
        self.pl.enable_anti_aliasing('ssaa')
        mesh = pv.read(mesh_path)
        self.pl.add_mesh(mesh, color=(0.80, 0.78, 0.74), smooth_shading=True, ambient=0.3, specular=0.1)
        self.start = np.array(meta['start'])
        self.goal = np.array(meta['goal'])
        self.pl.add_mesh(pv.Sphere(radius=0.13, center=self.start), color='#1f5fbf', smooth_shading=True)
        self.pl.add_mesh(pv.Sphere(radius=0.13, center=self.goal), color='#7b2fa8', smooth_shading=True)
        self.pl.add_point_labels(np.vstack([self.start + [0, 0.35, 0], self.goal + [0, 0.35, 0]]),
                                 ['start', 'goal'], font_size=20, text_color='black', shape=None,
                                 show_points=False, always_visible=True, bold=True)
        self.dyn = []
        self.applied = -1
        self.free_pts, self.occ_pts, self.edges = [], [], []
        self.candidate = None
        self.astar_path = None
        self.cur_spline = None
        self.init_spline = None
        self.cam_far = self._camera_far()
        self.set_camera(self.cam_far)

    def _camera_far(self):
        c = 0.5 * (self.start + self.goal) + 0.06 * (self.start - self.goal)  # leave room for the start label
        diag = self.goal - self.start
        perp = np.array([diag[2], 0.0, -diag[0]])
        perp /= np.linalg.norm(perp)
        if perp[0] < 0:
            perp = -perp
        along = diag / np.linalg.norm(diag)
        horiz = np.cos(np.radians(self.view_yaw)) * perp + np.sin(np.radians(self.view_yaw)) * along
        d = 0.65 * horiz + np.array([0, 1.0, 0])
        d /= np.linalg.norm(d)
        return (c + 17.0 * d, c, (0, 1, 0))

    def set_camera(self, cam):
        self.pl.camera_position = [tuple(cam[0]), tuple(cam[1]), tuple(cam[2])]
        self.pl.camera.view_angle = 30

    def advance(self, upto):
        for i in range(self.applied + 1, upto + 1):
            e = self.events[i]
            t = e['type']
            if t == 'check' and e['phase'] == 'astar':
                (self.free_pts if e['free'] else self.occ_pts).append(e['point'])
            elif t in ('edge_result', 'connector_result'):
                a, b = (e['edge'] if t == 'edge_result' else (e['endpoint'], e['node']))
                self.edges.append((a, b, e['free']))
            elif t == 'search':
                self.candidate = np.vstack([self.start, np.array(e['nodes']), self.goal])
            elif t == 'astar_done':
                self.astar_path = np.array(e['path'])
                self.candidate = None
            elif t == 'opt_init':
                self.cur_spline = np.array(e['samples'])
                self.init_spline = self.cur_spline
            elif t == 'opt_accept':
                pass
            elif t == 'opt_verify' and e['result'] == 'accepted':
                self.cur_spline = np.array(e['samples'])
        self.applied = max(self.applied, upto)

    def _add(self, *a, **k):
        self.dyn.append(self.pl.add_mesh(*a, **k))

    def draw(self, st):
        for a in self.dyn:
            self.pl.remove_actor(a, render=False)
        self.dyn = []
        kind = st['kind']
        astar_phase = kind in ('title', 'check', 'batch', 'search', 'astar_done')
        if astar_phase:
            if self.candidate is not None:
                self._add(pv.lines_from_points(self.candidate).tube(radius=0.018), color='#8a8a95', opacity=0.75)
            for a, b, free in self.edges:
                self._add(pv.Line(a, b).tube(radius=0.022), color=hexcol(GREEN if free else RED))
            if self.free_pts:
                self._add(pv.PolyData(np.array(self.free_pts)).glyph(geom=pv.Sphere(radius=0.045), scale=False,
                                                                      orient=False), color=hexcol(GREEN))
            if self.occ_pts:
                self._add(pv.PolyData(np.array(self.occ_pts)).glyph(geom=pv.Sphere(radius=0.09), scale=False,
                                                                     orient=False), color=hexcol(RED))
            if kind in ('check', 'batch'):
                ck = st['check']
                col = GREEN if ck['free'] else RED
                self._add(pv.Sphere(radius=0.16, center=ck['point']), color=hexcol(col), opacity=0.35, smooth_shading=True)
                self._add(pv.Sphere(radius=0.06, center=ck['point']), color=hexcol(col), smooth_shading=True)
            if self.astar_path is not None:
                self._add(pv.lines_from_points(self.astar_path).tube(radius=0.04), color='#1f5fbf')
        else:
            if self.astar_path is not None:
                self._add(pv.lines_from_points(self.astar_path).tube(radius=0.012), color='#1f5fbf', opacity=0.5)
            if self.init_spline is not None and kind != 'opt_intro':
                self._add(pv.lines_from_points(self.init_spline).tube(radius=0.006), color='#555560', opacity=0.8)
            if kind in ('opt_iter', 'opt_attempt'):
                it = st['it']
                pts = np.array(it['collision_sample_points'])
                line = pv.lines_from_points(pts)
                line['a'] = np.array(it['sample_alpha'], dtype=float)
                self._add(line.tube(radius=0.022), scalars='a', cmap=TRAJ_CMAP, clim=[0, 1],
                          show_scalar_bar=False, smooth_shading=True)
                cps = np.array(it['current_control_points'])
                self._add(pv.PolyData(cps).glyph(geom=pv.Sphere(radius=0.018), scale=False, orient=False),
                          color='#4b2a8a')
                for ts in it['top_samples']:
                    g = -np.array(ts['grad'], dtype=float)
                    n = np.linalg.norm(g)
                    if n > 0:
                        self._add(pv.Arrow(ts['point'], g / n, scale=0.22, tip_length=0.35, shaft_radius=0.035,
                                           tip_radius=0.09), color='#2b6cb0')
                if kind == 'opt_attempt':
                    v = st['v']
                    col = {'accepted': GREEN, 'rejected_collision': RED}.get(v['result'], ORANGE)
                    self._add(pv.lines_from_points(np.array(v['samples'])).tube(radius=0.012), color=hexcol(col))
                    for fp in v.get('failure_points') or []:
                        self._add(pv.Sphere(radius=0.07, center=fp), color=hexcol(RED), smooth_shading=True)
            elif kind == 'opt_intro':
                self._add(pv.lines_from_points(self.cur_spline).tube(radius=0.028), color='#e8a33d',
                          smooth_shading=True)
            elif kind == 'opt_done':
                traj = np.array(st['done']['final_trajectory'])
                self._add(pv.lines_from_points(traj).tube(radius=0.035), color=hexcol(GREEN), smooth_shading=True)

    def shot(self):
        self.pl.render()
        return Image.fromarray(self.pl.screenshot(return_img=True)).convert('RGB').resize((LW, H))


def lerp_cam(a, b, u):
    u = 0.5 - 0.5 * np.cos(np.pi * u)
    return tuple(tuple((1 - u) * np.array(a[j]) + u * np.array(b[j])) for j in range(3))


# ---------------------------------------------------------------- info panel

def text(d, xy, s, f, fill=INK, anchor='la'):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def boxed(img, size, color, pad=7):
    tile = img.resize((size, size), Image.BILINEAR)
    out = Image.new('RGB', (size + 2 * pad, size + 2 * pad), color)
    out.paste(tile, (pad, pad))
    return out


def colorbar(d, x, y, w, h, tau):
    bar = (CMAP(np.linspace(0, 1, w))[:, :3] * 255).astype(np.uint8)
    d._image.paste(Image.fromarray(np.repeat(bar[None], h, 0)), (x, y))
    f = font(15)
    for v, lab in ((1e-4, '10⁻⁴'), (1e-3, '10⁻³'), (1e-2, 'τ = 0.01'), (1e-1, '0.1'), (1.0, '1')):
        px = x + int((np.log10(v) + 4) / 4 * (w - 1))
        col = (0, 150, 200) if v == tau else MUTED
        d.line([(px, y - 3), (px, y + h + 3)], fill=col, width=3 if v == tau else 1)
        text(d, (px, y + h + 6), lab, f, fill=col, anchor='ma')


def header(d, title, sub):
    text(d, (30, 26), title, font(32, bold=True))
    text(d, (30, 74), sub, font(20), fill=MUTED)


def astar_panel(st, meta, counters, trace_dir):
    im = Image.new('RGB', (RW, H), 'white')
    d = ImageDraw.Draw(im)
    tau = meta['alpha_threshold']
    c = counters
    header(d, 'Step 1 · A* search',
           (f'search {c["search"]} of {c["n_search"]}' if c['search'] else 'direct start–goal check') +
           f' · query {c["queries"]} of {c["total"]} · occupied {c["occupied"]}')
    if st['kind'] == 'search':
        e = st['search']
        text(d, (30, 150), 'Shortest path on the lattice', font(28, bold=True))
        lines = ['The grey line is the current candidate path.',
                 'Its nodes and edges are checked one sphere',
                 'query at a time. An occupied node is removed from',
                 'the lattice, and the search runs again.']
        if e['search_index'] > 1:
            lines = [f'Replanning (search {e["search_index"]}) around the occupied nodes.'] + lines[:1]
        for j, s_ in enumerate(lines):
            text(d, (30, 200 + 34 * j), s_, font(22))
        return im
    if st['kind'] == 'astar_done':
        text(d, (30, 150), 'Collision-free path found', font(30, bold=True), fill=GREEN)
        text(d, (30, 210), f'Planning time {meta["timing"]["logging_off"]["planning_s"]:.2f} s', font(26))
        return im
    ck = st['check']
    rs = ck['render_status']
    free = ck['free']
    col = GREEN if free else RED
    tile = 300
    y0 = 150
    text(d, (30, y0 - 34), 'Rendered opacity α', font(21, bold=True))
    text(d, (30 + tile + 40, y0 - 34), 'Upper bound ᾱ', font(21, bold=True))
    if ck['alpha_image'].endswith('zero.png'):
        for k in range(2):
            ph = Image.new('RGB', (tile, tile), (236, 236, 240))
            pd = ImageDraw.Draw(ph)
            msg = ['no render', 'empty space'] if rs != 'cache_hit' else ['cache hit', 'no render']
            text(pd, (tile // 2, tile // 2 - 18), msg[0], font(26, bold=True), fill=MUTED, anchor='mm')
            text(pd, (tile // 2, tile // 2 + 18), msg[1], font(20), fill=MUTED, anchor='mm')
            im.paste(boxed(ph, tile, col), (23 + k * (tile + 40), y0 - 7))
    else:
        a = load16(os.path.join(trace_dir, ck['alpha_image']))
        b = load16(os.path.join(trace_dir, ck['bound_image']))
        im.paste(boxed(opacity_rgb(a, tau), tile, col), (23, y0 - 7))
        im.paste(boxed(opacity_rgb(b, tau), tile, col), (23 + tile + 40, y0 - 7))
    colorbar(d, 40, y0 + tile + 22, 2 * tile + 20, 12, tau)
    text(d, (30, y0 + tile + 62), '360° view from the sphere centre (equirectangular). Cyan outline: pixels above τ.',
         font(15), fill=MUTED)
    # verdict
    yv = y0 + tile + 105
    mark = 'O' if free else 'X'
    text(d, (30, yv - 12), mark, font(110, bold=True), fill=col)
    bnd = ck['bound']
    cmp_ = '≤' if free else '>'
    text(d, (130, yv + 4), f'max ᾱ = {bnd:.4f} {cmp_} τ = {tau:g}', font(28, bold=True))
    text(d, (130, yv + 46), 'FREE' if free else 'OCCUPIED', font(28, bold=True), fill=col)
    kind_txt = {'node': 'lattice node', 'edge': 'point on an edge', 'connector': 'start/goal connector',
                'endpoint': 'direct start–goal line'}[ck['kind']]
    yd = yv + 120
    text(d, (30, yd), f'Query: {kind_txt}', font(21))
    if rs == 'rendered':
        raw = ck['raw_alpha_max']
        if raw <= tau < bnd:
            note = f'Raw max α = {raw:.4f} is below τ. The bound still exceeds τ, so it is occupied.'
        elif raw > tau:
            note = f'Raw max α = {raw:.4f} already exceeds τ (early exit).'
        else:
            note = f'Raw max α = {raw:.4f}.'
        text(d, (30, yd + 34), note, font(19), fill=MUTED)
    elif rs == 'cache_hit':
        text(d, (30, yd + 34), 'Answered from the render cache (1 cm grid).', font(19), fill=MUTED)
    else:
        text(d, (30, yd + 34), 'No non-empty voxel near the sphere, so the query is free without rendering.',
             font(19), fill=MUTED)
    if st['kind'] == 'batch':
        text(d, (RW - 30, 30), f'▶▶ ×{st["count"]}', font(30, sym=True), fill=MUTED, anchor='ra')
    return im


def cost_plot(iters, k, final_costs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ks = list(range(len(iters))) + [len(iters)]
    col = [it['costs']['collision'] for it in iters] + [final_costs['final_collision_cost']]
    smo = [it['costs']['smoothness'] for it in iters] + [final_costs['final_smoothness_cost']]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), dpi=100)
    for ax, ys, name, c in ((axs[0], col, 'collision cost', '#c0392b'), (axs[1], smo, 'smoothness cost', '#4b2a8a')):
        ax.plot(ks, ys, color='#cccccc', lw=1.5)
        ax.plot(ks[:k + 1], ys[:k + 1], color=c, lw=2.5)
        ax.plot([ks[k]], [ys[k]], 'o', color=c)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel('iteration', fontsize=10)
        ax.tick_params(labelsize=9)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axs[1].set_yscale('log')
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def opt_panel(st, meta, iters, trace_dir):
    im = Image.new('RGB', (RW, H), 'white')
    d = ImageDraw.Draw(im)
    n_it = meta['optimizer']['iters']
    kind = st['kind']
    if kind == 'opt_intro':
        header(d, 'Step 2 · Trajectory optimization', 'B-spline fit of the A* path')
        for j, s_ in enumerate(['The A* path is fitted with a cubic B-spline.',
                                'Each iteration renders the opacity around samples of',
                                'the curve (r = 0.3 m) and moves the control points',
                                'down the gradient of the collision and smoothness costs.',
                                'Every step is re-checked with the risk-bounded checker.',
                                'A step that collides or raises the cost is halved.']):
            text(d, (30, 150 + 36 * j), s_, font(22))
        return im
    if kind == 'opt_done':
        c = meta['costs']
        header(d, 'Step 2 · Trajectory optimization', f'done · {n_it} of {n_it} iterations accepted')
        text(d, (30, 150), 'Final trajectory is collision free', font(30, bold=True), fill=GREEN)
        for j, s_ in enumerate([f'collision cost {c["initial_collision_cost"]:.3f} → {c["final_collision_cost"]:.3f}',
                                f'smoothness cost {c["initial_smoothness_cost"]:.3f} → {c["final_smoothness_cost"]:.3f}',
                                f'path length {c["initial_path_length_m"]:.2f} m → {c["final_path_length_m"]:.2f} m',
                                'blue: A* path · grey: initial B-spline · green: final']):
            text(d, (30, 210 + 40 * j), '· ' + s_, font(24))
        im.paste(cost_plot(iters, len(iters), meta['costs']), (30, 420))
        return im
    it = st['it']
    k = it['iter']
    header(d, 'Step 2 · Trajectory optimization', f'iteration {k + 1} of {n_it}')
    text(d, (30, 116), 'Opacity around the 5 highest-cost samples (r = 0.3 m)', font(20, bold=True))
    ts = 118
    for j, s_ in enumerate(it['top_samples'][:5]):
        img = opacity_rgb(load16(os.path.join(trace_dir, s_['alpha_image'])))
        c = tuple(int(255 * v) for v in TRAJ_CMAP(min(1.0, s_['alpha']))[:3])
        im.paste(boxed(img, ts, c, pad=5), (30 + j * (ts + 14), 150))
        text(d, (30 + j * (ts + 14) + ts // 2 + 5, 150 + ts + 16), f'α = {s_["alpha"]:.2f}', font(17), anchor='ma')
    text(d, (30, 320), 'Arrows: descent direction of the collision cost at those samples. Grey line: initial B-spline.',
         font(16), fill=MUTED)
    # attempts
    y = 370
    text(d, (30, y), 'Step checks', font(20, bold=True))
    x = 30
    for a_i, (_, v) in enumerate(st['attempts']):
        if a_i >= st['shown']:
            break
        res = v['result']
        col, lab = {'accepted': (GREEN, '✓ free, lower cost'),
                    'rejected_collision': (RED, '✗ collision'),
                    'rejected_cost': (ORANGE, '✗ cost')}[res]
        ss = v['step_size']
        frac = '1' if ss >= 1 else f'1/{int(round(1 / ss))}'
        s_ = f'step {frac}  '
        f1, f2 = font(17), font(17, sym=True)
        w1 = d.textlength(s_, font=f1)
        w2 = d.textlength(lab, font=f2)
        bw = int(w1 + w2 + 20)
        if x + bw > RW - 20:
            x = 30
            y += 40
        d.rounded_rectangle([x, y + 34, x + bw, y + 66], radius=8, outline=col, width=2)
        text(d, (x + 10, y + 39), s_, f1)
        text(d, (x + 10 + w1, y + 39), lab, f2, fill=col)
        x += bw + 10
    if st['kind'] == 'opt_attempt' and st['v']['result'] == 'rejected_collision':
        text(d, (30, y + 80), 'Red dots: where the checker finds the candidate occupied.', font(16), fill=MUTED)
    im.paste(cost_plot(iters, k, meta['costs']), (30, 600))
    return im


def title_card(meta):
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    text(d, (W // 2, 330), 'Collision Rendering: planning step by step', font(52, bold=True), anchor='mm')
    text(d, (W // 2, 410), 'Stonehenge scene · sphere radius 0.05 m · τ = 0.01', font(28), fill=MUTED, anchor='mm')
    text(d, (W // 2, 500), 'Step 1: A* with risk-bounded collision queries     Step 2: B-spline trajectory optimization',
         font(26), anchor='mm')
    text(d, (W // 2, 560), 'Data from one logged planning run', font(20), fill=MUTED, anchor='mm')
    return im


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace_dir')
    ap.add_argument('mesh')
    ap.add_argument('out')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--yaw', type=float, default=-45.0, help='overview camera yaw (deg) from the side view of the start-goal line')
    ap.add_argument('--preview', nargs='*', type=int, help='write PNGs of these timeline states into <out> (a folder)')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    meta, events = load_trace(args.trace_dir)
    tl = build_timeline(meta, events, args.fps)
    if args.list:
        t = 0
        for j, st in enumerate(tl):
            extra = st.get('check', {}).get('render_status', '') if 'check' in st else ''
            print(f'{j:4d} {t / args.fps:6.1f}s {st["kind"]:12s} n={st["n"]:3d} upto={st["upto"]} {extra}')
            t += st['n']
        print(f'total {t / args.fps:.1f} s, {t} frames')
        return

    iters = [e for e in events if e['type'] == 'opt_iter']
    # close-up camera for the optimizer: where the trajectory moves most
    s0 = np.array(iters[0]['current_samples'])
    s1 = np.array(next(e for e in events if e['type'] == 'opt_done')['final_trajectory'])
    focus = s0[int(np.argmax(np.linalg.norm(s1 - s0, axis=1)))]
    print('optimizer focus', focus, 'max move', np.linalg.norm(s1 - s0, axis=1).max())
    scene = Scene(meta, events, args.mesh, args.yaw)
    far = scene.cam_far
    fdir = np.array(far[0]) - np.array(far[1])
    fdir /= np.linalg.norm(fdir)
    close = (focus + 4.2 * fdir, focus, (0, 1, 0))

    astar_checks = [e for e in events if e['type'] == 'check' and e['phase'] == 'astar']
    counters = dict(search=0, queries=0, occupied=0, total=len(astar_checks), rendered=0, prefilter=0, cache=0,
                    n_search=sum(e['type'] == 'search' for e in events))
    for e in astar_checks:
        rs = e['render_status']
        counters['rendered'] += rs == 'rendered'
        counters['prefilter'] += rs in ('prefilter_empty', 'empty_local_model')
        counters['cache'] += rs == 'cache_hit'

    def counters_at(upto):
        c = dict(counters)
        c['search'] = sum(1 for e in events[:upto + 1] if e['type'] == 'search')
        q = [e for e in events[:upto + 1] if e['type'] == 'check' and e['phase'] == 'astar']
        c['queries'] = len(q)
        c['occupied'] = sum(1 for e in q if not e['free'])
        return c

    def render_state(st, cam_u=None):
        if st['kind'] == 'title':
            return title_card(meta)
        scene.advance(st['upto'])
        scene.draw(st)
        if st.get('cam_move'):
            scene.set_camera(lerp_cam(far, close, 1.0 if cam_u is None else cam_u))
        elif st.get('cam_back'):
            scene.set_camera(lerp_cam(close, far, 1.0 if cam_u is None else cam_u))
        elif st['kind'] in ('opt_iter', 'opt_attempt'):
            scene.set_camera(close)
        else:
            scene.set_camera(far)
        frame = Image.new('RGB', (W, H), 'white')
        frame.paste(scene.shot(), (0, 0))
        if st['kind'].startswith('opt'):
            panel = opt_panel(st, meta, iters, args.trace_dir)
        else:
            panel = astar_panel(st, meta, counters_at(st['upto']), args.trace_dir)
        frame.paste(panel, (LW, 0))
        ImageDraw.Draw(frame).line([(LW, 40), (LW, H - 40)], fill=(225, 225, 230), width=2)
        return frame

    if args.preview is not None:
        os.makedirs(args.out, exist_ok=True)
        for j, st in enumerate(tl):
            if scene.applied < st['upto'] and j not in args.preview:
                scene.advance(st['upto'])
            if j in args.preview:
                p = os.path.join(args.out, f'state_{j:04d}.png')
                render_state(st).save(p)
                print('saved', p)
        return

    tmp = tempfile.mkdtemp()
    f = 0
    try:
        for st in tl:
            if st.get('cam_move') or st.get('cam_back'):
                for u in range(st['n']):
                    render_state(st, u / max(1, st['n'] - 1)).save(os.path.join(tmp, f'{f:05d}.png'))
                    f += 1
                continue
            first = os.path.join(tmp, f'{f:05d}.png')
            render_state(st).save(first)
            f += 1
            for _ in range(st['n'] - 1):
                dst = os.path.join(tmp, f'{f:05d}.png')
                try:
                    os.link(first, dst)
                except OSError:
                    shutil.copyfile(first, dst)
                f += 1
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(args.fps), '-i', os.path.join(tmp, '%05d.png'),
                        '-c:v', 'libx264', '-preset', 'slow', '-crf', '26', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', args.out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('saved', args.out, f'({f} frames, {f / args.fps:.1f} s)')


if __name__ == '__main__':
    main()
