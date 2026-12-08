"""LC-GT3 panels: shut lines, the parts that open, and the wiper, for the game to animate.

Runs in three steps of build_lc_gt3_v2.py:
  1. `after_cockpit(v1, shell, pal, cabin)`, once the shell is painted and the cabin fitted to it (the driver wraps
     v1.cockpit with it, so the cabin measures the shell before the gaps are in it): cuts the shut lines
     into the shell as real gaps (GAP: 3 mm wide, 6 mm deep, drawn as smooth curves on the surface the way
     lc_gt3_regions draws the paint), marks the faces inside the bonnet's and the doors' lines, lines those panels,
     and builds the wiper on the windscreen as the game's rain system sweeps it.
  2. `split_panels(v1, car, body)`, after the materials and UVs: takes the marked faces out of BODY as nodes of their
     own (BONNET, DOOR_L, DOOR_R, WIPER), children of BODY, each with its origin on its hinge or pivot axis.
  3. `ext_fx()`: the `CAR.extras.extFx` dict (src/lib/render/car-ext-fx-types.ts) that binds those nodes to the game's
     extension animations: the wiper to the rain wiper's phase, the doors and bonnet to extra switches.

Frames: Blender's here (+X the car's left, +Y rearward, +Z up); `ext_fx` writes glTF's (+X left, +Y up, +Z forward).
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ATTR = "lc_panel"                                   # face attribute: which node a face goes to (0: stays in BODY)
IDS = {"BONNET": 1, "DOOR_L": 2, "DOOR_R": 3, "WIPER": 4}
GAP = dict(width=0.003, depth=0.006, step=0.006, ribbon=0.012)
LINER = 0.010                                       # the panels' inside faces, this far in
OPEN = dict(door_deg=62.0, bonnet_deg=42.0, door_s=0.9, bonnet_s=1.4)
# The game's wiper for a closed car that is not a road car (windscreen-water.ts, SINGLE_WIPER), as a driver on the left
# has it, but parked upright up the screen's centre line as the concept's is: one blade from the foot of the
# screen's middle, sweeping from there across the driver
WIPER = dict(pivot=(0.455, -0.03), inner=0.18, outer=0.98, park_deg=90.0, sweep_deg=68.0, max_len=0.62, clear=0.004)
EYE = (0.362, 0.092, 0.996)                         # the cockpit camera (v1.car_extras), to find the glass as the game does
# A windscreen node of its own must not be called "windscreen": the rain system leaves out anything with "screen" in its
# name or its material's (windscreen-water.ts, NOT_WINDSCREEN). This name is kept apart by the template merge too
WINDSCREEN_NODE = "GLASS_FRONT"
STATE = {}                                          # what `split_panels` and `ext_fx` need from `after_cockpit`

# ---------------------------------------------------------------------------------------------------------------
# The lines. Left side (+x) and the centre; the right side is the mirror image.
# ---------------------------------------------------------------------------------------------------------------
# The door below its glass, in the side view (y, z): down from the A-pillar's foot ahead of the mirror, along the top
# of the teal sill, up the front of the teal on the rear arch (concept 03) to the foot of the B-pillar. The line round
# the glass itself is taken off the glass (door_loop)
DOOR_LOWER = [(0.752, 0.80), (0.752, 0.70), (0.748, 0.62), (0.728, 0.555), (0.685, 0.485), (0.63, 0.41), (0.565, 0.345),
              (0.48, 0.308), (0.36, 0.295), (0.0, 0.292), (-0.30, 0.292), (-0.395, 0.30), (-0.43, 0.345), (-0.42, 0.42),
              (-0.385, 0.54), (-0.33, 0.67), (-0.285, 0.77), (-0.225, 0.84)]
DOOR_GLASS_MARGIN = 0.008
# The bonnet from above (x, y), the left half from the nose's centre to the rear corner: its leading edge over the
# badge, its side inside the teal stripe on the wing's crest. Its rear edge runs ahead of the windscreen's foot
BONNET_HALF = [(0.0, -2.13), (0.12, -2.123), (0.24, -2.098), (0.36, -2.072), (0.45, -2.052), (0.505, -2.01), (0.535, -1.94),
               (0.548, -1.84), (0.56, -1.72), (0.575, -1.60), (0.60, -1.50),
               (0.645, -1.32), (0.68, -1.15), (0.695, -1.00), (0.70, -0.92)]
BONNET_REAR = dict(ahead=0.045, corner_x=0.66, pivot_clear=0.05)
FILLER_FLAP = dict(radius=0.058)
# The front end's seams, in the side view: the bumper's from the headlight's outer end back to the arch, the wing's
# from under its slot (lc_gt3_face's wing_slot) down to the gill
SEAMS = dict(bumper_dir=(1.0, 0.10), wing_slot=None, wing_dir=(0.06, -1.0))


# ---------------------------------------------------------------------------------------------------------------
# Curves on the surface
# ---------------------------------------------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-12, 1.0, n)


def _bvh(obj):
    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())


def spline(points, closed, step):
    """A Catmull-Rom curve through the points, sampled about every `step`"""
    P = [np.asarray(p, float) for p in points]
    n = len(P)
    out = []
    for i in range(n if closed else n - 1):
        p0 = P[(i - 1) % n] if (closed or i > 0) else 2 * P[0] - P[1]
        p1, p2 = P[i], P[(i + 1) % n]
        p3 = P[(i + 2) % n] if (closed or i + 2 < n) else 2 * P[-1] - P[-2]
        m1, m2 = 0.5 * (p2 - p0), 0.5 * (p3 - p1)
        k = max(2, int(np.linalg.norm(p2 - p1) / step))
        for j in range(k):
            t = j / k
            out.append(p1 * (2 * t**3 - 3 * t**2 + 1) + m1 * (t**3 - 2 * t**2 + t) + p2 * (-2 * t**3 + 3 * t**2) + m2 * (t**3 - t**2))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def resample(P, closed, step):
    """The polyline's points at even spacing along it"""
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n = max(4, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.c_[[np.interp(t, s, Q[:, k]) for k in range(3)]].T


def smooth(A, closed, passes=2):
    A = np.array(A, float)
    for _ in range(passes):
        if closed:
            A = 0.25 * np.roll(A, 1, 0) + 0.5 * A + 0.25 * np.roll(A, -1, 0)
        else:
            A[1:-1] = 0.25 * A[:-2] + 0.5 * A[1:-1] + 0.25 * A[2:]
    return A


def on_surface(bvh, P, closed, snap=0.05, normal_passes=6):
    """The points moved onto the body, and the body's normal at each (smoothed along the line)"""
    Q, N = [], []
    for p in P:
        loc, nor, _i, d = bvh.find_nearest(Vector(p))
        if loc is not None and d < snap:
            Q.append(np.array(loc))
            N.append(np.array(nor))
        else:
            Q.append(np.array(p))
            N.append(N[-1] if N else np.array((0.0, 0.0, 1.0)))
    return np.array(Q), _unit(smooth(N, closed, normal_passes))


def surface_line(bvh, anchors, closed, step=None):
    """A smooth line on the body through the anchors (3D points on or near it): [points, normals]"""
    step = step or GAP["step"]
    P = spline(anchors, closed, step)
    P, _n = on_surface(bvh, P, closed)
    P = resample(smooth(P, closed, 2), closed, step)
    return on_surface(bvh, P, closed)


def simplify(P, N, closed, tol=1e-4, longest=0.04):
    """The line's points thinned where it runs straight: none is further than `tol` from the thinned line, and no
    piece is longer than `longest`"""
    n = len(P)
    keep, k = [0], 0
    last = n if closed else n - 1
    while k < last:
        j = k + 1
        while j < last:
            a, b = P[k], P[(j + 1) % n]
            ab = b - a
            L2 = float(ab @ ab)
            if L2 > longest**2:
                break
            Q = P[k + 1: j + 1] - a
            t = np.clip(Q @ ab / max(L2, 1e-18), 0, 1)
            if np.linalg.norm(Q - t[:, None] * ab, axis=1).max() > tol:
                break
            j += 1
        k = j
        if k < n:
            keep.append(k)
    return P[keep], N[keep]


def cast(bvh, view, u, v):
    """A point on the body seen along an axis: "x" (y, z) from the left, "-x" from the right, "z" (x, y) from above"""
    o, d = {"x": ((3.0, u, v), (-1, 0, 0)), "-x": ((-3.0, u, v), (1, 0, 0)), "z": ((u, v, 3.0), (0, 0, -1))}[view]
    loc, nor, idx, _d = bvh.ray_cast(Vector(o), Vector(d), 10.0)
    return (np.array(loc), np.array(nor), idx) if loc is not None else (None, None, None)


def mirror_line(bvh, P, closed):
    Q = np.array(P) * np.array([-1.0, 1.0, 1.0])
    return on_surface(bvh, Q[::-1], closed)


# ---------------------------------------------------------------------------------------------------------------
# Where the lines go on this body
# ---------------------------------------------------------------------------------------------------------------
def glass_island(shell, pal, near):
    """The connected glass faces nearest a point: (bmesh, faces)"""
    bm = bmesh.new()
    bm.from_mesh(shell.data)
    bm.faces.ensure_lookup_table()
    names = [m.name if m else "" for m in shell.data.materials]
    gi = names.index(pal["glass"].name)
    glass = [f for f in bm.faces if f.material_index == gi]
    seed = min(glass, key=lambda f: (f.calc_center_median() - Vector(near)).length)
    seen, stack, out = {seed.index}, [seed], []
    while stack:
        f = stack.pop()
        out.append(f)
        for e in f.edges:
            for g in e.link_faces:
                if g.material_index == gi and g.index not in seen:
                    seen.add(g.index)
                    stack.append(g)
    return bm, out


def island_outline(faces):
    """The island's outer boundary as an ordered loop of points (its longest boundary loop)"""
    inside = {f.index for f in faces}
    nxt = {}
    for f in faces:
        for lp in f.loops:
            if not any(g.index in inside for g in lp.edge.link_faces if g is not f):
                nxt.setdefault(lp.vert.index, []).append((lp.link_loop_next.vert.index, lp.vert.co.copy()))
    loops, used = [], set()
    for start in list(nxt):
        if start in used:
            continue
        loop, v = [], start
        while v in nxt and v not in used:
            used.add(v)
            w, co = nxt[v][0]
            loop.append(np.array(co))
            v = w
        loops.append(np.array(loop))
    def length(L):
        return float(np.linalg.norm(np.diff(np.vstack([L, L[:1]]), axis=0), axis=1).sum())
    return max(loops, key=length)


def door_loop(shell, pal, bvh):
    """The left door's shut line: round its glass, a margin outside it, and DOOR_LOWER below"""
    bm, faces = glass_island(shell, pal, (0.85, 0.2, 0.95))
    G = island_outline(faces)
    c = np.mean([np.array(f.calc_center_median()) for f in faces], axis=0)
    bm.free()
    G = resample(smooth(resample(G, True, 0.01), True, 6), True, 0.01)
    G, N = on_surface(bvh, G, True)
    T = _unit(np.roll(G, -1, 0) - np.roll(G, 1, 0))
    S = _unit(np.cross(T, N))
    S *= np.where(np.einsum("ij,ij->i", S, G - c) < 0, -1.0, 1.0)[:, None]
    O = smooth(G + S * DOOR_GLASS_MARGIN, True, 2)
    # the part over the glass: from the A-pillar's foot up and over to the B-pillar's foot (above the glass's own foot)
    y0, y1 = G[:, 1].min(), G[:, 1].max()
    z_foot = np.interp(O[:, 1], [y0, y1], [G[np.argmin(G[:, 1]), 2], G[G[:, 1] > y1 - 0.06][:, 2].min()])
    over = O[:, 2] > z_foot + 0.035
    k = int(np.argmin(over))                       # start the walk at a point under the glass
    idx = [(k + i) % len(O) for i in range(len(O)) if over[(k + i) % len(O)]]
    arc = O[idx]
    if arc[0, 1] > arc[-1, 1]:                     # front (A-pillar) first
        arc = arc[::-1]
    lower = [cast(bvh, "x", y, z)[0] for y, z in DOOR_LOWER]
    anchors = list(arc[::3]) + [p for p in lower if p is not None]
    return surface_line(bvh, anchors, True)


def screen_foot(glass_bvh, is_glass, xs):
    """The windscreen's foot seen from above: its foremost y at each x (None where there is no glass)"""
    out = []
    for x in xs:
        y_first = None
        for y in np.arange(-1.6, -0.3, 0.004):
            loc, _n, idx, _d = glass_bvh.ray_cast(Vector((x, y, 3.0)), Vector((0, 0, -1)), 10.0)
            if loc is not None and is_glass[idx]:
                y_first = y
                break
        out.append(y_first)
    return out


def bonnet_loop(bvh, glass_bvh, is_glass, pivot_y=None):
    """The bonnet's shut line: BONNET_HALF and a rear edge ahead of the windscreen's foot (and of the wiper's pivot)"""
    r = BONNET_REAR
    xs = np.linspace(0.0, r["corner_x"], 12)
    foot = screen_foot(glass_bvh, is_glass, xs)
    if sum(y is not None for y in foot) < 4:   # no windscreen found: a plain rear edge
        foot = [-0.82] * len(xs)
    rear = []
    for x, y in zip(xs, foot):
        if y is None:
            continue
        y -= r["ahead"]
        if pivot_y is not None:   # round the wiper's pivot on the centre line
            y = min(y, pivot_y - r["pivot_clear"] + 0.6 * abs(x))
        rear.append((x, y))
    ys = smooth(np.array(rear)[:, 1:], False, 2)[:, 0]
    rear = [(x, float(y)) for (x, _y), y in zip(rear, ys)]
    half = BONNET_HALF + rear[::-1]                                  # from the nose's centre round to the rear's centre
    full = half + [(-x, y) for x, y in half[-2:0:-1]]
    anchors = [cast(bvh, "z", x, y)[0] for x, y in full]
    P, N = surface_line(bvh, [a for a in anchors if a is not None], True)
    return P, N, rear


def arch_seam(bvh, shell, pal, start, direction, reach=0.6, stop_short=0.004, view="x"):
    """An open line in the side view from `start` (y, z) along `direction` until the paint ends (an arch, a vent, a
    pocket), stopping just short of it"""
    names = [m.name if m else "" for m in shell.data.materials]
    paint = {names.index(pal[k].name) for k in ("paint", "accent") if pal[k].name in names}
    d = np.array(direction, float) / np.linalg.norm(direction)
    pts, x_prev = [], None
    for s in np.arange(0.0, reach, 0.002):
        y, z = np.array(start) + d * s
        loc, _n, idx = cast(bvh, view, y, z)
        if loc is None or shell.data.polygons[idx].material_index not in paint or (x_prev is not None and abs(loc[0] - x_prev) > 0.02):
            break
        pts.append(loc)
        x_prev = loc[0]
    n_short = int(stop_short / 0.002)
    pts = pts[n_short: len(pts) - n_short]
    if len(pts) < 10:
        print("[lc-gt3 panels] no seam from", start, "points", len(pts))
        return None
    return surface_line(bvh, pts[::10] + [pts[-1]], False)


# ---------------------------------------------------------------------------------------------------------------
# Cutting the gaps
# ---------------------------------------------------------------------------------------------------------------
def _ribbon(name, P, N, closed, half):
    n = len(P)
    verts = [tuple(p - nm * half) for p, nm in zip(P, N)] + [tuple(p + nm * half) for p, nm in zip(P, N)]
    faces = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o, BVHTree.FromPolygons(verts, faces)


def cut_gaps(v1, shell, pal, lines):
    """lines: [dict(name, P, N, closed, panel=None, seeds=[])]. Cuts each as a gap (two cuts GAP.width apart, the strip
    between them sunk GAP.depth and made black, an open line's ends closed square), and marks the faces inside a closed
    line that has a `panel` with it (flooded from its seeds up to the gap; its side of the gap's wall goes with it).
    Returns the shell and a report; warns if a panel's line did not close"""
    w, h = GAP["width"], GAP["ribbon"]
    cutters, thin, ribs = [], [], []
    for k, L in enumerate(lines):
        closed = L["closed"]
        P, N = simplify(L["P"], L["N"], closed)
        thin.append(P)
        mine = []
        if closed:
            fwd, back = _unit(np.roll(P, -1, 0) - P), _unit(P - np.roll(P, 1, 0))
        else:
            d = _unit(np.diff(P, axis=0))
            fwd, back = np.vstack([d, d[-1:]]), np.vstack([d[:1], d])
        T = _unit(fwd + back)
        S = _unit(np.cross(T, N))
        mitre = 1.0 / np.maximum(np.einsum("ij,ij->i", T, fwd), 0.5)
        for sgn in (1, -1):
            o, b = _ribbon(f"gap_{k}_{sgn}", P + S * (sgn * w / 2 * mitre)[:, None], N, closed, h)
            cutters.append(o)
            mine.append(b)
        if not closed:
            for e in (0, -1):
                Q = np.array([P[e] - S[e] * (w / 2), P[e] + S[e] * (w / 2)])
                o, b = _ribbon(f"gap_{k}_cap{e}", Q, np.array([N[e], N[e]]), False, h)
                cutters.append(o)
                mine.append(b)
        ribs.append(mine)
    shell = v1.knife(shell, cutters)
    me = shell.data
    names = [m.name if m else "" for m in me.materials]
    if pal["black"].name not in names:
        me.materials.append(pal["black"])
        names.append(pal["black"].name)
    i_black = names.index(pal["black"].name)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    layer = bm.faces.layers.int.get(ATTR) or bm.faces.layers.int.new(ATTR)
    C = np.array([tuple(f.calc_center_median()) for f in bm.faces])
    VC = np.array([tuple(v.co) for v in bm.verts])
    strip_all, report = set(), {}
    fb = BVHTree.FromBMesh(bm)
    for L, P, mine in zip(lines, thin, ribs):
        # the strip between a line's two cuts: the faces whose corners are all on the cuts or between them, that reach
        # from one cut to the other (or have a corner between them)
        D = resample(P, L["closed"], 0.0005)
        kd = KDTree(len(D))
        for i, p in enumerate(D):
            kd.insert(Vector(p), i)
        kd.balance()
        lo, hi = P.min(0) - 3 * w, P.max(0) + 3 * w
        where = {}   # vertex -> 0 between the cuts, 1 / 2 on a long cut, 3 on an end cap
        for i in np.nonzero(np.all((VC >= lo) & (VC <= hi), axis=1))[0]:
            v = Vector(VC[i])
            _co, k_near, d = kd.find(v)
            if d > 2 * w:
                continue
            near = [b.find_nearest(v) for b in mine]
            hit = [k + 1 for k, nb in enumerate(near) if nb[3] < 1e-4]
            if hit:
                where[int(i)] = min(hit[0], 3) if len(hit) == 1 else 3
            elif L["closed"] or 0 < k_near < len(D) - 1:
                # between the two long cuts: on the inner side of each
                qa, qb = near[0][0], near[1][0]
                if (v - qa).dot(qb - qa) > 0 and (v - qb).dot(qa - qb) > 0:
                    where[int(i)] = 0
        strip = set()
        for i in where:
            for f in bm.verts[i].link_faces:
                if f.index in strip or not all(v.index in where for v in f.verts):
                    continue
                kinds = {where[v.index] for v in f.verts}
                if len(kinds - {3}) >= 2 or 0 in kinds or kinds == {3}:
                    strip.add(f.index)
        strip_all |= strip
        # every point of the line should lie on a face of its strip
        holes = [p for p in D[::4] if (lambda h: h[2] is None or h[2] not in strip)(fb.find_nearest(Vector(p)))]
        report[L["name"]] = dict(points=len(P), strip=len(strip), holes=len(holes), at=[[round(float(v), 3) for v in p] for p in holes[:6:2]])
    # the panels: flooded from their seeds, stopped by the gaps
    fbvh = fb
    for L in lines:
        if not L.get("panel"):
            continue
        P = L["P"]
        lo, hi = Vector(P.min(0) - 0.08), Vector(P.max(0) + 0.08)
        start = [fbvh.find_nearest(Vector(s))[2] for s in L["seeds"]]
        seen = {i for i in start if i is not None and i not in strip_all}
        stack = list(seen)
        escaped = 0
        while stack:
            f = bm.faces[stack.pop()]
            f[layer] = L["panel"]
            for e in f.edges:
                for g in e.link_faces:
                    if g.index in seen or g.index in strip_all:
                        continue
                    c = C[g.index]
                    if not all(lo[i] <= c[i] <= hi[i] for i in range(3)):
                        escaped += 1
                        continue
                    seen.add(g.index)
                    stack.append(g.index)
        B = C[list(seen)]
        report[L["name"]].update(panel=len(seen), escaped=escaped, box=[[round(float(v), 2) for v in B.min(0)], [round(float(v), 2) for v in B.max(0)]])
    # sink the strips: each becomes the gap's floor, with walls up to the two lips
    strip_faces = [bm.faces[i] for i in strip_all]
    nrm = {}
    for f in strip_faces:
        for v in f.verts:
            nrm[v.index] = nrm.get(v.index, Vector((0, 0, 0))) + f.normal * f.calc_area()
    old = {v.index: v.co.copy() for f in strip_faces for v in f.verts}
    nrm = {i: n.copy() for i, n in nrm.items()}
    ret = bmesh.ops.extrude_face_region(bm, geom=strip_faces)
    floor = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]
    new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    left = [f for f in strip_faces if f.is_valid]
    if left:
        bmesh.ops.delete(bm, geom=left, context="FACES")
    kd = KDTree(len(old))
    for i, co in old.items():
        kd.insert(co, i)
    kd.balance()
    new_set = set(new_verts)
    for v in new_verts:
        n = nrm[kd.find(v.co)[1]]
        v.co -= n.normalized() * GAP["depth"]
    floor_set = set(floor)
    walls = set()
    for v in new_verts:
        for f in v.link_faces:
            if f not in floor_set:
                walls.add(f)
    for f in floor:
        f.material_index = i_black
        f[layer] = 0
        f.smooth = True
    for f in walls:
        owner = 0
        for e in f.edges:
            if e.verts[0] not in new_set and e.verts[1] not in new_set:   # the lip
                for g in e.link_faces:
                    if g is not f:
                        owner = g[layer]
        f.material_index = i_black
        f[layer] = owner
        f.smooth = True
    bm.normal_update()
    wrong = []
    for f in walls:   # the walls face into the gap
        fl = next((g for e in f.edges for g in e.link_faces if g in floor_set), None)
        if fl is not None and f.normal.dot(fl.calc_center_median() - f.calc_center_median()) < 0:
            wrong.append(f)
    if wrong:
        bmesh.ops.reverse_faces(bm, faces=wrong)
    report["gap"] = dict(floor=len(floor), walls=len(walls))
    # the walls and floor carry a corner for every edge of the body the line crossed: merge what lies flat (the lips
    # keep theirs, they are the body's)
    inner = list({e for f in list(walls) + floor for e in f.edges if e.verts[0] in new_set or e.verts[1] in new_set})
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(3.0), verts=new_verts, edges=inner, delimit={"MATERIAL"})
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    for name, r in report.items():
        if r.get("escaped") or (r.get("holes") and "panel" in r):
            print(f"[lc-gt3 panels] WARNING: the {name} line is not closed ({r})")
    return shell, report


# ---------------------------------------------------------------------------------------------------------------
# Marks, liners
# ---------------------------------------------------------------------------------------------------------------
def tag(obj, panel):
    me = obj.data
    a = me.attributes.get(ATTR) or me.attributes.new(ATTR, "INT", "FACE")
    a.data.foreach_set("value", [int(panel)] * len(me.polygons))


def liner(v1, shell, pal, panel, name, offset=LINER, flip=True, keep=("paint", "accent")):
    """A copy of the panel's painted faces, `offset` in: its inside face (facing in), or a close-out under it"""
    me = shell.data
    names = [m.name if m else "" for m in me.materials]
    mats = {names.index(pal[k].name) for k in keep if pal[k].name in names}
    bm = bmesh.new()
    bm.from_mesh(me)
    layer = bm.faces.layers.int.get(ATTR)
    bm.normal_update()
    faces = [f for f in bm.faces if f[layer] == panel and f.material_index in mats]
    nrm, idx, V = {}, {}, []
    for f in faces:
        for v in f.verts:
            nrm[v.index] = nrm.get(v.index, Vector((0, 0, 0))) + f.normal * f.calc_area()
    F = []
    for f in faces:
        loop = []
        for v in f.verts:
            if v.index not in idx:
                idx[v.index] = len(V)
                V.append(tuple(v.co - nrm[v.index].normalized() * offset))
            loop.append(idx[v.index])
        F.append(tuple(loop[::-1]) if flip else tuple(loop))
    bm.free()
    o = v1.mesh_from(name, V, F, pal["interior"])
    dec = o.modifiers.new("decimate", "DECIMATE")   # seen dimly, as the cabin's inner skin is
    dec.ratio = 0.4
    v1.apply_all(o)
    v1.shade_smooth(o, 50)
    return o


def in_poly(pt, poly):
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) / (y2 - y1) * (x2 - x1):
            inside = not inside
    return inside


def tag_parts(objs, bonnet_xy, door_yz):
    """Parts that ride on a panel: what stands on the bonnet (its pins, the vents' louvres) and on a door (its mirror)"""
    out = {}
    for o in objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        M = o.matrix_world
        B = np.array([tuple(M @ Vector(c)) for c in o.bound_box])
        c, lo, hi = B.mean(0), B.min(0), B.max(0)
        panel = 0
        if all(in_poly((x, y), bonnet_xy) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])) and 0.55 < c[2] < 0.95:
            panel = IDS["BONNET"]
        elif o.name.startswith("mirror") and abs(c[0]) > 0.75 and in_poly((c[1], min(c[2], 0.84)), door_yz):
            panel = IDS["DOOR_L"] if c[0] > 0 else IDS["DOOR_R"]
        if panel:
            tag(o, panel)
            out[o.name] = panel
    return out


# ---------------------------------------------------------------------------------------------------------------
# The wiper
# ---------------------------------------------------------------------------------------------------------------
GLASS_NAME, NOT_SCREEN = ("glass", "window", "windscreen", "windshield"), ("light", "lamp", "lens", "led", "screen", "display", "mirror")


def _is_glass(m):
    n = m.name.lower() if m else ""
    return any(k in n for k in GLASS_NAME) and not any(k in n for k in NOT_SCREEN)


def soup(objs):
    """The objects' faces as one triangle soup in the car's frame: (vertices, triangles, is-glass per triangle)"""
    V, T, G = [], [], []
    for o in objs:
        me, M = o.data, o.matrix_world
        k = len(V)
        V += [tuple(M @ v.co) for v in me.vertices]
        glass = [_is_glass(m) for m in me.materials]
        me.calc_loop_triangles()
        for t in me.loop_triangles:
            T.append(tuple(i + k for i in t.vertices))
            G.append(bool(glass and glass[t.material_index]))
    return np.array(V), T, np.array(G)


def screen_frame(V, T, G, eye=EYE):
    """The windscreen's plane as the game fits it (windscreen-water.ts, findWindscreenGlass): the glass ahead of the
    driver's eye that faces forward and up; returns origin, U (to the car's left), V (up the glass), N (out), extents"""
    rake = np.array((0.0, -0.714, 0.7)) / np.linalg.norm((0.714, 0.7))
    tri = np.array(T)[G]
    if not len(tri):
        return None
    A, B, C = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    c = (A + B + C) / 3
    n = np.cross(B - A, C - A)
    area = 0.5 * np.linalg.norm(n, axis=1)
    ok = area > 1e-10
    n = n / np.where(ok, 2 * area, 1.0)[:, None]
    facing = n @ rake
    ahead, up = eye[1] - c[:, 1], c[:, 2] - eye[2]
    ok &= (ahead >= 0.2) & (ahead <= 1.6) & (up >= -0.45) & (up <= 0.6) & (np.abs(c[:, 0]) <= 1.0) & (np.abs(facing) >= 0.55)
    if area[ok].sum() < 0.15:
        return None
    nsum = (n[ok] * (np.sign(facing[ok]) * area[ok])[:, None]).sum(0)
    N = nsum / np.linalg.norm(nsum)
    O = (c[ok] * area[ok][:, None]).sum(0) / area[ok].sum()
    U = _unit(np.array((1.0, 0, 0)) - N * N[0])
    Vv = _unit(np.cross(N, U))
    if Vv[2] < 0:
        Vv = -Vv
    P = np.vstack([A[ok], B[ok], C[ok]]) - O
    P = P[np.abs(P @ N) <= 0.15]
    u, v = P @ U, P @ Vv
    return dict(O=O, U=U, V=Vv, N=N, u=(float(u.min()), float(u.max())), v=(float(v.min()), float(v.max())), area=float(area[ok].sum()))


def _sweep(path, sections, cap=True):
    """A solid along `path` [(point, right, up)], its section [(across, up)] scaled per station by `sections`
    [(width, height)] (the section is a unit outline)"""
    unit = [(-0.5, 0.0), (0.5, 0.0), (0.5, 0.75), (0.25, 1.0), (-0.25, 1.0), (-0.5, 0.75)]
    V, F = [], []
    m = len(unit)
    for (p, r, u), (wd, ht) in zip(path, sections):
        V += [tuple(p + r * (a * wd) + u * (b * ht)) for a, b in unit]
    for i in range(len(path) - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            F.append((a, b, b + m, a + m))
    if cap:
        F.append(tuple(range(m - 1, -1, -1)))
        F.append(tuple(range((len(path) - 1) * m, len(path) * m)))
    return V, F


def build_wiper(v1, sources, pal, spec=WIPER):
    """One arm and blade on a pivot at the foot of the windscreen's middle, parked where the game's rain wiper parks
    and turning about an axis leant so the blade stays near this wrapped glass over its sweep. `sources`: the shell
    and any part with glass (the windscreen may be a part of its own). Returns the objects (marked WIPER) and sets
    STATE["wiper"] (pivot, axis, park and end angles)"""
    SV, ST, SG = soup(sources)
    fr = screen_frame(SV, ST, SG)
    if fr is None:
        print("[lc-gt3 panels] no windscreen glass found: no wiper")
        return None
    bvh = BVHTree.FromPolygons([tuple(v) for v in SV], ST)
    O, U, V, N = fr["O"], fr["U"], fr["V"], fr["N"]
    width, height = fr["u"][1] - fr["u"][0], fr["v"][1] - fr["v"][0]
    # the driver sits on the left: the spec mirrored (pivot share from the other side, parked towards the right)
    pu = fr["u"][0] + (1.0 - spec["pivot"][0]) * width
    pv = fr["v"][0] + spec["pivot"][1] * height
    on_plane = O + U * pu + V * pv
    hit = bvh.ray_cast(Vector(on_plane + N * 0.4), Vector(-N), 1.0)
    pivot = np.array(hit[0]) if hit[0] is not None else on_plane
    r_in = spec["inner"] * height
    r_out = min(spec["outer"] * height, r_in + spec["max_len"])
    rs = np.linspace(r_in, r_out, 28)

    def frame(tilt):
        A = _unit(N * math.cos(tilt) - V * math.sin(tilt))
        e1 = _unit(U - A * (U @ A))
        return A, e1, np.cross(A, e1)

    def surface(A, e1, e2, deg):
        """Height along A of the body under the blade at this angle, and whether it is glass there"""
        d = e1 * math.cos(math.radians(deg)) + e2 * math.sin(math.radians(deg))
        hs, gl = [], []
        for r in rs:
            q = pivot + d * r
            loc, _n, idx, _d = bvh.ray_cast(Vector(q + A * 0.35), Vector(-A), 0.8)
            hs.append(float((np.array(loc) - pivot) @ A) if loc is not None else -0.2)
            gl.append(loc is not None and bool(SG[idx]))
        return np.array(hs), np.array(gl)

    # parked park_deg up from the car's right, unless this screen's foot rises faster than that: then where the blade
    # first lies on the glass. The far end likewise
    def first_on_glass(A, e1, e2, start, sgn):
        for k in range(0, 40, 2):
            _h, g = surface(A, e1, e2, start + sgn * k)
            if g.mean() >= 0.85:
                return start + sgn * k
        return start

    best = None
    for tilt_deg in range(0, 32, 2):
        A, e1, e2 = frame(math.radians(tilt_deg))
        park = first_on_glass(A, e1, e2, 180.0 - spec["park_deg"], -1)
        end = first_on_glass(A, e1, e2, 180.0 - spec["park_deg"] - spec["sweep_deg"], +1)
        H = np.array([surface(A, e1, e2, a)[0] for a in np.linspace(park, end, 25)])
        env = H.max(0)
        hover = float((env[None, :] - H).mean())
        if best is None or hover < best[0]:
            best = (hover, tilt_deg, A, e1, e2, park, end, env, float((env[None, :] - H).max()))
    hover, tilt_deg, A, e1, e2, park, end, env, hover_max = best
    env = smooth(env[:, None], False, 3)[:, 0] + spec["clear"]
    d = e1 * math.cos(math.radians(park)) + e2 * math.sin(math.radians(park))
    t = np.cross(A, d)                                                    # across the blade
    at = lambda r, hgt, s=0.0: pivot + d * r + A * hgt + t * s
    V_, F_ = [], []

    def add(geo):
        v, f = geo
        k = len(V_)
        V_.extend(v)
        F_.extend(tuple(i + k for i in ff) for ff in f)

    # the rubber: a thin wedge from the carrier down to the glass
    lip, carrier_h = 0.012, 0.009
    path = [(at(r, e), t, A) for r, e in zip(rs, env)]
    add(_sweep(path, [(0.004, lip)] * len(rs)))
    # the carrier: a slim spine over the rubber, tapering to its ends
    taper = [0.6 + 0.4 * math.sin(math.pi * i / (len(rs) - 1)) for i in range(len(rs))]
    add(_sweep([(at(r, e + lip), t, A) for r, e in zip(rs, env)], [(0.015 * k, carrier_h * k) for k in taper]))
    # the bridge that carries the blade at its middle
    mid = len(rs) // 2
    r_mid, h_mid = rs[mid], env[mid] + lip + carrier_h
    add(_sweep([(at(r_mid + s, h_mid - 0.002), t, A) for s in (-0.035, 0.035)], [(0.022, 0.014)] * 2))
    # the arm: from the pivot's head out to the bridge, a flat tapering bar lifted clear of the blade
    head_h = max(float(env[0]) + lip + 0.022, h_mid + 0.008, 0.03)
    arm_r = np.linspace(0.0, r_mid, 12)
    blade_top = np.interp(arm_r, rs, env + lip + carrier_h, left=0.0)
    arm_h = np.maximum(np.linspace(head_h, h_mid + 0.010, 12), blade_top + 0.006)
    add(_sweep([(at(r, hh), t, A) for r, hh in zip(arm_r, arm_h)],
               [(w_, h_) for w_, h_ in zip(np.linspace(0.032, 0.016, 12), np.linspace(0.011, 0.007, 12))]))
    o = v1.mesh_from("wiper_arm_blade", V_, F_, pal["black"])
    # the pivot: a spindle boss on the scuttle with a nut on the arm's head
    parts = [o]
    for prof, mat in (([(0.0, 0.0), (0.0, 0.021), (head_h - 0.004, 0.017), (head_h + 0.011, 0.015), (head_h + 0.011, 0.0)], "black"),
                      ([(head_h + 0.011, 0.0), (head_h + 0.011, 0.008), (head_h + 0.016, 0.008), (head_h + 0.017, 0.0)], "nut")):
        b = v1.revolve("wiper_pivot", prof, 20, pal[mat])
        b.location = Vector(pivot - A * 0.004)
        b.rotation_euler = Vector((1, 0, 0)).rotation_difference(Vector(A)).to_euler()
        parts.append(b)
    for p in parts:
        v1.shade_smooth(p, 40)
        tag(p, IDS["WIPER"])
    STATE["wiper"] = dict(pivot=pivot, axis=A, park_deg=float(park), end_deg=float(end), tilt_deg=tilt_deg,
                          blade=[round(float(r_in), 3), round(float(r_out), 3)], hover_mean=round(hover, 4),
                          hover_max=round(hover_max, 4), screen=dict(width=round(width, 3), height=round(height, 3)))
    return parts


# ---------------------------------------------------------------------------------------------------------------
# Step 1: on the painted shell
# ---------------------------------------------------------------------------------------------------------------
def after_cockpit(v1, shell, pal, cabin):
    """Cuts the shut lines into `shell` (in place), marks the panels and what rides on them, and returns `cabin` with
    the panels' liners and the wiper added (build_car joins them into BODY)"""
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith(("wiper", "fuel_filler"))]:
        o.data.clear_geometry()   # an older wiper; the filler's coupling, which the flap covers (build_car holds the object)
    others = [o for o in bpy.context.scene.objects if o.type == "MESH" and o is not shell and o not in cabin]
    # the wiper first: the bonnet's rear edge goes round its pivot
    wiper = build_wiper(v1, [shell] + [o for o in others if any(_is_glass(m) for m in o.data.materials)], pal) or []
    bvh = _bvh(shell)
    lines = []
    pivot_y = float(STATE["wiper"]["pivot"][1]) if "wiper" in STATE else None
    sources = [shell] + [o for o in others if any(_is_glass(m) for m in o.data.materials)]
    SV, ST, SG = soup(sources)
    P, N, rear = bonnet_loop(bvh, BVHTree.FromPolygons([tuple(v) for v in SV], ST), SG, pivot_y)
    lines.append(dict(name="bonnet", P=P, N=N, closed=True, panel=IDS["BONNET"],
                      seeds=[cast(bvh, "z", 0.0, -1.5)[0], cast(bvh, "z", 0.2, -1.7)[0]]))
    bonnet_xy = P[:, :2].copy()
    door_yz = np.zeros((3, 2))
    try:
        P, N = door_loop(shell, pal, bvh)
    except (ValueError, IndexError) as err:   # no side glass in the shell to take the door's top from
        print("[lc-gt3 panels] WARNING: no door lines:", err)
        P = None
    if P is not None:
        door_yz = P[:, 1:].copy()
        seeds = [cast(bvh, "x", 0.1, 0.55)[0], cast(bvh, "x", 0.3, 0.95)[0]]
        lines.append(dict(name="door_l", P=P, N=N, closed=True, panel=IDS["DOOR_L"], seeds=seeds))
        Pm, Nm = mirror_line(bvh, P, True)
        lines.append(dict(name="door_r", P=Pm, N=Nm, closed=True, panel=IDS["DOOR_R"], seeds=[s * np.array([-1, 1, 1]) for s in seeds]))
    # the fuel filler's flap on the right rear quarter, where lc_gt3_v2.P["filler"] puts the coupling: the flap covers it
    import lc_gt3_v2 as V2
    f = V2.P["filler"]
    centre, nrm, _i = cast(bvh, "-x", f["y"], f["z"])
    ring = [None]
    if centre is not None:   # a round flap lying on the quarter: a circle in the body's tangent plane there
        e1 = _unit(np.cross(nrm, (0.0, 0.0, 1.0)))
        e2 = np.cross(nrm, e1)
        ring = [centre + (e1 * math.cos(a) + e2 * math.sin(a)) * FILLER_FLAP["radius"] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    if all(p is not None for p in ring):
        P, N = surface_line(bvh, ring, True, step=0.004)
        lines.append(dict(name="filler_flap", P=P, N=N, closed=True))
    # the seams a GT3's front end has: bumper to wing (from the headlight's outer end back to the arch) and wing to
    # sill (from under the wing's slot down to the gill behind the front wheel)
    hl = None
    for o in others:   # the headlight's lens (a part of lc_gt3_face's): the seam runs on from its outer tip, as in the concept
        if pal["lamp_lens"].name in [m.name for m in o.data.materials if m] and o.data.vertices:
            LV = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
            LV = LV[LV[:, 0] > 0]
            if len(LV) and LV[:, 1].max() < -1.5:
                hl = dict(y=float(LV[:, 1].max()), z=float(LV[:, 2].max()))
    slot = SEAMS["wing_slot"]
    for side, view in ((1, "x"), (-1, "-x")):
        tagname = "l" if side > 0 else "r"
        if hl:
            s = arch_seam(bvh, shell, pal, (hl["y"] + 0.004, hl["z"] - 0.003), SEAMS["bumper_dir"], view=view)
            if s is not None:
                lines.append(dict(name=f"bumper_seam_{tagname}", P=s[0], N=s[1], closed=False))
        if slot:
            s = arch_seam(bvh, shell, pal, slot, SEAMS["wing_dir"], view=view)
            if s is not None:
                lines.append(dict(name=f"wing_seam_{tagname}", P=s[0], N=s[1], closed=False))
    shell_out, report = cut_gaps(v1, shell, pal, lines)
    assert shell_out is shell or shell_out.name == shell.name
    v1.shade_smooth(shell_out, 50)
    STATE["lines"] = {L["name"]: L["P"] for L in lines}
    extra = list(wiper)
    for name in ("BONNET", "DOOR_L", "DOOR_R"):
        o = liner(v1, shell_out, pal, IDS[name], f"{name.lower()}_liner")
        tag(o, IDS[name])
        extra.append(o)
    # what the open bonnet shows: a close-out panel under it
    extra.append(liner(v1, shell_out, pal, IDS["BONNET"], "bonnet_closeout", offset=0.05, flip=False))
    report["riders"] = tag_parts(others, bonnet_xy, door_yz)
    report["wiper"] = {k: (v if not isinstance(v, np.ndarray) else [round(float(x), 4) for x in v]) for k, v in STATE.get("wiper", {}).items()}
    STATE["report"] = report
    print("[lc-gt3 panels]", report)
    return list(cabin) + extra


# ---------------------------------------------------------------------------------------------------------------
# Step 2: the nodes
# ---------------------------------------------------------------------------------------------------------------
def _hinges(body):
    """Each node's origin and axis (Blender frame) off its marked faces"""
    me = body.data
    n = len(me.polygons)
    val = np.zeros(n, np.int32)
    me.attributes[ATTR].data.foreach_get("value", val)
    C = np.zeros((n, 3))
    me.polygons.foreach_get("center", C.ravel())
    out = {}
    b = C[val == IDS["BONNET"]]
    if len(b):
        # hinged at the windscreen end: across the car through its rear corners
        rear = b[b[:, 1] > b[:, 1].max() - 0.03]
        out["BONNET"] = dict(origin=(0.0, float(rear[:, 1].mean()), float(rear[:, 2].mean())), axis=(1.0, 0.0, 0.0), deg=-OPEN["bonnet_deg"])
    for name, sgn in (("DOOR_L", 1), ("DOOR_R", -1)):
        d = C[val == IDS[name]]
        if len(d):
            # hinged at its front edge: upright through the foremost point of the skin
            front = d[d[:, 1] < d[:, 1].min() + 0.02]
            x = front[:, 0].max() if sgn > 0 else front[:, 0].min()
            out[name] = dict(origin=(float(x), float(d[:, 1].min()), float(front[:, 2].mean())), axis=(0.0, 0.0, 1.0), deg=-sgn * OPEN["door_deg"])
    if "wiper" in STATE and (val == IDS["WIPER"]).any():
        w = STATE["wiper"]
        out["WIPER"] = dict(origin=tuple(float(v) for v in w["pivot"]), axis=tuple(float(v) for v in w["axis"]),
                            deg=float(w["end_deg"] - w["park_deg"]))
    return out


def split_panels(v1, car, body):
    """Takes the marked faces out of BODY as BONNET, DOOR_L, DOOR_R and WIPER: children of BODY, their origins on
    their axes. Returns {name: object}"""
    if ATTR not in body.data.attributes:
        return {}
    hinges = _hinges(body)
    nodes = {}
    for name, h in hinges.items():
        me = body.data.copy()
        me.name = name
        bm = bmesh.new()
        bm.from_mesh(me)
        layer = bm.faces.layers.int.get(ATTR)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[layer] != IDS[name]], context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bmesh.ops.translate(bm, verts=bm.verts, vec=-Vector(h["origin"]))
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        o.parent = body
        o.location = Vector(h["origin"])
        nodes[name] = o
    bm = bmesh.new()
    bm.from_mesh(body.data)
    layer = bm.faces.layers.int.get(ATTR)
    taken = set(IDS[n] for n in nodes)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[layer] in taken], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(body.data)
    bm.free()
    for o in [body] + list(nodes.values()):
        a = o.data.attributes.get(ATTR)
        if a is not None:
            o.data.attributes.remove(a)
    v1.purge_unused_materials([body] + list(nodes.values()))
    STATE["hinges"] = hinges
    STATE["nodes"] = {n: v1.tri_count([o]) for n, o in nodes.items()}
    return nodes


# ---------------------------------------------------------------------------------------------------------------
# Step 3: CAR.extras.extFx
# ---------------------------------------------------------------------------------------------------------------
def _gltf(v, digits=5):
    return [round(float(v[0]), digits), round(float(v[2]), digits), round(float(-v[1]), digits)]


def ext_fx(nodes, glass_nodes=()):
    """The game's extension effects for these nodes (CarExtFx, version 1): each a procedural rotation of its node about
    its own origin. The wiper follows the rain wiper's phase (kind "wiper": out over the first half of a stroke, back
    over the second); the doors open on extra switch A (the game's "open_door" signal) and the bonnet on B"""
    h = STATE.get("hinges", {})
    anims, switches = [], []

    def anim(node, ident, kind, source, duration):
        if node in nodes and node in h:
            anims.append(dict(id=ident, kind=kind, source=source, durationS=duration,
                              procedural=dict(node=node, axis=_gltf(h[node]["axis"]), angleDeg=round(h[node]["deg"], 2))))
            return True
        return False

    anim("WIPER", "wiper", "wiper", "always", 0.6)
    doors = [anim("DOOR_L", "door_left", "door", "open_door", OPEN["door_s"]), anim("DOOR_R", "door_right", "door", "open_door", OPEN["door_s"])]
    if any(doors):
        switches.append(dict(slot="a", name="Doors", defaultOn=False))
    if anim("BONNET", "bonnet", "hood", "extra_b", OPEN["bonnet_s"]):
        switches.append(dict(slot="b", name="Bonnet", defaultOn=False))
    fx = dict(version=1, animations=anims, extraSwitches=switches)
    if "WIPER" in nodes:
        fx["windscreen"] = dict(glassNodes=list(glass_nodes), glassMaterials=[], wiperNodes=["WIPER"], bladeCount=1, has3dWiperClip=False)
    return fx
