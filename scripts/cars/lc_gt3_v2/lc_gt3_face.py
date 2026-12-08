"""LC-GT3 face: concept 03's front view (docs/cars/lc-gt3/concepts/03-front.png) built on the shell. Each feature's
outline is traced on the image (face_loops.json), cast onto the shell along the matched camera's rays, and cut in or
built on:
  - slim LED slit headlights at the nose corners: the body's edge rolled into a deep near-black housing behind a
    clear lens that follows the body, and two LED bars on plinths high in the slit, as the concept has them
  - the grille slot: a teal lip and funnel round a mesh at its throat
  - the lower intake: a deep opening with carbon walls, a mesh at the back and vertical carbon strakes
  - two slanted bonnet vents (rolled lip, carbon liner, louvres) and two oval bonnet pins
  - a vertical slot on each front wing behind the wheel, and a carbon gill vent low behind it, both lipped and louvred
  - the windscreen wiper
One-side features are traced on the near (+x) side and mirrored; the slot and the intake span the nose and are made
symmetric. Runs inside Blender with the v1 script as `v1` and the knife module as `K`."""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
def J(name): return json.load(open(os.path.join(HERE, name)))

# Depths are below the surface. A lip or wall profile is (offset, height) pairs: the outline grown by `offset` (shrunk
# if negative) and stood `height` off the surface (sunk if negative).
FACE = dict(slot_depth=0.05, intake_depth=0.16, intake_floor=0.08, lamp_depth=0.042, vent_depth=0.045, slot_side_depth=0.03,
            gill_depth=0.038,
            # the headlight's edge: the first lamp_paint rings are the body's own edge rolled in (no black gasket
            # round the slit: the concept's white runs straight to the dark), the rest the housing's mouth
            lamp_lip=[(0.004, -0.0008), (0.0018, 0.0005), (0.0, -0.0012), (-0.002, -0.004), (-0.003, -0.007)],
            lamp_paint=3, lamp_wall=[(-0.004, -0.013), (-0.0075, -0.015), (-0.009, -0.042)],
            # LED bars: their centre line led_at of the way from the slit's top edge to its bottom one
            lens_sink=0.002, led_half=0.0042, led_front=0.007, led_thick=0.007, led_plinth=0.003, led_at=0.34,
            slot_lip=[(0.0045, -0.001), (0.003, 0.0012), (0.0008, 0.0018), (-0.0015, 0.0008)],
            slot_wall=[(-0.003, -0.003), (-0.013, -0.040)], slot_wall_lift=0.82,
            vent_lip=[(0.005, -0.0006), (0.003, 0.0012), (0.0005, 0.0012), (-0.0015, -0.0003)],
            vent_wall=[(-0.003, -0.006), (-0.004, -0.045)],
            vent_fin_pitch=0.05, vent_fin_depth=0.03, vent_fin_tilt=40.0, vent_fin_sink=0.014, fin_thick=0.003,
            wing_slot_width=0.03, wing_slot_fins=4,
            wing_lip=[(0.005, -0.001), (0.003, 0.0015), (0.0005, 0.002), (-0.0015, 0.0008)],
            wing_wall=[(-0.002, -0.003), (-0.003, -0.03)],
            gill_fins=4, gill_fin_min=0.07, gill_lean=24.0, gill_fin_tilt=32.0, gill_fin_thick=0.005,
            gill_lip=[(0.008, -0.001), (0.005, 0.0025), (0.0015, 0.0035), (-0.002, 0.002)],
            gill_wall=[(-0.003, -0.004), (-0.005, -0.038)],
            pin=dict(width=0.048, thick=0.004, lift=0.0015, y=-2.06, length=0.12))


def bvh_of(obj):
    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())


def resample(P, n, closed=True):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(P.shape[1])], 1)


def smooth(P, sigma=1.2, closed=True):
    P = np.asarray(P, float); r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    n = len(P)
    idx = (np.arange(n)[:, None] + np.arange(-r, r + 1)[None, :])
    idx = idx % n if closed else np.clip(idx, 0, n - 1)
    return (P[idx] * k[None, :, None]).sum(1)


def cast(cam, K, bvh, px):
    """3D points where the camera's rays through the pixels meet the shell (None where they miss)"""
    eye = cam.matrix_world.translation.copy(); out = []
    for u, v in px:
        loc, nor, _i, _d = bvh.ray_cast(eye, K.ray_dir(cam, u, v), 30.0)
        out.append((np.array(loc), np.array(nor)) if loc is not None else (None, None))
    return out


def cast_loop(cam, K, bvh, loop, n=64):
    hits = cast(cam, K, bvh, resample(loop, n))
    P = np.array([h for h, _n in hits if h is not None]); N = np.array([nn for h, nn in hits if h is not None])
    return P, N


def mesh(name, verts, faces, mats, face_mats=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(f) for f in faces])
    for m in mats:
        me.materials.append(m)
    if face_mats is not None:
        for p, mi in zip(me.polygons, face_mats):
            p.material_index = mi
    me.validate()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def triangulated(o, recalc=True):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4], quad_method="BEAUTY", ngon_method="EAR_CLIP")
    if recalc:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data); bm.free()
    return o


def pocket_cutter(P, d, depth, out, wall, floor, name="pocket_cutter"):
    """A closed prism: the loop P (on the surface) swept along d from `out` outside to `depth` inside; walls take
    `wall`, the floor `floor`"""
    n = len(P); d = np.asarray(d, float) / np.linalg.norm(d)
    verts = list(P + d * out) + list(P - d * depth)
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    mats = [0] * n + [0, 1]
    return triangulated(mesh(name, verts, faces, [wall, floor], mats))


def ngon(P, material, name):
    return triangulated(mesh(name, P, [tuple(range(len(P)))], [material]), recalc=False)


def mirror_pts(P):
    return (np.asarray(P) * np.array([-1.0, 1.0, 1.0]))[::-1]


def slit_centre(P, n=40):
    """The centre line of a long thin loop: its two edges between the ends of its long axis, averaged"""
    c = P.mean(0); _u, _s, vt = np.linalg.svd(P - c); ax = vt[0]
    t = (P - c) @ ax
    i0, i1 = int(np.argmin(t)), int(np.argmax(t))
    m = len(P)
    a = [P[(i0 + k) % m] for k in range((i1 - i0) % m + 1)]
    b = [P[(i0 - k) % m] for k in range((i0 - i1) % m + 1)]
    ts = np.linspace(t.min(), t.max(), n)
    def along(chain):
        chain = np.array(chain); tc = (chain - c) @ ax; o = np.argsort(tc)
        return np.stack([np.interp(ts, tc[o], chain[o][:, k]) for k in range(3)], 1)
    return 0.5 * (along(a) + along(b)), ax


def symmetric_xz(P, n=96):
    """A closed outline in the front view (x, z), symmetric about x = 0: its polar radius about the centre averaged
    with its mirror image (the loop must be star-shaped about its centre)"""
    xz = P[:, [0, 2]]; c = np.array([0.0, xz[:, 1].mean()])
    ang = np.arctan2(xz[:, 1] - c[1], xz[:, 0] - c[0]); r = np.linalg.norm(xz - c, axis=1)
    A = np.r_[ang, np.pi - ang]; R = np.r_[r, r]; A = (A + np.pi) % (2 * np.pi) - np.pi
    o = np.argsort(A); A, R = A[o], R[o]
    t = np.linspace(-np.pi, np.pi, n, endpoint=False)
    Rw = np.interp(t, np.r_[A - 2 * np.pi, A, A + 2 * np.pi], np.r_[R, R, R])
    Rw = smooth(Rw[:, None], 1.0)[:, 0]
    return np.c_[c[0] + Rw * np.cos(t), c[1] + Rw * np.sin(t)]


def symmetric_xz_rows(P, n=28, near_only=False):
    """For wide loops: the upper and lower edges as functions of x. The concept draws some features a little off
    the centre line, so the loop is centred on its own middle and each edge averaged with its mirror image; with
    near_only the near (+x) half alone is mirrored (where the far end is hidden round the corner)"""
    xz = P[:, [0, 2]].copy(); m = len(xz)
    i0, i1 = int(np.argmin(xz[:, 0])), int(np.argmax(xz[:, 0]))
    ia = [(i0 + k) % m for k in range((i1 - i0) % m + 1)]; ib = [(i0 - k) % m for k in range((i0 - i1) % m + 1)]
    up, lo = (ia, ib) if xz[ia, 1].mean() > xz[ib, 1].mean() else (ib, ia)
    if near_only:
        half = xz[i1, 0]
    else:
        xz[:, 0] -= 0.5 * (xz[i0, 0] + xz[i1, 0]); half = xz[i1, 0]
    xs = np.linspace(0, half, n)
    def edge(ch):
        q = xz[ch]; q = q[np.argsort(q[:, 0])]
        a = np.interp(xs, q[:, 0], q[:, 1])
        return a if near_only else 0.5 * (a + np.interp(-xs, q[:, 0], q[:, 1]))
    top, bot = edge(up), edge(lo)
    loop = [(xs[i], top[i]) for i in range(n)] + [(xs[i], bot[i]) for i in range(n - 2, -1, -1)] + \
           [(-xs[i], bot[i]) for i in range(1, n)] + [(-xs[i], top[i]) for i in range(n - 2, 0, -1)]
    return np.array(loop), top, bot, xs


def surface_y(probe, xz, front=True):
    out = []
    for u, v in xz:
        loc, _n = probe.surface("y", float(u), float(v), from_hi=not front)
        out.append(loc[1] if loc is not None else np.nan)
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------------
# Trim: the lips, liners, lenses and blades that finish each opening. All of it is built on the shell as it stands
# (probed), so it follows the surface.
# ---------------------------------------------------------------------------------------------------------------
class Geo:
    """Collects pieces of one feature (each with a material slot) and emits them as one object, or its mirror image"""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def add(self, verts, faces, slot, want=None):
        """`want`: a direction the faces should look along on average (a vector, or one per face from a function of
        the faces' centres); the piece is turned over if it looks the other way"""
        V = np.asarray(verts, float); faces = [tuple(f) for f in faces]
        if want is not None and faces:
            A, B, C = (V[[f[k] for f in faces]] for k in (0, 1, 2))
            nrm = np.cross(B - A, C - A); cen = np.array([V[list(f)].mean(0) for f in faces])
            w = want(cen) if callable(want) else np.asarray(want, float)[None, :]
            if float((nrm * w).sum()) < 0:
                faces = [f[::-1] for f in faces]
        k = len(self.v)
        self.v += [tuple(p) for p in V]; self.f += [tuple(i + k for i in f) for f in faces]; self.m += [slot] * len(faces)

    def emit(self, name, mats, mirror=False, solid=False):
        if not self.f:
            return None
        V = np.array(self.v); F = self.f
        if mirror:
            V = V * np.array([-1.0, 1.0, 1.0]); F = [f[::-1] for f in F]
        return triangulated(mesh(name, V, F, mats, self.m), recalc=solid)


def strip(rings, closed=True):
    """Quads between successive rings of equal length"""
    n = len(rings[0]); verts = [p for r in rings for p in r]; faces = []
    for k in range(len(rings) - 1):
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    return verts, faces


def view_rings(v1, probe, poly, axis, out, profile, inner_shift=None):
    """Rings round an opening whose outline `poly` is drawn in the view along `axis` on a surface facing `out` (+1 or
    -1) along it: one ring per (offset, height) of `profile`, the outline grown by `offset` and stood `height` off the
    surface (the surface under the outline's own point where the ring is inside it). Also the surface's depth at each
    outline point"""
    poly = np.asarray(poly, float); k = "xyz".index(axis)
    def depth(u, v):
        loc, _n = probe.surface(axis, float(u), float(v), from_hi=out > 0)
        return None if loc is None else float(loc[k])
    base = [depth(u, v) for u, v in poly]
    good = [b for b in base if b is not None]
    fill = (max(good) if out > 0 else min(good)) if good else 0.0
    base = np.array([fill if b is None else b for b in base])
    rings = []
    for off, h in profile:
        q = v1.offset_poly(poly, off) if off else poly
        if inner_shift is not None and off < 0:   # rings inside the outline slide this way, by their own inset
            q = np.asarray(q, float) + np.asarray(inner_shift, float)[None, :] * (-off)
        ring = []
        for i, (u, v) in enumerate(q):
            w = base[i]
            if off > 0:
                ww = depth(u, v)
                if ww is not None and abs(ww - w) < 0.03:
                    w = ww
            ring.append(v1.to3d(axis, float(u), float(v), w + out * h))
        rings.append(ring)
    return rings, base


def pocket_trim(v1, probe, poly, axis, out, lip, wall, geo, slots=(0, 1, 2), floor=True, wall_shift=None):
    """Finish an opening: a rounded lip over its cut edge (profile `lip`), a liner down its walls (profile `wall`,
    heights negative) and a floor on the liner's last ring, all following the surface. `slots`: the material slots of
    the lip, the liner and the floor. Returns the liner's last ring"""
    axis_v = np.array(v1.to3d(axis, 0.0, 0.0, 1.0)) * out
    c2 = np.asarray(poly, float).mean(0)
    rings, base = view_rings(v1, probe, poly, axis, out, list(lip), None)
    if wall_shift is None:
        rings += view_rings(v1, probe, poly, axis, out, list(wall))[0]
    else:   # the liner leans: its rings slide across the opening as they go in (a ramp on one side, a straight wall opposite)
        rings += view_rings(v1, probe, poly, axis, out, list(wall), wall_shift)[0]
    centre = np.array(v1.to3d(axis, c2[0], c2[1], float(np.mean(base))))
    nl = len(lip)
    geo.add(*strip(rings[:nl]), slots[0], want=axis_v)
    geo.add(*strip(rings[nl - 1:]), slots[1], want=lambda cen: centre[None, :] - cen)
    if floor:
        geo.add(rings[-1], [tuple(range(len(rings[-1])))], slots[2], want=axis_v)
    return np.array(rings[-1]), base


def clip_line(v1, poly, o, e, span=1.0, n=400):
    """The longest piece of the line o + t e (|t| < span) inside the outline; None if it misses"""
    ts = np.linspace(-span, span, n); pts = np.asarray(o, float)[None, :] + ts[:, None] * np.asarray(e, float)[None, :]
    inside = v1.point_in_poly(pts, np.asarray(poly, float))
    best, i = None, 0
    while i < n:
        if inside[i]:
            j = i
            while j + 1 < n and inside[j + 1]:
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
            i = j + 1
        else:
            i += 1
    if best is None or best[1] - best[0] < 2:
        return None
    return pts[best[0]], pts[best[1]]


def louvre_blade(geo, a, b, across, down, depth, thick, lean, slot, crown=0.0):
    """A louvre blade: its outer edge from a to b, `depth` deep along `down`, `thick` along `across`, its inner edge
    carried `lean` along `across` (the tilt). `crown` rounds the outer edge off into two chamfers"""
    a, b, across, down = (np.asarray(x, float) for x in (a, b, across, down))
    h = 0.5 * thick
    sec = [(-h, crown), (-h * 0.35, 0.0), (h * 0.35, 0.0), (h, crown)] if crown else [(-h, 0.0), (h, 0.0)]
    sec = [(s, t, 0.0) for s, t in sec] + [(h + lean, depth, 0.0), (-h + lean, depth, 0.0)]
    m = len(sec); verts = []
    for p in (a, b):
        verts += [p + across * s + down * t for s, t, _ in sec]
    faces = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)] + [tuple(range(m - 1, -1, -1)), tuple(range(m, 2 * m))]
    geo.add(verts, faces, slot)


def bar(geo, C, across, d, half, front, back, slot, round_ends=False):
    """A rectangular bar along the polyline C: `half` wide each way along `across` (one per point), from `front` to
    `back` below C along -d, with square ends, or (round_ends) ends rounded to a pill"""
    C = np.asarray(C, float); across = np.asarray(across, float); hs = np.full(len(C), float(half))
    if round_ends and len(C) > 2:
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; length = float(s[-1])
        cap = half * (1.0 - np.cos(np.radians([15.0, 40.0, 65.0, 90.0])))
        t = np.r_[cap, s[(s > half * 1.5) & (s < length - half * 1.5)], length - cap[::-1]]
        C = np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1)
        across = np.stack([np.interp(t, s, across[:, k]) for k in range(3)], 1)
        m = np.clip(np.minimum(t, length - t) / half, 0.0, 1.0)
        hs = half * np.sqrt(1.0 - (1.0 - m) ** 2)
    n = len(C); verts = []
    for p, ax, half in zip(C, across, hs):
        verts += [p + ax * half - d * front, p - ax * half - d * front, p - ax * half - d * back, p + ax * half - d * back]
    faces = []
    for i in range(n - 1):
        for k in range(4):
            faces.append((4 * i + k, 4 * i + (k + 1) % 4, 4 * (i + 1) + (k + 1) % 4, 4 * (i + 1) + k))
    faces += [(3, 2, 1, 0), tuple(4 * (n - 1) + k for k in range(4))]
    geo.add(verts, faces, slot)


def slit_rows(P, n=28, even=False):
    """A long thin loop as rows across it: its two edges and its centre line at matching stations, closer together
    towards the ends (so their rounding is kept)"""
    c = P.mean(0); _u, _s, vt = np.linalg.svd(P - c); ax = vt[0]
    t = (P - c) @ ax
    i0, i1 = int(np.argmin(t)), int(np.argmax(t)); m = len(P)
    a = np.array([P[(i0 + k) % m] for k in range((i1 - i0) % m + 1)])
    b = np.array([P[(i0 - k) % m] for k in range((i0 - i1) % m + 1)])
    ts = np.linspace(t.min(), t.max(), n) if even else t.min() + np.ptp(t) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    def along(chain):
        tc = (chain - c) @ ax; o = np.argsort(tc)
        return np.stack([np.interp(ts, tc[o], chain[o][:, k]) for k in range(3)], 1)
    A, B = along(a), along(b)
    return A, 0.5 * (A + B), B


def wedge_outline(xy, tip=0.004, n=14):
    """A clean vent outline from a traced one (top view): a wedge along the trace's long axis, pointed at its front
    (-y) end, widening to its full width three quarters of the way back and closed by a round end"""
    xy = np.asarray(xy, float); c = xy.mean(0); _u, _s, vt = np.linalg.svd(xy - c); ax = vt[0]
    if ax[1] < 0:
        ax = -ax
    nrm = np.array([ax[1], -ax[0]])
    t = (xy - c) @ ax; s = (xy - c) @ nrm
    t0, length = float(t.min()), float(np.ptp(t))
    half = float(np.percentile(np.abs(s[(t > t0 + 0.45 * length) & (t < t0 + 0.9 * length)]), 80))
    def hw(u):
        return max(tip * min(1.0, (1.0 - u) / 0.02), half * (min(1.0, u / 0.72) ** 0.8) if u < 0.72 else half * math.sqrt(max(0.0, 1.0 - ((u - 0.72) / 0.28) ** 2)) ** 0.7)
    us = list(np.linspace(0.0, 0.72, n)) + list(0.72 + 0.28 * np.sin(np.linspace(0, np.pi / 2, 9))[1:])
    up = [c + ax * (t0 + u * length) + nrm * hw(u) for u in us]
    lo = [c + ax * (t0 + u * length) - nrm * hw(u) for u in us[-2:0:-1]]
    pts = np.array(up + lo)
    return pts, c + ax * t0, ax, nrm, length, half


def leaf_outline(xy):
    """A traced vent outline (top view) kept as it is, counter-clockwise, with its long axis: the outline, its front
    (-y) end, the axis, the normal, the length and the half width"""
    xy = np.asarray(xy, float)
    x, y = xy[:, 0], xy[:, 1]
    if float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) < 0:
        xy = xy[::-1]
    c = xy.mean(0); _u, _s, vt = np.linalg.svd(xy - c); ax = vt[0]
    if ax[1] < 0:
        ax = -ax
    nrm = np.array([ax[1], -ax[0]])
    t = (xy - c) @ ax; s = (xy - c) @ nrm
    return xy, c + ax * float(t.min()), ax, nrm, float(np.ptp(t)), 0.5 * float(np.ptp(s))


def stadium(v1, yz, max_width, n=8):
    """A clean slot from a traced one: a stadium along the trace's long axis, no wider than max_width"""
    yz = np.asarray(yz, float); c = 0.5 * (yz.min(0) + yz.max(0)); _u, _s, vt = np.linalg.svd(yz - yz.mean(0)); ax = vt[0]
    if ax[1] < 0:
        ax = -ax
    nrm = np.array([ax[1], -ax[0]])
    length = float(np.ptp((yz - c) @ ax)); r = 0.5 * min(float(np.ptp((yz - c) @ nrm)), max_width)
    h = max(0.5 * length - r, 0.0)
    pts = [c + ax * (h + r * math.sin(a)) + nrm * (r * math.cos(a)) for a in np.linspace(0, np.pi, n)]
    pts += [c - ax * (h + r * math.sin(a)) - nrm * (r * math.cos(a)) for a in np.linspace(0, np.pi, n)]
    return np.array(pts), c, ax, nrm, length, r


def build_face(v1, K, shell, pal, parts, cam, loops=None, f=FACE):
    """Cut and build every feature of the face; returns the shell"""
    L = loops or J("face_loops.json")
    grille = v1.textured_mat("grille_mesh_insert", v1.mesh_texture())
    report = {}

    # where the strakes and pins sit, read off the uncut shell
    bvh = bvh_of(shell)
    strakes = [h for h, _n in cast(cam, K, bvh, L["strakes"]) if h is not None]
    pin_ends = [h for h, _n in cast(cam, K, bvh, L["pin"])]
    pin_mid = cast(cam, K, bvh, [tuple(np.mean(np.array(L["pin"], float), 0))])[0][0]
    dive = [h for h, _n in cast(cam, K, bvh, L["dive_plane"])]

    # -- headlights: a slim slit. The body's edge rolled in, a stepped near-black housing behind a clear lens that
    #    follows the body, and two LED bars on plinths standing off the housing's floor, high in the slit ----------
    probe = v1.Probe(shell)
    P, N = cast_loop(cam, K, bvh, L["headlight"], 144)   # fine enough that the smoothing keeps the outer tip sharp
    d = N.mean(0); d /= np.linalg.norm(d)

    def onto(q):   # the point of the body under q, looking along the lamp's axis
        h, hn = probe.hit(np.asarray(q, float) + d * 0.06, -d, 0.25)
        return (h, hn) if h is not None else (np.asarray(q, float), d)

    P = np.array([onto(q)[0] for q in smooth(P, 1.2)])   # smoothed, then back on the body (it cuts the nose's corner)

    def unit(V):
        return V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-12)

    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    Nn = unit(smooth(np.array([onto(p)[1] for p in P]), 5.0))   # eased over the nose corner's crease
    def outward(nv):
        B = unit(np.cross(T, nv))
        return -B if float(((P - P.mean(0)) * B).sum()) < 0 else B
    Bn, Bd = outward(Nn), outward(d[None, :])
    A40, C40, B40 = slit_rows(P, 40, even=True)
    # how far in a ring may go at each point of the outline: under half the slit's width there
    room = np.array([0.45 * np.linalg.norm(C40 - p, axis=1).min() for p in P])
    lamp = Geo()   # slots: housing, lens, LED, body paint
    rings = []
    for u, v in f["lamp_lip"]:
        if u > 0:
            rings.append(list(smooth(np.array([onto(p + b * u)[0] + nn * v for p, b, nn in zip(P, Bn, Nn)]), 1.0)))
        else:
            rings.append(list(P + Bd * np.maximum(u, -room)[:, None] + d * v))
    k = f["lamp_paint"]
    lamp.add(*strip(rings[:k]), 3, want=d)
    lamp.add(*strip(rings[k - 1:]), 0, want=d)
    walls = [rings[-1]] + [list(P + Bd * np.maximum(u, -room)[:, None] + d * v) for u, v in f["lamp_wall"]]
    centre = P.mean(0) - d * 0.5 * f["lamp_depth"]
    lamp.add(*strip(walls), 0, want=lambda cen: centre[None, :] - cen)
    lamp.add(walls[-1], [tuple(range(len(P)))], 0, want=d)
    Ar, Cr, Br = slit_rows(P, 26)
    mid = lambda X, Y: np.array([onto(q)[0] for q in 0.5 * (X + Y)])
    Cs = np.array([onto(q)[0] for q in Cr])
    Cs[1:-1] = smooth(Cs, 2.0, closed=False)[1:-1]   # the lens is eased over the crease
    lens = [list(R - d * f["lens_sink"]) for R in (Ar, mid(Ar, Cs), Cs, mid(Cs, Br), Br)]
    lamp.add(*strip(lens, closed=False), 1, want=d)
    across = A40 - B40; half40 = 0.5 * np.linalg.norm(across, axis=1)
    across = unit(smooth(across - (across @ d)[:, None] * d[None, :], 1.5, closed=False))
    top, bot = (A40, B40) if A40[:, 2].mean() > B40[:, 2].mean() else (B40, A40)
    C40 = np.array([onto(q)[0] for q in top + f["led_at"] * (bot - top)])
    for t0, t1 in L["led_bars"]:
        i0, i1 = int(t0 * (len(C40) - 1)), int(t1 * (len(C40) - 1)) + 1
        # clear of the top edge's mouth: the bar, its plinth and a margin inside led_at of the slit's width
        half = min(f["led_half"], 2.0 * f["led_at"] * float(half40[i0:i1].min()) - f["led_plinth"] - 0.004)
        bar(lamp, C40[i0:i1], across[i0:i1], d, half, f["led_front"], f["led_front"] + f["led_thick"], 2, round_ends=True)
        bar(lamp, C40[i0:i1], across[i0:i1], d, half + f["led_plinth"], f["led_front"] + f["led_thick"], f["lamp_depth"], 0)
    for side in (1, -1):
        Q = P if side > 0 else mirror_pts(P)
        dd = d if side > 0 else d * np.array([-1.0, 1, 1])
        cutter = pocket_cutter(Q, dd, f["lamp_depth"] + 0.004, 0.08, pal["lamp_housing"], pal["lamp_housing"], "lamp_cutter")
        shell = v1.boolean(shell, cutter)
        parts.append(lamp.emit("headlight", [pal["lamp_housing"], pal["lamp_lens"], pal["light_front"], pal["paint"]],
                               mirror=side < 0))
    report["headlight"] = dict(x=[round(float(P[:, 0].min()), 3), round(float(P[:, 0].max()), 3)],
                               y=[round(float(P[:, 1].min()), 3), round(float(P[:, 1].max()), 3)],
                               z=[round(float(P[:, 2].min()), 3), round(float(P[:, 2].max()), 3)])

    # -- lower intake: deep, carbon walled, mesh at the back, strakes ---------------------------------------------
    probe = v1.Probe(shell); bvh = probe.bvh
    P, _N = cast_loop(cam, K, bvh, L["intake"], 96)
    _loop, top, _bot, xs = symmetric_xz_rows(P, 32, near_only=True)
    zf = f["intake_floor"]
    half = [(x, z) for x, z in zip(xs, top)] + [(xs[-1], zf)]
    xz = np.array([(-x, z) for x, z in half[::-1]] + half[1:-1] + [(xs[-1], zf), (-xs[-1], zf)])
    xz = np.array([p for i, p in enumerate(xz) if i == 0 or np.linalg.norm(p - xz[i - 1]) > 1e-4])
    xz = v1.rounded_poly([tuple(p) for p in xz[::2]], 0.025)
    ys = surface_y(probe, xz)
    y_front = np.nanmin(ys) if np.isfinite(ys).any() else v1.NOSE_Y
    back_i = np.nanmax(ys) + f["intake_depth"]
    shell = v1.recess(shell, xz, "y", y_front - 0.4, back_i, pal["carbon"])
    parts.append(v1.flat_panel(v1.offset_poly(xz, -0.002), "y", back_i - 0.006, grille, "intake_mesh", uv_scale=0.05))
    probe = v1.Probe(shell)
    zl, zh = float(xz[:, 1].min()), float(xz[:, 1].max())
    # the strakes are built with the splitter (lc_gt3_front_aero.py)
    report["intake"] = dict(x=round(float(np.abs(xz[:, 0]).max()), 3), z=[round(zl, 3), round(zh, 3)], back=round(float(back_i), 3),
                            strakes=[round(abs(float(s[0])), 3) for s in strakes])

    # -- grille slot: a slim body-colour lip round its edge and a teal liner in to a mesh at its throat. The liner
    #    ramps up from the slot's lower edge and goes nearly straight in under its upper one, so from the concept's
    #    eye height the teal shows along the bottom and round the far end, as it does there -------------------------
    probe = v1.Probe(shell); bvh = probe.bvh
    P, _N = cast_loop(cam, K, bvh, L["slot"], 72)
    xz = v1.rounded_poly([tuple(p) for p in symmetric_xz_rows(P, 28)[0][::2]], 0.025)
    ys = surface_y(probe, xz)
    back = np.nanmax(ys) + f["slot_depth"]
    trim = Geo()
    throat, _base = pocket_trim(v1, probe, xz, "y", -1, f["slot_lip"], f["slot_wall"], trim, slots=(1, 0, 0), floor=False,
                                wall_shift=(0.0, f["slot_wall_lift"]))
    shell = v1.recess(shell, xz, "y", np.nanmin(ys) - 0.4, back, pal["accent"])
    parts.append(trim.emit("grille_slot_bezel", [pal["accent"], pal["paint"]]))
    parts.append(v1.flat_panel(v1.offset_poly(xz, -0.002), "y", back - 0.006, grille, "grille_slot", uv_scale=0.05))
    report["slot"] = dict(x=round(float(np.abs(xz[:, 0]).max()), 3), z=[round(float(xz[:, 1].min()), 3), round(float(xz[:, 1].max()), 3)],
                          y=[round(float(np.nanmin(ys)), 3), round(float(back), 3)],
                          throat_z=[round(float(throat[:, 2].min()), 3), round(float(throat[:, 2].max()), 3)])

    # -- bonnet vents: slanted wedges sunk into the bonnet. A rolled body-colour lip, carbon walls and a dark floor
    #    that follow the bonnet, and carbon louvres across them leaning back (the outline is the concept's own leaf:
    #    widest near its front, drawn out to a point at the back) ------------------------------------------
    probe = v1.Probe(shell); bvh = probe.bvh
    P, _N = cast_loop(cam, K, bvh, L["vent"], 48)
    xy, tip, ax, nrm, length, half = leaf_outline(smooth(P[:, :2], 0.8))
    trim, slats = Geo(), Geo()
    _floor, zs = pocket_trim(v1, probe, xy, "z", +1, f["vent_lip"], f["vent_wall"], trim)
    inner = v1.offset_poly(xy, -0.006)
    nf = max(3, int(round(length / f["vent_fin_pitch"])))
    fd = f["vent_fin_depth"]; ax3 = np.array([ax[0], ax[1], 0.0])
    for k in range(nf):
        seg = clip_line(v1, inner, tip + ax * ((k + 0.6) / nf * length), nrm, 0.3)
        if seg is None or np.linalg.norm(seg[1] - seg[0]) < 0.015:
            continue
        ends = []
        for q in seg:
            loc, _hn = probe.surface("z", float(q[0]), float(q[1]))
            ends.append(np.array([q[0], q[1], (loc[2] if loc is not None else float(np.mean(zs))) - f["vent_fin_sink"]]))
        louvre_blade(slats, ends[0], ends[1], ax3, (0.0, 0.0, -1.0), fd, f["fin_thick"], -fd * math.tan(math.radians(f["vent_fin_tilt"])), 0, crown=0.001)
    for side in (1, -1):
        pp = np.array([(side * x, y) for x, y in xy])
        if side < 0:
            pp = pp[::-1]
        shell = v1.recess(shell, pp, "z", float(zs.min()) - f["vent_depth"] - 0.01, 2.0, pal["black"])
        parts.append(trim.emit("bonnet_vent_trim", [pal["paint"], pal["black"], pal["black"]], mirror=side < 0))
        parts.append(slats.emit("bonnet_vent_louvre", [pal["carbon"]], mirror=side < 0, solid=True))
    report["vent"] = dict(x=[round(float(xy[:, 0].min()), 3), round(float(xy[:, 0].max()), 3)],
                          y=[round(float(xy[:, 1].min()), 3), round(float(xy[:, 1].max()), 3)],
                          length=round(length, 3), width=round(2 * half, 3), louvres=len(slats.f) // 8)

    # -- front-wing slot (a slim stadium, black lipped, small louvres) and gill vent (a carbon lip, liner and floor,
    #    carbon louvres leaning with its rear edge), on both sides ---------------------------------------------------
    for key in ():   # (the wing's slot and gill are lc_gt3_sides' now: build_wing_cutaway)
        probe = v1.Probe(shell); bvh = probe.bvh
        P, _N = cast_loop(cam, K, bvh, L[key], 40)
        if len(P) < 8:
            report[key] = "missed"; continue
        yz = smooth(P[:, 1:], 1.0)
        trim, slats = Geo(), Geo()
        down = (-1.0, 0.0, 0.0)
        def x_at(q, fallback):
            loc, _hn = probe.surface("x", float(q[0]), float(q[1]))
            return loc[0] if loc is not None else fallback
        if key == "wing_slot":
            depth = f["slot_side_depth"]
            yz, c, sax, snrm, slen, r = stadium(v1, yz, f["wing_slot_width"])
            _floor, xs = pocket_trim(v1, probe, yz, "x", +1, f["wing_lip"], f["wing_wall"], trim)
            inner = v1.offset_poly(yz, -0.003); fd = depth - 0.012; n = f["wing_slot_fins"]
            for k in range(n):
                seg = clip_line(v1, inner, c + sax * ((k + 0.5) / n - 0.5) * (slen - r), snrm, 0.2)
                if seg is None:
                    continue
                ends = [np.array([x_at(q, float(xs.mean())) - 0.005, q[0], q[1]]) for q in seg]
                louvre_blade(slats, ends[0], ends[1], (0.0, sax[0], sax[1]), down, fd, f["fin_thick"], -fd * math.tan(math.radians(30.0)), 0)
            mats = [pal["black"], pal["black"], pal["black"]]
        else:
            depth = f["gill_depth"]
            yz = v1.rounded_poly([tuple(p) for p in yz[::2]], 0.02)
            _floor, xs = pocket_trim(v1, probe, yz, "x", +1, f["gill_lip"], f["gill_wall"], trim)
            inner = v1.offset_poly(yz, -0.006); fd = depth - 0.010; n = f["gill_fins"]
            a = math.radians(f["gill_lean"]); e = np.array([-math.sin(a), math.cos(a)]); en = np.array([math.cos(a), math.sin(a)])
            y0, y1 = float(yz[:, 0].min()), float(yz[:, 0].max()); zm = 0.5 * float(yz[:, 1].min() + yz[:, 1].max())
            for k in range(n):
                seg = clip_line(v1, inner, (y0 + (k + 0.5) / n * (y1 - y0), zm), e, 0.5)
                if seg is None or np.linalg.norm(seg[1] - seg[0]) < f["gill_fin_min"]:
                    continue
                ends = [np.array([x_at(q, float(xs.mean())) - 0.004, q[0], q[1]]) for q in seg]
                louvre_blade(slats, ends[0], ends[1], (0.0, en[0], en[1]), down, fd, f["gill_fin_thick"],
                      -fd * math.tan(math.radians(f["gill_fin_tilt"])), 0, crown=0.0015)
            mats = [pal["carbon"], pal["carbon"], pal["carbon"]]
        xin = float(xs.min()) - depth - 0.006
        shell = v1.recess(shell, yz, "x", xin, 2.0, mats[1])
        shell = v1.recess(shell, yz, "x", -2.0, -xin, mats[1])
        for side in (1, -1):
            parts.append(trim.emit(key + "_trim", mats, mirror=side < 0))
            o = slats.emit(key + "_louvre", [pal["carbon"]], mirror=side < 0, solid=True)
            if o is not None:
                parts.append(o)
        report[key] = dict(y=[round(float(yz[:, 0].min()), 3), round(float(yz[:, 0].max()), 3)],
                           z=[round(float(yz[:, 1].min()), 3), round(float(yz[:, 1].max()), 3)], x=round(float(xs.min()), 3),
                           louvres=len(slats.f) // 8)

    # -- bonnet pins: an oval plate lying on the bonnet with a pin in it --------------------------------------------
    probe = v1.Probe(shell)
    if all(p is not None for p in pin_ends):
        a, b = pin_ends; c = pin_mid if pin_mid is not None else 0.5 * (a + b)
        # (the plate's centre is the body point under the middle of its trace: on the bonnet's curved front the
        # middle of its ends' two points is not)
        loc, nor = probe.surface("z", float(c[0]), max(float(c[1]), f["pin"]["y"]))
        if loc is not None:
            for side in (1, -1):
                cc = loc * np.array([side, 1, 1]); nn = nor * np.array([side, 1, 1])
                ax = (b - a) * np.array([side, 1, 0]); ax = ax - nn * (ax @ nn); L2 = min(np.linalg.norm(ax), f["pin"]["length"])
                ax /= np.linalg.norm(ax)
                bx = np.cross(nn, ax)
                t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
                ring = []
                for u in t:
                    q = cc + ax * (0.5 * L2 * math.cos(u)) + bx * (0.5 * f["pin"]["width"] * math.sin(u))
                    h, _hn = probe.hit(q + nn * 0.05, -nn, 0.1)   # sit each point on the bonnet
                    ring.append((h if h is not None else q) + nn * f["pin"]["lift"])
                ring = np.array(ring); top = ring + nn * f["pin"]["thick"]
                m = len(ring)
                faces = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)] + [tuple(range(m - 1, -1, -1)), tuple(range(m, 2 * m))]
                parts.append(triangulated(mesh("bonnet_pin", list(ring) + list(top), faces, [pal["black"]])))
                pin = v1.revolve("bonnet_pin_head", [(0.0, 0.0), (0.0, 0.006), (0.004, 0.006), (0.005, 0.0)], 16, pal["nut"])
                pin.location = Vector(cc + nn * (f["pin"]["lift"] + f["pin"]["thick"]))
                pin.rotation_euler = Vector((1, 0, 0)).rotation_difference(Vector(nn)).to_euler()
                parts.append(pin)
            report["pin"] = dict(at=[round(float(v), 3) for v in loc], length=round(float(L2), 3))
    # (the windscreen wiper is lc_gt3_panels.build_wiper's: an arm and blade on a pivot, a node of its own that the
    # game sweeps, built once the glass is cut in)
    report["dive_plane"] = [[round(float(v), 3) for v in p] if p is not None else None for p in dive]
    print("face", json.dumps(report))
    return shell
