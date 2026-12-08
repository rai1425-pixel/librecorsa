"""LC-GT3 cockpit, v2: a detailed GT3 race cabin fitted inside the v2 shell, and its steering wheel.

Drop-in replacements for build_lc_gt3_body.py's `cockpit(shell, pal)` and `steering_wheel(pal)`. In
build_lc_gt3_v2.py `main`, beside the other assignments (this folder is on sys.path there):

    import lc_gt3_cockpit as CK
    importlib.reload(CK)
    v1.cockpit = lambda shell_, pal_: CK.cockpit(v1, shell_, pal_)
    v1.steering_wheel = lambda pal_: CK.steering_wheel(v1, pal_)

`cockpit` returns the parts `build_car` joins into BODY (the inner skin, floor, tunnel, firewall, dash and binnacle,
console and switch panel, seat with its harness and mounts, pedal box, door cards, cage with gussets and padding,
window net, mirror, extinguisher, data logger, drink bottle, rear bulkhead and fuel-cell cover). It builds its own cage, read off the shell it is
given, so `v1.cage` is not called. `steering_wheel` returns (STEER, column axis): the object's origin is
v1.STEER_PIVOT and its local -Y the column, as in v1.

Everything is original procedural geometry, without logos, in the v1 palette's materials (never the two body paints:
a livery may repaint those) and four of its own (`sheet_palette`): the switch panel's engraved plate, the wheel's
labels and the two screens' pages, each one picture laid on by planar projection (lc_gt3_legends.py says where every
word stands; textures/make_lc_gt3_textures.py draws them; plain function names only). The wheel's screen is a slab of
the material INT_DISPLAY, which the game finds under STEER and redraws live (src/lib/render/steering-display.ts).
The layout (how far back the driver sits, the long column, the console to hand) follows what front-engined GT3 cabins
have in common; no part is copied from any car or game. All of it is kept inside the shell by measuring the shell itself (`Fit`):
parts that reach the glass, the roof or the body sides are pushed back in, and `check_inside` reports anything left
outside (set LC_COCKPIT_CHECK=1 to have `cockpit` run it; the result is in REPORT and printed).

Frame: Blender +X the car's left (the driver's side, v1.DRIVER_X), +Z up, the nose towards -Y. Metres.
"""
from __future__ import annotations

import math
import os

import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import lc_gt3_legends as LG

# ---------------------------------------------------------------------------------------------------------------
# Layout (cabin frame). The wheel is at v1's STEER_PIVOT and the eye at its cockpit camera (EYE below). The driver sits
# well back, as in a front-engined GT3: the seat against the main hoop, the eye 0.3 m behind the cage's header tube
# and 12 cm under it, so the view ahead is clear from the dash top to the windscreen's top edge; a deep dash top, a
# long column and a console running back to the driver's hand fill the room ahead.
# ---------------------------------------------------------------------------------------------------------------
FLOOR_Z = 0.105          # the floor tray's top
FIREWALL_Y = -0.935
BULKHEAD_Y = 0.85
HOOP_Y = 0.80            # the cage's main hoop, behind the seat's back
HEADER_Y = 0.03          # the cage's header tube joins the A-legs at their bend nearest this, behind the screen's top edge
TUNNEL_Z = 0.30          # the centre tunnel's top
DASH_Z = 0.815           # the dash top at its rear lip
DASH_LIP_Y = -0.36
TUBE_R = 0.021           # cage tube radius (42 mm)
EYE = (0.362, 0.39, 0.965)    # the driver's eye (v1.VIEWS["cockpit"], the game's cockpit camera)
SEAT_AT = (0.30, -0.02)       # where SEAT_STATIONS' origin stands in the cabin (y, z)
PEDAL_Y = -0.425              # the pedals' pivot line
CONSOLE_DY = 0.34             # how far back of the dash the console's switch face stands


# ---------------------------------------------------------------------------------------------------------------
# Small maths
# ---------------------------------------------------------------------------------------------------------------
def _v(*a):
    return np.array(a, dtype=float)


def _unit(a):
    a = np.asarray(a, dtype=float)
    return a / max(float(np.linalg.norm(a)), 1e-12)


def rot(axis, deg):
    """3x3 rotation about a principal axis ('x', 'y', 'z') or any vector"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if isinstance(axis, str):
        if axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
        if axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    x, y, z = _unit(axis)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def xf(loc=(0, 0, 0), R=None, scale=None):
    """4x4 from a translation, a 3x3 rotation and a per-axis scale"""
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    if scale is not None:
        M[:3, :3] = M[:3, :3] @ np.diag(np.broadcast_to(np.asarray(scale, dtype=float), (3,)))
    M[:3, 3] = loc
    return M


def frame(origin, z_axis, x_hint=(1, 0, 0)):
    """4x4 whose local +Z is `z_axis` and local +X the hint made square to it"""
    z = _unit(z_axis)
    x = np.asarray(x_hint, dtype=float)
    x = x - x.dot(z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x = _unit(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, origin
    return M


def tf(M, V):
    V = np.asarray(V, dtype=float)
    return V @ M[:3, :3].T + M[:3, 3]


def catmull(P, n, closed=False):
    """Catmull-Rom through the points P (k x d), n samples per span; open curves keep their ends"""
    P = np.asarray(P, dtype=float)
    k = len(P)
    out = []
    spans = k if closed else k - 1
    for i in range(spans):
        if closed:
            p0, p1, p2, p3 = P[(i - 1) % k], P[i], P[(i + 1) % k], P[(i + 2) % k]
        else:
            p1, p2 = P[i], P[i + 1]
            p0 = P[i - 1] if i > 0 else 2 * p1 - p2
            p3 = P[i + 2] if i + 2 < k else 2 * p2 - p1
        for j in range(n):
            t = j / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def fillet_path(P, radius, n=5):
    """A polyline with its corners rounded by arcs of `radius` (shortened where the legs are short)"""
    P = [np.asarray(p, dtype=float) for p in P]
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        d1, d2 = _unit(a - b), _unit(c - b)
        cosang = float(np.clip(d1.dot(d2), -1, 1))
        ang = math.acos(cosang)
        if ang > math.pi - 0.02 or radius <= 0:
            out.append(b)
            continue
        t = radius / math.tan(ang / 2)
        t = min(t, 0.45 * np.linalg.norm(a - b), 0.45 * np.linalg.norm(c - b))
        r = t * math.tan(ang / 2)
        centre = b + _unit(d1 + d2) * (r / math.sin(ang / 2))
        s, e = b + d1 * t, b + d2 * t
        u, w = s - centre, e - centre
        sweep = math.acos(float(np.clip(_unit(u).dot(_unit(w)), -1, 1)))
        steps = max(2, int(math.ceil(n * sweep / (math.pi / 2))))
        axis = _unit(np.cross(u, w))
        for j in range(steps + 1):
            out.append(centre + rot(axis, math.degrees(sweep * j / steps)) @ u)
    out.append(P[-1])
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------------
# Geometry: every maker returns (V, F), V an n x 3 array and F a list of index tuples
# ---------------------------------------------------------------------------------------------------------------
def _bm_from(V, F):
    bm = bmesh.new()
    vs = [bm.verts.new(tuple(p)) for p in V]
    for f in F:
        try:
            bm.faces.new([vs[i] for i in f])
        except ValueError:
            pass
    bm.normal_update()
    return bm


def _bm_to(bm):
    bm.verts.index_update()
    V = np.array([v.co[:] for v in bm.verts], dtype=float).reshape(-1, 3)
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return V, F


def g_join(*geos):
    Vs, Fs, n = [], [], 0
    for V, F in geos:
        Vs.append(np.asarray(V, dtype=float))
        Fs += [tuple(i + n for i in f) for f in F]
        n += len(V)
    return np.concatenate(Vs), Fs


_BOX_CACHE = {}


def g_box(size, bevel=0.0, segs=2):
    """A box centred on the origin, its edges rounded"""
    key = (tuple(round(float(s), 6) for s in size), round(bevel, 6), segs)
    if key not in _BOX_CACHE:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
        if bevel > 0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, 0.49 * min(size)), segments=segs, affect="EDGES", profile=0.5)
        _BOX_CACHE[key] = _bm_to(bm)
    V, F = _BOX_CACHE[key]
    return V.copy(), list(F)


def g_rev(profile, segs=16, flute=None):
    """A solid of revolution about local +Z: profile [(z, r)]; r = 0 ends close on a pole, open ends are capped.
    flute = (count, depth, z0, z1): scallops round the rings between z0 and z1 (a knurled knob)"""
    V, F, rings = [], [], []
    for z, r in profile:
        if r < 1e-9:
            rings.append(("pole", len(V)))
            V.append((0.0, 0.0, z))
        else:
            start = len(V)
            for s in range(segs):
                a = 2 * math.pi * s / segs
                rr = r
                if flute and flute[2] <= z <= flute[3]:
                    rr = r - flute[1] * (0.5 - 0.5 * math.cos(flute[0] * a))
                V.append((rr * math.cos(a), rr * math.sin(a), z))
            rings.append(("ring", start))
    for (ka, a), (kb, b) in zip(rings[:-1], rings[1:]):
        for s in range(segs):
            s2 = (s + 1) % segs
            if ka == "ring" and kb == "ring":
                F.append((a + s, a + s2, b + s2, b + s))
            elif ka == "pole" and kb == "ring":
                F.append((a, b + s2, b + s))
            elif ka == "ring" and kb == "pole":
                F.append((a + s, a + s2, b))
    if rings[0][0] == "ring":
        F.append(tuple(range(rings[0][1] + segs - 1, rings[0][1] - 1, -1)))
    if rings[-1][0] == "ring":
        F.append(tuple(range(rings[-1][1], rings[-1][1] + segs)))
    return np.array(V), F


def g_cyl(r, h, segs=16, bevel=0.0, z0=0.0):
    """A cylinder from z0 to z0 + h, its rims chamfered"""
    b = min(bevel, 0.45 * r, 0.45 * h)
    if b > 0:
        prof = [(z0, r - b), (z0 + b, r), (z0 + h - b, r), (z0 + h, r - b)]
    else:
        prof = [(z0, r), (z0 + h, r)]
    return g_rev(prof, segs)


def _frames(P, closed=False, up=None):
    """Tangent, normal and binormal along a path, by parallel transport"""
    P = np.asarray(P, dtype=float)
    n = len(P)
    T = np.zeros_like(P)
    for i in range(n):
        if closed:
            T[i] = _unit(P[(i + 1) % n] - P[(i - 1) % n])
        else:
            T[i] = _unit(P[min(i + 1, n - 1)] - P[max(i - 1, 0)])
    ref = np.asarray(up if up is not None else (0, 0, 1), dtype=float)
    if abs(ref.dot(T[0])) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(P)
    N[0] = _unit(ref - ref.dot(T[0]) * T[0])
    for i in range(1, n):
        v = N[i - 1] - N[i - 1].dot(T[i]) * T[i]
        N[i] = _unit(v)
    B = np.cross(T, N)
    return T, N, B


def g_tube(path, r, segs=10, closed=False, caps=True, up=None, squash=1.0):
    """A tube along a path; r a number or one per point; squash: its width along the binormal over that along the
    normal (an oval section)"""
    P = np.asarray(path, dtype=float)
    n = len(P)
    R = np.broadcast_to(np.asarray(r, dtype=float), (n,))
    T, N, B = _frames(P, closed, up)
    ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    V = (P[:, None, :] + R[:, None, None] * (ca[None, :, None] * N[:, None, :] + squash * sa[None, :, None] * B[:, None, :])).reshape(-1, 3)
    F = []
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for s in range(segs):
            s2 = (s + 1) % segs
            F.append((i * segs + s, i * segs + s2, i2 * segs + s2, i2 * segs + s))
    if caps and not closed:
        F.append(tuple(range(segs - 1, -1, -1)))
        F.append(tuple(range((n - 1) * segs, n * segs)))
    return V, F


def g_grid(P, close_u=False, close_v=False):
    """Quads over a grid of points P[nu, nv, 3]"""
    P = np.asarray(P, dtype=float)
    nu, nv = P.shape[:2]
    F = []
    for i in range(nu if close_u else nu - 1):
        i2 = (i + 1) % nu
        for j in range(nv if close_v else nv - 1):
            j2 = (j + 1) % nv
            F.append((i * nv + j, i * nv + j2, i2 * nv + j2, i2 * nv + j))
    return P.reshape(-1, 3).copy(), F


def g_loft(rings, caps=True):
    """Closed rings (each m x 3, same count) joined in order, capped"""
    R = np.asarray(rings, dtype=float)
    V, F = g_grid(R, close_v=True)
    m = R.shape[1]
    if caps:
        F.append(tuple(range(m - 1, -1, -1)))
        last = (len(R) - 1) * m
        F.append(tuple(range(last, last + m)))
    return V, F


def g_prism(poly, z0, z1, bevel=0.0, segs=2):
    """An outline in local XY (counter-clockwise) extruded from z0 to z1, its rims rounded. Keep segs at 2: finer
    steps (under lc_gt3_materials' 40 degree crease) join the sides to the caps in one UV patch, which squashes long
    sides' weave"""
    poly = np.asarray(poly, dtype=float)
    n = len(poly)
    V = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    F.append(tuple(range(n - 1, -1, -1)))
    F.append(tuple(range(n, 2 * n)))
    if bevel <= 0:
        return np.array(V), F
    bm = _bm_from(V, F)
    rim = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-9]
    bmesh.ops.bevel(bm, geom=rim, offset=min(bevel, 0.45 * abs(z1 - z0)), segments=segs, affect="EDGES", profile=0.5)
    return _bm_to(bm)


def g_ribbon(path, normals, width, thick):
    """A flat strap along a path, lying square to the given normals (one per point, or one for all)"""
    P = np.asarray(path, dtype=float)
    n = len(P)
    Nn = np.broadcast_to(np.asarray(normals, dtype=float), P.shape)
    rings = []
    for i in range(n):
        t = _unit(P[min(i + 1, n - 1)] - P[max(i - 1, 0)])
        nn = _unit(Nn[i] - Nn[i].dot(t) * t)
        b = np.cross(t, nn)
        w, h = width / 2, thick / 2
        rings.append([P[i] - b * w - nn * h, P[i] + b * w - nn * h, P[i] + b * w + nn * h, P[i] - b * w + nn * h])
    return g_loft(rings)


def rounded_rect(w, h, r, n=4):
    """A rounded rectangle's outline, counter-clockwise, centred"""
    r = min(r, 0.499 * w, 0.499 * h)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)


def smooth_outline(pts, per=4):
    """A closed outline through the given corners, rounded (Catmull-Rom)"""
    return catmull(np.asarray(pts, dtype=float), per, closed=True)


def g_bolt(r=0.006, h=0.004):
    """A hex bolt head on a washer, standing on local Z = 0"""
    return g_join(g_cyl(r * 1.45, h * 0.3, 10), g_cyl(r, h, 6, bevel=h * 0.2, z0=h * 0.3))


# ---------------------------------------------------------------------------------------------------------------
# Rev lights: each LED a node of its own, listed in the CAR node's `revLeds` extras for the game to light
# (src/lib/render/ported-wheel-dash.ts). The rpm and colour of each follow the game's own rule for its HUD and wheel
# screen (src/lib/sim/rev-range.ts: revLeds, revLedBand) over the car's rev range, so all of them agree
# ---------------------------------------------------------------------------------------------------------------
REV_RANGE = (6400.0, 7800.0)        # rev-range.ts revRangeFor("lc-gt3")
REV_BLINK_HZ = 5
REV_SRGB = {"green": "#22ff55", "yellow": "#ffd21f", "red": "#ff2b2b", "shift": "#2f7bff"}   # steering-display.ts
REV_OFF = {"green": (0.010, 0.040, 0.016), "yellow": (0.050, 0.036, 0.006), "red": (0.050, 0.008, 0.008), "shift": (0.008, 0.016, 0.060)}
REV_LEDS = []                       # the table's rows, filled as the lights are built


def rev_band(i, n):
    """revLedBand: a third green, a third yellow, red to 13/15, then the shift lights"""
    if i < n / 3:
        return "green"
    if i < 2 * n / 3:
        return "yellow"
    if i < 13 * n / 15:
        return "red"
    return "shift"


def rev_rpm(i, n):
    """revLeds lights round((rpm - start) / (full - start) * n) of n: LED i (from 0) comes on half a step into its own"""
    s, f = REV_RANGE
    return s + (i + 0.5) / n * (f - s)


def _linear(hex_):
    c = [int(hex_[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    return [round(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4, 4) for v in c]


def rev_led(v1, pal, name, geo, M, i, n):
    """LED i of a row of n as an object of its own: a dark tinted lens (the game makes it glow in its band's colour)"""
    band = rev_band(i, n)
    key = "rev_led_" + band
    if key not in pal:
        pal[key] = v1.mat("lc_rev_led_" + band, REV_OFF[band], rough=0.25)
    V, F = geo
    o = v1.mesh_from(name, tf(M, V), F, pal[key])
    v1.shade_smooth(o, 35)
    REV_LEDS.append(dict(node=name, rpm=int(round(rev_rpm(i, n))), color=_linear(REV_SRGB[band])))
    return o


def rev_leds_table():
    """The CAR node's `revLeds` extras: every LED lit past its rpm, all of them blinking at the shift point"""
    return dict(leds=list(REV_LEDS), blinkRpm=int(REV_RANGE[1]), blinkHz=REV_BLINK_HZ)


# ---------------------------------------------------------------------------------------------------------------
# Kit: collects geometry by material, makes one object per material at the end
# ---------------------------------------------------------------------------------------------------------------
class Kit:
    def __init__(self, v1, pal, prefix):
        self.v1, self.pal, self.prefix = v1, pal, prefix
        self.buckets = {}
        self.groups = {}       # group name -> triangles (for the budget report)
        self.group = "misc"
        self.fit = None
        self.loose = []        # objects of their own, kept out of the joins (the rev lights the game lights one by one)

    def add(self, mat, geo, M=None, angle=35, fit=None):
        """mat: a palette key. fit: a clearance (m) to keep this piece inside the shell by, vertex by vertex"""
        V, F = geo
        V = np.asarray(V, dtype=float)
        if M is not None:
            V = tf(M, V)
        if fit is not None and self.fit is not None:
            V = self.fit.clamp(V, fit)
        b = self.buckets.setdefault((mat, angle), [[], [], 0])
        b[0].append(V)
        b[1] += [tuple(i + b[2] for i in f) for f in F]
        b[2] += len(V)
        self.groups[self.group] = self.groups.get(self.group, 0) + sum(len(f) - 2 for f in F)
        return V

    def objects(self):
        out = []
        for (mat, angle), (Vs, Fs, _n) in self.buckets.items():
            o = self.v1.mesh_from(f"{self.prefix}_{mat}_{angle}", np.concatenate(Vs), Fs, self.pal[mat])
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            bm.free()
            self.v1.shade_smooth(o, angle)
            out.append(o)
        return out


# ---------------------------------------------------------------------------------------------------------------
# Fit: the shell as a signed distance, to keep the cabin inside it
# ---------------------------------------------------------------------------------------------------------------
class Fit:
    """Measures the shell (the body as `cockpit` receives it). Its faces look outwards, so a point is inside by
    (q - p) . n at the nearest point q with normal n"""

    def __init__(self, shell):
        bm = bmesh.new()
        bm.from_mesh(shell.data)
        bm.transform(shell.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.normal_update()
        self.bvh = BVHTree.FromBMesh(bm)
        self.normals = [f.normal.copy() for f in bm.faces]
        names = [m.name if m else "" for m in shell.data.materials]
        self.glass = [f.material_index < len(names) and "glass" in names[f.material_index] for f in bm.faces]
        bm.free()

    def clamp(self, V, clearance):
        """Points nearer the shell's inside face than `clearance` (or outside it) are moved in along its normal"""
        V = np.array(V, dtype=float)
        for k in range(len(V)):
            for _ in range(3):
                q, n, i, d = self.bvh.find_nearest(Vector(V[k]), clearance * 4 + 0.25)
                if q is None:
                    break
                n = self.normals[i]
                dep = (q - Vector(V[k])).dot(n)
                if dep >= clearance - 1e-5 or dep < -0.25:
                    break
                V[k] += np.array(n) * (dep - clearance)
        return V

    def cast(self, origin, direction, dist=5.0):
        loc, n, i, d = self.bvh.ray_cast(Vector(origin), Vector(direction).normalized(), dist)
        return (np.array(loc), i) if loc is not None else (None, None)

    def roof_z(self, x, y, z0=0.62):
        """The shell's underside above (x, y)"""
        loc, _ = self.cast((x, y, z0), (0, 0, 1))
        return float(loc[2]) if loc is not None else 9.0

    def side_x(self, y, z, sgn=1.0, x0=0.3):
        """The shell's inside face at (y, z), going out to the left (sgn 1) or the right"""
        loc, _ = self.cast((sgn * x0, y, z), (sgn, 0, 0))
        return float(loc[0]) if loc is not None else sgn * 9.0


XZ = rot("x", 90)                                                   # g_prism outline in world (x, z), extruded along -Y
YZ = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # g_prism outline in world (y, z), extruded along +X


def check_inside(fit, objs, tol=0.0):
    """What of `objs` is outside the shell, per object: {name: (vertices outside, worst depth, their bounds)}, and
    {name + " crossing": (faces that cut through the shell, their bounds)}"""
    bad = {}
    for o in objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        pts, worst = [], 0.0
        for v in o.data.vertices:
            p = mw @ v.co
            q, _n, i, d = fit.bvh.find_nearest(p, 0.3)
            if q is None:
                continue
            dep = (q - p).dot(fit.normals[i])
            if dep < -tol and d < 0.25:
                pts.append(p[:])
                worst = min(worst, dep)
        if pts:
            a = np.array(pts)
            bad[o.name] = (len(pts), round(worst, 4), np.round(a.min(0), 2).tolist(), np.round(a.max(0), 2).tolist())
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.transform(mw)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.faces.ensure_lookup_table()
        hits = sorted({j for _i, j in fit.bvh.overlap(BVHTree.FromBMesh(bm))})
        if hits:
            a = np.array([bm.faces[j].calc_center_median()[:] for j in hits])
            bad[o.name + " crossing"] = (len(hits), np.round(a.min(0), 2).tolist(), np.round(a.max(0), 2).tolist())
        bm.free()
    return bad


# ---------------------------------------------------------------------------------------------------------------
# Controls: buttons, toggles, rotaries, pull handles (local +Z out of the panel they stand on)
# ---------------------------------------------------------------------------------------------------------------
def c_button(k, M, r=0.0075, cap="caliper", bezel="black"):
    k.add(bezel, g_cyl(r * 1.35, 0.0025, 14, bevel=0.0008), M)
    k.add(cap, g_rev([(0.0015, r), (0.0055, r), (0.0068, r * 0.82), (0.0072, 0.0)], 14), M)


def c_toggle(k, M, lean=18.0):
    k.add("nut", g_cyl(0.0062, 0.004, 6, bevel=0.0008), M)
    k.add("nut", g_rev([(0.0, 0.0026), (0.017, 0.0021), (0.021, 0.0034), (0.025, 0.0030), (0.0262, 0.0)], 8), M @ xf((0, 0, 0.003), rot("x", lean)))


def c_guard(k, M, length=0.030, height=0.020):
    """A hoop either side of a switch, so a glove cannot knock it"""
    path = fillet_path([(0, -length / 2, 0), (0, -length / 2, height), (0, length / 2, height), (0, length / 2, 0)], 0.007, 3)
    k.add("nut", g_tube(path, 0.0017, 6), M)


def c_rotary(k, M, r=0.0115, turn=0.0, ticks=True, pointer="caliper"):
    k.add("nut", g_cyl(r * 1.28, 0.003, 20, bevel=0.0008), M)
    body = g_rev([(0.003, r * 0.93), (0.0042, r), (0.0155, r * 0.93), (0.0172, r * 0.80), (0.0172, 0.0)], 40,
                 flute=(10, r * 0.13, 0.004, 0.0158))
    Mt = M @ xf(R=rot("z", turn))
    k.add("black", body, Mt, angle=50)
    k.add(pointer, g_box((r * 0.16, r * 0.62, 0.0012)), Mt @ xf((0, r * 0.42, 0.0176)))
    if ticks:
        for j in range(9):
            a = math.radians(-120 + 30 * j)
            k.add("nut", g_box((0.0011, 0.0034, 0.0006)), M @ xf((math.sin(a) * r * 1.62, math.cos(a) * r * 1.62, 0.0003), rot("z", -math.degrees(a))))


def sheet_palette(v1, pal):
    """The palette's entries for the printed legends and the screens' pages (lc_gt3_materials.py gives each its
    picture). INT_DISPLAY is the name the game looks for under STEER to draw the wheel's screen live"""
    pal.setdefault("legend_console", v1.mat("interior_legend_console", (0.02, 0.02, 0.022), rough=0.42))
    pal.setdefault("label_wheel", v1.mat("steer_label_print", (0.02, 0.02, 0.022), rough=0.5))
    pal.setdefault("page_wheel", v1.mat("INT_DISPLAY", (0.004, 0.004, 0.005), rough=0.2, emission=(0.1, 0.35, 0.4), emit_strength=1.2))
    pal.setdefault("page_dash", v1.mat("dash_lcd_page", (0.004, 0.004, 0.005), rough=0.2, emission=(0.1, 0.35, 0.4), emit_strength=1.2))


def lay_sheet(name, M, size, space="world"):
    """Tells lc_gt3_materials where a sheet material's picture lies: centred on M's origin, M's +X to its right and
    +Y up, `size` metres"""
    import lc_gt3_materials as MAT
    M = np.asarray(M, dtype=float)
    MAT.SHEETS[name] = (M[:3, 3].copy(), M[:3, 0].copy(), M[:3, 1].copy(), float(size[0]), float(size[1]), space)


def c_page(k, M, size, mat, name, space="world"):
    """A screen showing its page: a thin slab of the page's material (nothing else, so that its bounds are the screen's:
    the game maps its live page across them). Local +X to the viewer's right, +Y up, +Z out"""
    k.add(mat, g_box((size[0], size[1], 0.0004)), M @ xf((0, 0, 0.0002)))
    lay_sheet(name, M, size, space)


def c_pull(k, M, colour="caliper"):
    """A T-handle on a cable (the extinguisher's and the master switch's pulls)"""
    k.add("nut", g_cyl(0.0085, 0.0045, 6, bevel=0.001), M)
    k.add("nut", g_cyl(0.0034, 0.024, 8, z0=0.004), M)
    bar = g_rev([(-0.024, 0.0), (-0.023, 0.0048), (-0.019, 0.0066), (0.019, 0.0066), (0.023, 0.0048), (0.024, 0.0)], 12)
    k.add(colour, bar, M @ xf((0, 0, 0.030), rot("y", 90)))
    k.add(colour, g_rev([(0.024, 0.0045), (0.027, 0.0062), (0.030, 0.0066)], 10), M)


# ---------------------------------------------------------------------------------------------------------------
# Structure: inner skin, floor, tunnel, firewall, rear bulkhead and deck
# ---------------------------------------------------------------------------------------------------------------
def build_structure(k, v1, fit):
    k.group = "structure"
    # floor tray, with the footwell and seat wells pressed in as shallow steps
    k.add("interior", g_box((1.84, BULKHEAD_Y - FIREWALL_Y + 0.02, 0.02)), xf((0, (BULKHEAD_Y + FIREWALL_Y) / 2, FLOOR_Z - 0.01)), fit=0.008)
    for sgn in (1, -1):   # sill boxes: the floor's sides rise to the door openings
        sill = [(FIREWALL_Y, FLOOR_Z - 0.01), (BULKHEAD_Y, FLOOR_Z - 0.01), (BULKHEAD_Y, 0.19), (FIREWALL_Y, 0.19)]
        k.add("interior", g_prism(sill, sgn * 0.81 - 0.07, sgn * 0.81 + 0.07, bevel=0.012), xf(R=YZ), fit=0.008)
        # stiffening ribs across the floor
        for y in (-0.42, -0.02, 0.38):
            k.add("interior", g_box((0.62, 0.035, 0.012), 0.005), xf((sgn * 0.47, y, FLOOR_Z + 0.004)))
    # centre tunnel
    tun = [(-0.11, FLOOR_Z - 0.005), (0.11, FLOOR_Z - 0.005), (0.085, TUNNEL_Z), (-0.085, TUNNEL_Z)]
    k.add("interior", g_prism(tun, -BULKHEAD_Y, -FIREWALL_Y, bevel=0.014, segs=2), xf(R=XZ), angle=50)
    for y in (0.64,):   # the access panel on the tunnel top behind the levers, bolted down
        k.add("carbon", g_prism(rounded_rect(0.125, 0.20, 0.014), 0.0, 0.003, bevel=0.001), xf((0, y, TUNNEL_Z)))
        for sx in (-1, 1):
            for sy in (-1, 0, 1):
                k.add("nut", g_bolt(0.0035, 0.0025), xf((sx * 0.052, y + sy * 0.085, TUNNEL_Z + 0.003)))
    # firewall
    k.add("interior", g_box((1.84, 0.02, 0.57), 0.004), xf((0, FIREWALL_Y - 0.01, FLOOR_Z + 0.275)), fit=0.008)
    for x in (-0.62, -0.31, 0.31, 0.62):   # pressed ribs
        k.add("interior", g_box((0.05, 0.014, 0.50), 0.006), xf((x, FIREWALL_Y + 0.004, FLOOR_Z + 0.27)))


def build_rear(k, fit):
    """The bulkhead behind the seats, the deck under the rear window and the fuel cell's cover on it"""
    k.group = "rear bulkhead + fuel cell"
    deck_z = 0.80
    k.add("interior", g_box((1.86, 0.02, deck_z - FLOOR_Z + 0.02), 0.004), xf((0, BULKHEAD_Y + 0.01, (deck_z + FLOOR_Z) / 2)), fit=0.008)
    # the bulkhead's face: a frame of pressed ribs and a bolted hatch behind the passenger's side
    for x in (-0.66, -0.22, 0.14, 0.60):
        k.add("interior", g_box((0.045, 0.016, 0.60), 0.006), xf((x, BULKHEAD_Y - 0.004, 0.47)))
    for z in (0.20, 0.74):
        k.add("interior", g_box((1.50, 0.016, 0.04), 0.006), xf((0, BULKHEAD_Y - 0.004, z)))
    hatch = xf((-0.44, BULKHEAD_Y - 0.003, 0.47), rot("x", 90))
    k.add("carbon", g_prism(rounded_rect(0.34, 0.40, 0.03), 0.0, 0.006, bevel=0.002), hatch)
    for p in rounded_rect(0.31, 0.37, 0.02, n=1)[::1]:
        k.add("nut", g_bolt(0.004, 0.003), hatch @ xf((p[0], p[1], 0.006)))
    # deck: flat behind the bulkhead, rising to the rear window's foot; kept under the shell
    nx, ny = 21, 13
    xs = np.linspace(-0.93, 0.93, nx)
    ys = np.linspace(BULKHEAD_Y, 1.90, ny)
    P = np.zeros((ny, nx, 3))
    for i, y in enumerate(ys):
        ramp = 0.16 * max(0.0, (y - 1.30) / 0.60) ** 1.5
        for j, x in enumerate(xs):
            P[i, j] = (x, y, deck_z + ramp)
    V, F = g_grid(P)
    k.add("interior", (fit.clamp(V, 0.012), F))
    # fuel cell cover: a raised lid on the deck, ribbed, bolted round its rim, with the filler and vent necks
    k.group = "rear bulkhead + fuel cell"
    cx, cy, w, d, h = -0.02, BULKHEAD_Y + 0.27, 0.80, 0.40, 0.035
    lid = xf((cx, cy, deck_z))
    k.add("interior", g_prism(rounded_rect(w + 0.07, d + 0.07, 0.035, n=5), 0.0, 0.006, bevel=0.002), lid)
    k.add("carbon", g_prism(rounded_rect(w, d, 0.05, n=6), 0.004, h, bevel=0.010, segs=2), lid, angle=50)
    for x in (-0.26, -0.09, 0.09, 0.26):
        k.add("carbon", g_prism(rounded_rect(0.07, d - 0.10, 0.03, n=5), h - 0.002, h + 0.008, bevel=0.005, segs=2), lid @ xf((x, 0, 0)))
    rim = rounded_rect(w + 0.035, d + 0.035, 0.04, n=2)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[rim, rim[:1]], axis=0), axis=1))]
    for s in np.linspace(0, L[-1], 30, endpoint=False):
        i = int(np.searchsorted(L, s, side="right") - 1)
        a, b = rim[i], rim[(i + 1) % len(rim)]
        p = a + (b - a) * (s - L[i]) / max(L[i + 1] - L[i], 1e-9)
        k.add("nut", g_bolt(0.0045, 0.003), lid @ xf((p[0], p[1], 0.006)))
    # filler and vent: dry-break necks with collars, braided hoses running to the body sides
    for sgn, x, r in ((1, 0.30, 0.036), (-1, -0.30, 0.024)):
        base = (cx + x, cy + 0.02, deck_z + h)
        neck = g_rev([(0.0, r * 1.5), (0.006, r * 1.5), (0.008, r * 1.12), (0.03, r * 1.12), (0.032, r * 1.3), (0.045, r * 1.3), (0.047, r), (0.06, r)], 20)
        k.add("nut", neck, xf(base))
        hose = fillet_path([(base[0], base[1], base[2] + 0.05), (base[0], base[1], base[2] + 0.115), (base[0] + sgn * 0.20, base[1] + 0.10, base[2] + 0.125),
                            (sgn * 0.64, cy + 0.16, deck_z + 0.07), (sgn * 0.70, cy + 0.20, deck_z + 0.015)], 0.06, 5)
        hose = fit.clamp(hose, r + 0.012)
        k.add("black", g_tube(hose, r * 0.92, 12))
        for q in (hose[1], hose[-2]):
            k.add("nut", g_cyl(r * 1.08, 0.022, 14, bevel=0.002, z0=-0.011), frame(q, (0, 0, 1) if q is hose[1] else _unit(hose[-1] - hose[-2])))
    # the cell's electrical plug (pump and level sender)
    k.add("nut", g_rev([(0.0, 0.022), (0.004, 0.022), (0.005, 0.015), (0.022, 0.015), (0.024, 0.012), (0.024, 0.0)], 14), xf((cx, cy - 0.12, deck_z + h)))
    loom = fillet_path([(cx, cy - 0.12, deck_z + h + 0.022), (cx, cy - 0.12, deck_z + h + 0.05), (cx, cy - 0.24, deck_z + h + 0.03), (cx + 0.02, BULKHEAD_Y + 0.03, deck_z + 0.012)], 0.03, 4)
    k.add("black", g_tube(loom, 0.007, 8))


# ---------------------------------------------------------------------------------------------------------------
# Dash, binnacle, console and switch panel
# ---------------------------------------------------------------------------------------------------------------
def dash_lip_y(x):
    """The dash's rear lip: nearer the driver on his side, set back on the passenger's"""
    t = float(np.clip((x + 0.20) / 0.30, 0.0, 1.0))
    return DASH_LIP_Y - 0.075 * (1 - t * t * (3 - 2 * t))


def dash_front_y(x):
    """The dash top's front edge: under the screen's foot on the centre line; further back towards the sides, where the
    scuttle comes down onto it and the bonnet vents' wells sink 10 cm into the body from y = -0.92 forward"""
    t = float(np.clip((abs(x) - 0.20) / 0.14, 0.0, 1.0))
    return -1.08 + 0.175 * t * t * (3 - 2 * t)


def dash_top_z(x, y):
    """The dash top: lightly crowned, falling away under the scuttle ahead of the screen's foot"""
    yl, yf = dash_lip_y(x), dash_front_y(x)
    z = DASH_Z + 0.012 * math.sin(math.pi * float(np.clip((y - yl) / (yf - yl), 0, 1)))
    return z - 0.45 * max(0.0, -0.98 - y)


def build_dash(k, v1, fit):
    k.group = "dash + binnacle"
    DX = v1.DRIVER_X
    xs = np.r_[np.linspace(-0.95, -0.25, 11), np.linspace(-0.20, 0.95, 20)]
    rings = []
    for x in xs:
        yl = dash_lip_y(x)
        prof = [(y, dash_top_z(x, y)) for y in np.linspace(dash_front_y(x), yl - 0.05, 10)]
        prof += [(yl - 0.022, DASH_Z - 0.003), (yl - 0.006, DASH_Z - 0.016), (yl, DASH_Z - 0.04), (yl - 0.004, 0.71), (yl - 0.02, 0.672),
                 (yl - 0.05, 0.662), (FIREWALL_Y, 0.662)]
        rings.append([(x, y, z) for y, z in prof])
    V, F = g_grid(np.array(rings))
    k.add("interior", (fit.clamp(V, 0.016), F), angle=50)
    # demister slots along the screen's foot: recessed black grilles with slats
    for x in (-0.50, 0.0, 0.50):
        y = dash_front_y(x) + 0.045
        yl = dash_lip_y(x)
        # (back under the glass: a grille left under the scuttle's skin shows through it wherever the skin dips)
        while y < yl - 0.10 and min(fit.roof_z(x + dx, y - 0.03) for dx in (-0.16, 0.0, 0.16)) < DASH_Z + 0.055:
            y += 0.01
        if min(fit.roof_z(x + dx, y + dy) for dx in (-0.15, 0.0, 0.15) for dy in (-0.03, 0.03)) < dash_top_z(x, y) + 0.03:
            continue   # no room under the skin here: the grille would stand through the scuttle
        M = xf((x, y, dash_top_z(x, y) + 0.001))
        k.add("black", g_prism(rounded_rect(0.30, 0.05, 0.012), 0.0, 0.006, bevel=0.002), M)
        for j in range(6):
            k.add("interior", g_box((0.27, 0.0028, 0.006)), M @ xf((0, -0.017 + 0.0068 * j, 0.007), rot("x", 35)))
    # passenger side fascia: a blanking panel, bolted
    Mp = xf((-0.50, dash_lip_y(-0.5) + 0.002, 0.752), rot("x", 90))
    k.add("carbon", g_prism(rounded_rect(0.42, 0.075, 0.012), 0.0, 0.004, bevel=0.0015), Mp)
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.add("nut", g_bolt(0.0035, 0.0025), Mp @ xf((sx * 0.19, sy * 0.025, 0.004)))
    # Behind the wheel: a low cowl over the column with the shift lights on its crest. From the driver's eye the wheel's
    # plate hides what is under 0.83 m here, and the game's over-the-wheel camera (onboard-views.ts: 0.40 m ahead of
    # the eye and 6 cm under it, near plane 12 cm) sits just behind and would be cut into by anything over 0.86 m; so
    # the display's binnacle stands beside the wheel, on the centre of the dash, turned to the driver
    yl = dash_lip_y(DX)
    cowl = [(yl + 0.090, 0.752), (yl + 0.104, 0.838), (yl + 0.070, 0.855), (yl - 0.07, 0.838), (yl - 0.16, 0.80), (yl - 0.05, 0.71), (yl + 0.03, 0.712)]
    k.add("interior", g_prism(cowl, DX - 0.15, DX + 0.15, bevel=0.012, segs=2), xf(R=YZ), fit=0.02, angle=50)
    Mh = frame((DX, yl + 0.080, 0.8525), (0, 0.42, 0.91), (1, 0, 0))
    k.add("black", g_box((0.20, 0.016, 0.007), 0.002), Mh)
    for i in range(11):    # filling from the driver's left (local +x)
        k.loose.append(rev_led(v1, k.pal, f"REVLED_COWL_{i:02d}", g_box((0.011, 0.008, 0.003), 0.001), Mh @ xf((0.085 - 0.017 * i, 0, 0.004)), i, 11))
    # binnacle: a hooded pod, its face square to the driver's eye
    bx = 0.105
    yl = dash_lip_y(bx)
    turn = -math.degrees(math.atan2(EYE[0] - bx, EYE[1] - (yl + 0.10)))
    Mb = xf((bx, yl + 0.02, 0)) @ xf(R=rot("z", turn)) @ xf((-bx, -(yl + 0.02), 0))
    side = [(yl + 0.100, 0.742), (yl + 0.082, 0.838), (yl + 0.132, 0.848), (yl + 0.09, 0.858), (yl - 0.06, 0.836), (yl - 0.16, 0.80), (yl - 0.05, 0.70), (yl + 0.02, 0.705)]
    k.add("interior", g_prism(side, bx - 0.092, bx + 0.092, bevel=0.012, segs=2), Mb @ xf(R=YZ), fit=0.02, angle=50)
    a, b = np.array(side[0]), np.array(side[1])
    t = _unit(b - a)
    n = np.array([t[1], -t[0]])                       # out of the face, towards the driver
    c = (a + b) / 2 + n * 0.0125 + t * 0.003
    Mf = Mb @ frame((bx, c[0], c[1]), (0, n[0], n[1]), (1, 0, 0))
    k.add("black", g_prism(rounded_rect(0.150, 0.090, 0.009), 0.0, 0.003, bevel=0.001), Mf)
    # the screen, 4:3: the game runs its GT3 DDU page on it (gt3-dash-display.ts finds it by dash_lcd_page)
    c_page(k, Mf @ xf((-0.012, 0, 0.003), rot("z", 180)), LG.DASH_SCREEN["size"], "page_dash", "dash_lcd_page")
    for j in range(4):    # the display's page keys down its side
        c_button(k, Mf @ xf((0.061, 0.0255 - 0.017 * j, 0.003)), r=0.0050, cap=("caliper", "nut", "nut", "metal")[j])
    # the column's shroud and its bracket under the dash
    tilt = math.radians(v1.STEER_TILT_DEG)
    col = _v(0.0, -math.cos(tilt), -math.sin(tilt))
    piv = np.array(v1.STEER_PIVOT[:])
    Mc = frame(piv + col * 0.36, -col, (1, 0, 0))
    k.add("interior", g_rev([(0.0, 0.0), (0.0, 0.058), (0.10, 0.052), (0.215, 0.040), (0.222, 0.034), (0.222, 0.0)], 20), Mc)
    k.add("nut", g_cyl(0.043, 0.012, 20, bevel=0.002, z0=0.19), Mc)
    # ahead of the shroud the column's outer tube runs on under the dash, through a clamp collar
    k.add("nut", g_rev([(-0.20, 0.0), (-0.20, 0.027), (0.0, 0.027)], 16), Mc)
    k.add("black", g_rev([(-0.075, 0.027), (-0.075, 0.036), (-0.045, 0.036), (-0.045, 0.027)], 16), Mc)
    for sgn in (-1, 1):   # the two stalks' stubs: wiper/flash and pit lane limiter levers
        st = fillet_path([(sgn * 0.03, 0, 0.16), (sgn * 0.085, 0.0, 0.165), (sgn * 0.112, 0.0, 0.205)], 0.02, 3)
        k.add("black", g_tube(st, 0.0052, 8), Mc)
        k.add("caliper" if sgn > 0 else "nut", g_rev([(-0.012, 0.0), (-0.010, 0.0075), (0.010, 0.0075), (0.012, 0.0)], 10), Mc @ frame(st[-1], st[-1] - st[-2]))


def build_console(k, v1):
    k.group = "console + switch panel"
    x0, x1 = -0.105, 0.165
    xc = (x0 + x1) / 2
    dy = CONSOLE_DY
    A, B, C, D, E, Fp = (-0.64, TUNNEL_Z - 0.01), (-0.10 + dy, TUNNEL_Z - 0.01), (-0.215 + dy, 0.405), (-0.385 + dy, 0.705), (-0.47 + dy, 0.735), (-0.64, 0.735)
    k.add("interior", g_prism([A, B, C, D, E, Fp], x0, x1, bevel=0.016, segs=2), xf(R=YZ), angle=50)
    c, d = np.array(C), np.array(D)
    t = _unit(d - c)
    n = np.array([t[1], -t[0]])
    if n[0] < 0:
        n = -n
    mid = (c + d) / 2
    Mp = frame((xc, mid[0], mid[1]), (0, n[0], n[1]), (-1, 0, 0))   # local +X the driver's right, +Y up the face
    pw, ph = LG.CONSOLE_PANEL
    k.add("black", g_prism(rounded_rect(pw, ph, 0.014), 0.0, 0.004, bevel=0.0012), Mp)
    # the plate: black anodised, its legends engraved (lc_gt3_legends.py has each switch's place and word)
    k.add("legend_console", g_prism(rounded_rect(*LG.CONSOLE["size"], 0.009), 0.004, 0.0052), Mp)
    lay_sheet("interior_legend_console", Mp, LG.CONSOLE["size"])
    z = 0.0052
    for sx in (-1, 1):
        for sy in (-1, 0, 1):
            k.add("nut", g_bolt(0.003, 0.002), Mp @ xf((sx * (pw / 2 - 0.006), sy * (ph / 2 - 0.008), 0.004)))
    # top row: four guarded toggles (ignition, pumps, fans, lights) and the starter button
    ty = LG.TOGGLE_Y
    for j, x in enumerate(LG.TOGGLE_X):
        c_toggle(k, Mp @ xf((x, ty, z)), lean=(18, -18, 18, 18)[j])
        c_guard(k, Mp @ xf((x - 0.018, ty, z)))
    c_guard(k, Mp @ xf((LG.TOGGLE_X[-1] + 0.018, ty, z)))
    k.add("nut", g_rev([(0.0, 0.019), (0.006, 0.019), (0.009, 0.0165), (0.009, 0.0135), (0.003, 0.0135)], 24), Mp @ xf((*LG.STARTER, z)))
    k.add("caliper", g_rev([(0.002, 0.0125), (0.0075, 0.0125), (0.0095, 0.010), (0.0100, 0.0)], 20), Mp @ xf((*LG.STARTER, z)))
    # two rows of push buttons
    caps = ("caliper", "nut", "nut", "metal", "black", "nut", "caliper", "nut", "light_rain", "metal")
    for row, y in enumerate(LG.BUTTON_Y):
        for j, x in enumerate(LG.BUTTON_X):
            c_button(k, Mp @ xf((x, y, z)), r=0.0088, cap=caps[row * 5 + j])
    # three rotaries (maps): fluted knobs over tick rings
    for x, turn in zip(LG.ROTARY_X, (-60, 30, 90)):
        c_rotary(k, Mp @ xf((x, LG.ROTARY_Y, z)), r=0.0145, turn=turn)
    # the extinguisher's and the master switch's pull handles, in a recessed plate
    k.add("nut", g_prism(rounded_rect(0.19, 0.062, 0.010), 0.0, 0.002, bevel=0.0008), Mp @ xf((0, LG.PULL_Y, z)))
    for j, x in enumerate(LG.PULL_X):
        c_pull(k, Mp @ xf((x, LG.PULL_Y, z + 0.002)), colour=("caliper", "nut")[j])
    k.add("screen", g_box((0.012, 0.012, 0.002), 0.002), Mp @ xf((0, LG.PULL_Y, z + 0.002)))   # the system's armed lamp
    # on the tunnel behind the console: brake-bias wheel on its stalk, and two anti-roll bar levers in a gate
    # a foam pad for the driver's knee on the console's flank
    k.add("black", g_box((0.022, 0.19, 0.13), 0.009), xf((x1 + 0.008, dy - 0.445, 0.565)), angle=50)
    Mb = xf((0.035, 0.04 + dy, TUNNEL_Z))
    k.add("nut", g_prism(rounded_rect(0.11, 0.17, 0.012), 0.0, 0.004, bevel=0.001), Mb)
    for j, x in enumerate((-0.028, 0.028)):
        k.add("black", g_box((0.008, 0.11, 0.002)), Mb @ xf((x, 0.0, 0.0042)))
        lean = (-22, 14)[j]
        Ml = Mb @ xf((x, 0.0, 0.0)) @ xf(R=rot("x", lean))
        k.add("nut", g_box((0.005, 0.011, 0.105), 0.0015), Ml @ xf((0, 0, 0.052)))
        k.add(("caliper", "black")[j], g_rev([(0.0, 0.0), (0.002, 0.008), (0.012, 0.0105), (0.028, 0.0105), (0.034, 0.007), (0.035, 0.0)], 14), Ml @ xf((0, 0, 0.10)))
    Mw = frame((0.035, -0.115 + dy, TUNNEL_Z + 0.055), (0, 0.5, 0.86), (1, 0, 0))
    k.add("nut", g_cyl(0.006, 0.06, 10, z0=-0.058), Mw)
    k.add("black", g_rev([(0.0, 0.0), (0.0, 0.026), (0.003, 0.030), (0.017, 0.030), (0.020, 0.026), (0.020, 0.0)], 40, flute=(14, 0.0035, 0.002, 0.018)), Mw, angle=50)
    k.add("caliper", g_cyl(0.011, 0.003, 14, bevel=0.001, z0=0.020), Mw)


# ---------------------------------------------------------------------------------------------------------------
# Seat: a carbon shell as one smooth surface S(u, v), its pads and the harness laid on that surface
# ---------------------------------------------------------------------------------------------------------------
# Stations along the spine, from the pan's front lip to the head rest's top: (y, z) of the centre line, a the flat
# half-width, w the half-width at the turn-up, d how far the side wings stand off the surface, flare their lean out
# (drawn from an origin of their own: SEAT_AT places them in the cabin)
SEAT_STATIONS = [
    (-0.240, 0.178, 0.150, 0.205, 0.015, 0.000),
    (-0.195, 0.222, 0.155, 0.212, 0.045, 0.004),
    (-0.020, 0.196, 0.150, 0.215, 0.085, 0.010),
    (0.165, 0.166, 0.140, 0.212, 0.165, 0.014),
    (0.272, 0.186, 0.135, 0.208, 0.190, 0.014),
    (0.322, 0.300, 0.130, 0.204, 0.165, 0.012),
    (0.372, 0.500, 0.130, 0.212, 0.125, 0.012),
    (0.408, 0.660, 0.150, 0.240, 0.140, 0.016),
    (0.418, 0.780, 0.140, 0.236, 0.125, 0.014),
    (0.398, 0.862, 0.100, 0.172, 0.150, 0.010),
    (0.350, 0.930, 0.088, 0.152, 0.265, 0.008),
    (0.330, 1.000, 0.088, 0.152, 0.275, 0.008),
    (0.324, 1.058, 0.084, 0.148, 0.225, 0.006),
    (0.338, 1.090, 0.070, 0.128, 0.090, 0.002),
]
SEAT_SHELL_T = 0.011


def _cr(P, t):
    """Catmull-Rom through P[k, ...] at the continuous index t"""
    k = len(P)
    t = float(np.clip(t, 0.0, k - 1))
    i = min(int(math.floor(t)), k - 2)
    f = t - i
    p1, p2 = P[i], P[i + 1]
    p0 = P[i - 1] if i > 0 else 2 * p1 - p2
    p3 = P[i + 2] if i + 2 < k else 2 * p2 - p1
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


class Seat:
    def __init__(self, x):
        st = np.array(SEAT_STATIONS)
        st[:, 0] += SEAT_AT[0]
        st[:, 1] += SEAT_AT[1]
        spine = st[:, :2]
        k = len(st)
        net = np.zeros((k, 9, 3))
        for i in range(k):
            t = _unit(spine[min(i + 1, k - 1)] - spine[max(i - 1, 0)])
            n = np.array([-t[1], t[0]])            # towards the occupant
            y, z, a, w, d, fl = st[i]
            for j, (lat, off) in enumerate(((-(w + fl), d), (-w, 0.24 * d), (-a, 0.0), (-a / 2, 0.0), (0.0, 0.0), (a / 2, 0.0), (a, 0.0), (w, 0.24 * d), (w + fl, d))):
                net[i, j] = (x + lat, y + n[0] * off, z + n[1] * off)
        self.net, self.x = net, x
        self.nu, self.nv = k - 1, 8
        self.pads = []

    def S(self, u, v):
        rows = np.array([_cr(self.net[i], v) for i in range(len(self.net))])
        return _cr(rows, u)

    def normal(self, u, v, e=0.02):
        du = self.S(min(u + e, self.nu), v) - self.S(max(u - e, 0), v)
        dv = self.S(u, min(v + e, self.nv)) - self.S(u, max(v - e, 0))
        n = _unit(np.cross(dv, du))
        return n

    def frame(self, u, v, lift=0.0):
        """4x4 on the surface: +Z out towards the occupant, +X across the seat, +Y up the spine"""
        n = self.normal(u, v)
        dv = self.S(u, min(v + 0.02, self.nv)) - self.S(u, max(v - 0.02, 0))
        return frame(self.S(u, v) + n * lift, n, dv)

    def pad_height(self, u, v):
        h = 0.0
        for (u0, u1, v0, v1, ph) in self.pads:
            if u0 < u < u1 and v0 < v < v1:
                h = max(h, self._dome((u - u0) / (u1 - u0), (v - v0) / (v1 - v0), ph))
        return h

    @staticmethod
    def _dome(su, sv, h):
        e = lambda t: (1.0 - abs(2 * t - 1) ** 4) ** 0.5
        return (h + 0.003) * e(su) * e(sv) - 0.003

    def shell(self, per_u=3, per_v=4):
        us = np.linspace(0, self.nu, self.nu * per_u + 1)
        vs = np.linspace(0, self.nv, self.nv * per_v + 1)
        P = np.array([[self.S(u, v) for v in vs] for u in us])
        N = np.array([[self.normal(u, v) for v in vs] for u in us])
        return g_shell(P, N, SEAT_SHELL_T)

    def pad(self, u0, u1, v0, v1, h, nu=11, nv=9):
        self.pads.append((u0, u1, v0, v1, h))
        P = np.zeros((nu, nv, 3))
        for i, su in enumerate(np.linspace(0, 1, nu)):
            for j, sv in enumerate(np.linspace(0, 1, nv)):
                u, v = u0 + (u1 - u0) * su, v0 + (v1 - v0) * sv
                P[i, j] = self.S(u, v) + self.normal(u, v) * self._dome(su, sv, h)
        return g_grid(P)

    def path(self, uv, lift=0.004, n=24):
        """Points and normals along a line on the surface through the (u, v) knots, riding over the pads"""
        uv = catmull(np.asarray(uv, dtype=float), max(2, n // max(len(uv) - 1, 1)))
        P, N = [], []
        for u, v in uv:
            nn = self.normal(u, v)
            P.append(self.S(u, v) + nn * (self.pad_height(u, v) + lift))
            N.append(nn)
        return np.array(P), np.array(N)


def g_shell(P, N, t):
    """A grid surface P[nu, nv] thickened by t against its normals N, its edge closed"""
    nu, nv = P.shape[:2]
    V0, F0 = g_grid(P)
    V1 = (P - N * t).reshape(-1, 3)
    n = len(V0)
    F = list(F0) + [tuple(i + n for i in reversed(f)) for f in F0]
    border = [(0, j) for j in range(nv)] + [(i, nv - 1) for i in range(1, nu)] + [(nu - 1, j) for j in range(nv - 2, -1, -1)] + [(i, 0) for i in range(nu - 2, 0, -1)]
    idx = [i * nv + j for i, j in border]
    for a, b in zip(idx, idx[1:] + idx[:1]):
        F.append((a, b, b + n, a + n))
    return np.concatenate([V0, V1]), F


def c_slot(k, M, w=0.082, h=0.020):
    """A belt slot's trim: a black frame on the shell"""
    k.add("black", g_prism(rounded_rect(w + 0.016, h + 0.016, 0.012, n=4), -0.004, 0.005, bevel=0.002), M)
    k.add("seat", g_prism(rounded_rect(w, h, 0.008, n=3), 0.0, 0.0056), M)


def c_adjuster(k, M, w=0.058):
    """A harness adjuster: a three-bar slide with its pull tab"""
    k.add("nut", g_prism(rounded_rect(w + 0.018, 0.040, 0.006), 0.0, 0.005, bevel=0.0015), M)
    k.add("nut", g_box((w + 0.006, 0.007, 0.0035), 0.0012), M @ xf((0, 0.0, 0.006)))
    k.add("belt", g_box((w - 0.004, 0.012, 0.002)), M @ xf((0, -0.011, 0.0052)))
    k.add("belt", g_box((w - 0.004, 0.012, 0.002)), M @ xf((0, 0.011, 0.0052)))


def build_seat(k, v1, fit):
    DX = v1.DRIVER_X
    k.group = "seat"
    s = Seat(DX)
    k.add("interior", s.shell(), angle=60)
    # pads: two thigh cushions with the sub straps' channel between them, lumbar and back, wings, the head's surround
    for (u0, u1, v0, v1_, h, nu, nv) in (
            (0.55, 3.45, 2.02, 3.86, 0.020, 13, 7), (0.55, 3.45, 4.14, 5.98, 0.020, 13, 7),
            (4.45, 6.30, 2.15, 5.85, 0.018, 9, 11), (6.42, 8.35, 2.10, 5.90, 0.018, 9, 11),
            (2.55, 4.6, 0.25, 1.55, 0.010, 9, 6), (2.55, 4.6, 6.45, 7.75, 0.010, 9, 6),
            (6.55, 8.40, 0.22, 1.60, 0.012, 8, 6), (6.55, 8.40, 6.40, 7.78, 0.012, 8, 6),
            (9.55, 12.65, 2.25, 5.75, 0.020, 11, 9),
            (9.65, 12.55, 0.18, 1.62, 0.016, 11, 7), (9.65, 12.55, 6.38, 7.82, 0.016, 11, 7)):
        k.add("seat", s.pad(u0, u1, v0, v1_, h, nu, nv), angle=60)
    # ---- seat mounts: floor rails, side brackets bolted to the shell, cross tubes
    k.group = "seat mounts"
    sy, sz = SEAT_AT
    for sgn in (-1, 1):
        xr = DX + sgn * 0.205
        k.add("nut", g_box((0.040, 0.54, 0.020), 0.003), xf((xr, sy + 0.08, FLOOR_Z + 0.010)))
        k.add("black", g_box((0.018, 0.50, 0.004)), xf((xr, sy + 0.08, FLOOR_Z + 0.0205)))
        for y in (-0.16, 0.0, 0.16, 0.32):
            k.add("nut", g_bolt(0.0045, 0.003), xf((xr + sgn * 0.013, sy + y, FLOOR_Z + 0.020)))
        xb = DX + sgn * 0.250
        plate = [(-0.11, FLOOR_Z + 0.020 - sz), (0.33, FLOOR_Z + 0.020 - sz), (0.33, 0.275), (0.27, 0.335), (0.19, 0.335), (0.10, 0.262), (-0.02, 0.232), (-0.11, 0.165)]
        k.add("nut", g_prism([(y + sy, z + sz) for y, z in plate], xb - 0.003, xb + 0.003, bevel=0.001), xf(R=YZ))
        k.add("nut", g_box((0.050, 0.44, 0.006), 0.001), xf((xb - sgn * 0.022, sy + 0.11, FLOOR_Z + 0.023)))   # the bracket's foot
        Mo = xf((xb + sgn * 0.003, sy, sz), rot("y", sgn * 90))
        for (y, z) in ((0.01, 0.208), (0.13, 0.238), (0.25, 0.300)):
            k.add("nut", g_bolt(0.006, 0.004), Mo @ xf((-sgn * z, y, 0.0)))
        for (y, z, r) in ((0.06, 0.168, 0.016), (0.20, 0.190, 0.020), (0.285, 0.215, 0.014)):   # lightening holes, flanged
            k.add("black", g_rev([(0.0, r), (0.0008, r), (0.0008, 0.0)], 14), Mo @ xf((-sgn * z, y, 0.0)))
            k.add("nut", g_rev([(0.0, r + 0.004), (0.0016, r + 0.003), (0.0016, r), (0.0, r)], 14), Mo @ xf((-sgn * z, y, 0.0)))
    for y in (-0.08, 0.305):
        k.add("nut", g_tube([(DX - 0.25, sy + y, FLOOR_Z + 0.040), (DX + 0.25, sy + y, FLOOR_Z + 0.040)], 0.011, 10))
    # ---- harness: six points on a cam-lock buckle lying on the cushion
    k.group = "harness"
    bu, bv = 3.05, 4.0
    Mb = s.frame(bu, bv, lift=0.014)
    for sgn in (-1, 1):
        # shoulder strap: from its slot down the back to the buckle; behind the slot back to the harness bar
        v_top = 4 + sgn * 1.05
        P, N = s.path([(8.72, v_top), (7.6, 4 + sgn * 1.0), (6.0, 4 + sgn * 0.86), (4.6, 4 + sgn * 0.62), (3.9, 4 + sgn * 0.40), (3.42, 4 + sgn * 0.22)], lift=0.005, n=40)
        k.add("belt", g_ribbon(P, N, 0.068, 0.003))
        c_slot(k, s.frame(8.72, v_top, lift=0.0), w=0.082)
        c_adjuster(k, frame(*[(P[14] + N[14] * 0.002), N[14], np.cross(P[15] - P[13], N[14])]), w=0.068)
        back = s.S(8.72, v_top) - s.normal(8.72, v_top) * 0.02
        bar = _v(back[0], HOOP_Y - 0.002, 0.745)
        tail = [back + s.normal(8.72, v_top) * 0.03, back, (back + bar) / 2 + _v(0, 0, 0.004), bar + _v(0, -0.018, 0.016), bar + _v(0, 0.0, 0.026), bar + _v(0, 0.026, 0.004),
                bar + _v(0, 0.004, -0.026), bar + _v(0, -0.03, -0.012)]
        k.add("belt", g_ribbon(catmull(tail, 5), np.cross(np.gradient(catmull(tail, 5), axis=0), _v(1, 0, 0)), 0.068, 0.003))
        # lap strap: from the buckle over the hip bolster's inside to its slot, then down to the floor anchor
        v_slot = 4 + sgn * 3.25
        P, N = s.path([(bu + 0.05, 4 + sgn * 0.32), (bu + 0.12, 4 + sgn * 1.2), (bu + 0.2, 4 + sgn * 2.2), (bu + 0.28, 4 + sgn * 2.9), (bu + 0.32, v_slot)], lift=0.005, n=24)
        k.add("belt", g_ribbon(P, N, 0.074, 0.003))
        c_slot(k, s.frame(bu + 0.32, v_slot) @ xf(R=rot("z", 90)), w=0.088)
        c_adjuster(k, frame(*[(P[10] + N[10] * 0.002), N[10], np.cross(P[11] - P[9], N[10])]), w=0.074)
        out = s.S(bu + 0.32, v_slot) - s.normal(bu + 0.32, v_slot) * (SEAT_SHELL_T + 0.004)
        anchor = _v(DX + sgn * 0.292, sy + 0.345, FLOOR_Z + 0.03)
        run = [out + s.normal(bu + 0.32, v_slot) * 0.02, out, out + _v(sgn * 0.012, 0.03, -0.03), anchor + _v(0, -0.02, 0.05), anchor]
        pts = catmull(run, 4)
        k.add("belt", g_ribbon(pts, np.cross(np.gradient(pts, axis=0), _v(0, 1, 0.4)), 0.074, 0.003))
        k.add("nut", g_prism(rounded_rect(0.05, 0.065, 0.012), -0.003, 0.003, bevel=0.001), frame(anchor + _v(0, 0.004, -0.008), (sgn, 0, 0), (0, 1, 0)))
        k.add("nut", g_bolt(0.008, 0.006), frame(anchor + _v(sgn * 0.003, 0.004, -0.018), (sgn, 0, 0)))
        # sub strap: from the buckle forward into the channel between the thigh pads, through the pan
        P, N = s.path([(bu - 0.08, 4 + sgn * 0.20), (2.75, 4 + sgn * 0.26), (2.45, 4 + sgn * 0.27), (2.18, 4 + sgn * 0.27)], lift=0.004, n=12)
        k.add("belt", g_ribbon(P, N, 0.046, 0.003))
        c_slot(k, s.frame(2.15, 4 + sgn * 0.27), w=0.054, h=0.016)
    # the buckle: a cam-lock body with its release wings, and five tongues
    k.add("nut", g_rev([(0.0, 0.030), (0.002, 0.034), (0.014, 0.034), (0.017, 0.031), (0.019, 0.022), (0.019, 0.0)], 28), Mb)
    k.add("black", g_rev([(0.019, 0.022), (0.023, 0.021), (0.027, 0.017), (0.028, 0.0)], 24, flute=(3, 0.0045, 0.02, 0.03)), Mb, angle=50)
    k.add("caliper", g_cyl(0.007, 0.002, 12, z0=0.0282), Mb)
    for deg in (38, 142, 180, 244, 296, 0):
        if deg == 0:
            continue
        k.add("nut", g_prism(rounded_rect(0.030, 0.034, 0.005), 0.004, 0.0075, bevel=0.001), Mb @ xf(R=rot("z", deg)) @ xf((0, 0.044, 0)))
    return s


# ---------------------------------------------------------------------------------------------------------------
# Driver's area: the carbon footwell plate, the pedal box (throttle, brake) and the footrest
# ---------------------------------------------------------------------------------------------------------------
def _helix(a, b, r, turns, per=10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    M = frame(a, b - a)
    L = np.linalg.norm(b - a)
    t = np.linspace(0, 1, int(turns * per) + 1)
    return tf(M, np.stack([r * np.cos(2 * math.pi * turns * t), r * np.sin(2 * math.pi * turns * t), L * t], axis=1))


def build_pedals(k, v1):
    DX = v1.DRIVER_X
    k.group = "pedal box + footwell"
    z0 = FLOOR_Z
    py = PEDAL_Y
    # footwell plate: gloss carbon with grip strips and a heel bar
    k.add("carbon", g_prism(rounded_rect(0.50, 0.74, 0.03), 0.0, 0.005, bevel=0.0015), xf((DX + 0.01, py + 0.15, z0)))
    for j in range(7):
        k.add("black", g_box((0.36, 0.022, 0.0016)), xf((DX + 0.01, py + 0.205 + 0.05 * j, z0 + 0.0056)))
    for sx in (-1, 1):
        for y in (-0.195, 0.035, 0.265, 0.495):
            k.add("nut", g_bolt(0.004, 0.0025), xf((DX + 0.01 + sx * 0.235, py + y, z0 + 0.005)))
    k.add("nut", g_tube([(DX - 0.19, py + 0.16, z0 + 0.024), (DX + 0.21, py + 0.16, z0 + 0.024)], 0.010, 10))
    for x in (DX - 0.19, DX + 0.21):
        k.add("nut", g_box((0.012, 0.03, 0.03), 0.003), xf((x, py + 0.16, z0 + 0.018)))
    # pedal box base: a machined tray with side rails
    k.add("nut", g_prism(rounded_rect(0.36, 0.30, 0.012), 0.005, 0.013, bevel=0.002), xf((DX - 0.035, py - 0.045, z0)))
    for x in (DX - 0.205, DX + 0.135):
        k.add("nut", g_box((0.010, 0.29, 0.035), 0.002), xf((x, py - 0.045, z0 + 0.028)))
    lean = 14.0

    def pedal(x, pad_w, pad_h, arm, pad_mat, ribs):
        M = xf((x, py, z0 + 0.036), rot("x", -lean))    # +Z up the arm, leaning back towards the driver
        for sx in (-1, 1):   # pivot lugs and the pin through them
            k.add("nut", g_prism([(-0.016, -0.023), (0.016, -0.023), (0.016, 0.004), (0.008, 0.016), (-0.008, 0.016), (-0.016, 0.004)], -0.003, 0.003, bevel=0.001),
                  xf((x + sx * 0.017, py, z0 + 0.036), YZ))
        k.add("metal", g_cyl(0.0055, 0.050, 10, bevel=0.001, z0=-0.025), xf((x, py, z0 + 0.036), rot("y", 90)))
        # the arm: an I-section blade, pocketed
        k.add("nut", g_prism([(-0.011, 0.0), (0.011, 0.0), (0.008, arm), (-0.008, arm)], -0.006, 0.006, bevel=0.002), M @ xf(R=rot("x", 90) @ rot("z", 0)))
        k.add("black", g_box((0.0125, 0.008, arm * 0.62), 0.003), M @ xf((0, 0, arm * 0.47)))
        # the pad: a plate with raised grip bars, cranked to face the foot
        Mp = M @ xf((0, 0.012, arm), rot("x", -8))
        k.add(pad_mat, g_prism(rounded_rect(pad_w, pad_h, 0.008), -0.004, 0.004, bevel=0.0015), Mp @ xf(R=rot("x", 90)))
        for j in range(ribs):
            zz = -pad_h / 2 + pad_h * (j + 0.5) / ribs
            k.add("metal", g_box((pad_w - 0.008, 0.0035, 0.005), 0.0012), Mp @ xf((0, 0.0052, zz)))
        return M

    # throttle: long pad, return spring and position sensor
    Mt = pedal(DX - 0.115, 0.052, 0.150, 0.215, "nut", 9)
    a, b = tf(Mt, [(0, -0.008, 0.11)])[0], _v(DX - 0.115, py - 0.115, z0 + 0.06)
    k.add("metal", g_tube(_helix(a, b, 0.008, 9, per=8), 0.0013, 5))
    k.add("nut", g_box((0.03, 0.02, 0.05), 0.003), xf((DX - 0.115, py - 0.125, z0 + 0.038)))
    k.add("black", g_box((0.034, 0.03, 0.026), 0.004), xf((DX - 0.155, py, z0 + 0.036)))
    k.add("black", g_tube(fillet_path([(DX - 0.172, py, z0 + 0.036), (DX - 0.20, py, z0 + 0.036), (DX - 0.20, py - 0.14, z0 + 0.02)], 0.02, 3), 0.004, 6))
    # brake: wide pad, pushrod to the balance bar, two master cylinders with their reservoirs
    Mbk = pedal(DX + 0.03, 0.082, 0.095, 0.235, "nut", 6)
    rod_a = tf(Mbk, [(0, -0.008, 0.125)])[0]
    bar_c = _v(DX + 0.03, py - 0.085, rod_a[2] - 0.006)
    k.add("metal", g_tube([rod_a, bar_c], 0.006, 8))
    k.add("nut", g_cyl(0.008, 0.094, 10, bevel=0.0015, z0=-0.047), xf(bar_c, rot("y", 90)))
    k.add("black", g_cyl(0.012, 0.016, 12, bevel=0.002, z0=-0.008), xf(bar_c, rot("y", 90)))
    for sx in (-1, 1):
        c0 = bar_c + _v(sx * 0.034, 0, 0)
        k.add("metal", g_tube([c0, c0 + _v(0, -0.03, 0)], 0.004, 6))
        Mm = frame(c0 + _v(0, -0.03, 0), (0, -1, 0), (1, 0, 0))
        k.add("nut", g_rev([(0.0, 0.010), (0.004, 0.019), (0.012, 0.019), (0.014, 0.0165), (0.085, 0.0165), (0.089, 0.012), (0.105, 0.012), (0.105, 0.0)], 14), Mm)
        k.add("black", g_cyl(0.0205, 0.014, 14, bevel=0.002, z0=0.03), Mm)
        res = c0 + _v(0, -0.075, 0.03)
        k.add("nut", g_rev([(0.0, 0.0), (0.0, 0.015), (0.045, 0.017), (0.045, 0.0)], 12), xf(res))
        k.add("caliper" if sx > 0 else "black", g_rev([(0.045, 0.019), (0.057, 0.019), (0.059, 0.016), (0.059, 0.0)], 12, flute=(12, 0.0012, 0.046, 0.057)), xf(res))
        k.add("black", g_tube(fillet_path([c0 + _v(0, -0.13, 0), c0 + _v(0, -0.15, 0), c0 + _v(sx * 0.02, -0.15, -0.10)], 0.012, 3), 0.004, 6))
    k.add("nut", g_box((0.11, 0.012, 0.085), 0.003), xf((DX + 0.03, py - 0.118, z0 + 0.10)))   # the cylinders' bulkhead plate
    # footrest: a ribbed plate on two struts, left of the brake
    Mf = xf((DX + 0.185, py - 0.03, z0 + 0.125), rot("x", -52))
    k.add("nut", g_prism(rounded_rect(0.095, 0.24, 0.012), -0.003, 0.003, bevel=0.001), Mf)
    for j in range(7):
        k.add("black", g_box((0.078, 0.014, 0.002)), Mf @ xf((0, -0.09 + 0.03 * j, 0.0036)))
    for y in (-0.07, 0.07):
        top = tf(Mf, [(0, y, -0.003)])[0]
        k.add("nut", g_tube([top, (top[0], top[1] - 0.015, z0 + 0.012)], 0.007, 8))


# ---------------------------------------------------------------------------------------------------------------
# Doors: carbon cards following the shell's inside, with pull straps and release loops
# ---------------------------------------------------------------------------------------------------------------
def build_doors(k, fit):
    k.group = "door cards"
    ys = np.linspace(-0.93, BULKHEAD_Y - 0.01, 22)
    for sgn in (1, -1):
        sill = []
        for y in ys:   # the window's foot: where the glass starts up the side
            zt = 0.86
            for z in np.arange(0.74, 1.0, 0.01):
                loc, i = fit.cast((sgn * 0.3, y, z), (sgn, 0, 0))
                if loc is not None and fit.glass[i]:
                    zt = z - 0.02
                    break
            sill.append(zt)
        sill = np.minimum(np.array(sill), 0.90)
        sill = np.convolve(np.r_[sill[0], sill, sill[-1]], [0.25, 0.5, 0.25], mode="valid")
        nz = 10
        P = np.zeros((len(ys), nz, 3))
        for i, y in enumerate(ys):
            for j, z in enumerate(np.linspace(0.185, sill[i], nz)):
                x = min(abs(fit.side_x(y, z, sgn)) - 0.036, 0.905)
                P[i, j] = (sgn * x, y, z)
        for j in range(nz):   # fair the card along the car
            P[:, j, 0] = np.convolve(np.r_[P[0, j, 0], P[:, j, 0], P[-1, j, 0]], [0.25, 0.5, 0.25], mode="valid")
        P = fit.clamp(P.reshape(-1, 3), 0.03).reshape(P.shape)
        N = np.zeros_like(P)
        N[..., 0] = -sgn
        V, F = g_shell(P, N, -0.008)
        k.add("interior", (V, F), angle=50)

        def on_card(y, z, lift=0.0):
            i = float(np.interp(y, ys, np.arange(len(ys))))
            zt = float(np.interp(y, ys, sill))
            j = (z - 0.185) / (zt - 0.185) * (nz - 1)
            i0, j0 = min(int(i), len(ys) - 2), min(max(int(j), 0), nz - 2)
            fi, fj = i - i0, j - j0
            p = (P[i0, j0] * (1 - fi) * (1 - fj) + P[i0 + 1, j0] * fi * (1 - fj) + P[i0, j0 + 1] * (1 - fi) * fj + P[i0 + 1, j0 + 1] * fi * fj)
            return p + _v(-sgn * (0.008 + lift), 0, 0)

        def card_frame(y, z, lift=0.0):
            return frame(on_card(y, z, lift), (-sgn, 0, 0), (0, 1, 0))     # +Z into the cabin, +X rearwards

        # a pressed swage along the card and a gloss kick panel low down
        for z, h in ((0.56, 0.05),):
            pts = [on_card(y, z, 0.0) for y in np.linspace(-0.60, 0.62, 13)]
            k.add("interior", g_ribbon(pts, _v(-sgn, 0, 0), h, 0.014), angle=50)
        k.add("carbon", g_prism(rounded_rect(1.05, 0.13, 0.02), -0.004, 0.003, bevel=0.001), card_frame(0.0, 0.30) @ xf(R=rot("z", 0)))
        # the pull strap: webbing bowed off the card between two bolted plates
        ya, yb, zs = 0.10, 0.36, 0.70
        a, b = on_card(ya, zs, 0.004), on_card(yb, zs, 0.004)
        bow = [a + _v(0, -0.03, 0), a, a + (b - a) * 0.2 + _v(-sgn * 0.026, 0, 0), (a + b) / 2 + _v(-sgn * 0.040, 0, 0), a + (b - a) * 0.8 + _v(-sgn * 0.026, 0, 0), b, b + _v(0, 0.03, 0)]
        pts = catmull(bow, 5)
        k.add("belt", g_ribbon(pts, np.cross(np.gradient(pts, axis=0), _v(0, 0, 1)), 0.034, 0.003))
        for y in (ya - 0.012, yb + 0.012):
            Mq = card_frame(y, zs, 0.004)
            k.add("nut", g_prism(rounded_rect(0.046, 0.046, 0.008), 0.0, 0.004, bevel=0.001), Mq)
            for q in (-0.012, 0.012):
                k.add("nut", g_bolt(0.004, 0.003), Mq @ xf((q, 0, 0.004)))
        if sgn > 0:   # a foam pad for the driver's knee
            k.add("black", g_prism(rounded_rect(0.20, 0.13, 0.03), 0.0, 0.020, bevel=0.008, segs=2), card_frame(-0.07, 0.565), angle=50)
        # the door release: a cable loop in a guide by the front edge
        Mr = card_frame(-0.16, 0.66)
        k.add("nut", g_prism(rounded_rect(0.07, 0.035, 0.008), 0.0, 0.006, bevel=0.0015), Mr)
        loop = [(0.028 * math.cos(t) + 0.05, 0.0, 0.016 + 0.014 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
        k.add("caliper", g_tube(loop, 0.0038, 8, closed=True), Mr)
        # quarter-turn fasteners round the card
        for (y, z) in ((-0.64, 0.24), (-0.30, 0.215), (0.10, 0.215), (0.48, 0.215), (0.74, 0.24), (-0.64, 0.50), (0.74, 0.50), (-0.62, 0.76), (-0.25, 0.80), (0.15, 0.80), (0.50, 0.80),
                       (0.74, 0.78)):
            z = min(z, float(np.interp(y, ys, sill)) - 0.03)
            k.add("nut", g_rev([(0.0, 0.0085), (0.0015, 0.0085), (0.003, 0.006), (0.003, 0.0)], 12), card_frame(y, z))
            k.add("black", g_box((0.009, 0.0016, 0.001)), card_frame(y, z) @ xf((0, 0, 0.0032), rot("z", 37.0 * (y + z) * 20)))


# ---------------------------------------------------------------------------------------------------------------
# Cage: tubes bent to the shell's inside, gussets at the joints, padding by the driver's head, the window net
# ---------------------------------------------------------------------------------------------------------------
def _densify(P, step=0.10):
    P = np.asarray(P, dtype=float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        m = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        for j in range(1, m + 1):
            out.append(a + (b - a) * j / m)
    return np.array(out)


def _simplify(P, tol=0.0015):
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b = out[-1], P[i + 1]
        t = _unit(b - a)
        if np.linalg.norm((P[i] - a) - (P[i] - a).dot(t) * t) > tol:
            out.append(P[i])
    out.append(P[-1])
    return np.array(out)


def _at_z(P, z):
    """The point of a path at height z"""
    for a, b in zip(P[:-1], P[1:]):
        if (a[2] - z) * (b[2] - z) <= 0 and abs(a[2] - b[2]) > 1e-9:
            return a + (b - a) * (z - a[2]) / (b[2] - a[2])
    return P[-1]


def c_gusset(k, J, d1, d2, leg=0.115, t=0.004):
    """A flat gusset in the plane of two tubes meeting at J, its free edge cut in an arc"""
    d1, d2 = _unit(d1), _unit(d2)
    zz = _unit(np.cross(d1, d2))
    yy = np.cross(zz, d1)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = d1, yy, zz, J
    b = np.array([d2.dot(d1), d2.dot(yy)]) * leg
    a = np.array([leg, 0.0])
    ctr = (a + b) * 0.92
    r = np.linalg.norm(a - ctr)
    a0, a1 = math.atan2(a[1] - ctr[1], a[0] - ctr[0]), math.atan2(b[1] - ctr[1], b[0] - ctr[0])
    if a1 > a0:
        a1 -= 2 * math.pi
    arc = [(ctr[0] + r * math.cos(t_), ctr[1] + r * math.sin(t_)) for t_ in np.linspace(a0, a1, 7)]
    k.add("cage", g_prism([(0.0, 0.0)] + arc, -t / 2, t / 2, bevel=0.001), M)


def build_cage(k, v1, fit):
    k.group = "cage"
    r = TUBE_R
    clear = r + 0.024
    segs = 12

    def bent(pts, fillet=0.085):
        """A tube through pts, brought inside the shell and faired: the shell's inside steps at each pane's edge, and a
        tube that followed every step would wander"""
        P = fit.clamp(_densify(pts, 0.09), clear)
        for _ in range(3):
            P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
        return fillet_path(_simplify(P, 0.003), fillet, 5)

    def tube(P, rr=r):
        k.add("cage", g_tube(P, rr, segs), angle=60)

    paths = {}
    for sgn in (1, -1):
        s = sgn
        # up the door's hinge post, along the A-pillar and back under the roof's edge (drawn just outside the shell
        # there, for `bent` to bring in against it)
        a = bent([(s * 0.80, -0.66, 0.185), (s * 0.775, -0.62, 0.74), (s * 0.73, -0.38, 0.90), (s * 0.67, -0.18, 1.03), (s * 0.62, -0.03, 1.115), (s * 0.60, 0.12, 1.15),
                  (s * 0.60, HOOP_Y, 1.14)])
        paths[("a", s)] = a
        tube(a)
        for z0, z1 in ((0.24, 0.68), (0.66, 0.26)):
            tube(np.array([(s * 0.80, -0.615, z0), (s * 0.80, HOOP_Y - 0.015, z1)]))
        tube(fit.clamp(np.array([(s * 0.66, HOOP_Y, 1.06), (s * 0.66, 1.40, 0.80)]), clear), 0.019)
        # the rear X the concept shows under the rear window: from the hoop's shoulder to the far side's rear foot
        tube(fit.clamp(np.array([(s * 0.44, HOOP_Y + 0.02, 1.125), (-s * 0.47, 1.42, 0.81)]), clear), 0.019)
        # door X: plates either side of the crossing
        for dx in (-0.0225, 0.0225):
            k.add("cage", g_prism(smooth_outline([(-0.085, 0.0), (0.0, 0.034), (0.085, 0.0), (0.0, -0.034)], 3), -0.002, 0.002),
                  xf((s * 0.80 + dx, (HOOP_Y - 0.015 - 0.615) / 2, 0.46), YZ))
    hy = HOOP_Y
    hoop = bent([(0.80, hy, 0.185), (0.76, hy, 0.70), (0.70, hy, 1.02), (0.60, hy, 1.14), (-0.60, hy, 1.14), (-0.70, hy, 1.02), (-0.76, hy, 0.70),
                 (-0.80, hy, 0.185)], 0.10)
    tube(hoop)
    top_l, top_r = paths[("a", 1)][-1], paths[("a", -1)][-1]
    hdr_l, hdr_r = (min(paths[("a", s)], key=lambda p: abs(p[1] - HEADER_Y) + (0 if p[2] > 1.0 else 9)) for s in (1, -1))

    def under_roof(a, b, n=9):
        """From a to b close under the roof: a straight tube between the roof's edges would hang a hand's width
        under its crown, at the driver's eye level"""
        P = [a + (b - a) * t for t in np.linspace(0, 1, n)]
        for p in P[1:-1]:
            p[2] = max(p[2], fit.roof_z(p[0], p[1]) - clear - 0.006)
        return catmull(np.array(P), 4)

    tube(under_roof(hdr_l, hdr_r))                                          # header
    tube(under_roof(hdr_l, top_r), 0.019)                                   # roof diagonal
    tube(np.array([(0.775, -0.62, 0.70), (-0.775, -0.62, 0.70)]), 0.019)    # dash bar (inside the dash)
    hb_l, hb_r = _at_z(hoop[:len(hoop) // 2], 0.745), _at_z(hoop[len(hoop) // 2:], 0.745)
    tube(np.array([hb_l, hb_r]))                                            # harness bar
    tube(np.array([top_l, _at_z(hoop[len(hoop) // 2:], 0.22)]), 0.019)      # main hoop diagonal
    # foot plates on the sills
    for (x, y) in ((0.80, -0.66), (-0.80, -0.66), (0.80, HOOP_Y), (-0.80, HOOP_Y)):
        k.add("cage", g_box((0.11, 0.13, 0.006), 0.0015), xf((x, y, 0.193)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.add("nut", g_bolt(0.0055, 0.004), xf((x + sx * 0.040, y + sy * 0.050, 0.196)))
    # gussets
    for s, hdr, top in ((1, hdr_l, top_l), (-1, hdr_r, top_r)):
        c_gusset(k, hdr, (-s, 0, 0), top - hdr)
        c_gusset(k, top, (-s, 0, 0), hdr - top)
        hb = hb_l if s > 0 else hb_r
        c_gusset(k, hb, (-s, 0, 0), (0, 0, 1), leg=0.10)
        c_gusset(k, hb, (-s, 0, 0), (0, 0, -1), leg=0.10)
        leg = paths[("a", s)]
        c_gusset(k, _at_z(leg, 0.70), (0, 1, 0), (0, 0, -1), leg=0.10)
    c_gusset(k, top_l, (-1, 0, 0), _at_z(hoop[len(hoop) // 2:], 0.22) - top_l, leg=0.12)
    # padding by the driver's head: sleeves on the roof rail, the A-pillar's top, the header and the hoop's top
    k.group = "cage padding"
    a = paths[("a", 1)]
    runs = [np.array([p for p in a if p[1] > EYE[1] - 0.26 and p[2] > 1.0 and p[1] < HOOP_Y - 0.09]),
            np.array([p for p in hoop if 0.06 < p[0] < top_l[0] - 0.06 and p[2] > 1.0]),
            np.array([p for p in hoop[: len(hoop) // 2] if 0.80 < p[2] < top_l[2] - 0.07])]
    for run in runs:
        if len(run) < 2:
            continue
        k.add("black", g_tube(run, r + 0.014, 14), fit=0.004)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
        for sdist in np.arange(0.05, L[-1] - 0.03, 0.14):
            i = min(int(np.searchsorted(L, sdist, side="right") - 1), len(run) - 2)
            p = run[i] + (run[i + 1] - run[i]) * (sdist - L[i]) / (L[i + 1] - L[i])
            k.add("nut", g_cyl(r + 0.0152, 0.005, 14, z0=-0.0025), frame(p, run[i + 1] - run[i]), fit=0.002)
    return paths, hoop


def build_net(k, fit, paths, hoop):
    """The driver's window net: black webbing between a top rod under the roof rail and a bottom rod at the door's
    top. Black, with dark rods, so that through the tinted door glass it reads as a net and not as a pale grid"""
    k.group = "window net"
    a = paths[("a", 1)]
    yf = EYE[1] - 0.30     # the net's front edge: by the wheel, ahead of the driver's helmet
    rail = np.array([p for p in a if p[2] > 1.0 and p[1] > yf])
    tf_, tr_ = rail[0] + _v(0.022, 0.0, -0.034), rail[-1] + _v(0.022, -0.045, -0.034)
    bf_ = _v(fit.side_x(yf, 0.885) - 0.05, yf, 0.885)
    br_ = _at_z(hoop[: len(hoop) // 2], 0.885) + _v(-0.004, -0.03, 0)
    C = fit.clamp(np.array([tf_, tr_, br_, bf_]), 0.022)
    tf_, tr_, br_, bf_ = C
    nrm = _unit(np.cross(tr_ - tf_, bf_ - tf_))
    if nrm[0] < 0:
        nrm = -nrm

    def at(s, t):    # s along the car (0 front), t down the net (0 top)
        return (tf_ * (1 - s) + tr_ * s) * (1 - t) + (bf_ * (1 - s) + br_ * s) * t

    for rod, (p, q) in enumerate(((tf_, tr_), (bf_, br_))):
        d = _unit(q - p)
        k.add("cage", g_tube([p - d * 0.025, q + d * 0.025], 0.0055, 8))
        for e in (p - d * 0.025, q + d * 0.025):
            k.add("cage", g_rev([(-0.006, 0.0), (-0.005, 0.008), (0.005, 0.008), (0.006, 0.0)], 10), frame(e, d))
    nv_, nh_ = 8, 5
    for i in range(nv_):
        s = i / (nv_ - 1)
        w = 0.026 if i in (0, nv_ - 1) else 0.015
        pts = np.array([at(s, t) for t in np.linspace(-0.012, 1.012, 6)])
        k.add("black", g_ribbon(pts + nrm * 0.0012, nrm, w, 0.0022))
    for j in range(nh_):
        t = j / (nh_ - 1)
        w = 0.030 if j in (0, nh_ - 1) else 0.015
        pts = np.array([at(s, t) for s in np.linspace(0.0, 1.0, 8)])
        k.add("black", g_ribbon(pts - nrm * 0.0012, nrm, w, 0.0022))
    # the top rod hangs from the roof rail in three clips; the bottom rod sits in a spring latch with a pull tab
    for s in (0.08, 0.5, 0.92):
        p = at(s, 0.0)
        k.add("black", g_box((0.014, 0.022, 0.046), 0.003), frame(p + _v(-0.011, 0, 0.017), (0, 0, 1), (1, 0, 0)), fit=0.004)
    for s, tab in ((0.0, True), (1.0, False)):
        p = at(s, 1.0) + _unit(bf_ - br_) * (0.03 if s == 0 else -0.03)
        k.add("cage", g_box((0.026, 0.034, 0.03), 0.004), xf(p + _v(-0.004, 0, -0.004)), fit=0.004)
        if tab:
            pts = catmull([p + _v(-0.012, 0.0, -0.01), p + _v(-0.03, 0.01, -0.03), p + _v(-0.034, 0.02, -0.075), p + _v(-0.03, 0.025, -0.11)], 4)
            k.add("belt", g_ribbon(pts, np.cross(np.gradient(pts, axis=0), _v(0, 1, 0)), 0.026, 0.0025))


# ---------------------------------------------------------------------------------------------------------------
# Equipment: mirror, extinguisher, power box, the driver's air hose
# ---------------------------------------------------------------------------------------------------------------
def build_mirror(k, v1, fit):
    k.group = "mirror"
    c = _v(0.04, -0.30, 0.0)
    c[2] = min(1.06, fit.roof_z(c[0], c[1]) - 0.065)
    M = xf(c, rot("z", -13) @ rot("x", -96))     # +Z out of the glass: rearwards, turned to the driver, tipped down
    k.add("black", g_prism(rounded_rect(0.28, 0.070, 0.022, n=5), -0.020, 0.0, bevel=0.007, segs=2), M, fit=0.01, angle=50)
    k.add("black", g_prism(rounded_rect(0.28, 0.070, 0.022, n=5), 0.0, 0.004, bevel=0.0015), M, fit=0.01)
    # the glass: a node of its own (MIRROR_0, its extras say so), which the game shows the live rear view on
    V, F = g_prism(rounded_rect(0.264, 0.054, 0.015, n=5), 0.003, 0.0048)
    k.loose.append(v1.mesh_from("MIRROR_0", tf(M, V), F, k.pal["mirror"]))
    # the stalk: a ball joint on the housing's back, an arm straight up from it to a plate on the roof, all of it
    # behind the housing from the driver's eye (an arm reaching back towards the driver crossed the glass)
    back = tf(M, [(0, 0.0, -0.022)])[0]
    # (what is over it is the windscreen: the plate is bonded to the glass, square to it)
    loc, i = fit.cast((c[0], back[1] - 0.004, 0.62), (0, 0, 1))
    if loc is None:
        loc, i = fit.cast((c[0], c[1], 0.62), (0, 0, 1))
    nrm = np.array(fit.normals[i], float)
    up = _unit(-nrm if nrm[2] < 0 else nrm)
    foot = np.asarray(loc, float) - up * 0.0005
    k.add("nut", g_rev([(-0.012, 0.0), (-0.009, 0.009), (0.0, 0.0125), (0.009, 0.009), (0.012, 0.0)], 12), xf(back + _v(0, -0.004, 0.004)))
    k.add("black", g_tube(fillet_path([back + _v(0, -0.004, 0.004), back + _v(0, -0.004, 0.02), foot - up * 0.014, foot - up * 0.004], 0.008, 3), 0.007, 8))
    k.add("black", g_prism(rounded_rect(0.07, 0.05, 0.012), -0.006, 0.0, bevel=0.002), frame(foot, up, (1, 0, 0)))


def build_equipment(k, v1, seat, fit):
    DX = v1.DRIVER_X
    # ---- extinguisher: a bottle in a cradle on the passenger's floor, strapped down, its lines to the nozzles
    k.group = "extinguisher"
    ex, ey, ez, er = -0.50, -0.02, FLOOR_Z + 0.094, 0.066
    Mx = frame((ex, ey - 0.20, ez), (0, 1, 0), (1, 0, 0))          # +Z along the bottle, rearwards
    k.add("caliper", g_rev([(0.0, 0.0), (0.004, er * 0.45), (0.014, er * 0.78), (0.032, er * 0.96), (0.05, er), (0.33, er), (0.355, er * 0.93), (0.378, er * 0.72),
                            (0.392, er * 0.42), (0.398, 0.024)], 28), Mx)
    k.add("nut", g_rev([(0.396, 0.026), (0.412, 0.026), (0.414, 0.021), (0.44, 0.021), (0.442, 0.017), (0.455, 0.017), (0.455, 0.0)], 16), Mx)
    k.add("nut", g_box((0.036, 0.040, 0.034), 0.004), Mx @ xf((0, 0, 0.432)))
    k.add("nut", g_cyl(0.016, 0.012, 16, bevel=0.002), Mx @ xf((0, 0.02, 0.432), rot("x", -90)))        # pressure gauge
    k.add("black", g_cyl(0.0125, 0.0015, 16, z0=0.012), Mx @ xf((0, 0.02, 0.432), rot("x", -90)))
    k.add("caliper", g_box((0.0016, 0.009, 0.001)), Mx @ xf((0, 0.0336, 0.432), rot("x", -90)) @ xf((0, 0.002, 0), rot("z", 35)))
    k.group = "extinguisher bracket"
    k.add("nut", g_prism(rounded_rect(0.19, 0.40, 0.015), 0.0, 0.005, bevel=0.0015), xf((ex, ey, FLOOR_Z)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.add("nut", g_bolt(0.005, 0.0035), xf((ex + sx * 0.078, ey + sy * 0.18, FLOOR_Z + 0.005)))
    for zc in (0.085, 0.29):
        # saddle under the bottle and the band over it, with an over-centre latch
        sad = [(-0.075, 0.0), (0.075, 0.0), (0.075, 0.035)] + [(er * 1.02 * math.sin(t), ez - FLOOR_Z - 0.005 - er * 1.02 * math.cos(t)) for t in np.linspace(1.0, -1.0, 9)] + [(-0.075, 0.035)]
        k.add("nut", g_prism(sad, -0.012, 0.012, bevel=0.0015), xf((ex, ey - 0.20 + zc, FLOOR_Z + 0.005), XZ))
        k.add("nut", g_rev([(-0.011, er + 0.001), (-0.011, er + 0.004), (0.011, er + 0.004), (0.011, er + 0.001), (-0.011, er + 0.001)], 28), Mx @ xf((0, 0, zc)))
        Ml = Mx @ xf((0, 0, zc)) @ xf(R=rot("z", -52)) @ xf((0, er + 0.004, 0))
        k.add("nut", g_box((0.038, 0.012, 0.018), 0.003), Ml @ xf((0, 0.004, 0)))
        k.add("caliper", g_box((0.05, 0.004, 0.014), 0.0015), Ml @ xf((0.014, 0.012, 0), rot("z", 10)))
    # lines: two aluminium pipes from the valve along the floor, one through the firewall, one up to a cabin nozzle
    head = tf(Mx, [(0, 0, 0.455)])[0]
    l1 = fillet_path([head, head + _v(0, 0.04, 0), head + _v(0.10, 0.06, -0.06), (-0.14, head[1] + 0.06, FLOOR_Z + 0.014), (-0.14, FIREWALL_Y + 0.05, FLOOR_Z + 0.014),
                      (-0.14, FIREWALL_Y + 0.012, FLOOR_Z + 0.10)], 0.03, 4)
    k.add("nut", g_tube(l1, 0.0045, 8))
    l2 = fillet_path([head + _v(0.012, 0, 0), head + _v(0.012, 0.055, 0), head + _v(0.12, 0.075, -0.05), (-0.125, head[1] + 0.085, FLOOR_Z + 0.02), (-0.118, head[1] + 0.085, TUNNEL_Z - 0.02),
                      (-0.098, head[1] + 0.03, TUNNEL_Z + 0.03)], 0.025, 4)
    k.add("nut", g_tube(l2, 0.0045, 8))
    k.add("metal", g_rev([(0.0, 0.006), (0.012, 0.006), (0.016, 0.010), (0.028, 0.010), (0.03, 0.007), (0.03, 0.0)], 12), frame(l2[-1], l2[-1] - l2[-2]))
    for p in (l1[len(l1) // 2], l1[len(l1) // 2 + 3], l2[len(l2) // 2]):   # P-clips
        k.add("black", g_box((0.022, 0.016, 0.014), 0.003), xf(p))
    # ---- power box by the passenger's footwell: a finned case, three round plugs, the loom to the tunnel
    k.group = "electrics + hose"
    bx, by, bz = -0.46, -0.72, FLOOR_Z
    k.add("nut", g_box((0.26, 0.19, 0.05), 0.006), xf((bx, by, bz + 0.035)))
    k.add("black", g_box((0.28, 0.21, 0.008), 0.003), xf((bx, by, bz + 0.006)))
    for j in range(11):
        k.add("nut", g_box((0.006, 0.165, 0.014), 0.0015), xf((bx - 0.10 + 0.02 * j, by, bz + 0.066)))
    for j in range(3):
        Mc = frame((bx + 0.13, by - 0.055 + 0.055 * j, bz + 0.036), (1, 0, 0), (0, 1, 0))
        k.add("nut", g_rev([(0.0, 0.017), (0.006, 0.017), (0.007, 0.0135), (0.02, 0.0135)], 14), Mc)
        k.add("black", g_rev([(0.02, 0.0145), (0.045, 0.0145), (0.052, 0.009), (0.052, 0.0)], 14, flute=(8, 0.001, 0.021, 0.044)), Mc)
        loom = fillet_path([(bx + 0.182, by - 0.055 + 0.055 * j, bz + 0.036), (bx + 0.24, by - 0.055 + 0.055 * j, bz + 0.036), (-0.135, by + 0.10 + 0.05 * j, bz + 0.016 + 0.014 * j),
                            (-0.128, -0.30 + 0.03 * j, bz + 0.016 + 0.014 * j), (-0.112, -0.26 + 0.03 * j, 0.25)], 0.03, 3)
        k.add("black", g_tube(loom, 0.0075, 8))
    # ---- data logger behind the extinguisher: a flat case on four mounts, two plugs, its loom to the tunnel
    lx, ly = -0.50, 0.46
    k.add("black", g_box((0.22, 0.16, 0.036), 0.005), xf((lx, ly, bz + 0.034)), angle=50)
    k.add("nut", g_box((0.20, 0.14, 0.003), 0.001), xf((lx, ly, bz + 0.0535)))
    for sx in (-1, 1):
        for sy_ in (-1, 1):
            k.add("nut", g_cyl(0.011, 0.016, 10, bevel=0.002), xf((lx + sx * 0.095, ly + sy_ * 0.065, bz)))
            k.add("nut", g_bolt(0.004, 0.003), xf((lx + sx * 0.088, ly + sy_ * 0.058, bz + 0.055)))
    for j in range(2):
        Mc = frame((lx + 0.11, ly - 0.03 + 0.06 * j, bz + 0.034), (1, 0, 0), (0, 1, 0))
        k.add("nut", g_rev([(0.0, 0.014), (0.005, 0.014), (0.006, 0.011), (0.016, 0.011)], 12), Mc)
        k.add("black", g_rev([(0.016, 0.012), (0.036, 0.012), (0.042, 0.007), (0.042, 0.0)], 12), Mc)
        loom = fillet_path([(lx + 0.152, ly - 0.03 + 0.06 * j, bz + 0.034), (lx + 0.21, ly - 0.03 + 0.06 * j, bz + 0.034), (-0.14, ly + 0.02 + 0.04 * j, bz + 0.014),
                            (-0.118, ly + 0.02 + 0.04 * j, TUNNEL_Z - 0.03)], 0.03, 3)
        k.add("black", g_tube(loom, 0.006, 8))
    # ---- drink: a bottle in a cradle on the tunnel's side, its tube up to the seat's shoulder
    dx_, dy_ = -0.165, 0.30
    k.add("nut", g_box((0.012, 0.10, 0.20), 0.003), xf((dx_ + 0.052, dy_, FLOOR_Z + 0.115)))
    for z in (0.06, 0.17):
        k.add("nut", g_rev([(-0.008, 0.0415), (-0.008, 0.044), (0.008, 0.044), (0.008, 0.0415), (-0.008, 0.0415)], 20), xf((dx_, dy_, FLOOR_Z + z)))
    k.add("caliper", g_rev([(0.0, 0.0), (0.0, 0.036), (0.006, 0.040), (0.165, 0.040), (0.195, 0.030), (0.205, 0.018)], 20), xf((dx_, dy_, FLOOR_Z + 0.012)))
    k.add("black", g_rev([(0.205, 0.020), (0.225, 0.020), (0.229, 0.016), (0.229, 0.0)], 14, flute=(10, 0.0012, 0.207, 0.224)), xf((dx_, dy_, FLOOR_Z + 0.012)))
    sip = seat.S(9.2, 0.0) + _v(-0.025, -0.03, 0.0)
    # (back along the tunnel and up behind the seat's shoulder, clear of the driver's arm)
    tube_ = fillet_path([(dx_, dy_, FLOOR_Z + 0.241), (dx_, dy_, FLOOR_Z + 0.30), (-0.02, BULKHEAD_Y - 0.12, TUNNEL_Z + 0.08), (0.10, BULKHEAD_Y - 0.09, 0.72),
                         sip + _v(-0.03, 0.13, -0.06), sip], 0.04, 5)
    k.add("black", g_tube(tube_, 0.0038, 7))
    k.add("caliper", g_rev([(0.0, 0.0055), (0.02, 0.0055), (0.024, 0.0035), (0.024, 0.0)], 8), frame(tube_[-1], tube_[-1] - tube_[-2]))
    # ---- the driver's air: a blower by the bulkhead and a ribbed hose over the tunnel to the seat's shoulder
    blow = _v(-0.24, BULKHEAD_Y - 0.15, FLOOR_Z + 0.07)
    k.add("black", g_rev([(-0.05, 0.0), (-0.05, 0.058), (-0.04, 0.064), (0.04, 0.064), (0.05, 0.058), (0.05, 0.0)], 20), frame(blow, (1, 0, 0)))
    k.add("nut", g_box((0.11, 0.15, 0.008), 0.002), xf(blow + _v(0, 0, -0.066)))
    k.add("black", g_cyl(0.045, 0.003, 20, z0=0.05), frame(blow, (-1, 0, 0)))
    end = seat.S(8.2, 0.0) + _v(-0.03, 0.0, 0.02)
    yh = BULKHEAD_Y - 0.055      # between the seat's back and the bulkhead
    hp = fillet_path([blow + _v(0.05, 0, 0), blow + _v(0.12, 0, 0.0), (-0.05, yh, TUNNEL_Z + 0.07), (0.06, yh, 0.50), (end[0] - 0.02, yh - 0.02, end[2] - 0.04), end], 0.07, 6)
    hp = catmull(hp[:: max(1, len(hp) // 14)].tolist() + [hp[-1].tolist()], 5)
    rr = 0.024 + 0.0028 * np.cos(np.arange(len(hp)) * math.pi)
    k.add("black", g_tube(hp, rr, 12), angle=80)
    k.add("nut", g_cyl(0.029, 0.02, 14, bevel=0.002, z0=-0.02), frame(hp[-1], hp[-1] - hp[-2]))


# ---------------------------------------------------------------------------------------------------------------
# The cabin
def inner_skin(v1, shell, pal):
    """v1's inner skin (the shell's opaque panels, 12 mm in, facing in), without what the cabin's own panels hide:
    under the floor, behind the door cards, ahead of the firewall under the dash, behind the bulkhead under the deck.
    What is left (pillars, roof, the sides over the deck) is seen dimly: half the shell's density does"""
    skin = v1.inner_skin(shell, pal, y0=-1.0, y1=1.80)
    bm = bmesh.new()
    bm.from_mesh(skin.data)
    dead = []
    for f in bm.faces:
        c = f.calc_center_median()
        if (c.z < 0.17 or (abs(c.x) > 0.80 and c.z < 0.76 and -0.97 < c.y < BULKHEAD_Y + 0.01) or (c.y > BULKHEAD_Y + 0.02 and c.z < 0.76)
                or (c.y < FIREWALL_Y + 0.005 and c.z < 0.80)):
            dead.append(f)
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.to_mesh(skin.data)
    bm.free()
    dec = skin.modifiers.new("decimate", "DECIMATE")
    dec.ratio = 0.5
    v1.apply_all(skin)
    return skin


# ---------------------------------------------------------------------------------------------------------------
REPORT = {}     # the last build's triangles per part group, and anything left outside the shell


def cockpit(v1, shell, pal):
    """The cabin's parts for `build_car` to join into BODY (replaces v1.cockpit; call as cockpit(v1, shell, pal))"""
    fit = Fit(shell)
    sheet_palette(v1, pal)
    REV_LEDS.clear()
    k = Kit(v1, pal, "cockpit")
    k.fit = fit
    skin = inner_skin(v1, shell, pal)
    k.groups["inner skin"] = v1.tri_count([skin])
    build_structure(k, v1, fit)
    build_rear(k, fit)
    build_dash(k, v1, fit)
    build_console(k, v1)
    seat = build_seat(k, v1, fit)
    build_pedals(k, v1)
    build_doors(k, fit)
    paths, hoop = build_cage(k, v1, fit)
    build_net(k, fit, paths, hoop)
    build_mirror(k, v1, fit)
    build_equipment(k, v1, seat, fit)
    parts = k.objects()
    REPORT.clear()
    REPORT.update(groups=dict(k.groups), triangles=sum(k.groups.values()))
    if os.environ.get("LC_COCKPIT_CHECK"):
        REPORT["outside"] = check_inside(fit, parts + [skin], tol=0.0005)
    print("[lc-gt3 cockpit]", REPORT)
    return [skin] + parts + k.loose


# ---------------------------------------------------------------------------------------------------------------
# Steering wheel: built in its own frame (face in local XZ, +Y towards the driver, the column along -Y)
# ---------------------------------------------------------------------------------------------------------------
def _mirror_outline(half):
    """A closed outline from its right half (x >= 0, top to bottom)"""
    half = [tuple(p) for p in half]
    left = [(-x, z) for x, z in reversed(half) if x > 1e-9]
    return np.array(half + left)[::-1]


def steering_wheel(v1, pal, trim=None):
    """An open-topped GT wheel: alcantara grips on a carbon plate with a display, shift lights, twelve buttons, five
    rotaries, shift and clutch paddles and a quick-release hub, a label by each control. Returns (STEER, column axis)
    as v1's does. trim: the driver's triangle saver, called on the wheel's parts but for its screen and labels (a
    collapsed screen would no longer be the rectangle the game maps its page onto)"""
    sheet_palette(v1, pal)
    k = Kit(v1, pal, "steer")
    k.group = "steering wheel"
    F0 = frame((0, 0, 0), (0, 1, 0), (-1, 0, 0))     # outlines drawn in (x, z) of the wheel's face, +Z of it to the driver

    def fc(x, z, h=0.0, turn=0.0):
        return F0 @ xf((-x, z, h), rot("z", turn))

    # ---- rim: two grips and the bar joining them under the hub
    half = [(0.110, 0.112), (0.127, 0.094), (0.147, 0.052), (0.153, 0.0), (0.145, -0.050), (0.118, -0.084), (0.068, -0.099), (0.0, -0.103)]
    pts = catmull(np.array(half), 7)
    right = np.array([(x, 0.0, z) for x, z in pts])
    n_grip = int(np.argmax((pts[:, 0] < 0.100) & (pts[:, 1] < 0)))      # where the grip hands over to the bar
    for sgn in (1, -1):
        g = right[: n_grip + 2] * _v(sgn, 1, 1)
        rr = np.full(len(g), 0.0192)
        rr[:4] = 0.0192 * np.array([0.45, 0.78, 0.93, 1.0])
        rr += 0.0016 * np.exp(-((g[:, 2] - 0.035) / 0.022) ** 2) + 0.0012 * np.exp(-((g[:, 2] + 0.03) / 0.02) ** 2)      # palm swells
        k.add("grip", g_tube(g, rr, 16, up=(0, 1, 0), squash=0.84), angle=60)
        k.add("grip", g_rev([(0.0, 0.0), (0.003, 0.0055), (0.0086, 0.0086 * 0.9)], 16), frame(g[0] + _unit(g[0] - g[1]) * 0.006, g[1] - g[0], (0, 1, 0)) @ xf(scale=(1.0, 0.84, 1.0)))
        k.add("nut", g_cyl(0.0185, 0.006, 16, bevel=0.0015, z0=-0.003), frame(g[-2], g[-1] - g[-3], (0, 1, 0)) @ xf(scale=(1.0, 0.84, 1.0)))
        # thumb rest where the plate meets the grip
        k.add("grip", g_rev([(-0.02, 0.0), (-0.016, 0.006), (0.0, 0.0095), (0.016, 0.006), (0.02, 0.0)], 10), xf((sgn * 0.139, 0.012, 0.036), rot("x", 12)))
    bar = np.concatenate([right[n_grip:] * _v(-1, 1, 1), right[n_grip:-1][::-1]])
    k.add("interior", g_tube(bar, 0.0128, 12, up=(0, 1, 0)), angle=60)
    # ---- the plate: carbon, with a gloss skin, and the electronics' housing behind it
    half_plate = [(0.0, 0.071), (0.058, 0.071), (0.082, 0.061), (0.100, 0.047), (0.138, 0.041), (0.147, 0.026), (0.147, -0.020), (0.137, -0.034), (0.106, -0.040),
                  (0.092, -0.060), (0.062, -0.082), (0.030, -0.093), (0.0, -0.096)]
    outline = _mirror_outline(half_plate)
    k.add("interior", g_prism(outline, -0.007, 0.003, bevel=0.002), F0, angle=50)
    k.add("carbon", g_prism(v1.offset_poly(outline, -0.0055), 0.003, 0.0042), F0)
    k.add("black", g_prism(outline * _v(0.80, 0.84) + _v(0, -0.004), -0.036, -0.007, bevel=0.007, segs=2), F0, angle=50)
    for (x, z) in ((0.050, 0.064), (-0.050, 0.064), (0.139, 0.030), (-0.139, 0.030), (0.074, -0.066), (-0.074, -0.066)):
        k.add("nut", g_bolt(0.0026, 0.0018), fc(x, z, 0.0042))
    # ---- display and shift lights
    k.add("black", g_prism(rounded_rect(0.102, 0.060, 0.007), 0.0042, 0.0068, bevel=0.001), fc(0, 0.022))
    c_page(k, fc(0, 0.022, 0.0068), LG.WHEEL_SCREEN["size"], "page_wheel", "INT_DISPLAY", space="local")
    k.add("black", g_prism(rounded_rect(0.094, 0.0095, 0.004), 0.0042, 0.0062, bevel=0.0008), fc(0, 0.0615))
    leds = []    # (geometry, place) in the wheel's frame: made objects of their own under STEER once it stands
    for i in range(9):     # filling from the driver's left (fc's +x)
        leds.append((g_box((0.0068, 0.0046, 0.0016), 0.0006), fc(0.040 - 0.010 * i, 0.0615, 0.0066)))
    # ---- buttons: six a side round the thumbs
    spots = ((0.071, 0.047), (0.104, 0.029), (0.129, 0.021), (0.129, -0.006), (0.101, 0.004), (0.110, -0.022))
    caps = {1: ("caliper", "nut", "black", "metal", "nut", "light_rain"), -1: ("metal", "caliper", "nut", "black", "nut", "caliper")}
    for sgn in (1, -1):
        for (x, z), cap in zip(spots, caps[sgn]):
            c_button(k, fc(sgn * x, z, 0.0042), r=0.0072, cap=cap)
    # ---- rotaries: three under the display, two thumb wheels
    for (x, z, turn) in ((-0.046, -0.050, 40), (0.0, -0.062, -70), (0.046, -0.050, 110)):
        c_rotary(k, fc(x, z, 0.0042, turn=0), r=0.0118, turn=turn)
    for sgn in (1, -1):
        c_rotary(k, fc(sgn * 0.072, -0.014, 0.0042), r=0.0088, turn=sgn * 50, ticks=False, pointer="nut")
    # ---- a label by each control, as a team sticks them on: thin plates carrying their place on one printed sheet
    for (x, z, _word, _tone) in LG.wheel_labels():
        k.add("label_wheel", g_box((*LG.LABEL, 0.0004)), fc(x, z, 0.0044))
    cx, cz = LG.WHEEL["centre"]
    lay_sheet("steer_label_print", fc(cx, cz), LG.WHEEL["size"], space="local")
    # ---- paddles behind the plate: shift (upper) and clutch (lower), gloss carbon on alloy arms
    shift = [(0.040, 0.060), (0.105, 0.068), (0.150, 0.052), (0.160, 0.014), (0.142, -0.012), (0.102, -0.002), (0.064, 0.012), (0.040, 0.024)]
    clutch = [(0.034, -0.022), (0.090, -0.016), (0.134, -0.034), (0.130, -0.064), (0.086, -0.060), (0.040, -0.050)]
    for sgn in (1, -1):
        for outline_, h0, pull in ((shift, -0.048, 5.0), (clutch, -0.056, 3.0)):
            o2 = smooth_outline([(sgn * x, z) for x, z in outline_], 4)
            cx_ = float(np.mean(o2[:, 0]))
            Mp = F0 @ xf((-sgn * 0.04, 0, 0), rot("y", sgn * pull)) @ xf((sgn * 0.04, 0, 0))    # the blade's tip set back from the rim
            k.add("carbon", g_prism(o2 * _v(-1, 1), h0, h0 + 0.004, bevel=0.0012), Mp, angle=50)
            zc = float(np.mean(o2[:, 1]))
            k.add("nut", g_box((0.050, 0.014, 0.006), 0.002), fc(sgn * 0.045, zc, h0 + 0.007))
            k.add("nut", g_cyl(0.0062, 0.016, 10, bevel=0.001, z0=h0 + 0.002), fc(sgn * 0.030, zc))
            for q in (0.050, 0.066):
                k.add("nut", g_bolt(0.0028, 0.002), fc(sgn * q, zc, h0) @ xf(R=rot("x", 180)))
    # ---- quick release and column
    Mh = frame((0, -0.030, 0), (0, -1, 0), (1, 0, 0))
    k.add("black", g_rev([(0.0, 0.041), (0.010, 0.041), (0.013, 0.035), (0.032, 0.035)], 24), Mh)
    k.add("nut", g_rev([(0.030, 0.035), (0.032, 0.047), (0.050, 0.047), (0.053, 0.041), (0.056, 0.041), (0.056, 0.031)], 36, flute=(12, 0.0035, 0.033, 0.050)), Mh, angle=50)
    k.add("caliper", g_rev([(0.056, 0.0335), (0.066, 0.0335), (0.068, 0.030), (0.068, 0.0)], 24), Mh)
    k.add("black", g_rev([(0.066, 0.030), (0.080, 0.030), (0.084, 0.0195), (0.37, 0.0195), (0.37, 0.0)], 16), Mh)
    parts = k.objects()
    if trim:
        trim([o for o in parts if not any(m and m.name in ("INT_DISPLAY", "steer_label_print") for m in o.data.materials)])
    steer = v1.join(parts, "STEER")
    t = math.radians(v1.STEER_TILT_DEG)
    col = Vector((0.0, -math.cos(t), -math.sin(t)))     # towards the nose and down
    y_axis = -col
    up = Vector((0, 0, 1))
    z_axis = (up - up.dot(y_axis) * y_axis).normalized()
    x_axis = y_axis.cross(z_axis)
    mtx = Matrix.Identity(4)
    for r_ in range(3):
        mtx[r_][0], mtx[r_][1], mtx[r_][2], mtx[r_][3] = x_axis[r_], y_axis[r_], z_axis[r_], v1.STEER_PIVOT[r_]
    steer.matrix_world = mtx
    for i, (geo, M) in enumerate(leds):
        o = rev_led(v1, pal, f"REVLED_WHEEL_{i}", geo, M, i, len(leds))
        o.parent = steer
        o.matrix_parent_inverse = Matrix.Identity(4)
    REPORT["steering wheel"] = sum(k.groups.values())
    return steer, col
