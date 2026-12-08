"""LC-GT3 wheels: forged centre-lock rims (ten spokes at the front, closed dished discs at the rear) on GT3 slicks,
ventilated iron discs on alloy bells and monoblock callipers, built from numbers like the rest of the car (bpy, mathutils and numpy only).

`build_wheels(v1, pal, car=None)` is a drop-in for the v1 script's `place_wheels(pal, car)` (v1 is
build_lc_gt3_body.py loaded as a module, `pal` its palette()):

    import lc_gt3_wheels as W
    v1.place_wheels = lambda pal, car=None: W.build_wheels(v1, pal, car)

It makes the same rig as v1, with v1's hard points (TYRE_R, TYRE_W, RIM_R, CAMBER_DEG, corner_frame):
    WHEEL_xx            empty at the wheel centre (translation only), parented to `car` when given
      WHEEL_xx_RIM      rim, centre-lock nut, bell and disc; materials rim_alloy_black, hub_nut_alloy, brake_disc_iron
      WHEEL_xx_TYRE     the slick, one primitive (tyre_rubber)
    HUB_xx              empty at the same centre: steers and rides with the wheel, does not spin
      HUB_xx_caliper    the calliper (brake_caliper_teal), at v1's place on the disc
Both mesh objects sit at their empty's origin with the geometry about the wheel centre, camber baked in (the runtime
re-bases the spin axis on the tyre) and the right side mirrored. The calliper takes the same camber, so it straddles
the cambered disc squarely.

Every part is laid out for a left wheel about its own axle (+X out of the car, +Y towards the tail, +Z up):
  - rim: five Y-spokes from a star round the hub, each parting into two slim straight spokes to the rim (fillets at
    every corner, chamfered and slightly crowned faces), a concave dish, the barrel with its lip, and a hex
    centre-lock nut with its retaining cap;
  - tyre: a GT3 slick (crowned tread, round shoulders, sidewall bulge, a raised ring band near the bead, no markings);
  - disc: two iron friction rings with curved grooves on the outer face and vanes in the gap, on an alloy bell with
    drive lugs (380 mm front, 355 mm rear);
  - calliper: a monoblock straddling the disc, three piston bosses a side at the front, two at the rear.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

# Triangles per part of the last build (filled by build_wheels; read by test harnesses)
STATS: dict[str, int] = {}

DISC_R = {"F": 0.190, "R": 0.1775}  # 380 mm front, 355 mm rear
DISC_X = (-0.075, -0.043)  # v1's: inboard and outboard friction faces along the axle
CALIPER_ANG = {"F": 60.0, "R": 120.0}  # v1's: the calliper's angle on the disc from +Y (towards the tail), up
TYRE_SEGS = 96  # round the tyre: the game's tread subdivision leaves 96 or more alone (tyre-subdivide.ts)
RIM_SEGS = 70  # barrel and the face's outer ring (a multiple of the five spoke pairs)
HUB_SEGS = 40


# ---------------------------------------------------------------------------------------------------------------
# A small mesh accumulator: vertices, faces (with a material slot each) and sharp edges
# ---------------------------------------------------------------------------------------------------------------
class Geo:
    def __init__(self):
        self.v: list[tuple] = []
        self.f: list[tuple] = []
        self.m: list[int] = []
        self.sharp: list[tuple] = []

    def add_v(self, pts) -> int:
        base = len(self.v)
        self.v.extend((float(p[0]), float(p[1]), float(p[2])) for p in pts)
        return base

    def add_f(self, idx, m=0):
        self.f.append(tuple(int(i) for i in idx))
        self.m.append(m)

    def extend(self, other: "Geo"):
        base = len(self.v)
        self.v.extend(other.v)
        self.f.extend(tuple(i + base for i in f) for f in other.f)
        self.m.extend(other.m)
        self.sharp.extend((a + base, b + base) for a, b in other.sharp)
        return self

    def tris(self) -> int:
        return sum(len(f) - 2 for f in self.f)

    def transform(self, M: Matrix):
        self.v = [tuple(M @ Vector(p)) for p in self.v]
        return self

    def weld(self, eps=2e-6):
        """Merge coincident vertices; drop the faces that collapse (repeated corners or no area)"""
        n = len(self.v)
        if not n:
            return self
        kd = KDTree(n)
        for i, p in enumerate(self.v):
            kd.insert(p, i)
        kd.balance()
        remap = list(range(n))
        for i, p in enumerate(self.v):
            if remap[i] != i:
                continue
            for _co, j, _d in kd.find_range(p, eps):
                if j > i and remap[j] == j:
                    remap[j] = i
        used = sorted(set(remap))
        new = {o: k for k, o in enumerate(used)}
        mp = [new[remap[i]] for i in range(n)]
        V = np.array([self.v[o] for o in used])
        faces, mats = [], []
        for f, m in zip(self.f, self.m):
            h = []
            for i in (mp[i] for i in f):
                if not h or h[-1] != i:
                    h.append(i)
            while len(h) > 1 and h[0] == h[-1]:
                h.pop()
            if len(h) < 3 or len(set(h)) != len(h):
                continue
            p = V[h]
            nrm = np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(axis=0)
            if np.linalg.norm(nrm) < 1e-12:
                continue
            faces.append(tuple(h))
            mats.append(m)
        self.v = [tuple(p) for p in V]
        self.f, self.m = faces, mats
        self.sharp = [(mp[a], mp[b]) for a, b in self.sharp if mp[a] != mp[b]]
        return self

    def auto_sharp(self, angle_deg, boundary=True):
        """Mark edges sharp where the faces meet at more than `angle_deg`, and (by default) the open edges, which are
        the seams with the other parts of an object"""
        V = np.array(self.v)
        cos_t = math.cos(math.radians(angle_deg))
        normals = []
        edges: dict[tuple, list] = {}
        for fi, f in enumerate(self.f):
            p = V[list(f)]
            nrm = np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(axis=0)
            normals.append(nrm / (np.linalg.norm(nrm) + 1e-30))
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                edges.setdefault((min(a, b), max(a, b)), []).append(fi)
        for e, fs in edges.items():
            if len(fs) == 2:
                if float(np.dot(normals[fs[0]], normals[fs[1]])) < cos_t:
                    self.sharp.append(e)
            elif boundary:
                self.sharp.append(e)
        return self


def ring_angles(n, phase=0.0):
    return [phase + 2.0 * math.pi * k / n for k in range(n)]


def revolve(g: Geo, prof, segs, m=0, phase=0.0, sharp=(), angles=None):
    """A surface of revolution about X: `prof` [(x, r)] runs clockwise round the material (x right, r up), so the
    faces face out. `sharp` lists profile points whose rings are sharp edges."""
    angs = angles if angles is not None else ring_angles(segs, phase)
    n = len(prof)
    base = len(g.v)
    for a in angs:
        ca, sa = math.cos(a), math.sin(a)
        for x, r in prof:
            g.v.append((float(x), r * ca, r * sa))
    S = len(angs)
    for s in range(S):
        s2 = (s + 1) % S
        for i in range(n - 1):
            A, B = base + s * n + i, base + s * n + i + 1
            C, D = base + s2 * n + i + 1, base + s2 * n + i
            g.add_f((A, D, C, B), m)
    for i in sharp:
        for s in range(S):
            g.sharp.append((base + s * n + i, base + ((s + 1) % S) * n + i))
    return base


def sweep(g: Geo, sections, angles, m=0, caps=True):
    """Like revolve, but each angle has its own section (same point count, each a closed loop clockwise round the
    material, first point not repeated); capped at both ends"""
    n = len(sections[0])
    base = len(g.v)
    for a, sec in zip(angles, sections):
        ca, sa = math.cos(a), math.sin(a)
        for x, r in sec:
            g.v.append((float(x), r * ca, r * sa))
    for s in range(len(angles) - 1):
        for i in range(n):
            i2 = (i + 1) % n
            A, B = base + s * n + i, base + s * n + i2
            C, D = base + (s + 1) * n + i2, base + (s + 1) * n + i
            g.add_f((A, D, C, B), m)
    if caps:
        tris = fill_polygon(sections[0])
        for t in tris:  # (x, r) counter-clockwise faces +angle: the first cap faces back
            g.add_f((base + t[2], base + t[1], base + t[0]), m)
        last = base + (len(angles) - 1) * n
        for t in fill_polygon(sections[-1]):
            g.add_f((last + t[0], last + t[1], last + t[2]), m)
    return base


# ---------------------------------------------------------------------------------------------------------------
# 2D helpers
# ---------------------------------------------------------------------------------------------------------------
def signed_area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def clockwise(P):
    return list(P) if signed_area(P) < 0 else list(P)[::-1]


def ccw(P):
    P = np.array(P, float)
    return P if signed_area(P) > 0 else P[::-1].copy()


def inside_poly(pts, poly):
    """Even-odd test of points (n, 2) against a closed polygon (m, 2)"""
    pts = np.asarray(pts, float)
    poly = np.asarray(poly, float)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.sum(cond & (x < xi), axis=1) % 2) == 1


def cdt(points, loops, keep):
    """Constrained Delaunay triangles of `points` (n, 2) with the closed `loops` (lists of point indices) as
    constraints; `keep(centroids)` says which triangles stay. Returns counter-clockwise index triples."""
    S = 1000.0  # in millimetres, for the triangulator's tolerances
    verts = [Vector((float(p[0]) * S, float(p[1]) * S)) for p in points]
    edges = []
    for lp in loops:
        edges += [(lp[k], lp[(k + 1) % len(lp)]) for k in range(len(lp))]
    _v, _e, out_f, orig_v, _oe, _of = delaunay_2d_cdt(verts, edges, [], 0, 1e-5, True)
    idx = [o[0] if o else -1 for o in orig_v]  # back to the input points (none are added: the loops never cross)
    P = np.asarray(points, float)
    tris, cents = [], []
    for f in out_f:
        if len(f) != 3 or any(idx[i] < 0 for i in f):
            continue
        t = [idx[i] for i in f]
        area = signed_area(P[t])
        if abs(area) <= 1e-14:
            continue
        if area < 0:
            t = t[::-1]
        tris.append(t)
        cents.append(P[t].mean(axis=0))
    if not tris:
        return []
    ok = keep(np.array(cents))
    return [t for t, k in zip(tris, ok) if k]


def fill_polygon(loop):
    """Triangles filling a simple closed polygon [(x, y)], counter-clockwise, as indices into it"""
    P = np.asarray(loop, float)
    return cdt(P, [list(range(len(P)))], lambda c: inside_poly(c, P))


def rounded(points, radii, steps=2):
    """A closed polyline with each corner replaced by a quadratic curve `radii[i]` along both of its sides"""
    P = [np.array(p, float) for p in points]
    out = []
    n = len(P)
    for i in range(n):
        c, k = P[i], radii[i]
        if k <= 0:
            out.append(c)
            continue
        a, b = P[i - 1], P[(i + 1) % n]
        pin = c + (a - c) / np.linalg.norm(a - c) * k
        pout = c + (b - c) / np.linalg.norm(b - c) * k
        for s in range(steps + 1):
            t = s / steps
            out.append((1 - t) ** 2 * pin + 2 * (1 - t) * t * c + t * t * pout)
    return [tuple(p) for p in out]


# ---------------------------------------------------------------------------------------------------------------
# Tyre
# ---------------------------------------------------------------------------------------------------------------
def tyre_profile(R, h, rim_r):
    """A GT3 slick's section [(x, r)] clockwise from the inner bead, and the indices of its sharp rings. The outer
    sidewall (+x) carries the ring band; the inner one, never seen, is plainer."""
    H = R - rim_r
    hf = h - 0.010  # the rim flange's outer face
    xt = h - 0.036  # where the tread meets the shoulder
    crown = 0.0035

    def tread(x):
        return R - crown * (x / xt) ** 2

    def side_x(r):
        """The sidewall's bulge: out from the flange to the full width at mid-height, back in under the shoulder"""
        r_b, r_s = rim_r + 0.019, R - 0.36 * H
        s = (r - r_b) / (r_s - r_b)
        g = 1 - ((s - 0.55) / 0.55) ** 2 if s < 0.55 else 1 - 0.40 * ((s - 0.55) / 0.45) ** 2
        return hf + 0.0015 + (h - hf - 0.0015) * g

    def shoulder(n, sign):
        """Bezier from the sidewall's top to the tread's edge"""
        r_s = R - 0.36 * H
        p0 = np.array([side_x(r_s), r_s])
        p3 = np.array([xt, tread(xt)])
        p1 = p0 + np.array([0.0012, 0.017])
        p2 = p3 + np.array([0.019, -0.0012])
        pts = []
        for t in np.linspace(0, 1, n + 1)[1:-1]:
            q = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
            pts.append((sign * q[0], q[1]))
        return pts

    r_b = rim_r + 0.019
    r_s = R - 0.36 * H
    ring_lo, ring_hi, ring_h = rim_r + 0.026, rim_r + 0.034, 0.0011
    # outer side, from the tread's edge down to the bead (x > 0)
    outer = [(xt, tread(xt))] + shoulder(4, 1)[::-1]
    outer += [(side_x(r), r) for r in (r_s, rim_r + 0.52 * H, ring_hi + 0.010)]
    k_ring = len(outer)
    outer += [(side_x(ring_hi), ring_hi + 0.0004), (side_x(ring_hi) + ring_h, ring_hi), (side_x(ring_lo) + ring_h, ring_lo),
              (side_x(ring_lo), ring_lo - 0.0004)]
    outer += [(hf + 0.001, r_b + 0.003), (hf - 0.010, r_b - 0.006)]
    sharp_outer = [k_ring, k_ring + 1, k_ring + 2, k_ring + 3]
    # inner side: from the bead up to the tread's edge (x < 0)
    inner = [(-(hf - 0.010), r_b - 0.006), (-(hf + 0.001), r_b + 0.003)]
    inner += [(-side_x(r), r) for r in (rim_r + 0.50 * H,)]
    inner += shoulder(3, -1)
    inner += [(-xt, tread(xt))]
    tread_pts = [(x, tread(x)) for x in np.linspace(-xt, xt, 6)[1:-1]]
    prof = inner + tread_pts + outer
    off = len(inner) + len(tread_pts)
    return prof, [off + k for k in sharp_outer]


def tyre_geo(R, W, rim_r):
    g = Geo()
    prof, sharp = tyre_profile(R, W / 2, rim_r)
    revolve(g, prof, TYRE_SEGS, 0, sharp=sharp)
    g.weld().auto_sharp(62, boundary=False)
    return g


# ---------------------------------------------------------------------------------------------------------------
# Rim
# ---------------------------------------------------------------------------------------------------------------
class Face:
    """The spoke face's pattern in the wheel plane (y, z) and its dish along the axle. Each pair's two spokes are
    straight lines from a common root, so they leave the hub's star as one stem and part into a V."""
    PAIRS = 5
    PHASE = math.pi / 2  # a pair at the top
    R_ROOT, R_TIP = 0.058, 0.214  # the spokes' straight centre lines: from where a pair parts to beyond the windows
    HALF_ANGLE = math.radians(14.0)  # each pair's spokes either side of its middle, at R_TIP
    W_ROOT, W_TIP = 0.030, 0.0125  # spoke widths across the front face
    R_FI, R_WI, R_WO = 0.064, 0.086, 0.204  # inner edge (hub boss), the windows' inner and outer arcs
    RHO_C, RHO_O, RHO_H = 0.005, 0.0075, 0.009  # fillets: crotch of a pair, at the rim, at the hub
    CHAMFER = 0.0028  # front edges, 45 degrees
    CROWN = 0.0013  # the spokes' faces rise this much along their middles, so each carries a soft highlight

    def __init__(self, h, rim_r):
        self.rim_r = rim_r
        self.R_FO = rim_r - 0.010  # where the face meets the barrel
        hf = h - 0.010
        self.x_hub = hf - 0.080
        self.x_rim = hf - 0.013
        self.t_hub, self.t_rim = 0.044, 0.022
        self._lines()

    def xf(self, r):
        t = np.clip((np.asarray(r) - self.R_FI) / (self.R_FO - self.R_FI), 0, 1)
        f = 0.72 * t ** 1.35 + 0.28 * t ** 3
        return self.x_hub + (self.x_rim - self.x_hub) * f

    def xb(self, r):
        t = np.clip((np.asarray(r) - self.R_FI) / (self.R_FO - self.R_FI), 0, 1)
        return self.xf(r) - (self.t_hub + (self.t_rim - self.t_hub) * t)

    @staticmethod
    def _edge(root, tip, w0, w1, s):
        d = (tip - root) / np.linalg.norm(tip - root)
        n = np.array([-d[1], d[0]])
        e0, e1 = root + s * n * w0 / 2, tip + s * n * w1 / 2
        de = (e1 - e0) / np.linalg.norm(e1 - e0)
        return e0, de, s * np.array([-de[1], de[0]])  # point, direction, the window's side

    def _lines(self):
        self.spokes = []
        for p in range(self.PAIRS):
            a = self.PHASE + 2 * math.pi * p / self.PAIRS
            root = self.R_ROOT * np.array([math.cos(a), math.sin(a)])
            tips = [self.R_TIP * np.array([math.cos(a + s * self.HALF_ANGLE), math.sin(a + s * self.HALF_ANGLE)]) for s in (-1, 1)]
            self.spokes.append([(root, t) for t in tips])  # [A, B]: A at the smaller angle

    def edge(self, p, k, s):
        root, tip = self.spokes[p % self.PAIRS][k]
        return self._edge(root, tip, self.W_ROOT, self.W_TIP, s)

    @staticmethod
    def _cc_line_line(L1, L2, rho):
        (p1, d1, n1), (p2, d2, n2) = L1, L2
        a, b = p1 + n1 * rho, p2 + n2 * rho
        t = np.linalg.solve(np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]]), b - a)
        return a + t[0] * d1

    @staticmethod
    def _cc_line_circle(L, Rc, rho, inside):
        p, d, n = L
        D = Rc - rho if inside else Rc + rho
        F = p + n * rho
        fd = float(F @ d)
        return F + (-fd + math.sqrt(fd * fd - float(F @ F) + D * D)) * d

    @staticmethod
    def _arc(c, rad, p0, p1, n, mode="short"):
        a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
        a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
        if mode == "short":
            da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        elif mode == "ccw":
            da = (a1 - a0) % (2 * math.pi)
        else:
            da = -((a0 - a1) % (2 * math.pi))
        return [c + rad * np.array([math.cos(a0 + da * k / n), math.sin(a0 + da * k / n)]) for k in range(n)]

    @staticmethod
    def _seg(p0, p1, n):
        return [p0 + (p1 - p0) * k / n for k in range(n)]

    @staticmethod
    def _count(length, step, lo=2):
        return max(lo, int(round(length / step)))

    def windows(self, grow=0.0):
        """The window outlines (counter-clockwise, (n, 2)), grown by `grow` into the metal: grow = CHAMFER gives the
        chamfers' outer edges, point for point against grow = 0"""
        out = []
        g = grow
        for p in range(self.PAIRS):
            # Between the two spokes of a pair: a V from the crotch to the rim
            LA, LB = self.edge(p, 0, +1), self.edge(p, 1, -1)
            Cc = self._cc_line_line(LA, LB, self.RHO_C)
            CoA = self._cc_line_circle(LA, self.R_WO, self.RHO_O, True)
            CoB = self._cc_line_circle(LB, self.R_WO, self.RHO_O, True)
            ta_c, tb_c = Cc - LA[2] * (self.RHO_C + g), Cc - LB[2] * (self.RHO_C + g)
            ta_o, tb_o = CoA - LA[2] * (self.RHO_O + g), CoB - LB[2] * (self.RHO_O + g)
            ta_oc = CoA / np.linalg.norm(CoA) * (self.R_WO + g)
            tb_oc = CoB / np.linalg.norm(CoB) * (self.R_WO + g)
            n_line = self._count(np.linalg.norm(CoA - Cc), 0.0165)
            pts = self._seg(ta_c, ta_o, n_line)
            pts += self._arc(CoA, self.RHO_O + g, ta_o, ta_oc, 3)
            pts += self._arc(np.zeros(2), self.R_WO + g, ta_oc, tb_oc, 4, "ccw")
            pts += self._arc(CoB, self.RHO_O + g, tb_oc, tb_o, 3)
            pts += self._seg(tb_o, tb_c, n_line)
            pts += self._arc(Cc, self.RHO_C + g, tb_c, ta_c, 5)
            out.append(ccw(pts))
            # Between this pair and the next: from the hub's star to the rim
            LB, LA = self.edge(p, 1, +1), self.edge(p + 1, 0, -1)
            ChB = self._cc_line_circle(LB, self.R_WI, self.RHO_H, False)
            ChA = self._cc_line_circle(LA, self.R_WI, self.RHO_H, False)
            CoB = self._cc_line_circle(LB, self.R_WO, self.RHO_O, True)
            CoA = self._cc_line_circle(LA, self.R_WO, self.RHO_O, True)
            tb_hc = ChB / np.linalg.norm(ChB) * (self.R_WI - g)
            ta_hc = ChA / np.linalg.norm(ChA) * (self.R_WI - g)
            tb_h, ta_h = ChB - LB[2] * (self.RHO_H + g), ChA - LA[2] * (self.RHO_H + g)
            tb_o, ta_o = CoB - LB[2] * (self.RHO_O + g), CoA - LA[2] * (self.RHO_O + g)
            tb_oc = CoB / np.linalg.norm(CoB) * (self.R_WO + g)
            ta_oc = CoA / np.linalg.norm(CoA) * (self.R_WO + g)
            n_line = self._count(np.linalg.norm(CoB - ChB), 0.0165)
            pts = self._arc(ChB, self.RHO_H + g, tb_hc, tb_h, 3)
            pts += self._seg(tb_h, tb_o, n_line)
            pts += self._arc(CoB, self.RHO_O + g, tb_o, tb_oc, 3)
            pts += self._arc(np.zeros(2), self.R_WO + g, tb_oc, ta_oc, 8, "ccw")
            pts += self._arc(CoA, self.RHO_O + g, ta_oc, ta_o, 3)
            pts += self._seg(ta_o, ta_h, n_line)
            pts += self._arc(ChA, self.RHO_H + g, ta_h, ta_hc, 3)
            pts += self._arc(np.zeros(2), self.R_WI - g, ta_hc, tb_hc, 3, "cw")
            out.append(ccw(pts))
        return out

    def crown_points(self, r0=0.112, r1=0.193, step=0.016):
        """Points along each spoke's middle, between the hub's star and the rim's ring, and how far each stands proud"""
        pts, dx = [], []
        n = max(2, int(round((r1 - r0) / step)))
        for p in range(self.PAIRS):
            for k in range(2):
                root, tip = self.spokes[p][k]
                d = (tip - root) / np.linalg.norm(tip - root)
                for j in range(n + 1):
                    rr = r0 + (r1 - r0) * j / n
                    # the point on the centre line at radius rr
                    b = float(root @ d)
                    t = -b + math.sqrt(b * b - float(root @ root) + rr * rr)
                    pts.append(root + d * t)
                    dx.append(self.CROWN * math.sin(math.pi * (0.08 + 0.84 * j / n)))
        return np.array(pts), np.array(dx)

    def surface(self, wins, x_of_r, n_outer, n_inner, phase_outer, phase_inner, back=False, extra=None):
        """The face's front (or back) between the hub circle and the barrel circle, with the windows cut out;
        `extra` (points, x offsets) are vertices inside the metal"""
        pts, loops = [], []
        for n, rad, ph in ((n_outer, self.R_FO, phase_outer), (n_inner, self.R_FI, phase_inner)):
            base = len(pts)
            pts += [(rad * math.cos(a), rad * math.sin(a)) for a in ring_angles(n, ph)]
            loops.append(list(range(base, base + n)))
        for w in wins:
            base = len(pts)
            pts += [tuple(p) for p in w]
            loops.append(list(range(base, base + len(w))))
        n_loop = len(pts)
        dx = np.zeros(n_loop)
        if extra is not None:
            pts += [tuple(p) for p in extra[0]]
            dx = np.r_[dx, extra[1]]
        P = np.array(pts)

        def keep(c):
            r = np.linalg.norm(c, axis=1)
            ok = (r > self.R_FI) & (r < self.R_FO)
            for w in wins:
                ok &= ~inside_poly(c, w)
            return ok

        tris = cdt(P, loops, keep)
        g = Geo()
        r = np.linalg.norm(P, axis=1)
        g.add_v(np.c_[x_of_r(r) + dx, P[:, 0], P[:, 1]])
        for t in tris:
            g.add_f(t[::-1] if back else t, 0)
        return g

    def geo(self, n_outer, n_inner, phase_outer=0.0, phase_inner=0.0):
        """Front, chamfers, window walls and back of the spoke face, one welded part (material slot 0)"""
        nom, grown = self.windows(0.0), self.windows(self.CHAMFER)
        g = Geo()
        g.extend(self.surface(grown, self.xf, n_outer, n_inner, phase_outer, phase_inner, extra=self.crown_points()))
        g.extend(self.surface(nom, self.xb, n_outer, n_inner, phase_outer, phase_inner, back=True))
        for N, G in zip(nom, grown):
            rn, rg = np.linalg.norm(N, axis=1), np.linalg.norm(G, axis=1)
            top = g.add_v(np.c_[self.xf(rg), G])
            mid = g.add_v(np.c_[self.xf(rn) - self.CHAMFER, N])
            bot = g.add_v(np.c_[self.xb(rn), N])
            n = len(N)
            for k in range(n):
                k2 = (k + 1) % n
                g.add_f((top + k, top + k2, mid + k2, mid + k), 0)  # chamfer: faces the window
                g.add_f((mid + k, mid + k2, bot + k2, bot + k), 0)  # wall
        return g


class DishFace(Face):
    """The rear wheels' face, as the concept draws it: a closed, gently dished disc in one piece with the rim (the
    wheel's own flange, not a cover over spokes). Its back keeps the spoke face's line, so the bell, the disc and the
    calliper sit where they do behind the spoked fronts."""

    DISH = 0.047  # the centre sits this far inboard of the rim's edge of the face
    GROOVE = (0.016, 0.0012, 0.004)  # a fine ring near the rim: its distance inside R_FO, depth and width

    def xf(self, r):
        r = np.asarray(r, float)
        t = np.clip((r - self.R_FI) / (self.R_FO - self.R_FI), 0, 1)
        x = self.x_rim - self.DISH * (1 - (0.55 * t + 0.45 * t * t))
        d, depth, w = self.GROOVE
        return x - depth * np.clip(1 - np.abs(r - (self.R_FO - d)) / (w / 2), 0, 1)

    def xb(self, r):
        return Face.xf(self, r) - (self.t_hub + (self.t_rim - self.t_hub) * np.clip((np.asarray(r) - self.R_FI) / (self.R_FO - self.R_FI), 0, 1))

    def geo(self, n_outer, n_inner, phase_outer=0.0, phase_inner=0.0):
        d, _depth, w = self.GROOVE
        rg = self.R_FO - d
        rs = sorted(set(np.r_[np.linspace(self.R_FI, self.R_FO, 13), rg - w / 2, rg, rg + w / 2].round(5)), reverse=True)
        g = Geo()
        revolve(g, [(float(self.xf(r)), r) for r in rs], n_outer, 0, phase=phase_outer)          # the dish, rim to hub
        revolve(g, [(float(self.xb(r)), r) for r in (self.R_FI, 0.5 * (self.R_FI + self.R_FO), self.R_FO)], n_outer, 0,
                phase=phase_outer)                                                                 # its back
        return g


def rim_geo(axle, v1):
    """The RIM object's parts for one axle: slots 0 rim_alloy_black, 1 hub_nut_alloy, 2 brake_disc_iron"""
    R, W, rim_r = v1.TYRE_R[axle], v1.TYRE_W[axle], v1.RIM_R
    h = W / 2
    hf = h - 0.010
    F = (DishFace if axle == "R" else Face)(h, rim_r)
    r_fo = F.R_FO
    stats = {}

    # Spoke face (a closed dish at the rear), barrel and hub boss: one welded shell of alloy
    face = F.geo(RIM_SEGS, HUB_SEGS)
    face.weld().auto_sharp(33)
    x_fo_f, x_fo_b = float(F.xf(r_fo)), float(F.xb(r_fo))
    barrel = Geo()
    prof = [
        (x_fo_b, r_fo),  # from the face's back along the barrel's bore
        (-hf + 0.010, r_fo),
        (-hf, rim_r + 0.0115),  # the inboard flange
        (-hf + 0.0045, rim_r + 0.019),
        (-hf + 0.012, rim_r),  # bead seat, under the tyre
        (hf - 0.012, rim_r),
        (hf - 0.0060, rim_r + 0.0190),  # outboard flange: its round top, then the lip's face
        (hf - 0.0015, rim_r + 0.0172),
        (hf, rim_r + 0.0120),
        (hf, rim_r - 0.0015),
        (hf - 0.0030, rim_r - 0.0045),  # the lip's inner chamfer, then down to the spoke ring
        (x_fo_f, r_fo),
    ]
    revolve(barrel, prof, RIM_SEGS, 0, sharp=(9, 10))
    barrel.weld().auto_sharp(55)
    hub = Geo()
    x_h, x_hb = float(F.xf(F.R_FI)), float(F.xb(F.R_FI))
    revolve(hub, [(x_h, F.R_FI), (x_h + 0.0045, F.R_FI - 0.004), (x_h + 0.0045, 0.054), (x_h, 0.0495),
                  (x_h, 0.040), (x_hb, F.R_FI)], HUB_SEGS, 0, sharp=(2, 3))
    hub.weld().auto_sharp(40)
    shell = Geo().extend(face).extend(barrel).extend(hub).weld()
    stats["rim_face"], stats["rim_barrel"], stats["rim_hub"] = face.tris(), barrel.tris(), hub.tris()

    # Centre-lock nut: a washer, the hex and the retaining cap
    nut = Geo()
    xs = x_h
    revolve(nut, clockwise_prof([(xs - 0.001, 0.030), (xs - 0.001, 0.0475), (xs + 0.0035, 0.0475), (xs + 0.005, 0.046), (xs + 0.005, 0.030)]),
            32, 1)
    rc = 0.0405  # the hex's corners (70 mm across the flats)
    hexg = Geo()
    revolve(hexg, [(xs + 0.004, 0.022), (xs + 0.004, rc - 0.002), (xs + 0.006, rc), (xs + 0.025, rc), (xs + 0.031, rc - 0.0065),
                   (xs + 0.031, 0.022)], 6, 1, phase=math.pi / 6)
    hexg.weld().auto_sharp(25)
    cap = Geo()
    revolve(cap, [(xs + 0.029, 0.0205), (xs + 0.040, 0.0205), (xs + 0.0405, 0.0185), (xs + 0.0425, 0.0185),
                  (xs + 0.043, 0.0205), (xs + 0.0475, 0.0205), (xs + 0.0505, 0.0170), (xs + 0.0518, 0.0095), (xs + 0.052, 0.0)],
            18, 1, sharp=(1, 2, 3, 4))
    cap.weld().auto_sharp(40)
    nut.weld().auto_sharp(40)
    nut.extend(hexg).extend(cap)
    stats["nut"] = nut.tris()

    # Disc on its bell
    disc = disc_geo(DISC_R[axle], x_bell=x_hb - 0.0005)
    stats.update(disc.pop("stats"))
    g = Geo().extend(shell).extend(nut).extend(disc["bell"]).extend(disc["disc"])
    return g, stats


def clockwise_prof(P):
    return clockwise(P) + [clockwise(P)[0]]


# ---------------------------------------------------------------------------------------------------------------
# Disc and bell
# ---------------------------------------------------------------------------------------------------------------
def disc_geo(r_o, x_bell, grooves=16, face_cols=3, nr=4):
    """A ventilated disc between x_if and x_of (v1's), friction band r_i..r_o: curved grooves cut into the outer
    face, vanes across the gap at the edge; and the alloy bell from the hub's mounting face out to it"""
    x_if, x_of = DISC_X
    plate = 0.0095
    gap_lo, gap_hi = x_if + plate, x_of - plate  # the vane gap along the axle
    r_i = r_o - 0.058
    vent_depth = 0.011
    gw, gd = 0.0028, 0.0016  # groove width and depth
    us = np.linspace(0.0, 1.0, nr + 1)
    rs = r_i + (r_o - r_i) * us

    def centre(k):
        return 2 * math.pi * k / grooves + 0.42 * us - 0.16 * us ** 2

    lines = []  # (angles at each u, x of the face)
    half = (gw / 2) / rs
    for k in range(grooves):
        c, c2 = centre(k), centre(k + 1)
        left, right, nxt = c - half, c + half, c2 - half
        lines += [(left, x_of), (left, x_of - gd), (right, x_of - gd), (right, x_of)]
        for j in range(1, face_cols):
            lines.append((right + (nxt - right) * j / face_cols, x_of))
    # each line's loop round the section, clockwise: down the outer face, the inner edge, up the inner face, the outer
    # edge with the vane channel, back to the outer face
    loops = []
    for th, xface in lines:
        a0, a1 = th[0], th[-1]
        lp = [(xface, rs[m], th[m]) for m in range(nr, -1, -1)]
        lp += [(gap_hi, r_i, a0), (x_if, r_i, a0), (x_if, r_o, a1), (gap_lo, r_o, a1), (gap_lo, r_o - vent_depth, a1),
               (gap_hi, r_o - vent_depth, a1), (gap_hi, r_o, a1), (xface, rs[nr], th[nr])]
        loops.append(lp)
    g = Geo()
    n = len(loops[0])
    base = g.add_v([(x, r * math.cos(a), r * math.sin(a)) for lp in loops for x, r, a in lp])
    L = len(loops)
    for j in range(L):
        j2 = (j + 1) % L
        for i in range(n - 1):
            A, B = base + j * n + i, base + j * n + i + 1
            C, D = base + j2 * n + i + 1, base + j2 * n + i
            g.add_f((A, D, C, B), 2)
    g.weld().auto_sharp(30)
    # Vanes across the gap, seen at the edge between the plates
    vanes = Geo()
    nv, vw = 40, 0.0042
    for k in range(nv):
        a = 2 * math.pi * (k + 0.5) / nv
        ca, sa = math.cos(a), math.sin(a)
        e_r, e_t = np.array([0, ca, sa]), np.array([0, -sa, ca])
        P = []
        for rr in (r_o - vent_depth, r_o - 0.0003):
            for t in (-vw / 2, vw / 2):
                for x in (gap_lo, gap_hi):
                    P.append(np.array([x, 0, 0]) + e_r * rr + e_t * t / (rr / r_o))
        b = vanes.add_v(P)
        # indices: r(0 in, 1 out) * 4 + t(0 -, 1 +) * 2 + x(0 lo, 1 hi)
        vanes.add_f((b + 4, b + 6, b + 7, b + 5), 2)  # outer end
        vanes.add_f((b + 0, b + 4, b + 5, b + 1), 2)  # -t side
        vanes.add_f((b + 2, b + 3, b + 7, b + 6), 2)  # +t side
    vanes.auto_sharp(30)
    g.extend(vanes)

    # Bell: hat section from the hub face to a ring at the disc's inner edge, with drive lugs into the disc
    bell = Geo()
    r_bo = r_i - 0.016
    xb0 = x_bell
    prof = [(xb0, 0.0), (xb0, 0.099), (xb0 - 0.004, 0.1035), (xb0 - 0.012, r_bo), (x_of + 0.002, r_bo), (gap_hi - 0.001, r_bo + 0.001),
            (gap_hi - 0.001, r_bo - 0.009), (xb0 - 0.010, r_bo - 0.011), (xb0 - 0.008, 0.0)]
    revolve(bell, clockwise_prof(prof), 28, 1)
    bell.weld().auto_sharp(35)
    lugs = Geo()
    nl = 10
    r_l = 0.5 * (r_bo + r_i)
    for k in range(nl):
        a = 2 * math.pi * (k + 0.25) / nl
        ca, sa = math.cos(a), math.sin(a)
        e_r, e_t = np.array([0, ca, sa]), np.array([0, -sa, ca])
        lug = Geo()
        P = []
        for rr in (r_bo - 0.004, r_i + 0.005):
            for t in (-0.0075, 0.0075):
                for x in (gap_hi - 0.001, x_of - 0.0006):
                    P.append(np.array([x, 0, 0]) + e_r * rr + e_t * t)
        b = lug.add_v(P)
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3), (0, 2, 6, 4)):
            lug.add_f([b + i for i in f], 1)
        lug.auto_sharp(30, boundary=False)
        bob = Geo()  # the bobbin's head, proud of the outer face
        revolve(bob, [(x_of - 0.002, 0.0052), (x_of + 0.0006, 0.0052), (x_of + 0.0012, 0.0040), (x_of + 0.0012, 0.0)],
                6, 1)
        bob.weld().auto_sharp(35)
        bob.transform(Matrix.Translation(Vector((0, r_l * ca, r_l * sa))))
        lugs.extend(lug).extend(bob)
    bell.extend(lugs)
    return {"disc": g, "bell": bell, "stats": {"disc": g.tris(), "bell": bell.tris()}}


# ---------------------------------------------------------------------------------------------------------------
# Calliper
# ---------------------------------------------------------------------------------------------------------------
def caliper_geo(axle):
    """A monoblock calliper straddling the disc at v1's angle; built for the left side (pistons' faces at +x out)"""
    r_o = DISC_R[axle]
    r_i = r_o - 0.058
    x_d = 0.5 * (DISC_X[0] + DISC_X[1])
    half_t = 0.5 * (DISC_X[1] - DISC_X[0])
    length = 0.215 if axle == "F" else 0.172
    n_pist = 3 if axle == "F" else 2
    r_lo, r_br, r_top = r_i - 0.003, r_o + 0.0045, r_o + 0.0195
    r_mid = 0.5 * (r_lo + r_top)
    phi_c = math.radians(CALIPER_ANG[axle])
    x_out, x_in = x_d + half_t + 0.004, x_d - half_t - 0.004  # the slot's walls
    w_body = 0.033 if axle == "F" else 0.030

    rho_b, rho_t, rho_x = 0.021, 0.009, 0.010  # the side view's corners (bottom, top) and the ends' in plan

    def pull(s, rho):
        d = abs(s) - (length / 2 - rho)
        return 0.0 if d <= 0 else rho - math.sqrt(max(0.0, rho * rho - d * d))

    def section(s):
        """The U-section at arc length s from the middle: in the side view a rounded rectangle along the disc's arc"""
        lo = r_lo + pull(s, rho_b)
        top = r_top - pull(s, rho_t)
        xo2 = x_out + w_body - pull(s, rho_x)
        xi2 = x_in - w_body + pull(s, rho_x)
        k = 0.0055
        pts = [(xo2, lo), (xo2, top), (xi2, top), (xi2, lo), (x_in, lo), (x_in, r_br), (x_out, r_br), (x_out, lo)]
        rad = [k, k, k, k, 0.0025, 0.0, 0.0, 0.0025]
        return clockwise(rounded(pts, rad, 2))

    half = length / 2
    ends = [half - rho_b + rho_b * math.sin(math.radians(t)) for t in (20, 40, 60, 78, 90)]
    mids = list(np.linspace(0, half - rho_b, 6))
    ss = sorted(set([round(v, 7) for v in mids + ends] + [-round(v, 7) for v in mids + ends]))
    angles = [phi_c + s / r_mid for s in ss]
    sections = [section(s) for s in ss]
    g = Geo()
    sweep(g, sections, angles, 0)
    g.weld().auto_sharp(38)
    # Piston bosses on both faces
    r_p = 0.5 * (r_i + r_o) + 0.002
    spacing = 0.043 if axle == "F" else 0.052
    rad_p = [0.0165, 0.0180, 0.0195] if axle == "F" else [0.0175, 0.0185]
    for side in (1, -1):
        xface = (x_out + w_body) if side > 0 else (x_in - w_body)
        for j in range(n_pist):
            s = (j - (n_pist - 1) / 2) * spacing
            a = phi_c + s / r_p
            rp = rad_p[j]
            boss = Geo()
            prof = [(-0.003, rp), (0.0035, rp), (0.0055, rp - 0.002), (0.0058, rp - 0.006), (0.0058, 0.0)]
            revolve(boss, prof, 18, 0)
            boss.weld().auto_sharp(40)
            M = Matrix.Translation(Vector((xface, r_p * math.cos(a), r_p * math.sin(a))))
            if side < 0:
                M = M @ Matrix.Scale(-1, 4, (1, 0, 0))
                boss.f = [f[::-1] for f in boss.f]
            boss.transform(M)
            g.extend(boss)
    # Two bleed nipples on top of the bridge, near the ends
    for s in (-0.62, 0.62):
        a = phi_c + s * (half - rho_b) / r_mid
        nip = Geo()
        revolve(nip, [(r_top - 0.002, 0.0042), (r_top + 0.0022, 0.0042), (r_top + 0.0026, 0.0028), (r_top + 0.0046, 0.0028),
                      (r_top + 0.0050, 0.0)], 8, 0)
        nip.weld().auto_sharp(40)
        # the revolve is about X: turn it so its axis points out along the radius at angle a, at the disc's mid-plane
        M = Matrix.Translation(Vector((x_d + (0.012 if s > 0 else -0.012), 0, 0))) @ Matrix.Rotation(a, 4, "X") @ Matrix.Rotation(math.pi / 2, 4, "Z")
        nip.transform(M)
        g.extend(nip)
    return g


# ---------------------------------------------------------------------------------------------------------------
# Objects and the rig
# ---------------------------------------------------------------------------------------------------------------
def make_object(name, geo: Geo, materials):
    """A mesh object from a Geo: material slots, smooth faces, the Geo's sharp edges"""
    old = bpy.data.meshes.get(name)
    if old is not None and old.users == 0:  # left by an earlier build of the same wheels (v2's occluder pass)
        bpy.data.meshes.remove(old)
    me = bpy.data.meshes.new(name)
    me.from_pydata(geo.v, [], geo.f)
    for mt in materials:
        me.materials.append(mt)
    me.polygons.foreach_set("material_index", geo.m)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    edge_index = {}
    for e in me.edges:
        a, b = e.vertices
        edge_index[(min(a, b), max(a, b))] = e.index
    vals = [False] * len(me.edges)
    for a, b in geo.sharp:
        k = edge_index.get((min(a, b), max(a, b)))
        if k is not None:
            vals[k] = True
    attr = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    attr.data.foreach_set("value", vals)
    me.validate(clean_customdata=False)  # after the attributes, which it keeps with what it keeps
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def build_axle(v1, axle):
    """(tyre, rim, calliper) geometry of one axle, for a left wheel without camber"""
    tyre = tyre_geo(v1.TYRE_R[axle], v1.TYRE_W[axle], v1.RIM_R)
    rim, stats = rim_geo(axle, v1)
    cal = caliper_geo(axle)
    stats.update({"tyre": tyre.tris(), "caliper": cal.tris(), "RIM": rim.tris()})
    for k, n in stats.items():
        STATS[f"{axle}:{k}"] = n
    return tyre, rim, cal


def build_wheels(v1, pal, car=None):
    """Drop-in for v1.place_wheels(pal, car): WHEEL_xx (with _RIM and _TYRE) and HUB_xx (with _caliper) per corner,
    named, parented and placed as v1 does. Returns {corner: (WHEEL_xx empty, centre, calliper object)}."""
    out = {}
    cache = {}
    for corner in ("LF", "RF", "LR", "RR"):
        side, axle, centre = v1.corner_frame(corner)
        hub = bpy.data.objects.new(f"WHEEL_{corner}", None)
        bpy.context.scene.collection.objects.link(hub)
        hub.empty_display_size = 0.2
        hub.location = centre
        if car is not None:
            hub.parent = car
        if axle not in cache:
            cache[axle] = build_axle(v1, axle)
        tyre_g, rim_g, cal_g = cache[axle]
        # camber: the top leans in (towards -x on the left before mirroring); a turn about the car's y axis
        cam = Matrix.Rotation(math.radians(v1.CAMBER_DEG[axle]), 4, "Y")
        for g, suffix, mats in ((tyre_g, "TYRE", [pal["tyre"]]), (rim_g, "RIM", [pal["rim"], pal["nut"], pal["disc"]])):
            o = make_object(f"WHEEL_{corner}_{suffix}", g, mats)
            o.data.transform(cam)
            if side < 0:
                o.data.transform(Matrix.Scale(-1, 4, (1, 0, 0)))
                o.data.flip_normals()
            o.name = o.data.name = f"WHEEL_{corner}_{suffix}"
            o.parent = hub
            o.location = (0, 0, 0)
        hub_node = bpy.data.objects.new(f"HUB_{corner}", None)
        bpy.context.scene.collection.objects.link(hub_node)
        hub_node.location = centre
        if car is not None:
            hub_node.parent = car
        cal = make_object(f"HUB_{corner}_caliper", cal_g, [pal["caliper"]])
        cal.data.transform(cam)
        if side < 0:
            cal.data.transform(Matrix.Scale(-1, 4, (1, 0, 0)))
            cal.data.flip_normals()
        cal.name = cal.data.name = f"HUB_{corner}_caliper"
        cal.parent = hub_node
        cal.location = (0, 0, 0)
        out[corner] = (hub, centre, cal)
    return out
