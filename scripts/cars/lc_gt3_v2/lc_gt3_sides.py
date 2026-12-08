"""LC-GT3 sides: what concept 03 draws between the wheels, low on the body.
  - the front wing's trailing edge (`build_wing_blade`): behind each front wheel the wing keeps its width back to a
    raked trailing edge standing proud of the door, which carries on forward underneath it; the gap between the two is
    dark (the body under the wing's skin is painted black: `CHANNEL`, lc_gt3_v2.paint_channel), so from behind it reads
    as the wheel arch's outlet channel. A slim black slot stands high on the wing
  - the gill box under the wing's lower edge (`build_gill_box`): a flat carbon panel from the arch back to a raked
    rear edge that carries the trailing edge down to the skirt's blade, with two slots parallel to that edge, and
    vanes in its open back
  - the side skirts: a flat, straight carbon blade with a thin edge and clipped corners, under a plain carbon riser
    that follows the sill (`build_skirt`, called from lc_gt3_v2.build_skirt)
  - the exhaust outlets: a slim dark oval set flush into each riser ahead of the rear wheel, a carbon lip round a
    black sleeve with the pipe's mouth inside it; nothing bright (`exhaust_recess` cuts the body behind it,
    `build_exhaust` cuts the riser and adds the trim)
Everything is placed by probing the shell as it stands, on the left (+x) side, and mirrored. Runs inside Blender with
the v1 script as `v1`."""
import json, math
import bpy, bmesh
import numpy as np

X_OUT = 1.25   # outside the body, where the cutters end
LAST = {}      # the risers build_skirt made (left, right), for build_exhaust to cut the outlets through


# ---------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------
def side_x(probe, y, z):
    """The body's side (its x) seen from the left at (y, z); None where there is none"""
    loc, _n = probe.surface("x", float(y), float(z))
    return None if loc is None else float(loc[0])


def obj_from(name, verts, faces, mats, face_mats=None, mirror=False, solid=False):
    """A mesh object; `mirror` makes the right side's copy; `solid` (a closed mesh) sets its faces to look outwards"""
    V = np.asarray(verts, float); F = [tuple(f) for f in faces]
    if mirror:
        V = V * np.array([-1.0, 1.0, 1.0]); F = [f[::-1] for f in F]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], F)
    for m in mats:
        me.materials.append(m)
    if face_mats is not None:
        me.polygons.foreach_set("material_index", list(face_mats))
    me.validate()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new(); bm.from_mesh(me)
    if solid:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4], quad_method="BEAUTY", ngon_method="EAR_CLIP")
    bm.to_mesh(me); bm.free()
    return o


class Pieces:
    """Collects flat pieces (each with a material slot); `want` turns a piece to look along a direction"""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def add(self, verts, faces, slot, want=None):
        V = np.asarray(verts, float); faces = [tuple(f) for f in faces]
        if want is not None:
            n = np.zeros(3)
            for f in faces:
                P = V[list(f)]
                n += np.cross(P[1] - P[0], P[2] - P[0])
            if float(n @ np.asarray(want, float)) < 0:
                faces = [f[::-1] for f in faces]
        k = len(self.v)
        self.v += [tuple(p) for p in V]; self.f += [tuple(i + k for i in f) for f in faces]; self.m += [slot] * len(faces)

    def emit(self, name, mats, mirror=False):
        return obj_from(name, self.v, self.f, mats, self.m, mirror=mirror)


def inset_convex(poly, d):
    """A convex outline moved in by d (per edge, or one d for all), its corners kept sharp"""
    P = np.asarray(poly, float); n = len(P)
    d = np.full(n, d, float) if np.isscalar(d) else np.asarray(d, float)   # d[i]: for the edge from P[i] to P[i + 1]
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    lines = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]; t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]]) * (1.0 if area > 0 else -1.0)   # into the outline
        lines.append((a + nrm * d[i], t))
    out = []
    for i in range(n):
        (p0, t0), (p1, t1) = lines[i - 1], lines[i]
        s = np.linalg.solve(np.array([t0, -t1]).T, p1 - p0)
        out.append(p0 + t0 * s[0])
    return np.array(out)


def stadium_loop(cy, cz, length, height, n=10):
    """A slim oval (two half circles joined by straights), centred, long along y; anticlockwise in (y, z)"""
    r = 0.5 * height; h = 0.5 * length - r
    pts = [(cy + h + r * math.sin(a), cz - r * math.cos(a)) for a in np.linspace(0, np.pi, n)]
    pts += [(cy - h - r * math.sin(a), cz + r * math.cos(a)) for a in np.linspace(0, np.pi, n)]
    return np.array(pts)


# ---------------------------------------------------------------------------------------------------------------
# The front wing's trailing edge and the gill box under it
# ---------------------------------------------------------------------------------------------------------------
# z_low .. z_top: the blade's height (its step fades out between z_full and z_top, into the shoulder's crease);
# its trailing edge at te_y at z_low, raked forward by te_rake (m per m) going up; `flare`: how much wider than the
# arch's lip it ends; `thick`: its edge. The arch is lc_gt3_body.cut_arches' (centre and radius, front axle)
WING = dict(z_low=0.315, z_full=0.50, z_top=0.66, te_y=-0.75, te_rake=0.20, flare=0.008, thick=0.006, lip_gap=0.004,
            x_max=1.0235, arch=(-1.35, 0.344, 0.362), rows=16, cols=10,
            slot=dict(y=-0.885, z=(0.48, 0.60), width=0.013))
# The gill box: its top `gap` under the blade's lower edge, its foot on the skirt's blade at z_foot, the rear edge
# raked back to foot_y; the outer face x_foot out at its foot; slots `slot_w` wide at `slots` (m ahead of the rear edge)
# from z_slot[0] to z_slot[1]; `vanes` in its open back, `vane_len` long
GILL = dict(gap=0.006, z_foot=0.071, foot_y=-0.50, front_foot_y=-0.985, x_foot=0.984, slots=(0.040, 0.098), slot_w=0.03,
            z_slot=(0.10, 0.28), slot_depth=0.025, vanes=2, vane_len=0.09, vane_thick=0.004, back=0.03)


def te_y(w, z):
    return w["te_y"] - (z - w["z_low"]) * w["te_rake"]


def arch_y(w, z, clear=0.0):
    cy, cz, r = w["arch"]
    return cy + math.sqrt(max((r + clear) ** 2 - (z - cz) ** 2, 1e-6))


def _ramp(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def blade_x(probe, w, y, z):
    """The blade's outer skin at (y, z): the body's side there and, growing from the arch's lip to the trailing edge,
    what it takes to keep the lip's width (and `flare` more)"""
    ya, ye = arch_y(w, z, w["lip_gap"]), te_y(w, z)
    body = side_x(probe, y, z)
    hold = side_x(probe, ya + 0.012, z)
    end = side_x(probe, ye, z)
    if body is None or hold is None or end is None:
        return None
    fade = _ramp((w["z_top"] - z) / (w["z_top"] - w["z_full"]))
    proud = max(0.0, min(hold + w["flare"], w["x_max"]) - end) * fade
    t = min(1.0, max(0.0, (y - ya) / (ye - ya)))
    return body + 0.0008 + proud * t


def channel_region(w=WING, g=GILL):
    """The body under the wing's skin and behind the gill box, in the side view (lc_gt3_regions anchors and seeds):
    what shows through the gap behind the trailing edge and through the box's slots"""
    zl, zt = w["z_low"], w["z_top"] - 0.03
    a = [("x", arch_y(w, zt, 0.03), zt, "c"), ("x", te_y(w, zt) - 0.014, zt, "c"), ("x", te_y(w, zl) - 0.014, zl + 0.01, "c"),
         ("x", w["te_y"] + g["back"] - 0.004, zl - g["gap"], "c"), ("x", g["foot_y"] + g["back"] - 0.004, g["z_foot"] + 0.012, "c"),
         ("x", g["front_foot_y"] + 0.02, g["z_foot"] + 0.012, "c"), ("x", arch_y(w, zl, 0.03), zl, "c"),
         ("x", arch_y(w, 0.5, 0.03), 0.5)]
    seeds = [("x", -0.9, 0.45), ("x", -0.85, 0.2), ("x", -0.65, 0.15)]
    return a, seeds


def build_wing_blade(v1, pal, parts, probe, w=WING):
    """The wing's skin from the arch's lip back to its trailing edge: paint outside and on its edges, black inside"""
    zs = np.linspace(w["z_low"], w["z_top"], w["rows"]); nc = w["cols"]; th = w["thick"]
    grid = []
    for z in zs:
        ya, ye = arch_y(w, z, w["lip_gap"]), te_y(w, z)
        row = []
        for t in np.linspace(0.0, 1.0, nc):
            y = ya + (ye - ya) * t
            x = blade_x(probe, w, y, z)
            if x is None:
                return None
            row.append((x, y, float(z)))
        grid.append(row)
    G = np.array(grid); nr = len(zs)
    P = Pieces(); out = np.array([1.0, 0.0, 0.0])
    outer = [tuple(p) for p in G.reshape(-1, 3)]
    inner = [(p[0] - th, p[1], p[2]) for p in outer]
    quads = [(j * nc + i, j * nc + i + 1, (j + 1) * nc + i + 1, (j + 1) * nc + i) for j in range(nr - 1) for i in range(nc - 1)]
    P.add(outer, quads, 0, want=out)
    P.add(inner, quads, 1, want=-out)
    # the edges: trailing (paint), lower (paint), and the hidden ones ahead and above
    def rim(idx, slot, want):
        k = len(idx)
        P.add([outer[i] for i in idx] + [inner[i] for i in idx], [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)], slot, want=want)
    rim([j * nc + nc - 1 for j in range(nr)], 0, (0.0, 1.0, 0.0))
    rim(list(range(nc)), 0, (0.0, 0.0, -1.0))
    rim([j * nc for j in range(nr)], 1, (0.0, -1.0, 0.0))
    rim([(nr - 1) * nc + i for i in range(nc)], 0, (0.0, 0.0, 1.0))
    # the slim slot high on the wing: a black stadium lying on the skin
    s = w["slot"]; r = 0.5 * s["width"]; z0, z1 = s["z"]
    S = Pieces(); rows = []
    for z in np.linspace(z0, z1, 13):
        # (a stadium: its half width closes over the last r at each end)
        e = min(z - z0, z1 - z)
        h = r if e >= r else math.sqrt(max(r * r - (r - e) ** 2, 0.0))
        h = max(h, 0.0008)
        rows.append([((blade_x(probe, w, s["y"] + d, z) or G[0, 0, 0]) + 0.0015, s["y"] + d, float(z)) for d in (-h, h)])
    sv = [p for row in rows for p in row]
    S.add(sv, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(rows) - 1)], 0, want=out)
    for mirror in (False, True):
        o = P.emit("wing_blade", [pal["paint"], pal["black"]], mirror=mirror)
        v1.shade_smooth(o, 40)
        parts.append(o)
        parts.append(S.emit("wing_slot", [pal["black"]], mirror=mirror))
    return dict(te=[[round(te_y(w, z), 3), round(float(z), 3)] for z in (w["z_low"], w["z_top"])],
                proud=round(float(G[0, -1, 0] - (side_x(probe, te_y(w, w["z_low"]), w["z_low"]) or 0.0)), 3),
                x_te=round(float(G[:, -1, 0].max()), 4))


def build_gill_box(v1, pal, parts, probe, w=WING, g=GILL):
    """The carbon box under the wing's lower edge: outer panel with two raked slots, top and rear frame, vanes in
    its open back"""
    zt, zf = w["z_low"] - g["gap"], g["z_foot"]
    A = np.array([arch_y(w, zt, w["lip_gap"] + 0.004), zt]); M = np.array([te_y(w, w["z_low"]), zt])
    Fo = np.array([g["foot_y"], zf]); Gp = np.array([g["front_foot_y"], zf])
    rake = (Fo[0] - M[0]) / (M[1] - Fo[1])                     # the rear edge: m back per m down

    def rear_y(z):
        return M[0] + (zt - z) * rake

    def front_y(z):
        return A[0] + (Gp[0] - A[0]) * (zt - z) / (zt - zf)

    xa = (blade_x(probe, w, A[0], w["z_low"]) or 1.0) - 0.004; xm = (blade_x(probe, w, M[0], w["z_low"]) or 1.0) - 0.004

    def face_x(y, z, depth=0.0):
        top = xa + (xm - xa) * min(1.0, max(0.0, (y - A[0]) / (M[0] - A[0])))
        k = (zt - z) / (zt - zf)
        return top + (g["x_foot"] - top) * k - depth

    def at(y, z, depth=0.0):
        return (face_x(y, z, depth), y, z)

    out = np.array([1.0, 0.0, 0.0]); box = Pieces()
    z0, z1 = g["z_slot"]; sw = g["slot_w"]
    zrows = [zf, z0, z1, zt]
    # the outer panel, in three bands; the middle one in strips between the slots
    for zl, zh, cuts in ((zf, z0, ()), (z0, z1, g["slots"]), (z1, zt, ())):
        edges = [0.0] + [v for d in sorted(cuts) for v in (d, d + sw)] + [None]
        for k in range(0, len(edges), 2):
            d0, d1 = edges[k], edges[k + 1]
            ya_l, ya_h = rear_y(zl) - d0, rear_y(zh) - d0
            yb_l, yb_h = (front_y(zl), front_y(zh)) if d1 is None else (rear_y(zl) - d1, rear_y(zh) - d1)
            box.add([at(ya_l, zl), at(ya_h, zh), at(yb_h, zh), at(yb_l, zl)], [(0, 1, 2, 3)], 0, want=out)
    # the slots' walls and floors (black)
    for d in g["slots"]:
        q = [(rear_y(z0) - d, z0), (rear_y(z1) - d, z1), (rear_y(z1) - d - sw, z1), (rear_y(z0) - d - sw, z0)]
        cen = np.mean(q, axis=0)
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            box.add([at(*a), at(*b), at(*b, g["slot_depth"]), at(*a, g["slot_depth"])], [(0, 1, 2, 3)], 1,
                    want=np.r_[0.0, cen - 0.5 * (np.array(a) + np.array(b))])
        box.add([at(*p, g["slot_depth"]) for p in q], [(0, 1, 2, 3)], 1, want=out)
    # the top (under the blade's lower edge) and the front edge, back to the body
    def body(y, z):
        x = side_x(probe, y, max(z, 0.09))
        return ((x if x is not None else 0.93) - 0.004, y, z)
    box.add([at(A[0], zt), at(M[0], zt), body(M[0], zt), body(A[0], zt)], [(0, 1, 2, 3)], 0, want=(0.0, 0.0, 1.0))
    box.add([at(A[0], zt), at(Gp[0], zf), body(Gp[0], zf), body(A[0], zt)], [(0, 1, 2, 3)], 0, want=(0.0, -1.0, 0.0))
    # the rear edge: a carbon rim as thick as the blade's, then the open back with its vanes
    th = w["thick"]
    box.add([at(M[0], zt), at(Fo[0], zf), at(Fo[0], zf, th), at(M[0], zt, th)], [(0, 1, 2, 3)], 0, want=(0.0, 1.0, 0.0))
    bm_, bf_ = body(M[0] + g["back"], zt), body(Fo[0] + g["back"], zf)
    # (the back wall, black, set in from the rear edge so the opening has depth)
    setback = 0.06
    box.add([at(M[0] - setback, zt, th), at(Fo[0] - setback, zf, th), body(Fo[0] - setback + g["back"], zf), body(M[0] - setback + g["back"], zt)],
            [(0, 1, 2, 3)], 1, want=(0.0, 1.0, 0.0))
    vanes = Pieces()
    for k in range(1, g["vanes"] + 1):
        f = k / (g["vanes"] + 1.0)
        def vp(z, dy, side):
            o_ = np.array(at(rear_y(z), z, th)); b_ = np.array(body(rear_y(z) + g["back"], z))
            p = o_ + (b_ - o_) * f
            return (p[0] + side * 0.5 * g["vane_thick"], p[1] - dy, z)
        ring = []
        for z in (zf + 0.004, zt - 0.004):
            ring += [vp(z, 0.0, 1), vp(z, g["vane_len"], 1), vp(z, g["vane_len"], -1), vp(z, 0.0, -1)]
        vanes.add(ring, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0), (4, 5, 6, 7)], 0)
    for mirror in (False, True):
        parts.append(box.emit("gill_box", [pal["carbon"], pal["black"]], mirror=mirror))
        parts.append(obj_from("gill_vane", vanes.v, vanes.f, [pal["carbon"]], vanes.m, mirror=mirror, solid=True))
    return dict(top=[[round(float(A[0]), 3), round(float(M[0]), 3)], round(float(zt), 3)], foot=[round(float(Gp[0]), 3), round(float(Fo[0]), 3)],
                x=[round(float(xa), 3), round(float(xm), 3), g["x_foot"]])


def build_wing_cutaway(v1, pal, parts, probe):
    rep = dict(blade=build_wing_blade(v1, pal, parts, probe), gill=build_gill_box(v1, pal, parts, probe))
    print("wing cutaway", json.dumps(rep))
    return rep


# ---------------------------------------------------------------------------------------------------------------
# The side skirts
# ---------------------------------------------------------------------------------------------------------------
def riser_face(probe, sk, ys):
    """The riser's outer face at each station: (x at its top, x at its foot), just proud of the sill and straight
    down from it with a little draft"""
    zt = sk["z_top"]
    x = np.array([side_x(probe, y, zt - sk["top_bevel"]) or np.nan for y in ys])
    x = np.interp(ys, ys[np.isfinite(x)], x[np.isfinite(x)]) + sk["stand"]
    return x, x + sk["draft"]


def build_skirt(v1, pal, parts, probe, sk, exhaust=None):
    """Concept 03's side skirt: a flat carbon blade, straight from behind the front wheel to ahead of the rear wheel,
    thin at its edge and its outer corners clipped; and a plain carbon riser from the cutaway's back edge to the
    blade's end, standing just proud of the sill. Returns the risers (left, right)"""
    z0, t, e = sk["z0"], sk["blade"], sk["edge"]
    c, ch = sk["corner"], sk["chamfer"]
    xi, xo, y0, y1 = sk["x_in"], sk["x_out"], sk["y0"], sk["y1"]
    plan = [(xi, y0), (xo - c, y0), (xo, y0 + c), (xo, y1 - c), (xo - c, y1), (xi, y1)]
    # the underside, cut back from the outer edges so the edge itself is thin
    k = ch * math.tan(math.pi / 8)
    under = [(xi, y0 + ch), (xo - c - k, y0 + ch), (xo - ch, y0 + c + k), (xo - ch, y1 - c - k), (xo - c - k, y1 - ch), (xi, y1 - ch)]
    n = len(plan)
    bv = [(x, y, z0 + t) for x, y in plan] + [(x, y, z0 + t - e) for x, y in plan] + [(x, y, z0) for x, y in under]
    bf = [tuple(range(n)), tuple(range(3 * n - 1, 2 * n - 1, -1))]
    for r in (0, 1):
        bf += [(r * n + i, (r + 1) * n + i, (r + 1) * n + (i + 1) % n, r * n + (i + 1) % n) for i in range(n)]
    # the riser: one section along the sill
    ys = np.linspace(sk["riser_y0"], y1 - sk["riser_short"], sk["stations"])
    xt, xf = riser_face(probe, sk, ys)
    xf = np.minimum(xf, xo - sk["blade_min"])            # the blade always shows outside the riser's foot
    xt = np.minimum(xt, xf)
    zb, zt, bev = z0 + t, sk["z_top"], sk["top_bevel"]
    rows = [[(xi, zb), (b, zb), (a, zt - bev), (a - bev, zt), (xi, zt)] for a, b in zip(xt, xf)]
    m = 5
    rv = [(x, float(y), z) for y, row in zip(ys, rows) for x, z in row]
    rf = [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(len(ys) - 1) for i in range(m)]
    rf += [tuple(range(m)), tuple((len(ys) - 1) * m + i for i in range(m))]
    risers = LAST["risers"] = []
    for mirror in (False, True):
        parts.append(obj_from("skirt", bv, bf, [pal["carbon"]], mirror=mirror, solid=True))
        risers.append(obj_from("skirt_riser", rv, rf, [pal["carbon"]], mirror=mirror, solid=True))
    parts += risers
    print("skirt", json.dumps(dict(blade=dict(y=[y0, y1], x=[xi, xo], z=[z0, z0 + t], edge=e),
                                   riser=dict(y=[round(float(ys[0]), 3), round(float(ys[-1]), 3)], top=zt,
                                              x=[round(float(xt.min()), 3), round(float(xt.max()), 3)]))))
    return risers


# ---------------------------------------------------------------------------------------------------------------
# The exhaust outlets
# ---------------------------------------------------------------------------------------------------------------
def outlet_face(probe, sk, y, z):
    """The riser's face (its x) at (y, z), as build_skirt makes it"""
    xt, xf = riser_face(probe, sk, np.array([y - 0.001, y, y + 0.001]))
    xf = min(float(xf[1]), sk["x_out"] - sk["blade_min"]); xt = min(float(xt[1]), xf)
    zb, zt = sk["z0"] + sk["blade"], sk["z_top"] - sk["top_bevel"]
    return xf + (xt - xf) * (z - zb) / (zt - zb)


def exhaust_recess(v1, shell, pal, e, sk):
    """The body behind each outlet: a black pocket for the outlet's sleeve to sit in"""
    probe = v1.Probe(shell)
    loop = stadium_loop(e["y"], e["z"], e["length"] + 2 * e["clear"], e["height"] + 2 * e["clear"])
    xin = outlet_face(probe, sk, e["y"], e["z"]) - e["depth"] - 0.004
    shell = v1.recess(shell, loop, "x", xin, 2.0, pal["black"])
    shell = v1.recess(shell, loop, "x", -2.0, -xin, pal["black"])
    return shell


def build_exhaust(v1, pal, parts, probe, e, sk, risers):
    """A slim oval outlet through each riser: the riser is cut, and a carbon lip, a black sleeve and the pipe's mouth
    (black, set back inside the sleeve) are set in it"""
    loop = stadium_loop(e["y"], e["z"], e["length"], e["height"])
    n = len(loop)
    x0 = outlet_face(probe, sk, e["y"], e["z"])

    def ring(grow, proud):
        q = v1.offset_poly(loop, grow) if grow else loop
        return [(outlet_face(probe, sk, y, z) + proud, y, z) for y, z in q]

    def flat(grow, x):
        q = v1.offset_poly(loop, grow) if grow else loop
        return [(x, y, z) for y, z in q]

    def band(a, b):
        return a + b, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]

    out = np.array([1.0, 0.0, 0.0]); P = Pieces()
    lip = [ring(e["lip"], -0.001), ring(e["lip"] * 0.6, e["proud"]), ring(0.0, e["proud"]), ring(-0.0015, e["proud"] - 0.002)]
    for a, b in zip(lip[:-1], lip[1:]):
        P.add(*band(a, b), 0, want=out)
    xin = x0 - e["depth"]
    P.add(*band(lip[-1], flat(-0.0015, xin)), 1, want=-out)                    # the sleeve (seen from inside)
    P.add(flat(-0.0015, xin), [tuple(range(n))], 1, want=out)                  # its end
    # the pipe: an oval tube standing in the sleeve, its mouth set back from the lip
    xm = x0 - e["pipe_back"]; w = e["pipe_wall"]; gap = e["pipe_gap"]
    P.add(*band(flat(-gap, xm), flat(-gap - w, xm)), 2, want=out)              # the mouth's rim
    P.add(*band(flat(-gap, xm), flat(-gap, xin)), 2, want=out)                 # outside (a sliver shows in the gap)
    P.add(*band(flat(-gap - w, xm), flat(-gap - w, xin)), 1, want=-out)        # inside
    cutter_loop = v1.offset_poly(loop, 0.001)
    for riser, mirror in zip(risers, (False, True)):
        lo, hi = (-2.0, -(xin - 0.004)) if mirror else (xin - 0.004, 2.0)
        cut = v1.prism_solid(cutter_loop, "x", lo, hi, pal["black"], "outlet_cutter")
        v1.boolean(riser, cut)
        parts.append(P.emit("exhaust_outlet", [pal["carbon"], pal["grille"], pal["black"]], mirror=mirror))
    print("exhaust", json.dumps(dict(y=[round(float(loop[:, 0].min()), 3), round(float(loop[:, 0].max()), 3)],
                                     z=[round(float(loop[:, 1].min()), 3), round(float(loop[:, 1].max()), 3)],
                                     x_face=round(x0, 3), depth=e["depth"])))
