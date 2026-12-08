"""LC-GT3 v2: the body fitted to concept 03 through cameras matched on its wheels. Runs inside Blender with the v1
script loaded as `v1` (helpers, palette, parts, rig and export) and the shell / knife modules."""
import bpy, json, math, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
def J(name): return json.load(open(os.path.join(HERE, name)))

def resample(loop, n):
    P = np.array(loop, float); P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]

def ring_centre_px(ring, n=160):
    """The LED ring's centre line in pixels: outer and inner edges resampled from matching start angles, averaged"""
    o, i = np.array(ring["outer"], float), np.array(ring["inner"], float)
    c = o.mean(0)
    def by_angle(P):
        a = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]); k = np.argmin(np.abs(a - np.pi)); P = np.roll(P, -k, 0)
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        if area < 0: P = P[::-1]
        a = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]); P = np.roll(P, -int(np.argmin(np.abs(a - np.pi))), 0)
        return resample(P, n)
    return 0.5 * (by_angle(o) + by_angle(i))

def ray_hits(cam, px, bvh, K):
    eye = cam.matrix_world.translation.copy(); out = []
    for u, v in px:
        h = bvh.ray_cast(eye, K.ray_dir(cam, u, v), 30.0)
        out.append(np.array(h[0]) if h[0] is not None else None)
    return out

def symmetric_outline(P3, n=120):
    """A closed outline in the (x, z) plane, symmetric about x = 0, from 3D points seen from one side: polar radius
    about the centre, averaged with its mirror image"""
    Q = np.array([p for p in P3 if p is not None])
    xz = Q[:, [0, 2]]; c = np.array([0.0, xz[:, 1].mean()])
    ang = np.arctan2(xz[:, 1] - c[1], xz[:, 0] - c[0]); r = np.linalg.norm(xz - c, axis=1)
    A = np.r_[ang, np.pi - ang]; R = np.r_[r, r]; A = (A + np.pi) % (2 * np.pi) - np.pi
    o = np.argsort(A); A, R = A[o], R[o]
    t = np.linspace(-np.pi, np.pi, n, endpoint=False)
    Rw = np.interp(t, np.r_[A - 2*np.pi, A, A + 2*np.pi], np.r_[R, R, R])
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2); k /= k.sum()
    Rw = np.convolve(np.r_[Rw[-3:], Rw, Rw[:3]], k, "same")[3:-3]
    ys = Q[:, 1]
    return np.c_[c[0] + Rw * np.cos(t), c[1] + Rw * np.sin(t)], float(np.median(ys)), float(ys.min()), float(ys.max())

def lozenge(v1, K, shell, pal, parts, cam, ring, end, depth=0.075, light="light_front", name="front"):
    bvh = BVHTree.FromObject(shell, bpy.context.evaluated_depsgraph_get())
    hits = ray_hits(cam, ring_centre_px(ring), bvh, K)
    outline, ymed, ymin, ymax = symmetric_outline(hits)
    probe = v1.Probe(shell)
    ring3 = []
    for u, v in outline:
        loc, _n = probe.surface("y", u, v, from_hi=(end > 0))
        ring3.append((u, (loc[1] if loc is not None else ymed) + (0.001 if end > 0 else -0.001), v))
    ring3 = np.array(ring3)
    if end < 0:   # nose: the recess goes in towards +y
        back = ring3[:, 1].max() + depth
        shell = v1.recess(shell, outline, "y", ring3[:, 1].min() - 0.4, back, pal["black"])
        panel_y = back - 0.006
    else:
        back = ring3[:, 1].min() - depth
        shell = v1.recess(shell, outline, "y", back, ring3[:, 1].max() + 0.4, pal["black"])
        panel_y = back + 0.006
    parts.append(v1.polyline_tube([tuple(p) for p in ring3], 0.0085, pal[light], f"{name}_led_ring"))
    grille = v1.textured_mat("grille_mesh_insert", v1.mesh_texture())
    parts.append(v1.flat_panel(v1.offset_poly(outline, -0.002), "y", panel_y, grille, f"grille_{name}", uv_scale=0.06))
    return shell, outline, ring3


def vents_from_image(v1, K, shell, pal, parts, cam, loops, depth=0.035):
    """Each vent outline on the concept (seen on the car's +x side) is cast onto the shell, its top-view outline made
    symmetric, recessed into the bonnet or wing top, and filled with louvres; the -x side's is its mirror image"""
    bvh = BVHTree.FromObject(shell, bpy.context.evaluated_depsgraph_get())
    probe = v1.Probe(shell)
    for loop in loops:
        px = resample(loop, 48)
        hits = [h for h in ray_hits(cam, px, bvh, K) if h is not None]
        if len(hits) < 10:
            continue
        xy = np.array([(h[0], h[1]) for h in hits])
        xy = v1.rounded_poly([tuple(p) for p in xy[::3]], 0.02)
        for side in (1, -1):
            pp = np.array([(side * abs(x), y) for x, y in xy])
            if side < 0:
                pp = pp[::-1]
            zs = [probe.surface("z", u, v)[0] for u, v in pp]
            zs = [z[2] for z in zs if z is not None]
            if not zs:
                continue
            zmin = min(zs)
            shell = v1.recess(shell, pp, "z", zmin - depth, 2.0, pal["grille"])
            n = max(4, int(np.ptp(pp[:, 1]) / 0.035))
            parts += v1.louvres(pp, "z", zmin - 0.004, 0.02, n, pal["black"], along="v", tilt=-30)
            probe = v1.Probe(shell)
    return shell


# ---------------------------------------------------------------------------------------------------------------
# Aero and small parts, placed to concept 03 (positions checked by overlay through the matched cameras)
# ---------------------------------------------------------------------------------------------------------------
P = dict(
    # the housing's centre, span (x), height, depth ahead of / behind its centre, and sweep (its outer end further
    # back); the stalk's foot on the door top at (foot_y, foot_z), out to its elbow under the housing (both views'
    # mirror triangulated: housing 0.86 to 1.07 out, top at z 0.924, stalk foot 0.79 high on the door)
    mirror=dict(c=(0.965, -0.040, 0.885), span=0.205, h=0.090, d_front=0.060, d_rear=0.026, sweep=9.0,
                foot_y=-0.05, foot_z=0.80, elbow=(0.987, -0.042, 0.813), chord=0.034, thick=0.011),
    # the skirt (lc_gt3_sides.build_skirt). The blade: flat, from y0 (behind the front tyre, clear of it on full lock)
    # to y1, its underside at z0, `blade` thick but `edge` at its edge (the underside cut back by `chamfer`), out to
    # x_out, its outer corners clipped by `corner`. The riser: from riser_y0 (the foot of the gill box's rear edge,
    # lc_gt3_sides.GILL["foot_y"]) to the blade's end, `stand` proud of the sill (probed) at z_top, where it is
    # bevelled back into the body, and `draft` further out at its foot, but never nearer than blade_min to the
    # blade's edge
    skirt=dict(y0=-1.02, y1=0.955, x_in=0.80, x_out=0.995, z0=0.058, blade=0.012, edge=0.005, chamfer=0.008, corner=0.03,
               riser_y0=-0.488, riser_short=0.0, stations=25, z_top=0.15, top_bevel=0.012, stand=0.006, draft=0.012,
               blade_min=0.02),
    # a side exit ahead of each rear wheel (Art. 257A), in the skirt's riser: a slim oval `length` by `height` centred
    # at (y, z), a carbon lip `lip` wide and `proud` of the riser round a black sleeve `depth` deep, the pipe's mouth
    # (black) pipe_back inside it; `clear`: the body's pocket round the sleeve. Its rearmost point is 0.35 m ahead of
    # the filler
    exhaust=dict(y=0.83, z=0.107, length=0.115, height=0.038, lip=0.005, proud=0.002, depth=0.06, clear=0.004,
                 pipe_back=0.014, pipe_gap=0.005, pipe_wall=0.003),
    filler=dict(y=1.24, z=0.86),                          # right rear quarter, 0.35 m behind the exits (Art. 401)
)

def _sides():
    import importlib
    import lc_gt3_sides as SD
    return SD


def build_skirt(v1, pal, parts, probe, sk):
    """Concept 03's side skirt: a flat, straight carbon blade with a thin edge under a plain carbon riser that follows
    the sill (lc_gt3_sides.build_skirt)"""
    return _sides().build_skirt(v1, pal, parts, probe, sk)


def exhaust_recess(v1, shell, pal, p=P, depth=None):
    """The body behind each exhaust outlet: a black pocket for the outlet's sleeve (lc_gt3_sides.exhaust_recess)"""
    return _sides().exhaust_recess(v1, shell, pal, p["exhaust"], p["skirt"])


def paint_channel(v1, R, shell, pal):
    """The body under the front wing's skin and behind the gill box, black (lc_gt3_sides.channel_region)"""
    anchors, seeds = _sides().channel_region()
    shell, counts = R.paint_regions(v1, shell, [(anchors, seeds), (R.mirrored(anchors), R.mirrored(seeds))], pal["black"], [pal["paint"]])
    return shell, dict(channel_l=counts[0], channel_r=counts[1])


def _mesh(name, verts, faces, material):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    me.validate(); me.update()
    for f in me.polygons:
        f.use_smooth = True
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(material)
    return o


def build_mirrors(v1, pal, probe, m, n_span=22, n_sec=24):
    """The door mirrors as the concept draws them: a long, low teal housing, round ahead and flat behind where the
    glass sits in a teal rim, its outer end swept back; on a thin black blade stalk that leaves the door top level,
    runs out and turns up into the housing's underside"""
    out = []
    for side in (1, -1):
        c = np.array(m["c"], float) * [side, 1, 1]
        a = math.radians(m["sweep"])
        U = np.array([side * math.cos(a), math.sin(a), 0.0])      # along the span, outwards
        Wd = np.array([-side * math.sin(a), math.cos(a), 0.0])    # backwards, square to the span
        Hd = np.array([0.0, 0.0, 1.0])
        verts, faces = [], []
        th = np.linspace(0, 2 * np.pi, n_sec, endpoint=False)
        cs, sn = np.cos(th), np.sin(th)
        # the section: rounded ahead (cos < 0), nearly flat behind; a slight droop at the front's lower edge
        w_sec = np.where(cs < 0, -m["d_front"] * np.abs(cs) ** (2 / 2.4), m["d_rear"] * np.abs(cs) ** (2 / 9.0))
        h_sec = np.sign(sn) * np.abs(sn) ** (2 / 3.2) * m["h"] / 2
        ts = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_span))      # stations bunched at the rounded ends
        for t in ts:
            e = (1 - abs(2 * t - 1) ** 3.0) ** (1 / 3.0)
            e = max(e, 0.08)
            k = (0.86 + 0.14 * t) * e                                 # the inner end a little smaller
            u = (t - 0.5) * m["span"]
            for w, h in zip(w_sec * k, h_sec * (0.6 + 0.4 * e) * (0.9 + 0.1 * t)):
                verts.append(c + U * u + Wd * w + Hd * h)
        for i in range(n_span - 1):
            for j in range(n_sec):
                a0, a1 = i * n_sec + j, i * n_sec + (j + 1) % n_sec
                b0, b1 = a0 + n_sec, a1 + n_sec
                faces.append((a0, b0, b1, a1) if side > 0 else (a0, a1, b1, b0))
        for i, end in ((0, -1), (n_span - 1, 1)):
            ring = [i * n_sec + j for j in range(n_sec)]
            ctr = np.mean([verts[r] for r in ring], axis=0)
            verts.append(ctr); ci = len(verts) - 1
            for j in range(n_sec):
                f = (ring[j], ring[(j + 1) % n_sec], ci)
                faces.append(f if (end * side) > 0 else f[::-1])
        pod = _mesh("mirror_pod", verts, faces, pal["accent"])
        out.append(pod)
        # the glass: a rounded rectangle on the flat back, inside a rim, 1.5 mm proud of it
        gw, gh, r = m["span"] * 0.40, m["h"] * 0.36, 0.022
        q = []
        for cx, cz, a0 in ((gw - r, gh - r, 0), (-gw + r, gh - r, 90), (-gw + r, -gh + r, 180), (gw - r, -gh + r, 270)):
            for k in range(7):
                ang = math.radians(a0 + k * 15)
                q.append((cx + r * math.cos(ang), cz + r * math.sin(ang)))
        g0 = c + Wd * (m["d_rear"] + 0.0015) + U * (0.006)
        gv = [g0 + U * u + Hd * h for u, h in q] + [g0]
        n = len(q)
        gf = [((i + 1) % n, i, n) if side > 0 else (i, (i + 1) % n, n) for i in range(n)]
        out.append(_mesh(f"MIRROR_{1 if side > 0 else 2}", gv, gf, pal["mirror"]))   # (a node of its own: the live mirror's glass)
        # the stalk: a blade (chord fore and aft) from the door top out to the elbow, then up into the housing
        loc, _n = probe.surface("x", m["foot_y"], m["foot_z"])
        x_foot = (float(loc[0]) if loc is not None else 0.93) - 0.012
        el = np.array(m["elbow"], float)
        ctrl = [np.array([x_foot, m["foot_y"], m["foot_z"]]), np.array([el[0] - 0.05, el[1], el[2] - 0.002]), el,
                np.array([el[0] + 0.006, el[1], el[2] + 0.03]), np.array([el[0] + 0.006, el[1] + 0.004, c[2] - m["h"] * 0.1])]
        ctrl = [p_ * [side, 1, 1] for p_ in ctrl]
        path = []
        for i in range(len(ctrl) - 1):
            p0, p1 = ctrl[max(i - 1, 0)], ctrl[i]
            p2, p3 = ctrl[i + 1], ctrl[min(i + 2, len(ctrl) - 1)]
            for t in np.linspace(0, 1, 8, endpoint=False):
                path.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        path.append(ctrl[-1])
        ns = 12
        sv, sf = [], []
        for i, pnt in enumerate(path):
            T = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
            T = T / max(np.linalg.norm(T), 1e-9)
            Y = np.array([0.0, 1.0, 0.0]) - T * T[1]
            Y = Y / max(np.linalg.norm(Y), 1e-9)
            X = np.cross(T, Y)
            for j in range(ns):
                ang = 2 * math.pi * j / ns
                # a thin aerofoil: blunt ahead, fine behind
                yy = math.cos(ang) * m["chord"] / 2
                tt = math.sin(ang) * m["thick"] / 2 * (1.0 - 0.45 * max(0.0, math.cos(ang)))
                sv.append(pnt + Y * yy + X * tt)
        for i in range(len(path) - 1):
            for j in range(ns):
                a0, a1 = i * ns + j, i * ns + (j + 1) % ns
                f = (a0, a1, a1 + ns, a0 + ns)
                sf.append(f if side > 0 else f[::-1])
        for i, end in ((0, -1), (len(path) - 1, 1)):
            sv.append(np.mean(sv[i * ns:(i + 1) * ns], axis=0)); ci = len(sv) - 1
            for j in range(ns):
                f = (i * ns + j, i * ns + (j + 1) % ns, ci)
                sf.append(f if end * side < 0 else f[::-1])
        out.append(_mesh("mirror_stalk", sv, sf, pal["black"]))
    return out


# The nose badge: LibreCorsa's own mark (public/branding/librecorsa-mark.svg, drawn from src/components/ui/logo/geometry.ts)
# where the concept wears its emblem, on the centre line between the grille and the bonnet's shut line. The badge's
# outline (two corners chamfered, two rounded) is a thin plate bent to the nose: a slim alloy bezel round a field that
# carries the mark's picture (textures/nose_emblem.png, which make_lc_gt3_textures.py makes from the brand's own icon).
# z: its centre's height (the concept's emblem, cast back through the front camera); size: the badge's side (m);
# h_*: heights over the paint; sink: how far its walls reach into the paint; grid: the field's mesh spacing
BADGE = dict(z=0.526, size=0.052, bezel=0.0010, h_bezel=0.0020, h_field=0.0013, sink=0.0008, grid=0.0045)
# The badge's outline in the mark's own units (its 128 square, y down): M28 6 H110 Q122 6 122 18 V98 L98 122 H18
# Q6 122 6 110 V28 Z. It spans 6..122 each way; the icon its picture is made from covers 5..123 (the tight view box)
MARK_PATH = [("L", 28, 6), ("L", 110, 6), ("Q", 122, 6, 122, 18), ("L", 122, 98), ("L", 98, 122), ("L", 18, 122),
             ("Q", 6, 122, 6, 110), ("L", 6, 28)]
MARK_SPAN, MARK_PICTURE = 116.0, 118.0


def mark_outline(size, step, curve=6):
    """The badge's outline, `size` metres across, centred, y up, anticlockwise; no edge longer than `step`"""
    k = size / MARK_SPAN
    to = lambda x, y: np.array([(x - 64.0) * k, (64.0 - y) * k])
    pts, last = [], to(*MARK_PATH[-1][-2:])
    for seg in MARK_PATH:
        end = to(*seg[-2:])
        if seg[0] == "Q":
            c = to(seg[1], seg[2])
            pts += [(1 - t) ** 2 * last + 2 * (1 - t) * t * c + t * t * end for t in np.linspace(0, 1, curve + 1)[1:]]
        else:
            m = max(1, int(math.ceil(np.linalg.norm(end - last) / step)))
            pts += [last + (end - last) * t for t in np.linspace(0, 1, m + 1)[1:]]
        last = end
    P = np.array(pts)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if area > 0 else P[::-1]


def inset_loop(P, d):
    """An anticlockwise outline moved in by d, each point along its corner's mitre (straight runs stay straight)"""
    out = []
    for i in range(len(P)):
        a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
        t0, t1 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        n0, n1 = np.array([-t0[1], t0[0]]), np.array([-t1[1], t1[0]])
        out.append(b + (n0 + n1) * d / (1.0 + float(n0 @ n1)))
    return np.array(out)


def _inside(q, P):
    """Whether q is inside the outline P"""
    x, y, ins = q[0], q[1], False
    for i in range(len(P)):
        (x0, y0), (x1, y1) = P[i - 1], P[i]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            ins = not ins
    return ins


def _triangulate(poly, loose=(), hole=None):
    """Triangles filling `poly` (through any `loose` points inside it), less those inside `hole`: (points, triangles)"""
    from mathutils.geometry import delaunay_2d_cdt
    k = len(poly)
    pts = [Vector((float(p[0]), float(p[1]))) for p in poly]
    edges = []
    if hole is not None:
        edges = [(k + i, k + (i + 1) % len(hole)) for i in range(len(hole))]
        pts += [Vector((float(p[0]), float(p[1]))) for p in hole]
    pts += [Vector((float(p[0]), float(p[1]))) for p in loose]
    out = delaunay_2d_cdt(pts, edges, [list(range(k))], 1, 1e-7)
    V = [np.array(c[:2]) for c in out[0]]
    tris = []
    for f in out[2]:
        for j in range(1, len(f) - 1):
            t = (f[0], f[j], f[j + 1])
            if hole is not None and _inside(sum(V[i] for i in t) / 3.0, hole):
                continue
            tris.append(t)
    return V, tris


def build_badge(v1, pal, parts, probe, b=BADGE):
    """The nose badge (see BADGE) on the nose's centre line, bent to the surface; returns its place or None"""
    import lc_gt3_materials as MAT
    loc, nor = probe.hit((0.0, -3.0, b["z"]), (0.0, 1.0, 0.0), 2.5)
    if loc is None:
        return None
    n = np.array(nor, float); n[0] = 0.0; n /= np.linalg.norm(n)
    u = np.array([1.0, 0.0, 0.0]); v = np.cross(n, u)
    v = v if v[2] > 0 else -v
    O = np.array(loc, float)
    under = {}

    def at(q, h):
        """The nose under q (the badge's plane coordinates), lifted h along the badge's normal"""
        key = (round(float(q[0]), 6), round(float(q[1]), 6))
        if key not in under:
            p = O + u * key[0] + v * key[1]
            hit, _n = probe.hit(tuple(p + n * 0.03), tuple(-n), 0.08)
            under[key] = p if hit is None else np.array(hit, float)
        return tuple(under[key] + n * h)

    outer = mark_outline(b["size"], b["grid"])
    inner = inset_loop(outer, b["bezel"])
    half, g = 0.5 * b["size"], b["grid"]
    grid = [np.array([x, y]) for x in np.arange(-half, half + 1e-9, g) for y in np.arange(-half, half + 1e-9, g)]
    clear = inset_loop(inner, 0.4 * g)
    grid = [q for q in grid if _inside(q, clear)]
    P = _sides().Pieces()
    hb, hf, hs = b["h_bezel"], b["h_field"], -b["sink"]
    V, T = _triangulate(inner, grid)                       # the field, with the mark's picture
    for t in T:
        P.add([at(V[i], hf) for i in t], [(0, 1, 2)], 1, want=n)
    V, T = _triangulate(outer, hole=inner)                 # the bezel's face
    for t in T:
        P.add([at(V[i], hb) for i in t], [(0, 1, 2)], 0, want=n)
    for loop, h0, h1, sgn in ((outer, hs, hb, 1.0), (inner, hf, hb, -1.0)):   # its outer wall, and its inner one
        for i in range(len(loop)):
            a, c = loop[i], loop[(i + 1) % len(loop)]
            e = c - a; out = (u * e[1] - v * e[0]) * sgn
            P.add([at(a, h0), at(c, h0), at(c, h1), at(a, h1)], [(0, 1, 2, 3)], 0, want=out)
    o = P.emit("nose_badge", [pal["badge"], v1.mat("nose_emblem", (0.03, 0.035, 0.05), rough=0.18)])
    parts.append(o)
    # where its picture lies: the mark's tight view box over the badge's plane (lc_gt3_materials, UV mode "sheet")
    w = b["size"] * MARK_PICTURE / MARK_SPAN
    MAT.SHEETS["nose_emblem"] = (O.copy(), u.copy(), v.copy(), w, w, "world")
    lift = [float((p - (O + u * k[0] + v * k[1])) @ n) for k, p in under.items()]
    return dict(at=[round(float(x), 4) for x in O], size=b["size"], tris=len(P.f) + sum(len(f) == 4 for f in P.f),
                bend_mm=round(1000 * (max(lift) - min(lift)), 2))


def build_parts(v1, pal, parts, probe, probe_nose=None, p=P):
    build_skirt(v1, pal, parts, probe_nose or probe, p["skirt"])
    print("nose badge", build_badge(v1, pal, parts, probe))
    import lc_gt3_rear_aero as RA
    RA.build_rear_aero(v1, pal, parts, probe)
    parts += build_mirrors(v1, pal, probe, p["mirror"])
    # the exhaust outlets: a slim dark oval through each riser ahead of the rear wheel (lc_gt3_sides.build_exhaust)
    SD = _sides()
    SD.build_exhaust(v1, pal, parts, probe_nose or probe, p["exhaust"], p["skirt"], SD.LAST["risers"])
    # the front wing's trailing edge, proud of the door, and the gill box under it
    SD.build_wing_cutaway(v1, pal, parts, probe_nose or probe)
    f = p["filler"]
    loc, nor = probe.surface("x", f["y"], f["z"], from_hi=False)
    if loc is not None:
        cap = v1.revolve("fuel_filler", [(0.0, 0.0), (0.0, 0.04), (0.006, 0.04), (0.008, 0.0)], 24, pal["black"])
        cap.location = Vector(loc) + Vector(nor) * 0.001
        cap.rotation_euler = Vector((1, 0, 0)).rotation_difference(Vector(nor)).to_euler()
        parts.append(cap)


ZONES = dict(rear_lower=dict(y_min=1.62, z_max=0.372, z_max_paint=0.44, band_y=1.80, band_z=0.70, z_cap=0.55))


# ---------------------------------------------------------------------------------------------------------------
# Concept 03's teal, as regions drawn on the body (see lc_gt3_regions): traced over the concept's teal cast through the
# matched cameras onto the body and laid out flat from the side, above, the front and behind. Drawn for the left side
# (+x); the right side is the mirror image. Each: (anchors, seeds)
# ---------------------------------------------------------------------------------------------------------------
# The rear wheel arch's edge on the body side, ahead of the wheel: a circle about the wheel's centre. The regions that
# run to the arch are cut just outside it, and the sliver left along the edge takes their colours (arch_edge)
REAR_ARCH = dict(y=1.35, z=0.3525, r_cut=0.378, r_fill=0.3795)


def arch_arc(a0, a1, n):
    """Anchors along the cut circle from angle a0 to a1 (degrees; 180 is straight ahead of the wheel, 270 below)"""
    A = REAR_ARCH
    return [("x", A["y"] + A["r_cut"] * math.cos(math.radians(a)), A["z"] + A["r_cut"] * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def arch_angle(z):
    """The angle at which the cut circle is at height z, ahead of the wheel"""
    A = REAR_ARCH
    return 180.0 - math.degrees(math.asin((z - A["z"]) / A["r_cut"]))


TEAL_REGIONS = dict(
    # the stripe along each edge of the bonnet: from above the headlight up the inside of the front wing's crest,
    # widest over the wheel, narrowing to the windscreen's base corner where the shoulder line takes over
    bonnet=([("z", 0.61, -1.86, "c"), ("z", 0.69, -1.75), ("z", 0.76, -1.55), ("z", 0.80, -1.35), ("z", 0.80, -1.15),
             ("z", 0.78, -0.93, "c"), ("z", 0.72, -0.95, "c"), ("z", 0.70, -1.15), ("z", 0.66, -1.35), ("z", 0.61, -1.55),
             ("z", 0.57, -1.75), ("z", 0.53, -1.85, "c")],
            [("z", 0.70, -1.45), ("z", 0.76, -1.10)], "side"),
    # the shoulder line from behind the front wheel along under the side glass to the middle of the door, where the
    # traced swoosh below takes over (the two overlap, their edges level there)
    shoulder=([("x", -1.05, 0.784, "c"), ("x", -0.9, 0.768), ("x", -0.6, 0.760), ("x", -0.2, 0.764), ("x", 0.25, 0.774, "c"),
               ("x", 0.25, 0.845, "c"), ("x", 0.0, 0.835), ("x", -0.4, 0.815), ("x", -0.8, 0.800)],
              [("x", -0.5, 0.795), ("x", 0.0, 0.80)], "side"),
    # the swoosh traced straight off the concept's rear view (pixels of 03-rear.png, which sees the right side; "crm"
    # is that camera mirrored onto the left): along under the side glass, up the sail behind the quarter glass to the
    # roof, then a narrowing stripe down the haunch into the band round the tail's light ring
    swoosh=([("crm", 1040, 309, "c"), ("crm", 1002, 309), ("crm", 925, 311), ("crm", 873, 306), ("crm", 812, 300),
             ("crm", 803, 290), ("crm", 800, 275), ("crm", 799, 263, "c"), ("crm", 764, 282), ("crm", 755, 294), ("crm", 772, 310, "c"),
             ("crm", 736, 316), ("crm", 694, 321), ("crm", 594, 346), ("crm", 563, 358), ("crm", 506, 368, "c"),
             ("crm", 508, 384, "c"), ("crm", 560, 376), ("crm", 638, 371), ("crm", 748, 332), ("crm", 769, 326),
             ("crm", 804, 321), ("crm", 856, 320), ("crm", 900, 327), ("crm", 944, 334), ("crm", 1000, 331),
             ("crm", 1040, 328, "c")],
            [("crm", 980, 320), ("crm", 700, 336), ("crm", 600, 356), ("crm", 785, 300)], "side"),
    # the L low on the doors: along the sill and up the front of the rear wheel arch, its leading edge raked and kept
    # 2 cm behind the door's shut line (lc_gt3_panels.DOOR_LOWER) so the two cuts never cross; its rear edge lies in
    # round the arch, so the teal runs to the arch's edge with its top level
    door_l=([("x", -0.50, 0.10, "c"), arch_arc(arch_angle(0.125), arch_angle(0.125), 1)[0] + ("c",)]
            + arch_arc(arch_angle(0.17), arch_angle(0.53), 7) + [arch_arc(arch_angle(0.556), arch_angle(0.556), 1)[0] + ("c",),
             ("x", 0.90, 0.556), ("x", 0.76, 0.552),
             ("x", 0.70, 0.475), ("x", 0.645, 0.40), ("x", 0.555, 0.33), ("x", 0.48, 0.288), ("x", 0.30, 0.276), ("x", -0.20, 0.262),
             ("x", -0.50, 0.255, "c")],
            [("x", 0.0, 0.22), ("x", 0.83, 0.40)], "side"),
)



def frame_region(panes, width=0.008, n=72):
    """The black frame round the side glass, as the concept has it: the side pane's outline (windows.json, side
    view) grown by `width`; filled whole, the glazing then cuts the glass out of its middle and leaves the band"""
    import lc_gt3_glazing as G
    side = next(p for p in panes if p["name"] == "side")
    q = G.fair(side["outline"], side.get("round", 0.02))
    q = q + G.normals2(q) * width
    i = np.linspace(0, len(q), n, endpoint=False).astype(int)
    c = q.mean(0)
    return ([("x", float(y), float(z)) for y, z in q[i]], [("x", float(c[0]), float(c[1]))], "side")


def paint_frame(v1, R, shell, pal, panes):
    """The window frame in the palette's black, over the paint and the teal"""
    anchors, seeds, _k = frame_region(panes)
    shell, counts = R.paint_regions(v1, shell, [(anchors, seeds), (R.mirrored(anchors), R.mirrored(seeds))],
                                    pal["black"], [pal["paint"], pal["accent"]])
    return shell, dict(frame_l=counts[0], frame_r=counts[1])

# The carbon sill under the doors' teal, from behind the gill vent to the rear wheel arch (filled before the teal, so
# the teal stops at it)
CARBON_REGIONS = dict(
    sill=([("x", -0.50, 0.19, "c"), arch_arc(arch_angle(0.19), arch_angle(0.19), 1)[0] + ("c",)]
          + arch_arc(arch_angle(0.16), arch_angle(0.10), 3) + [("x", 1.05, 0.06, "c"), ("x", -0.50, 0.06, "c")],
          [("x", 0.0, 0.14), ("x", 0.6, 0.13)], "side"),
)


def tail_band(v1, cut, band=0.04, n=40, top_extra=-0.026):
    """The teal round the tail's light ring: its opening's outline (x, z) grown by `band`, seen from behind, with the
    lip under the ring (the carbon zone below z_max takes the rest); over the ring it reaches `top_extra` further
    (less, when negative: the concept's band is a thin edge over the ring, the deck white down to it)"""
    outer = np.asarray(v1.offset_poly(np.asarray(cut, float), band), float).copy()
    z_lo, z_hi = outer[:, 1].min(), outer[:, 1].max(); z_c = 0.5 * (z_lo + z_hi)
    u = np.clip((outer[:, 1] - z_c) / (z_hi - z_c), 0, 1)
    outer[:, 1] += top_extra * u * u * (3 - 2 * u)
    q = np.vstack([outer, outer[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    pts = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
    mid = v1.offset_poly(np.asarray(cut, float), band * 0.5)
    zb, xe = mid[:, 1].min(), np.abs(mid[:, 0]).max()
    zt = float(np.asarray(v1.offset_poly(np.asarray(cut, float), band * 0.2), float)[:, 1].max())   # inside the thin top
    zm = float(mid[np.argmax(np.abs(mid[:, 0])), 1])
    seeds = [("yb", 0.0, float(zt)), ("yb", 0.0, float(zb)), ("yb", float(xe), zm), ("yb", -float(xe), zm)]
    return ([("yb", float(x), float(z)) for x, z in pts], seeds, "whole")


def tail_lower(v1, cut, band=0.04, n=12):
    """The carbon lower tail: everything under the middle of the teal band round the light ring (which is painted
    over it afterwards, so the band's own cut is the edge), round the corner and forward along a line that falls to
    the rear arch (the concept's: 0.52 high at the corner, 0.44 at the arch); the half from the centre line round the
    car's left"""
    mid = np.asarray(v1.offset_poly(np.asarray(cut, float), band * 0.5), float)
    k_out = int(np.argmax(mid[:, 0])); k_bot = int(np.argmin(np.where(np.abs(mid[:, 0]) < 0.05, mid[:, 1], 9.0)))
    step = 1 if mid[(k_bot + 1) % len(mid), 0] > mid[k_bot, 0] else -1
    run = [mid[k_bot]]
    k = k_bot
    while k != k_out:
        k = (k + step) % len(mid)
        run.append(mid[k])
    run = np.array(run)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    pts = np.stack([np.interp(t, s, run[:, 0]), np.interp(t, s, run[:, 1])], 1)
    # (the edge stays under the band to the ring's outer end, so it comes out from under the band's edge already
    # falling: leaving the band lower down, it peaks outside the band and leaves a notch of paint between the two)
    half = [("yb", 0.0, float(pts[0, 1]))] + [("yb", float(x), float(z)) for x, z in pts[1:]]
    half += [("x", 1.90, 0.52), ("x", 1.82, 0.488), ("x", 1.724, 0.44, "c"), ("x", 1.732, 0.40), ("x", 1.732, 0.335, "c"),
             ("x", 1.86, 0.33), ("yb", 0.78, 0.33), ("yb", 0.4, 0.33), ("yb", 0.0, 0.33)]
    # (seeds under the band's middle line, wherever the ring sits: one above it floods the band and the tail's side)
    seeds = [("yb", 0.0, 0.5 * (float(pts[0, 1]) + 0.33)), ("yb", 0.6, 0.365), ("x", 1.84, 0.42)]
    return (half, seeds, "sym")


def paint_carbon(v1, R, shell, pal, regions=CARBON_REGIONS):
    return paint_teal(v1, R, shell, pal, regions, material=pal["carbon"])


def paint_teal(v1, R, shell, pal, regions=TEAL_REGIONS, material=None, over=None):
    """Every region on both sides, in the teal unless told otherwise; returns the shell (cut anew) and the faces
    painted per region"""
    if not regions:
        return shell, {}
    todo, labels = [], []
    for name, (anchors, seeds, kind) in regions.items():
        if kind == "sym":
            todo.append((R.symmetric(anchors), seeds + R.mirrored(seeds)))
            labels.append(name)
        elif kind == "whole":   # a closed loop across the centre line, given whole
            todo.append((anchors, seeds))
            labels.append(name)
        else:
            todo += [(anchors, seeds), (R.mirrored(anchors), R.mirrored(seeds))]
            labels += [name + "_l", name + "_r"]
    shell, counts = R.paint_regions(v1, shell, todo, material or pal["accent"], over or [pal["paint"]])
    return shell, dict(zip(labels, counts))


def geometric_zones(shell, pal, z=ZONES):
    """The concept's carbon lower tail, by position, over the paint and the teal (a thin teal lip stays under the ring)"""
    me = shell.data; n = len(me.polygons)
    names = [m.name for m in me.materials]
    if pal["carbon"].name not in names:
        me.materials.append(pal["carbon"]); names.append(pal["carbon"].name)
    ic = names.index(pal["carbon"].name)
    over = [names.index(n) for n in (pal["paint"].name,) if n in names]   # (the teal lip under the ring stays)
    C = np.zeros((n, 3)); me.polygons.foreach_get("center", C.ravel())
    idx = np.zeros(n, np.int32); me.polygons.foreach_get("material_index", idx)
    rl = z["rear_lower"]
    ip = names.index(pal["paint"].name) if pal["paint"].name in names else -1
    ia = names.index(pal["accent"].name) if pal["accent"].name in names else -1
    # (the carbon above z_max, up to the teal band, is a region with a cut edge: tail_lower)
    sel = (C[:, 1] > rl["y_min"]) & np.isin(idx, over) & (C[:, 2] < rl["z_max"])
    idx[sel] = ic; me.polygons.foreach_set("material_index", idx); me.update()
    return int(sel.sum())


def arch_edge(shell, pal, z_sill=0.19, z_top=0.548):
    """The sliver of paint between the regions' cut and the rear arch's own edge (and the edge's return) takes the
    colour beside it: carbon up to the sill's top, teal above to the teal's top; returns the faces changed"""
    me = shell.data; n = len(me.polygons); A = REAR_ARCH
    names = [m.name for m in me.materials]
    if pal["paint"].name not in names:
        return 0
    C = np.zeros((n, 3)); me.polygons.foreach_get("center", C.ravel())
    idx = np.zeros(n, np.int32); me.polygons.foreach_get("material_index", idx)
    near = (np.hypot(C[:, 1] - A["y"], C[:, 2] - A["z"]) < A["r_fill"]) & (C[:, 1] < A["y"] - 0.2) & (np.abs(C[:, 0]) > 0.80) \
        & (idx == names.index(pal["paint"].name))
    low = near & (C[:, 2] < z_sill) & (C[:, 2] > 0.06)
    mid = near & (C[:, 2] >= z_sill) & (C[:, 2] < z_top)
    idx[low] = names.index(pal["carbon"].name); idx[mid] = names.index(pal["accent"].name)
    me.polygons.foreach_set("material_index", idx); me.update()
    return int(low.sum() + mid.sum())


def absorb_slivers(shell, pal, max_area=2.5e-4):
    """Specks of one colour left inside another by the cuts (a few faces, under max_area m2 together) take the
    colour round them; returns how many faces changed"""
    import bmesh
    me = shell.data
    names = [m.name if m else "" for m in me.materials]
    kinds = {names.index(pal[k].name) for k in ("paint", "accent", "carbon", "black") if pal[k].name in names}
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    seen, changed = set(), 0
    for f0 in bm.faces:
        if f0.index in seen or f0.material_index not in kinds:
            continue
        mi = f0.material_index
        comp, stack, area, around = [], [f0], 0.0, {}
        seen.add(f0.index)
        while stack:                       # the whole patch, however big: only then is its area known
            f = stack.pop(); comp.append(f); area += f.calc_area()
            for e in f.edges:
                for g in e.link_faces:
                    if g is f:
                        continue
                    if g.material_index == mi:
                        if g.index not in seen:
                            seen.add(g.index); stack.append(g)
                    elif g.material_index in kinds:
                        around[g.material_index] = around.get(g.material_index, 0.0) + e.calc_length()
        if area > max_area or not around:
            continue
        to = max(around, key=around.get)
        for f in comp:
            f.material_index = to
        changed += len(comp)
    bm.to_mesh(me); bm.free(); me.update()
    return changed
