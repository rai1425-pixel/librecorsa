"""The LC-GT3's glazing: windscreen, door and quarter glass, rear window.

Each pane is an outline drawn on the shell in one parallel view (windows.json "panes": the plan for the windscreen and
the rear window, the side elevation for the side glass), faired to a smooth closed curve and cut into the shell along
that view's direction. A pane is built as real glazing is:
  - the glass fills the opening a few millimetres under the body's surface, in a black rubber seal (the opening's rim);
  - a black ceramic band (the frit) runs round the glass's edge, as wide as its "frit" (wider along a windscreen's
    header), so the bonding and the cabin's edges are hidden behind it. As on real glass it is printed on the inside:
    a black face FRIT_GAP under the glass, so the band shines as the glass does;
  - the side opening carries the door glass and the quarter glass with a black B-pillar behind the glass between them.
The band and seal use the palette's black (trim_black_satin) and the glass glass_window_tint, the only transparent
glass on the body, so the game finds the windscreen by that material (windscreen-water.ts findWindscreenGlass: the
glass-named faces ahead of the driver's eye that face forward and up).

`v1` is build_lc_gt3_body (helpers), `K` lc_gt3_knife.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

VIEWS = {"plan": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "side": ((0, 1, 0), (0, 0, 1), (1, 0, 0))}   # u, v, outwards
STEP = 0.010          # spacing of the outlines' points (m)
INSET = 0.0045        # the glass under the body's surface (m)
FRIT_GAP = 0.003      # the black band under the glass's outer face (m): enough for the depth buffer at a distance
REPORT = {}


def fair(poly, sigma, step=STEP):
    """A closed polygon resampled every `step` and smoothed (Gaussian, `sigma` metres): corners become arcs, long
    runs stay where they were drawn"""
    P = np.asarray(poly, float)
    P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(16, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n, endpoint=False)
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    sg = sigma / (s[-1] / n)
    if sg > 0.3:
        m = int(3 * sg) + 1
        k = np.arange(-m, m + 1)
        w = np.exp(-0.5 * (k / sg) ** 2)
        w /= w.sum()
        Q = np.stack([np.convolve(np.r_[Q[-m:, d], Q[:, d], Q[:m, d]], w, "valid") for d in (0, 1)], 1)
    return Q


def area(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def normals2(P):
    """Outward unit normals of a closed outline's points"""
    t = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    n = np.c_[t[:, 1], -t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    return n if area(P) > 0 else -n


def clip(poly, a, b):
    """The part of a polygon left of the line a -> b (Sutherland-Hodgman)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a

    def side(p):
        return d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])

    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            out.append(p + (q - p) * sp / (sp - sq))
    return np.array(out)


def pip(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        cond = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-12) + px[i])
        inside ^= cond
        j = i
    return inside


class View:
    """A parallel view of the shell: (u, v) across it, w out of it; `sgn` -1 is the same view of the car's right"""

    def __init__(self, name, bvh, sgn=1.0):
        U, V, W = (np.array(a, float) for a in VIEWS[name])
        if name == "side":
            W = W * sgn
        self.U, self.V, self.W, self.bvh = U, V, W, bvh

    def to3(self, uv, w=0.0):
        return self.U * uv[0] + self.V * uv[1] + self.W * w

    def to2(self, P):
        P = np.asarray(P, float)
        return np.c_[P @ self.U, P @ self.V]

    def surface(self, uv):
        """The body's outside at (u, v): point and normal"""
        o = self.to3(uv, 3.0)
        loc, nrm, _i, _d = self.bvh.ray_cast(Vector(o), Vector(-self.W), 6.0)
        if loc is None:
            return None, None
        return np.array(loc), np.array(nrm)


def inner_outline(view, outer, widths):
    """The outline `widths` metres inside `outer`, measured along the body's surface (not in the view)"""
    N = normals2(outer)
    Q = []
    for p, n, w in zip(outer, N, widths):
        loc, nrm = view.surface(p - n * 0.5 * w)
        k = 1.0
        if loc is not None:
            e = view.to3(-n)
            nw = float(nrm @ view.W)
            if abs(nw) > 0.15:
                k = 1.0 / math.sqrt(1.0 + (float(nrm @ e) / nw) ** 2)
        Q.append(p - n * w * k)
    return np.array(Q)


def wall(view, outline, name, half=0.05):
    """A wall along the view's direction through an outline, 2 * half deep about the body's surface"""
    pts = []
    for p in outline:
        loc, _n = view.surface(p)
        pts.append(loc)
    verts, faces = [], []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if a is None or b is None:
            continue
        base = len(verts)
        verts += [a - view.W * half, b - view.W * half, b + view.W * half, a + view.W * half]
        faces.append((base, base + 1, base + 2, base + 3))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def pane_outlines(spec, view):
    """(outer outline, [glass outlines]) of a pane in its view, from windows.json's points"""
    pts = [np.array(p, float) for p in spec["outline"]]
    if spec.get("mirror"):    # drawn from the centre line round the car's left: the right is its mirror image
        pts = pts + [p * (-1, 1) for p in pts[::-1] if abs(p[0]) > 1e-6]
    outer = fair(np.array(pts), spec.get("round", 0.03))
    if area(outer) < 0:
        outer = outer[::-1]
    frit = spec.get("frit", 0.03)
    if isinstance(frit, dict):
        # a band wider where the outline faces one way (a windscreen's header): {"base": w, "dir": [u, v], "extra": w}
        N = normals2(outer)
        d = np.array(frit["dir"], float)
        d /= np.linalg.norm(d)
        widths = frit["base"] + frit["extra"] * np.clip((N @ d - 0.2) / 0.6, 0.0, 1.0)
        m = 12
        widths = np.convolve(np.r_[widths[-m:], widths, widths[:m]], np.ones(2 * m + 1) / (2 * m + 1), "valid")
    else:
        widths = np.full(len(outer), float(frit))
    inner = fair(inner_outline(view, outer, widths), spec.get("round_inner", 0.012))
    glass = [inner]
    for bar in spec.get("bars", []):     # a pillar across the opening: a band `width` wide about the line a -> b
        a, b, w = np.array(bar["a"], float), np.array(bar["b"], float), bar["width"] / 2
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]])
        out = []
        for g in glass:
            for s in (1, -1):
                part = clip(g, a + nrm * w * s, b + nrm * w * s) if s > 0 else clip(g, b + nrm * w * s, a + nrm * w * s)
                if len(part) >= 3 and abs(area(part)) > 4e-3:
                    out.append(fair(part, bar.get("round", 0.012)))
        glass = out
    return outer, glass


def glaze(v1, shell, pal, panes):
    """Cuts every pane of `panes` (windows.json "panes") into the shell and sets its glass in. Returns the shell and
    the part that carries the seals and the frit bands"""
    name = shell.name
    me = shell.data
    bvh = BVHTree.FromPolygons([tuple(v.co) for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
    weight = [Vector(p.normal) * p.area for p in me.polygons]

    def body_normal(co, reach=0.03):
        """The body's outward normal about a point, smooth across its facets (and blind to slivers)"""
        n = Vector()
        for _loc, _nrm, i, d in bvh.find_nearest_range(co, reach):
            n += weight[i] * (1.0 - d / reach)
        return n.normalized()

    jobs = []
    for spec in panes:
        for sgn in ((1.0, -1.0) if spec["view"] == "side" else (1.0,)):
            view = View(spec["view"], bvh, sgn)
            outer, glass = pane_outlines(spec, view)
            jobs.append((spec["name"] + ("_R" if sgn < 0 else ""), view, outer, glass, set(spec.get("solid", []))))
    cutters = []
    for nm, view, outer, glass, _solid in jobs:
        for i, o in enumerate([outer] + glass):
            cutters.append(wall(view, o, f"glz_{nm}_{i}"))
    shell = v1.knife(shell, [c for c in cutters if len(c.data.polygons)])
    shell.name = name
    me = shell.data
    names = [m.name if m else "" for m in me.materials]
    if pal["glass"].name not in names:
        me.materials.append(pal["glass"])
        names.append(pal["glass"].name)
    i_glass, i_band = names.index(pal["glass"].name), len(names)
    if any(p.material_index == i_glass for p in me.polygons):
        raise RuntimeError("[lc-gt3 glazing] the shell already has glass faces: the panes are told by that material")
    marker = bpy.data.materials.new("zz_glazing_band")     # the glass over the band, until the faces are sorted
    me.materials.append(marker)
    # a pane's "solid" parts (a blanked quarter light) are set in as the glass is, in carbon
    i_solid = i_band + 1
    marker2 = bpy.data.materials.new("zz_glazing_solid")
    me.materials.append(marker2)
    if pal["carbon"].name not in names:
        me.materials.append(pal["carbon"])
        names += ["zz_glazing_band", "zz_glazing_solid", pal["carbon"].name]
    i_carbon = names.index(pal["carbon"].name)

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    # a point surely inside each face: the centre of its largest triangle
    cen = np.zeros((len(bm.faces), 3))
    by_face = {}
    for tri in bm.calc_loop_triangles():
        a, b, c = (l.vert.co for l in tri)
        ar = (b - a).cross(c - a).length
        fi = tri[0].face.index
        if ar > by_face.get(fi, (-1.0, None))[0]:
            by_face[fi] = (ar, (a + b + c) / 3)
    for fi, (_ar, c) in by_face.items():
        cen[fi] = c
    nrm = np.array([tuple(f.normal) for f in bm.faces])
    counts = {}
    for nm, view, outer, glass, solid in jobs:
        uv = view.to2(cen)
        lo, hi = outer.min(0) - 0.01, outer.max(0) + 0.01
        cand = np.where((uv[:, 0] > lo[0]) & (uv[:, 0] < hi[0]) & (uv[:, 1] > lo[1]) & (uv[:, 1] < hi[1]) & (nrm @ view.W > 0.05))[0]
        cand = cand[pip(uv[cand], outer)]
        keep = []
        for fi in cand:     # the body's outside only: nothing between the face and the view
            o = Vector(cen[fi] + view.W * 0.0005)
            if tree.ray_cast(o, Vector(view.W), 3.0)[0] is None:
                keep.append(fi)
        keep = np.array(keep, int)
        is_glass = np.zeros(len(keep), bool)
        is_solid = np.zeros(len(keep), bool)
        for k, g in enumerate(glass):
            inside_g = pip(uv[keep], g)
            is_glass |= inside_g
            if k in solid:
                is_solid |= inside_g
        for fi, g, sd in zip(keep, is_glass, is_solid):
            bm.faces[fi].material_index = i_solid if sd else (i_glass if g else i_band)
        counts[nm] = [int(is_glass.sum()), int(len(keep) - is_glass.sum())]
    # the cuts leave fans of coplanar slivers in each of the loft's quads: merged back, never across an outline
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(0.4), verts=bm.verts, edges=bm.edges, delimit={"MATERIAL"})
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4], quad_method="BEAUTY", ngon_method="BEAUTY")
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()
    bm.normal_update()
    pane_faces = [f for f in bm.faces if f.material_index in (i_glass, i_band, i_solid)]
    band = [f for f in pane_faces if f.material_index == i_band]
    # The glass sits under the surface: its faces are parted from the body along the outline and moved in along the
    # body's own (smooth) normals. The seal is the wall of the opening down to the glass, the band a black copy of
    # the glass's edge faces just under them; both are a part of their own, so the shell keeps only surfaces that
    # face out of the car (which is what the cabin is fitted to)
    inside = {f.index for f in pane_faces}
    normal = {}
    for f in pane_faces:
        for v in f.verts:
            if v.index not in normal:
                normal[v.index] = body_normal(v.co)
    # (a sliver the triangulation turned over is turned back: it faces out as the body does there)
    for f in pane_faces:
        if f.normal.dot(sum((normal[v.index] for v in f.verts), Vector())) < 0:
            f.normal_flip()
    index, verts, faces = {}, [], []

    def vert(co):
        key = (round(co.x, 5), round(co.y, 5), round(co.z, 5))
        if key not in index:
            index[key] = len(verts)
            verts.append(tuple(co))
        return index[key]

    rim = set()
    for f in pane_faces:
        for l in f.loops:
            if all(g.index in inside for g in l.edge.link_faces):
                continue
            rim.add(l.edge)
            a, b = l.vert, l.link_loop_next.vert     # the glass is on this edge's left, seen from outside
            q = [vert(a.co), vert(b.co), vert(b.co - normal[b.index] * INSET), vert(a.co - normal[a.index] * INSET)]
            if len(set(q)) == 4:
                faces.append(q)
    seal = len(faces)
    for f in band:
        q = [vert(v.co - normal[v.index] * (INSET + FRIT_GAP)) for v in f.verts]
        if len(set(q)) >= 3:
            faces.append(q)
    def key(co):
        return (round(co.x, 6), round(co.y, 6), round(co.z, 6))

    moved = {key(v.co): v.co - normal[v.index] * INSET for f in pane_faces for v in f.verts}
    bmesh.ops.split_edges(bm, edges=list(rim))
    for v in {v for f in pane_faces for v in f.verts}:
        v.co = moved[key(v.co)]
    for f in band:
        f.material_index = i_glass
    for f in pane_faces:
        if f.material_index == i_solid:
            f.material_index = i_carbon
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    # (the markers go, last first; the carbon, if it was added after them, moves down with the faces that use it)
    idx = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", idx)
    idx[idx > i_solid] -= 2
    me.materials.pop(index=i_solid)
    me.materials.pop(index=i_band)
    me.polygons.foreach_set("material_index", idx)
    bpy.data.materials.remove(marker)
    bpy.data.materials.remove(marker2)
    me.update()
    trim = v1.mesh_from("glazing_trim", verts, faces, pal["black"])
    v1.shade_smooth(trim, 50)
    REPORT.clear()
    REPORT.update(faces=counts, seal=seal, trim_triangles=v1.tri_count([trim]))
    print("[lc-gt3 glazing]", REPORT)
    return shell, trim
