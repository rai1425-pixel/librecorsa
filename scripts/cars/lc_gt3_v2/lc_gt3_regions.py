"""Paint regions drawn on the body: each region is a closed loop of anchors, every anchor placed on the body by a ray
from the view that suits it, the loop joined across the surface, cut into the shell, and the inside flood-filled from
a seed; the fill stops at the cut and at any face that is not in the materials it may paint over

An anchor is (view, u, v) or (view, u, v, "c") for a corner:
  "x"  (y, z) seen from the left side (+x),  "-x" from the right
  "y"  (x, z) seen from the front,           "yb" from behind
  "z"  (x, y) seen from above
  "p"  (x, y, z) a point as it is (off the body, under its lower edge for instance)
  "cf" / "cr"  (u, v) a pixel of the concept's front / rear image (cameras.json, 1376 x 768): the body where that
       camera sees it, so a region can be traced straight off the concept; "cfm" / "crm" are the same cameras
       mirrored across the centre line (the front camera sees the left side, the rear camera the right)
Regions are drawn on the left (+x) side; `mirrored` gives the right side's copy.
"""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


DEBUG = False   # print each region's cut and fill, and keep its loop, cut and faces in DUMP
DUMP = {}
TOL = 1e-4      # how near a vertex must be to a loop's cutting band to count as on the cut


def bvh_of(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(obj, dg)


RAY = {"x": ((3.0, None, None), (-1, 0, 0)), "-x": ((-3.0, None, None), (1, 0, 0)), "y": ((None, -4.0, None), (0, 1, 0)),
       "yb": ((None, 4.0, None), (0, -1, 0)), "z": ((None, None, 3.0), (0, 0, -1))}
UV = {"x": (1, 2), "-x": (1, 2), "y": (0, 2), "yb": (0, 2), "z": (0, 1)}

CAM_VIEWS = {"cf": ("front", 1), "cr": ("rear", 1), "cfm": ("front", -1), "crm": ("rear", -1)}
CAM_W, CAM_H = 1376, 768
_CAMS = {}


def cam_ray(view, u, v):
    """The concept camera's ray through pixel (u, v): (origin, unit direction), mirrored across x = 0 for "cfm"/"crm"
    (the same pinhole model as the look renders: 36 mm sensor across the width, square pixels)"""
    name, sx = CAM_VIEWS[view]
    if name not in _CAMS:
        cams = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cameras.json")))
        pose = cams[name]
        yaw, pitch = (math.radians(a) for a in pose["ypr"][:2])
        fwd = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
        right = fwd.cross(Vector((0, 0, 1))).normalized()
        _CAMS[name] = (Vector(pose["pos"]), fwd, right, right.cross(fwd), pose["lens"] / 36.0 * CAM_W)
    pos, fwd, right, up, f = _CAMS[name]
    d = (right * ((u + 0.5 - CAM_W / 2) / f) + up * (-(v + 0.5 - CAM_H / 2) / f) + fwd).normalized()
    return Vector((pos.x * sx, pos.y, pos.z)), Vector((d.x * sx, d.y, d.z))


def view_dir(a):
    """The direction an anchor is seen along (toward the viewer), for the cut"""
    if a[0] in CAM_VIEWS:
        return -cam_ray(a[0], a[1], a[2])[1]
    return -Vector(RAY[a[0]][1])


def place(bvh, a):
    """The anchor's point on the body (or as given when its ray misses), and whether it is a corner"""
    view = a[0]
    corner = len(a) > (4 if view == "p" else 3) and a[-1] == "c"
    if view == "p":
        return Vector(a[1:4]), corner
    if view in CAM_VIEWS:
        o, d = cam_ray(view, a[1], a[2])
        loc, _n, _i, _d = bvh.ray_cast(o, d, 30.0)
        if loc is None:
            # past the silhouette: the point of the ray nearest the body, moved onto it
            best = None
            for k in range(400):
                q = o + d * (2.0 + k * 0.025)
                near, _n, _i, dist = bvh.find_nearest(q)
                if near is not None and (best is None or dist < best[1]):
                    best = (near, dist)
            return (best[0] if best else o + d * 6.0), corner
        return loc, corner
    o, d = RAY[view]
    iu, iv = UV[view]
    p = [c if c is not None else 0.0 for c in o]
    p[iu], p[iv] = a[1], a[2]
    loc, _n, _i, _d = bvh.ray_cast(Vector(p), Vector(d), 10.0)
    if loc is None:
        # missed (below the body's edge): put the point level with the nearest surface along the ray's axis
        q = list(p)
        ax = [k for k in range(3) if o[k] is not None][0]
        q[ax] = {"x": 0.95, "-x": -0.95, "y": -2.0, "yb": 2.0, "z": 0.8}[view]
        near, _n, _i, _d = bvh.find_nearest(Vector(q))
        q[ax] = near[ax] if near is not None else q[ax]
        return Vector(q), corner
    return loc, corner


def mirrored(anchors):
    out = []
    for a in anchors:
        v = a[0]
        if v == "x":
            out.append(("-x",) + tuple(a[1:]))
        elif v == "-x":
            out.append(("x",) + tuple(a[1:]))
        elif v in ("y", "yb", "z"):
            out.append((v, -a[1]) + tuple(a[2:]))
        elif v in CAM_VIEWS:
            out.append(({"cf": "cfm", "cfm": "cf", "cr": "crm", "crm": "cr"}[v],) + tuple(a[1:]))
        else:
            out.append(("p", -a[1]) + tuple(a[2:]))
    return out[::-1]


def surface_loop(bvh, anchors, step=0.008, snap=0.05):
    """Points along the closed loop through the anchors: a Catmull-Rom curve (tangents dropped at corners), each
    sample moved onto the nearest surface when one is near; returns [(point, cut direction)], the cut direction being
    the anchors' view direction (blended between anchors of different views) square to the loop"""
    P = [place(bvh, a) for a in anchors]
    n = len(anchors)
    real = [i for i in range(n) if anchors[i][0] != "p"]
    VDS = []
    for i in range(n):
        # a free point takes the view of the next anchor that has one
        j = i if anchors[i][0] != "p" else next((k for k in real if k > i), real[0] if real else None)
        VDS.append(view_dir(anchors[j]) if j is not None else Vector((1, 0, 0)))
    pts, dirs = [], []
    for i in range(n):
        (p1, c1), (p2, c2) = P[i], P[(i + 1) % n]
        p0, p3 = P[(i - 1) % n][0], P[(i + 2) % n][0]
        m1 = Vector((0, 0, 0)) if c1 else (p2 - p0) * 0.5
        m2 = Vector((0, 0, 0)) if c2 else (p3 - p1) * 0.5
        d1, d2 = VDS[i], VDS[(i + 1) % n]
        k = max(2, int((p2 - p1).length / step))
        for j in range(k):
            t = j / k
            h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
            c = p1 * h00 + m1 * h10 + p2 * h01 + m2 * h11
            loc, _nor, _i, d = bvh.find_nearest(c)
            pts.append(loc if (loc is not None and d < snap) else c)
            dirs.append((d1 * (1 - t) + d2 * t).normalized())
    out = []
    m = len(pts)
    for i in range(m):
        T = (pts[(i + 1) % m] - pts[i - 1])
        T = T.normalized() if T.length > 1e-9 else Vector((1, 0, 0))
        R = dirs[i] - T * dirs[i].dot(T)
        if R.length < 0.2:
            _l, nor, _i, _d = bvh.find_nearest(pts[i])
            R = nor - T * nor.dot(T)
        out.append((pts[i], R.normalized()))
    return out


def symmetric(half):
    """A loop across the centre line from its left half, drawn from one point on the centre line to another"""
    strip = lambda a: tuple(a[:-1]) if a[-1] == "c" else tuple(a)
    h = [strip(half[0])] + list(half[1:-1]) + [strip(half[-1])]
    return h + mirrored(h)[1:-1]


def ribbon(loop, name, half=0.07):
    """A band standing on the loop along its cut directions: what `knife` cuts along. The loop itself is a row of the
    band's edges, so the cut follows it from point to point: in a band of two rows only, twisted where its direction
    turns (round a corner of the body), the surface meets each quad's diagonal off the line and the cut is a saw edge"""
    n = len(loop)
    verts = [tuple(p - nm * half) for p, nm in loop] + [tuple(p) for p, nm in loop] + [tuple(p + nm * half) for p, nm in loop]
    # triangles, so the cut and the test for lying on it (a BVH of the same triangles) see the same surface
    faces = []
    for i in range(n):
        j = (i + 1) % n
        for a in (0, n):
            faces += [(a + i, a + j, a + n + j), (a + i, a + n + j, a + n + i)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o, verts, faces


def paint_regions(v1, shell, regions, material, over, margin=0.06):
    """regions: [(anchors, seeds)] (each drawn already for its side); cuts every loop in one go, then fills each
    region from its seeds (anchors themselves) up to its own loop; returns the faces painted per region"""
    bvh = bvh_of(shell)
    cutters, rib = [], []
    for k, (anchors, seeds) in enumerate(regions):
        loop = surface_loop(bvh, anchors)
        o, verts, faces = ribbon(loop, f"region_{k}")
        cutters.append(o)
        P = np.array([tuple(p) for p, _n in loop])
        if DEBUG:
            DUMP.setdefault("loops", []).append(P)
        rib.append((BVHTree.FromPolygons(verts, faces), P.min(0) - margin, P.max(0) + margin,
                    [place(bvh, s)[0] for s in seeds]))
    shell = v1.knife(shell, cutters)
    names = [m.name if m else "" for m in shell.data.materials]
    if material.name not in names:
        shell.data.materials.append(material)
        names.append(material.name)
    target = names.index(material.name)
    allowed = {names.index(m.name) for m in over if m.name in names} | {target}
    me = shell.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    sbvh = BVHTree.FromBMesh(bm)
    counts = []
    for rbvh, lo, hi, seeds in rib:
        def on_cut(e):
            return all(rbvh.find_nearest(v.co)[3] is not None and rbvh.find_nearest(v.co)[3] < TOL for v in e.verts)
        lo_v, hi_v = Vector(lo), Vector(hi)
        def inside(f):
            c = f.calc_center_median()
            return all(lo_v[i] <= c[i] <= hi_v[i] for i in range(3))
        start = []
        for s in seeds:
            _loc, _n, idx, _d = sbvh.find_nearest(s)
            if idx is not None and bm.faces[idx].material_index in allowed:
                start.append(bm.faces[idx])
        seen = set(f.index for f in start)
        stack = list(start)
        cut_cache = {}
        painted = 0
        while stack:
            f = stack.pop()
            f.material_index = target
            painted += 1
            for e in f.edges:
                if e.index not in cut_cache:
                    cut_cache[e.index] = on_cut(e)
                if cut_cache[e.index]:
                    continue
                for g in e.link_faces:
                    if g.index in seen or g.material_index not in allowed or not inside(g):
                        continue
                    seen.add(g.index)
                    stack.append(g)
        counts.append(painted)
        if DEBUG:
            ncut = sum(1 for e in bm.edges if on_cut(e))
            print("region cut edges", ncut, "painted", painted, "seeds", len(start))
            DUMP.setdefault("painted", []).append(np.array([tuple(bm.faces[i].calc_center_median()) for i in seen]))
            DUMP.setdefault("cuts", []).append(np.array([tuple((e.verts[0].co + e.verts[1].co) / 2) for e in bm.edges if cut_cache.get(e.index)]))
    bm.to_mesh(me)
    bm.free()
    me.update()
    return shell, counts
