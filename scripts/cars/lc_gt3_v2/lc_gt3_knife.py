"""Outlines traced on a concept image, cut into the shell along the rays of that image's matched camera (and of its
mirror image across the centre line), and the faces inside given a material. Headless: walls along the rays are
cut in with the v1 script's intersect knife, and faces are tested by projecting them into the image."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix

W, H = 1376, 768

def pixel_to_world(cam, u, v, dist=0.6):
    f = cam.data.lens / cam.data.sensor_width * W
    x = (u - W / 2) / f * dist
    y = -(v - H / 2) / f * dist
    return cam.matrix_world @ Vector((x, y, -dist))

def mirrored_camera(cam, name):
    m = Matrix.Scale(-1, 4, Vector((1, 0, 0))) @ cam.matrix_world @ Matrix.Scale(-1, 4, Vector((1, 0, 0)))
    c = bpy.data.objects.get(name)
    if c is None:
        c = bpy.data.objects.new(name, cam.data.copy())
        bpy.context.scene.collection.objects.link(c)
    c.matrix_world = m
    c.data.lens = cam.data.lens; c.data.sensor_width = cam.data.sensor_width; c.data.sensor_fit = "HORIZONTAL"
    return c

# ---------------------------------------------------------------------------------------------------------------
# Without the viewport: walls along the camera's rays through each outline, cut in with v1's intersect knife
# ---------------------------------------------------------------------------------------------------------------
from mathutils.bvhtree import BVHTree

SIGMA = 1.5

def smooth_loop(loop, step=3.0, sigma=None):
    sigma = SIGMA if sigma is None else sigma
    P = np.array(loop, float)
    P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(8, int(s[-1] / step))
    t = np.linspace(0, s[-1], n, endpoint=False)
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    if sigma > 0:
        k = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
        w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
        Q = np.stack([np.convolve(np.r_[Q[-len(k):, d], Q[:, d], Q[:len(k), d]], w, "same")[len(k):-len(k)] for d in (0, 1)], 1)
    return Q

def ray_dir(cam, u, v):
    p = pixel_to_world(cam, u, v, 1.0)
    e = cam.matrix_world.translation
    return (p - e).normalized()

def band_cutter(cam, loops, bvh, flip=False, half=0.06, name="band"):
    eye = cam.matrix_world.translation.copy()
    verts, faces = [], []
    for loop in loops:
        pts = []
        for (u, v) in loop:
            if flip: u = W - u
            d = ray_dir(cam, u, v)
            hit = bvh.ray_cast(eye, d, 30.0)
            pts.append((d, hit[3] if hit[0] is not None else None))
        n = len(pts)
        for i in range(n):
            (d0, t0), (d1, t1) = pts[i], pts[(i + 1) % n]
            if t0 is None or t1 is None or abs(t0 - t1) > 0.5:
                continue
            a, b = min(t0, t1) - half, max(t0, t1) + half
            base = len(verts)
            verts += [eye + d0 * a, eye + d1 * a, eye + d1 * b, eye + d0 * b]
            faces.append((base, base + 1, base + 2, base + 3))
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def face_visible(shell, cam, occluders=()):
    me = shell.data; n = len(me.polygons)
    C = np.zeros((n, 3)); N = np.zeros((n, 3))
    me.polygons.foreach_get("center", C.ravel()); me.polygons.foreach_get("normal", N.ravel())
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(o, dg) for o in [shell, *occluders]]
    eye = np.array(cam.matrix_world.translation)
    vis = ((eye - C) * N).sum(1) > 0
    for i in np.where(vis)[0]:
        d = Vector(C[i] - eye); dist = d.length; d.normalize()
        for t in trees:
            if t.ray_cast(Vector(eye), d, dist - 0.003)[0] is not None:
                vis[i] = False; break
    return vis, C

def project_uv(cam, C):
    M = np.array(cam.matrix_world.inverted())
    Ph = np.c_[C, np.ones(len(C))] @ M.T
    f = cam.data.lens / cam.data.sensor_width * W
    z = -Ph[:, 2]
    return np.c_[W / 2 + f * Ph[:, 0] / z, H / 2 - f * Ph[:, 1] / z], z

def pip(pts, poly):
    x, y = pts[:, 0], pts[:, 1]; inside = np.zeros(len(pts), bool)
    px, py = poly[:, 0], poly[:, 1]; j = len(poly) - 1
    for i in range(len(poly)):
        cond = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-12) + px[i])
        inside ^= cond; j = i
    return inside

def cut_and_paint(v1, shell, views, paint_index, occluders=(), split_y=0.25, blend=0.25, min_island=60, cut=True):
    """views: {"front": (cam, mirrored cam, layers), "rear": (...)}; each face is painted from the front pair ahead
    of split_y and the rear pair behind it (both within `blend` of it), by the camera on its own side of the car;
    priority glass > carbon > teal over paint. Small islands of any label are then merged into their neighbours."""
    if cut:
        dg = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(shell, dg)
        cutters = []
        for fam, (cam, camm, layers) in views.items():
            for c, flip in ((cam, False), (camm, True)):
                for loops, _m in layers:
                    cutters.append(band_cutter(c, [smooth_loop(l) for l in loops], bvh, flip))
        cutters = [c for c in cutters if len(c.data.polygons)]
        name = shell.name
        shell = v1.knife(shell, cutters); shell.name = name
    me = shell.data; n = len(me.polygons)
    idx = np.zeros(n, np.int32); me.polygons.foreach_get("material_index", idx)
    N = np.zeros((n, 3)); me.polygons.foreach_get("normal", N.ravel())
    label = idx.copy()
    prio = {}
    for fam, (cam, camm, layers) in views.items():
        for c, flip in ((cam, False), (camm, True)):
            vis, C = face_visible(shell, c, occluders)
            eye = np.array(c.matrix_world.translation)
            side = np.sign(eye[0])
            region = (C[:, 1] < split_y + blend) if fam == "front" else (C[:, 1] > split_y - blend)
            region &= (np.sign(C[:, 0]) == side) | (np.abs(C[:, 0]) < 0.35)
            uv, z = project_uv(c, C)
            if flip: uv[:, 0] = W - uv[:, 0]
            for rank, (loops, mi) in enumerate(layers):
                inside = np.zeros(n, bool)
                for l in loops: inside |= pip(uv, smooth_loop(l))
                take = vis & region & inside & (idx == paint_index)
                for i in np.where(take)[0]:
                    if prio.get(i, -1) < rank:
                        prio[i] = rank; label[i] = mi
    # merge small islands
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    seen = np.zeros(n, bool)
    for f0 in range(n):
        if seen[f0] or idx[f0] != paint_index and label[f0] == idx[f0]:
            continue
        lab = label[f0]; stack = [f0]; comp = []; seen[f0] = True
        while stack:
            f = stack.pop(); comp.append(f)
            for e in bm.faces[f].edges:
                for g in e.link_faces:
                    gi = g.index
                    if not seen[gi] and label[gi] == lab and (idx[gi] == paint_index or label[gi] != idx[gi]):
                        seen[gi] = True; stack.append(gi)
        if len(comp) < min_island:
            cs = set(comp); nb = {}
            for f in comp:
                for e in bm.faces[f].edges:
                    for g in e.link_faces:
                        if g.index not in cs and idx[g.index] == paint_index or (g.index not in cs and label[g.index] != idx[g.index]):
                            nb[label[g.index]] = nb.get(label[g.index], 0) + 1
            if nb:
                new = max(nb, key=nb.get)
                for f in comp: label[f] = new
    bm.free()
    me.polygons.foreach_set("material_index", label); me.update()
    return shell
