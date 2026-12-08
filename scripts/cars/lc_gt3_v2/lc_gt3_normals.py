"""Fair normals for the cut shell. The cuts (arches, face openings, glass and paint outlines) leave slivers and fans
whose averaged normals shade as smudges round every opening. The body's outer surface is still the loft's, so each
corner of an outer face takes its normal from the uncut loft at that point instead: the shading is then the loft's own,
whatever the triangles under it. Faces that left the loft (pocket walls, arch liners, lips) keep their own normals.

    fair = snapshot(shell)                 # straight after the loft is built, before any cut
    ...cuts, paint, tidy...
    apply(v1, shell, fair)                 # last step on the shell
"""
import math
import bpy, bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def snapshot(shell):
    """The uncut loft as (BVH of its triangles, triangles' vertex indices, vertex positions, smooth vertex normals)"""
    bm = bmesh.new(); bm.from_mesh(shell.data)
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="SHORT_EDGE")
    bm.normal_update(); bm.verts.ensure_lookup_table()
    P = np.array([v.co[:] for v in bm.verts]); T = [[v.index for v in f.verts] for f in bm.faces]
    # angle-weighted vertex normals
    N = np.zeros_like(P)
    for f in bm.faces:
        for l in f.loops:
            N[l.vert.index] += np.array(f.normal) * l.calc_angle()
    bm.free()
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return BVHTree.FromPolygons([tuple(p) for p in P], T), np.array(T), P, N


def fair_normals(fair, pts):
    """(normals of the loft at its points nearest pts, distances to them)"""
    bvh, T, P, N = fair
    m = len(pts); L = np.zeros((m, 3)); I = np.zeros(m, np.int64); D = np.full(m, 1e9)
    for k, p in enumerate(pts):
        loc, _n, idx, dist = bvh.find_nearest(Vector(p))
        if loc is not None:
            L[k] = loc; I[k] = idx; D[k] = dist
    t = T[I]; a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
    v0, v1, v2 = b - a, c - a, L - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01; ok = np.abs(den) > 1e-18; den = np.where(ok, den, 1.0)
    v = np.where(ok, (d11 * d20 - d01 * d21) / den, 0.0); w = np.where(ok, (d00 * d21 - d01 * d20) / den, 0.0)
    u = np.clip(1 - v - w, 0, 1); v = np.clip(v, 0, 1); w = np.clip(w, 0, 1)
    n = u[:, None] * N[t[:, 0]] + v[:, None] * N[t[:, 1]] + w[:, None] * N[t[:, 2]]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), D


def fair_normal(fair, p):
    n, d = fair_normals(fair, [p])
    return n[0], float(d[0])


def apply(v1, shell, fair, near=0.0012, far=0.004, angle=(40.0, 65.0), sharp=50):
    """Custom normals on `shell` from the loft `fair` (see snapshot). A face is on the loft when all its vertices and
    its centre are within `near` of it (weight easing to nothing at `far`) and it faces the loft's way to within
    angle[0] degrees (easing to nothing at angle[1]). Its corners take the loft's normal by that weight; the rest keep
    Blender's own, with edges over `sharp` degrees split (the angle `build_car` smooths the shell by afterwards).
    Returns counts for the build log; corners_off_by_1deg must be 0."""
    me = shell.data
    v1.shade_smooth(shell, sharp)
    nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.zeros(nv * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    VN, VD = fair_normals(fair, co)
    auto = np.zeros(nl * 3); me.corner_normals.foreach_get("vector", auto); auto = auto.reshape(-1, 3)
    lv = np.zeros(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
    ltot = np.zeros(nf, np.int32); me.polygons.foreach_get("loop_total", ltot)
    lf = np.repeat(np.arange(nf), ltot)       # corners are stored face by face
    FN = np.zeros(nf * 3); me.polygons.foreach_get("normal", FN); FN = FN.reshape(-1, 3)
    FA = np.zeros(nf); me.polygons.foreach_get("area", FA)
    FC = np.zeros(nf * 3); me.polygons.foreach_get("center", FC); FC = FC.reshape(-1, 3)
    CN, CD = fair_normals(fair, FC)
    c0, c1 = math.cos(math.radians(angle[0])), math.cos(math.radians(angle[1]))

    def ease(t):
        t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

    d = CD.copy(); np.maximum.at(d, lf, VD[lv])     # the farthest of a face's centre and vertices from the loft
    w = ease((far - d) / (far - near))
    w *= np.where(FA > 1e-9, ease(((FN * CN).sum(1) - c1) / (c0 - c1)), 1.0)
    wl = w[lf][:, None]
    out = wl * VN[lv] + (1 - wl) * auto
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    taken = int((w > 0).sum())
    # Stored as free normals (a plain vector per corner), not in the smooth fans' own frames: the fans change when
    # `build_car` marks the sharp edges again and when the parts are joined on, and these must not turn with them
    if "custom_normal" in me.attributes:
        me.attributes.remove(me.attributes["custom_normal"])
    att = me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
    att.data.foreach_set("vector", out.ravel())
    me.update()
    got = np.zeros(nl * 3); me.corner_normals.foreach_get("vector", got)
    dev = np.degrees(np.arccos(np.clip((got.reshape(-1, 3) * out).sum(1), -1, 1)))
    return {"faces": nf, "fair_faces": taken, "corners_off_by_1deg": int((dev > 1).sum()), "worst_deg": round(float(dev.max()), 2)}


def plain_copy(fn):
    """Wrap a function that copies the shell's mesh into another object (the cabin's inner skin, which also turns the
    faces round): the copy must not carry the shell's custom normals"""
    def wrapped(*a, **k):
        o = fn(*a, **k)
        me = getattr(o, "data", None)
        if me is not None and "custom_normal" in me.attributes:
            me.attributes.remove(me.attributes["custom_normal"])
        return o
    wrapped._plain_copy = True
    return wrapped
