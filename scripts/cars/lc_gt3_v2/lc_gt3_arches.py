"""LC-GT3 wheel-arch lips: a slim flange round each wheel opening, as the concept draws its arches. The openings are
cut clean through the shell (v1.cut_arches), which leaves an edge with no thickness; the lip gives it a crisp eyebrow
that stands a few millimetres proud at the opening and fades into the wing, with a short return into the arch.

The lip is laid on the finished body: each of its sections starts at the opening's edge, found by rays from the
side, and walks outwards along the surface. Every stretch takes the colour of the body under it, so the teal ahead
of the rear wheels and the carbon low on the tail carry on across it."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

LIP = dict(
    width=0.026,        # along the surface, from the opening's edge
    proud=0.0045,       # at the opening
    proud_out=0.0022,   # at the outer edge, before the chamfer down to the body
    chamfer=0.0035,
    ret=0.016,          # the return into the arch
    over=0.0015,        # the lip overhangs the cut edge by this much
    step=3.0,           # degrees between sections
    # lowest point of the lip ahead of and behind each wheel (below: bumper corner, gill box, sill, lower tail)
    # (behind the front wheel the wing's skin is its own part with its own edge: the lip starts above it)
    z_min={"F": (0.20, 0.668), "R": (0.20, 0.20)},
)


def _bvh(objs):
    """One tree over the objects' faces (world space) and each face's material"""
    V, F, M = [], [], []
    for o in objs:
        me = o.data; mw = o.matrix_world; k = len(V)
        V += [tuple(mw @ v.co) for v in me.vertices]
        F += [tuple(k + i for i in p.vertices) for p in me.polygons]
        M += [me.materials[p.material_index] if me.materials else None for p in me.polygons]
    return BVHTree.FromPolygons(V, F), M


def _section(bvh, cy, cz, r0, a, p):
    """The lip's section at angle a: (points A B M C D from the return's foot to the outer foot, face index for the
    colour), or None where the body has no clean edge there"""
    rad = Vector((0.0, math.cos(a), math.sin(a)))
    E = nE = None
    for r in np.arange(r0 - 0.004, r0 + 0.020, 0.001):
        loc, n, _i, _d = bvh.ray_cast(Vector((2.0, cy + r * rad.y, cz + r * rad.z)), Vector((-1.0, 0.0, 0.0)), 1.3)
        if loc is not None and loc.x > 0.80 and n.x > 0.15:
            E, nE = loc, n
            break
    if E is None:
        return None
    t = rad - nE * rad.dot(nE)          # outwards from the opening, along the surface
    if t.length < 0.3:
        return None
    t.normalize()

    def on(s):
        q, n, i, d = bvh.find_nearest(E + t * s)
        if q is None or d > 0.012 or n.dot(nE) < 0.6:
            return None
        return q, n, i

    w = p["width"]
    S = [on(0.002), on(0.5 * w), on(w - p["chamfer"]), on(w), on(0.6 * w)]
    if any(s is None for s in S):
        return None
    (q0, n0, _), (q1, n1, _), (q2, n2, _), (q3, n3, _), (_q, _n, face) = S
    B = q0 + n0 * p["proud"] - t * (0.002 + p["over"])
    A = B - n0 * (p["proud"] + p["ret"])
    M = q1 + n1 * 0.5 * (p["proud"] + p["proud_out"])
    C = q2 + n2 * p["proud_out"]
    D = q3 - n3 * 0.0008
    return [A, B, M, C, D], face


def build_arch_lips(v1, pal, parts, shell, p=LIP):
    """Lips round the four wheel openings; returns what was built"""
    import lc_gt3_sides as SD
    bvh, mats = _bvh([shell])
    plain = {pal["paint"].name, pal["accent"].name, pal["carbon"].name, pal["black"].name}
    report = {}
    for axle, cy in (("F", v1.FRONT_AXLE_Y), ("R", v1.REAR_AXLE_Y)):
        cz = v1.TYRE_R[axle] + 0.004
        r0 = v1.TYRE_R[axle] + (0.022 if axle == "F" else 0.020)
        z_front, z_back = p["z_min"][axle]
        runs, run = [], []
        for deg in np.arange(-60.0, 240.0 + 1e-6, p["step"]):   # 0 points at the tail, 90 up, 180 at the nose
            a = math.radians(deg)
            sec = _section(bvh, cy, cz, r0, a, p)
            if sec is not None:
                z_edge = sec[0][1].z
                if z_edge < (z_back if math.cos(a) > 0 else z_front):
                    sec = None
            if sec is None:
                if len(run) > 1:
                    runs.append(run)
                run = []
            else:
                run.append(sec)
        if len(run) > 1:
            runs.append(run)
        V, F, FM, slots = [], [], [], []
        for run in runs:
            k0 = len(V)
            for pts, _f in run:
                V += [tuple(q) for q in pts]
            used = []
            for j in range(len(run) - 1):
                m = mats[run[j][1]]
                if m is None or m.name not in plain:
                    m = pal["paint"]
                if m not in slots:
                    slots.append(m)
                used.append(slots.index(m))
                a0, b0 = k0 + 5 * j, k0 + 5 * (j + 1)
                for i in range(4):
                    F.append((a0 + i, a0 + i + 1, b0 + i + 1, b0 + i)); FM.append(used[-1])
            for end, slot in ((k0, used[0]), (k0 + 5 * (len(run) - 1), used[-1])):   # the ends, closed
                F.append((end, end + 1, end + 2, end + 3, end + 4)); FM.append(slot)
        if not F:
            report[axle] = 0
            continue
        for mirror in (False, True):
            o = SD.obj_from(f"arch_lip_{axle}", V, F, slots, FM, mirror=mirror)
            _outwards(o, cy, cz, mirror)
            v1.shade_smooth(o, 35)
            parts.append(o)
        report[axle] = dict(runs=[len(r) for r in runs], faces=len(F))
    return report


def _outwards(o, cy, cz, mirror):
    """Turn the lip's faces to look away from its own middle line (the flange out of the body, the return at the axle)"""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # recalc works per island and may pick the inside: check one flange face per island against the car's side
    bm.faces.ensure_lookup_table()
    seen = set()
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        isl, stack = [], [f0]; seen.add(f0.index)
        while stack:
            f = stack.pop(); isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index); stack.append(g)
        score = sum(f.normal.x * f.calc_area() for f in isl) * (-1.0 if mirror else 1.0)
        if score < 0:
            bmesh.ops.reverse_faces(bm, faces=isl)
    bm.to_mesh(o.data); bm.free(); o.data.update()
