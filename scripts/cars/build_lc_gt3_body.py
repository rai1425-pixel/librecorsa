"""Build the LC-GT3's body GLB from nothing: LibreCorsa's own GT3 car, modelled procedurally in Blender.

Runs as Blender's Python, headless (bpy, bmesh, mathutils and numpy only), either through the Blender executable or
the `bpy` module from PyPI:

    blender --background --factory-startup --python scripts/cars/build_lc_gt3_body.py -- [options]
    python3 scripts/cars/build_lc_gt3_body.py [options]        # with `pip install bpy`

    --out public/cars/lc-gt3/model/lc-gt3.glb     the game's model (default)
    --renders artifacts/lc-gt3/renders            studio stills to check the shape against the concept
    --views front34,rear34,side                   which stills (VIEWS); front34 and rear34 match the concept's angles
    --turntable 48                                also that many frames round the car, into renders/turntable
    --blend artifacts/lc-gt3/lc-gt3.blend         the scene, to open in Blender
    --samples 48 --res 1600x900                   Cycles samples and size of the stills

The design is concept 03 (docs/cars/lc-gt3/concepts/): a front-engined GT3 coupe whose face and tail are one motif,
a full-width mesh panel inside a ring of light (white at the front, red at the back), with the rear wing on two
swan-neck pylons from the deck. Every surface here is built from the numbers in this file; nothing is imported.

Output node layout (read by src/lib/ported-car-model.ts):
    CAR (extras: wheelCentres, tyreRadius, tyreHalfWidth, wheelbaseM, trackWidthM, steer, cameras, source)
      BODY              everything that does not spin or steer: body, glass, lights, aero, cockpit
      STEER             steering-wheel pivot, column along its local +Z
      WHEEL_RF          hub pivot (translation only); likewise WHEEL_LF, WHEEL_RR, WHEEL_LR
        WHEEL_RF_RIM    rim, spokes, centre-lock nut and brake disc, camber baked in
        WHEEL_RF_TYRE   tyre, one primitive
      HUB_RF            the calliper: steers and rides with the wheel, does not spin

Frame (glTF): metres, +X left, +Y up, +Z forward, tyres on y = 0, origin under the middle of the wheelbase. In Blender
that is +X left, +Z up and the nose towards -Y; the exporter's +Y-up conversion does the rest.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys

import bpy  # first: bmesh and mathutils come with it
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ---------------------------------------------------------------------------------------------------------------
# Hard points (LcGt3Config.ts): Blender frame, y positive towards the tail
# ---------------------------------------------------------------------------------------------------------------
WHEELBASE = 2.70
FRONT_AXLE_Y = -WHEELBASE / 2
REAR_AXLE_Y = WHEELBASE / 2
TRACK_F = 1.70
TRACK_R = 1.69
TYRE_R = {"F": 0.340, "R": 0.3525}
TYRE_W = {"F": 0.315, "R": 0.325}
RIM_R = 0.2286  # 18 in
CAMBER_DEG = {"F": -3.2, "R": -2.3}
NOSE_Y = -2.42
TAIL_Y = 2.27
HALF_WIDTH = 1.024  # 2.048 m over the arches (GT3 limit 2.05 m)
ROOF_Z = 1.235

SOURCE = {
    "title": "LC-GT3",
    "author": "LibreCorsa",
    "license": "AGPL-3.0",
    "note": "Modelled procedurally by scripts/cars/build_lc_gt3_body.py from LibreCorsa's own concept 03",
}


# ---------------------------------------------------------------------------------------------------------------
# Scene, materials
# ---------------------------------------------------------------------------------------------------------------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


MATS: dict[str, bpy.types.Material] = {}


def mat(name, rgb, metallic=0.0, rough=0.5, emission=None, alpha=1.0, coat=0.0, emit_strength=6.0):
    """A Principled material; names follow ported-car-materials.ts (paint, carbon, glass, light, tyre, rim, ...)"""
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
    if emission is not None:
        b.inputs["Emission Color"].default_value = (*emission, 1.0)
        b.inputs["Emission Strength"].default_value = emit_strength
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND" if hasattr(m, "blend_method") else m.blend_method
        try:
            m.surface_render_method = "BLENDED"
        except AttributeError:
            pass
    MATS[name] = m
    return m


def dim_specular(m, level):
    """A material whose dielectric reflection is `level` of the usual 4 % (KHR_materials_specular): deep black
    plastic that stays dark in a bright studio"""
    b = m.node_tree.nodes["Principled BSDF"]
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.5 * level
    return m


def palette():
    return {
        "paint": mat("body_paint_primary", (0.86, 0.87, 0.88), rough=0.32, coat=1.0),
        "accent": mat("body_paint_accent", (0.003, 0.15, 0.175), rough=0.32, coat=1.0),
        "carbon": mat("carbon_fibre", (0.007, 0.007, 0.008), rough=0.35, coat=0.25),
        "black": mat("trim_black_satin", (0.02, 0.02, 0.022), rough=0.6),
        "grille": mat("grille_mesh_black", (0.012, 0.012, 0.014), rough=0.7),
        "glass": mat("glass_window_tint", (0.04, 0.05, 0.058), rough=0.03, alpha=0.32),
        "light_front": mat("lc_headlight_ring", (0.9, 0.95, 1.0), emission=(0.85, 0.93, 1.0), emit_strength=8.0),
        # the headlight's own smoked lens (not the windows' tinted glass; a mirror-smooth one showed the dark mouth
        # behind it as grain in Cycles) and its deep near-black housing
        "lamp_lens": mat("lc_headlight_lens", (0.012, 0.013, 0.015), rough=0.2, alpha=0.3),
        "lamp_housing": dim_specular(mat("lc_headlight_housing", (0.003, 0.003, 0.0035), rough=0.45), 0.3),
        "light_rear": mat("lc_taillight_ring", (0.6, 0.02, 0.02), emission=(1.0, 0.03, 0.02), emit_strength=8.0),
        "light_rain": mat("lc_rain_light_led", (0.6, 0.02, 0.02), emission=(1.0, 0.02, 0.02), emit_strength=3.0),
        # the tail's rain light as it looks switched off: a dark red lens (the game lights it itself in the wet)
        "rain_lens": mat("lc_rain_light_lens", (0.10, 0.004, 0.004), rough=0.2, emission=(0.6, 0.01, 0.01), emit_strength=0.15),
        "tyre": mat("tyre_rubber", (0.016, 0.016, 0.017), rough=0.85),
        "rim": mat("rim_alloy_black", (0.012, 0.012, 0.013), metallic=0.5, rough=0.4),
        "nut": mat("hub_nut_alloy", (0.06, 0.06, 0.065), metallic=1.0, rough=0.35),
        "disc": mat("brake_disc_iron", (0.32, 0.31, 0.3), metallic=1.0, rough=0.45),
        "caliper": mat("brake_caliper_teal", (0.0, 0.105, 0.115), rough=0.35),
        "metal": mat("exhaust_titanium", (0.55, 0.5, 0.45), metallic=1.0, rough=0.3),
        # the nose badge: a polished alloy frame and bar on teal enamel (the car's own mark, no lettering)
        "badge": mat("badge_chrome_alloy", (0.78, 0.79, 0.80), metallic=1.0, rough=0.12),
        "enamel": mat("badge_enamel_teal", (0.003, 0.15, 0.175), rough=0.12),
        "interior": mat("interior_carbon_matte", (0.03, 0.03, 0.033), rough=0.75),
        "seat": mat("interior_seat_fabric", (0.05, 0.05, 0.055), rough=0.9),
        "cage": mat("interior_cage_steel", (0.17, 0.175, 0.185), metallic=0.0, rough=0.45),
        "mirror": mat("mirror_glass", (0.8, 0.8, 0.8), metallic=1.0, rough=0.02),
        "belt": mat("interior_seat_belt", (0.0, 0.105, 0.115), rough=0.8),
        "grip": mat("steer_grip_alcantara", (0.03, 0.03, 0.032), rough=0.9),
        "screen": mat("dash_lcd_screen", (0.02, 0.03, 0.04), rough=0.2, emission=(0.1, 0.35, 0.4), emit_strength=1.2),
    }


def new_obj(name, mesh):
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    return o


def apply_all(o):
    bpy.context.view_layer.objects.active = o
    for o2 in bpy.context.selected_objects:
        o2.select_set(False)
    o.select_set(True)
    for mod in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def shade_smooth(o, angle=40):
    for p in o.data.polygons:
        p.use_smooth = True
    try:
        o.data.set_sharp_from_angle(angle=math.radians(angle))
    except AttributeError:
        pass


# ---------------------------------------------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------------------------------------------
def mesh_from(name, verts, faces, material=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.validate()
    o = new_obj(name, me)
    if material is not None:
        o.data.materials.append(material)
    return o


def revolve(name, profile, segments, material, axis="X"):
    """A surface of revolution about the object's X axis: `profile` is [(x, r)] along the axle"""
    verts, faces = [], []
    n = len(profile)
    for s in range(segments):
        a = 2 * math.pi * s / segments
        ca, sa = math.cos(a), math.sin(a)
        for x, r in profile:
            verts.append((x, r * ca, r * sa))
    for s in range(segments):
        s2 = (s + 1) % segments
        for i in range(n - 1):
            faces.append((s * n + i, s * n + i + 1, s2 * n + i + 1, s2 * n + i))
    return mesh_from(name, verts, faces, material)


def box(name, center, size, material, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) + Vector(center)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = new_obj(name, me)
    o.data.materials.append(material)
    return o


def tube(name, points, radius, material, segs=10, closed=False):
    """A round tube along a polyline (roll cage, pylons)"""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for i, p in enumerate(points):
        sp.points[i].co = (*p, 1.0)
    sp.use_cyclic_u = closed
    cu.bevel_depth = radius
    cu.bevel_resolution = max(1, segs // 4)
    o = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(material)
    bpy.context.view_layer.objects.active = o
    for o2 in bpy.context.selected_objects:
        o2.select_set(False)
    o.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return bpy.context.view_layer.objects.active


def mirror_x(o):
    m = o.modifiers.new("mirror", "MIRROR")
    m.use_axis[0] = True
    m.use_clip = True
    m.merge_threshold = 0.002
    return m


def join(objs, name):
    objs = [o for o in objs if o is not None]
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
        if o.modifiers:
            bpy.context.view_layer.objects.active = o
            for mod in list(o.modifiers):
                bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.context.view_layer.objects.active = objs[0]
    for o in objs:
        o.select_set(True)
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    o.data.name = name
    return o


# ---------------------------------------------------------------------------------------------------------------
# The body shell: half-sections lofted along the car
# ---------------------------------------------------------------------------------------------------------------
# Each station: y, floor z, max half-width W at height zW, the shoulder (ws, zs: the belt line in the cabin, the
# fender crest elsewhere), the rail (wr, zr: the roof rail in the cabin, the bonnet's or deck's edge elsewhere), the
# top centre's height zt, and how round three of the section's corners are (kD the side's widest point, kE the
# shoulder, kF the rail: the length each corner's curve takes from the straight panels either side). The loft runs
# the rows through a Catmull-Rom spline along the car; each section is straight panels joined by rounded corners, so
# the belt line and the fender crests stay crisp where the corners are small.
STATIONS = [
    # y      zb    W      zW    ws     zs     wr     zr     zt     kD    kE    kF
    (-2.42, 0.11, 0.82, 0.40, 0.78, 0.600, 0.52, 0.645, 0.650, 0.10, 0.08, 0.10),
    (-2.39, 0.10, 0.95, 0.42, 0.90, 0.655, 0.56, 0.680, 0.685, 0.12, 0.10, 0.10),
    (-2.30, 0.095, 1.00, 0.45, 0.96, 0.725, 0.57, 0.720, 0.720, 0.15, 0.12, 0.10),
    (-2.10, 0.09, 1.02, 0.49, 0.985, 0.810, 0.57, 0.755, 0.750, 0.18, 0.13, 0.10),
    (-1.80, 0.09, 1.024, 0.54, 0.99, 0.885, 0.56, 0.785, 0.780, 0.20, 0.13, 0.10),
    (-1.45, 0.09, 1.024, 0.575, 0.985, 0.935, 0.55, 0.805, 0.800, 0.20, 0.13, 0.10),
    (-1.10, 0.09, 1.000, 0.585, 0.955, 0.935, 0.54, 0.825, 0.820, 0.20, 0.12, 0.10),
    (-0.85, 0.09, 0.945, 0.59, 0.895, 0.915, 0.55, 0.845, 0.845, 0.20, 0.07, 0.09),
    (-0.65, 0.09, 0.910, 0.58, 0.860, 0.885, 0.56, 0.875, 0.875, 0.20, 0.04, 0.07),
    (-0.40, 0.09, 0.900, 0.59, 0.845, 0.880, 0.60, 1.005, 1.040, 0.20, 0.03, 0.06),
    (-0.15, 0.09, 0.900, 0.60, 0.830, 0.882, 0.63, 1.135, 1.180, 0.20, 0.03, 0.06),
    (0.15, 0.09, 0.905, 0.60, 0.825, 0.886, 0.645, 1.185, 1.232, 0.20, 0.03, 0.06),
    (0.42, 0.09, 0.925, 0.60, 0.830, 0.892, 0.64, 1.185, 1.235, 0.20, 0.03, 0.06),
    (0.70, 0.09, 0.965, 0.61, 0.865, 0.905, 0.625, 1.160, 1.200, 0.20, 0.05, 0.07),
    (0.98, 0.09, 1.005, 0.62, 0.920, 0.930, 0.61, 1.100, 1.140, 0.20, 0.10, 0.09),
    (1.25, 0.09, 1.024, 0.64, 0.965, 0.958, 0.61, 1.040, 1.075, 0.20, 0.14, 0.10),
    (1.52, 0.09, 1.024, 0.645, 0.968, 0.975, 0.64, 0.990, 1.010, 0.20, 0.14, 0.10),
    (1.80, 0.10, 1.010, 0.645, 0.955, 0.972, 0.67, 0.965, 0.975, 0.20, 0.13, 0.10),
    (2.05, 0.14, 0.975, 0.635, 0.920, 0.958, 0.69, 0.950, 0.955, 0.18, 0.12, 0.10),
    (2.18, 0.20, 0.940, 0.615, 0.885, 0.938, 0.67, 0.932, 0.937, 0.15, 0.10, 0.10),
    (2.27, 0.28, 0.900, 0.590, 0.850, 0.898, 0.62, 0.892, 0.892, 0.12, 0.08, 0.10),
]


def catmull(points: np.ndarray, samples_per_seg: list[int]) -> np.ndarray:
    """A uniform Catmull-Rom curve through `points`, `samples_per_seg[i]` samples on segment i"""
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    out = []
    for i, n in enumerate(samples_per_seg):
        p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(points[-1])
    return np.array(out)


def station_params(n_out: int) -> np.ndarray:
    """The station table resampled along the car, about evenly in y"""
    tab = np.array(STATIONS)
    segs = [max(2, int(round((tab[i + 1, 0] - tab[i, 0]) / 4.69 * n_out))) for i in range(len(tab) - 1)]
    return catmull(tab, segs)


def rounded_polyline(pts, sizes, straight_n, corner_n) -> np.ndarray:
    """Points joined by straight runs with each interior corner rounded by a quadratic Bezier that starts `sizes[i]`
    before the corner and ends as far after it (clamped to just under half of either run). The sample counts are
    fixed, so every section of the loft has the same number of points."""
    P = [np.array(p, dtype=float) for p in pts]
    n = len(P)
    seg_len = [np.linalg.norm(P[i + 1] - P[i]) for i in range(n - 1)]
    ends = []  # (start, end) of each corner's curve
    for i in range(1, n - 1):
        d1 = (P[i] - P[i - 1]) / max(seg_len[i - 1], 1e-9)
        d2 = (P[i + 1] - P[i]) / max(seg_len[i], 1e-9)
        t = min(sizes[i - 1], 0.49 * seg_len[i - 1], 0.49 * seg_len[i])
        ends.append((P[i] - d1 * t, P[i] + d2 * t))
    out = []
    starts = [P[0]] + [e[1] for e in ends]
    stops = [e[0] for e in ends] + [P[-1]]
    for i in range(n - 1):
        a, b = starts[i], stops[i]
        for k in range(straight_n[i]):
            out.append(a + (b - a) * k / straight_n[i])
        if i < n - 2:
            c0, c2 = ends[i]
            c1 = P[i + 1]
            for k in range(corner_n[i]):
                u = k / corner_n[i]
                out.append((1 - u) ** 2 * c0 + 2 * (1 - u) * u * c1 + u * u * c2)
    out.append(P[-1])
    return np.array(out)


def half_section(s) -> np.ndarray:
    """One side's section from the bottom centre round to the top centre: floor, rocker tuck, the side's widest point,
    the shoulder, the rail, and a crowned top that meets the centre line level"""
    y, zb, W, zW, ws, zs, wr, zr, zt, kD, kE, kF = s
    pts = [(0.0, zb), (W - 0.13, zb), (W - 0.045, zb + 0.11), (W, zW), (ws, zs), (wr, zr), (wr * 0.45, zt), (0.0, zt)]
    sizes = [0.03, 0.05, kD, kE, kF, 1.0]
    return rounded_polyline(pts, sizes, straight_n=[3, 1, 3, 3, 4, 1, 1], corner_n=[2, 3, 6, 5, 6, 8])


def build_shell(n_stations=160):
    params = station_params(n_stations)
    rings = []
    for s in params:
        sec = half_section(s)
        # Full ring: the right half (x < 0) mirrored from the left, bottom centre to top centre and back
        left = [(x, s[0], z) for x, z in sec]
        right = [(-x, s[0], z) for x, z in sec[::-1][1:-1]]
        rings.append(left + right)
    m = len(rings[0])
    verts = [v for r in rings for v in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            j2 = (j + 1) % m
            # wound so the normals point out (nose at -y)
            faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
    # Caps: fans to each end ring's centroid (the face and tail panels cover them)
    for idx, flip in ((0, True), (len(rings) - 1, False)):
        c = np.mean(np.array(rings[idx]), axis=0)
        verts.append(tuple(c))
        ci = len(verts) - 1
        for j in range(m):
            j2 = (j + 1) % m
            f = (ci, idx * m + j, idx * m + j2)
            faces.append(f[::-1] if flip else f)
    o = mesh_from("shell", verts, faces)
    bpy.context.view_layer.objects.active = o
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o, params


# ---------------------------------------------------------------------------------------------------------------
# Wheels: tyre, rim, disc (the rig's WHEEL_xx, _RIM, _TYRE) and the calliper (on the body)
# ---------------------------------------------------------------------------------------------------------------
def tyre_profile(r, w, rim_r):
    """Half-width w/2 across; a slick: flat tread, round shoulders, sidewalls down to the rim's bead"""
    h = w / 2
    pts = []
    # inner bead -> sidewall -> shoulder -> tread -> shoulder -> sidewall -> outer bead (x along the axle)
    for a in np.linspace(0, 1, 6):
        pts.append((-h * (0.92 + 0.08 * math.sin(a * math.pi / 2)), rim_r + 0.012 + (r - 0.035 - rim_r - 0.012) * a))
    for a in np.linspace(0, math.pi / 2, 6)[1:]:
        pts.append((-h + 0.035 * (1 - math.cos(a)), r - 0.035 + 0.035 * math.sin(a)))
    for x in np.linspace(-h + 0.035, h - 0.035, 5)[1:-1]:
        pts.append((x, r))
    mirror = [(-x, rr) for x, rr in pts[::-1]]
    return pts + mirror


def build_wheel(corner, pal):
    """Tyre and rim of one corner about its own axle (the object's X, outer face towards +X), no camber yet"""
    axle = corner[1]
    r, w = TYRE_R[axle], TYRE_W[axle]
    h = w / 2
    tyre = revolve(f"{corner}_tyre", tyre_profile(r, w, RIM_R), 56, pal["tyre"])
    shade_smooth(tyre, 60)
    barrel = revolve("rim_barrel", [(-h + 0.01, RIM_R), (-h + 0.02, RIM_R + 0.014), (h - 0.02, RIM_R + 0.014), (h - 0.008, RIM_R + 0.004),
                                    (h - 0.012, RIM_R - 0.012), (-h + 0.012, RIM_R - 0.012), (-h + 0.01, RIM_R)], 64, pal["rim"])
    parts = [barrel]
    face_x = h - 0.035
    # Six broad spokes, a deep dish towards the hub: concept 03's near-solid black wheels
    for k in range(6):
        a0 = 2 * math.pi * k / 6
        verts, faces = [], []
        prof = [(0.075, 0.034), (RIM_R - 0.012, 0.058)]  # (radius, half-width) at hub and rim
        for (rr, hw), xx in zip(prof, (face_x + 0.012, face_x - 0.02)):
            for sgn in (-1, 1):
                for dx in (0.0, -0.028):
                    ca, sa = math.cos(a0), math.sin(a0)
                    yy, zz = rr * ca - sgn * hw * sa, rr * sa + sgn * hw * ca
                    verts.append((xx + dx, yy, zz))
        # verts: hub(-,front) hub(-,back) hub(+,front) hub(+,back) rim(...) x4
        faces = [(0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5)]
        sp = mesh_from("spoke", verts, faces, pal["rim"])
        bm = bmesh.new()
        bm.from_mesh(sp.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(sp.data)
        bm.free()
        parts.append(sp)
    hub = revolve("hub", [(face_x - 0.07, 0.0), (face_x - 0.07, 0.085), (face_x + 0.006, 0.085), (face_x + 0.016, 0.07), (face_x + 0.016, 0.0)], 36, pal["rim"])
    nut = revolve("nut", [(face_x + 0.016, 0.0), (face_x + 0.016, 0.046), (face_x + 0.04, 0.042), (face_x + 0.052, 0.026), (face_x + 0.054, 0.0)], 12, pal["nut"])
    disc = revolve("disc", [(-0.075, 0.13), (-0.075, 0.19), (-0.043, 0.19), (-0.043, 0.13)], 48, pal["disc"])
    parts += [hub, nut, disc]
    rim = join(parts, f"{corner}_rim")
    shade_smooth(rim, 35)
    return tyre, rim


def corner_frame(corner):
    side = 1.0 if corner[0] == "L" else -1.0
    axle = corner[1]
    track = TRACK_F if axle == "F" else TRACK_R
    y = FRONT_AXLE_Y if axle == "F" else REAR_AXLE_Y
    return side, axle, Vector((side * track / 2, y, TYRE_R[axle]))


def place_wheels(pal, car=None):
    """WHEEL_xx hub nodes (translation only, like the other ported cars), each with _RIM and _TYRE about the wheel's
    centre: camber baked in (the runtime re-bases the spin axis on the tyre), the right side mirrored. The callipers
    hang on HUB_xx nodes, which steer and ride with the wheel without spinning."""
    out = {}
    for corner in ("LF", "RF", "LR", "RR"):
        side, axle, centre = corner_frame(corner)
        hub = bpy.data.objects.new(f"WHEEL_{corner}", None)
        bpy.context.scene.collection.objects.link(hub)
        hub.empty_display_size = 0.2
        hub.location = centre
        if car is not None:
            hub.parent = car
        tyre, rim = build_wheel(corner, pal)
        # camber: the top leans in (towards -x on the left before mirroring); a turn about the car's y axis
        cam = Matrix.Rotation(math.radians(CAMBER_DEG[axle]), 4, "Y")
        for o, suffix in ((tyre, "TYRE"), (rim, "RIM")):
            o.data.transform(cam)
            if side < 0:
                o.data.transform(Matrix.Scale(-1, 4, (1, 0, 0)))
                o.data.flip_normals()
            o.name = o.data.name = f"WHEEL_{corner}_{suffix}"
            o.parent = hub
            o.location = (0, 0, 0)
        # Calliper: on the disc's trailing upper quarter
        hub_node = bpy.data.objects.new(f"HUB_{corner}", None)
        bpy.context.scene.collection.objects.link(hub_node)
        hub_node.location = centre
        if car is not None:
            hub_node.parent = car
        ang = math.radians(60 if axle == "F" else 120)  # behind the axle, up
        cal = box(f"HUB_{corner}_caliper", (0, 0, 0), (0.06, 0.15, 0.085), pal["caliper"], bevel=0.015)
        cal.data.transform(Matrix.Rotation(ang + math.pi / 2, 4, "X"))
        cal.data.transform(Matrix.Translation((side * -0.065, math.cos(ang) * 0.16, math.sin(ang) * 0.16)))
        cal.parent = hub_node
        cal.location = (0, 0, 0)
        out[corner] = (hub, centre, cal)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Studio renders for checking against the concept
# ---------------------------------------------------------------------------------------------------------------
VIEWS = {
    # front34 and rear34 match concept 03's two views (03-front.png, 03-rear.png)
    "front34": ((4.3, -5.6, 1.45), (0, -0.25, 0.5), 38),
    "rear34": ((-4.4, 5.3, 1.75), (0, 0.35, 0.5), 38),
    "rearL34": ((4.6, 5.0, 1.55), (0, 0.2, 0.5), 38),
    "side": ((-8.5, 0.0, 0.75), (0, -0.07, 0.6), 34),
    "front": ((0.0, -8.0, 0.75), (0, 0, 0.55), 26),
    "rear": ((0.0, 8.0, 0.85), (0, 0, 0.55), 26),
    "top": ((0.0, 0.0, 9.0), (0, -0.0001, 0), 34),
    # the cockpit camera's eye (car_extras: 0.36 m behind and 0.20 m above the steering wheel's centre)
    "cockpit": ((0.362, 0.39, 0.965), (0.362, -2.0, 0.85), 16),
    "wheel": ((2.2, -2.6, 0.55), (0.88, -1.35, 0.34), 50),
}


def studio(samples=32):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.device = "CPU"
    try:
        sc.cycles.use_denoising = True
    except AttributeError:
        pass
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    world = bpy.data.worlds.new("studio")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.16, 0.165, 0.175, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    floor = box("floor_render", (0, 0, -0.005), (40, 40, 0.01), mat("render_floor", (0.30, 0.305, 0.315), rough=0.45))
    # Soft boxes: a long one overhead (the highlight down the bonnet and roof), strips either side, a rim from behind
    for name, loc, energy, size in (("top", (0, 0, 5.5), 1000, (7.0, 2.2)), ("left", (5.5, -1.0, 2.2), 420, (6.0, 1.2)),
                                    ("right", (-5.5, 0.5, 2.4), 330, (6.0, 1.2)), ("rim", (0, 7, 3), 300, (4.0, 2.0)),
                                    ("front", (0, -7, 2.5), 250, (4.0, 2.0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = size
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.location = loc
        direction = Vector((0, 0, 0.5)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y" if name != "top" else "X").to_euler()
    return floor


def render_views(out_dir, views=None, samples=32):
    os.makedirs(out_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.cycles.samples = samples
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    for name, (loc, target, lens) in VIEWS.items():
        if views and name not in views:
            continue
        cam.location = loc
        d = Vector(target) - Vector(loc)
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        cam_data.lens = lens
        if name == "top":
            cam.rotation_euler = (0, 0, math.pi / 2)
        sc.render.filepath = os.path.join(out_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam)


def render_turntable(out_dir, frames=48, samples=24, radius=7.4, height=1.7, lens=40):
    """Frames round the car, starting at the front-left three-quarter view (concept 03's angle)"""
    os.makedirs(out_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.cycles.samples = samples
    cam_data = bpy.data.cameras.new("turntable")
    cam = bpy.data.objects.new("turntable", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam_data.lens = lens
    a0 = math.atan2(-5.6, 4.3)
    for k in range(frames):
        a = a0 + 2 * math.pi * k / frames
        cam.location = (radius * math.cos(a), radius * math.sin(a), height)
        d = Vector((0, 0, 0.5)) - cam.location
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(out_dir, f"{k:04d}.png")
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam)


def cut_arches(shell, pal):
    """Wheel openings: a drum taken out of each side at each axle; its walls stay as the black wheel-well liner"""
    for axle, y in (("F", FRONT_AXLE_Y), ("R", REAR_AXLE_Y)):
        r = TYRE_R[axle] + (0.022 if axle == "F" else 0.020)
        zc = TYRE_R[axle] + 0.004
        track = TRACK_F if axle == "F" else TRACK_R
        inner = track / 2 - TYRE_W[axle] / 2 - (0.13 if axle == "F" else 0.06)
        for side in (1, -1):
            depth = 1.6 - inner
            bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=depth, location=(side * (inner + depth / 2), y, zc), rotation=(0, math.pi / 2, 0))
            cutter = bpy.context.view_layer.objects.active
            cutter.data.materials.append(pal["black"])
            mod = shell.modifiers.new("arch", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = cutter
            mod.solver = "EXACT"
            try:
                mod.material_mode = "TRANSFER"
            except (AttributeError, TypeError):
                pass
            bpy.context.view_layer.objects.active = shell
            bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(cutter)


# ---------------------------------------------------------------------------------------------------------------
# Paint and glass zones: the shell is cut along each zone's outline (a prism through the surface, projected from
# the side, the top, the front or the back), and the faces inside take the zone's material
# ---------------------------------------------------------------------------------------------------------------
def closed_curve(points, per_seg=8) -> np.ndarray:
    """A closed uniform Catmull-Rom loop through 2D `points`"""
    p = np.array(points, dtype=float)
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        for k in range(per_seg):
            t = k / per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def rounded_poly(points, r=0.02, n=4) -> np.ndarray:
    """A closed polygon with each corner rounded (a quadratic Bezier `r` either side of it): crisp outlines for vents"""
    p = [np.array(q, dtype=float) for q in points]
    k = len(p)
    out = []
    for i in range(k):
        a, b, c = p[i - 1], p[i], p[(i + 1) % k]
        d1, d2 = b - a, c - b
        t = min(r, 0.45 * np.linalg.norm(d1), 0.45 * np.linalg.norm(d2))
        s0 = b - d1 / np.linalg.norm(d1) * t
        s1 = b + d2 / np.linalg.norm(d2) * t
        for j in range(n + 1):
            u = j / n
            out.append((1 - u) ** 2 * s0 + 2 * (1 - u) * u * b + u * u * s1)
    return np.array(out)


# axis: the projection direction's component; (u, v) are the polygon's coordinates in that view
VIEW_AXES = {"x": (1, 2), "z": (0, 1), "y": (0, 2)}


def to3d(axis, u, v, w):
    if axis == "x":
        return (w, u, v)
    if axis == "z":
        return (u, v, w)
    return (u, w, v)


def zone_cutter(poly, axis, lo, hi, name="zone_cutter"):
    """The side walls of a prism: the outline `poly` (in the view's (u, v)) swept along `axis` from lo to hi"""
    n = len(poly)
    verts = [to3d(axis, u, v, lo) for u, v in poly] + [to3d(axis, u, v, hi) for u, v in poly]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return mesh_from(name, verts, faces)


def point_in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of many points against one polygon (both 2D arrays)"""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def knife(shell, cutters):
    """Cut the shell's faces along where the cutters cross it; the cutters are removed after"""
    marker = mat("zz_knife_marker", (1, 0, 1))
    for c in cutters:
        c.data.materials.clear()
        c.data.materials.append(marker)
    if marker.name not in [m.name for m in shell.data.materials if m]:
        shell.data.materials.append(marker)
    mi = [m.name if m else "" for m in shell.data.materials].index(marker.name)
    for c in cutters:
        for p in c.data.polygons:
            p.material_index = 0
    obj = join([shell] + list(cutters), shell.name)
    mi = [m.name if m else "" for m in obj.data.materials].index(marker.name)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    for f in bm.faces:
        f.select_set(f.material_index == mi)
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.mesh.intersect(mode="SELECT_UNSELECT", separate_mode="NONE", solver="EXACT")
    bm = bmesh.from_edit_mesh(obj.data)
    dead = [f for f in bm.faces if f.material_index == mi]
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def paint_zone(obj, material, poly, axis, lo, hi, normal_min=0.0, over=None):
    """Faces whose centre falls inside `poly` in the view along `axis`, between lo and hi along it, facing out of that
    side (normal component along the axis' sign at least normal_min), take `material`; only faces now in one of the
    materials `over` (default: the primary paint) change"""
    names = [m.name if m else "" for m in obj.data.materials]
    if material.name not in names:
        obj.data.materials.append(material)
        names.append(material.name)
    idx = names.index(material.name)
    me = obj.data
    n = len(me.polygons)
    cen = np.zeros(n * 3)
    nor = np.zeros(n * 3)
    me.polygons.foreach_get("center", cen)
    me.polygons.foreach_get("normal", nor)
    cen = cen.reshape(-1, 3)
    nor = nor.reshape(-1, 3)
    a = "xyz".index(axis)
    iu, iv = VIEW_AXES[axis]
    sel = point_in_poly(cen[:, [iu, iv]], np.asarray(poly)) & (cen[:, a] >= min(lo, hi)) & (cen[:, a] <= max(lo, hi))
    sign = 1.0 if hi >= lo else -1.0
    sel &= nor[:, a] * sign >= normal_min
    mats = np.zeros(n, dtype=np.int32)
    me.polygons.foreach_get("material_index", mats)
    over = over or [MATS["body_paint_primary"]]
    allowed = [names.index(m.name) for m in over if m.name in names]
    sel &= np.isin(mats, allowed)
    mats[sel] = idx
    me.polygons.foreach_set("material_index", mats)
    me.update()
    return int(sel.sum())


def zones(shell, specs):
    """specs: [(material, poly, axis, lo, hi, normal_min)], each mirrored to the other side when `axis` is x and the
    outline is a side's; cuts every outline first, then paints in order (a later zone paints over an earlier one)"""
    cutters = []
    for sp in specs:
        _, poly, axis, lo, hi = sp[:5]
        cutters.append(zone_cutter(poly, axis, lo, hi))
    shell = knife(shell, cutters)
    for sp in specs:
        paint_zone(shell, *sp)
    return shell


def mirror_poly_x(spec):
    material, poly, axis, lo, hi = spec[:5]
    return (material, poly, axis, -lo, -hi) + tuple(spec[5:])


def mirror_poly_u(spec):
    """The same zone on the other side when the view's u is x (front, back and top views)"""
    material, poly, axis, lo, hi = spec[:5]
    return (material, np.array([(-u, v) for u, v in poly])[::-1], axis, lo, hi) + tuple(spec[5:])


def greenhouse_specs(pal):
    """Glass and its black surrounds: windscreen and rear window from above, door and quarter glass from the side"""
    side_frame = closed_curve([(-0.58, 0.882), (-0.38, 1.006), (-0.17, 1.125), (0.10, 1.172), (0.44, 1.172), (0.78, 1.132),
                               (1.04, 1.075), (1.10, 0.985), (0.96, 0.925), (0.30, 0.889), (-0.25, 0.881)], 8)
    door = closed_curve([(-0.505, 0.905), (-0.34, 0.993), (-0.16, 1.10), (0.10, 1.147), (0.40, 1.147), (0.555, 1.10),
                         (0.595, 0.93), (0.40, 0.91), (0.0, 0.903)], 8)
    quarter = closed_curve([(0.665, 0.932), (0.67, 1.09), (0.82, 1.105), (0.99, 1.06), (1.035, 0.99), (0.93, 0.945)], 8)
    ws_frame = closed_curve([(-0.555, -0.78), (0.555, -0.78), (0.625, -0.42), (0.655, -0.12), (0.0, -0.06), (-0.655, -0.12), (-0.625, -0.42)], 8)
    ws = closed_curve([(-0.49, -0.715), (0.49, -0.715), (0.56, -0.42), (0.585, -0.165), (0.0, -0.115), (-0.585, -0.165), (-0.56, -0.42)], 8)
    rw_frame = closed_curve([(-0.48, 0.60), (0.48, 0.60), (0.45, 1.0), (0.37, 1.30), (0.0, 1.35), (-0.37, 1.30), (-0.45, 1.0)], 8)
    rw = closed_curve([(-0.43, 0.665), (0.43, 0.665), (0.405, 1.0), (0.33, 1.26), (0.0, 1.305), (-0.33, 1.26), (-0.405, 1.0)], 8)
    specs = []
    on_frame = [pal["paint"], pal["black"]]
    for frame, glass in ((side_frame, None), (door, 1), (quarter, 1)):
        sp = (pal["black"], frame, "x", 0.58, 1.3, 0.15) if glass is None else (pal["glass"], frame, "x", 0.58, 1.3, 0.15, on_frame)
        specs += [sp, mirror_poly_x(sp)]
    specs += [
        (pal["black"], ws_frame, "z", 0.7, 1.4, 0.25),
        (pal["glass"], ws, "z", 0.7, 1.4, 0.25, on_frame),
        (pal["black"], rw_frame, "z", 0.85, 1.4, 0.25),
        (pal["glass"], rw, "z", 0.85, 1.4, 0.25, on_frame),
    ]
    return specs


# ---------------------------------------------------------------------------------------------------------------
# Solids, recesses and surface probes
# ---------------------------------------------------------------------------------------------------------------
def prism_solid(poly, axis, lo, hi, material, name="prism"):
    """A closed prism: the outline `poly` (view coordinates) swept along `axis` from lo to hi, capped"""
    n = len(poly)
    verts = [to3d(axis, u, v, lo) for u, v in poly] + [to3d(axis, u, v, hi) for u, v in poly]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(range(n, 2 * n)))
    o = mesh_from(name, verts, faces, material)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


def boolean(target, cutter, op="DIFFERENCE", keep_cutter=False):
    mod = target.modifiers.new("bool", "BOOLEAN")
    mod.operation = op
    mod.object = cutter
    mod.solver = "EXACT"
    try:
        mod.material_mode = "TRANSFER"
    except (AttributeError, TypeError):
        pass
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    if not keep_cutter:
        bpy.data.objects.remove(cutter)
    return target


def recess(shell, poly, axis, lo, hi, wall_material):
    """Sink an opening into the shell: the prism's walls and floor inside the body take `wall_material`"""
    return boolean(shell, prism_solid(poly, axis, lo, hi, wall_material, "recess_cutter"))


class Probe:
    """Ray casts onto a mesh (the shell as it stands when made)"""

    def __init__(self, obj):
        dg = bpy.context.evaluated_depsgraph_get()
        self.bvh = BVHTree.FromObject(obj, dg)

    def hit(self, origin, direction, dist=10.0):
        loc, nor, _i, _d = self.bvh.ray_cast(Vector(origin), Vector(direction).normalized(), dist)
        return (np.array(loc), np.array(nor)) if loc is not None else (None, None)

    def surface(self, axis, u, v, from_hi=True, start=4.0):
        """The first surface met looking along -axis (from_hi) or +axis, at view coordinates (u, v)"""
        sgn = 1.0 if from_hi else -1.0
        o = to3d(axis, u, v, sgn * start)
        d = to3d(axis, 0.0, 0.0, -sgn) if axis != "y" else (0.0, -sgn, 0.0)
        if axis == "x":
            d = (-sgn, 0.0, 0.0)
        elif axis == "z":
            d = (0.0, 0.0, -sgn)
        return self.hit(o, d, 2 * start)


def superellipse(cx, cv, a, b, p=3.6, n=96, smile=0.0):
    """A rounded lozenge in view coordinates: |u/a|^p + |v/b|^p = 1, its lower edge lifted towards the ends by `smile`"""
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        u = a * math.copysign(abs(c) ** (2 / p), c)
        v = b * math.copysign(abs(s) ** (2 / p), s)
        if v < 0:
            v += smile * (u / a) ** 2 * (-v / b)
        pts.append((cx + u, cv + v))
    return np.array(pts)


def offset_poly(poly, d):
    """Grow (d > 0) or shrink a closed outline by moving each point along its averaged normal"""
    p = np.asarray(poly, dtype=float)
    n = len(p)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    out = []
    for i in range(n):
        t = p[(i + 1) % n] - p[(i - 1) % n]
        nrm = np.array([t[1], -t[0]]) / max(np.linalg.norm(t), 1e-9)
        if area < 0:
            nrm = -nrm
        out.append(p[i] + nrm * d)
    return np.array(out)


def flat_panel(poly, axis, w, material, name, uv_scale=None):
    """A flat ngon in a view plane at depth w along axis (triangulated), with planar UVs if uv_scale is given"""
    verts = [to3d(axis, u, v, w) for u, v in poly]
    o = mesh_from(name, verts, [tuple(range(len(poly)))], material)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    if uv_scale:
        uvl = bm.loops.layers.uv.new("UVMap")
        iu, iv = VIEW_AXES[axis]
        for f in bm.faces:
            for lp in f.loops:
                lp[uvl].uv = (lp.vert.co[iu] / uv_scale, lp.vert.co[iv] / uv_scale)
    bm.to_mesh(o.data)
    bm.free()
    return o


def polyline_tube(points, radius, material, name, closed=True, segs=8):
    return tube(name, [tuple(p) for p in points], radius, material, segs=segs, closed=closed)


def mesh_texture(name="grille_mesh", size=128, cells=4):
    """A diamond wire-mesh tile, as an image packed into the file (the GLB carries it)"""
    if name in bpy.data.images:
        return bpy.data.images[name]
    t = size / cells
    j, i = np.mgrid[0:size, 0:size].astype(float)
    a = np.mod(i + j, t) / t
    b = np.mod(i - j, t) / t
    da = np.minimum(a, 1 - a)
    db = np.minimum(b, 1 - b)
    wire = np.clip(1.0 - np.minimum(da, db) / 0.10, 0, 1)
    shade = 0.012 + 0.11 * wire ** 0.7 * (0.75 + 0.25 * np.sin((i + j) / t * math.pi))
    img = bpy.data.images.new(name, size, size, alpha=False)
    px = np.ones((size, size, 4))
    px[..., 0] = shade
    px[..., 1] = shade
    px[..., 2] = shade * 1.04
    img.pixels.foreach_set(px.astype(np.float32).ravel())
    img.pack()
    return img


def textured_mat(name, image, rough=0.6, metallic=0.3):
    if name in MATS:
        return MATS[name]
    m = mat(name, (0.05, 0.05, 0.05), metallic=metallic, rough=rough)
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def naca(code="6412", n=24):
    """A NACA 4-digit section, chord 1 from the leading edge, as a closed loop (upper surface back, lower forward)"""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    xs = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(xs) - 0.1260 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1036 * xs ** 4)
    yc = np.where(xs < p, m / p ** 2 * (2 * p * xs - xs ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xs - xs ** 2))
    dyc = np.where(xs < p, 2 * m / p ** 2 * (p - xs), 2 * m / (1 - p) ** 2 * (p - xs))
    th = np.arctan(dyc)
    xu, yu = xs - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = xs + yt * np.sin(th), yc - yt * np.cos(th)
    upper = list(zip(xu[::-1], yu[::-1]))
    lower = list(zip(xl[1:-1], yl[1:-1]))
    return np.array(upper + lower)


def loft_x(profile_at, xs, material, name, cap=True):
    """A surface swept across the car: profile_at(x) gives a closed loop of (y, z) points, same count each x"""
    rings = [[(x, y, z) for y, z in profile_at(x)] for x in xs]
    m = len(rings[0])
    verts = [v for r in rings for v in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
    if cap:
        faces.append(tuple(range(m - 1, -1, -1)))
        last = (len(rings) - 1) * m
        faces.append(tuple(range(last, last + m)))
    o = mesh_from(name, verts, faces, material)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


def extrude_x(poly_yz, x0, x1, material, name):
    """A plate: a side-view outline (y, z) given thickness from x0 to x1"""
    return prism_solid([(y, z) for y, z in poly_yz], "x", x0, x1, material, name)


# ---------------------------------------------------------------------------------------------------------------
# Concept 03's face and tail: a full-width mesh lozenge inside a ring of light
# ---------------------------------------------------------------------------------------------------------------
FRONT_LOZENGE = dict(cx=0.0, cv=0.432, a=0.70, b=0.172, p=3.2, smile=0.045)
TAIL_LOZENGE = dict(cx=0.0, cv=0.64, a=0.72, b=0.17, p=3.3, smile=0.02)
FRONT_INTAKE = [(0.43, 0.125), (0.70, 0.12), (0.86, 0.13), (0.905, 0.20), (0.84, 0.255), (0.66, 0.245), (0.50, 0.215)]


def build_front(shell, pal, probe, parts):
    """Grille recess, its LED ring and mesh, the corner intakes, and the headlamp units behind the mesh"""
    out = superellipse(n=120, **FRONT_LOZENGE)
    ring = []
    for u, v in out:
        loc, _n = probe.surface("y", u, v, from_hi=False)
        ring.append((u, (loc[1] if loc is not None else NOSE_Y) - 0.001, v))
    shell = recess(shell, out, "y", NOSE_Y - 0.3, NOSE_Y + 0.085, pal["black"])
    parts.append(polyline_tube(ring, 0.0085, pal["light_front"], "drl_ring"))
    grille = textured_mat("grille_mesh_insert", mesh_texture())
    parts.append(flat_panel(offset_poly(out, -0.002), "y", NOSE_Y + 0.078, grille, "grille_front", uv_scale=0.06))
    for side in (1, -1):
        poly = [(side * u, v) for u, v in FRONT_INTAKE]
        if side < 0:
            poly = poly[::-1]
        poly = closed_curve(poly, 6)
        shell = recess(shell, poly, "y", NOSE_Y - 0.3, NOSE_Y + 0.11, pal["black"])
        parts.append(flat_panel(offset_poly(poly, -0.002), "y", NOSE_Y + 0.10, grille, f"intake_mesh_{side}", uv_scale=0.06))
    return shell


def build_tail(shell, pal, probe, parts):
    """Tail lozenge: recess, red LED ring, mesh; the rain light under it (Art. 503.3.c)"""
    out = superellipse(n=120, **TAIL_LOZENGE)
    ring = []
    for u, v in out:
        loc, _n = probe.surface("y", u, v, from_hi=True)
        ring.append((u, (loc[1] if loc is not None else TAIL_Y) + 0.001, v))
    shell = recess(shell, out, "y", TAIL_Y - 0.075, TAIL_Y + 0.3, pal["black"])
    parts.append(polyline_tube(ring, 0.0085, pal["light_rear"], "tail_ring"))
    grille = textured_mat("grille_mesh_insert", mesh_texture())
    parts.append(flat_panel(offset_poly(out, -0.002), "y", TAIL_Y - 0.068, grille, "grille_tail", uv_scale=0.06))
    # Rain light: on the centre line, 0.40 m up, 0.92 m behind the rear axle
    loc, _n = probe.surface("y", 0.0, 0.40, from_hi=True)
    yr = (loc[1] if loc is not None else TAIL_Y) + 0.004
    parts.append(box("rain_light", (0.0, yr, 0.40), (0.07, 0.012, 0.035), pal["light_rain"], bevel=0.004))
    return shell


def build_splitter(pal, parts):
    """Carbon splitter with end fences and strakes, and a pair of dive planes on each nose corner"""
    plan = closed_curve([(-0.86, -2.455), (0.86, -2.455), (0.985, -2.38), (0.995, -2.20), (0.985, -1.98), (0.0, -1.98),
                         (-0.985, -1.98), (-0.995, -2.20), (-0.985, -2.38)], 6)
    parts.append(prism_solid(plan, "z", 0.045, 0.066, pal["carbon"], "splitter"))
    for x in (-0.66, -0.33, 0.0, 0.33, 0.66):
        parts.append(extrude_x([(-2.44, 0.066), (-2.30, 0.066), (-2.30, 0.11), (-2.40, 0.11)], x - 0.004, x + 0.004, pal["carbon"], "strake"))
    for side in (1, -1):
        x0, x1 = (0.975, 0.99) if side > 0 else (-0.99, -0.975)
        parts.append(extrude_x([(-2.445, 0.066), (-2.22, 0.066), (-2.22, 0.14), (-2.38, 0.14)], x0, x1, pal["carbon"], "fence"))
        # Dive planes from the bumper's corners, their tips inside the car's 2.05 m width
        for k, (zc, chord, span) in enumerate(((0.235, 0.22, 0.13), (0.34, 0.16, 0.10))):
            blade = box("canard", (0, 0, 0), (span, chord, 0.006), pal["carbon"], bevel=0.002)
            blade.location = (side * (0.996 - span / 2), -2.27 + 0.03 * k, zc)
            blade.rotation_euler = (math.radians(-14), side * math.radians(-8), side * math.radians(-12))
            parts.append(blade)


def build_skirts(pal, parts):
    """Carbon sills between the arches"""
    sec = [(0.79, 0.065), (0.975, 0.065), (0.99, 0.085), (0.982, 0.15), (0.90, 0.18), (0.80, 0.19)]
    for side in (1, -1):
        poly = [(side * x, z) for x, z in sec]
        if side < 0:
            poly = poly[::-1]
        parts.append(prism_solid(poly, "y", -0.955, 0.955, pal["carbon"], "skirt"))


def build_diffuser(pal, parts):
    """The rear diffuser: a ramp from the floor to the tail, six strakes under it, carbon side walls"""
    ys = np.linspace(1.50, 2.38, 14)
    ramp = lambda y: 0.085 + 0.25 * max(0.0, (y - 1.50) / 0.88) ** 1.6
    def prof(x):
        top = [(y, ramp(y) + 0.012) for y in ys]
        bot = [(y, ramp(y)) for y in ys[::-1]]
        return top + bot
    parts.append(loft_x(prof, np.linspace(-0.80, 0.80, 2), pal["carbon"], "diffuser_ramp"))
    for x in (-0.62, -0.37, -0.12, 0.12, 0.37, 0.62, -0.80, 0.80):
        outline = [(1.70, ramp(1.70)), (2.38, ramp(2.38) + 0.01), (2.38, 0.11), (2.0, 0.08)]
        th = 0.006 if abs(x) < 0.79 else 0.012
        parts.append(extrude_x(outline, x - th, x + th, pal["carbon"], "diffuser_strake"))


def build_wing(pal, parts):
    """A single-element wing with a gurney (Art. 257A allows one element), carbon end plates, on two swan necks"""
    chord, le_y, le_z, aoa = 0.31, 2.02, 1.10, math.radians(9.0)
    foil = naca("6412", 22)

    def section(x):
        pts = []
        for u, v in foil:
            v = -v  # inverted: the camber makes downforce
            pts.append((le_y + chord * (u * math.cos(aoa) - v * math.sin(aoa)), le_z + chord * (u * math.sin(aoa) + v * math.cos(aoa))))
        return pts
    parts.append(loft_x(section, np.linspace(-0.925, 0.925, 3), pal["carbon"], "wing_main"))
    te_y = le_y + chord * math.cos(aoa)
    te_z = le_z + chord * math.sin(aoa)
    parts.append(box("gurney", (0.0, te_y - 0.003, te_z + 0.012), (1.85, 0.004, 0.024), pal["carbon"]))
    for side in (1, -1):
        plate = closed_curve([(1.98, 1.045), (2.38, 1.035), (2.40, 1.165), (2.30, 1.195), (2.02, 1.17)], 6)
        x0 = side * 0.925
        parts.append(extrude_x(plate, min(x0, x0 + side * 0.008), max(x0, x0 + side * 0.008), pal["carbon"], "endplate"))
        # Swan neck: up from the deck, over and down onto the wing's top surface
        neck = closed_curve([(1.62, 0.93), (1.80, 0.93), (1.87, 1.04), (1.98, 1.175), (2.10, 1.20), (2.17, 1.165),
                             (2.10, 1.17), (1.99, 1.15), (1.85, 1.08), (1.70, 0.99)], 8)
        xn = side * 0.34
        parts.append(extrude_x(neck, xn - 0.009, xn + 0.009, pal["carbon"], "swan_neck"))


# ---------------------------------------------------------------------------------------------------------------
# Vents, mirrors, exhausts, filler
# ---------------------------------------------------------------------------------------------------------------
BONNET_VENTS = [  # top view (x, y): the left side's; mirrored
    [(0.07, -1.36), (0.30, -1.42), (0.50, -1.08), (0.16, -0.95)],
    [(0.36, -2.16), (0.60, -2.16), (0.60, -1.98), (0.38, -1.93)],
]
FENDER_OUTLET = [(-0.93, 0.25), (-0.78, 0.25), (-0.64, 0.62), (-0.80, 0.68)]  # side view (y, z), behind the front wheel
SILL_VENT = [(0.66, 0.20), (0.925, 0.20), (0.93, 0.47), (0.80, 0.43)]  # ahead of the rear wheel: the exhausts' exits


def louvres(poly_uv, axis, top, depth, n, material, along="v", tilt=35.0, name="louvre"):
    """Slats across an opening: n thin blades spanning the opening's other axis, tilted, sunk `depth` below `top`"""
    p = np.asarray(poly_uv)
    umin, umax = p[:, 0].min(), p[:, 0].max()
    vmin, vmax = p[:, 1].min(), p[:, 1].max()
    out = []
    for k in range(n):
        f = (k + 0.5) / n
        if along == "v":
            v = vmin + (vmax - vmin) * f
            span = (umax - umin) * 0.96
            c = ((umin + umax) / 2, v)
            size = (span, (vmax - vmin) / n * 0.95, 0.004)
        else:
            u = umin + (umax - umin) * f
            span = (vmax - vmin) * 0.96
            c = (u, (vmin + vmax) / 2)
            size = ((umax - umin) / n * 0.95, span, 0.004)
        w = top - depth / 2
        loc = to3d(axis, c[0], c[1], w)
        if axis == "z":
            sz = (size[0], size[1], size[2])
            rot = (math.radians(tilt), 0, 0) if along == "v" else (0, math.radians(tilt), 0)
        else:  # x: a blade in the (y, z) plane
            sz = (size[2], size[0], size[1])
            rot = (0, 0, math.radians(tilt)) if along == "u" else (math.radians(tilt), 0, 0)
        b = box(name, (0, 0, 0), sz, material)
        b.location = loc
        b.rotation_euler = rot
        out.append(b)
    return out


def build_vents(shell, pal, probe, parts):
    for poly in BONNET_VENTS:
        for side in (1, -1):
            pp = [(side * x, y) for x, y in poly]
            if side < 0:
                pp = pp[::-1]
            pp = rounded_poly(pp, 0.025)
            zs = [probe.surface("z", u, v)[0] for u, v in pp]
            zmin = min(z[2] for z in zs if z is not None)
            shell = recess(shell, pp, "z", zmin - 0.035, 2.0, pal["grille"])
            n = max(4, int((np.ptp(pp[:, 1])) / 0.035))
            parts += louvres(pp, "z", zmin - 0.004, 0.02, n, pal["black"], along="v", tilt=-30)
    for side in (1, -1):
        for poly, depth, tag in ((FENDER_OUTLET, 0.055, "outlet"), (SILL_VENT, 0.045, "sill")):
            pp = rounded_poly(poly, 0.03)
            xs = [probe.surface("x", u, v, from_hi=side > 0)[0] for u, v in pp]
            xin = min(abs(x[0]) for x in xs if x is not None) - depth
            shell = recess(shell, pp, "x", side * xin, side * 2.0, pal["grille"])
            q = np.asarray(poly)
            ymin, ymax, zmin, zmax = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
            if tag == "outlet":
                # vertical fins, raked back with the opening
                for k in range(5):
                    f = (k + 0.5) / 5
                    yb = ymin + (ymax - ymin - 0.10) * f
                    fin = box("outlet_fin", (0, 0, 0), (depth * 0.9, 0.006, (zmax - zmin) * 0.92), pal["black"])
                    fin.location = (side * (xin + depth * 0.45), yb + 0.05, (zmin + zmax) / 2)
                    fin.rotation_euler = (math.radians(-14), 0, side * math.radians(-30))
                    parts.append(fin)
            else:
                for k in range(4):
                    f = (k + 0.5) / 4
                    slat = box("sill_slat", (0, 0, 0), (depth * 0.9, (ymax - ymin) * 0.9, 0.006), pal["black"])
                    slat.location = (side * (xin + depth * 0.45), (ymin + ymax) / 2 + 0.01, zmin + (zmax - zmin - 0.04) * f)
                    slat.rotation_euler = (0, side * math.radians(25), 0)
                    parts.append(slat)
    return shell


def build_exhausts(pal, parts):
    """Two side exits a side through the sill vent, ahead of the rear wheels (Art. 314)"""
    for side in (1, -1):
        for y in (0.79, 0.87):
            pipe = revolve("exhaust", [(0.0, 0.0), (0.0, 0.034), (0.16, 0.034), (0.165, 0.038), (0.17, 0.034), (0.17, 0.028), (0.0, 0.028)], 24, pal["metal"])
            pipe.location = (side * 0.80, y, 0.265)
            pipe.rotation_euler = (0, 0, 0 if side > 0 else math.pi)
            parts.append(pipe)


def build_mirrors(pal, parts):
    for side in (1, -1):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
        for v in bm.verts:
            x, y, z = v.co
            # a pod: flat back, rounded front, wider at the outer end
            y = y * 0.055 if y < 0 else y * 0.02
            v.co = Vector((x * 0.105 * (1.0 + 0.12 * side * x), y, z * 0.045))
        me = bpy.data.meshes.new("mirror")
        bm.to_mesh(me)
        bm.free()
        pod = new_obj("mirror_pod", me)
        pod.data.materials.append(pal["accent"])
        pod.location = (side * 0.955, -0.43, 0.945)
        pod.rotation_euler = (0, side * math.radians(-6), side * math.radians(-6))
        parts.append(pod)
        glass = flat_panel(closed_curve([(-0.095, -0.035), (0.095, -0.035), (0.098, 0.035), (-0.098, 0.035)], 6), "y", 0.0, pal["mirror"], "mirror_glass")
        glass.location = (side * 0.955, -0.43 + 0.021, 0.945)
        glass.rotation_euler = pod.rotation_euler
        parts.append(glass)
        parts.append(tube("mirror_stalk", [(side * 0.835, -0.49, 0.875), (side * 0.88, -0.465, 0.915), (side * 0.915, -0.44, 0.94)], 0.016, pal["accent"]))


def build_filler(pal, parts, probe):
    """Quick-fill coupling in the right rear quarter, 0.3 m and more behind the exhaust exits (Art. 401)"""
    loc, nor = probe.surface("x", 1.24, 0.93, from_hi=False)
    if loc is None:
        return
    cap = revolve("fuel_filler", [(0.0, 0.0), (0.0, 0.04), (0.006, 0.04), (0.008, 0.0)], 24, pal["black"])
    cap.location = Vector(loc) + Vector(nor) * 0.001
    cap.rotation_euler = Vector((1, 0, 0)).rotation_difference(Vector(nor)).to_euler()
    parts.append(cap)


def paint_specs(pal):
    """Concept 03's factory scheme: teal over the nose corners and fender tops, a teal swoosh low on the doors, a teal
    shoulder line to the tail and round the tail lozenge; carbon under the grille and across the lower tail"""
    teal, carbon = pal["accent"], pal["carbon"]
    top = closed_curve([(0.47, -2.47), (0.76, -2.47), (0.76, -2.02), (0.71, -1.62), (0.67, -1.10),
                        (0.63, -0.82), (0.585, -0.775), (0.545, -1.10), (0.50, -1.80), (0.47, -2.30)], 6)
    nose_side = closed_curve([(-2.65, -0.1), (-1.745, -0.1), (-1.735, 0.42), (-1.82, 0.60), (-2.0, 0.74), (-2.25, 0.81),
                              (-2.65, 0.84)], 6)
    face = closed_curve([(0.60, 0.11), (1.10, 0.11), (1.10, 0.70), (0.52, 0.70), (0.64, 0.52)], 6)
    lower_front = np.array([(-0.60, 0.05), (0.60, 0.05), (0.60, 0.25), (-0.60, 0.25)])
    swoosh = closed_curve([(-0.97, 0.16), (0.70, 0.16), (0.955, 0.30), (0.985, 0.62), (0.90, 0.60), (0.64, 0.34),
                           (0.0, 0.29), (-0.97, 0.29)], 6)
    shoulder = closed_curve([(-0.72, 0.838), (0.0, 0.848), (0.6, 0.864), (1.0, 0.91), (1.40, 0.958), (1.85, 0.96),
                             (2.32, 0.92), (2.32, 0.80), (1.95, 0.82), (1.55, 0.83), (1.22, 0.80), (1.0, 0.80), (0.6, 0.815),
                             (0.0, 0.804), (-0.72, 0.80)], 5)
    tail_ring = offset_poly(superellipse(n=120, **TAIL_LOZENGE), 0.065)
    lower_tail = np.array([(-1.2, 0.0), (1.2, 0.0), (1.2, 0.43), (-1.2, 0.43)])
    specs = []
    for sp in ((teal, top, "z", 0.0, 1.2, -1.0), (teal, face, "y", -1.9, -2.7, 0.2)):
        specs += [sp, mirror_poly_u(sp)]
    specs.append((carbon, lower_front, "y", -1.9, -2.7, 0.2))
    for sp in ((teal, swoosh, "x", 0.6, 1.3, 0.2), (teal, shoulder, "x", 0.55, 1.3, -0.05), (teal, nose_side, "x", 0.74, 1.4, -0.25)):
        specs += [sp, mirror_poly_x(sp)]
    specs += [(teal, tail_ring, "y", 2.0, 2.7, 0.2), (carbon, lower_tail, "y", 2.0, 2.7, 0.2)]
    return specs


def build_exterior(pal):
    """The body shell with every cut, zone and part on it; returns (shell, parts)"""
    shell, _params = build_shell()
    shell.data.materials.append(pal["paint"])
    probe = Probe(shell)
    parts = []
    cut_arches(shell, pal)
    shell = build_front(shell, pal, probe, parts)
    shell = build_tail(shell, pal, probe, parts)
    shell = build_vents(shell, pal, probe, parts)
    shell = zones(shell, greenhouse_specs(pal) + paint_specs(pal))
    build_splitter(pal, parts)
    build_skirts(pal, parts)
    build_diffuser(pal, parts)
    build_wing(pal, parts)
    build_exhausts(pal, parts)
    build_mirrors(pal, parts)
    build_filler(pal, parts, probe)
    return shell, parts


# ---------------------------------------------------------------------------------------------------------------
# Cockpit: left-hand drive (the driver on +x), seat, dash, cage, inner skin; the steering wheel is the rig's STEER
# ---------------------------------------------------------------------------------------------------------------
DRIVER_X = 0.37
# The driver sits well back, as in a front-engined GT3: the eye 0.45 m behind the windscreen's header and clear under
# it, the wheel on a long column (lc_gt3_v2/lc_gt3_cockpit.py builds the cabin round these)
STEER_PIVOT = Vector((DRIVER_X, 0.03, 0.765))
STEER_TILT_DEG = 15.0  # the column's drop towards the nose


def inner_skin(shell, pal, y0=-0.78, y1=1.50):
    """The body's inside face from the windscreen back: a copy of the shell's opaque panels there, 12 mm in, facing in"""
    me = shell.data.copy()
    o = new_obj("inner_skin", me)
    names = [m.name if m else "" for m in me.materials]
    keep_mats = {names.index(n) for n in names if n.startswith("body_paint") or n in ("trim_black_satin", "carbon_fibre")}
    bm = bmesh.new()
    bm.from_mesh(me)
    dead = []
    for f in bm.faces:
        c = f.calc_center_median()
        if not (y0 <= c.y <= y1) or f.material_index not in keep_mats or c.z < 0.095:
            dead.append(f)
        elif abs(c.x) > 0.93 and c.z < 0.75:  # the arches' liners and the sills stay outside
            dead.append(f)
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.normal_update()
    for v in bm.verts:
        v.co -= v.normal * 0.012
    for f in bm.faces:
        f.normal_flip()
        f.material_index = 0
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    me.materials.append(pal["interior"])
    return o


def bucket_seat(pal, x):
    parts = []
    seat = pal["seat"]
    parts.append(box("seat_base", (x, 0.16, 0.21), (0.40, 0.44, 0.10), seat, bevel=0.03))
    back = box("seat_back", (0, 0, 0), (0.42, 0.10, 0.78), seat, bevel=0.03)
    back.location = (x, 0.40, 0.63)
    back.rotation_euler = (math.radians(-14), 0, 0)
    parts.append(back)
    for sgn in (-1, 1):
        bol = box("seat_bolster", (0, 0, 0), (0.07, 0.30, 0.55), seat, bevel=0.025)
        bol.location = (x + sgn * 0.215, 0.33, 0.50)
        bol.rotation_euler = (math.radians(-14), 0, sgn * math.radians(-8))
        parts.append(bol)
        wing = box("seat_head_wing", (0, 0, 0), (0.05, 0.22, 0.20), seat, bevel=0.02)
        wing.location = (x + sgn * 0.17, 0.37, 0.99)
        wing.rotation_euler = (math.radians(-14), 0, sgn * math.radians(-18))
        parts.append(wing)
    # harness: two shoulder straps over the backrest
    for sgn in (-1, 1):
        parts.append(box("seat_belt_harness", (x + sgn * 0.08, 0.335, 0.70), (0.05, 0.012, 0.44), pal["belt"]))
    return parts


def cage(pal):
    """The safety cage (Art. 277 style): main hoop, front hoop up the A-pillars, roof rails, door X-bars, a diagonal"""
    r = 0.021
    m = pal["cage"]
    tubes = []
    hoop = [(0.78, 0.60, 0.13), (0.74, 0.60, 0.70), (0.67, 0.60, 1.07), (0.50, 0.60, 1.135), (-0.50, 0.60, 1.135),
            (-0.67, 0.60, 1.07), (-0.74, 0.60, 0.70), (-0.78, 0.60, 0.13)]
    tubes.append(tube("cage_main_hoop", hoop, r, m))
    for sgn in (1, -1):
        a_pillar = [(sgn * 0.79, -0.66, 0.14), (sgn * 0.77, -0.62, 0.74), (sgn * 0.70, -0.42, 0.93), (sgn * 0.60, -0.16, 1.085), (sgn * 0.55, -0.06, 1.125)]
        tubes.append(tube("cage_a_pillar", a_pillar, r, m))
        tubes.append(tube("cage_roof_rail", [(sgn * 0.55, -0.06, 1.125), (sgn * 0.52, 0.60, 1.135)], r, m))
        tubes.append(tube("cage_door_bar", [(sgn * 0.80, -0.62, 0.24), (sgn * 0.80, 0.56, 0.68)], r, m))
        tubes.append(tube("cage_door_bar", [(sgn * 0.80, -0.62, 0.66), (sgn * 0.80, 0.56, 0.26)], r, m))
        tubes.append(tube("cage_rear_stay", [(sgn * 0.62, 0.60, 1.10), (sgn * 0.66, 1.30, 0.88)], r, m))
    tubes.append(tube("cage_roof_cross", [(0.55, -0.06, 1.125), (-0.55, -0.06, 1.125)], r, m))
    tubes.append(tube("cage_dash_bar", [(0.77, -0.60, 0.70), (-0.77, -0.60, 0.70)], r, m))
    tubes.append(tube("cage_diagonal", [(0.50, 0.60, 1.135), (-0.77, 0.60, 0.15)], r, m))
    return tubes


def cockpit(shell, pal):
    parts = [inner_skin(shell, pal)]
    parts += bucket_seat(pal, DRIVER_X)
    parts += cage(pal)
    m = pal["interior"]
    # Dash: a carbon shelf under the windscreen, a binnacle with the display, the switch panel in the middle
    parts.append(box("dash", (0.0, -0.53, 0.755), (1.56, 0.26, 0.10), m, bevel=0.02))
    parts.append(box("dash_binnacle", (DRIVER_X, -0.42, 0.815), (0.30, 0.10, 0.07), m, bevel=0.015))
    screen = box("dash_lcd_display", (DRIVER_X, -0.369, 0.815), (0.19, 0.004, 0.075), pal["screen"])
    parts.append(screen)
    parts.append(box("interior_console", (0.05, -0.30, 0.40), (0.20, 0.55, 0.44), m, bevel=0.02))
    parts.append(box("interior_switch_panel", (0.05, -0.415, 0.66), (0.18, 0.05, 0.14), pal["black"], bevel=0.01))
    # Floor tray and the bulkhead behind the seat, below the rear window line
    parts.append(box("interior_floor", (0.0, -0.05, 0.11), (1.62, 1.40, 0.02), m))
    parts.append(box("interior_bulkhead", (0.0, 0.75, 0.42), (1.60, 0.02, 0.62), m))
    # The boot under the rear window: a deck and its back wall (the tail lamps' backs stay out of sight)
    parts.append(box("interior_rear_deck", (0.0, 1.15, 0.80), (1.70, 0.80, 0.02), m))
    parts.append(box("interior_rear_wall", (0.0, 1.55, 0.95), (1.60, 0.02, 0.30), m))
    # Fire extinguisher by the passenger's seat base, the passenger side's fuel-cell cover
    ext = revolve("interior_extinguisher", [(0.0, 0.0), (0.0, 0.05), (0.32, 0.05), (0.34, 0.03), (0.34, 0.0)], 16, pal["caliper"])
    ext.location = (-0.30, 0.15, 0.16)
    ext.rotation_euler = (0, 0, math.pi / 2)
    parts.append(ext)
    return parts


def steering_wheel(pal):
    """A GT3 wheel: a flat-topped and flat-bottomed rim with grips, a carbon centre with a display and paddles. Built
    in its own frame (face in local XZ, column along local -Y) and placed at STEER_PIVOT"""
    m = pal["interior"]
    rim_pts = closed_curve([(-0.15, 0.0), (-0.135, 0.085), (0.0, 0.10), (0.135, 0.085), (0.15, 0.0), (0.135, -0.075),
                            (0.0, -0.085), (-0.135, -0.075)], 6)
    rim = tube("steer_rim_grip_alcantara", [(u, 0.0, v) for u, v in rim_pts], 0.017, pal["grip"], closed=True)
    centre = box("steer_centre", (0, -0.012, 0.0), (0.22, 0.03, 0.11), m, bevel=0.01)
    disp = box("steer_lcd_display", (0, 0.0045, 0.025), (0.075, 0.002, 0.04), pal["screen"])
    parts = [rim, centre, disp]
    for sgn in (-1, 1):
        parts.append(box("steer_spoke", (sgn * 0.12, -0.01, 0.0), (0.06, 0.022, 0.035), m, bevel=0.006))
        parts.append(box("steer_paddle", (sgn * 0.10, -0.045, 0.02), (0.10, 0.005, 0.06), pal["carbon"], bevel=0.004))
        for k in range(3):
            parts.append(box("steer_button", (sgn * 0.075, 0.004, -0.02 + 0.022 * k), (0.016, 0.004, 0.012), pal["caliper"]))
    parts.append(revolve("steer_column", [(0.0, 0.0), (0.0, 0.03), (0.25, 0.025), (0.25, 0.0)], 16, m))
    parts[-1].rotation_euler = (0, 0, -math.pi / 2)  # along local -Y
    steer = join(parts, "STEER")
    t = math.radians(STEER_TILT_DEG)
    col = Vector((0.0, -math.cos(t), -math.sin(t)))  # towards the nose and down
    y_axis = -col
    up = Vector((0, 0, 1))
    z_axis = (up - up.dot(y_axis) * y_axis).normalized()
    x_axis = y_axis.cross(z_axis)
    mtx = Matrix.Identity(4)
    for r in range(3):
        mtx[r][0], mtx[r][1], mtx[r][2], mtx[r][3] = x_axis[r], y_axis[r], z_axis[r], STEER_PIVOT[r]
    steer.matrix_world = mtx
    return steer, col


# ---------------------------------------------------------------------------------------------------------------
# Rig, export
# ---------------------------------------------------------------------------------------------------------------
def to_gltf(p):
    """Blender (x left, y rearward, z up) to the rig's glTF frame (+X left, +Y up, +Z forward)"""
    return [round(float(p[0]), 5), round(float(p[2]), 5), round(float(-p[1]), 5)]


def purge_unused_materials(objs):
    for o in objs:
        if o.type != "MESH":
            continue
        me = o.data
        used = np.zeros(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", used)
        keep = sorted(set(used.tolist()))
        if len(keep) == len(me.materials):
            continue
        remap = np.zeros(len(me.materials), dtype=np.int32)
        for k, i in enumerate(keep):
            remap[i] = k
        mats = [me.materials[i] for i in keep]
        me.materials.clear()
        for m in mats:
            me.materials.append(m)
        # after the slots: clearing them resets the faces' indices
        me.polygons.foreach_set("material_index", remap[used])
        me.update()


LOOSE_NODES = ("REVLED", "MIRROR_")


def mirror_extras(car):
    """The mirrors' glass nodes, as the porter writes an Assetto Corsa car's (port_ac_car.py: MIRROR_n, `mirror`
    extras on each, `mirrors` on CAR), which the game's live mirrors look for"""
    names = sorted(o.name for o in car.children_recursive if o.name.startswith("MIRROR_"))
    return {n: {"mirror": {"node": n, "kn5": []}} for n in names}


def build_car(pal):
    """The whole car under a CAR empty; returns (car, rig objects by name, steer info)"""
    car = bpy.data.objects.new("CAR", None)
    bpy.context.scene.collection.objects.link(car)
    shell, parts = build_exterior(pal)
    shade_smooth(shell, 50)
    cabin = cockpit(shell, pal)
    for p in parts + cabin:
        if p.type == "MESH" and not any(pp.use_smooth for pp in p.data.polygons):
            shade_smooth(p, 35)
    # the dash's rev lights and the mirrors' glass stay nodes of their own, for the game to light and to show the
    # live rear view on
    loose = [p for p in parts + cabin if p.name.startswith(LOOSE_NODES)]
    body = join([shell] + [p for p in parts + cabin if p not in loose], "BODY")
    body.parent = car
    for p in loose:
        p.parent = body
        p.matrix_parent_inverse = body.matrix_world.inverted()
    steer, col = steering_wheel(pal)
    steer.parent = car
    wheels = place_wheels(pal, car)
    rig = {"BODY": body, "STEER": steer}
    for c in wheels:
        for suffix in ("RIM", "TYRE"):
            rig[f"WHEEL_{c}_{suffix}"] = bpy.data.objects[f"WHEEL_{c}_{suffix}"]
        rig[f"HUB_{c}_caliper"] = bpy.data.objects[f"HUB_{c}_caliper"]
    purge_unused_materials(rig.values())
    steer_info = {"pivot": to_gltf(STEER_PIVOT), "columnAxis": to_gltf(col)}
    return car, rig, steer_info


def tri_count(objs):
    n = 0
    for o in objs:
        if o.type == "MESH":
            n += sum(len(p.vertices) - 2 for p in o.data.polygons)
    return n


def car_extras(rig, steer_info):
    lo = np.array([1e9] * 3)
    hi = -lo
    for o in rig.values():
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        v = np.array([tuple(mw @ vv.co) for vv in o.data.vertices])
        lo, hi = np.minimum(lo, v.min(axis=0)), np.maximum(hi, v.max(axis=0))
    centres = {}
    for c in ("LF", "RF", "LR", "RR"):
        centres[f"WHEEL_{c}"] = to_gltf(corner_frame(c)[2])
    sx, sy, sz = steer_info["pivot"]
    rear_z = -float(hi[1])
    front_axle_z = -FRONT_AXLE_Y
    height = float(hi[2])
    cameras = {
        "cockpit": {"pos": [round(sx - 0.008, 3), round(sy + 0.200, 3), round(sz - 0.360, 3)], "pitchDeg": -4, "fov": 58},
        "tcam": {"pos": [0.0, round(height + 0.10, 3), round(sz - 0.55, 3)], "pitchDeg": -7, "fov": 58},
        "dash": {"pos": [round(sx, 3), round(sy + 0.125, 3), round(sz + 0.045, 3)], "pitchDeg": -3, "fov": 58},
        "bumper": {"pos": [0.0, 0.55, round(front_axle_z + 0.35, 3)], "pitchDeg": -3, "fov": 60},
        "nearChase": {"pos": [0.0, 1.55, round(rear_z - 3.1, 3)], "pitchDeg": -10, "fov": 60},
        "farChase": {"pos": [0.0, 2.05, round(rear_z - 5.1, 3)], "pitchDeg": -10, "fov": 60},
    }
    return {
        "wheelCentres": centres,
        "tyreRadius": {c: TYRE_R[c[1]] for c in ("LF", "RF", "LR", "RR")},
        "tyreHalfWidth": {c: round(TYRE_W[c[1]] / 2, 5) for c in ("LF", "RF", "LR", "RR")},
        "wheelbaseM": WHEELBASE,
        "trackWidthM": {"front": TRACK_F, "rear": TRACK_R},
        "steer": steer_info,
        "cameras": cameras,
        "source": SOURCE,
    }, {"length": round(float(hi[1] - lo[1]), 3), "width": round(float(hi[0] - lo[0]), 3), "height": round(height, 3),
        "frontOverhang": round(float(FRONT_AXLE_Y - lo[1]), 3), "rearOverhang": round(float(hi[1] - REAR_AXLE_Y), 3)}


def export_glb(path, car):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for o in bpy.context.scene.objects:
        o.select_set(False)
    def sel(o):
        o.select_set(True)
        for ch in o.children:
            sel(ch)
    sel(car)
    want = {
        "filepath": path,
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": False,
        "export_animations": False,
        "export_cameras": False,
        "export_lights": False,
        "export_extras": False,
        "export_skins": False,
        "export_morph": False,
        "export_image_format": "AUTO",
        "export_tangents": False,
        "use_selection": True,
    }
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in want.items() if k in props})


def patch_extras(path, extras, node_extras=None):
    """Write the CAR node's extras (and `node_extras`: other nodes' by name) and the asset's source into the GLB's
    JSON chunk"""
    with open(path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    jlen, jtype = struct.unpack_from("<I4s", data, 12)
    if magic != b"glTF" or jtype != b"JSON":
        raise SystemExit("[lc-gt3] exported file is not a GLB")
    j = json.loads(data[20: 20 + jlen])
    rest = data[20 + jlen:]
    names = [n.get("name") for n in j["nodes"]]
    if "CAR" not in names:
        raise SystemExit("[lc-gt3] exported GLB has no CAR node")
    for n in j["nodes"]:
        n.pop("extras", None)
    j["nodes"][names.index("CAR")]["extras"] = extras
    for name, ex in (node_extras or {}).items():
        if name in names:
            j["nodes"][names.index(name)]["extras"] = ex
    j.setdefault("asset", {})["extras"] = extras["source"]
    body = json.dumps(j, separators=(",", ":"), default=float).encode("utf-8")
    body += b" " * (-len(body) % 4)
    out = struct.pack("<4sII", b"glTF", version, 12 + 8 + len(body) + len(rest)) + struct.pack("<I4s", len(body), b"JSON") + body + rest
    with open(path, "wb") as f:
        f.write(out)
    tris = 0
    for mesh in j.get("meshes", []):
        for prim in mesh["primitives"]:
            acc = j["accessors"][prim["indices"]] if "indices" in prim else j["accessors"][prim["attributes"]["POSITION"]]
            tris += acc["count"] // 3
    return {"nodes": names, "triangles": tris, "materials": [m.get("name") for m in j.get("materials", [])], "images": len(j.get("images", [])), "bytes": len(out)}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(prog="build_lc_gt3_body.py")
    ap.add_argument("--out", default=os.path.join(REPO, "public/cars/lc-gt3/model/lc-gt3.glb"))
    ap.add_argument("--renders", default=None, help="directory for studio stills of the finished car")
    ap.add_argument("--views", default="front34,rear34,rearL34,side,front,rear,top")
    ap.add_argument("--blend", default=None, help="also save the scene as a .blend")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--res", default="1600x900")
    ap.add_argument("--turntable", type=int, default=0, help="also render this many frames round the car (with --renders)")
    opts = ap.parse_args(argv)

    reset()
    pal = palette()
    car, rig, steer_info = build_car(pal)
    extras, dims = car_extras(rig, steer_info)
    export_glb(opts.out, car)
    written = patch_extras(opts.out, extras)
    missing = [n for n in ["CAR", "BODY", "STEER"] + [f"WHEEL_{c}{s}" for c in ("LF", "RF", "LR", "RR") for s in ("", "_RIM", "_TYRE")] if n not in written["nodes"]]
    per = {n: tri_count([o]) for n, o in rig.items()}
    print(json.dumps({"out": opts.out, "dims": dims, "perObject": per, "triangles": written["triangles"], "bytes": written["bytes"],
                      "materials": written["materials"], "missing": missing}, indent=1))
    if missing:
        raise SystemExit(f"[lc-gt3] missing nodes: {missing}")
    if opts.blend:
        os.makedirs(os.path.dirname(os.path.abspath(opts.blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(opts.blend))
    if opts.renders:
        studio(opts.samples)
        w, h = (int(v) for v in opts.res.split("x"))
        bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = w, h
        render_views(opts.renders, views=opts.views.split(","), samples=opts.samples)
        if opts.turntable:
            render_turntable(os.path.join(opts.renders, "turntable"), opts.turntable, samples=max(8, opts.samples // 2))


if __name__ == "__main__":
    main()
