"""
LC-GT3 body, v2: concept 03 matched 1:1 through its own two views.

The concept's two images (docs/cars/lc-gt3/concepts/03-front.png, 03-rear.png) were shot by cameras we solve from the
wheels' centres and heights (lc_gt3_v2/cameras.json). Through those cameras:
  - the shell's longitudinal lines (lc_gt3_v2/lines.json) were fitted to the car's outline in both images, kept smooth
    and inside the GT3 width (scripts/cars/lc_gt3_v2/lc_gt3_shell.py builds the loft from them);
  - the grille and tail light rings, the dark panels and the bonnet vents are outlines traced on the images
    (lc_gt3_v2/*.json), cast back onto the shell along the cameras' rays and cut in;
  - the glazing (lc_gt3_v2/lc_gt3_glazing.py) is drawn on the shell from the windows' traces as smooth panes
    (windows.json "panes"): glass set under the surface in a seal, with its black band;
  - the teal and the carbon under the grille are regions drawn on the body (lc_gt3_v2/lc_gt3_regions.py), traced over
    the concept's teal cast onto the shell, so their edges are clean curves.
The aero, mirrors and small parts are placed against the same views (lc_gt3_v2/lc_gt3_v2.py). The wheels, cockpit, rig,
materials and export are the v1 script's (build_lc_gt3_body.py), so the game sees the same nodes and materials.

  python3 scripts/cars/build_lc_gt3_v2.py [--out public/cars/lc-gt3/model/lc-gt3.glb]      (with `pip install bpy`)
      [--compare docs/cars/lc-gt3/renders/v2-compare.png] [--renders DIR] [--blend FILE] [--samples 32]
Also runs inside a Blender session (exec the file with `__name__ = "__main__"` and `sys.argv` set).
"""
import argparse
import importlib
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "lc_gt3_v2")
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CONCEPTS = os.path.join(REPO, "docs", "cars", "lc-gt3", "concepts")
REFS = {"front": os.path.join(CONCEPTS, "03-front.png"), "rear": os.path.join(CONCEPTS, "03-rear.png")}
for p in (HERE, DATA):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_v1():
    spec = importlib.util.spec_from_file_location("lc_gt3_v1", os.path.join(HERE, "build_lc_gt3_body.py"))
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    return v1


def J(name):
    return json.load(open(os.path.join(DATA, name)))


def concept_camera(name, pose):
    yaw, pitch, roll = (math.radians(a) for a in pose["ypr"])
    fwd = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)
    from mathutils import Matrix
    m = Matrix((right, up, -fwd)).transposed().to_4x4()
    m.translation = Vector(pose["pos"])
    cd = bpy.data.cameras.new("REF_" + name)
    cam = bpy.data.objects.new("REF_" + name, cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.matrix_world = m
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = pose["lens"]
    return cam


def tidy(shell, angle_deg=0.4):
    """The cuts leave fans of coplanar slivers inside each loft quad: merge them back (never across a material edge)
    and drop what is left degenerate"""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(shell.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(angle_deg), verts=bm.verts, edges=bm.edges, delimit={"MATERIAL"})
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4], quad_method="BEAUTY", ngon_method="BEAUTY")
    bm.to_mesh(shell.data)
    bm.free()


def trim(objs, planar=1.5, ratio=None):
    """Keep the cabin inside the triangle budget: flat areas merged (planar, degrees), then, where asked, a collapse
    to `ratio` of what is left; sharp edges and UV seams are kept"""
    for o in objs:
        if o.type != "MESH" or len(o.data.polygons) < 50 or o.name.startswith(("REVLED", "MIRROR_")):
            continue
        m = o.modifiers.new("trim_planar", "DECIMATE"); m.decimate_type = "DISSOLVE"; m.angle_limit = math.radians(planar)
        m.delimit = {"SHARP", "MATERIAL"}
        if ratio:
            c = o.modifiers.new("trim_collapse", "DECIMATE"); c.decimate_type = "COLLAPSE"; c.ratio = ratio
            c.use_symmetry = False
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        o.modifiers.clear()
        old = o.data; o.data = me
        if old.users == 0:
            bpy.data.meshes.remove(old)
    return objs


def build_body(v1, S, K, V2, R, F, pal):
    """The v2 shell with every cut and zone, and its parts; returns (shell, parts)"""
    import lc_gt3_glazing as G
    importlib.reload(G)
    L = J("lines.json")
    shell, _ys, _c = S.build_shell_v2(L, name="shell")
    shell.data.materials.append(pal["paint"])
    import lc_gt3_normals as NRM
    importlib.reload(NRM)
    fair = NRM.snapshot(shell)   # the uncut loft: the cut shell's outer faces are shaded by it (the last step below)
    v1.NOSE_Y, v1.TAIL_Y = L["nose_y"], L["tail_y"]
    v1.cut_arches(shell, pal)
    parts = []
    cams = J("cameras.json")
    cf, cr = bpy.data.objects.get("REF_front") or concept_camera("front", cams["front"]), bpy.data.objects.get("REF_rear") or concept_camera("rear", cams["rear"])
    probe0 = v1.Probe(shell)   # the uncut nose, for the splitter's plan
    shell = F.build_face(v1, K, shell, pal, parts, cf)
    # the tail: light ring, bezel, grille and the rain light (Art. 257A, 503.3.c) in it (lc_gt3_tail.py)
    shell, _to, _tr = importlib.import_module("lc_gt3_tail").build_tail(v1, K, shell, pal, parts, cr, J("rings.json")["rear"])
    shell = V2.exhaust_recess(v1, shell, pal)
    names = [m.name for m in shell.data.materials]

    def mi(m):
        if m.name not in names:
            shell.data.materials.append(m)
            names.append(m.name)
        return names.index(m.name)

    i_paint, i_teal, i_glass, i_carbon = mi(pal["paint"]), mi(pal["accent"]), mi(pal["glass"]), mi(pal["carbon"])
    cfm, crm = K.mirrored_camera(cf, "REFM_front"), K.mirrored_camera(cr, "REFM_rear")
    win, dark = J("windows.json"), J("dark_loops.json")
    # The wheels hide what is behind them from each camera while the paint is read off the images
    temp = v1.place_wheels(pal)
    occ = [o for o in bpy.data.objects if o.name.startswith("WHEEL_") and o.type == "MESH"]

    def layers(v):
        # (the glazing is cut in after the paint, by lc_gt3_glazing from windows.json's "panes"; that file's
        # "front" and "rear" traces of the concept's windows are what the panes were drawn from, kept for reference)
        return [(dark[v], i_carbon)]

    K.SIGMA = 5.0
    shell = K.cut_and_paint(v1, shell, {"front": (cf, cfm, layers("front")), "rear": (cr, crm, layers("rear"))}, i_paint, occ,
                            split_y=0.25, blend=0.05)
    tail_cut = importlib.import_module("lc_gt3_tail").LAST["cut"]
    shell, lip = V2.paint_carbon(v1, R, shell, pal, dict(V2.CARBON_REGIONS, tail_lower=V2.tail_lower(v1, tail_cut)))
    shell, counts = V2.paint_teal(v1, R, shell, pal)
    counts.update(lip)
    # the band round the light ring goes over the carbon under it, so its own cut is the edge between the two
    shell, band = V2.paint_teal(v1, R, shell, pal, dict(tail=V2.tail_band(v1, tail_cut)), over=[pal["paint"], pal["carbon"]])
    counts.update(band)
    shell, fr = V2.paint_frame(v1, R, shell, pal, win["panes"])
    counts.update(fr)
    shell, ch = V2.paint_channel(v1, R, shell, pal)
    counts.update(ch)
    print("teal regions", counts)
    V2.geometric_zones(shell, pal)
    print("arch edge faces", V2.arch_edge(shell, pal))
    print("specks absorbed", V2.absorb_slivers(shell, pal))
    tidy(shell)
    # windscreen, side glass and rear window: glass under the surface in a seal, with its black band
    shell, trim = G.glaze(v1, shell, pal, win["panes"])
    parts.append(trim)
    for o in [o for o in bpy.data.objects if o.name.startswith(("WHEEL_", "HUB_"))]:
        bpy.data.objects.remove(o, do_unlink=True)
    for cam in (cfm, crm):
        bpy.data.objects.remove(cam, do_unlink=True)
    shell.name = "shell"
    V2.build_parts(v1, pal, parts, v1.Probe(shell), probe0)
    import lc_gt3_front_aero as FA
    FA.build_front_aero(v1, pal, parts, probe0, v1.Probe(shell))
    import lc_gt3_arches as AR
    importlib.reload(AR)
    print("arch lips", AR.build_arch_lips(v1, pal, parts, shell))
    # Normals last, when the shell's geometry is final: the loft's own on every face still on it. The cabin's inner
    # skin is a copy of the shell's mesh turned inside out, which must not inherit them.
    print("fair normals", NRM.apply(v1, shell, fair))
    if not getattr(v1.inner_skin, "_plain_copy", False):
        v1.inner_skin = NRM.plain_copy(v1.inner_skin)
    return shell, parts


def compare(v1, out, samples=32):
    """The concept's two images beside renders through their matched cameras"""
    sc = bpy.context.scene
    rows = []
    for name in ("front", "rear"):
        sc.camera = bpy.data.objects["REF_" + name]
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1376, 768, 100
        tmp = os.path.join(os.path.dirname(os.path.abspath(out)), f"_cmp_{name}.png")
        sc.render.filepath = tmp
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGBA"
        bpy.ops.render.render(write_still=True)
        imgs = []
        for p in (REFS[name], tmp):
            im = bpy.data.images.load(p, check_existing=False)
            a = np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], 4)
            bpy.data.images.remove(im)
            imgs.append(a)
        os.remove(tmp)
        rows.append(np.concatenate(imgs, axis=1))
    A = np.concatenate(rows[::-1], axis=0)
    A[..., 3] = 1.0
    im = bpy.data.images.new("_cmp", A.shape[1], A.shape[0], alpha=True)
    im.pixels.foreach_set(A.ravel())
    im.filepath_raw = out
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(prog="build_lc_gt3_v2.py")
    ap.add_argument("--out", default=os.path.join(REPO, "public/cars/lc-gt3/model/lc-gt3.glb"))
    ap.add_argument("--compare", default=None, help="write the concept-beside-render sheet here")
    ap.add_argument("--renders", default=None, help="directory for the v1 studio stills")
    ap.add_argument("--views", default="front34,rear34,rearL34,side,front,rear,top")
    ap.add_argument("--blend", default=None)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--gpu", action="store_true", help="render with OptiX")
    opts = ap.parse_args(argv)

    v1 = load_v1()
    import lc_gt3_knife as K, lc_gt3_shell as S, lc_gt3_v2 as V2, lc_gt3_regions as R, lc_gt3_face as F
    import lc_gt3_wheels as W, lc_gt3_materials as MAT, lc_gt3_front_aero as FA, lc_gt3_rear_aero as RA, lc_gt3_cockpit as CK
    import lc_gt3_panels as PN, lc_gt3_sides as SD, lc_gt3_legends as LG
    for m in (SD, K, S, V2, R, F, W, MAT, FA, RA, LG, CK, PN):
        importlib.reload(m)
    # multi-spoke centre-lock wheels with grooved discs and callipers (v1 looks place_wheels up when it calls it, so
    # this covers the occluder wheels in build_body too)
    v1.place_wheels = lambda pal_, car_=None: W.build_wheels(v1, pal_, car_)
    if bpy.app.background:
        v1.reset()
    else:
        # inside a running Blender: clear the scene without resetting the session's preferences and add-ons
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.curves, bpy.data.worlds):
            for d in list(coll):
                coll.remove(d)
        for img in [i for i in bpy.data.images if i.users == 0]:
            bpy.data.images.remove(img)
    cams = J("cameras.json")
    for name in ("front", "rear"):
        concept_camera(name, cams[name])
    pal = v1.palette()
    v1.build_exterior = lambda pal_: build_body(v1, S, K, V2, R, F, pal_)
    # the race cockpit (its own cage, fitted to the shell) and the racing wheel
    # ... and, on the shell as the cabin was fitted to it: the shut lines, the panels that open and the wiper
    v1.cockpit = lambda shell_, pal_: PN.after_cockpit(v1, shell_, pal_, trim(CK.cockpit(v1, shell_, pal_), ratio=0.78))
    v1.steering_wheel = lambda pal_: CK.steering_wheel(v1, pal_, trim=lambda objs: trim(objs, planar=1.0, ratio=0.7))
    car, rig, steer_info = v1.build_car(pal)
    # PBR: carbon twill, grille mesh, tyre, fabric, alcantara and disc maps, and real-scale UVs for them
    MAT.upgrade_materials(v1, pal)
    MAT.add_uvs([car] + list(car.children_recursive))
    # the bonnet, doors and wiper leave BODY as nodes of their own (children of BODY, origins on their hinge axes), and
    # CAR.extras.extFx binds them to the game's extension animations (src/lib/render/car-ext-animations.ts)
    panels = PN.split_panels(v1, car, rig["BODY"])
    bpy.context.view_layer.update()
    extras, dims = v1.car_extras(dict(rig, **panels), steer_info)
    # (a windscreen node of its own, if the body has one, is named for the rain system: see lc_gt3_panels.ext_fx)
    extras["extFx"] = PN.ext_fx(panels, glass_nodes=[o.name for o in car.children_recursive if o.name == PN.WINDSCREEN_NODE])
    # the wheel's and the dash's rev lights, lit by the game one by one (lc_gt3_cockpit.rev_led)
    extras["revLeds"] = CK.rev_leds_table()
    extras["source"] = dict(extras["source"], note="Modelled procedurally by scripts/cars/build_lc_gt3_v2.py, matched to LibreCorsa's own concept 03 through its two views")
    mirrors = v1.mirror_extras(car)
    extras["mirrors"] = [m["mirror"] for m in mirrors.values()]
    v1.export_glb(opts.out, car)
    written = v1.patch_extras(opts.out, extras, mirrors)
    missing = [n for n in ["CAR", "BODY", "STEER"] + [f"WHEEL_{c}{s}" for c in ("LF", "RF", "LR", "RR") for s in ("", "_RIM", "_TYRE")] if n not in written["nodes"]]
    missing += [n for n in panels if n not in written["nodes"]]
    missing += [led["node"] for led in extras["revLeds"]["leds"] if led["node"] not in written["nodes"]]
    missing += [n for n in ("MIRROR_0", "MIRROR_1", "MIRROR_2") if n not in mirrors]
    per = {n: v1.tri_count([o]) for n, o in dict(rig, **panels).items()}
    print(json.dumps({"out": opts.out, "dims": dims, "perObject": per, "triangles": written["triangles"], "bytes": written["bytes"],
                      "materials": written["materials"], "missing": missing, "extFx": extras["extFx"]}, indent=1))
    if missing:
        raise SystemExit(f"[lc-gt3] missing nodes: {missing}")
    print("[lc-gt3] glb check", json.dumps(MAT.check_glb(opts.out), default=str)[:4000])
    if opts.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(opts.blend))
    if opts.compare or opts.renders:
        v1.studio(opts.samples)
        sc = bpy.context.scene
        if opts.gpu:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "OPTIX"
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == "OPTIX"
            sc.cycles.device = "GPU"
        if opts.compare:
            compare(v1, opts.compare, opts.samples)
        if opts.renders:
            sc.render.resolution_x, sc.render.resolution_y = 1600, 900
            v1.render_views(opts.renders, views=opts.views.split(","), samples=opts.samples)


if __name__ == "__main__":
    main()
