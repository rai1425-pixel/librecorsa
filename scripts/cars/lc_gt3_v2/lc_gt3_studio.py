"""The studio the LC-GT3's renders are made in (Blender, Cycles): run inside a scene that already holds the car and a
world whose only texture is a studio HDRI (Poly Haven's story_studio_03, CC0). `setup_studio()` rebuilds the world, the
floor, the softboxes and the cameras; everything it makes is named SR_*.

The light is set to read the way the concept images do. The big overhead softbox lights the car but is hidden from
reflections: seen at a grazing angle in the clearcoat it laid a pale veil over every upward-facing teal surface and
flattened the white. The long side boxes are what the paint reflects, as a soft line along the shoulder."""
import math

import bpy
from mathutils import Matrix, Vector

WORLD = 0.20            # the HDRI's strength as light; the camera sees plain grey instead
BACKDROP = (0.15, 0.153, 0.16, 1)
FLOOR = (0.13, 0.133, 0.14, 1)
EXPOSURE = -0.5
# The glass's sheen: the concept's windows carry the studio's pale reflection, which the hidden overhead box cannot give
# them here. Each glass material is mixed, in this scene only (the export is made before), with a pale emission that
# grows towards grazing angles: (strength, blend of the facing weight, colour)
GLASS_SHEEN = (0.30, 0.38, (0.52, 0.55, 0.58, 1))
# name, position, watts, size (m), seen in reflections
LIGHTS = (
    ("SR_top", (0, 0, 5.0), 900, (8.0, 2.4), False),
    ("SR_left", (5.0, -0.5, 2.0), 160, (7.0, 3.0), True),
    ("SR_right", (-5.0, 0.5, 2.0), 130, (7.0, 3.0), True),
    ("SR_rim", (0, 7.5, 2.8), 140, (4.0, 2.0), True),
    ("SR_front", (2.0, -7.5, 2.2), 100, (4.0, 2.0), True),
)
CAMERAS = (
    ("SR_cam_f34", (4.2, -5.6, 1.05), (0.0, -0.3, 0.45), 50), ("SR_cam_r34", (-4.4, 5.4, 1.25), (0.0, 0.3, 0.5), 50),
    ("SR_cam_side", (8.5, 0.0, 0.75), (0.0, 0.0, 0.55), 55), ("SR_cu_bonnet", (1.9, -3.6, 1.6), (0.0, -1.3, 0.65), 50),
    ("SR_cu_tail", (0.9, 4.3, 0.85), (0.0, 1.95, 0.55), 45), ("SR_cu_side", (3.6, -0.6, 0.75), (0.9, 0.0, 0.5), 40),
    ("SR_cu_screen", (1.4, -2.6, 1.45), (0.0, -0.6, 0.95), 45), ("SR_cu_nose", (2.2, -3.6, 0.55), (0.6, -1.9, 0.35), 40),
    ("SR_cu_diff", (0.0, 4.2, 0.45), (0.0, 1.9, 0.25), 40), ("SR_cu_exh", (2.6, 0.6, 0.35), (0.95, 0.78, 0.27), 50),
    # the angles the body was reviewed from
    ("U1_bonnet", (-2.6, -3.3, 1.15), (0.0, -1.1, 0.75), 50), ("U2_side", (-2.5, 0.3, 0.6), (-0.95, -0.75, 0.32), 50),
    ("U3_diffuser", (0.5, 4.8, 0.55), (0.0, 1.95, 0.32), 50), ("U4_glass", (2.5, 2.9, 2.5), (0.2, 0.75, 1.0), 50),
)
# The concept images' own cameras (cameras.json: position, yaw and pitch in degrees, lens on a 36 mm sensor), for
# renders that lay straight over 03-front.png and 03-rear.png at 1376 x 768
REF = (
    ("REF_front", (4.6771, -6.9356, 0.8636), (125.572, -1.387), 61.346),
    ("REF_rear", (-4.2995, 6.649, 1.3563), (-54.722, -5.949), 59.697),
)


def glass_sheen(sheen=GLASS_SHEEN):
    """Gives every window-glass material the studio's reflection as a facing-weighted pale veil (idempotent)"""
    k, blend, colour = sheen
    for m in bpy.data.materials:
        if not (m.use_nodes and "glass_window" in m.name):
            continue
        N, L = m.node_tree.nodes, m.node_tree.links
        for n in [n for n in N if n.name.startswith("SR_")]:
            N.remove(n)
        out = next((n for n in N if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        bsdf = next((n for n in N if n.type == "BSDF_PRINCIPLED"), None)
        if not out or not bsdf:
            continue
        lw = N.new("ShaderNodeLayerWeight"); lw.name = "SR_facing"; lw.inputs["Blend"].default_value = blend
        mul = N.new("ShaderNodeMath"); mul.name = "SR_gain"; mul.operation = "MULTIPLY"; mul.inputs[1].default_value = k
        em = N.new("ShaderNodeEmission"); em.name = "SR_veil"; em.inputs["Color"].default_value = colour
        mix = N.new("ShaderNodeMixShader"); mix.name = "SR_mix"
        L.new(lw.outputs["Facing"], mul.inputs[0]); L.new(mul.outputs[0], mix.inputs[0])
        L.new(bsdf.outputs[0], mix.inputs[1]); L.new(em.outputs[0], mix.inputs[2]); L.new(mix.outputs[0], out.inputs["Surface"])


def setup_studio(gpu="OPTIX", samples=160):
    sc = bpy.context.scene
    w = sc.world; nt = w.node_tree; N = nt.nodes; L = nt.links
    env = next(n for n in N if n.type == "TEX_ENVIRONMENT"); out = next(n for n in N if n.type == "OUTPUT_WORLD")
    for n in list(N):
        if n not in (env, out):
            N.remove(n)
    bg = N.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = WORLD
    L.new(env.outputs["Color"], bg.inputs["Color"])
    grey = N.new("ShaderNodeBackground"); grey.inputs["Color"].default_value = BACKDROP
    lp = N.new("ShaderNodeLightPath"); mix = N.new("ShaderNodeMixShader")
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); L.new(bg.outputs[0], mix.inputs[1]); L.new(grey.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    made = {a[0] for a in LIGHTS} | {a[0] for a in CAMERAS} | {a[0] for a in REF}
    for o in [o for o in bpy.data.objects if o.name.startswith("SR_") or o.name in made]:
        bpy.data.objects.remove(o, do_unlink=True)
    me = bpy.data.meshes.new("SR_floor"); s = 40
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    fl = bpy.data.objects.new("SR_floor", me); sc.collection.objects.link(fl)
    m = bpy.data.materials.get("SR_floor_mat") or bpy.data.materials.new("SR_floor_mat"); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = FLOOR; b.inputs["Roughness"].default_value = 0.42
    me.materials.append(m)
    for name, loc, energy, size, glossy in LIGHTS:
        ld = bpy.data.lights.new(name, "AREA"); ld.energy = energy; ld.shape = "RECTANGLE"; ld.size, ld.size_y = size
        ld.specular_factor = 1.0 if glossy else 0.0          # (the viewport's Eevee)
        lo = bpy.data.objects.new(name, ld); sc.collection.objects.link(lo); lo.location = loc
        d = Vector((0, 0, 0.5)) - Vector(loc); lo.rotation_euler = d.to_track_quat("-Z", "Y" if name != "SR_top" else "X").to_euler()
        lo.visible_camera = False; lo.visible_glossy = glossy   # (Cycles)
    for name, loc, target, lens in CAMERAS:
        cd = bpy.data.cameras.new(name); o = bpy.data.objects.new(name, cd); sc.collection.objects.link(o)
        o.location = loc; d = Vector(target) - Vector(loc); o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler(); cd.lens = lens
    for name, pos, (yaw, pitch), lens in REF:
        yaw, pitch = math.radians(yaw), math.radians(pitch)
        fwd = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
        right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
        m = Matrix((right, up, -fwd)).transposed().to_4x4(); m.translation = Vector(pos)
        cd = bpy.data.cameras.new(name); o = bpy.data.objects.new(name, cd); sc.collection.objects.link(o)
        o.matrix_world = m; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0; cd.lens = lens
    glass_sheen()
    sc.render.engine = "CYCLES"
    if gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = gpu; prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == gpu
        sc.cycles.device = "GPU"; sc.cycles.denoiser = "OPTIX" if gpu == "OPTIX" else "OPENIMAGEDENOISE"
    sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = EXPOSURE
    # the viewport shows the same light: material preview with the scene's own lights and world
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.shading.type = "MATERIAL"; sp.shading.use_scene_lights = True; sp.shading.use_scene_world = True
