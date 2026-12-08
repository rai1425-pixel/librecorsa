"""LC-GT3 materials, textured: node trees for the v1 palette's materials (build_lc_gt3_body.py `palette`) that Blender's
glTF exporter writes out the way the game reads them, and the UVs those textures need.

In build_lc_gt3_v2.py `main`, between building the car and exporting it (this folder is on sys.path there):

    import lc_gt3_materials as MAT
    car, rig, steer_info = v1.build_car(pal)
    MAT.upgrade_materials(v1, pal)                       # rebuilds the palette's node trees in place
    MAT.add_uvs([car] + list(car.children_recursive))   # once the geometry is final
    v1.export_glb(opts.out, car)
    ... v1.patch_extras(...)
    print(MAT.check_glb(opts.out))                       # optional: images, factors, extensions, UVs

What the game keeps (src/lib/render/ported-car-materials.ts `cleanPortedCarMaterial`, classes by material name;
checked by running it on this GLB):
  - every map exported here survives: base colour, normal, metal/roughness (a map whose G or B is above 240/255
    everywhere would be dropped as a placeholder; none here is) and KHR_materials_anisotropy (the carbon's tows);
  - paints (body_paint_*: they reach the paint branch through their clearcoat; "paint_" also matches the game's
    interior pattern and "primary" its metal one) and carbon get the game's satin finish: clearcoat 0.15 / 0.3 and
    roughness 0.55 on the paint, clearcoat 0.2 / 0.3 on the carbon (whose roughness map is kept), plus its procedural
    flake and orange peel. The coat authored here is what Blender renders and other glTF viewers show;
  - any other material with a clearcoat is taken for paint too, so the rims and callipers carry none;
  - fabric (seat, belt, alcantara) gets the game's sheen whatever the GLB says; titanium and steel its anisotropy;
  - a glass-named material with metalness 1 and no map is made a dielectric: mirror_glass is 0.98 for that reason.
No game code changes are needed for anything here.

Textures: textures/ beside this file, made by textures/make_lc_gt3_textures.py (numpy + Pillow), about 0.9 MB with the cabin's legends and screen pages. They
are embedded byte for byte (each data map's channels already sit where glTF wants them, so the exporter does not
re-encode them; `check_glb` reports any it did).

UVs (`add_uvs`): real-world scale, one UV unit per texture repeat (no KHR_texture_transform; out of [0, 1], so the
deploy's meshopt pass leaves them unquantized). Faces of untextured materials get (0, 0) and split no vertices.
  - carbon, grille mesh, seat cloth: each smooth patch is laid flat along the car axis it runs across least (wing and
    diffuser along their span, the inner skin along the car), solved by least squares, so the weave runs on across
    curves without box-projection seams; creases over 40 degrees start a new patch, and a patch that wraps right
    round its axis is cut in two;
  - alcantara: per-face box projection (the nap is noise: seams do not show);
  - tyre: round the axle (whole tiles round), across the tread or up the sidewall;
  - brake disc: laid out round its centre on a 0.4 m square, its outer radius on the map's 190 mm; its rims edge-on
    into the map's corner (plain cast iron: the grooves and vanes are geometry in lc_gt3_wheels).
"""
from __future__ import annotations

import json
import math
import os
import struct

import bmesh
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "textures")

# One texture repeat, in metres (make_lc_gt3_textures.py draws them to these sizes)
TILE = {
    "carbon": 0.064,     # 16 tows of 4 mm
    "grille": 0.064,     # diamonds 16 x 8 mm
    "tyre": 0.096,
    "fabric": 0.040,
    "belt": 0.030,
    "alcantara": 0.048,
}
DISC_SPAN_M = 0.40       # the brake disc map's square
DISC_CORNER = 0.125      # its corner holding the rims seen edge on
DISC_R_OUT = 0.19        # the map's ring outer radius: each disc's own outer radius is mapped onto it
# Sheets: where each "sheet" material's picture lies, {material name: (origin, ex, ey, width, height, space)}: the
# picture's centre, its unit axes to the right and up, its size in metres; space "world" (the car's frame) or "local"
# (the mesh's own, for the wheel). lc_gt3_cockpit.py fills it as it places the parts
SHEETS = {}

# Texture sets: files in TEX_DIR. ref: the colour map's linear value the material's colour stands for (its mean,
# measured; the grille's strands, its holes being near black), so factor = colour / ref
SETS = {
    "carbon": dict(color="carbon_twill_color.jpg", normal="carbon_twill_normal.jpg", orm="carbon_twill_orm.jpg",
                   aniso="carbon_twill_aniso.png", ref=0.72),
    "grille": dict(color="grille_mesh_color.jpg", normal="grille_mesh_normal.jpg", orm="grille_mesh_orm.jpg", ref=0.85),
    "tyre": dict(color="tyre_rubber_color.jpg", normal="tyre_rubber_normal.jpg", orm="tyre_rubber_orm.jpg", ref=0.78),
    "fabric": dict(color="fabric_weave_color.jpg", normal="fabric_weave_normal.jpg", orm="fabric_weave_orm.jpg", ref=0.77),
    "alcantara": dict(color="alcantara_color.jpg", normal="alcantara_normal.jpg", orm="alcantara_orm.jpg", ref=0.78),
    "disc": dict(color="brake_disc_color.jpg", normal="brake_disc_normal.jpg", orm="brake_disc_orm.jpg", ref=1.0),
}

# Per material (the v1 palette's names). Untextured entries only get values.
#   set: texture set; uv: auto | box | tyre | disc; tile: key of TILE; color: linear base colour wanted (the map's
#   ref x factor; None: the map as it is); rough / metal: factors on the ORM map's G / B (glTF roughnessFactor /
#   metallicFactor; the plain values when untextured). Keep metal at 1 on a textured material (its map's B is 0 on the
#   dielectrics, give or take the JPEG's few percent): a factor of 0 makes the exporter re-encode the map (2-3x larger);
#   normal: normal map strength; coat, coat_rough; aniso: KHR_materials_anisotropy strength; sheen: (weight, roughness)
SPECS = {
    # paint: a solid colour under a full gloss coat (the game swaps the coat for its satin finish)
    "body_paint_primary": dict(color=(0.86, 0.87, 0.88), rough=0.40, metal=0.0, coat=1.0, coat_rough=0.03),
    "body_paint_accent": dict(color=(0.003, 0.15, 0.175), rough=0.40, metal=0.0, coat=1.0, coat_rough=0.03),
    # carbon: twill under clear resin; the interior's is a matte finish of the same weave
    "carbon_fibre": dict(set="carbon", uv="auto", tile="carbon", color=(0.030, 0.030, 0.032), rough=0.62, metal=1.0,
                         normal=1.0, coat=0.7, coat_rough=0.10, aniso=0.55),
    "interior_carbon_matte": dict(set="carbon", uv="auto", tile="carbon", color=(0.034, 0.034, 0.036), rough=1.0,
                                  metal=1.0, normal=0.8, aniso=0.35),
    # grille: black expanded-metal mesh in the nose and tail rings; the bonnet vents' wells behind their louvres
    "grille_mesh_insert": dict(set="grille", uv="auto", tile="grille", color=(0.035, 0.035, 0.037), rough=1.0,
                               metal=1.0, normal=1.0),
    "grille_mesh_black": dict(set="grille", uv="auto", tile="grille", color=(0.025, 0.025, 0.027), rough=1.0,
                              metal=1.0, normal=0.8),
    # tyre: a slick's rubber, satin where it is scrubbed
    "tyre_rubber": dict(set="tyre", uv="tyre", tile="tyre", color=(0.026, 0.026, 0.027), rough=1.0, metal=1.0,
                        normal=0.9),
    # cabin cloth
    "interior_seat_fabric": dict(set="fabric", uv="auto", tile="fabric", color=(0.040, 0.040, 0.044), rough=1.0,
                                 metal=1.0, normal=1.0, sheen=(0.6, 0.6)),
    "interior_seat_belt": dict(set="fabric", uv="auto", tile="belt", color=(0.0, 0.105, 0.115), rough=1.0, metal=1.0,
                               normal=0.7, sheen=(0.4, 0.5)),
    "steer_grip_alcantara": dict(set="alcantara", uv="box", tile="alcantara", color=(0.030, 0.030, 0.032), rough=1.0,
                                 metal=1.0, normal=0.7, sheen=(0.8, 0.45)),
    # brake disc: grey iron, lathe-finished pad track, darker unswept edges, faint heat tint
    "brake_disc_iron": dict(set="disc", uv="disc", color=None, rough=1.0, metal=1.0, normal=1.0),
    # the cabin's printed legends and its screens' pages: one picture each, laid on by planar projection (SHEETS).
    # map: a colour picture as it is; emit: an emissive one. The game redraws INT_DISPLAY (the wheel's screen) live
    "interior_legend_console": dict(map="legend_console.png", uv="sheet", color=(0.02, 0.02, 0.022), rough=0.42, metal=0.0),
    "steer_label_print": dict(map="legend_wheel.png", uv="sheet", color=(0.02, 0.02, 0.022), rough=0.5, metal=0.0),
    "INT_DISPLAY": dict(emit="display_wheel.png", uv="sheet", color=(0.004, 0.004, 0.005), rough=0.2, metal=0.0, emit_strength=1.6),
    "dash_lcd_page": dict(emit="display_dash.png", uv="sheet", color=(0.004, 0.004, 0.005), rough=0.2, metal=0.0, emit_strength=1.6),
    # the nose badge's field: LibreCorsa's mark (lc_gt3_v2.build_badge lays it; the picture is the brand's own icon)
    "nose_emblem": dict(map="nose_emblem.png", uv="sheet", color=(0.03, 0.035, 0.05), rough=0.18, metal=0.0),
    # plain values
    "trim_black_satin": dict(color=(0.022, 0.022, 0.024), rough=0.55, metal=0.0),
    # (no coat on the rims and callipers: the game takes any coated material for paint and gives it its satin
    # finish and flake; uncoated they keep these values)
    "rim_alloy_black": dict(color=(0.018, 0.018, 0.020), rough=0.42, metal=0.0),
    "hub_nut_alloy": dict(color=(0.58, 0.58, 0.60), rough=0.28, metal=1.0),
    "brake_caliper_teal": dict(color=(0.0, 0.105, 0.115), rough=0.30, metal=0.0),
    "exhaust_titanium": dict(color=(0.54, 0.50, 0.45), rough=0.32, metal=1.0),
    "interior_cage_steel": dict(color=(0.17, 0.175, 0.185), rough=0.45, metal=0.0),   # painted mid grey: dark from the front, pale from the rear, as the concept shows it
    # the game turns a glass-named material with metalness 1 (and no map) into a dielectric: 0.98 stays a mirror
    "mirror_glass": dict(color=(0.90, 0.90, 0.90), rough=0.02, metal=0.98),
}


# ---------------------------------------------------------------------------------------------------------------
# Node trees
# ---------------------------------------------------------------------------------------------------------------
def _image(stem, data):
    path = os.path.join(TEX_DIR, stem)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"[lc-gt3 materials] missing texture {path} (run textures/make_lc_gt3_textures.py)")
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "Non-Color" if data else "sRGB"
    return img


def _tex(nt, stem, data, loc, extension="REPEAT"):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = _image(stem, data)
    n.interpolation = "Linear"
    n.extension = extension
    n.location = loc
    n.label = stem
    return n


def _math(nt, op, a, b, loc):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = loc
    for i, v in enumerate((a, b)):
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n


def _fresh(m):
    """Clears a material's tree to an output and a Principled BSDF (keeping the material and its users)"""
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.location = (0, 0)
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    return nt, b


def _set(b, name, value):
    if name in b.inputs:
        b.inputs[name].default_value = value


def build_material(m, spec):
    """Writes `spec` (a SPECS entry) into material `m`'s node tree"""
    nt, b = _fresh(m)
    tset = SETS.get(spec.get("set"))
    rough, metal = spec.get("rough", 0.5), spec.get("metal", 0.0)
    color = spec.get("color")
    disc = spec.get("uv") == "disc"
    ext = "EXTEND" if disc else "REPEAT"
    if tset:
        # base colour: the map x a constant colour (glTF baseColorFactor) through a Multiply mix
        tc = _tex(nt, tset["color"], False, (-900, 300), ext)
        if color is None:
            nt.links.new(tc.outputs["Color"], b.inputs["Base Color"])
        else:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.location = (-500, 300)
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(tc.outputs["Color"], mix.inputs["A"])
            f = [min(1.0, c / tset["ref"]) for c in color]
            mix.inputs["B"].default_value = (*f, 1.0)
            nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
        # roughness (G) and metalness (B) of one map, each through a factor (glTF roughnessFactor / metallicFactor)
        to = _tex(nt, tset["orm"], True, (-900, 0), ext)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-600, 0)
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        g, bb = sep.outputs["Green"], sep.outputs["Blue"]
        if abs(rough - 1.0) > 1e-6:
            g = _math(nt, "MULTIPLY", g, float(rough), (-350, 50)).outputs[0]
        if abs(metal - 1.0) > 1e-6:
            bb = _math(nt, "MULTIPLY", bb, float(metal), (-350, -60)).outputs[0]
        nt.links.new(g, b.inputs["Roughness"])
        nt.links.new(bb, b.inputs["Metallic"])
        # normal
        tn = _tex(nt, tset["normal"], True, (-900, -300), ext)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-500, -300)
        nm.inputs["Strength"].default_value = spec.get("normal", 1.0)
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
        # anisotropy: the importer's own node pattern (io_scene_gltf2 KHR_materials_anisotropy), which the exporter
        # reads back as anisotropyTexture + strength, and Cycles renders with the UV tangent
        if spec.get("aniso") and "aniso" in tset:
            _anisotropy(nt, b, tset["aniso"], spec["aniso"])
    else:
        _set(b, "Base Color", (*color, 1.0))
        _set(b, "Roughness", rough)
        _set(b, "Metallic", metal)
    if spec.get("map"):
        tc = _tex(nt, spec["map"], False, (-500, 300), "EXTEND")
        nt.links.new(tc.outputs["Color"], b.inputs["Base Color"])
    if spec.get("emit"):
        te = _tex(nt, spec["emit"], False, (-500, -300), "EXTEND")
        nt.links.new(te.outputs["Color"], b.inputs["Emission Color"])
        _set(b, "Emission Strength", spec.get("emit_strength", 1.0))
    if spec.get("coat"):
        _set(b, "Coat Weight", spec["coat"])
        _set(b, "Coat Roughness", spec.get("coat_rough", 0.03))
        _set(b, "Coat IOR", 1.5)
    if spec.get("sheen"):
        w, r = spec["sheen"]
        _set(b, "Sheen Weight", w)
        _set(b, "Sheen Roughness", r)
        _set(b, "Sheen Tint", (1.0, 1.0, 1.0, 1.0))
    return m


def _anisotropy(nt, b, stem, strength):
    tan = nt.nodes.new("ShaderNodeTangent")
    tan.direction_type = "UV_MAP"
    tan.uv_map = "UVMap"
    tan.location = (-350, -650)
    nt.links.new(tan.outputs["Tangent"], b.inputs["Tangent"])
    ta = _tex(nt, stem, True, (-1500, -550))
    ma = nt.nodes.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = (2.0, 2.0, 1.0)
    ma.inputs[2].default_value = (-1.0, -1.0, 0.0)
    ma.location = (-1250, -550)
    nt.links.new(ta.outputs["Color"], ma.inputs[0])
    sx = nt.nodes.new("ShaderNodeSeparateXYZ")
    sx.location = (-1050, -550)
    nt.links.new(ma.outputs[0], sx.inputs[0])
    at = nt.nodes.new("ShaderNodeMath")
    at.operation = "ARCTAN2"
    at.location = (-850, -500)
    nt.links.new(sx.outputs["Y"], at.inputs[0])
    nt.links.new(sx.outputs["X"], at.inputs[1])
    add = _math(nt, "ADD", at.outputs[0], 0.0, (-650, -500))
    div = _math(nt, "DIVIDE", add.outputs[0], 2 * math.pi, (-450, -500))
    nt.links.new(div.outputs[0], b.inputs["Anisotropic Rotation"])
    mul = _math(nt, "MULTIPLY", sx.outputs["Z"], float(strength), (-450, -620))
    nt.links.new(mul.outputs[0], b.inputs["Anisotropic"])


def upgrade_materials(v1, pal, specs=None):
    """Rebuilds the palette's materials (and the grille insert v1 makes later, registered now so v1's `textured_mat`
    returns it) from SPECS. Lamps, glass and screens keep v1's values. Returns {name: material} of those changed."""
    specs = dict(SPECS, **(specs or {}))
    mats = {m.name: m for m in pal.values()}
    if "grille_mesh_insert" not in mats:
        g = v1.mat("grille_mesh_insert", (0.05, 0.05, 0.05))
        mats[g.name] = g
    done = {}
    for name, spec in specs.items():
        m = mats.get(name) or bpy.data.materials.get(name)
        if m is None:
            continue
        build_material(m, spec)
        done[name] = m
    return done


# ---------------------------------------------------------------------------------------------------------------
# UVs
# ---------------------------------------------------------------------------------------------------------------
AXES = np.eye(3)
SHARP_DEG = 40.0     # a crease this sharp (between face normals) starts a new patch
CAP_DOT = 0.7        # faces this square to a patch's axis are laid flat on their own


def uv_spec(name, specs=None):
    s = (specs or SPECS).get(name)
    if s and s.get("uv") == "sheet":
        return "sheet", name
    if not s or not s.get("set"):
        return None
    return s.get("uv", "auto"), TILE.get(s.get("tile")) if s.get("tile") else None


def add_uvs(objects, specs=None):
    """UVs for every face of a textured material on `objects` (meshes; others skipped), in the mesh's own frame at
    real-world scale. Call once the geometry is final (joined and placed), before export. Returns faces mapped per
    object name."""
    report = {}
    seen = set()
    for o in objects:
        if o is None or o.type != "MESH" or o.data.name in seen:
            continue
        seen.add(o.data.name)
        me = o.data
        modes = [uv_spec(m.name, specs) if m else None for m in me.materials]
        if not any(modes):
            continue
        scale = np.abs(np.array(o.matrix_world.to_scale()))
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        uvl = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for lp in f.loops:
                lp[uvl].uv = (0.0, 0.0)
        P = np.array([v.co[:] for v in bm.verts]) * scale
        by_mode = {}
        for f in bm.faces:
            md = modes[f.material_index] if f.material_index < len(modes) else None
            if md:
                by_mode.setdefault((md[0], md[1], f.material_index), []).append(f)
        n = 0
        for (mode, tile, _mi), faces in by_mode.items():
            if mode == "auto":
                _uv_auto(faces, P, uvl, tile)
            elif mode == "box":
                _uv_box(faces, P, uvl, tile)
            elif mode == "tyre":
                _uv_tyre(faces, P, uvl, tile)
            elif mode == "disc":
                _uv_disc(faces, P, uvl)
            elif mode == "sheet":
                _uv_sheet(faces, bm, o.matrix_world, P, uvl, SHEETS.get(tile))
            n += len(faces)
        bm.to_mesh(me)
        bm.free()
        # the exporter writes one TEXCOORD per UV layer: keep only the one the textures use
        for layer in list(me.uv_layers):
            if layer.name != me.uv_layers.active.name:
                me.uv_layers.remove(layer)
        report[o.name] = n
    return report


def _face_normals(faces):
    return np.array([f.normal[:] for f in faces])


def _box_uv(p, nrm):
    """Planar projection along the face normal's main axis, not mirrored seen from outside"""
    k = int(np.argmax(np.abs(nrm)))
    s = 1.0 if nrm[k] >= 0 else -1.0
    if k == 0:
        return s * p[..., 1], p[..., 2]
    if k == 1:
        return -s * p[..., 0], p[..., 2]
    return s * p[..., 0], p[..., 1]


def _uv_sheet(faces, bm, world, P, uvl, sheet):
    """The sheet's picture over the faces, by planar projection (faces of a sheet nobody placed keep (0, 0))"""
    if not sheet:
        return
    o, ex, ey, w, h, space = sheet
    o, ex, ey = (np.asarray(v, dtype=float) for v in (o, ex, ey))
    for f in faces:
        for lp in f.loops:
            p = np.array((world @ lp.vert.co)[:]) if space == "world" else P[lp.vert.index]
            d = p - o
            lp[uvl].uv = (0.5 + float(d.dot(ex)) / w, 0.5 + float(d.dot(ey)) / h)


def _uv_box(faces, P, uvl, tile):
    for f in faces:
        nrm = np.array(f.normal[:])
        idx = [lp.vert.index for lp in f.loops]
        u, v = _box_uv(P[idx], nrm)
        for lp, a, b in zip(f.loops, u, v):
            lp[uvl].uv = (a / tile, b / tile)


def _islands(faces):
    """Connected patches of `faces` (one material) across edges whose normals differ by less than SHARP_DEG"""
    fset = {f.index: k for k, f in enumerate(faces)}
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_lim = math.cos(math.radians(SHARP_DEG))
    for k, f in enumerate(faces):
        for e in f.edges:
            for g in e.link_faces:
                j = fset.get(g.index)
                if j is None or j <= k:
                    continue
                if f.normal.dot(g.normal) >= cos_lim:
                    a, b = find(k), find(j)
                    if a != b:
                        parent[a] = b
    groups = {}
    for k in range(len(faces)):
        groups.setdefault(find(k), []).append(faces[k])
    return list(groups.values())


def _uv_auto(faces, P, uvl, tile):
    for isl in _islands(faces):
        N = _face_normals(isl)
        area = np.array([f.calc_area() for f in isl]) + 1e-12
        # the axis the patch runs along: the one its normals are most square to (x first, then y, then z, on ties)
        score = (np.abs(N) * area[:, None]).sum(0) / area.sum()
        A_k = int(np.argmin(score + np.array([0.0, 0.02, 0.04])))
        A = AXES[A_k]
        caps = np.abs(N @ A) > CAP_DOT
        if caps.any():
            _uv_box([f for f, c in zip(isl, caps) if c], P, uvl, tile)
        rest = [f for f, c in zip(isl, caps) if not c]
        if not rest:
            continue
        Nr = N[~caps]
        # a patch whose normals go all the way round its axis (a closed ribbon) cannot lie flat in one piece: cut it
        # in two across its normals' directions, each half then an open strip
        b1, b2 = AXES[(A_k + 1) % 3], AXES[(A_k + 2) % 3]
        psi = np.arctan2(Nr @ b2, Nr @ b1)
        s = np.sort(psi)
        gaps = np.diff(np.r_[s, s[0] + 2 * np.pi])
        if gaps.max() < math.radians(60):
            mid = math.atan2(np.sin(psi).mean(), np.cos(psi).mean())
            half = np.cos(psi - mid) >= 0
            parts = [[f for f, h in zip(rest, half) if h], [f for f, h in zip(rest, half) if not h]]
            parts = [q for part in parts if part for q in _islands(part)]
        else:
            parts = [rest]
        for part in parts:
            _uv_sweep(part, P, uvl, tile, A)


def _uv_sweep(faces, P, uvl, tile, A):
    """Lays a patch flat: per face a frame (A along the face, and across it), then the vertices' (u, v) that best fit
    every face edge's offset in its face's frame (least squares, conjugate gradients)"""
    verts = sorted({lp.vert.index for f in faces for lp in f.loops})
    loc = {vi: k for k, vi in enumerate(verts)}
    nv = len(verts)
    ia, ib, du, dv = [], [], [], []
    frames = []
    for f in faces:
        nrm = np.array(f.normal[:])
        e = A - (A @ nrm) * nrm
        el = np.linalg.norm(e)
        if el < 1e-6:
            e = np.cross(nrm, [0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.cross(nrm, [1.0, 0.0, 0.0])
            el = np.linalg.norm(e)
        e = e / el
        d = np.cross(nrm, e)
        frames.append((e, d))
        idx = [lp.vert.index for lp in f.loops]
        for a, b in zip(idx, idx[1:] + idx[:1]):
            dp = P[b] - P[a]
            ia.append(loc[a])
            ib.append(loc[b])
            du.append(dp @ e)
            dv.append(dp @ d)
    ia, ib = np.array(ia), np.array(ib)
    rhs = np.stack([du, dv], 1)
    # start from the patch's mean frame projection (exact for a flat patch)
    e0 = np.mean([fr[0] for fr in frames], 0)
    e0 /= np.linalg.norm(e0) + 1e-12
    d0 = np.mean([fr[1] for fr in frames], 0)
    d0 -= (d0 @ e0) * e0
    d0 /= np.linalg.norm(d0) + 1e-12
    Pv = P[verts]
    X = np.stack([Pv @ e0, Pv @ d0], 1)
    X = _lsq_cg(X, ia, ib, rhs, nv)
    # anchor: the patch's centroid keeps its projected place (neighbouring patches line up roughly)
    X += (np.stack([Pv @ e0, Pv @ d0], 1).mean(0) - X.mean(0))
    for f in faces:
        for lp in f.loops:
            u, v = X[loc[lp.vert.index]]
            lp[uvl].uv = (u / tile, v / tile)


def _lsq_cg(X, ia, ib, rhs, nv, iters=3000, tol=1e-10):
    """min sum ||X[ib] - X[ia] - rhs||^2 by conjugate gradients on the normal equations (a graph Laplacian), Jacobi
    preconditioned; both columns at once"""
    deg = np.bincount(ia, minlength=nv) + np.bincount(ib, minlength=nv) + 1e-9

    def L(x):
        dd = x[ib] - x[ia]
        out = np.zeros_like(x)
        np.add.at(out, ib, dd)
        np.add.at(out, ia, -dd)
        return out + 1e-9 * x

    bvec = np.zeros_like(X)
    np.add.at(bvec, ib, rhs)
    np.add.at(bvec, ia, -rhs)
    x = X.copy()
    r = bvec - L(x)
    z = r / deg[:, None]
    p = z.copy()
    rz = (r * z).sum(0)
    b0 = np.sqrt((bvec ** 2).sum()) + 1e-12
    for _ in range(iters):
        Ap = L(p)
        alpha = rz / ((p * Ap).sum(0) + 1e-30)
        x += p * alpha
        r -= Ap * alpha
        if np.sqrt((r ** 2).sum()) < tol * b0:
            break
        z = r / deg[:, None]
        rz_new = (r * z).sum(0)
        p = z + p * (rz_new / (rz + 1e-30))
        rz = rz_new
    return x


def _axle_frame(Pf, axis_hint=None):
    """Centre and axle of a body of revolution's vertices (the axle: their least spread), and two axes across it"""
    c = Pf.mean(0)
    if axis_hint is None:
        w, V = np.linalg.eigh(np.cov((Pf - c).T))
        ax = V[:, 0]
    else:
        ax = axis_hint
    ax = ax / np.linalg.norm(ax)
    if ax[np.argmax(np.abs(ax))] < 0:
        ax = -ax
    t = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(ax, t)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(ax, b1)
    return c, ax, b1, b2


def _uv_tyre(faces, P, uvl, tile):
    vi = sorted({lp.vert.index for f in faces for lp in f.loops})
    c, ax, b1, b2 = _axle_frame(P[vi])
    Q = P[vi] - c
    rad = np.linalg.norm(Q - np.outer(Q @ ax, ax), axis=1)
    R = rad.max()
    around = max(1, round(2 * math.pi * R / tile))       # whole tiles round the tread: no seam
    r_mid = 0.5 * (R + rad.min())
    around_side = max(1, round(2 * math.pi * r_mid / tile))
    for f in faces:
        idx = [lp.vert.index for lp in f.loops]
        q = P[idx] - c
        a = q @ ax
        rv = q - np.outer(a, ax)
        th = np.arctan2(rv @ b2, rv @ b1)
        th = np.where(th - th[0] > math.pi, th - 2 * math.pi, np.where(th - th[0] < -math.pi, th + 2 * math.pi, th))
        side = abs(np.array(f.normal[:]) @ ax) > 0.6
        # tread: across it; sidewall: up it (round it at the sidewall's mid radius, whole tiles too)
        u = th / (2 * math.pi) * (around_side if side else around)
        v = (np.linalg.norm(rv, axis=1) if side else a) / tile
        for lp, uu, vv in zip(f.loops, u, v):
            lp[uvl].uv = (float(uu), float(vv))


def _uv_disc(faces, P, uvl):
    N = _face_normals(faces)
    area = np.array([f.calc_area() for f in faces])
    M = (N * area[:, None]).T @ N
    w, V = np.linalg.eigh(M)
    ax = V[:, -1]
    vi = sorted({lp.vert.index for f in faces for lp in f.loops})
    c, ax, b1, b2 = _axle_frame(P[vi], ax)
    a_all = (P[vi] - c) @ ax
    a0, a1 = a_all.min(), a_all.max()
    Q = P[vi] - c
    k = DISC_R_OUT / max(np.linalg.norm(Q - np.outer(a_all, ax), axis=1).max(), 1e-6)  # 1.0 on a 380 mm disc
    inset = 0.004
    for f, nrm in zip(faces, N):
        idx = [lp.vert.index for lp in f.loops]
        q = P[idx] - c
        if abs(nrm @ ax) > 0.7:
            u = 0.5 + k * (q @ b1) / DISC_SPAN_M
            v = 0.5 + k * (q @ b2) / DISC_SPAN_M
        else:
            # a rim face seen edge on: across its own angle, and across the disc's thickness, into the corner square
            th = np.arctan2(q @ b2, q @ b1)
            th = np.where(th - th[0] > math.pi, th - 2 * math.pi, np.where(th - th[0] < -math.pi, th + 2 * math.pi, th))
            span = th.max() - th.min()
            uf = (th - th.min()) / (span if span > 1e-9 else 1.0)
            vf = ((q @ ax) - a0) / max(a1 - a0, 1e-9)
            u = inset + uf * (DISC_CORNER - 2 * inset)
            v = inset + vf * (DISC_CORNER - 2 * inset)
        for lp, uu, vv in zip(f.loops, u, v):
            lp[uvl].uv = (float(uu), float(vv))


# ---------------------------------------------------------------------------------------------------------------
# Checking the GLB
# ---------------------------------------------------------------------------------------------------------------
def check_glb(path):
    """What the GLB carries: its size, images (embedded, mime, bytes), each material's textures and extensions, and
    which meshes have UVs"""
    with open(path, "rb") as fh:
        data = fh.read()
    jlen = struct.unpack_from("<I", data, 12)[0]
    j = json.loads(data[20:20 + jlen])
    images = []
    for im in j.get("images", []):
        bv = j["bufferViews"][im["bufferView"]] if "bufferView" in im else None
        images.append({"name": im.get("name"), "mime": im.get("mimeType"), "embedded": bv is not None,
                       "bytes": bv["byteLength"] if bv else 0})
    tex_names = []
    for t in j.get("textures", []):
        src = t.get("source")
        if src is None:
            src = t.get("extensions", {}).get("EXT_texture_webp", {}).get("source")
        tex_names.append(j["images"][src].get("name") if src is not None else None)

    def tex_of(info):
        return tex_names[info["index"]] if info and "index" in info else None

    mats = {}
    for m in j.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        e = {
            "baseColor": tex_of(pbr.get("baseColorTexture")),
            "metalRough": tex_of(pbr.get("metallicRoughnessTexture")),
            "normal": tex_of(m.get("normalTexture")),
            "emissive": tex_of(m.get("emissiveTexture")),
            "factors": {k: pbr[k] for k in ("baseColorFactor", "metallicFactor", "roughnessFactor") if k in pbr},
            "extensions": {k: {kk: (tex_of(vv) if isinstance(vv, dict) and "index" in vv else vv) for kk, vv in v.items()}
                           for k, v in m.get("extensions", {}).items()},
        }
        if "normalTexture" in m:
            e["normalScale"] = m["normalTexture"].get("scale", 1.0)
        mats[m["name"]] = {k: v for k, v in e.items() if v not in (None, {}, [])}
    uv = sorted({me["name"] for me in j.get("meshes", []) for p in me["primitives"] if "TEXCOORD_0" in p["attributes"]})
    # a texture of ours the exporter re-encoded (its bytes differ from the file's): a channel was not where glTF wants it
    reencoded = []
    for im in images:
        for ext in (".jpg", ".png"):
            src = os.path.join(TEX_DIR, (im["name"] or "") + ext)
            if os.path.isfile(src) and os.path.getsize(src) != im["bytes"]:
                reencoded.append(im["name"])
    return {"bytes": len(data), "images": images, "image_bytes": sum(i["bytes"] for i in images), "reencoded": reencoded,
            "extensionsUsed": j.get("extensionsUsed", []), "extensionsRequired": j.get("extensionsRequired", []),
            "materials": mats, "meshes_with_uv": uv}
