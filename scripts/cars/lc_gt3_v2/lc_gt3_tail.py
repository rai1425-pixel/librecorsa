"""LC-GT3 v2 tail: the light ring, its grille and the rain light, matched to concept 03's rear view.

    import lc_gt3_tail as T
    shell, outline, ring3 = T.build_tail(v1, K, shell, pal, parts, cam_rear, rings["rear"])

The ring's centre line traced on the concept (rings.json, "rear") is cast onto the shell through the rear camera and
made symmetric (each side weighted by how squarely the camera sees it). Round that line:
  - the body is opened `cut` outside it (a prism along y, its walls and floor in satin black);
  - a slim satin-black bezel fills the opening's edge: an outer rim just under the paint behind a shut line, a
    channel, an inner rim that stands between the light and the opening, then a tunnel wall down to the grille;
  - the light guide lies in the channel: a bar with chamfered shoulders and a raised centre rib, its crown below the
    rims (so the rims shade the grille from it);
  - the grille is set back in the tunnel and follows the tail's curve in plan: expanded-metal strands (real
    geometry, diamonds `lwd` x `swd`) in front of a fine mesh screen (the textured `grille_mesh_insert`);
  - the rain light (FIA Appendix J Art. 257A) is a slim bar of LED cells in a housing on the tunnel's floor, on the
    centre line.

Returns the shell (cut anew), the centre line as an (x, z) outline (counter-clockwise seen from behind, starting at
its -x end) and the same line on the body in 3D. `LAST` keeps the other outlines for whoever paints round the ring.
Frame: +X the car's left, +Z up, nose toward -Y; metres. Original geometry: no logos, no text.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

P = dict(
    n=168,                 # points round the ring
    smooth=0.009,          # the traced line is smoothed along its length by this much (the trace is a pixel wide)
    # the section across the ring; offsets from the centre line, outward positive; depths below the body's surface
    guide_half=0.0065,     # the light guide: 13 mm wide
    clear=0.0007,          # ... and its clearance to the channel's walls
    rim_out=0.0040, rim_in=0.0080,   # the bezel's rims either side of the channel
    shut=0.0012,           # the shut line between the body and the bezel
    rim_depth=0.0010,      # the rims' tops, below the body's surface
    channel=0.0090,        # the channel's floor
    crown=0.0019, shoulder=0.0036,   # the guide's centre rib and its shoulders
    # the grille
    tunnel=0.0035,         # the tunnel wall's draft: this much further in at the grille than at the inner rim
    setback=0.052,         # the strands, behind the body's surface along the ring
    screen=0.032,          # the fine screen, behind the strands
    lwd=0.036, swd=0.0225,  # the diamonds: long way (across the car) and short way
    strand=0.0034, ridge=0.0016,   # a strand's width and the height of its ridge
    seg=0.07,              # strands are cut this long, to follow the grille's curve
    # the rain light
    rain=dict(half=0.082, height=0.022, lens_half=0.072, lens_h=0.011, cells=6, gap=0.0022, front=0.016, sink=0.004),
)

LAST = {}


# ---------------------------------------------------------------------------------------------------------------
# The ring's line
# ---------------------------------------------------------------------------------------------------------------
def _closed_resample(Q, n, extra=None):
    """A closed polyline resampled to n points evenly along its length (and `extra` values carried along)"""
    Q = np.asarray(Q, float)
    C = np.vstack([Q, Q[:1]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    out = np.stack([np.interp(t, s, C[:, k]) for k in range(Q.shape[1])], axis=1)
    if extra is None:
        return out
    e = np.r_[np.asarray(extra, float), extra[0]]
    return out, np.interp(t, s, e)


def _smooth_closed(Q, sigma_pts):
    if sigma_pts <= 0.05:
        return Q
    r = int(math.ceil(3 * sigma_pts))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    out = np.empty_like(Q)
    for c in range(Q.shape[1]):
        out[:, c] = np.convolve(np.r_[Q[-r:, c], Q[:, c], Q[:r, c]], k, "same")[r:-r]
    return out


def _nearest(A, B):
    """For each point of A the index of the nearest point of B"""
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def ring_line(V2, K, cam, ring, bvh, n, smooth):
    """The traced centre line cast onto the shell, as a symmetric (x, z) loop of n points. The camera stands to one
    side: each side's hits count by how squarely it sees the surface there, so the end turned away from it follows
    the end turned towards it."""
    px = V2.ring_centre_px(ring, 240)
    eye = cam.matrix_world.translation.copy()
    pts, wts = [], []
    for u, v in px:
        d = K.ray_dir(cam, u, v)
        loc, nor, _i, _d = bvh.ray_cast(eye, d, 30.0)
        if loc is None:
            continue
        pts.append((loc[0], loc[2]))
        wts.append(max(0.08, abs(Vector(nor).normalized().dot(Vector(d).normalized()))) ** 4)
    A, W = _closed_resample(np.array(pts), 480, np.array(wts))
    B = A * np.array([-1.0, 1.0])
    j = _nearest(A, B)
    M = (A * W[:, None] + B[j] * W[j, None]) / (W + W[j])[:, None]
    # exactly symmetric: the +x half from the top's centre to the bottom's, and its mirror image
    M = 0.5 * (M + (M * np.array([-1.0, 1.0]))[_nearest(M, M * np.array([-1.0, 1.0]))])
    step = np.linalg.norm(np.diff(np.vstack([M, M[:1]]), axis=0), axis=1).mean()
    M = _smooth_closed(M, smooth / step)
    area = 0.5 * np.sum(M[:, 0] * np.roll(M[:, 1], -1) - np.roll(M[:, 0], -1) * M[:, 1])
    if area < 0:
        M = M[::-1]
    zc = M[:, 1].mean()
    k = int(np.argmax(np.where(M[:, 1] > zc, -np.abs(M[:, 0]), -9.0)))    # the top's centre
    M = np.roll(M, -k, axis=0)
    half, cross = [], []
    for a, b in zip(M, np.roll(M, -1, axis=0)):
        if a[0] <= 0.0:
            half.append(a)
        if (a[0] <= 0.0) != (b[0] <= 0.0) or (a[0] == 0.0):
            t = a[0] / (a[0] - b[0]) if a[0] != b[0] else 0.0
            cross.append(a[1] + (b[1] - a[1]) * t)
    half = np.array(half)                      # counter-clockwise from the top: the -x side, top to bottom
    half = half[np.abs(half[:, 0]) > 1e-4]
    top, bottom = max(cross), min(cross)
    line = np.vstack([[0.0, top], half, [0.0, bottom]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    m = n // 2
    t = np.linspace(0.0, s[-1], m + 1)
    H = np.c_[np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])]
    H[0, 0] = H[-1, 0] = 0.0
    loop = np.vstack([H, (H[-2:0:-1]) * np.array([-1.0, 1.0])])   # top, down the -x side, bottom, up the +x side
    return np.roll(loop, -(m // 2), axis=0)    # from the -x end, as the v1 outlines


def reprojection(cam, ring3, px, res=(1376, 768)):
    """Mean and largest distance, in the concept's pixels, between the traced line and the built one seen through
    the camera (both ways)"""
    inv = cam.matrix_world.inverted()
    f = cam.data.lens / cam.data.sensor_width * res[0]
    uv = []
    for p in ring3:
        c = inv @ Vector(p)
        uv.append((res[0] / 2 + f * c.x / -c.z, res[1] / 2 - f * c.y / -c.z))
    uv = np.array(uv)
    a = np.sqrt(((uv[:, None, :] - px[None, :, :]) ** 2).sum(-1))
    return dict(built_to_trace=(float(a.min(1).mean()), float(a.min(1).max())),
                trace_to_built=(float(a.min(0).mean()), float(a.min(0).max()))), uv


# ---------------------------------------------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------------------------------------------
def _normals(loop):
    """Unit outward normals of a counter-clockwise closed (x, z) loop"""
    t = np.roll(loop, -1, axis=0) - np.roll(loop, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.c_[t[:, 1], -t[:, 0]]


def _mesh(v1, name, verts, faces, material, smooth=None, facing=None, weld=True):
    o = v1.mesh_from(name, verts, faces, material)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    if weld:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if facing is not None:
        # an open sheet: recalc only makes it consistent; turn it to face `facing`
        tot = Vector((0.0, 0.0, 0.0))
        for f in bm.faces:
            tot += f.normal * f.calc_area()
        if tot.dot(Vector(facing)) < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    if smooth:
        v1.shade_smooth(o, smooth)
    return o


def sweep(v1, name, sections, material, closed_section, smooth=35, facing=None):
    """A loft round the ring: `sections` is (points round the ring) x (points of the section) x 3"""
    S = np.asarray(sections, float)
    n, m = S.shape[:2]
    verts = S.reshape(-1, 3)
    faces = []
    for i in range(n):
        i2 = (i + 1) % n
        for j in range(m if closed_section else m - 1):
            j2 = (j + 1) % m
            faces.append((i * m + j, i * m + j2, i2 * m + j2, i2 * m + j))
    return _mesh(v1, name, verts, faces, material, smooth, facing)


def _spans(poly, slope, z0, lo=-2.0, hi=2.0):
    """Where the line z = z0 + slope * x lies inside the closed (x, z) polygon: [(x_a, x_b), ...]"""
    a, b = poly, np.roll(poly, -1, axis=0)
    fa, fb = a[:, 1] - z0 - slope * a[:, 0], b[:, 1] - z0 - slope * b[:, 0]
    hit = (fa <= 0) != (fb <= 0)
    t = fa[hit] / (fa[hit] - fb[hit])
    xs = np.sort(a[hit, 0] + (b[hit, 0] - a[hit, 0]) * t)
    return [(xs[k], xs[k + 1]) for k in range(0, len(xs) - 1, 2) if xs[k + 1] - xs[k] > 1e-4]


def expanded_metal(v1, name, clip, y_at, material, p):
    """Expanded-metal mesh in the (x, z) polygon `clip`, on the surface y = y_at(x): two families of strands crossing
    in diamonds `lwd` across by `swd` high, each a low roof section (two faces towards +y)"""
    slope = p["swd"] / p["lwd"]
    ln = math.hypot(1.0, slope)
    w = p["strand"] / 2
    verts, faces = [], []
    zmin, zmax = clip[:, 1].min(), clip[:, 1].max()
    xspan = np.abs(clip[:, 0]).max()
    for sgn in (1.0, -1.0):
        sl = sgn * slope
        # in-plane normal of the strand, and the families offset by half a diamond so they cross at the nodes
        nx, nz = -sl / ln, 1.0 / ln
        k0 = int(math.floor((zmin - slope * xspan) / p["swd"])) - 1
        k1 = int(math.ceil((zmax + slope * xspan) / p["swd"])) + 1
        for k in range(k0, k1 + 1):
            z0 = k * p["swd"]
            for xa, xb in _spans(clip, sl, z0):
                cnt = max(1, int(math.ceil((xb - xa) * ln / p["seg"])))
                base = len(verts)
                for x in np.linspace(xa, xb, cnt + 1):
                    z = z0 + sl * x
                    y = y_at(x)
                    verts += [(x - nx * w, y, z - nz * w), (x, y + p["ridge"], z), (x + nx * w, y, z + nz * w)]
                for c in range(cnt):
                    a = base + 3 * c
                    faces += [(a, a + 3, a + 4, a + 1), (a + 1, a + 4, a + 5, a + 2)]
    return _mesh(v1, name, verts, faces, material, None, facing=(0, 1, 0), weld=False)


def screen_panel(v1, name, clip, y_at, material, step=0.05):
    """A sheet over the (x, z) polygon `clip` on the surface y = y_at(x), in vertical strips"""
    x0, x1 = clip[:, 0].min(), clip[:, 0].max()
    xs = np.linspace(x0 + 1e-4, x1 - 1e-4, max(4, int((x1 - x0) / step)) | 1)
    a, b = clip, np.roll(clip, -1, axis=0)
    verts, faces = [], []
    for x in xs:
        hit = (a[:, 0] <= x) != (b[:, 0] <= x)
        t = (x - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
        zs = a[hit, 1] + (b[hit, 1] - a[hit, 1]) * t
        verts += [(x, y_at(x), zs.min()), (x, y_at(x), zs.max())]
    for i in range(len(xs) - 1):
        faces.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
    return _mesh(v1, name, verts, faces, material, 40, facing=(0, 1, 0))


# ---------------------------------------------------------------------------------------------------------------
# The tail
# ---------------------------------------------------------------------------------------------------------------
def build_tail(v1, K, shell, pal, parts, cam, ring, p=P):
    import lc_gt3_v2 as V2
    bvh = BVHTree.FromObject(shell, bpy.context.evaluated_depsgraph_get())
    n = p["n"]
    outline = ring_line(V2, K, cam, ring, bvh, n, p["smooth"])
    N = _normals(outline)
    probe = v1.Probe(shell)

    def surf(pts, fallback):
        ys = []
        for (u, v), fb in zip(pts, fallback):
            loc, _n = probe.surface("y", float(u), float(v), from_hi=True)
            ys.append(float(loc[1]) if loc is not None and loc[1] > fb - 0.08 else fb)
        return np.array(ys)

    gh, cl = p["guide_half"], p["clear"]
    ch = gh + cl                                   # the channel's half width
    cut = ch + p["rim_out"] + p["shut"]            # the body's opening
    inner = ch + p["rim_in"]                       # the inner rim's edge
    y0 = surf(outline, np.full(n, float(v1.TAIL_Y) - 0.03))
    y_out = surf(outline + N * cut, y0)
    y_in = surf(outline - N * inner, y0)
    ring3 = np.c_[outline[:, 0], y0 + 0.001, outline[:, 1]]

    def Y(d):
        """The body's surface (as it was before the cut) across the ring, at offset d from the centre line"""
        if d >= 0:
            return y0 + (y_out - y0) * min(1.3, d / cut)
        return y0 + (y_in - y0) * min(1.3, -d / inner)

    # the grille's surface: the tail's own curve in plan, set back
    xs = outline[:, 0]
    A = np.c_[np.ones(n), xs ** 2, xs ** 4]
    coef = np.linalg.lstsq(A, y0, rcond=None)[0]
    over = float((y0 - A @ coef).min())            # the fit must not come in front of the body anywhere

    def plan(x):
        return coef[0] + coef[1] * x * x + coef[2] * x ** 4 + min(0.0, over)

    def y_strands(x):
        return plan(x) - p["setback"]

    def y_screen(x):
        return plan(x) - p["setback"] - p["screen"]

    # the opening in the body: walls and floor satin black, the floor behind the screen
    cut_poly = outline + N * cut
    floor = min(y_screen(x) for x in np.linspace(0.0, np.abs(xs).max(), 9)) - 0.012
    shell = v1.recess(shell, cut_poly, "y", floor, float(y0.max()) + 0.4, pal["black"])

    def pts(profile):
        """(offset, depth) pairs to section points round the ring"""
        out = np.zeros((n, len(profile), 3))
        for j, (d, t) in enumerate(profile):
            q = outline + N * d
            out[:, j, 0], out[:, j, 1], out[:, j, 2] = q[:, 0], Y(d) - t, q[:, 1]
        return out

    # the bezel: from behind the body's edge, the outer rim, the channel, the inner rim, the tunnel wall
    rd, cf = p["rim_depth"], p["channel"]
    e_out = cut - p["shut"]
    bezel = pts([
        (cut + 0.003, 0.0075), (e_out, 0.0075), (e_out, rd + 0.0009), (e_out - 0.0009, rd),
        (ch + 0.0008, rd), (ch, rd + 0.0008), (ch, cf), (-ch, cf), (-ch, rd + 0.0008), (-ch - 0.0008, rd),
        (-inner + 0.0016, rd), (-inner + 0.0005, rd + 0.0006), (-inner, rd + 0.0020), (-inner - 0.0006, rd + 0.0080),
    ])
    q = outline - N * (inner + p["tunnel"])
    wall_end = np.c_[q[:, 0], [y_screen(x) - 0.002 for x in q[:, 0]], q[:, 1]]
    bezel = np.concatenate([bezel, wall_end[:, None, :]], axis=1)
    parts.append(sweep(v1, "rear_light_bezel", bezel, pal["black"], False, 30, facing=(0, 1, 0)))

    # the light guide in the channel
    cr, sh = p["crown"], p["shoulder"]
    guide = pts([
        (gh, cf + 0.0005), (gh, sh + 0.0018), (gh - 0.0018, sh), (0.0030, sh), (0.0019, cr), (-0.0019, cr),
        (-0.0030, sh), (-gh + 0.0018, sh), (-gh, sh + 0.0018), (-gh, cf + 0.0005),
    ])
    parts.append(sweep(v1, "rear_led_ring", guide, pal["light_rear"], True, 50))

    # the grille: strands in front of the fine screen, both a little larger than the tunnel so their edges are behind
    # its wall
    clip = outline - N * (inner + p["tunnel"] - 0.004)
    grille = v1.textured_mat("grille_mesh_insert", v1.mesh_texture())
    # (bare steel strands: the concept's mesh reads pale against the dark behind it)
    steel = v1.mat("grille_mesh_steel", (0.30, 0.30, 0.31), metallic=1.0, rough=0.5)
    parts.append(expanded_metal(v1, "grille_rear_strands", clip, y_strands, steel, p))
    parts.append(screen_panel(v1, "grille_rear", clip, y_screen, grille))

    # the rain light: a housing standing on the tunnel's floor on the centre line, LED cells across its face
    r = p["rain"]
    tunnel_in = outline - N * (inner + p["tunnel"] * 0.4)
    low = tunnel_in[(np.abs(tunnel_in[:, 0]) < r["half"] + 0.01) & (tunnel_in[:, 1] < outline[:, 1].mean())]
    zb = float(low[:, 1].min()) - r["sink"]
    zt = float(low[:, 1].max()) + r["height"]
    yf = float(Y(0.0)[np.argmin(np.abs(outline[:, 0]) + (outline[:, 1] > outline[:, 1].mean()))]) - r["front"]
    yb = y_screen(0.0)
    body = v1.rounded_poly([(-r["half"], zb), (r["half"], zb), (r["half"] - 0.008, zt), (-r["half"] + 0.008, zt)], 0.006, 4)
    parts.append(v1.prism_solid(body, "y", yb, yf, pal["black"], "rain_light_housing"))
    zc = zt - 0.0045 - r["lens_h"] / 2
    cw = (2 * r["lens_half"] - (r["cells"] - 1) * r["gap"]) / r["cells"]
    for c in range(r["cells"]):
        x = -r["lens_half"] + cw / 2 + c * (cw + r["gap"])
        parts.append(v1.box("rain_light", (x, yf + 0.0008, zc), (cw, 0.004, r["lens_h"]), pal.get("rain_lens", pal["light_rain"]), bevel=0.0012))

    px = V2.ring_centre_px(ring, 240)
    err, _uv = reprojection(cam, ring3, px)
    LAST.clear()
    LAST.update(outline=outline, ring3=ring3, cut=cut_poly, cut_offset=cut, inner_offset=inner, reprojection=err,
                x_half=float(np.abs(xs).max()), z=(float(outline[:, 1].min()), float(outline[:, 1].max())))
    print(f"[lc-gt3] tail ring: half width {LAST['x_half']:.3f}, z {LAST['z'][0]:.3f}..{LAST['z'][1]:.3f}, opening {cut * 1000:.1f} mm "
          f"outside the centre line; through the rear camera (px mean, max): built to trace {err['built_to_trace'][0]:.1f}, "
          f"{err['built_to_trace'][1]:.1f}; trace to built {err['trace_to_built'][0]:.1f}, {err['trace_to_built'][1]:.1f}")
    return shell, outline, ring3
