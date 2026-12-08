"""LC-GT3 v2 rear aero, placed to concept 03's rear view: the diffuser (two groups of fins either side of a lower,
finless centre section, its outer walls splayed and tucked forward under the bumper's corners)
and the rear wing (main plane, end plates with a cut-away lower rear corner, swan-neck pylons hooked over the leading
edge onto the upper surface).

    import lc_gt3_rear_aero as RA
    RA.build_rear_aero(v1, pal, parts, probe)

`v1` is build_lc_gt3_body (helpers), `probe` a v1.Probe of the finished shell (the deck under the pylons and the
bumper's underside over the diffuser's walls are read from it; without a hit the numbers in P stand in).
Frame: +X the car's left, +Z up, nose toward -Y; metres. Original geometry: no logos, no text.
"""
import math

import bmesh
import numpy as np

P = dict(
    diffuser=dict(
        y0=1.60, z0=0.085,        # where the ramp leaves the flat floor
        y_front=1.70,             # the first station that is modelled (ahead of it the ramp hugs the floor)
        y1=2.07, z_te=0.342,      # trailing edge of the outer tunnels: 90 mm behind the bumper's face
        y_kick=1.95, z_kick=0.226, ramp_exp=2.0,   # the ramp under the shell's own underside, as far as the bumper's face
        kick_exp=2.4,             # ... behind which it kicks up and levels out
        thick=0.022,              # the roof's thickness, seen as the lip along its trailing edge
        centre_half=0.23,         # the centre section between the two groups
        centre_drop=0.038,        # ... its trailing edge is this much lower than the tunnels'
        fins=(0.23, 0.36, 0.495),  # fins of each group (the first closes the step to the centre section)
        fin_thick=0.010, fin_bevel=0.0025,
        fin_front=1.74, z_low=0.084, rear_rise=0.006, corner_r=0.045, rake=0.035,
        wall_top=0.63,            # the outer wall where it meets the roof's trailing edge
        wall_bottom=0.66,         # ... and its foot there: the wall flares out (wall_flare_exp: how late)
        wall_front=(0.63, 1.88),   # (x, y) of its front end: under the bumper, just ahead of its rear face (straight: no flare)
        roof_tuck=0.13,           # ahead of the wall the roof's outer edge is this much further in
        wall_tuck=0.22,           # the wall's lower edge climbs into the body's underside over this much of its length
        wall_thick=0.012, wall_low=0.088, wall_flare_exp=2.2,
    ),
    wing=dict(
        chord=0.30, aoa=9.0, le_y=1.94, le_z=1.12, half=0.885, foil="6412",
        gurney=0.010,
        plate=dict(thick=0.010, bevel=0.0025, front=0.018, rear=0.030, above_le=0.075, above_te=0.058,
                   below_le=0.078, below_te=0.045, corner=0.032, scallop=0.012),
        neck=dict(x=0.33, foot_y=1.80, foot_len=0.18, deck_z=0.94, thick=0.014, bevel=0.0035, chord=0.11,
                  rise=0.072, land=0.04, tail=0.235),
    ),
)


# ---------------------------------------------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------------------------------------------
def _finish(v1, name, verts, faces, material, smooth=None):
    o = v1.mesh_from(name, verts, faces, material)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    if smooth:
        v1.shade_smooth(o, smooth)
    return o


def _resample(loop, step):
    """A closed 2D loop with points no further apart than `step` and none closer than a third of it"""
    p = np.asarray(loop, float)
    out = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        d = np.linalg.norm(b - a)
        if out and np.linalg.norm(a - out[-1]) < step / 3:
            continue
        out.append(a)
        k = int(d // step)
        for i in range(1, k + 1):
            if d - i * d / (k + 1) > step / 3:
                out.append(a + (b - a) * i / (k + 1))
    return np.array(out)


def _inset(loop, d):
    """The loop moved `d` inward along each point's averaged normal"""
    p = np.asarray(loop, float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    a, b = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    e0, e1 = p - a, b - p
    e0 /= np.maximum(np.linalg.norm(e0, axis=1, keepdims=True), 1e-9)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    t = e0 + e1
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1) * (1.0 if area > 0 else -1.0)   # inward
    # a mitre at corners, limited so that tight corners do not spike
    c = np.clip(np.sum(e0 * e1, axis=1), -1.0, 1.0)
    m = 1.0 / np.maximum(np.sqrt((1.0 + c) / 2.0), 0.6)
    return p + n * (d * m)[:, None]


def plate(v1, name, outline, x, thick, bevel, material):
    """A flat plate in the car's y-z plane at `x`: `outline` is its (y, z) silhouette; every edge is chamfered"""
    rim = np.asarray(outline, float)
    face = _inset(rim, bevel)
    n = len(rim)
    h = thick / 2
    verts = ([(x - h, y, z) for y, z in face] + [(x - h + bevel, y, z) for y, z in rim]
             + [(x + h - bevel, y, z) for y, z in rim] + [(x + h, y, z) for y, z in face])
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(3 * n, 4 * n))]
    for k in range(3):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    return _finish(v1, name, verts, faces, material)


def skin(v1, name, top, bottom, thick, bevel, material, rows=6, bulge=0.0, smooth=40):
    """A curved plate between two 3D edges (`top` and `bottom`: matching rows of (x, y, z) from front to rear),
    `thick` across the car, its outline chamfered. `bulge` bows it outward between the two edges."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    n = len(top)
    grid = np.zeros((n, rows + 1, 3))
    for r in range(rows + 1):
        t = r / rows
        grid[:, r] = top * (1 - t) + bottom * t
        grid[:, r, 0] += bulge * math.sin(math.pi * t) * np.sign(top[:, 0])
    # the outline, in order, and each of its points' outward direction in the plate's own surface
    ring = [(i, 0) for i in range(n)] + [(n - 1, r) for r in range(1, rows + 1)] \
        + [(i, rows) for i in range(n - 2, -1, -1)] + [(0, r) for r in range(rows - 1, 0, -1)]
    pts = np.array([grid[i, r] for i, r in ring])
    centre = grid.reshape(-1, 3).mean(axis=0)
    a, b = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
    tang = b - a
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    out = np.cross(tang, np.array([1.0, 0.0, 0.0]))
    out[:, 0] = 0.0
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    flip = np.sum(out * (pts - centre), axis=1) < 0
    out[flip] *= -1
    h = thick / 2
    verts, faces = [], []
    idx = {}
    for side in (-1, 1):
        for i in range(n):
            for r in range(rows + 1):
                idx[(side, i, r)] = len(verts)
                v = grid[i, r]
                verts.append((v[0] + side * h, v[1], v[2]))
        for i in range(n - 1):
            for r in range(rows):
                faces.append((idx[(side, i, r)], idx[(side, i + 1, r)], idx[(side, i + 1, r + 1)], idx[(side, i, r + 1)]))
    m = len(ring)
    edge = {}
    for side in (-1, 1):
        for k in range(m):
            edge[(side, k)] = len(verts)
            v = pts[k] + out[k] * bevel
            verts.append((v[0] + side * (h - bevel), v[1], v[2]))
    for k in range(m):
        k2 = (k + 1) % m
        for side in (-1, 1):
            faces.append((idx[(side,) + ring[k]], idx[(side,) + ring[k2]], edge[(side, k2)], edge[(side, k)]))
        faces.append((edge[(-1, k)], edge[(-1, k2)], edge[(1, k2)], edge[(1, k)]))
    return _finish(v1, name, verts, faces, material, smooth)


def _disc(v1, name, centre, r, h, side, material, segs=12):
    """A small round fastener head standing `h` proud along `side` * x"""
    o = v1.revolve(name, [(0.0, 0.0), (0.0, r * 0.6), (h, r * 0.6), (h, 0.0)], segs, material)
    o.location = centre
    o.rotation_euler = (0.0, 0.0, 0.0 if side > 0 else math.pi)
    return o


def _under(probe, x, y, default=None):
    """The shell's underside at (x, y), if it is the tail's own (not the deck seen through an opening)"""
    if probe is None:
        return default
    loc, _n = probe.surface("z", x, y, from_hi=False)
    if loc is None or loc[2] > 0.45:
        return default
    return float(loc[2])


def _deck(probe, x, y, default):
    if probe is None:
        return default
    loc, _n = probe.surface("z", x, y, from_hi=True)
    return float(loc[2]) if loc is not None and loc[2] > 0.6 else default


# ---------------------------------------------------------------------------------------------------------------
# Diffuser
# ---------------------------------------------------------------------------------------------------------------
def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def build_diffuser(v1, pal, parts, probe, d=P["diffuser"]):
    y0, y1, yf = d["y0"], d["y1"], d["y_front"]
    carbon = pal["carbon"]

    def ramp(y):
        """The roof's top surface: it climbs just under the shell's own underside, then kicks up behind the bumper's
        face and levels out into the shelf that carries the lip"""
        base = d["z0"] + (d["z_kick"] - d["z0"]) * max(0.0, (y - y0) / (d["y_kick"] - y0)) ** d["ramp_exp"]
        if y <= d["y_kick"]:
            return base
        t = min(1.0, (y - d["y_kick"]) / (y1 - d["y_kick"]))
        return d["z_kick"] + (d["z_te"] - d["z_kick"]) * (1 - (1 - t) ** d["kick_exp"])

    def ramp_centre(y):
        return ramp(y) - d["centre_drop"] * _smooth((y - (d["y_kick"] - 0.02)) / 0.07)

    def thick(y):
        return d["thick"] * (0.35 + 0.65 * _smooth((y - yf) / 0.15))

    xw, yw = d["wall_front"]

    def wall_top_x(y):
        """The outer wall's upper edge in plan: straight back from the roof's corner, flaring out to the bumper's
        corner at its front"""
        t = min(1.0, max(0.0, (y1 - 0.06 - y) / (y1 - 0.06 - yw)))
        return d["wall_top"] + (xw - d["wall_top"]) * t ** 1.6

    def wall_bottom_x(y):
        t = min(1.0, max(0.0, (y1 - y) / (y1 - yw)))
        return d["wall_bottom"] + (xw - d["wall_bottom"]) * t ** 1.25

    # the roof: a centre panel and one panel per tunnel whose outer edge follows the wall. Each is a closed section
    # (top surface, a rounded lip at the trailing edge, underside) swept across the car.
    yk = d["y_kick"]
    ys = np.concatenate([np.linspace(yf, yk, 6)[:-1], yk + (y1 - yk) * np.array([0.0, 0.07, 0.16, 0.28, 0.42, 0.6, 0.8, 1.0])])
    lip = [(-math.pi / 2 + math.pi * k / 4) for k in range(5)]

    def section(zfun, xfun):
        loop = [(xfun(y), y, zfun(y)) for y in ys[:-1]]
        r = thick(y1) / 2
        c = zfun(y1) - r
        loop += [(xfun(y1), y1 - r + r * math.cos(a), c - r * math.sin(a)) for a in lip]
        loop += [(xfun(y), y, zfun(y) - thick(y)) for y in ys[-2::-1]]
        return loop

    def roof(name, zfun, x_in, x_out, across):
        rings = [section(zfun, (lambda y, t=t: x_in(y) + (x_out(y) - x_in(y)) * t)) for t in np.linspace(0, 1, across + 1)]
        m = len(rings[0])
        verts = [v for r in rings for v in r]
        faces = []
        for i in range(across):
            for j in range(m):
                j2 = (j + 1) % m
                faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
        faces += [tuple(range(m - 1, -1, -1)), tuple(range(across * m, across * m + m))]
        return _finish(v1, name, verts, faces, carbon, 40)

    ch = d["centre_half"]
    parts.append(roof("diffuser_roof_centre", ramp_centre, lambda y: -ch, lambda y: ch, 1))
    def roof_edge(y):
        """The tunnels' outer edge: along the wall's upper edge, and ahead of the wall drawn in under the floor (the
        ramp runs a centimetre under the body there: at the body's side it showed as a sliver below the bumper's corner)"""
        return wall_top_x(y) + 0.004 - d["roof_tuck"] * _smooth((yw + 0.02 - y) / (yw + 0.02 - yf))

    for side in (1, -1):
        parts.append(roof("diffuser_roof", ramp, lambda y: side * ch, lambda y: side * roof_edge(y), 3))

    # the fins: each hangs from the roof, deepest at the back; its lower edge sweeps down from the roof at the front,
    # runs low, then lifts into a rounded rear corner under a trailing edge that leans forward
    def fin_outline(y_a, z_low, rise, r, rake, top):
        n = 26
        t = np.linspace(0, 1, n)
        yt = y_a + (y1 - 0.003 - y_a) * t
        zt = np.array([top(y) - 0.004 for y in yt])
        lowest = y_a + 0.36 * (y1 - y_a)
        pts_b = []
        for y in yt:
            if y < lowest:
                u = (lowest - y) / (lowest - y_a)
                z = z_low + (top(y_a) - 0.012 - z_low) * u ** 2.2
            else:
                u = (y - lowest) / (y1 - lowest)
                z = z_low + rise * u ** 2
            pts_b.append(z)
        zb = np.minimum(np.array(pts_b), zt - 0.006)
        # the rear corner: a quarter round between the lower edge and the leaning trailing edge
        y_r = y1 - 0.003
        z_end = zb[-1]
        lower = [(y, z) for y, z in zip(yt, zb) if y < y_r - rake - r]
        cy, cz = y_r - rake - r, z_end + r
        arc = [(cy + r * math.sin(a), cz - r * math.cos(a)) for a in np.linspace(0, math.radians(80), 6)]
        z_top_r = float(zt[-1])
        ex, ez = arc[-1]
        edge = [(ex + (y_r - ex) * s, ez + (z_top_r - ez) * s) for s in (0.33, 0.66)]
        upper = [(y, z + 0.004 + 0.002) for y, z in zip(yt, zt)]      # into the roof
        return _resample(lower + arc + edge + upper[::-1], 0.03)

    for side in (1, -1):
        for x in d["fins"]:
            o = fin_outline(d["fin_front"], d["z_low"], d["rear_rise"], d["corner_r"], d["rake"], ramp)
            parts.append(plate(v1, "diffuser_fin", o, side * x, d["fin_thick"], d["fin_bevel"], carbon))

    # the outer walls: each hangs from the roof's outer edge, upright at the top and flaring out towards its foot
    # (concept 03's curved end walls), full depth at the back with a rounded lower rear corner like the fins', and
    # running out to nothing forward under the bumper's corner. No rake, no lean: nothing spikes out past the roof
    n, m = 22, 9
    r = d["corner_r"]
    y_end = y1 - 0.003
    for side in (1, -1):
        grid = []
        for k in range(n):
            s = k / (n - 1)
            y = yw + (y_end - yw) * s ** 0.9
            xt = wall_top_x(y)
            zt = ramp(y) + 0.002
            body = _under(probe, side * (xt + 0.004), y)
            if body is not None:
                zt = max(zt, min(body + 0.012, d["z_te"] + 0.02))
            elif y < y1 - 0.14:
                zt = max(zt, d["z_te"] - 0.10 * (1 - s))
            zb = (zt - 0.008) + (d["wall_low"] - (zt - 0.008)) * _smooth(s / d["wall_tuck"])
            if y > y_end - r:                                   # the rounded lower rear corner
                zb = max(zb, d["wall_low"] + r - math.sqrt(max(r * r - (y - (y_end - r)) ** 2, 0.0)))
            zb = min(zb, zt - 0.008)
            flare = (d["wall_bottom"] - d["wall_top"]) * _smooth(s / 0.6)
            grid.append([(side * (xt + flare * u ** d["wall_flare_exp"]), y, zt + (zb - zt) * u) for u in np.linspace(0.0, 1.0, m)])
        parts.append(sheet(v1, "diffuser_wall", np.array(grid), d["wall_thick"], carbon))


def sheet(v1, name, grid, thick, material, smooth=40):
    """A curved plate from a grid of points (stations, rows, xyz), `thick` across the car, closed round its rim"""
    n, m, _ = grid.shape
    h = thick / 2
    verts = [(p[0] - h, p[1], p[2]) for p in grid.reshape(-1, 3)] + [(p[0] + h, p[1], p[2]) for p in grid.reshape(-1, 3)]
    N = n * m
    faces = []
    for i in range(n - 1):
        for j in range(m - 1):
            q = (i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1)
            faces.append(q)
            faces.append(tuple(N + v for v in q[::-1]))
    ring = [i * m for i in range(n)] + [(n - 1) * m + j for j in range(1, m)] + [i * m + m - 1 for i in range(n - 2, -1, -1)] \
        + [j for j in range(m - 2, 0, -1)]
    for k in range(len(ring)):
        a_, b_ = ring[k], ring[(k + 1) % len(ring)]
        faces.append((a_, b_, N + b_, N + a_))
    return _finish(v1, name, verts, faces, material, smooth)


# ---------------------------------------------------------------------------------------------------------------
# Wing
# ---------------------------------------------------------------------------------------------------------------
def build_wing(v1, pal, parts, probe, w=P["wing"]):
    carbon, black = pal["carbon"], pal["black"]
    chord, ly, lz, aoa = w["chord"], w["le_y"], w["le_z"], math.radians(w["aoa"])
    ca, sa = math.cos(aoa), math.sin(aoa)
    foil = v1.naca(w["foil"], 28)
    sec = [(ly + chord * (u * ca + v * sa), lz + chord * (u * sa - v * ca)) for u, v in foil]   # cambered for downforce
    ty, tz = ly + chord * ca, lz + chord * sa
    main = v1.loft_x(lambda x: sec, np.linspace(-w["half"], w["half"], 2), carbon, "wing_main")
    v1.shade_smooth(main, 35)
    parts.append(main)

    def surface(y):
        """The main plane's upper surface at y"""
        zs = []
        for (ya, za), (yb, zb) in zip(sec, sec[1:] + sec[:1]):
            if (ya - y) * (yb - y) <= 0 and ya != yb:
                zs.append(za + (zb - za) * (y - ya) / (yb - ya))
        return max(zs) if zs else lz + (y - ly) * sa / ca

    g = w["gurney"]
    if g:
        lipy, lipz = ty - 0.004, surface(ty - 0.004)
        parts.append(v1.extrude_x([(lipy - 0.0015, lipz - 0.003), (lipy + 0.0025, lipz - 0.003), (lipy + 0.0025, lipz + g), (lipy - 0.0015, lipz + g)],
                                  -w["half"], w["half"], black, "wing_gurney"))

    # end plates: standing above the main plane and hanging below it, deepest at the front; the lower rear corner is
    # cut away along a shallow scallop
    e = w["plate"]
    f_t, r_t = (ly - e["front"], lz + e["above_le"]), (ty + e["rear"], tz + e["above_te"])
    r_b, f_b = (ty + e["rear"], tz - e["below_te"]), (ly - e["front"] + 0.006, lz - e["below_le"])
    mid = ((r_b[0] + f_b[0]) / 2, (r_b[1] + f_b[1]) / 2)
    dy, dz = f_b[0] - r_b[0], f_b[1] - r_b[1]
    ln = math.hypot(dy, dz)
    scallop = (mid[0] + dz / ln * e["scallop"] * -1, mid[1] + dy / ln * e["scallop"])
    if scallop[1] < mid[1]:
        scallop = (2 * mid[0] - scallop[0], 2 * mid[1] - scallop[1])
    corners = [f_t, r_t, r_b, scallop, f_b]
    radii = [e["corner"], e["corner"] * 0.8, e["corner"] * 1.3, 0.30, e["corner"] * 1.2]
    outline = []
    for i, b in enumerate(corners):
        a, c = np.array(corners[i - 1]), np.array(corners[(i + 1) % len(corners)])
        b = np.array(b)
        d1, d2 = b - a, c - b
        t = min(radii[i], 0.45 * np.linalg.norm(d1), 0.45 * np.linalg.norm(d2))
        s0, s1 = b - d1 / np.linalg.norm(d1) * t, b + d2 / np.linalg.norm(d2) * t
        for j in range(7):
            u = j / 6
            outline.append((1 - u) ** 2 * s0 + 2 * (1 - u) * u * b + u * u * s1)
    outline = _resample(outline, 0.04)
    for side in (1, -1):
        x = side * (w["half"] + e["thick"] / 2 - 0.002)
        parts.append(plate(v1, "wing_endplate", outline, x, e["thick"], e["bevel"], carbon))
        for u in (0.27, 0.72):
            yb = ly + chord * u * ca
            parts.append(_disc(v1, "wing_endplate_bolt", (side * (w["half"] + e["thick"] - 0.0025), yb, lz + chord * u * sa + 0.012),
                               0.011, 0.003, side, black))

    # swan necks: a blade from the deck up the front of the main plane, hooked over its leading edge and down onto
    # the upper surface, which it holds from above; a flange at the deck and a shoe on the wing
    k = w["neck"]
    for side in (1, -1):
        x = side * k["x"]
        fy, fl, c = k["foot_y"], k["foot_len"] / 2, k["chord"]
        dz_f = _deck(probe, x, fy - fl, k["deck_z"] + 0.02)
        dz_m = _deck(probe, x, fy, k["deck_z"])
        dz_r = _deck(probe, x, fy + fl, k["deck_z"] - 0.02)
        top = lz + k["rise"]
        land, tail = ly + k["land"], ly + k["tail"]
        pts = [
            (fy - fl, dz_f - 0.035), (fy - fl + 0.014, dz_f + 0.02), (fy - c / 2 - 0.006, dz_m + 0.08),
            (ly - 0.02 - c, lz - 0.04), (ly - 0.125, lz + 0.022), (ly - 0.085, top - 0.016), (ly - 0.02, top),
            (ly + 0.07, top - 0.004), (ly + 0.15, surface(ly + 0.15) + 0.022), (tail, surface(tail) + 0.003),
            (tail - 0.02, surface(tail - 0.02) - 0.007), (land + 0.04, surface(land + 0.04) - 0.007), (land, surface(land) - 0.003),
            (ly + 0.012, lz + 0.03), (ly - 0.012, lz + 0.019), (ly - 0.02, lz - 0.004), (ly - 0.022, lz - 0.05),
            (fy + c / 2 + 0.006, dz_m + 0.07), (fy + fl - 0.014, dz_r + 0.02), (fy + fl, dz_r - 0.035),
        ]
        outline = _resample(v1.closed_curve(pts, 6), 0.02)
        parts.append(plate(v1, "wing_swan_neck", outline, x, k["thick"], k["bevel"], carbon))
        # the shoe bonded to the upper surface under the blade's head
        y_s = (land + tail) / 2
        shoe = v1.box("wing_neck_shoe", (0.0, 0.0, 0.0), (0.085, tail - land + 0.03, 0.008), carbon, bevel=0.003)
        shoe.location = (x, y_s, surface(y_s) + 0.001)
        shoe.rotation_euler = (math.atan2(surface(tail) - surface(land), tail - land), 0.0, 0.0)
        parts.append(shoe)


def build_rear_aero(v1, pal, parts, probe, p=P):
    """Append the diffuser and the rear wing to `parts`; returns the triangle count of what was added"""
    first = len(parts)
    build_diffuser(v1, pal, parts, probe, p["diffuser"])
    build_wing(v1, pal, parts, probe, p["wing"])
    tris = 0
    for o in parts[first:]:
        tris += sum(len(f.vertices) - 2 for f in o.data.polygons)
    print(f"[lc-gt3] rear aero: {len(parts) - first} parts, {tris} triangles")
    return tris
