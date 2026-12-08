"""LC-GT3 front aero, to concept 03's front view (docs/cars/lc-gt3/concepts/03-front.png):
  - the splitter: a carbon blade standing ahead of the bumper, set back between the intake's strakes and reaching
    further forward outboard of them, with a thin rounded front lip, its top the intake's floor, and a low end plate
    turned up at each outer end
  - the lower intake's strakes: one carbon fin on each side under the grille slot's end, canted outboard at its top,
    its leading edge raked forward to its foot on the splitter and its length toed out towards the intake's back, so
    its outboard face reads as the intake's angled side wall; and a thin stay rod inboard of each
  - the dive planes: one large curved blade on each front corner, below and outboard of the headlight, standing off
    the bumper and sweeping up towards the wheel arch
Everything is placed off the shell itself (the uncut nose for the bumper's plan and the corners, the cut shell for the
intake's opening), so it follows the body if the lines move. Original geometry: no logos or text.

Art. 257A plausibility: the splitter leads the bumper by `lead_centre` on the centre line and at most `lead_wing`
(0.15 m or less) outboard, less round the corners; nothing here is wider than `max_half` (the body's own half width);
the dive planes stay behind the splitter's leading edge in plan.

Runs inside Blender with the v1 script as `v1`:  build_front_aero(v1, pal, parts, probe_nose, probe)"""
import json
import math

import bmesh
import numpy as np

P = dict(
    splitter=dict(
        half=0.975,            # half width (the body's widest is 0.995)
        back_y=-1.72,          # the trailing edge, just ahead of the front tyres
        z_top=0.116,           # the top face: the intake's floor, just over the bumper's lower edge
        thick=0.014,           # the blade
        lip=0.020,             # the front lip's depth (it hangs below the blade): a thin edge, as the concept's
        lip_len=0.055,         # how far back the lip runs before it steps up to the blade
        lead_centre=0.100,     # ahead of the bumper between the strakes
        lead_wing=0.150,       # ahead of the bumper outboard of the strakes
        lead_corner=0.110,     # round the corner, measured square to the bumper
        kink=(0.36, 0.47),     # |x| over which the edge steps forward (the strakes stand at its inner end)
        wing_end=(0.66, 0.84), # |x| over which the lead falls away to the corner's
        stations=88,           # sections over the half width
    ),
    endplate=dict(height=0.0, thick=0.010, nose=0.09),   # (height 0: the blade's ends are plain, as the concept's are)
    strake=dict(
        x_foot=0.345,          # the fin's foot on the splitter
        cant=0.065,            # its top stands this far outboard of its foot
        foot_back=0.030,       # the foot's leading point, behind the splitter's edge
        thick=0.009,
        stay_x=0.20, stay_r=0.003,   # a thin stay rod from the splitter up to the bumper's lip, inboard of each fin
        toe=0.030,             # it runs this far outboard from its leading edge to the intake's back
        top_tuck=0.012,        # the fin's top goes this far up into the bumper's lip
    ),
    dive_plane=dict(
        pivot=(0.70, -1.75),   # the corner's centre in plan: the root is found along rays towards it
        a0=12.0, a1=86.0,      # the root's sweep round the corner, degrees from straight ahead towards the side
        z0=0.185, z1=0.30, rise=1.7,    # the root's height: flat at the front, sweeping up to the arch
        chord=0.145,           # the blade's greatest stand-off
        full_at=0.62,          # where along the root it is fullest: (0.8 the middle, lower towards the front)
        droop=20.0,            # the outer edge hangs below the root by this angle
        thick=0.007, sink=0.008, stations=36, max_half=0.995,
        inside=0.012,          # the blade's edge stays this far inside the splitter's in plan
    ),
)


def _smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _smooth(a, sigma):
    a = np.asarray(a, float)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.r_[2 * a[0] - a[r:0:-1], a, 2 * a[-1] - a[-2:-r - 2:-1]]
    return np.convolve(pad, k, mode="valid")


def _finish(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


def _loft(v1, rings, material, name):
    """Closed rings of 3D points (same count each) skinned in order and capped at both ends"""
    m = len(rings[0])
    verts = [tuple(map(float, q)) for r in rings for q in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
    faces.append(tuple(range(m - 1, -1, -1)))
    last = (len(rings) - 1) * m
    faces.append(tuple(range(last, last + m)))
    return _finish(v1.mesh_from(name, verts, faces, material))


def _plate(v1, loop, thick, material, name):
    """A flat plate: the planar 3D outline `loop` given `thick` about its own plane"""
    L = np.asarray(loop, float)
    n = np.zeros(3)
    for i in range(len(L)):
        n += np.cross(L[i] - L[0], L[(i + 1) % len(L)] - L[0])
    n /= np.linalg.norm(n)
    m = len(L)
    verts = list(L + n * (0.5 * thick)) + list(L - n * (0.5 * thick))
    faces = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)] + [tuple(range(m - 1, -1, -1)), tuple(range(m, 2 * m))]
    return _finish(v1.mesh_from(name, [tuple(map(float, q)) for q in verts], faces, material))


def bumper_plan(nose, pivot, n=48):
    """The bumper's outline in plan from the centre line round the corner to the body's side, as (x, y) points: read
    off the uncut nose over the bumper's lower heights, straight ahead inboard of `pivot` and along rays towards it
    round the corner"""
    cx, cy = pivot
    heights = (0.12, 0.15, 0.18, 0.22)
    pts = []
    for x in np.linspace(0.0, cx, n):
        ys = [nose.surface("y", float(x), z, from_hi=False)[0] for z in heights]
        ys = [float(h[1]) for h in ys if h is not None and h[1] < cy]
        if ys:
            pts.append((float(x), min(ys)))
    for a in np.radians(np.linspace(0.0, 88.0, n)[1:]):
        out = np.array([math.sin(a), -math.cos(a), 0.0])
        best = None
        for z in heights:
            loc, _n = nose.hit((cx + out[0] * 1.5, cy + out[1] * 1.5, z), tuple(-out), 1.5)
            if loc is not None:
                r = (loc[0] - cx) * out[0] + (loc[1] - cy) * out[1]
                best = r if best is None else max(best, r)
        if best is not None:
            pts.append((cx + out[0] * best, cy + out[1] * best))
    B = np.array(pts)
    B[:, 0] = _smooth(B[:, 0], 1.5)
    B[:, 1] = _smooth(B[:, 1], 1.5)
    B[0, 0] = 0.0
    return B


def _resample(Q, n):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0.0, d[-1], n)
    return np.stack([np.interp(t, d, Q[:, 0]), np.interp(t, d, Q[:, 1])], 1)


def splitter_edge(nose, s, pivot):
    """The splitter's leading edge in plan over the half width: the bumper's outline moved out along its own normal
    by the lead (so the blade wraps the corner), cut off at the half width. Returns (edge points (x, y) from the
    centre line to the end, bumper outline)"""
    B = _resample(bumper_plan(nose, pivot), 140)
    t = np.gradient(B, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    ax = np.abs(B[:, 0])
    lead = s["lead_centre"] + (s["lead_wing"] - s["lead_centre"]) * _smoothstep(s["kink"][0], s["kink"][1], ax)
    lead = lead + (s["lead_corner"] - s["lead_wing"]) * _smoothstep(s["wing_end"][0], s["wing_end"][1], ax)
    Q = B + nrm * lead[:, None]
    Q[0, 0] = 0.0
    # cut at the half width
    over = np.nonzero(Q[:, 0] >= s["half"])[0]
    if len(over):
        i = int(over[0])
        u = (s["half"] - Q[i - 1, 0]) / (Q[i, 0] - Q[i - 1, 0])
        Q = np.vstack([Q[:i], Q[i - 1] + u * (Q[i] - Q[i - 1])])
    Q = Q[Q[:, 1] < s["back_y"] - 0.03]
    Q = _resample(Q, s["stations"])
    Q[:, 0] = np.maximum.accumulate(Q[:, 0])
    Q[0, 0] = 0.0
    return Q, B


def build_splitter(v1, pal, parts, nose, p):
    s = p["splitter"]
    Q, B = splitter_edge(nose, s, p["dive_plane"]["pivot"])
    zt, zb, zl = s["z_top"], s["z_top"] - s["thick"], s["z_top"] - s["lip"]
    r = 0.5 * s["lip"]

    def ring(x, y0):
        # the top face from the back to the front, round the lip's nose, back under the lip, up the step, the underside
        pts = [(x, s["back_y"], zt), (x, y0 + s["lip_len"], zt), (x, y0 + r, zt)]
        for a in (30, 60, 90, 120, 150):
            pts.append((x, y0 + r - r * math.sin(math.radians(a)), zt - r + r * math.cos(math.radians(a))))
        pts += [(x, y0 + r, zl), (x, y0 + s["lip_len"] - 0.012, zl), (x, y0 + s["lip_len"] + 0.012, zb), (x, s["back_y"], zb)]
        return pts

    half = [(float(x), float(y)) for x, y in Q]
    half[-1] = (half[-1][0] - 0.5 * p["endplate"]["thick"], half[-1][1])     # the blade ends inside its end plate
    rings = [ring(-x, y) for x, y in half[:0:-1]] + [ring(x, y) for x, y in half]
    parts.append(_loft(v1, rings, pal["carbon"], "splitter"))
    # end plates: the outer ends turned up, low, with a swept nose
    e = p["endplate"]
    if e["height"] > 0:
        y0, y1 = half[-1][1], s["back_y"]
        nose_len = min(e["nose"], 0.8 * (y1 - y0))
        prof = [(y0, zl), (y1, zl), (y1, zt + e["height"]), (y0 + nose_len, zt + e["height"])]
        for k in range(1, 7):
            u = k / 6.0 * math.pi / 2
            prof.append((y0 + nose_len * (1 - math.sin(u)), zt + e["height"] * math.cos(u)))
        for side in (1, -1):
            xa, xb = sorted((side * (s["half"] - e["thick"]), side * s["half"]))
            parts.append(v1.extrude_x(prof, xa, xb, pal["carbon"], "splitter_endplate"))
    rep = dict(front_y=round(float(Q[:, 1].min()), 3), centre_y=round(float(Q[0, 1]), 3), bumper_y=round(float(B[0, 1]), 3),
               lead_centre=round(float(B[0, 1] - Q[0, 1]), 3), lead_max=round(float(B[:, 1].min() - Q[:, 1].min()), 3),
               end=[round(half[-1][0], 3), round(half[-1][1], 3)], z=[round(zl, 3), round(zt, 3)])
    return rep, (Q, B)


def intake_opening(probe, face_y, x, z_lo, z_hi=0.45):
    """The lower intake at |x|: (top z, back wall y), from rays into the cut shell (None if the bumper is closed)"""
    top, back = None, None
    for z in np.arange(z_lo, z_hi, 0.004):
        loc, _n = probe.surface("y", float(x), float(z), from_hi=False)
        if loc is None:
            continue
        if loc[1] > face_y + 0.05:
            top, back = float(z), float(loc[1])
        elif top is not None:
            break
    return top, back


def build_strakes(v1, pal, parts, probe, edge, p):
    s, k = p["splitter"], p["strake"]
    Q, B = edge
    zt = s["z_top"]
    x0 = k["x_foot"]
    x1 = x0 + k["cant"]
    face_y = float(np.interp(x1, B[:, 0], B[:, 1]))
    top, back = intake_opening(probe, face_y, x1, zt + 0.02)
    if top is None:
        return dict(missed=True)
    foot_y = float(np.interp(x0, Q[:, 0], Q[:, 1])) + k["foot_back"]
    z1, zs = top + k["top_tuck"], zt - 0.004
    cant_x = lambda z: x0 + (x1 - x0) * (z - zt) / (top - zt)     # the fin's plane, carried on up into the lip
    toe = lambda y: k["toe"] * (y - foot_y) / (back - foot_y)     # the fin runs a little outboard as it goes back
    for side in (1, -1):
        m = np.array([side, 1.0, 1.0])
        fin = [(cant_x(zs), foot_y, zs), (cant_x(zs) + toe(back), back, zs), (cant_x(z1) + toe(back), back, z1),
               (cant_x(z1) + toe(face_y + 0.006), face_y + 0.006, z1), (x1 + toe(face_y), face_y - 0.004, top)]
        parts.append(_plate(v1, np.array(fin) * m, k["thick"], pal["carbon"], "intake_strake"))
    # stays: thin rods holding the splitter's blade to the bumper, raked like the fins
    if k["stay_r"] > 0:
        xr = k["stay_x"]
        fy = float(np.interp(xr, B[:, 0], B[:, 1]))
        rtop, rback = intake_opening(probe, fy, xr, zt + 0.02)
        if rtop is not None:
            for side in (1, -1):
                parts.append(v1.tube("splitter_stay", [(side * xr, fy + 0.035, zt - 0.004), (side * (xr + 0.012), fy + 0.085, rtop + 0.01)],
                                     k["stay_r"], pal["black"], segs=8))
    return dict(x_foot=round(x0, 3), x_top=round(x1, 3), z=[round(zt, 3), round(top, 3)], y=[round(foot_y, 3), round(back, 3)])


def build_dive_planes(v1, pal, parts, nose, edge, p):
    d, s = p["dive_plane"], p["splitter"]
    Q, _B = edge
    cx, cy = d["pivot"]
    n = d["stations"]
    roots = []
    for i in range(n):
        t = i / (n - 1)
        a = math.radians(d["a0"] + (d["a1"] - d["a0"]) * t)
        z = d["z0"] + (d["z1"] - d["z0"]) * t ** d["rise"]
        out = np.array([math.sin(a), -math.cos(a), 0.0])
        loc, _nn = nose.hit((cx + out[0] * 1.5, cy + out[1] * 1.5, z), tuple(-out), 1.5)
        if loc is not None:
            roots.append((t, np.array(loc, float), out))
    if len(roots) < 6:
        return dict(missed=True)
    T = np.array([r[0] for r in roots])
    R = np.array([r[1] for r in roots])
    O = np.array([r[2] for r in roots])
    for c in range(3):
        R[:, c] = _smooth(R[:, c], 1.0)
    # the blade's stand-off: a rounded tip at the front, fullest before the middle, drawn out to a slim tip at the arch
    shape = np.sin(np.pi * np.clip(T, 0, 1) ** d.get("full_at", 1.25)) ** 0.7
    shape = np.maximum(shape, 0.10 * _smoothstep(0.5, 1.0, T))
    chord = d["chord"] * shape
    droop = math.radians(d["droop"])
    rings = []
    tip_x, lead_y = 0.0, 0.0
    for i in range(len(T)):
        out = O[i]
        dirv = out * math.cos(droop) - np.array([0, 0, 1.0]) * math.sin(droop)
        c = chord[i]
        # keep inside the body's width and behind the splitter's edge
        if dirv[0] > 1e-6:
            c = min(c, max(0.0, (d["max_half"] - R[i][0]) / dirv[0]))
        tipp = R[i] + dirv * c
        y_lim = float(np.interp(min(abs(tipp[0]), s["half"]), Q[:, 0], Q[:, 1])) + d["inside"]
        if tipp[1] < y_lim and dirv[1] < -1e-6:
            c = max(0.0, c - (y_lim - tipp[1]) / -dirv[1])
            tipp = R[i] + dirv * c
        c = max(c, 0.004)
        tipp = R[i] + dirv * c
        root = R[i] - out * d["sink"]
        up = np.cross(dirv, np.cross(np.array([0, 0, 1.0]), dirv))
        up /= np.linalg.norm(up)
        h = 0.5 * d["thick"]
        mid = R[i] + dirv * (0.55 * c) - up * (0.06 * c)     # a little camber: the blade is cupped
        e_in = tipp - dirv * min(0.012, 0.5 * c)
        rings.append([root + up * h, mid + up * h, e_in + up * h, tipp, e_in - up * h, mid - up * h, root - up * h])
        tip_x = max(tip_x, float(tipp[0]))
        lead_y = min(lead_y, float(tipp[1]))
    for side in (1, -1):
        m = np.array([side, 1.0, 1.0])
        parts.append(_loft(v1, [[q * m for q in ring] for ring in rings], pal["carbon"], "dive_plane"))
    rnd = lambda v: [round(float(c), 3) for c in v]
    return dict(root=[rnd(R[0]), rnd(R[len(R) // 2]), rnd(R[-1])], tip_x=round(tip_x, 3), lead_y=round(lead_y, 3),
                chord=round(float(chord.max()), 3))


def build_front_aero(v1, pal, parts, probe_nose, probe, p=P):
    """Appends the splitter (and its end plates), the intake's strakes and the dive planes to `parts`.
    probe_nose: a Probe of the shell before the face is cut; probe: a Probe of the finished shell.
    Returns (and prints, as `front_aero {...}`) where each landed."""
    first = len(parts)
    report = {}
    report["splitter"], edge = build_splitter(v1, pal, parts, probe_nose, p)
    report["strakes"] = build_strakes(v1, pal, parts, probe, edge, p)
    report["dive_plane"] = build_dive_planes(v1, pal, parts, probe_nose, edge, p)
    report["triangles"] = sum(len(f.vertices) - 2 for o in parts[first:] for f in o.data.polygons)
    report["front_most_y"] = round(min(v.co.y for o in parts[first:] for v in o.data.vertices), 3)
    print("front_aero", json.dumps(report))
    return report
