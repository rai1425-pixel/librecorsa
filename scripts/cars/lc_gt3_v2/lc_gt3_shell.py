"""LC-GT3 v2 shell: a loft whose sections come from longitudinal lines (knots along y) fitted to concept 03
through cameras matched on its wheels. Runs inside Blender; `build_shell_v2(lines)` returns the shell object.
Where the lines give `nose_cap` / `tail_cap`, the loft stops short of that end and a faired cap closes it (end_cap):
the nose's wedge, leading edge and wrapped corners, and the tail's face and the edge round its light ring."""
import bpy, bmesh, math, json, os
import numpy as np

def pchip(knots, ys):
    """Monotone cubic (Fritsch-Carlson) through knots [(y, v)], evaluated at ys; held flat outside"""
    k = np.array(sorted(knots), dtype=float)
    x, y = k[:, 0], k[:, 1]
    if len(x) == 1:
        return np.full_like(ys, y[0], dtype=float)
    h = np.diff(x); d = np.diff(y) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    out = np.empty_like(ys, dtype=float)
    for j, t in enumerate(ys):
        if t <= x[0]: out[j] = y[0]; continue
        if t >= x[-1]: out[j] = y[-1]; continue
        i = min(np.searchsorted(x, t) - 1, len(x) - 2)
        s = (t - x[i]) / h[i]
        h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
        out[j] = h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]
    return out

HOOD = {}
KEYS = ["zb", "W", "zW", "xs", "zs", "xp", "zp", "xv", "zv", "xc", "zc", "zt", "kD", "kE", "kF", "kG", "kH"]

def station_table(lines, n):
    # where an end is closed by a cap (end_cap), the loft stops at the cap's start and the cap carries on to the tip
    y0 = lines["nose_cap"]["y"] if lines.get("nose_cap") else lines["nose_y"]
    y1 = lines["tail_cap"]["y"] if lines.get("tail_cap") else lines["tail_y"]
    # denser towards both ends, where the plan closes
    u = np.linspace(0, 1, n)
    ys = y0 + (y1 - y0) * (u - 0.035 * np.sin(2 * np.pi * u))
    cols = {k: pchip(lines[k], ys) for k in KEYS}
    cols["_y"] = ys
    HOOD.clear(); HOOD.update(lines.get("hood", {}))
    return ys, cols

def rounded_polyline(pts, sizes, straight_n, corner_n):
    P = [np.array(p, dtype=float) for p in pts]
    n = len(P)
    seg = [np.linalg.norm(P[i + 1] - P[i]) for i in range(n - 1)]
    ends = []
    for i in range(1, n - 1):
        d1 = (P[i] - P[i - 1]) / max(seg[i - 1], 1e-9)
        d2 = (P[i + 1] - P[i]) / max(seg[i], 1e-9)
        t = min(sizes[i - 1], 0.49 * seg[i - 1], 0.49 * seg[i])
        ends.append((P[i] - d1 * t, P[i] + d2 * t))
    out = []
    starts = [P[0]] + [e[1] for e in ends]
    stops = [e[0] for e in ends] + [P[-1]]
    for i in range(n - 1):
        a, b = starts[i], stops[i]
        for k in range(straight_n[i]):
            out.append(a + (b - a) * k / straight_n[i])
        if i < n - 2:
            c0, c2 = ends[i]; c1 = P[i + 1]
            for k in range(corner_n[i]):
                u = k / corner_n[i]
                out.append((1 - u) ** 2 * c0 + 2 * (1 - u) * u * c1 + u * u * c2)
    out.append(P[-1])
    return np.array(out)

# Ring points per panel and per corner of a half-section in the mesh, and how many times denser the sections are
# generated for the fairing pass (the mesh keeps every OVERth point)
STRAIGHT = [3, 1, 2, 4, 3, 4, 4, 3]
CORNER = [2, 3, 7, 8, 7, 7, 8]
OVER = 4
FAIR = dict(sy=0.06, ss=0.022, top=0.035, z0=0.62, z1=0.74, iters=2)

def ramp(t):
    """0 to 1 over t in [0, 1], with no kink at either end"""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)

def half_section(c, i):
    g = {k: float(c[k][i]) for k in KEYS}
    g["y"] = float(c["_y"][i])
    # keep every section a valid car section: inside the GT3 width, each line inboard of / above the one below it
    g["W"] = min(g["W"], 1.024)
    g["zb"] = max(g["zb"], 0.085)
    g["xs"] = min(g["xs"], g["W"] - 0.004)
    g["xp"] = min(g["xp"], g["xs"] - 0.02)
    g["xv"] = min(g["xv"], g["xp"] - 0.03)
    g["xc"] = min(g["xc"], g["xv"] - 0.05)
    g["zs"] = max(g["zs"], g["zW"] + 0.05)
    g["zp"] = max(g["zp"], g["zs"] + 0.02)
    g["zv"] = max(g["zv"], g["zp"])
    g["zc"] = max(g["zc"], g["zv"] + 0.01)
    g["zt"] = max(g["zt"], g["zc"])
    hv = HOOD.get("valley", 0.0)
    if hv and g["y"] < HOOD["y1"]:
        f = ramp((HOOD["y1"] - g["y"]) / HOOD["ramp"]) * ramp((g["y"] - HOOD["y0"]) / HOOD["ramp"])
        # the bonnet sits below the fender peaks; a centre bulge rises again between the vents. The bonnet's form
        # takes over from the cabin's over `blend` metres ahead of y1, so there is no step across the cowl
        # and from the nose's own lines over `nose` metres behind y0, so the nose's top has no ridge down its middle
        hb = ramp((HOOD["y1"] - g["y"]) / HOOD.get("blend", 0.3)) * ramp((g["y"] - HOOD["y0"]) / HOOD.get("nose", 0.2))
        base = g["zp"] - hv * f
        zv = min(g["zv"], base); xv = min(g["xv"], HOOD["xv"] * f + g["xv"] * (1 - f))
        zc = max(base + HOOD["bulge"] * f, zv + 0.01)
        zt = max(zc + 0.004, g["zt"] - hv * f * 0.6)
        for k, v in (("zv", zv), ("xv", xv), ("zc", zc), ("zt", zt)):
            g[k] += (v - g[k]) * hb
    W = g["W"]
    pts = [(0.0, g["zb"]), (W - 0.10, g["zb"]), (W - 0.035, g["zb"] + 0.10), (W, g["zW"]), (g["xs"], g["zs"]),
           (g["xp"], g["zp"]), (g["xv"], g["zv"]), (g["xc"], g["zc"]), (0.0, g["zt"])]
    sizes = [0.03, 0.05, g["kD"], g["kE"], g["kF"], g["kG"], g["kH"]]
    return rounded_polyline(pts, sizes, [k * OVER for k in STRAIGHT], [k * OVER for k in CORNER])

def gauss_rows(t, sigma):
    """Row-normalised Gaussian weights between samples at t (n,), each row with its own sigma (n,); a row whose sigma
    is ~0 is the identity. Weighted by the samples' spacing, so uneven sampling does not pull the curve"""
    t = np.asarray(t, float); n = len(t)
    w = np.gradient(t) if n > 1 else np.ones(1)
    sg = np.maximum(np.asarray(sigma, float), 1e-6)[:, None]
    K = np.exp(-0.5 * ((t[None, :] - t[:, None]) / sg) ** 2) * np.abs(w)[None, :]
    K[np.asarray(sigma) < 1e-5] = 0.0
    K[np.arange(n), np.arange(n)] += 1e-12
    return K / K.sum(1, keepdims=True)

def fair_grid(G, ys, p):
    """Fair the loft before it is meshed. G is (stations, ring points of the half-section, [x, z]), each ring index
    being the same feature of the section at every station.
      - along the car: every ring index's curve x(y), z(y) is smoothed over `sy` metres. That takes out the kinks the
        section's limits and the lines' knots leave, which is what makes reflections wobble; the outline moves by
        sy^2 / 2R, under 2 mm where it curves at R > 1 m.
      - round the section: a window of `ss` metres of arc on the sides and `top` metres on the upper surfaces (above
        z0..z1, where the long reflections lie), so panels run into their corners with no jump in curvature. The half
        is mirrored across the centre line first, so the section stays symmetric and level there."""
    G = G.copy(); n, h, _ = G.shape
    # along the car the grid is carried past the nose and the tail by point reflection: the end sections stay put
    # and the window keeps its full width right up to them
    k = max(1, int(np.searchsorted(ys - ys[0], 3.5 * p["sy"])) + 1)
    ye = np.r_[2 * ys[0] - ys[1:k + 1][::-1], ys, 2 * ys[-1] - ys[-k - 1:-1][::-1]]
    Ky = gauss_rows(ye, np.full(len(ye), p["sy"]))[k:k + n] if p["sy"] > 0 else None
    for _ in range(int(p.get("iters", 1))):
        if Ky is not None:
            E = np.concatenate([2 * G[:1] - G[1:k + 1][::-1], G, 2 * G[-1:] - G[-k - 1:-1][::-1]], 0)
            G = np.einsum("ik,kjd->ijd", Ky, E)
        if p["ss"] > 0 or p["top"] > 0:
            pad = h - 1
            for i in range(n):
                S = G[i]
                # bottom centre ... top centre, extended by its mirror image past both ends
                lo = S[1:pad + 1][::-1] * [-1, 1]; hi = S[-pad - 1:-1][::-1] * [-1, 1]
                E = np.vstack([lo, S, hi])
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]
                up = np.clip((E[:, 1] - p["z0"]) / (p["z1"] - p["z0"]), 0, 1); up = up * up * (3 - 2 * up)
                Ks = gauss_rows(s, p["ss"] + (p["top"] - p["ss"]) * up)[pad:pad + h]
                G[i] = Ks @ E
    G[:, 0, 0] = 0.0; G[:, -1, 0] = 0.0
    return G

END_CAP_LOG = []   # per cap built: how far the loft's direction is carried to its corner (min, max over the ring), metres


def end_cap(R0, R1, cap, s):
    """Close an end of the loft (s = -1 the nose, +1 the tail) with a surface that leaves the last ring R0 along the
    loft's own direction there (R1 is the ring before it), turns in over a radius and runs on as the end's face to a
    spine across the car, where the upper and lower halves meet. Returns the cap's rings (each like R0) and the
    point that closes the last of them.
      y         where the loft stops and the cap starts (read by station_table)
      tip       the face's y on the centre line at the spine
      spine_z, spine_x   the spine's height and half length: the last ring is a slit `core` wide round it, which
                the nose's grille slot and the tail's light ring cut away
      bow       the face falls back by bow * x^2 in plan along the spine, and carries on at its slope there outboard,
                so the corners wrap round
      rake      ... and by rake per metre below the spine (it leans forward above it, up to the edge)
      full      how square the turn is, for points above the spine, beside it and below it: 0.55 is an elliptical
                quarter between the loft and the spine, towards 1 a tight radius at the corner where the loft's
                direction meets the face
      full_out  (optional) the fullness above the spine well outboard of it, blended in from half the spine's length
      rings     rings in the cap
      turn_weight   how much the rings crowd into the turn (metres of length one radian counts for)
      ease      the curvature's jump at the junction is eased over this length (see ease_junction; 0 for none)"""
    R0 = np.asarray(R0, float); R1 = np.asarray(R1, float)
    zs, xs, tip = cap["spine_z"], cap["spine_x"], cap["tip"]
    bow, rake = cap.get("bow", 0.0), cap.get("rake", 0.0)
    ft, fs, fb = cap.get("full", [0.6, 0.7, 0.9])
    n = int(cap.get("rings", 12)); core = cap.get("core", 0.012)

    def face(x, z):
        return tip - s * bow * x * x - s * rake * (zs - z)

    t = R0 - R1; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    t[:, 1] = s * np.maximum(s * t[:, 1], 0.5); t /= np.linalg.norm(t, axis=1, keepdims=True)
    # each point's place on the spine: straight up or down inboard, gathering smoothly towards its end outboard
    q = R0[:, 0] / xs
    S = np.stack([xs * q / (1 + q ** 4) ** 0.25, np.zeros(len(R0)), np.full(len(R0), zs)], 1)
    S[:, 1] = face(S[:, 0], zs)
    # the corner: where the loft's direction, carried on, meets the face's tangent plane at the point's place on the
    # spine (the plane, not the bowed face itself: outboard of the spine the corner then stands clear of the loft)
    gx, gz = -s * 2 * bow * S[:, 0], s * rake
    lam = (S[:, 1] + gx * (R0[:, 0] - S[:, 0]) + gz * (R0[:, 2] - zs) - R0[:, 1]) / (t[:, 1] - gx * t[:, 0] - gz * t[:, 2])
    reach = np.linalg.norm((S - R0)[:, [0, 2]], axis=1)
    inward = np.maximum(np.linalg.norm(t[:, [0, 2]], axis=1), 1e-9)
    lam = np.clip(lam, 0.0, 0.7 * reach / inward)   # never carried past the spine
    END_CAP_LOG.append(dict(end="nose" if s < 0 else "tail", carry=[round(float(lam.min()), 3), round(float(lam.max()), 3)]))
    C = R0 + lam[:, None] * t
    ez = (S - R0)[:, 2] / np.maximum(reach, 1e-9)
    # (full_out: the fullness above the spine outboard of it, where the face's upper corners fall away sooner)
    fo = cap.get("full_out")
    if fo is not None:
        w = np.clip((np.abs(R0[:, 0]) - 0.5 * xs) / (0.9 * xs), 0, 1); w = w * w * (3 - 2 * w)
        ft = ft + (fo - ft) * w
    f = (fs + (ft - fs) * np.clip(-ez, 0, 1) ** 2 + (fb - fs) * np.clip(ez, 0, 1) ** 2)[:, None]
    B1, B2 = R0 + f * (C - R0), S + f * (C - S)
    u = np.linspace(0, 1, 97)[:, None, None]
    Q = (1 - u) ** 3 * R0 + 3 * (1 - u) ** 2 * u * B1 + 3 * (1 - u) * u ** 2 * B2 + u ** 3 * S     # (u, point, xyz)
    d = np.diff(Q, axis=0); ds = np.linalg.norm(d, axis=2)
    # rings spaced by length and by how much the curve turns, so the radius gets its share of them
    dn = d / np.maximum(ds[..., None], 1e-12)
    turn = np.arccos(np.clip((dn[1:] * dn[:-1]).sum(2), -1, 1)); turn = np.vstack([turn[:1], turn]) * (ds > 1e-6)
    left = ds[::-1].cumsum(0)[::-1]                      # length still to run to the spine
    w = (ds + cap.get("turn_weight", 0.04) * turn) * (left > core)
    cum = np.vstack([np.zeros((1, len(R0))), w.cumsum(0)])
    rings = []
    for k in range(1, n + 1):
        ring = np.empty_like(R0)
        for j in range(len(R0)):
            uu = np.interp(cum[-1, j] * k / n, cum[:, j], u[:, 0, 0])
            ring[j] = ((1 - uu) ** 3 * R0[j] + 3 * (1 - uu) ** 2 * uu * B1[j] + 3 * (1 - uu) * uu ** 2 * B2[j] + uu ** 3 * S[j])
        rings.append(ring)
    return rings, np.array([0.0, face(0.0, zs), zs])


def ease_junction(rows, k, sigma):
    """Ease the curvature's jump where a cap leaves the loft. rows: (rings, points, xyz) running along the surface
    across the junction, rows[k] being the loft's last ring. Each point's line along the rows is smoothed over
    `sigma` metres of its length, by a weight that is 1 at the junction and gone 3 sigma either side of it"""
    rows = np.array(rows, float)
    for j in range(rows.shape[1]):
        P = rows[:, j]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        w = np.exp(-0.5 * ((t - t[k]) / (1.2 * sigma)) ** 2)[:, None]
        w[[0, -1]] = 0.0
        rows[:, j] = P + w * (gauss_rows(t, np.full(len(t), sigma)) @ P - P)
    return rows


def build_shell_v2(lines, n_stations=None, name="shell"):
    ys, c = station_table(lines, n_stations or lines.get("stations", 200))
    # the half-sections, densely; the sculpt passes; the fairing; then every OVERth point is a mesh vertex
    G = np.array([half_section(c, i) for i in range(len(ys))])
    n, h, _ = G.shape
    if lines.get("sculpt") is not None:
        import importlib, lc_gt3_sculpt as SC; importlib.reload(SC)
        V = np.stack([G[..., 0], np.repeat(ys[:, None], h, 1), G[..., 1]], -1).reshape(-1, 3)
        V = SC.sculpt(V, lines["sculpt"] or SC.DEFAULT_OPS).reshape(n, h, 3)
        G = V[..., [0, 2]]
    fair = dict(FAIR, **lines.get("fair", {}))
    if fair.get("on", True):
        G = fair_grid(G, ys, fair)
    G = G[:, ::OVER]
    rings = []
    for i, y in enumerate(ys):
        sec = G[i]
        left = [(x, y, z) for x, z in sec]
        right = [(-x, y, z) for x, z in sec[::-1][1:-1]]
        rings.append(left + right)
    m = len(rings[0])
    verts = [v for r in rings for v in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
    END_CAP_LOG.clear()
    for idx, flip in ((0, True), (len(rings) - 1, False)):
        cen = np.mean(np.array(rings[idx]), axis=0)
        bulge = lines.get("cap_bulge", 0.03) * (-1 if idx == 0 else 1)
        base = idx * m
        r = lines.get("nose_round", 0.0) if idx == 0 else 0.0
        cap = lines.get("nose_cap" if idx == 0 else "tail_cap")
        if cap:
            # a faired end: the loft's own direction turned over a radius into the end's face (see end_cap)
            cr, tipc = end_cap(rings[idx], rings[1 if idx == 0 else idx - 1], cap, -1 if idx == 0 else 1)
            sg = cap.get("ease", 0.025)
            if sg > 0:
                # the loft's last rings and the cap's, eased together across the junction
                k = int(np.searchsorted(np.abs(ys - ys[idx]) if idx == 0 else np.abs(ys - ys[idx])[::-1], 4.5 * sg)) + 1
                back = list(range(k, -1, -1)) if idx == 0 else list(range(idx - k, idx + 1))
                rows = ease_junction([rings[i] for i in back] + cr, k, sg)
                for a, i in enumerate(back):
                    verts[i * m:(i + 1) * m] = [tuple(v) for v in rows[a]]
                cr = list(rows[k + 1:])
            for ring in cr:
                verts += [tuple(v) for v in ring]
                b = len(verts) - m
                for j in range(m):
                    j2 = (j + 1) % m
                    f = (base + j, base + j2, b + j2, b + j)
                    faces.append(f[::-1] if flip else f)
                base = b
            cen = tipc; bulge = 0.0
        elif r > 0:
            # round the nose's edge into its face: rings stepping in towards the centre and forward on a quarter circle
            ring0 = np.array(rings[idx]); d = cen - ring0; d[:, 1] = 0.0
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            steps = 6
            for k in range(1, steps + 1):
                a = 0.5 * math.pi * k / steps
                ring = ring0 + d * r * (1 - math.cos(a)); ring[:, 1] = ring0[:, 1] - r * math.sin(a)
                verts += [tuple(v) for v in ring]
                b = len(verts) - m
                for j in range(m):
                    j2 = (j + 1) % m
                    f = (base + j, base + j2, b + j2, b + j)
                    faces.append(f[::-1] if flip else f)
                base = b
            bulge = -max(abs(bulge) - r, 0.0)
            cen = cen.copy(); cen[1] -= r
        verts.append((cen[0], cen[1] + bulge, cen[2]))
        ci = len(verts) - 1
        for j in range(m):
            j2 = (j + 1) % m
            f = (ci, base + j, base + j2)
            faces.append(f[::-1] if flip else f)
    if END_CAP_LOG:
        print("end caps", json.dumps(END_CAP_LOG))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.validate()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    return o, ys, c
