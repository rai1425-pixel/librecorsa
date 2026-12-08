"""Tileable PBR textures for the LC-GT3 (scripts/cars/lc_gt3_v2/lc_gt3_materials.py), made from nothing with numpy.

    python3 scripts/cars/lc_gt3_v2/textures/make_lc_gt3_textures.py [--out DIR] [--preview sheet.png]

Needs numpy and Pillow (not Blender). Every map tiles (built on periodic grids and FFT-filtered noise) except the brake
disc's, which is laid out round the disc's centre. Colour maps are sRGB modulators (mean ~0.75) that the material's
base colour factor tints, so one map serves several colours and a far LOD's "factor x map mean" stays right. Data
maps: normal (OpenGL / glTF: +G up), ORM-style packs (R occlusion, G roughness, B metalness: glTF's channels, so the
exporter embeds the file as it is) and the carbon's anisotropy (glTF KHR_materials_anisotropy: RG direction, B
strength). The only logo is LibreCorsa's own mark on the nose badge, made from the brand's icon; the only text is the
cabin's own legends (below).

Sizes (the real-world tile each covers, as lc_gt3_materials.py maps them):
    carbon_twill_*     512 px, 64 mm: 2x2 twill, 16 tows of 4 mm a side
    grille_mesh_*      512 px, 64 mm: expanded-metal diamonds 16 x 8 mm, 1.5 mm strands
    tyre_rubber_*      512 px, 96 mm: rubber grain and circumferential scuffing
    fabric_weave_*     512 px, 40 mm: seat cloth, 1 mm twill yarns
    alcantara_*        512 px, 48 mm: suede nap
    brake_disc_*       512 px, the disc's 0.4 m square: friction ring, curved slots, vent edge strip in a corner
    legend_console.png 1024 x 1432, the switch panel's 216 x 302 mm plate: plain function names engraved white
    legend_wheel.png   2048 x 1152, the wheel's face (320 x 180 mm): the label by each of its controls
    display_*.png      the wheel's and the dash's screen pages (emissive stills; the game redraws the wheel's live)
    nose_emblem.png    512 px, the nose badge's field: public/branding/icon-512.png (the LibreCorsa mark, which
                       `npm run brand` draws from src/components/ui/logo/geometry.ts), its clear corners filled
The legends and pages are laid out by ../lc_gt3_legends.py and set in Inter (SIL Open Font License) where it is
installed, else DejaVu Sans Bold; they are drawn, not random, so --only legends,displays repeats them exactly.
"""
import argparse
import os
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261206)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------
def fft_noise(n, f_lo, f_hi, aniso=(1.0, 1.0), power=1.0, seed=None):
    """Periodic band-limited noise on an n x n grid, unit variance. f in cycles per tile; aniso scales the x and y
    frequencies (aniso=(1, 8): features 8x longer in y than in x, i.e. streaks along y)"""
    rng = np.random.default_rng(seed) if seed is not None else RNG
    w = rng.standard_normal((n, n))
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.fftfreq(n)[None, :] * n
    f = np.sqrt((fx * aniso[0]) ** 2 + (fy * aniso[1]) ** 2)
    band = np.exp(-0.5 * (np.log(np.maximum(f, 1e-6) / np.sqrt(f_lo * f_hi)) / (0.5 * np.log(f_hi / f_lo) + 1e-6)) ** 2)
    band[0, 0] = 0
    band *= np.maximum(f, 1e-6) ** (-power + 1.0) if power != 1.0 else 1.0
    out = np.real(np.fft.ifft2(np.fft.fft2(w) * band))
    return (out - out.mean()) / (out.std() + 1e-12)


def blur_periodic(a, sigma_px):
    """Gaussian blur with wrap-around (FFT)"""
    n, m = a.shape
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(m)[None, :]
    g = np.exp(-2 * (np.pi * sigma_px) ** 2 * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * g))


def normal_from_height(h_mm, px_mm, strength=1.0, wrap=True):
    """OpenGL-convention normal map (G up) from a height field in mm on pixels px_mm wide"""
    if wrap:
        dx = (np.roll(h_mm, -1, 1) - np.roll(h_mm, 1, 1)) / (2 * px_mm)
        dy = (np.roll(h_mm, -1, 0) - np.roll(h_mm, 1, 0)) / (2 * px_mm)
    else:
        dy, dx = np.gradient(h_mm, px_mm)
    # image rows run down, the tangent frame's v runs up
    n = np.stack([-dx * strength, dy * strength, np.ones_like(h_mm)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def down2(a):
    """Box-filter 2x downsample (the maps are made at twice their size, then averaged)"""
    if a.ndim == 2:
        return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def renorm(n):
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def u8(a):
    return np.clip(np.round(a * 255), 0, 255).astype(np.uint8)


def shrink(a, size):
    """Box-filter a map down to size x size (powers of two)"""
    while size and a.shape[0] > size:
        a = down2(a)
    return a


def save_jpg(path, rgb01, q=90, size=None):
    Image.fromarray(u8(shrink(rgb01, size))).save(path, "JPEG", quality=q, subsampling=0, optimize=True)


def save_png(path, rgb01):
    Image.fromarray(u8(rgb01)).save(path, "PNG", optimize=True)


def save_normal(path, n, q=90, size=None):
    save_jpg(path, renorm(shrink(n, size)) * 0.5 + 0.5, q)


def save_color(path, lin_rgb, q=88, size=None):
    """A linear colour (modulator) stored sRGB"""
    save_jpg(path, lin2srgb(shrink(lin_rgb, size)), q)


def save_orm(path, ao, rough, metal, q=88, size=None):
    save_jpg(path, shrink(np.stack([ao, rough, metal], -1), size), q)


# ---------------------------------------------------------------------------------------------------------------
# Carbon fibre, 2x2 twill
# ---------------------------------------------------------------------------------------------------------------
def carbon(out, size=512, tows=16, tile_mm=64.0):
    S = size * 2
    t = S / tows
    px = tile_mm / S
    y, x = np.mgrid[0:S, 0:S] + 0.5
    ci, cj = np.floor(x / t).astype(int), np.floor(y / t).astype(int)
    fx, fy = x / t - ci, y / t - cj
    warp_top = ((ci - cj) % 4) < 2           # warp (fibres along y) over two, under two, stepping one per row
    gap = 0.07                                # resin between tows, share of the pitch

    def lens(f):
        s = np.clip(np.abs(2 * f - 1) / (1 - gap), 0, 1.0001)
        return np.where(s < 1, (1 - np.minimum(s, 1) ** 2) ** 0.4, 0.0)

    # where along its float a tow is (0..2 tows): it rises out of the weave and dives back in
    tw = np.mod(y / t - (ci - 1), 4.0)        # warp: over for tw in [0, 2)
    tf = np.mod(x / t - (cj + 2), 4.0)        # weft: over for tf in [0, 2)
    along_w = np.sin(np.pi * np.clip(tw, 0, 2) / 2) ** 0.45
    along_f = np.sin(np.pi * np.clip(tf, 0, 2) / 2) ** 0.45
    across = np.where(warp_top, lens(fx), lens(fy))
    along = np.where(warp_top, along_w, along_f)

    # each float its own: tows vary in brightness and gloss (lay-up, resin, a touch of twist)
    span_w = np.floor((y / t - (ci - 1)) / 4).astype(int)
    span_f = np.floor((x / t - (cj + 2)) / 4).astype(int)
    rid = np.where(warp_top, ci * 131 + (span_w % (tows // 4 + 1)) * 17, 7919 + cj * 131 + (span_f % (tows // 4 + 1)) * 17)
    lut = RNG.random(rid.max() + 1)
    tow_var = lut[rid] - 0.5

    # fibre streaks: long along the fibres, fine across
    st_w = fft_noise(S, 60, 250, aniso=(1.0, 14.0))     # varies along x: streaks run along y
    st_f = fft_noise(S, 60, 250, aniso=(14.0, 1.0))
    streak = np.where(warp_top, st_w, st_f)
    mottle = fft_noise(S, 2, 10)

    h = 0.075 * across * (0.55 + 0.45 * along) + 0.0025 * streak * across + 0.004 * mottle
    h = blur_periodic(h, 0.7)
    n = normal_from_height(h, px)

    tow_mask = across > 0.02
    crease = 1 - along
    # colour: warp and weft read a shade apart, a little per float and per streak, resin darker
    c = 0.80 + 0.10 * np.where(warp_top, 1.0, -0.6) * 0.5 + 0.10 * tow_var + 0.05 * streak
    c = c * (0.55 + 0.45 * across ** 0.3) * (1 - 0.25 * crease)
    c = np.where(tow_mask, c, 0.42)
    col = np.stack([c, c, c * 1.04], -1)
    rough = np.clip(0.60 + 0.05 * tow_var + 0.035 * streak + 0.10 * crease * tow_mask, 0.3, 0.85)
    rough = np.where(tow_mask, rough, 0.48)
    ao = np.clip(0.75 + 0.25 * across ** 0.5 * (0.6 + 0.4 * along), 0, 1)
    # anisotropy: highlights drawn across the fibres (three / glTF: the direction roughness stretches along)
    dirx = np.where(warp_top, 1.0, 0.0)
    diry = np.where(warp_top, 0.0, 1.0)
    strength = np.clip(across * 3, 0, 1) * (0.6 + 0.4 * along)

    n = renorm(down2(n))
    save_normal(os.path.join(out, "carbon_twill_normal.jpg"), n)
    save_color(os.path.join(out, "carbon_twill_color.jpg"), down2(col))
    save_orm(os.path.join(out, "carbon_twill_orm.jpg"), down2(ao), down2(rough), np.zeros((size, size)))
    an = np.stack([down2(dirx) * 0.5 + 0.5, down2(diry) * 0.5 + 0.5, down2(strength)], -1)
    save_png(os.path.join(out, "carbon_twill_aniso.png"), an)


# ---------------------------------------------------------------------------------------------------------------
# Grille: expanded metal, diamonds 16 x 8 mm, strands tilted like louvres
# ---------------------------------------------------------------------------------------------------------------
def grille(out, size=512, tile_mm=64.0, lw=16.0, sw=8.0, strand=1.5):
    S = size * 2
    px = tile_mm / S
    y, x = (np.mgrid[0:S, 0:S] + 0.5) * px
    # staggered diamond centres: rows every sw/2, shifted lw/2 on odd rows
    r = np.floor(y / (sw / 2) + 0.5)
    best = np.full(x.shape, 9.0)
    bdx = np.zeros_like(x)
    bdy = np.zeros_like(x)
    for dr in (-1, 0, 1):
        rr = r + dr
        cy = rr * sw / 2
        off = np.where(np.mod(rr, 2) == 1, lw / 2, 0.0)
        cx = np.floor((x - off) / lw + 0.5) * lw + off
        for dc in (-1, 0, 1):
            ccx = cx + dc * lw
            dx, dy = x - ccx, y - cy
            d = np.abs(dx) / (lw / 2) + np.abs(dy) / (sw / 2)
            m = d < best
            best = np.where(m, d, best)
            bdx = np.where(m, dx, bdx)
            bdy = np.where(m, dy, bdy)
    # distance (mm) from the diamond's edge, inwards: the edge's normal distance is d_edge * (1 - d)
    d_edge = (lw / 2) * (sw / 2) / np.hypot(lw / 2, sw / 2)
    e = (1 - best) * d_edge                    # 0 on the strand's centre line, grows into the opening
    half = strand / 2
    strand_m = np.clip((half - e) / (0.12 * strand) + 0.5, 0, 1)    # 1 on the strand, soft edge
    # the strand's face is tilted (the sheet was slit and stretched): normal leans towards -v; rounded edges
    prof = np.clip(e / half, 0, 1)
    bevel = np.where(e < half, np.sqrt(np.clip(1 - prof ** 2, 0, 1)), 0.0)
    hgt = 0.35 * bevel + 0.0
    # which side of the strand the pixel is on (towards its diamond's centre): for the bevel's direction
    gx = -np.sign(bdx) / (lw / 2)
    gy = -np.sign(bdy) / (sw / 2)
    gl = np.hypot(gx, gy)
    gx, gy = gx / gl, gy / gl                  # unit vector from the opening towards its edge, in the image plane
    slope = np.where(e < half, prof / np.sqrt(np.clip(1 - prof ** 2, 1e-3, 1)), 0) * 0.9
    tilt = 0.55                                # tan of the strand face's lean
    # image y runs down: a lean "up the image" is +G
    nx = (-gx * slope) * strand_m
    ny = (gy * slope + tilt) * strand_m
    grain = fft_noise(S, 40, 240) * 0.04
    n = np.stack([nx + grain * strand_m, ny, np.ones_like(nx)], -1)
    # through the openings: the duct behind, facing back at us, out of focus
    n = np.where(strand_m[..., None] > 0.5, n, np.stack([np.zeros_like(nx), np.zeros_like(nx), np.ones_like(nx)], -1))
    n = renorm(n)
    # colour: satin black strands, catching a little more on their leaning top; the openings near black
    hole_depth = np.clip(e - half, 0, None)
    hole = 0.02 + 0.10 * np.exp(-hole_depth / 0.35)          # strand's shadowed side wall fading into the dark
    c = np.where(strand_m > 0.5, 0.80 + 0.12 * bevel + 0.04 * grain * 10, hole)
    c = strand_m * c + (1 - strand_m) * hole
    col = np.stack([c, c, c * 1.03], -1)
    rough = strand_m * (0.42 + 0.08 * (1 - bevel) + 0.03 * grain * 10) + (1 - strand_m) * 0.92
    ao = strand_m * (0.85 + 0.15 * bevel) + (1 - strand_m) * 0.25
    save_normal(os.path.join(out, "grille_mesh_normal.jpg"), renorm(down2(n)))
    save_color(os.path.join(out, "grille_mesh_color.jpg"), down2(col), size=256)
    save_orm(os.path.join(out, "grille_mesh_orm.jpg"), down2(ao), down2(rough), np.zeros((size, size)), size=256)


# ---------------------------------------------------------------------------------------------------------------
# Tyre rubber: compound grain, circumferential scuffs (u runs round the tyre)
# ---------------------------------------------------------------------------------------------------------------
def tyre(out, size=512, tile_mm=96.0):
    S = size * 2
    px = tile_mm / S
    grain = fft_noise(S, 50, 240)
    pores = np.clip(fft_noise(S, 120, 250) - 1.6, 0, None)
    scuff = fft_noise(S, 20, 240, aniso=(12.0, 1.0))        # streaks along u (image x): round the tyre
    blotch = fft_noise(S, 2, 8)
    h = 0.010 * grain - 0.02 * pores + 0.006 * scuff
    n = normal_from_height(h, px)
    rough = np.clip(0.80 + 0.03 * grain - 0.05 * np.clip(scuff, 0, None) + 0.03 * blotch + 0.05 * pores, 0.6, 0.92)
    c = np.clip(0.80 + 0.04 * grain + 0.05 * blotch - 0.04 * np.clip(scuff, 0, None), 0, 1)
    save_normal(os.path.join(out, "tyre_rubber_normal.jpg"), renorm(down2(n)))
    save_orm(os.path.join(out, "tyre_rubber_orm.jpg"), np.ones((size, size)), down2(rough), np.zeros((size, size)), size=256)
    save_color(os.path.join(out, "tyre_rubber_color.jpg"), np.repeat(down2(c)[..., None], 3, -1), size=256)


# ---------------------------------------------------------------------------------------------------------------
# Seat cloth: 2/2 twill of 1 mm yarns, with fuzz
# ---------------------------------------------------------------------------------------------------------------
def fabric(out, size=256, tile_mm=40.0, yarns=28):
    S = size * 2
    t = S / yarns
    px = tile_mm / S
    y, x = np.mgrid[0:S, 0:S] + 0.5
    ci, cj = np.floor(x / t).astype(int), np.floor(y / t).astype(int)
    fx, fy = x / t - ci, y / t - cj
    up = ((ci + cj) % 4) < 2

    def yarn(f):
        return np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1))

    tw = np.mod(y / t - ci, 4.0)
    tf = np.mod(x / t - (cj + 2), 4.0)
    al_w = np.sin(np.pi * np.clip(np.mod(y / t - (ci + 2), 4.0), 0, 2) / 2) ** 0.6
    al_f = np.sin(np.pi * np.clip(np.mod(x / t - cj, 4.0), 0, 2) / 2) ** 0.6
    across = np.where(up, yarn(fx), yarn(fy))
    along = np.where(up, al_w, al_f)
    # plies twisted in the yarn: diagonal ridges
    twist = np.where(up, np.sin(2 * np.pi * (fx * 1.0 + y / t * 3.0)), np.sin(2 * np.pi * (fy * 1.0 + x / t * 3.0)))
    fuzz = fft_noise(S, 40, 120)
    h = 0.18 * across * (0.5 + 0.5 * along) + 0.015 * twist * across + 0.02 * fuzz
    h = blur_periodic(h, 0.8)
    n = normal_from_height(h, px, strength=0.9)
    c = np.clip(0.72 + 0.18 * across * along + 0.05 * fuzz + 0.03 * np.where(up, 1, -1), 0, 1)
    rough = np.clip(0.86 - 0.04 * across * along + 0.03 * fuzz, 0.7, 0.92)
    save_normal(os.path.join(out, "fabric_weave_normal.jpg"), renorm(down2(n)))
    save_color(os.path.join(out, "fabric_weave_color.jpg"), np.repeat(down2(c)[..., None], 3, -1))
    save_orm(os.path.join(out, "fabric_weave_orm.jpg"), down2(0.7 + 0.3 * across), down2(rough), np.zeros((size, size)))


# ---------------------------------------------------------------------------------------------------------------
# Alcantara (suede): fine fibre fuzz, nap patches that lie different ways
# ---------------------------------------------------------------------------------------------------------------
def alcantara(out, size=256, tile_mm=48.0):
    S = size * 2
    px = tile_mm / S
    fibre = fft_noise(S, 60, 120)
    fibre2 = fft_noise(S, 25, 70)
    nap = fft_noise(S, 3, 12)
    nap2 = fft_noise(S, 6, 20)
    h = 0.006 * fibre + 0.008 * fibre2 + 0.03 * nap
    n = normal_from_height(h, px)
    # the nap lying one way or another shows lighter or darker
    c = np.clip(0.78 + 0.08 * nap + 0.04 * nap2 + 0.04 * fibre2, 0, 1)
    rough = np.clip(0.86 + 0.03 * nap - 0.02 * fibre2, 0.75, 0.93)
    save_normal(os.path.join(out, "alcantara_normal.jpg"), renorm(down2(n)))
    save_color(os.path.join(out, "alcantara_color.jpg"), np.repeat(down2(c)[..., None], 3, -1))
    save_orm(os.path.join(out, "alcantara_orm.jpg"), np.ones((size, size)), down2(rough), np.zeros((size, size)))


# ---------------------------------------------------------------------------------------------------------------
# Brake disc: laid out round its centre on a 0.4 m square (UV 0.5, 0.5 is the axle); the corner square
# (u, v < CORNER) holds the vented edge, which the disc's outer and inner rims map into
# ---------------------------------------------------------------------------------------------------------------
DISC_SPAN_M = 0.40
DISC_R = (0.13, 0.19)
CORNER = 0.125


def brake_disc(out, size=512, slots=0):
    """The disc's faces about its centre over a 0.40 m square, ring 130..190 mm (lc_gt3_materials maps each disc's own
    outer radius onto 190 mm), and the corner square for the rims seen edge on. slots=0 (the default, for discs whose
    grooves and vanes are modelled, as lc_gt3_wheels' are): a plain lathe-finished ring and a plain as-cast edge.
    slots>0 paints that many curved slots and a vane per edge face, for a plain revolved disc (v1's build_wheel)."""
    S = size * 2
    px_m = DISC_SPAN_M / S
    y, x = np.mgrid[0:S, 0:S] + 0.5
    X = (x / S - 0.5) * DISC_SPAN_M
    Y = (0.5 - y / S) * DISC_SPAN_M
    r = np.hypot(X, Y)
    a = np.arctan2(Y, X)
    r0, r1 = DISC_R
    band = (r - r0) / (r1 - r0)                    # 0 inner edge .. 1 outer edge
    on = (band > -0.02) & (band < 1.02)
    # pad track: polished between 6% and 94% of the ring, concentric lathe and wear lines
    track = np.clip((band - 0.05) / 0.04, 0, 1) * np.clip((0.95 - band) / 0.04, 0, 1)
    rr = r * 1000.0
    lines = (np.sin(rr * 2 * np.pi / 0.45) * 0.5 + np.sin(rr * 2 * np.pi / 1.7 + 1.3) * 0.35
             + fft_noise(S, 30, 240) * 0.25)
    # curved slots: arcs that sweep back as they go out
    sl = np.zeros_like(r)
    for k in range(slots):
        a0 = 2 * np.pi * k / slots
        # slot centre line: angle = a0 + sweep * (band - 0.2), band in [0.2, 0.8]
        sweep = 0.32
        b = np.clip(band, 0.18, 0.82)
        ac = a0 + sweep * (b - 0.2)
        da = np.angle(np.exp(1j * (a - ac)))
        dist_mm = np.abs(da) * r * 1000.0
        inside = (band > 0.2) & (band < 0.8)
        endcap = np.where(inside, 0.0, np.minimum(np.abs(band - 0.2), np.abs(band - 0.8)) * (r1 - r0) * 1000.0)
        d = np.hypot(dist_mm, endcap)
        sl = np.maximum(sl, np.clip((1.3 - d) / 0.5, 0, 1))
    h = 0.004 * lines * track - 0.4 * sl
    h_mm = blur_periodic(h, 0.8)
    n = normal_from_height(h_mm, px_m * 1000.0, wrap=False)
    # colour (linear, metal F0): grey iron, the pad track a touch brighter, the unswept edges and slots darker and
    # browner, a faint heat tint across the middle
    steel = np.array([0.50, 0.50, 0.50])
    tint = 0.5 + 0.5 * np.cos(2 * np.pi * (band * 1.3 + 0.1))
    heat = np.stack([0.96 + 0.06 * tint, 0.95 + 0.0 * tint, 1.0 - 0.06 * tint], -1)
    # (the track: run-in iron under a faint grey pad-transfer film, matte rather than polished)
    col = steel * heat * (0.70 + 0.06 * track[..., None] + 0.03 * lines[..., None] * track[..., None])
    oxide = np.array([0.36, 0.30, 0.26])
    edge = (1 - track)[..., None]
    col = col * (1 - 0.6 * edge) + oxide * 0.6 * edge
    col = col * (1 - 0.7 * sl[..., None])
    rough = 0.47 + 0.03 * lines * track + 0.15 * (1 - track) + 0.12 * sl
    metal = 0.9 - 0.3 * (1 - track) - 0.45 * sl
    # off the disc (bore and beyond): plain machined steel
    col = np.where(on[..., None], col, steel * 0.75)
    rough = np.where(on, rough, 0.5)
    metal = np.where(on, metal, 0.9)
    n = np.where(on[..., None], n, np.array([0.0, 0.0, 1.0]))
    # the corner: the vented rim seen edge on. u across one 7.5 deg face (one vane and one channel), v across the
    # 32 mm thickness (cheek, vents, cheek)
    # (slots=0: the same square as plain as-cast iron, the vents being geometry)
    cu = x / S / CORNER
    cv = (1 - y / S) / CORNER
    corner = (cu < 1) & (cv < 1)
    if slots:
        vent = (cv > 0.3) & (cv < 0.7) & (np.abs(cu - 0.5) < 0.3)
        vsoft = np.clip(np.minimum(np.minimum(cv - 0.3, 0.7 - cv), 0.3 - np.abs(cu - 0.5)) / 0.04, 0, 1)
        vsoft = np.where(vent, vsoft, 0.0)
    else:
        vsoft = np.zeros_like(cu)
    cast = fft_noise(S, 20, 160)
    ccol = np.array([0.30, 0.27, 0.25]) * (1 + 0.08 * cast[..., None]) * (1 - 0.92 * vsoft[..., None])
    col = np.where(corner[..., None], ccol, col)
    rough = np.where(corner, 0.62 + 0.04 * cast + 0.3 * vsoft, rough)
    metal = np.where(corner, 0.85 - 0.6 * vsoft, metal)
    n = np.where(corner[..., None], np.array([0.0, 0.0, 1.0]), n)
    save_normal(os.path.join(out, "brake_disc_normal.jpg"), renorm(down2(n)))
    save_jpg(os.path.join(out, "brake_disc_color.jpg"), lin2srgb(down2(col)), 88)
    save_orm(os.path.join(out, "brake_disc_orm.jpg"), np.ones((size, size)), np.clip(down2(rough), 0, 1), np.clip(down2(metal), 0, 1))


# ---------------------------------------------------------------------------------------------------------------
# The cabin's legends and screen pages (lc_gt3_legends.py says where each stands)
# ---------------------------------------------------------------------------------------------------------------
FONTS = ("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
SS = 3      # drawn this many times larger, then reduced


def _font(cap_px):
    """A font whose capitals stand cap_px high: Inter (SIL OFL) where installed, else DejaVu, else Pillow's own"""
    from PIL import ImageFont
    for path in FONTS:
        if os.path.isfile(path):
            f = ImageFont.truetype(path, 100)
            b = f.getbbox("H")
            return ImageFont.truetype(path, max(4, int(round(100 * cap_px / (b[3] - b[1])))))
    return ImageFont.load_default(max(4, int(round(cap_px * 1.4))))


def _word(d, xy, word, cap_px, fill, anchor="mm"):
    d.text(xy, word, font=_font(cap_px), fill=fill, anchor=anchor)


def _legends():
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    import lc_gt3_legends as LG
    return LG


def legends(out):
    """legend_console.png: the switch panel's plate, black anodised with white engraving. legend_wheel.png: the
    wheel's labels, each where its plate stands on the wheel's face (the rest is never seen)"""
    from PIL import ImageDraw
    LG = _legends()
    tone = {"w": (226, 226, 220), "r": (222, 52, 44), "a": (238, 172, 36)}
    (w, h), (W, H) = LG.CONSOLE["size"], LG.CONSOLE["px"]
    im = Image.new("RGB", (W * SS, H * SS), (17, 17, 19))
    d = ImageDraw.Draw(im)
    k = W * SS / w

    def at(x, y):
        return ((x / w + 0.5) * W * SS, (0.5 - y / h) * H * SS)

    for x0, y0, x1, y1 in LG.console_rules():
        (ax, ay), (bx, by) = at(x0, y1), at(x1, y0)
        d.rounded_rectangle([ax, ay, bx, by], radius=0.004 * k, outline=(96, 98, 102), width=max(1, int(0.00035 * k)))
    for x, y, word, cap, t in LG.console_items():
        _word(d, at(x, y), word, cap * k, tone[t])
    for x, y, word, cap in LG.rotary_ticks():
        _word(d, at(x, y), word, cap * k, (170, 172, 176))
    im.resize((W, H), Image.LANCZOS).save(os.path.join(out, LG.CONSOLE["file"]), "PNG", optimize=True)

    (w, h), (W, H), (cx, cz) = LG.WHEEL["size"], LG.WHEEL["px"], LG.WHEEL["centre"]
    im = Image.new("RGB", (W * SS, H * SS), (10, 10, 11))
    d = ImageDraw.Draw(im)
    k = W * SS / w
    plate = {"k": ((14, 14, 15), (236, 236, 230)), "y": ((244, 200, 20), (12, 12, 12)), "r": ((206, 38, 34), (245, 245, 240)),
             "t": ((0, 150, 160), (8, 10, 10))}
    lw, lh = LG.LABEL
    for x, z, word, t in LG.wheel_labels():
        px, py = (0.5 - (x - cx) / w) * W * SS, (0.5 - (z - cz) / h) * H * SS      # +x is the driver's left
        bg, fg = plate[t]
        d.rectangle([px - (lw / 2 + 0.001) * k, py - (lh / 2 + 0.001) * k, px + (lw / 2 + 0.001) * k, py + (lh / 2 + 0.001) * k], fill=bg)
        if t == "k":
            d.rounded_rectangle([px - lw / 2 * k + 3, py - lh / 2 * k + 3, px + lw / 2 * k - 3, py + lh / 2 * k - 3], radius=0.0008 * k, outline=(120, 122, 126), width=2)
        _word(d, (px, py), word, 0.0023 * k, fg)
    im.resize((W, H), Image.LANCZOS).save(os.path.join(out, LG.WHEEL["file"]), "PNG", optimize=True)


def displays(out):
    """display_wheel.png and display_dash.png: the screens' pages as stills (emissive maps). The game redraws the
    wheel's and the dash's live (the dash's after its GT3 DDU page)"""
    from PIL import ImageDraw
    LG = _legends()
    white, dim, teal, green, amber, red = (240, 244, 246), (128, 138, 150), (0, 200, 210), (60, 230, 110), (255, 190, 40), (255, 60, 50)

    def rev_bar(d, x0, y0, x1, y1, n, lit):
        g = (x1 - x0) / n
        for j in range(n):
            c = green if j < n * 0.6 else amber if j < n * 0.8 else red
            if j >= lit:
                c = (26, 30, 34)
            d.rounded_rectangle([x0 + j * g + g * 0.08, y0, x0 + (j + 1) * g - g * 0.08, y1], radius=(y1 - y0) * 0.25, fill=c)

    def run(d, x, y, label, value, cap, colour):
        """A small label and its value after it on one line; returns where the line ends"""
        _word(d, (x, y), label, cap * 0.72, dim, "lm")
        x += _font(cap * 0.72).getlength(label) + cap * 0.9
        _word(d, (x, y), value, cap, colour, "lm")
        return x + _font(cap).getlength(value)

    def pair(d, x, y, label, value, cap, colour=white, anchor="lm"):
        _word(d, (x, y), label, cap * 0.42, dim, anchor)
        _word(d, (x, y + cap * 1.05), value, cap, colour, anchor)

    # ---- the wheel's page
    W, H = (v * SS for v in LG.WHEEL_SCREEN["px"])
    im = Image.new("RGB", (W, H), (2, 3, 4))
    d = ImageDraw.Draw(im)
    rev_bar(d, W * 0.03, H * 0.04, W * 0.97, H * 0.13, 15, 10)
    d.rounded_rectangle([W * 0.385, H * 0.20, W * 0.615, H * 0.80], radius=H * 0.04, outline=teal, width=max(2, int(H * 0.012)))
    _word(d, (W * 0.5, H * 0.50), "4", H * 0.42, white)
    pair(d, W * 0.04, H * 0.25, "KM/H", "187", H * 0.15)
    pair(d, W * 0.04, H * 0.58, "LAP 7", "1:42.318", H * 0.085)
    pair(d, W * 0.96, H * 0.25, "DELTA", "-0.214", H * 0.11, green, "rm")
    pair(d, W * 0.96, H * 0.58, "FUEL L", "38.2", H * 0.11, white, "rm")
    d.line([W * 0.03, H * 0.855, W * 0.97, H * 0.855], fill=(40, 46, 52), width=max(1, int(H * 0.006)))
    for j, (lab, val) in enumerate((("TC", "4"), ("ABS", "3"), ("MAP", "2"), ("BB", "56.5"))):
        run(d, W * (0.05 + 0.235 * j), H * 0.93, lab, val, H * 0.06, teal)
    im.resize(LG.WHEEL_SCREEN["px"], Image.LANCZOS).save(os.path.join(out, LG.WHEEL_SCREEN["file"]), "PNG", optimize=True)

    # ---- the dash's page: the game's GT3 DDU page as it shows mid-stint (gt3-dash-display.ts DDU, 800 x 600 units),
    # so the still and the live page look alike
    W, H = (v * SS for v in LG.DASH_SCREEN["px"])
    k = W / 800
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    edge = (70, 78, 88)

    def box(x, y, w, h, label, value, size, colour=white, fill=None):
        x, y, w, h = x * k, y * k, w * k, h * k
        if fill:
            d.rectangle([x, y, x + w, y + h], fill=fill)
        d.rectangle([x, y, x + w, y + h], outline=edge, width=max(2, int(3 * k)))
        cap = 0.72 * k        # the page's sizes are font sizes; _font takes the capitals' height
        lw = _font(22 * cap).getlength(label) + 14 * k
        d.rectangle([x + (w - lw) / 2, y - 12 * k, x + (w + lw) / 2, y + 12 * k], fill=(0, 0, 0))
        _word(d, (x + w / 2, y), label, 22 * cap, white)
        if value:
            _word(d, (x + w / 2, y + h / 2 + 6 * k), value, size * cap, (0, 0, 0) if fill else colour)

    # the rpm bar: segments to the limiter, lit to 6 000
    n = 32
    for j in range(n):
        x0 = (24 + 752 * j / n) * k
        c = green if j < n * 0.6 else amber if j < n * 0.8 else red
        if j >= 24:
            c = (22, 26, 30)
        d.rectangle([x0 + 2 * k, 44 * k, x0 + 752 / n * k - 2 * k, 84 * k], fill=c)
    box(16, 116, 112, 116, "LAP", "7", 64)
    box(144, 116, 112, 116, "POS", "3", 64)
    box(272, 116, 256, 116, "DELTA", "-0.214", 72, green)
    box(544, 116, 240, 116, "SPEED", "187", 84)
    box(16, 260, 240, 188, "TYRES °C", "", 10)
    for j, val in enumerate(("82", "84", "79", "81")):
        x, y = (30 + 110 * (j % 2)) * k, (276 + 84 * (j // 2)) * k
        d.rectangle([x, y, x + 102 * k, y + 76 * k], fill=(18, 92, 46))
        _word(d, (x + 51 * k, y + 40 * k), val, 52 * 0.72 * k, white)
    box(272, 260, 256, 188, "GEAR", "4", 180)
    box(544, 260, 72, 100, "ABS", "3", 56)
    box(628, 260, 72, 100, "TC", "4", 56)
    box(712, 260, 72, 100, "MAP", "2", 56)
    box(544, 384, 240, 64, "BIAS", "56.5", 44)
    box(16, 476, 344, 108, "LAP TIME", "1:12.618", 64)
    box(376, 476, 192, 108, "FUEL/LAP", "2.84", 60)
    box(584, 476, 200, 108, "FUEL L", "38.2", 60)
    im.resize(LG.DASH_SCREEN["px"], Image.LANCZOS).save(os.path.join(out, LG.DASH_SCREEN["file"]), "PNG", optimize=True)


def emblem(out):
    """nose_emblem.png: the LibreCorsa mark as the brand draws it, its clear corners filled with the badge's darkest
    colour (they fall outside the badge's outline, so only the texture's filtering ever reaches them)"""
    src = os.path.join(HERE, "..", "..", "..", "..", "public", "branding", "icon-512.png")
    im = Image.open(src).convert("RGBA")
    base = Image.new("RGBA", im.size, (0x07, 0x08, 0x0C, 255))
    base.alpha_composite(im)
    base.convert("RGB").save(os.path.join(out, "nose_emblem.png"), optimize=True)


def preview(out, sheet):
    names = sorted(f for f in os.listdir(out) if f.endswith((".jpg", ".png")))
    ims = [Image.open(os.path.join(out, f)).convert("RGB").resize((256, 256)) for f in names]
    cols = 6
    rows = (len(ims) + cols - 1) // cols
    W = Image.new("RGB", (cols * 256, rows * 256))
    for k, im in enumerate(ims):
        W.paste(im, ((k % cols) * 256, (k // cols) * 256))
    W.save(sheet)


def main():
    global RNG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--only", default=None)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--disc-slots", type=int, default=0,
                    help="paint this many curved slots (and edge vanes) on the brake disc, for an unslotted disc mesh")
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    makers = dict(carbon=carbon, grille=grille, tyre=tyre, fabric=fabric, alcantara=alcantara, brake_disc=brake_disc, legends=legends,
                  displays=displays, emblem=emblem)
    for k, f in makers.items():
        if o.only and k not in o.only.split(","):
            continue
        RNG = np.random.default_rng(zlib.crc32(k.encode()))  # per set: any --only run repeats a full run's maps
        f(o.out, slots=o.disc_slots) if k == "brake_disc" else f(o.out)
    total = 0
    for f in sorted(os.listdir(o.out)):
        if f.endswith((".jpg", ".png")):
            s = os.path.getsize(os.path.join(o.out, f))
            total += s
            print(f"{f:32s} {s / 1024:7.1f} KB")
    print(f"{'total':32s} {total / 1024:7.1f} KB")
    if o.preview:
        preview(o.out, o.preview)


if __name__ == "__main__":
    main()
