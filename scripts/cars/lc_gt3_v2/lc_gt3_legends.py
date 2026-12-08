"""The cabin's printed legends and screen pages: where each stands, shared by the cabin builder (lc_gt3_cockpit.py,
which places the switches and the labels' plates) and the texture maker (textures/make_lc_gt3_textures.py, which draws
them). Plain Python: no Blender, no Pillow.

A "sheet" is one flat picture laid over a part by planar projection (lc_gt3_materials.py, UV mode "sheet"): its size in
metres and its picture's size in pixels. Positions are metres from the sheet's centre, x to the reader's right, y up.
The words are plain function names (IGN, PIT, WIPER ...): no brands, no logos.
"""

# ---- the console's switch panel: a black anodised plate, its legends engraved white -------------------------------
CONSOLE_PANEL = (0.232, 0.318)                                          # the panel's frame (lc_gt3_cockpit.build_console)
CONSOLE = dict(size=(CONSOLE_PANEL[0] - 0.016, CONSOLE_PANEL[1] - 0.016), px=(1024, 1432), file="legend_console.png")
TOGGLE_Y, TOGGLE_X = 0.118, [-0.084 + 0.036 * j for j in range(4)]      # four guarded toggles
STARTER = (0.078, 0.116)
BUTTON_X, BUTTON_Y = [-0.084 + 0.042 * j for j in range(5)], [0.066, 0.026]    # two rows of five push buttons
ROTARY_X, ROTARY_Y = [-0.070 + 0.070 * j for j in range(3)], -0.030
PULL_X, PULL_Y = [-0.052, 0.052], -0.105
TOGGLE_WORDS = ("IGN", "FUEL", "FAN", "LIGHT")
BUTTON_WORDS = (("PIT", "RAIN", "WIPER", "RADIO", "DRINK"), ("N", "REV", "HAZ", "FLASH", "MARK"))
ROTARY_WORDS = ("MAP", "TC", "ABS")
PULL_WORDS = ("FIRE", "MASTER")


def console_items():
    """[(x, y, word, cap height in metres, tone)]: tone "w" white, "r" red, "a" amber"""
    out = [(x, TOGGLE_Y + 0.0255, w, 0.0030, "w") for x, w in zip(TOGGLE_X, TOGGLE_WORDS)]
    out.append((STARTER[0], STARTER[1] + 0.0265, "START", 0.0030, "r"))
    for row, y in enumerate(BUTTON_Y):
        out += [(x, y - 0.0185, w, 0.0026, "w") for x, w in zip(BUTTON_X, BUTTON_WORDS[row])]
    out += [(x, ROTARY_Y - 0.0335, w, 0.0030, "w") for x, w in zip(ROTARY_X, ROTARY_WORDS)]
    out += [(x, PULL_Y - 0.0395, w, 0.0030, "r" if j == 0 else "a") for j, (x, w) in enumerate(zip(PULL_X, PULL_WORDS))]
    return out


def console_rules():
    """Thin frames round the toggles and round the buttons with their rotaries: [(x0, y0, x1, y1)]"""
    return [(-0.104, 0.092, 0.104, 0.148), (-0.104, -0.070, 0.104, 0.086)]


def rotary_ticks():
    """The numbers round each of the console's rotaries: [(x, y, word, cap height)]"""
    import math
    out = []
    for x in ROTARY_X:
        for j in range(9):
            a = math.radians(-120 + 30 * j)
            out.append((x + math.sin(a) * 0.0295, ROTARY_Y + math.cos(a) * 0.0295 - 0.0002, str(j + 1), 0.0019))
    return out


# ---- the wheel: a label by each control, as a race team sticks them on ------------------------------------------------
# (x, z) on the wheel's face as lc_gt3_cockpit.steering_wheel draws it: +x the driver's LEFT, z up
WHEEL = dict(size=(0.32, 0.18), centre=(0.0, -0.01), px=(2048, 1152), file="legend_wheel.png")
WHEEL_BUTTONS = ((0.071, 0.047), (0.104, 0.029), (0.129, 0.021), (0.129, -0.006), (0.101, 0.004), (0.110, -0.022))
WHEEL_WORDS = {1: ("RADIO", "PIT", "FLASH", "WIPER", "N", "RAIN"), -1: ("DRINK", "PAGE", "TC+", "TC-", "ABS", "OK")}
WHEEL_ROTARIES = ((0.046, -0.050, "TC"), (0.0, -0.062, "MAP"), (-0.046, -0.050, "ABS"))
WHEEL_THUMBS = ((0.072, -0.014, "BB"), (-0.072, -0.014, "MIX"))
LABEL = (0.0125, 0.0040)        # a label's plate


def wheel_labels():
    """[(x, z, word, tone)]: each label's centre on the wheel's face. tone: "k" white on black, "y" black on yellow,
    "r" white on red, "t" black on teal"""
    out = []
    tones = {1: ("k", "y", "k", "k", "r", "k"), -1: ("t", "k", "k", "k", "k", "t")}
    for sgn in (1, -1):
        for (x, z), w, tone in zip(WHEEL_BUTTONS, WHEEL_WORDS[sgn], tones[sgn]):
            out.append((sgn * x, z - 0.0118, w, tone))
    out += [(x, z + 0.0245, w, "k") for x, z, w in WHEEL_ROTARIES]
    out += [(x, z - 0.0150, w, "k") for x, z, w in WHEEL_THUMBS]
    return out


# ---- the screens' pages (still pictures; in the game the wheel's is redrawn live on the INT_DISPLAY material) ----
WHEEL_SCREEN = dict(size=(0.0860, 0.0500), px=(512, 298), file="display_wheel.png")       # 1.72 : 1, the game's page
# 4:3, the game's GT3 DDU page (gt3-dash-display.ts DDU_PAGE, 800 x 600) runs on it live
DASH_SCREEN = dict(size=(0.104, 0.078), px=(800, 600), file="display_dash.png")
