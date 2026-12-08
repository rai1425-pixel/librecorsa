# LC-GT3

LibreCorsa's own GT3 car: an original design that is not modelled on, and carries no branding from, any real car.

| | |
|---|---|
| Class | GT3 (FIA Appendix J, Art. 257A and the GT3 homologation regulations) |
| Layout | Front-mid engine (behind the front axle line), rear-wheel drive, rear transaxle |
| Engine | 5.4 L naturally aspirated flat-plane V8, dry sump, 8000 rpm limiter |
| Power | ≈ 408 kW (547 hp) at the crank on the BoP restrictors; 354 kW (475 hp) at the driveshafts under the BoP cap |
| Gearbox | Six-speed sequential, paddle shift; sprint and low-drag ratio sets |
| Weight | 1365 kg with driver, no fuel (the endurance BoP weight); 47.5 % front |
| Wheelbase / track | 2.70 m / 1.70 m front, 1.69 m rear |
| Wheels and tyres | 18 in centre-lock; GT3 slicks 315 front, 325 rear |
| Electronics | 12-position ABS, traction control on engine output (three dials); no stability control |

Physics: `src/lib/sim/gt3/LcGt3Config.ts`, `src/lib/sim/gt3/LcGt3Sim.ts`. Body: `scripts/cars/build_lc_gt3_v2.py` (on
`scripts/cars/build_lc_gt3_body.py`'s parts, cockpit and rig).
The car is in the registry as a preview (`preview: true`, reached by `?car=lc-gt3`) until its liveries are in.

## What the GT3 rules fix, and how the car meets them

Art. 257A governs how a homologated GT3 car is raced and checked; its numeric limits that bear on a simulated car:

- **Minimum weight and power are set by the balance of performance** (Art. 201, Art. 005): the LC-GT3 runs the same
  1365 kg and 354 kW driveshaft cap as the game's other GT3s.
- **Naturally aspirated engines pass the air-box depression test** (Art. 313.3): the engine is NA, with a sealed
  air box fed from the bonnet.
- **Stability control is forbidden; traction control may act on engine output only** (Art. 505): the car has ABS and
  an engine-side TC, no ESC.
- **Complete wheels at most 14 in wide and 28 in in diameter** (Art. 901): 18 in rims on 315/325 slicks
  (≈ 27 in diameter).
- **Ground clearance at least 50 mm** at any time (Art. 1200.1): static ride heights 55 mm front, 70 mm rear.
- **The wheel above the hub centreline must not be visible in plan or front view** (Art. 1102.1): the 1.70 m front
  and 1.69 m rear tracks put the tyres' outer faces at 1.0075 m a side on both axles, inside the body's 1.024 m
  half-width. The model is built on the same tracks (`TRACK_F`, `TRACK_R` in `scripts/cars/build_lc_gt3_body.py`).
- **Rain light within 10 cm of the centreline, at least 35 cm above the reference plane and 45 cm behind the rear wheel
  centreline** (Art. 503.3.c): on the centre line under the tail lozenge, 0.44 m up and 0.59 m behind the rear axle.
  The headlamps are the slit lamps at the nose's corners, with no extra lamps (Art. 503.1).
- **Side exhausts** may have bodywork protection up to 370 mm rearward (Art. 314); the noise limit is 110 dB(A).
- **Refuelling filler at least 300 mm behind the rearmost exhaust exit** (Art. 401): the quick-fill coupling sits in
  the right rear quarter, 0.35 m behind the side exits.
- **Overall width at most 2.05 m** without the mirrors: the body is 2.03 m wide, over the front wings' trailing
  edges, which stand proud of the doors (the shell's own lines stop at 1.024 m a side).

Source: FIA Appendix J, Art. 257A, 2026 edition (WMSC 23.06.2026),
<https://api.fia.com/system/files/documents/257a_2026_wmsc_2026.06.23_lg-mr.pdf>.

## Balance-of-performance check

`npx tsx scripts/physics/lc-gt3-straight.ts` (flat pad, auto gearbox, GT3 aids):

| Car | 0–100 km/h | 0–200 km/h | Standing km | Top speed |
|---|---|---|---|---|
| Mercedes-AMG GT3 | 3.82 s | 10.44 s | 20.61 s @ 256 km/h | 282 km/h |
| BMW M6 GT3 | 3.65 s | 10.13 s | 20.48 s @ 254 km/h | 275 km/h |
| LC-GT3 | 3.95 s | 10.46 s | 20.69 s @ 257 km/h | 283 km/h |

Cornering, braking and traction against speed (`scripts/ai/measure-ggv.ts --car lc-gt3`) are within ≈ 2 % of the
AMG's: its rearward weight and longer wheelbase corner a little better, and it brakes and pulls as the AMG does.

## Class reference

The car's numbers were checked against the front-engined GT3s in Assetto Corsa (BMW Z4 GT3, Mercedes SLS AMG GT3,
Mercedes-AMG GT3, Nissan GT-R GT3 and a Lexus RC F GT3 mod) for where the class sits. Only their numbers were read;
nothing of theirs is used. Their files share much of one template (the same dampers, gear lists and brake torque), and
AC's units for the diff, the inertia box and the bars differ from this sim's, so they bound the class rather than set
values.

| | Reference range | LC-GT3 |
|---|---|---|
| Mass with driver, no fuel | 1305–1375 kg | 1365 kg |
| Front weight | 48–55.5 % | 47.5 % (front-mid V8 and rear transaxle, as the two Mercedes at 48 %) |
| Wheelbase | 2.51–2.78 m | 2.70 m |
| Track front / rear | 1.62–1.75 m / 1.64–1.72 m | 1.70 m / 1.69 m (was 1.76 / 1.735, wider than all five) |
| Tyres front / rear | 300–330 / 310–330 mm, 0.340–0.355 m radius, 18 in | 315 / 325 mm, 0.340 / 0.3525 m |
| Limiter | 7000–8750 rpm (the NA V8s: 7700 and 8750) | 8000 rpm |
| Engine + gearbox inertia | 0.130–0.135 + 0.018 kg·m² | 0.118 + 0.017 kg·m² (flat-plane crank) |
| Brake front share | 0.60–0.72 | 0.635 |
| Minimum ride height | 50–55 mm | 55 mm front, 70 mm rear static |

Narrowing the tracks cost under 0.5 % of steady lateral g (1.966 → 1.961 g at 162 km/h on the flat pad) and left the
understeer gradient unchanged (1.58 °/g), so the anti-roll bars were left as they were: rescaling them to hold each
axle's roll stiffness (front 71 → 88 kN/m, rear 37.5 → 46.6 kN/m) measured the same.

## Body

The body is concept 03 (`docs/cars/lc-gt3/concepts/03-front.png` with the slit headlights, and `03-rear.png`) built
to match the two images: `scripts/cars/build_lc_gt3_v2.py` makes the shell, its graphics, glazing, panels and parts
from what was measured off the concept (modules in `scripts/cars/lc_gt3_v2/`), on the helpers, rig and export of
`scripts/cars/build_lc_gt3_body.py`.

```
pip install bpy        # or inside Blender (exec the file with sys.argv set), as it was built on a desktop
python3 scripts/cars/build_lc_gt3_v2.py --compare artifacts/lc-gt3/compare.png --renders artifacts/lc-gt3/renders
```

writes `public/cars/lc-gt3/model/lc-gt3.glb` (hosted like every car's files: `npm run upload-hosted`); `--compare`
puts the concept beside renders through its matched cameras, `--renders` adds studio stills (`--gpu` renders with
OptiX). About 258 000 triangles, a quarter of them in the cockpit.

![The concept (left) beside the model through the same cameras (right)](lc-gt3/renders/v2-compare.jpg)
![Front three-quarter](lc-gt3/renders/front34.jpg)
![Rear three-quarter](lc-gt3/renders/rear34.jpg)
![Side](lc-gt3/renders/side.jpg)
![Details: front wing cutaway and gill, tail, bonnet, glasshouse](lc-gt3/renders/details.jpg)
![Cockpit: the driver's view, the cabin from the passenger's side, the wheel and the switch panel](lc-gt3/renders/cockpit.jpg)

- **Matched cameras** (`cameras.json`): each concept image's camera solved from its wheels (wheel centres and tyre
  tops and bottoms on the 2.70 m wheelbase), so the model can be laid over the images.
- **Shell** (`lc_gt3_shell.py`, `lines.json`): sections lofted along the car from fitted side, top and plan lines,
  faired across the stations, with capped ends so the nose and the tail close smoothly. The nose is the concept's:
  long, with a flat face 0.9 m wide across the grille and chamfered corners; the cabin sits well back, its screen
  upright between wide pillars. The doors sit 5 cm inboard of the wings and the rear wings flare out ahead of the
  arches, as the concept's sides do. The wheel arches stand 2 cm off the tyres.
- **Face** (`lc_gt3_face.py`, `face_loops.json`): the slit headlights (traced on the concept's front view: a straight
  top edge, a sharp outer tip, the white body rolled straight into a near-black housing behind a clear lens) with
  their two pill-ended LED bars high in the slit, the grille
  slot with a body-colour lip over a teal throat, bonnet vents in the concept's own leaf outline (louvres sunk inside)
  and bonnet pins. The tail's light
  ring and mesh (`lc_gt3_tail.py`, `rings.json`) are traced on the rear image and cast onto the shell.
- **Graphics** (`lc_gt3_regions.py`): the teal (bonnet edges, the shoulder swoosh under the side glass, up the sail
  and down the haunch, the L low on the doors, the tail band) and the carbon are regions drawn on the body: closed
  loops of anchors cut into the shell and filled. An anchor is placed from the side, above, the front or behind, or as
  a pixel of a concept image cast through its camera, so a stripe can be traced straight off the concept. The band
  that cuts a loop into the shell carries the loop as a row of its own edges, which keeps the paint's edges clean
  where a loop turns a corner of the body.
- **Sides** (`lc_gt3_sides.py`): behind each front wheel the wing's skin ends in a trailing edge that stands proud of
  the door, over a dark channel; below it a carbon gill panel with two raked slots and vanes, then the flat skirt
  blade and a slim exhaust outlet set into the sill ahead of the rear wheel.
- **Glazing** (`lc_gt3_glazing.py`, `windows.json`): the windscreen, the teardrop side glass and the wide rear window,
  their outlines measured off both concept images, set under the surface in a seal with a thin black frit band and
  frame. The side glass's rear quarter is a carbon panel behind the B-pillar bar, as the concept has it.
- **Panels** (`lc_gt3_panels.py`): the bonnet, both doors (with their mirrors) and the wiper are separate hinged nodes
  with shut lines cut round them; `CAR.extras.extFx` binds them to the game's extension animations
  (`src/lib/render/car-ext-animations.ts`). The wiper parks upright up the screen's centre line, as the concept's
  does, and sweeps the driver's side with the rain wiper; the doors and bonnet sit on extra switches A and B. The
  controls Extra switch A and B (keys 1 and 2 by default, bindable for pads and wheels; `src/lib/input/extra-switches.ts`)
  open and shut them with the car at rest, and they shut by themselves once it pulls away; the showroom's car viewer
  has a button that opens them.
- **Parts** (`lc_gt3_v2.py`, `lc_gt3_front_aero.py`, `lc_gt3_rear_aero.py`): splitter with strakes and fences, dive
  planes, carbon sills, the diffuser (a tunnel a side with even fins between upright end walls, under a clean carbon
  edge below the teal band), the single-element wing on two swan necks, teal mirrors on black stalks, the quick-fill
  coupling and the rain light, a dark lens that lights only when it is on. The nose badge is LibreCorsa's own mark
  (`build_badge`): the badge's outline from `public/branding/librecorsa-mark.svg`, 5.2 cm square, bent to the nose
  (which curves 5 mm across it) under a 1 mm alloy bezel, its field carrying the mark's picture, which the texture
  script makes from the brand's own icon. It sits where the concept wears its emblem, on the centre line 0.526 m up,
  between the grille and the bonnet's shut line.
- **Wheels, materials and cockpit** (`lc_gt3_wheels.py`, `lc_gt3_materials.py` with `textures/`, `lc_gt3_cockpit.py`):
  centre-lock rims (ten-spoke at the front, closed dished discs at the rear, as the concept draws them: the disc is
  the wheel's own face, not a cover), slicks with sidewall detail, ventilated discs and teal calipers; PBR sets for carbon twill,
  grille mesh, seat fabric, alcantara, discs and rubber; a left-hand-drive race cockpit (a dark grey cage with a rear cross under the rear window, seat and harness, dash,
  switch panel, pedal box, door cards, extinguisher, data logger, drink bottle). The driver sits well back, as in
  any front-engined GT3: the seat against the main hoop, the eye 0.3 m behind the cage's header and 12 cm under it
  (the view ahead is clear from the dash top to the windscreen's top edge), the wheel on a long column, the console
  running back from the dash to the driver's hand. The switch panel and the wheel carry legends (`lc_gt3_legends.py`:
  plain function names, drawn by the texture script, no brands), the wheel's screen is the material `INT_DISPLAY`, which the
  game redraws live with gear, speed and shift lights, and the dash's 4:3 screen in its binnacle (`dash_lcd_page`)
  runs the game's GT3 dash page live (`gt3-dash-display.ts`; the texture script draws the same page as its still).
  The nine shift lights on the wheel and the eleven on the cowl over the column are nodes of their own
  (`REVLED_WHEEL_n` under `STEER`, `REVLED_COWL_nn` under `BODY`), listed in the `CAR` node's `revLeds` extras: each
  comes on at the rpm and in the colour of the game's own rule for its HUD over the car's 6 400 to 7 800 rpm rev
  range (`rev-range.ts`), and all blink at the shift point. The glass of the
  rear-view mirror (bonded to the windscreen, turned to the driver) and of the two door mirrors are nodes of their own,
  `MIRROR_0` to `MIRROR_2`, with the same `mirror` extras the Assetto Corsa porter writes, so the game draws its live
  rear view on them. The layout
  was checked against other GT3 cabins as reference; every part is the script's own geometry and artwork. The game's ported-car layout (`CAR`, `BODY`, `STEER`, `WHEEL_xx`
  with `_RIM` and `_TYRE`, `HUB_xx`); the materials' names give the game's shaders.

- **Studio** (`lc_gt3_studio.py`): the light, floor and cameras the renders here are made with, including the concept
  images' own cameras. The overhead softbox lights the car but is kept out of its reflections, or the clearcoat
  lays a pale veil over the teal on every upward-facing surface. The windows get their reflection another way: in
  the studio scene only (the export is made first), the glass material is mixed with a pale veil that grows towards
  grazing angles, so the glass reads as glass the way the concept's does.

Still short of the concept: its wing stands higher in the front image than the rear image (which the model follows)
allows, and higher than the roof, which Art. 257A does not allow (the model's end plates stop at the roof's height);
and where its nose wears a winged emblem (≈ 14 by 2 cm), the model wears LibreCorsa's square mark on the same spot,
sized to sit between the grille and the bonnet's shut line. The model also keeps a driver's window net, which the concept does not draw.
The concept's two images do not agree everywhere. They place the A-pillars and mirrors about 20 cm apart along the
car (measured by triangulating each image's own left and right sides, which a symmetric car makes possible): the
model's pillars stand 60 % of the way towards the front image's, and its windscreen is the front image's. They also
put the belt line 5 cm apart at the front of the cabin: the model takes the front image's there (the screen's foot
and the door top come down to the teal shoulder, at 0.81 m) and rises to the rear image's by the rear of the side
window, where the rear view's mirror no longer hides it. The rear window's near rear corner sits about 45 pixels
from the rear image's; its other three corners match, so the outline stays symmetric. Elsewhere
(the teal ahead of the rear wheel) the model follows what both views show of the near side.

### Wheels against the concept

Seen through the matched cameras, the model's tyres stand 10 to 30 px from the concept's, and the arches with them,
while the body at the door line and sills matches. The table gives each near wheel's tyre outline along rows of the
compare sheet (positive: the concept's edge to the image's right of the model's):

| Image | Wheel | Leading edge | Trailing edge |
|---|---|---|---|
| front | left front | +17 px | +14 px |
| front | left rear | +10 px | +12 px |
| rear | right rear | +25 px | +30 px |
| rear | right front | +10 px | +17 px |

Solved per axle, the concept's front wheels stand about 5 cm further out than the model's and its rear wheels about
6 cm (and 4 cm further forward, a figure that rests on the right rear alone, where the two images disagree by 5 to
20 cm on the body). The model's tracks, 1.70 m and 1.69 m, keep the wheel covered in plan (Art. 1102.1), and the
physics takes the same tracks (PR 391); at the earlier 1.76 m and 1.735 m, 5 to 9 px of each offset would go (left front 9,
right front 8, left rear 5, right rear 7). What remains is the concept drawing a car wider at the wheels than a GT3
may be: its tyres' outer faces at about 1.06 m a side, against the arches' 1.00 m and the 2.05 m overall width
(Art. 257A). So the wheels, the wheelbase, the cameras and the physics are left as they are. Closing the gap would
mean wider arches and tracks: to the 2.05 m limit, tracks of about 1.72 to 1.74 m close 5 to 9 px of it; matching
the concept takes the car past a GT3's width.

## Sound

The engine is simulated, not recorded: `scripts/audio/engine-sim/lc_gt3_v8.mr` defines the car's own 5.4 L flat-plane
V8 for [Engine Simulator](https://github.com/ange-yaghi/engine-sim) (AngeTheGreat, MIT), and
[engine-sim-unity-audio](https://github.com/Vangardo/engine-sim-unity-audio) (MIT, Windows) holds it on the
dynamometer at each rpm and throttle and writes seamless loops. `scripts/audio/import_engine_sim_bank.py` turns those
into the game's bank: the full-load loops are the `on` layer, closed throttle the `off` layer, the recording is the
outside view and the cockpit view is it through the cabin's filter; transaxle whine and shift and pop one-shots are
added. Like every car's files the bank is hosted, not committed (`public/cars/` is ignored).

1. In engine-sim-unity-audio: copy `lc_gt3_v8.mr` into `Presets/` and add to `engine-banks.json`:
   `{ "moduleId": "lc-gt3", "displayName": "LC-GT3 5.4 V8", "preset": "Presets/lc_gt3_v8.mr", "entry": "lc_gt3_v8",
   "idleRpm": 1900, "rpms": [1900, 3000, 4000, 5000, 6000, 7000, 8000] }`, apply
   `scripts/audio/engine-sim/runtime-patches/` (the stock generator clamps every rpm to 0.96 x redline, so the top
   row would come out at 7680 rpm, under the 8000 limiter), then `.\Build-Generator.ps1` and, with
   `ENGINE_AUDIO_SYNTH_VOLUME=0.42` and `ENGINE_AUDIO_LOOP_SECONDS=2.5`, `.\Generate-All.ps1 -ModuleId lc-gt3`.
2. `python3 -P scripts/audio/import_engine_sim_bank.py <GeneratedBanks>/lc-gt3 --preview <dir>`
3. With a driving recording of the sim along `scripts/audio/engine-sim/lc-gt3-drive.csv`
   (`scripts/physics/lc-gt3-drive-trace.ts` writes it): `python3 -P scripts/audio/engine_sim_drive_tools.py shifts
   <drive.wav> <drive.csv> --bank public/cars/lc-gt3/audio` swaps in shift one-shots cut from it, and `... layers
   <drive.wav> <drive.csv> --bank ... --out <mix.wav>` previews the drive with the gear whine and final drive.
4. `npm run upload-hosted`

The transaxle is its own: each straight-cut pair whines at the engine's speed times its input gear's teeth (15, 18, 21,
23, 25, 27 for 1st to 6th: `gearWhine` in the manifest, which `src/lib/sim/lc26-audio.ts` plays), so every gear has
its own note that saws with the revs, and the 37:10 spiral-bevel final drive hums with the driveshafts.

`scripts/audio/synth_lc_gt3_bank.py` is a fully procedural fallback that needs no Windows tools.

## Platform

Tyres, damper and kinematic calibration, aero maps and the electronics tables start from the GT3 platform calibration
in `AmgGt3Config.ts`, which was fitted to reference GT3 telemetry and describes the class rather than that car's shape.
The LC-GT3's own values are its engine, gearing, weight distribution, wheelbase and tracks, CG height, inertia, roll
stiffness split, differential and brake balance.
