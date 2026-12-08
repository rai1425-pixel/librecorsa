# engine-sim-unity-audio runtime patches

Local changes to `engine-sim-unity-audio` used to render the LC-GT3 bank in
`transfer/lc-gt3-audio/` and the drives in `transfer/lc-gt3-drive/`.

Apply from the root of an `engine-sim-unity-audio` checkout:

```
git apply engine-sim-unity-audio.patch
cp drive_recorder.cpp src/
```

## engine-sim-unity-audio.patch

- `src/loop_builder.cpp`: `ENGINE_AUDIO_LOOP_SECONDS` overrides the 0.9 s target
  length of each seamless loop (values under 0.1 are ignored). The patch also
  repeats `#include <cstdlib>` several times; harmless.
- `src/engine_generator.cpp`: `ENGINE_AUDIO_SYNTH_VOLUME` overrides the
  synthesizer's output volume. The LC-GT3 bank used 0.42.
  It also lets an explicit `--rpms` list (`rpms` in `engine-banks.json`) reach
  the preset's redline: stock, every target is clamped to 0.96 x redline, so the
  LC-GT3's 8000 rpm top row was recorded at 7680, under the game's 8000 limiter.
- `engine-banks.json`: adds the `lc-gt3` engine (preset `Presets/lc_gt3_v8.mr`,
  entry `lc_gt3_v8`, idle 1900, rpm points 1900-8000) and raises
  `captureSeconds` from 2.2 to 4.0.
- `CMakeLists.txt`: adds the `DriveRecorder` executable target, built into `bin/`.

The preset `Presets/lc_gt3_v8.mr` is untracked in that repo and not part of
this patch.

## drive_recorder.cpp

`DriveRecorder` drives a preset through its own gearbox and records the
synthesizer output to WAV, with a `.rpm.csv` trace beside it.

- `--csv drive.csv` replays a drive (columns `t,rpm,throttle,gear,kmh`). When
  the simulated engine runs above the CSV rpm, the dyno holds the crank at the
  CSV rpm; it only ever brakes, so it never starts or pushes the engine.
- `--pull-gear N --pull-from RPM` spins the car up to the start rpm on the
  dyno, releases it and floors the throttle.
- `--volume` sets the synth volume (0.42 used).
