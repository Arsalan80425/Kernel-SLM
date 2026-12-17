# Kernel-SLM launch film

The `KernelSlmLaunch` composition is 1,560 frames at 30 fps. Its master is `../results/kernel_slm_launch.mp4`, a 1920 × 1080 BT.709 H.264 file with stereo AAC.

## Rebuild on Windows

Run from `SLM/video` with Node.js, Python and NumPy installed.

```powershell
npm.cmd ci
npm.cmd run render
```

The render script refreshes the local evidence snapshot and 48 kHz WAV, checks TypeScript, and renders the picture with ANGLE. A final stream copy pairs it with the WAV in one AAC pass, preserving cue timing and an exact 52-second runtime. For a single frame after preparation, use `npx.cmd remotion still src/index.ts KernelSlmLaunch frame.png --frame=580 --gl=angle`. Use `npm.cmd run studio` to scrub the timeline.

## Editing

- `src/cues.json` supplies frame numbers to both Remotion and the audio generator. `src/Root.tsx` reads the sequence boundaries from it. The particle field continues past the opener and the Three.js camera runs independently of the typography.
- `src/silicon.ts` builds the illustrative SM80 cutaway and its camera path. `src/Scene3Architecture.tsx` projects the bus stops through that lens each frame to place the leaders.
- `prepare_evidence.py` extracts the CUDA function, benchmark rates, measured timings, hidden checks, serving figures and training-source scan totals from the sibling results and audit folders. Regenerate `src/evidence.json` and the per-character reveal frames in `src/typing.json` with `npm.cmd run prepareEvidence`. The 19,562 total covers KernelBook and cudaLLM SFT. Compilation and verification percentages use scored attempts from `results/runs` and are checked against `kb_summary.json` before display rounding. SFT solved 5 of 97 L2 tasks (5.2%). The GELU example is sample 4, including the original `sqrt` call.
- `src/Scene6Leaderboard.tsx` separates the supplied external anchors from the A100 results. Both sections use the same 426 pixels per 30 percentage points while retaining the metric and protocol for each external row. The untuned model compiled no kernels, so the hidden checks did not run on it. The finished chart holds for 75 frames. The end card fades in “Research & Engineering by Mohammed Arsalan” over 18 frames, then holds the credit for 90 frames before fading out.
- Fonts load locally from the locked Fontsource packages.

## Audio revisions

`npm.cmd run audio` generates the main mix in `public/soundtrack.wav` and the isolated score in `out/music-only.wav`. The score uses its own gain and saturation before the effects are added. With the current `out/launch-picture.mp4` from the picture render, use `npm.cmd run mux` for the main export and `npm.cmd run mux:music` for `../results/kernel_slm_launch_music_only.mp4`. Both commands preserve the H.264 picture stream.

`make_audio.py` writes the target frame and sample for each sound to `out/cue-sheet.json`. Each frame spans 1,600 stereo sample pairs. The generator aligns short sounds by their peak and moving textures by the center of their loudest 40 ms. Orbit notes land at the end of each arc. The keyboard follows bursts of visible characters from the typewriter schedule. The rising notes follow the first moving frame of each bar, with a softer note for the zero-width base row. The end card plays only the score.

The two mono 48 kHz Foley excerpts in `foley/` come from [fabric movement](https://freesound.org/people/khenshom/sounds/527698/) and [laptop typing](https://freesound.org/people/khenshom/sounds/565645/) recorded by khenshom. The creator released both under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The fabric excerpt spans 18.00–27.60 s, and the keyboard excerpt spans 37.35–42.90 s in the Freesound HQ previews. The generator shapes, retimes and pans these local recordings. No network connection is needed to mix them.

Run `python -m pytest -v` from `SLM` to check the verifier and training isolation tests.
