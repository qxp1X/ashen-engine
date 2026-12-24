# About this Linux fork

This is an unofficial community fork for Linux and WSL, published at <https://github.com/qxp1X/ashen-engine>. It builds on [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) at commit `8cf10e6`. That is an independent fork of [Nick's Ashen Engine](https://github.com/nkieswetter/ashen-engine). Neither of them is affiliated with this fork or endorses it. Please report problems with the Linux work in [the issues of this fork](https://github.com/qxp1X/ashen-engine/issues), not to them.

[How to use it](LINUX.md)

## Who made what

| Who | What |
| --- | --- |
| [Nick](https://github.com/nkieswetter) | Created and directed Ashen Engine and Ashen Reach: the original Core and Bridge, their shaders, pictures and textures. Everything in `Ashen Core/` and `Ashen Bridge/` |
| [embwl0x](https://github.com/embwl0x) | The Metal renderers, Studio with its agent and MCP tools, sound, characters, examples and guides. Later changes to the Linux and CUDA renderers |
| [nirzaf](https://github.com/nirzaf) | The first headless Linux renderer through OpenGL and the CUDA renderer through Warp |
| [qxp1X](https://github.com/qxp1X), this fork | The additions listed below |

## What this fork adds

Each line ends with the subject of its commit.

### Pictures

- Film with subframes, shutter and exposure: *Average subframes in linear light for film and motion blur on Linux*
- Lens blur and focus pulls: *Blur what is off the focal plane through a thin lens on Linux*
- Smoke: *Blend smoke from back to front on Linux with smoke=blend*
- Skin, hair, eyes and fabric: *Shade characters on Linux like the Mac with figures=shaded*
- Light from the lamp of a scene: *Light surfaces from the lamp on Linux with area_light=disk*
- Soft shadows from that lamp: *Cast soft shadows from the lamp on Linux with area_light=soft*
- Glass colour and brushed metal: *Tint glass and brush metal on Linux with glass=tint*
- Seeing through glass: *Show what is behind glass on Linux with glass=refract*
- Figures from pictures: *Draw bodies with bones on renderers that do not bend them*

The formulas for film, the lens, characters, lamps, glass and metal were ported from embwl0x's Metal shader and renderer. Smoke blends the average of the grain that the Metal shader draws. Refraction uses the constants of the Metal shader, but follows light through the finished picture instead of tracing rays. Soft shadows were written for this fork and use shadow maps. The [licence of this fork's additions](#licences) does not cover what was ported.

The groundwork for these options:

- *Give the Linux view block every field of the Mac's*
- *Compile Linux shader features on and off by name*
- *Declare image options of the Linux backend in one line each*
- *Keep focused scenes sharp on Linux until an aperture is set*

### Messages

- Lamps and the `MATERIAL` hook, which need the Mac: *Stop at lamps and MATERIAL instead of drawing without them*
- Plans of stills over MCP: *Answer a dry run of a preview over MCP with its plan*

### Warp

- Closer to the OpenGL picture: *Trace the mirror image through the ripples as OpenGL reads it*, *Sample pixel edges where OpenGL does on Warp* and *Blend a painted figure's colours across its triangles on Warp*
- Comparison: *Compare Warp stills with OpenGL pixel by pixel class* and *Hold four Warp stills to the OpenGL picture*

### Movies

- Colour tags with FFmpeg 8: *Keep colour tags in movies written by FFmpeg 8*
- NVIDIA encoding: *Encode movies on an NVIDIA card when asked*, *Use an NVIDIA card for movies by default when one works*, *Say why NVENC did not work, in the words of a real card*, *Offer --encoder in Studio renders on Linux* and *Say how to go on when an NVIDIA card fails in the middle of a movie*
- Only whole movies: *Stop with an error when FFmpeg does not finish a movie*

- 10 bits per channel and HDR: *Read film frames back with 16 bits per channel on Linux*, *Export film as 10-bit HEVC and ProRes on Linux* and *Export film as HDR on Linux with codec=hdr, Rec.2020 PQ by the Mac's numbers*

The HDR conversion was ported from embwl0x's Metal shader, so the same limit applies to its licence.

### Sound

- Speech in English and Czech: *Speak English and Czech lines on Linux with Piper or eSpeak NG when asked*, *Let another module speak dialogue lines without changing the Mac* and *Give Piper the copy of a voice that was checked*

### Devices

- X11: *Open the X display when ASHEN_GL_BACKEND is x11*
- GPU or software: *Choose GPU or software rendering on Linux and say what is missing*
- Windows GPU under WSL2: *Reach the Windows GPU on WSL and fall back to llvmpipe with the reason*
- Bridge: *Show the rendering mode in Bridge and explain it in the Linux help* and *Name the device once in Bridge on WSL*

## Files changed

| File | Change |
| --- | --- |
| `linux/core.glsl` | Shaders for all image options |
| `linux/lib/ashen_core/renderer.py` | Subframes, lens, smoke, lamp shadows, and the values the new shaders read |
| `linux/lib/studio/opengl.py` | The image options and film settings |
| `linux/lib/studio/export.py` | New. Settles the encoder and the bit depth before the first frame |
| `linux/lib/studio/direct.py` | Finds `MATERIAL`, `clear` and `mark` in a shot |
| `linux/lib/studio/speech.py` | New. Speech engines, approved voices and messages |
| `linux/encode.py` | Encoder choice, test encode, colour tags, 10-bit and HDR movies |
| `linux/gl.py`, `linux/main.py` | Device choice and messages |
| `linux/bridge.py` | `--encoder` and the device line |
| `linux/run.sh` | Help text |
| `linux/tests/` | New: `test_area_light.py`, `test_bones.py`, `test_combined.py`, `test_encode.py`, `test_figures.py`, `test_film.py`, `test_gl.py`, `test_glass.py`, `test_lens.py`, `test_only_mac.py`, `test_options.py`, `test_refraction.py`, `test_smoke.py`, `test_soft_shadows.py`, `test_speech.py`. Changed: `test_linux.py` |
| `gpu/kernels.py`, `gpu/backend.py` | Water reflections, sample positions and painted figures |
| `gpu/test_backend.py` | Lamps and the message for shader hooks |
| `gpu/parity.py`, `gpu/reference.py`, `gpu/test_parity.py`, `gpu/references/` | New. Comparison with OpenGL |
| `mac/studio/agent.py` | Command-line flags and help for the options of a backend. A plan of a still over MCP no longer ends in an error |
| `mac/studio/speech.py` | New. The macOS `say` call, moved from the next two files |
| `mac/studio/dialogue.py`, `mac/studio/sound.py` | Ask `speech.py` for the voice |
| `mac/studio/flatten.py` | Optional data for characters, glass and smoke, bodies bent by their bones, and messages for what these renderers do not draw |
| `mac/studio/headless.py` | Stops at lamps before any work. The Mac does not use this file |
| `mac/studio/bones.py` | Bends a whole body on the processor, for renderers whose GPU does not. The Mac does not call it |
| `LINUX.md`, `gpu/README.md`, `README.md` | Guides |
| `LINUX-PORT.md` | New. This page |

Nothing in `Ashen Core/` or `Ashen Bridge/` was changed. The Metal renderers were not changed. The changes to files that the Mac uses were not tested on a Mac.

## Licences

- **Nick's work.** His eligible original code is under the Apache License 2.0. The pictures and textures named in the notices are under CC BY 4.0, and the terrain comes from the U.S. Geological Survey. The terms and credits are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md), with the licence texts beside them. Source files adapted from his code name him in their opening comment.
- **embwl0x's and nirzaf's work.** Some of their files are adapted from Nick's and name him and Apache-2.0. The others, among them `mac/studio/`, `examples/` and most of `linux/` and `gpu/`, state no licence of their own. Their guides give the terms of the original work and link to Nick's notices, but do not say which licence covers what was added later. Ask the authors before you reuse these files.
- **This fork's additions.** Offered under the [Apache License 2.0](Ashen%20Core/LICENSE.txt), without warranty, only to the extent that they are this fork's own work. Whatever was taken or ported from embwl0x's or nirzaf's work remains subject to their rights. This includes what is named as ported under [Pictures](#pictures) and [Movies](#movies), the matching code in `gpu/kernels.py` and the tests, the macOS speech calls in `mac/studio/speech.py`, and the example scenes shown in `gpu/references/`. The Metal files name Nick and Apache-2.0, but do not say which licence covers embwl0x's own additions to them. The files of others that this fork changed are not relicensed.
- **FFmpeg.** `./run.sh setup` downloads the `imageio-ffmpeg` package, which contains an FFmpeg program under the GPL, version 3 or later. This repository does not contain it.
- **Speech.** Piper and eSpeak NG are separate programs under the GPL, version 3 or later. You install them yourself. This repository contains neither them nor any voice.
