# About this Linux fork

This is an unofficial community fork for Linux and WSL, published at <https://github.com/qxp1X/ashen-engine>. It builds on [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) at commit `5e7c55b`. That is an independent fork of [Nick's Ashen Engine](https://github.com/nkieswetter/ashen-engine). Neither of them is affiliated with this fork or endorses it. Please report problems with the Linux work in [the issues of this fork](https://github.com/qxp1X/ashen-engine/issues), not to them.

[How to use it](LINUX.md)

## Who made what

| Who | What |
| --- | --- |
| [Nick](https://github.com/nkieswetter) | Created and directed Ashen Engine and Ashen Reach: the original Core and Bridge, their shaders, pictures and textures. Everything in `Ashen Core/` and `Ashen Bridge/` |
| [embwl0x](https://github.com/embwl0x) | The Metal renderers, Studio with its agent and MCP tools, sound, characters, examples and guides. The Mac's look on Linux: characters, glass, metal, lamps, smoke, films, titles, pictures and shader hooks |
| [nirzaf](https://github.com/nirzaf) | The first headless Linux renderer through OpenGL, its film and high qualities, and the CUDA renderer through Warp |
| [qxp1X](https://github.com/qxp1X), this fork | The additions listed below |

Two of the additions to films began with ideas of nirzaf, in the branch `feature/linux-cinematic` of [nirzaf/ashen-engine](https://github.com/nirzaf/ashen-engine): the description of the problem when one shot blends into the next (commit `38ad904`), and checking the decoded frames around a cut (commit `27a14a0`). That branch states no licence, so no code was taken from it. The solution and the tests are this fork's own.

## What this fork adds

**The picture on Linux is embwl0x's and nirzaf's.** This fork draws with their shader and renderer unchanged. Its own film, lens, character, glass, smoke and lamp options, and 10-bit and HDR movies, were removed on 24 December 2026, when theirs arrived. [What to use instead](LINUX.md#if-you-used-an-earlier-version-of-this-fork).

Two fixes that began here are now part of embwl0x's version: complete colour tags in movies written by FFmpeg 8 ([#5](https://github.com/embwl0x/ashen-engine/pull/5)) and drawing through an X display with `ASHEN_GL_BACKEND=x11` ([#6](https://github.com/embwl0x/ashen-engine/pull/6)).

Each line below ends with the subject of its commit.

### Devices

- GPU or software, with `ASHEN_RENDERER`: *Choose GPU or software rendering on Linux and say what is missing*
- Windows GPU under WSL2: *Reach the Windows GPU on WSL and fall back to llvmpipe with the reason*
- Bridge: *Show the rendering mode in Bridge and explain it in the Linux help* and *Name the device once in Bridge on WSL*
- Bridge, PNGs saved by threads beside the drawing, and smaller or faster PNGs when asked: *Save Bridge PNGs while the next frame is drawn*

### Movies

HEVC on the processor is embwl0x's. This fork adds:

- NVIDIA encoding, when asked: *Encode movies on an NVIDIA card when asked* and *Say why NVENC did not work, in the words of a real card*
- Only whole movies, also when FFmpeg writes many messages: *Stop with an error when FFmpeg does not finish a movie*
- One encoder for all pieces of a film: *Keep the pieces of a film to one encoder*
- Right pictures where one shot blends into another with different settings or shader hooks: *Blend two shots of a film as each looks alone*
- Films with sound that do not hang when FFmpeg has many warnings, and name the reason when it stops early: *Finish the sound of a film even when FFmpeg has many warnings* and *Say why FFmpeg stopped before it had all the sound of a film*
- A test that no frame beside a cut shows the other shot: *Test that a cut in a finished film shows one shot at a time*
- Numbers for flicker in a finished movie, with limits for tests: *Measure how much a movie flickers with ./run.sh flicker*

libx264 is the default again. Before 24 December 2026 it was `auto`, which uses an NVIDIA card if a test encode works.

### Studio

- Figures from pictures on OpenGL and Warp: *Draw bodies with bones on renderers that do not bend them*
- The same vertices for OpenGL and Warp in less time: *Pack vertices faster for OpenGL and Warp*
- Sculptures in plain materials, with a pupil and a white in their eyes: *Give the eyes of a sculpture their pupil and white again*
- `bash run.sh` works without the permission to execute, for example after unpacking a ZIP on Windows
- What an edit changed, one line of JSON for each preview with `ASHEN_EDIT_LOG=takes/edits.jsonl`: *Log what each edit changed in the picture on Linux when ASHEN_EDIT_LOG is set*

### Sound

- Speech in English and Czech: *Speak English and Czech lines on Linux with Piper or eSpeak NG when asked*, *Let another module speak dialogue lines without changing the Mac* and *Give Piper the copy of a voice that was checked*

### Warp

- Closer to the OpenGL picture: *Trace the mirror image through the ripples as OpenGL reads it*, *Sample pixel edges where OpenGL does on Warp* and *Blend a painted figure's colours across its triangles on Warp*
- Lamps, which Warp does not draw: *Stop at lamps and MATERIAL instead of drawing without them*

Warp no longer matches the OpenGL picture, which has changed since. The comparison of the two was removed. [What differs](gpu/README.md#how-it-differs-from-the-opengl-picture)

## What does not work on Linux

**Studio Places needs a Mac.** Places turns a whole picture into layers a camera can fly through. On Linux, `./run.sh agent bring PICTURE` and scenes with `"shape": "place"` stop with a message, including the bundled `citadel` example. The step that paints in what each object hid and sharpens the layers runs in the Mac's native library, and the OpenGL renderer does not yet draw those layers in the picture's own light or move them. Finding objects, joints and eyes automatically uses Apple's Vision framework, which has no Linux version. A finished `reading.json` does not get around this, because the layers are built from it on the machine that renders.

Camera roll, up to 128 subframes and formula-based shot lengths from the same release work on Linux.

[Everything else that differs](LINUX.md#what-differs-from-the-mac)

## Files changed

Compared with embwl0x's commit `5e7c55b`:

| File | Change |
| --- | --- |
| `linux/gl.py`, `linux/main.py` | Device choice and messages. `main.py` also starts the edit log and `flicker` |
| `linux/encode.py` | Encoder choice, test encode, errors of FFmpeg |
| `linux/flicker.py` | New. Measures how much a movie flickers |
| `linux/lib/media.py` | Adding sound to a movie: no hang on many warnings, and the reason when FFmpeg stops early |
| `linux/lib/studio/export.py` | New. Settles the encoder before the first frame |
| `linux/lib/studio/opengl.py` | Takes the encoder from `export.py` |
| `linux/lib/studio/edit_log.py` | New. Compares a preview with the one before and writes the log |
| `linux/lib/studio/film.py` | New. Adds the encoder to the names of film pieces and to the record, and keeps what `auto` chose while a film is drawn. Each shot of a blend draws in its own OpenGL context |
| `linux/lib/studio/speech.py` | New. Speech engines, approved voices and messages |
| `linux/bridge.py` | `--encoder`, `--png-writers`, `--png-level` and the device line |
| `linux/png_writers.py` | New. Threads that save the PNGs of Bridge, and their compression level |
| `linux/run.sh`, `run.sh` | Help text, and the start without the permission to execute |
| `linux/tests/` | New: `test_blends.py`, `test_bones.py`, `test_devices.py`, `test_edit_log.py`, `test_encoders.py`, `test_flicker.py`, `test_media.py`, `test_picture.py`, `test_png_writers.py`, `test_speech.py`. Changed: `test_linux.py` |
| `gpu/kernels.py`, `gpu/backend.py` | Water reflections, sample positions and painted figures. Stops at lamps |
| `gpu/studio_backend.py`, `gpu/test_backend.py` | Lamps, the message for shader hooks and tests of the corrections above |
| `mac/studio/flatten.py` | Bodies arrive bent by their bones and sculptures in plain materials. Vertices are packed in blocks. The Mac does not use this file |
| `mac/studio/bones.py` | Bends a whole body on the processor. The Mac does not call it |
| `mac/studio/speech.py` | New. The macOS `say` call, moved from the next two files |
| `mac/studio/dialogue.py`, `mac/studio/sound.py` | Ask `speech.py` for the voice |
| `LINUX.md`, `gpu/README.md`, `README.md` | Guides |
| `LINUX-PORT.md` | New. This page |

Nothing in `Ashen Core/` or `Ashen Bridge/` was changed. The Metal renderers were not changed. The changes to files that the Mac uses were not tested on a Mac.

## Licences

- **Nick's work.** His eligible original code is under the Apache License 2.0. The pictures and textures named in the notices are under CC BY 4.0, and the terrain comes from the U.S. Geological Survey. The terms and credits are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md), with the licence texts beside them. Source files adapted from his code name him in their opening comment.
- **embwl0x's and nirzaf's work.** Some of their files are adapted from Nick's and name him and Apache-2.0. The others, among them `mac/studio/`, `examples/` and most of `linux/` and `gpu/`, state no licence of their own. Their guides give the terms of the original work and link to Nick's notices, but do not say which licence covers what was added later. Ask the authors before you reuse these files.
- **This fork's additions.** Offered under the [Apache License 2.0](Ashen%20Core/LICENSE.txt), without warranty, only to the extent that they are this fork's own work. Whatever was taken or ported from embwl0x's or nirzaf's work remains subject to their rights. This includes the formulas in `gpu/kernels.py`, the bending of bodies in `mac/studio/bones.py`, which follows the Metal shader, and the macOS speech calls in `mac/studio/speech.py`. The Metal files name Nick and Apache-2.0, but do not say which licence covers embwl0x's own additions to them. The files of others that this fork changed are not relicensed.
- **FFmpeg.** `./run.sh setup` downloads the `imageio-ffmpeg` package, which contains an FFmpeg program under the GPL, version 3 or later. This repository does not contain it.
- **Speech.** Piper and eSpeak NG are separate programs under the GPL, version 3 or later. You install them yourself. This repository contains neither them nor any voice.
