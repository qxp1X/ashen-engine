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

Four of the additions began with what a newer version of embwl0x's engine lets a user do (commit `f5a3634`, tag `studio-figures`): focus that follows the speaker, films from a folder of pictures, changing one shot by its name, and help in plain words. That version states no licence, so no code was taken from it. They were written here from a short description of what it can do. Whoever read that version wrote none of this code, and those who wrote the code did not open it.

## What this fork adds

**The picture on Linux is embwl0x's and nirzaf's.** This fork draws with their shader and renderer. It adds sections to the shader that only pictures and models from files use, the shading of a sculpture's hair, the drawing of models, and a lens opening that a scene can choose for each frame. A finished frame is fetched while the next one is prepared. Its own film, lens, character, glass, smoke and lamp options, and 10-bit and HDR movies, were removed on 24 December 2026, when theirs arrived. [What to use instead](LINUX.md#if-you-used-an-earlier-version-of-this-fork).

Two fixes that began here are now part of embwl0x's version: complete colour tags in movies written by FFmpeg 8 ([#5](https://github.com/embwl0x/ashen-engine/pull/5)) and drawing through an X display with `ASHEN_GL_BACKEND=x11` ([#6](https://github.com/embwl0x/ashen-engine/pull/6)).

Each line below ends with the subject of its commit.

### Devices

- GPU or software, with `ASHEN_RENDERER`: *Choose GPU or software rendering on Linux and say what is missing*
- Windows GPU under WSL2: *Reach the Windows GPU on WSL and fall back to llvmpipe with the reason*
- Bridge: *Show the rendering mode in Bridge and explain it in the Linux help* and *Name the device once in Bridge on WSL*
- Bridge, PNGs saved by threads beside the drawing, and smaller or faster PNGs when asked: *Save Bridge PNGs while the next frame is drawn*
- Bridge, flights that go straight into the movie when asked: *Encode a Bridge flight while it is drawn, without PNGs, when asked* and *Let a hanging test of the direct movie fail in every part*, *Tidy up a Bridge movie too when the terminal is closed*

### Movies

HEVC on the processor is embwl0x's. This fork adds:

- NVIDIA encoding, when asked: *Encode movies on an NVIDIA card when asked* and *Say why NVENC did not work, in the words of a real card*
- Only whole movies, also when FFmpeg writes many messages: *Stop with an error when FFmpeg does not finish a movie*
- One encoder for all pieces of a film: *Keep the pieces of a film to one encoder*
- Right pictures where one shot blends into another with different settings or shader hooks: *Blend two shots of a film as each looks alone*
- Films with sound that do not hang when FFmpeg has many warnings, and name the reason when it stops early: *Finish the sound of a film even when FFmpeg has many warnings* and *Say why FFmpeg stopped before it had all the sound of a film*
- A test that no frame beside a cut shows the other shot: *Test that a cut in a finished film shows one shot at a time*
- Numbers for flicker in a finished movie, with limits for tests: *Measure how much a movie flickers with ./run.sh flicker*
- Studio movies in less time: *Hand the frames of a Studio movie to FFmpeg while the next one is drawn*, *Fetch a finished frame from the card while the next one is prepared* and *Copy the rows of shared vertices to their corners in one step*
- Films from a folder of pictures, pictures as shots, and corrections of one shot by its name: *Make a film from a folder of pictures, and change one shot by its name* and *Say when a picture is an animation, and call only those see-through that are*, *Name a PNG in a folder whose bytes do not match its checksums*

libx264 is the default again. Before 24 December 2026 it was `auto`, which uses an NVIDIA card if a test encode works.

### Studio

- Models from files draw with all their pictures, bend by their bones and face shapes, and play their clips: *Draw models from files with all their pictures on Linux*, *Bend models by their bones and face shapes on the processor* and *Open a very large JPEG at a part of its size*
- Model files made to do harm stop with a message: sizes that cannot be, arrays that unpack to gigabytes, nodes that stand on each other, pictures and files outside the model's folder: *Stop model files made to do harm before they cost time or memory*, *Ask for much with small files in the tests of crooked models*, *Keep large pictures and tangled polygons of a model within the limits it names*, *Count every list of bones and hold deep grey pictures to the size limit* and *Say why pictures other than PNG and JPEG did not open*
- Focus that follows who speaks, or stays on a named subject, with an opening that fits the picture: *Let the lens follow who speaks when a camera asks for it* and *Let two tests of the lens notice a missing breath and a missing rest*
- Answers to questions in plain words, and one page about Python shots: *Answer questions in plain words with agent describe*, *Lead questions to what works on Linux now, and tell pictures from models* and *Count the subject among the options that work as a flag and in JSON*
- Errors that name the next step: *Name the next step beside an error*
- Figures from pictures on OpenGL and Warp: *Draw bodies with bones on renderers that do not bend them*
- Bringing in a picture as a figure or a place: *Turn a picture into a figure that walks on Linux*, *Turn a picture into a place a camera flies through on Linux*, *Build the painting of hidden parts from the Mac's own file, unfinished* and *Test the way from a picture to a figure*
- Limits for what the reading of a picture may ask for: *Check every number and file a picture's reading may name*, *Give the points and masks of a reading one limit, and look at every folder used* and *Bound the height of an eye and the dots of its lid*
- Pictures on panels with llvmpipe: *Show pictures on panels without a graphics card*
- Cloth, sculptures and hair, from the Mac's own C++ files built on this computer: *Build cloth and clay on Linux from the Mac's own C++ files*, *Say which setting of a sculpture has to be above zero*, *Keep thin walls whole and hair wider than a dot in sculptures on Linux* and *Never let the name of a part become the name of a file*
- Skin, lips, eyes, cloth and hair of sculptures shaded by OpenGL: *Shade the skin, cloth, eyes and hair of sculptures with OpenGL* and *Draw the hair of sculptures with a program of its own*
- Letters that stand in the scene, cut from the outlines of the font: *Stand letters in a scene on Linux, cut from the outlines of the font*, *Bound what a font file can ask for, and test the letters cut from it*, *Say when the letters of a script cannot be joined for a scene* and *Lay out the font Pillow carries as titles do*
- The same vertices for OpenGL and Warp in less time: *Pack vertices faster for OpenGL and Warp*
- On Warp, sculptures in plain materials, with a pupil and a white in their eyes: *Give the eyes of a sculpture their pupil and white again*
- `bash run.sh` works without the permission to execute, for example after unpacking a ZIP on Windows
- What an edit changed, one line of JSON for each preview with `ASHEN_EDIT_LOG=takes/edits.jsonl`: *Log what each edit changed in the picture on Linux when ASHEN_EDIT_LOG is set*

### Sound

- Speech in English and Czech: *Speak English and Czech lines on Linux with Piper or eSpeak NG when asked*, *Let another module speak dialogue lines without changing the Mac* and *Give Piper the copy of a voice that was checked*

### Warp

- Closer to the OpenGL picture: *Trace the mirror image through the ripples as OpenGL reads it*, *Sample pixel edges where OpenGL does on Warp* and *Blend a painted figure's colours across its triangles on Warp*
- Lamps, which Warp does not draw: *Stop at lamps and MATERIAL instead of drawing without them*

Warp no longer matches the OpenGL picture, which has changed since. The comparison of the two was removed. [What differs](gpu/README.md#how-it-differs-from-the-opengl-picture)

## What does not work on Linux

- **Finding people, things and eyes in a whole picture.** On a Mac Studio Places uses Apple's Vision framework for that, which has no Linux version. Here you draw round each thing that stands in front and send the corners of eyes. The rest of Places works, also the bundled `citadel` example.
- **Ray-traced light, the `cinema` and `master` presets, HDR and MetalFX.** They belong to the Metal renderer. `high` is the closest setting.

Camera roll, up to 128 subframes and formula-based shot lengths from the same release work on Linux.

[Everything else that differs](LINUX.md#what-differs-from-the-mac)

## Files changed

Compared with embwl0x's commit `5e7c55b`:

| File | Change |
| --- | --- |
| `linux/gl.py`, `linux/main.py` | Device choice and messages. `main.py` also starts the edit log and `flicker`, answers a question without loading what draws, and says where a misplaced command or shot belongs |
| `linux/encode.py` | Encoder choice, test encode, errors of FFmpeg, odd sizes refused by name, and a call when FFmpeg runs. A Studio movie is encoded while it is drawn |
| `linux/compare.py` | Says why a take without PNGs cannot be compared |
| `linux/core.glsl` | Sections that only programs for pictures and models from files hold. The hair of sculptures has a program of its own: it turns to the eye and is lit along its length |
| `linux/lib/ashen_core/renderer.py` | The program for models from files, four pictures for each material, and one upload for a scene with models that stands still. Pictures on panels with llvmpipe. Fetches a frame while the next one is prepared. A scene can choose the lens opening of a frame |
| `linux/flicker.py` | New. Measures how much a movie flickers |
| `linux/lib/media.py` | Adding sound to a movie: no hang on many warnings, and the reason when FFmpeg stops early |
| `linux/lib/studio/export.py` | New. Settles the encoder before the first frame |
| `linux/lib/studio/opengl.py` | Takes the encoder from `export.py`, answers from `help.py` and advice from `advice.py`. Takes in models, sculptures, pictures, the `subject` option and `plan.lens`. The guide names films from pictures |
| `linux/lib/studio/skinning.py` | New. Bones and face shapes of models on the processor |
| `linux/native/` | New. Small headers of our own for `simd` and `dispatch`, threads, a limit for memory and time, and the calls around the Mac's `Cloth.cpp`, `Clay.cpp` and `Picture.mm`, which are unchanged: `native.cpp`, `picture.cpp`, `dispatch.cpp`, `dispatch.h`, `simd.h`, `limits.h`, `exports.map` |
| `linux/lib/studio/native.py` | New. Builds the libraries for cloth, clay and pictures once, checks what goes in, keeps finished parts |
| `linux/lib/studio/painting.py` | New. Paints what was hidden in a picture and pulls edges tight, with two functions of the Mac's `Picture.mm` or, without a compiler, with NumPy |
| `linux/lib/studio/outlines.py` | New. Reads the outlines of letters from TrueType and CFF fonts, checking every offset and count |
| `linux/lib/studio/solid_letters.py` | New. Cuts outlines into closed solids with a rounded edge |
| `linux/lib/studio/letters.py` | Letters that stand in the scene, placed by the code that places titles |
| `linux/lib/studio/fetch.py` | New. Fetches a finished frame from the card while the next one is drawn |
| `linux/lib/studio/quality.py` | Lighter sheets of figures without a graphics card |
| `linux/lib/studio/focus.py` | New. Works out on whom the lens rests, its moves, its opening and the scene samples it needs |
| `linux/lib/studio/scene.py` | New. The scenes of `mac/studio/scene.py` with a lens that can follow a subject |
| `linux/lib/studio/picture_film.py` | New. Moves a camera over flat pictures, turns a folder into a film and changes shots by name |
| `linux/lib/studio/help.py` | New. Answers questions from what this copy contains, and describes the calls on `s` |
| `linux/lib/studio/advice.py` | New. Adds the next step to an error |
| `linux/lib/studio/edit_log.py` | New. Compares a preview with the one before and writes the log |
| `linux/lib/studio/film.py` | New. Adds the encoder to the names of film pieces and to the record, and keeps what `auto` chose while a film is drawn. Each shot of a blend draws in its own OpenGL context. Takes in `picture_film.py`, and the subject in the look of a film or a shot |
| `linux/lib/studio/speech.py` | New. Speech engines, approved voices and messages |
| `linux/bridge.py` | `--encoder`, `--png-writers`, `--png-level`, `--no-pngs` and the device line |
| `linux/movie_writer.py` | New. Hands the frames of Bridge and Studio to FFmpeg while the next one is drawn |
| `linux/png_writers.py` | New. Threads that save the PNGs of Bridge, and their compression level |
| `linux/run.sh`, `run.sh` | Help text, and the start without the permission to execute |
| `linux/tests/` | New: `test_blends.py`, `test_bones.py`, `test_corners.py`, `test_devices.py`, `test_edit_log.py`, `test_encoders.py`, `test_fetch.py`, `test_flicker.py`, `test_focus.py`, `test_help.py`, `test_letters.py`, `test_media.py`, `test_models.py`, `test_movie_writer.py`, `test_native.py`, `test_picture.py`, `test_picture_film.py`, `test_pictures.py`, `test_places.py`, `test_png_writers.py`, `test_speech.py`, `test_stream.py`. Changed: `test_linux.py` |
| `gpu/kernels.py`, `gpu/backend.py` | Water reflections, sample positions and painted figures. Stops at lamps |
| `gpu/studio_backend.py`, `gpu/test_backend.py` | Lamps, the messages for shader hooks, models from files, pictures and places, and tests of the corrections above |
| `mac/studio/flatten.py` | Bodies arrive bent by their bones and sculptures in plain materials. Models from files arrive bent too, and the kinds of a sculpture as those of a character. A layer of a place keeps the light of its picture. Vertices are packed in blocks, and shared ones as whole rows. The Mac does not use this file |
| `mac/studio/bones.py` | Bends a whole body on the processor. The Mac does not call it |
| `mac/studio/speech.py` | New. The macOS `say` call, moved from the next two files |
| `mac/studio/dialogue.py`, `mac/studio/sound.py` | Ask `speech.py` for the voice |
| `mac/studio/agent.py` | Asks each backend whether it takes models, pictures and sculptures. Asks a backend for answers, advice and tools of its own. Without a backend, as on the Mac, nothing changes |
| `mac/studio/headless.py` | Whether a backend draws models, sculptures and pictures |
| `mac/studio/clay.py`, `mac/studio/cloth.py` | Take the library from Linux where there is one. Cloth whose links, pins or bodies do not fit gets a message, also on the Mac |
| `mac/studio/sculpture.py`, `mac/studio/whole.py` | Names of parts are checked in files too and never name files, also on the Mac. Sheets use `high` where there is no `cinema` |
| `mac/studio/strands.py` | Fewer and wider strands on Linux |
| `mac/studio/figures.py`, `mac/studio/bring.py`, `mac/studio/place.py`, `mac/studio/places.py` | Limits for pictures and their readings, also on the Mac. Without the Mac's library `painting.py` paints, and the answer asks for outlines |
| `mac/studio/model.py`, `mac/studio/models.py` | A pose without a GPU, no check for the Mac's library, limits |
| `mac/studio/gltf.py`, `mac/studio/fbx.py`, `mac/studio/found.py`, `mac/studio/paint.py`, `mac/studio/plain.py` | Limits for damaged and hostile files, also on the Mac. An `.fbx` file no longer gets pictures from folders that are not its own |
| `mac/studio/schema.py`, `mac/studio/scene.py` | The field `subject` of a camera, which cannot be animated, and the words about fonts. A renderer that cannot focus on a subject says so |
| `examples/two-voices.json` | New. Two people at different depths speak in turn |
| `LINUX.md`, `gpu/README.md`, `README.md`, `MODELS.md`, `PICTURES.md`, `FILMS.md`, `STUDIO.md`, `AGENTS.md` | Guides |
| `LINUX-PORT.md` | New. This page |

Nothing in `Ashen Core/` or `Ashen Bridge/` was changed. The Metal renderers were not changed. The changes to files that the Mac uses were not tested on a Mac.

## Licences

- **Nick's work.** His eligible original code is under the Apache License 2.0. The pictures and textures named in the notices are under CC BY 4.0, and the terrain comes from the U.S. Geological Survey. The terms and credits are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md), with the licence texts beside them. Source files adapted from his code name him in their opening comment.
- **embwl0x's and nirzaf's work.** Some of their files are adapted from Nick's and name him and Apache-2.0. The others, among them `mac/studio/`, `examples/` and most of `linux/` and `gpu/`, state no licence of their own. Their guides give the terms of the original work and link to Nick's notices, but do not say which licence covers what was added later. Ask the authors before you reuse these files.
- **This fork's additions.** Offered under the [Apache License 2.0](Ashen%20Core/LICENSE.txt), without warranty, only to the extent that they are this fork's own work. Whatever was taken or ported from embwl0x's or nirzaf's work remains subject to their rights. This includes the formulas in `gpu/kernels.py`, the bending of bodies in `mac/studio/bones.py`, which follows the Metal shader, the macOS speech calls in `mac/studio/speech.py`, the hair of sculptures in `linux/core.glsl`, which follows the Metal shader, and the rounded edge in `linux/lib/studio/solid_letters.py`, which follows the look and an idea of `mac/metal/Letters.mm`. `Cloth.cpp`, `Clay.cpp` and parts of `Picture.mm` are embwl0x's and are compiled on your computer. The Metal files name Nick and Apache-2.0, but do not say which licence covers embwl0x's own additions to them. The files of others that this fork changed are not relicensed.
- **FFmpeg.** `./run.sh setup` downloads the `imageio-ffmpeg` package, which contains an FFmpeg program under the GPL, version 3 or later. This repository does not contain it.
- **Speech.** Piper and eSpeak NG are separate programs under the GPL, version 3 or later. You install them yourself. This repository contains neither them nor any voice.
