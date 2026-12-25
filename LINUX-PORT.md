# About this Linux fork

This is an unofficial community fork for Linux and WSL2, published at <https://github.com/qxp1X/ashen-engine>. It is based on [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) at commit [`966a42e1`](https://github.com/embwl0x/ashen-engine/commit/966a42e167453561898fe1912ec7e7653e218917). That is an independent fork of [Nick's Ashen Engine](https://github.com/nkieswetter/ashen-engine). None of them is affiliated with this fork or endorses it. Please report problems with it in [its own issues](https://github.com/qxp1X/ashen-engine/issues), not to them.

[How to use it](LINUX.md)

## Who made what

| Who | What |
| --- | --- |
| [Nick](https://github.com/nkieswetter) | Created and directed Ashen Engine and Ashen Reach: the original Core and Bridge, their shaders, pictures and textures. Everything in `Ashen Core/` and `Ashen Bridge/` |
| [embw_l0x](https://github.com/embwl0x) | The Metal renderers, Studio with its agent and MCP tools, sound, characters, sculpting, models, pictures, films, examples and guides. The Mac's light, films, titles and pictures on panels on Linux. The lens that follows who speaks, the first answers in plain words and films from a folder of pictures |
| [nirzaf](https://github.com/nirzaf) (M.F.M Fazrin) | The first headless Linux renderer, its Film and High qualities, and the CUDA renderer through Warp. Models from files with bones, clips and pictures, solid letters, cloth and strands on Linux. Most of the later work on lamps, shadows, glass, reflections, dusty air, memory and speed there, and the reading, joining and checking of movies |
| [qxp1X](https://github.com/qxp1X), this fork | The additions listed below |

## What came from others ahead of their version

Three open pull requests of nirzaf to embwl0x/ashen-engine were merged here as they are, with nirzaf as the author of their commits, before they were merged there:

| Pull request | Commit | What |
| --- | --- | --- |
| [46](https://github.com/embwl0x/ashen-engine/pull/46) | `ab4e7c5` | Copies of a shape in a glTF file (`EXT_mesh_gpu_instancing`), also under a moving parent |
| [47](https://github.com/embwl0x/ashen-engine/pull/47) | `a0799a1` | Neighbouring copies with one cut-out or see-through material are one draw instead of one each. Gaps in the shadow stay gaps |
| [48](https://github.com/embwl0x/ashen-engine/pull/48) | `fd40dde` | The parts of a model take over its placement instead of working it out again, and neighbouring copies are placed as a group |

They are in `mac/studio/gltf.py`, `model.py`, `models.py`, `found.py`, `scene.py` and `flatten.py`, in `linux/lib/ashen_core/renderer.py` and in the tests. In `flatten.py` a group of copies comes first, then this fork's packing of shared vertices, then the single object. What this fork put on top of them is [below](#models-sculptures-and-pictures). Pull requests [39](https://github.com/embwl0x/ashen-engine/pull/39) and [40](https://github.com/embwl0x/ashen-engine/pull/40), taken ahead before, are part of embw_l0x's version now.

Also not this fork's own ideas:

- The first build of `Cloth.cpp` for Linux and the way cloth behaves there are nirzaf's.
- The look of skin on sculptures follows `living()` in embw_l0x's `mac/metal/Core.metal`. The light along the streaks of a picture follows `coreFlow` there.
- The painting of hidden parts of a picture is embw_l0x's `mac/metal/Picture.mm`, two functions of which are compiled on your computer.
- [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) found out how to register NVIDIA's EGL library on Colab.

## What this fork adds

Two fixes that began here are part of embw_l0x's version: complete colour tags in movies written by FFmpeg 8 ([#5](https://github.com/embwl0x/ashen-engine/pull/5)) and drawing through an X display with `ASHEN_GL_BACKEND=x11` ([#6](https://github.com/embwl0x/ashen-engine/pull/6)).

Each line below ends with the subject of its commit.

### Devices

- GPU or software with `ASHEN_RENDERER`, the Windows GPU under WSL2, and reasons when it does not work: *Choose the Windows card, any GPU or software rendering, and say why not*
- Pictures on panels and on models with llvmpipe: *Show pictures and models from files without a graphics card*

### Movies

- NVENC when asked, one encoder for all pieces of a film, drawing while FFmpeg works, a time limit for an FFmpeg that stands still: *Encode movies on an NVIDIA card when asked, and draw while FFmpeg works*
- Bridge flights without PNGs, PNG threads and levels: *Encode a Bridge flight while it is drawn, without PNGs, and save PNGs beside the drawing*
- Clips trimmed without encoding them again are read as a player shows them. Joining names a full disk and ends FFmpeg on Ctrl-C: *Read clips that were trimmed without encoding them again, and end FFmpeg on Ctrl-C while it joins*
- Numbers for flicker in a finished movie, with limits for tests: *Measure how much a movie flickers*
- A test that looks at blends and cuts of whole films: *Test blends and cuts of whole films, frame by frame*

The check of frames, times and size before a movie is published is nirzaf's ([#24](https://github.com/embwl0x/ashen-engine/pull/24)). This fork gave it a time limit.

### Models, sculptures and pictures

- Limits for damaged and hostile model files, and more kinds of pictures: *Stop model files made to do harm before they cost time or memory, and open every kind of picture they name*
- Glass from a picture, bumps that follow the tangents, notes about what is left out: *Let a picture say which part of a model is glass, turn bumps over where its tangents do, and name what is left out*
- Limits for the copies in a glTF file, and one copy with a note where bones bend it: *Count all copies of a glTF file before the first is made*, *Open a skinned model with one of its copies where the file can do without the rest*, *Lay a face shape once for all copies of a mesh, and look at the time for each*, *Count the triangles of every copy when a model is read*, *Stand a model of very many copies on the floor*, *Tell the names of copies' own numbers without what else is in them* and *Read glTF files of earlier imports again once, for their copies*
- Tests that shared pictures, batched draws and grouped copies look as each does alone: *Test that shared pictures, batched draws and grouped copies look as each does alone*. A test that shows what pull request [45](https://github.com/embwl0x/ashen-engine/pull/45) will repair: *Show with a test that maps with places of their own are left out*
- Grey pictures with 16 bits, read the same way everywhere: *Read 16 bits of grey as they look wherever a picture is used* and *Take only files for 8 bits written in 16, not dark frames from a program*
- One place opened by several processes at once: *Let one process at a time paint the layers of a place*, *Keep the camera paths of two processes in one place*, *Keep a camera path under the reading it was made from* and *Say so when another process keeps a place busy for ten minutes*. `mac/studio/place.py` is part of the stamp of every painted place, so any change to that file has all of them painted again
- Cloth and clay from the Mac's own C++ files in one library, with limits for memory, time and numbers: *Build cloth and clay on Linux as one library, with limits* and *Refuse strokes and garments that Clay.cpp cannot count, and files named over the wire*
- Sculptures, their hair and their skin in OpenGL. Hair and skin have programs of their own, which are built only when a scene has some: *Sculpt on Linux, with programs of their own for hair and skin*, *Keep the light of a window from leaking round a neck*, *Keep eight people sculpted on Linux instead of three* and *Pack a shared vertex of a figure once, a third faster*
- Figures and places from one picture, with limits for sizes, numbers, masks and links: *Turn a picture into a place a camera flies through, or a figure that walks, on Linux* and *Say on Linux what to do instead of a figure from pictures of several sides*
- Films of a folder that keep up with it, and shots of one scene told apart by name: *Make a film of a folder of pictures on Linux, keep it up with its folder and tell shots of one scene apart*, *Name a damaged PNG in a folder of pictures before it becomes a place*, *Give a film back to a folder that has lost its pictures, and refuse links among the films* and *Let as many pictures become places at once as memory holds*
- Fonts that are damaged or ask for too much: *Keep broken font files from stopping or flooding titles and solid text, and test Czech marks*

### Sound and tools

- Speech in English and Czech: *Speak dialogue lines on Linux through Piper or eSpeak NG*
- What an edit changed, one line of JSON for each preview with `ASHEN_EDIT_LOG=takes/edits.jsonl`: *Note what every preview changed, if a log is asked for* and *Start the flicker measure and the edit log from run.sh*

- Questions in plain words and the next step beside an error. embw_l0x's `mac/studio/ask.py` gives the calls of a Python shot and their examples. On Linux this fork's search takes the place of the one in it: *Answer questions in plain words on Linux, with lines that work there*, *Name the next step beside an error, on the command line and over MCP* and *Say what has to be drawn by hand when a picture becomes a place*

### The CUDA renderer

- nirzaf's Warp renderer comes nearer to the OpenGL picture: pixel edges, the mirror image of a floor and the colours of painted figures. It stops with a message at lamps, pictures, places and models from files instead of leaving them out: *Bring Warp nearer to the OpenGL picture and stop at lamps, pictures and models*. Its pictures therefore differ from those of `aa6501ec`

## What gave way to embw_l0x's and nirzaf's work

The version of this fork before 25 December 2026 had its own code for these. It was dropped, because theirs does the same or more: the lens that follows a subject, letters that stand in the scene, the bending and drawing of models, films of flat pictures, the shading of sculpted skin, and fetching a frame ahead from the card, which no longer saved time. [What to write now](LINUX.md#if-you-used-an-earlier-version-of-this-fork)

## Files changed

Compared with embw_l0x's commit `966a42e1`:

| File | Change |
| --- | --- |
| `linux/gl.py`, `linux/main.py` | Device choice and messages, doctor. `main.py` also starts the edit log and `flicker`, and says where a misplaced shot or agent command belongs |
| `linux/encode.py` | Encoder choice, test encode, errors of FFmpeg named without needing the disk, a time limit, odd sizes refused by name. A Studio movie is encoded while it is drawn |
| `linux/movie_writer.py` | New. Hands the frames of Bridge and Studio to FFmpeg while the next one is drawn |
| `linux/png_writers.py` | New. Threads that save the PNGs of Bridge, and their compression level |
| `linux/bridge.py` | `--encoder`, `--png-writers`, `--png-level`, `--no-pngs` and the device line |
| `linux/compare.py` | Says why a take without PNGs cannot be compared |
| `linux/flicker.py` | New. Measures how much a movie flickers |
| `run.sh`, `linux/run.sh` | Starting without the permission to execute, help text |
| `linux/core.glsl` | Sections that only the programs for hair, skin and the layers of a place hold |
| `linux/lib/ashen_core/renderer.py`, `linux/lib/ashen_core/deform.py` | Those programs, and where skin lies on the body at rest. In programs with pictures the triangle's number comes from the vertex shader, because llvmpipe of Mesa 26.0 reads the picture's places as nothing when asked for `gl_PrimitiveID` |
| `linux/lib/media.py` | embw_l0x's and nirzaf's reader and join, with these on top: hidden frames of trimmed clips, the reason of a failed join without a file on the disk, Ctrl-C |
| `linux/lib/studio/export.py` | New. Settles the encoder before the first frame |
| `linux/lib/studio/film.py` | New. Adds the encoder to the names of film pieces and to the record, keeps what `auto` chose while a film is drawn, and takes in `picture_film.py` |
| `linux/lib/studio/picture_film.py` | New. What a folder of pictures may hold, how a film keeps up with it, shots by name, memory |
| `linux/lib/studio/painting.py`, `linux/native/picture.cpp` | New. Cuts two functions out of `mac/metal/Picture.mm`, builds them, and does the same in NumPy without a compiler |
| `linux/lib/studio/letters.py`, `linux/lib/studio/type_mesh.py` | A broken font file is left out and stops no title. One letter may ask for so many points and no more |
| `linux/lib/studio/native.py` | New. Builds the libraries once, checks what goes in, keeps finished parts |
| `linux/native/` | Headers of our own for `simd` and `dispatch`, threads, limits and the calls around `Cloth.cpp` and `Clay.cpp`, which are unchanged. `simd/simd.h` takes the place of nirzaf's |
| `linux/lib/studio/ask.py` | New. Answers questions on Linux, with the descriptions and examples of `mac/studio/ask.py` |
| `linux/lib/studio/advice.py` | New. The next step beside an error |
| `linux/lib/studio/edit_log.py` | New. Compares a preview with the one before and writes the log |
| `linux/lib/studio/speech.py` | New. Speech engines, approved voices and messages |
| `linux/lib/studio/opengl.py`, `linux/lib/studio/quality.py` | Take the encoder from `export.py` and answers from `ask.py` and `advice.py`, say that sculptures and pictures draw here, and draw lighter sheets of figures without a graphics card |
| `gpu/backend.py`, `gpu/kernels.py`, `gpu/studio_backend.py`, `gpu/test_backend.py` | The changes to the CUDA renderer above, with tests |
| `linux/tests/` | New: `ffmpeg_stand_in.py`, `test_blends.py`, `test_batches.py`, `test_bones.py`, `test_devices.py`, `test_edit_log.py`, `test_encoders.py`, `test_figures.py`, `test_flicker.py`, `test_fonts.py`, `test_help.py`, `test_media.py`, `test_model_copies.py`, `test_model_files.py`, `test_picture.py`, `test_movie_writer.py`, `test_native.py`, `test_picture_film.py`, `test_pictures.py`, `test_places.py`, `test_png_writers.py`, `test_speech.py`, `test_stream.py`. Changed: `test_encode.py`, `test_linux.py` |
| `mac/studio/found.py`, `gltf.py`, `fbx.py`, `plain.py`, `model.py`, `models.py` | Limits for damaged and hostile files, notes about what is left out, `transmissionTexture` and tangents on Linux. nirzaf's pull request 46 with limits |
| `mac/studio/paint.py` | Pictures are measured before they are opened and packed one after another. TGA, TIFF, BMP and WebP open in a fresh process. An `.fbx` file no longer gets pictures from folders that are not its own. Glass from a picture |
| `mac/studio/flatten.py`, `bones.py`, `scene.py` | Bodies arrive bent. Shared vertices are packed once. The layers of a place. nirzaf's pull request 48 |
| `mac/studio/cloth.py`, `clay.py`, `sculpture.py`, `whole.py`, `strands.py`, `eyes.py`, `around.py`, `pictures.py` | Take the library from Linux where there is one. Names of parts never name files, also on the Mac. Fewer and wider strands on Linux. 16 bits of grey |
| `mac/studio/bring.py`, `figures.py`, `place.py`, `places.py`, `sides.py`, `film.py` | Limits, also on the Mac, and words where a Mac is needed |
| `mac/studio/speech.py` | New. The macOS `say` call, moved from the next two files |
| `mac/studio/dialogue.py`, `mac/studio/sound.py` | Ask `speech.py` for the voice |
| `mac/studio/agent.py`, `mac/studio/headless.py` | A backend says whether it draws sculptures and pictures, and may answer questions, offer more MCP tools and add to an error. A request from the wire names no pictures to match, also on the Mac, and with the Linux launcher no picture files |
| `.github/workflows/checks.yml` | More time for the Linux jobs |
| `tools/package-linux.sh` | Takes `LINUX-PORT.md` along |
| `NOTICE` | The notice of this fork below that of embw_l0x, which is unchanged |
| `QUALITY.md`, `linux/tests/test_flatten.py`, `linux/tests/test_models.py` | What nirzaf's pull requests 46, 47 and 48 bring. One test marks the extension as required, since a file that can do without it opens here |
| `README.md`, `LINUX.md`, `LINUX-PORT.md` | The guides of this fork. `LINUX.md` is built on that of embw_l0x and nirzaf |
| `AGENTS.md`, `CONTRIBUTING.md`, `FEATURES.md`, `FILMS.md`, `MODELS.md`, `PICTURES.md`, `SCULPTING.md`, `STUDIO.md`, `llms.txt`, `gpu/README.md`, `docs/engine/linux/README.md` | What is different on Linux and in this fork |

Nothing in `Ashen Core/` or `Ashen Bridge/` was changed, and neither were the Metal renderers in `mac/metal/`. The changes to files that the Mac uses were not tested on a Mac.

## Licences

- **Nick's work.** The eligible original code is under the Apache License 2.0. The pictures and textures named in the notices are under CC BY 4.0, and the terrain comes from the U.S. Geological Survey. The terms and credits are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md), with the licence texts beside them.
- **embw_l0x's work.** What embw_l0x added is under the [Apache License 2.0](LICENSE), with the [notice](NOTICE).
- **nirzaf's work.** The notice of embw_l0x says that it is copyright of its author. It is part of embw_l0x's version, which this fork takes as a whole under the Apache License 2.0. embw_l0x's [contribution guide](CONTRIBUTING.md) names that licence for new contributions. We know of no separate statement by nirzaf about the earlier work.
- **This fork's additions.** Under the Apache License 2.0, without warranty, only for what is this fork's own work. Code taken or translated from embw_l0x or nirzaf stays under their terms, and so do their files that this fork changed.
- **FFmpeg.** `./run.sh setup` downloads the `imageio-ffmpeg` package, which contains an FFmpeg program under the GPL, version 3 or later. This repository does not contain it.
- **Speech.** Piper and eSpeak NG are separate programs under the GPL, version 3 or later. You install them yourself. This repository contains neither them nor any voice.
