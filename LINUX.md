# Running Ashen on Linux

Modified 2026-12-24 and 2026-12-25 by qxp1X, unofficial Linux work: the parts about WSL2, choosing the device, movie encoders, Bridge without PNGs, sculptures, pictures, spoken lines, the edit log and flicker. The rest is the guide of embw_l0x and nirzaf.

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present, and so is the Windows GPU under WSL2. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

| You want to | Start with |
| --- | --- |
| [Set up Linux or WSL2](#set-up) | `./run.sh setup` |
| [Find out why it does not start](#if-something-stops) | `./run.sh doctor` |
| [Bring in a 3D model](#import-a-model) | `./run.sh agent bring robot.glb` |
| [Sculpt something, or hang up cloth](#cloth-sculptures-and-hair) | `./run.sh agent sculpt ember --start dragon` |
| [Turn a picture into a figure or a place](#figures-and-places-from-pictures) | `./run.sh agent bring PICTURE` |
| [Make a film from a folder of pictures](#a-film-from-a-folder-of-pictures) | `./run.sh agent film FOLDER` |
| [Encode movies on an NVIDIA card](#movies) | `ASHEN_ENCODER=auto ./run.sh agent render start` |
| [Draw a Bridge flight without saving PNGs](#bridge) | `./run.sh full --fps 60 --no-pngs` |
| [Ask how to do something](#ask-how) | `./run.sh agent describe "how do I blur the background"` |

If you know an older version of this fork, see [what its options are called now](#if-you-used-an-earlier-version-of-this-fork).

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), internet access for the first launch and the OpenGL libraries:

```sh
sudo apt install libegl1 libgl1 libgl1-mesa-dri              # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-libGL mesa-dri-drivers     # Fedora
```

Studio, Core scenes and Python shots need OpenGL 4.1. The original Bridge renderer needs 3.3. Mesa's llvmpipe offers both.

```sh
git clone https://github.com/qxp1X/ashen-engine
cd ashen-engine
./run.sh setup
./run.sh agent preview start --quality film
```

embw_l0x offers the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/download/studio-figures/Ashen-Linux-Engine.tar.gz) without Bridge as a download. It has none of [what this fork adds](https://github.com/qxp1X/ashen-engine/blob/main/LINUX-PORT.md#what-this-fork-adds).

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export, and uharfbuzz and Shapely for solid letters. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks on the device that Ashen would draw with. Some of them need a C++ compiler.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

### Environment variables

| Setting | Effect |
| --- | --- |
| `ASHEN_RENDERER=auto` | Default. Use a GPU if there is one, otherwise llvmpipe on the CPU |
| `ASHEN_RENDERER=gpu` | Stop with an explanation if only software rendering is available |
| `ASHEN_RENDERER=software` | Draw with llvmpipe, also on a machine with a GPU. Ignores `ASHEN_EGL_DEVICE` |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL. Works with all three modes |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several. They count from 0 |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use only this FFmpeg. It needs libx264 for MP4 on the CPU, and libx265 for HEVC and the small copies of a film |
| `ASHEN_ENCODER=auto` | Choose the [movie encoder](#movies) |
| `ASHEN_SPEECH=piper` | Let an engine speak [dialogue lines](#spoken-lines) |
| `ASHEN_EDIT_LOG=takes/edits.jsonl` | Write down [what each edit changed](#what-an-edit-changed) |
| `ASHEN_THREADS=2` | Processors for [sculpting](#cloth-sculptures-and-hair). All of them by default |

`./run.sh doctor` prints the device, whether it is hardware or software, and the mode:

```text
OpenGL · llvmpipe (LLVM 21.1.8, 256 bits) · software · ASHEN_RENDERER=auto
```

A GPU and llvmpipe draw nearly the same picture, but not an identical one. Finish a film with the renderer you started with.

### WSL2

Ashen reaches the Windows GPU through Mesa's d3d12 driver and the libraries in `/usr/lib/wsl/lib`. No display is needed. Mesa does not try that driver by itself, so `auto` and `gpu` ask for it. If it does not start, `auto` draws with llvmpipe and prints the reason, and `gpu` stops. To draw on the CPU, set `ASHEN_RENDERER=software`. If you set `GALLIUM_DRIVER` or `LIBGL_ALWAYS_SOFTWARE` yourself, Ashen leaves the choice to you.

On a computer with two GPUs, choose one by part of its name:

```sh
MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA ./run.sh doctor
```

Starting on the Windows GPU can take ten seconds or more the first time. For a single small still, `ASHEN_RENDERER=software` is just as good.

This was tested with one GeForce RTX 5060. Native Linux with a GPU, AMD and Intel cards, and computers with two GPUs have not been tested with these settings.

### If something stops

| Message | What to do |
| --- | --- |
| `Could not load libEGL.so.1` or `libGL.so.1` | Install the package the message names |
| `EGL found no usable OpenGL driver` | Install `libgl1-mesa-dri` or `mesa-dri-drivers`, or your GPU vendor's driver |
| `Studio and Core scenes need OpenGL 4.1, but this device offers …` | Update the driver, or set `ASHEN_RENDERER=software` |
| `ASHEN_RENDERER=gpu, but OpenGL offers only llvmpipe` | Check the GPU driver and access to `/dev/dri/renderD*`. Unset `LIBGL_ALWAYS_SOFTWARE` and `GALLIUM_DRIVER` |
| `the Windows GPU is not available`, or `no Windows GPU:` after the device | Follow the reason after it. Usually WSL or the Windows GPU driver needs an update |
| `ASHEN_EGL_DEVICE=3 does not exist` | Choose a lower number. The message says how many devices there are |
| `Could not create an OpenGL context on the X display` | Check `DISPLAY`, or unset `ASHEN_GL_BACKEND` |
| `Cannot use h264_nvenc: …` | Follow the reason, or use `ASHEN_ENCODER=auto` |
| `libEGL warning: Not allowed to force software rendering …` | Nothing. Mesa prints it in software mode and the picture is fine |
| `Cloth, hair and sculptures need a C++17 compiler once …` | Install it: `sudo apt install g++` or `sudo dnf install gcc-c++` |
| `Permission denied` when you start `./run.sh`, for example after unpacking a ZIP on Windows | `bash run.sh`, or once `chmod +x run.sh linux/run.sh` |

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser, unless you set `ASHEN_RENDERER=software`. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Bridge

Bridge needs the full repository. Every mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing`, `full`, `full --fps 60`, `still` and `preview`, with `--edit Lower.json`, `--format mp4|webm|both|png`, `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME`.

Linux runs the original Reach passes and GLSL shaders from `Ashen Bridge/` through the original Core renderer, unchanged, so a Linux take shows the original OpenGL look rather than the Mac's Metal re-implementation. [linux/bridge.py](linux/bridge.py) adds the Mac fork's 60 fps frame plan, the four scene settings, the release checks, the resource audit and the receipt. Full-size modes draw 1920 × 1080 with eight jittered passes per frame. The original release refuses software rasterisers because its takes were matched to one GPU. The Linux launcher allows llvmpipe and records it in the receipt (`software_rasteriser`). Pass `--require-gpu` or set `ASHEN_RENDERER=gpu` to stop instead.

PNGs are compressed on up to four threads while the next frame is drawn, as on the Mac. By default one processor stays free for drawing if there is more than one. The files are the same bytes as with a single thread. `--png-writers N` sets the number, from 1 to 16. At most N + 3 finished 1080p frames of 6.2 MB wait in memory. If a file cannot be written, for example because the disk is full, the launcher names it, exits with an error and writes no receipt. In the receipt `save_s` is the time a frame took in its thread, so the sum can exceed the length of the render.

`--png-level N` compresses the PNGs less (1, faster and larger) or more (9, slower and smaller). The pixels are the same at every level. Without it the files are byte for byte those of the original renderer.

`--no-pngs` sends the frames of `preview`, `crossing` and `full` straight to FFmpeg while the next one is drawn, and writes no PNGs. The encoder, its settings and the pixels it gets are the same as without the option:

```sh
./run.sh full --fps 60 --no-pngs
```

The take then holds the MP4, `settings.json` and `receipt.json`. Without PNGs it cannot be compared or encoded again, and `./run.sh compare` and `./run.sh encode` say so. The option works with every `--encoder`, but only with `--format mp4`, and not together with `--png-writers` or `--png-level`. At most five finished 1080p frames of 6.2 MB wait in memory. The receipt says `"pngs": false` and has the SHA-256 of the pixels of each frame (`rgb_sha256`).

If FFmpeg fails, the disk is full, you press Ctrl-C or the terminal is closed, no part of the movie and no receipt stays, and the flight has to be drawn again. With PNGs, a failed movie can be encoded again from the pictures.

Times on one PC under WSL2 (Intel Core i5-14400F, GeForce RTX 5060), one run of each on 25 December 2026, for `full` at 30 fps, 240 frames, with one logical CPU:

| Version | Time |
| --- | ---: |
| embw_l0x's `bfce0f0` with `GALLIUM_DRIVER=d3d12` set by hand, before the MP4 is encoded | 204 s |
| This fork, before the MP4 is encoded | 174 s |
| This fork with `--no-pngs` and `--encoder h264_nvenc`, with the finished MP4 | 45 s |

The pixels of all 240 frames were the same in all three.

The whole command `full --fps 60`, 480 frames with libx264, until the MP4 was ready. One run of each on the same PC on 25 December 2026, with this fork's version `356f74d`, before it moved to the present base. It was not measured again:

| Logical CPUs | Default | `--png-level 1` | `--no-pngs` |
| --- | ---: | ---: | ---: |
| 1 | 392.7 s | 219.4 s | 103.0 s |
| 3 | 190.9 s | 122.3 s | 76.3 s |

The `elapsed_s` of a receipt ends before the movie is encoded if PNGs are written, and after it with `--no-pngs`, so do not compare those two numbers.

With more than one thread libx264 makes a slightly different file each time, also from the same PNGs.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL translation of the Mac's `Core.metal`: the same light, clouds, skin, glass tint, brushed metal, up to 64 lamps, beams in dusty air, wet floors, pictures, smoke and shader hooks. Example stills drawn with both renderers at 640 × 360 differ by under 1.5 levels of 255 on average in standard and film. Scenes full of metal, glass and mirrors differ by 2 to 6, for the reasons [below](#what-differs-from-the-mac). The Meridian House test checks that the mean absolute difference from the original rc6 render stays below 3 on the same scale, most of it in metal that now mirrors the scene. [Movies](#movies) are H.264 MP4, HEVC or ProRes 422. Sound goes in as AAC, and `agent score` works on finished movies.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

### Ask how

```sh
./run.sh agent describe "how do I blur the background"
```

The answer has up to five things, best first: an action, an option, a field of a scene or film, a call in a Python shot, a chapter of a guide. `try` is a line for this computer, with your own file in it where `needs` says so. `read` says where to go on. What needs a Mac says so under `on_linux`, with the closest thing here. Slips of the keyboard are put right and shown under `read_as`. If nothing fits, there is no answer. Questions are in English and up to 400 characters. Nothing is sent anywhere, drawn or written.

In a terminal the answer is text, for programs it is JSON. Exact requests such as `describe render fps`, `describe s.text` and `describe s` answer as on the Mac. MCP clients ask with `ashen_describe`, or with `ask` in `ashen_guide`.

Errors keep their fields. Where the message leaves the step open, `do` says what to do now, and `where` names the line of your own Python file:

```json
{"error":"Problem","path":"arguments","message":"argument --codec: invalid choice: 'hdr' (choose from 'h264', 'hevc', 'prores')",
 "do":"HDR needs a Mac. Movies are SDR here, and --codec hevc or prores is the closest. Use --codec hevc here"}
```

The descriptions and examples of the calls for Python shots are embw_l0x's.

### What an edit changed

```sh
ASHEN_EDIT_LOG=takes/edits.jsonl ./run.sh agent preview start
```

With this setting every preview adds one line of JSON to the file: the fields of the scene that differ from the preview before, how much of the picture moved and where, and how long the preview took. The answer of the command gets the same under `changed`. It compares with the last preview at the same time and size, so use one file per scene. A Python shot counts as one field. Boards, movies and plans are not logged. The file names the objects of your scenes and your graphics card.

## Import a model

From a current checkout, use [the model workflow](MODELS.md) with a local GLB, glTF, FBX, OBJ, STL or PLY file. Keep its textures beside it.

```sh
./run.sh agent bring robot.glb
```

Check the returned sheet and use the revision in `scene` for a preview with `--quality film`. Use the returned model name in JSON or `s.model`. To correct a model's scale, run `./run.sh agent bring robot --height 1.8` with its name and height in metres. Use the local CLI to read files and change import settings. MCP and agent call can use saved names.

OpenGL draws base color, roughness, metallic, occlusion, normal and glow maps, also without a graphics card. Skinning and shape changes run on the CPU before upload. Large animated meshes can be expensive, especially with many subframes. Each pose expands to triangles and shares the eight-million-triangle limit with the rest of the scene.

What a file may ask for is limited, so that a damaged or hostile one ends with a message:

- 8 million triangles with every copy of a part counted, 65,536 parts, 65,536 face shapes, 4,096 clips, 262,144 nodes, and 2,048 nodes below each other
- while it is read, a twelfth of the computer's memory, at least 0.8 GB and at most 1.6 GB, and 10 minutes
- pictures of up to 67 million pixels. A larger JPEG opens at a half, a quarter or an eighth of its size. Any other kind is left out with a note
- nothing outside the model's own folder, and folders such as `textures` next to it for `.fbx`. Name any other folder with `--set '{"pictures": "/path"}'`

Copies in a glTF file (`EXT_mesh_gpu_instancing`) share one mesh, follow the node they belong to and count toward the 65,536 parts. A file that asks for more ends with a message before the first copy is made. A mesh that bones bend cannot be repeated this way. If the file can do without the extension, one copy opens and `notes` says so, otherwise the import stops. Bring in the file again if an earlier import showed only one copy.

Copies of one part that stand next to each other in the scene and share a material are drawn in one go, also when their pictures have holes (`MASK`) or are see-through (`BLEND`). The picture stays the same.

`notes` in the answer names what was left out. Clear coat, sheen, index of refraction and specular color of glTF are not drawn. Neither is a second set of texture places.

## Cloth, sculptures and hair

`./run.sh agent sculpt`, the shape `sculpture`, `s.sculpt`, cloth from `studio.cloth` and hair work here as in [Sculpting](SCULPTING.md):

```sh
./run.sh agent sculpt ember --start dragon
./run.sh agent sculpt ada --start amara
```

All eight finished sculptures build: the dragon, the traveler, man, amara, mei, sofia, marcus and rafael.

The first of them builds one small library from the two C++ files the Mac uses, in a few seconds. That needs a C++17 compiler, `clang++` or `g++`: `sudo apt install g++` on Debian or Ubuntu, `sudo dnf install gcc-c++` on Fedora. `CXX` names another one. Nothing is downloaded. Apart from [places from pictures](#figures-and-places-from-pictures) and setup on aarch64, nothing else asks for a compiler. The library stays in `.build/native`, in a folder only you can write to, or in `~/.cache/ashen-engine` where `.build` cannot be one. When the sources or the compiler change it is built again.

Sculpting uses every processor. `ASHEN_THREADS=2` sets another number, and the result is the same. A person takes about a minute the first time and less than a second after that. Finished parts stay in `.build/clay`, up to 2 GB for all sculptures together, and those used longest ago go first.

Sculptures are coarser here than on the Mac, because OpenGL takes every triangle by itself: the dragon has 2.2 million triangles, a person 3.3 to 3.6 million, the traveler 4.5 million. A scene can hold 8 million. Of long hair and fur every third strand is drawn, three times as wide. Skin has the pores, creases, freckles and oil of the Mac, without the light that travels under it. Soft shadows can show a fine pattern at their edges.

A sculpture from somebody else is checked before it is built. Numbers that are none, sizes, turns and counts out of range, and names of parts that are more than small letters, numbers, `-` and `_` end in a message. One step may take up to 4 GB, never more than 60% of the free memory, and 15 minutes. Over MCP and `agent call` a request cannot name a picture to match: add it with `./run.sh agent sculpt NAME --set` first, as with pictures in scenes.

Building a figure or a face from photographs by itself (`agent bring` with a folder of pictures) needs what a Mac sees in them. Marking the places by hand (`match` with `points`) needs nothing of the kind.

### Cloth and strands

Shots that use `studio.cloth` need the same library. [Standard](examples/standard.py) is a windblown banner above a field of stones:

```sh
./run.sh shot examples/standard.py preview --quality film --size 320x180 --at 2.2
```

The `cloth.status` field in `./run.sh agent capabilities` holds for cloth and clay alike: `cached` for an existing library, `build_on_use` when a compiler is on PATH, `compiler_required` when there is none, `source_unavailable` when the C++ files are missing.

## Figures and places from pictures

```sh
./run.sh agent bring fox                         # the figure that ships with Ashen
./run.sh agent bring citadel                     # the place that ships with Ashen
./run.sh agent bring drawing.png --kind person
./run.sh agent bring street.jpg --kind place
```

One figure on a plain backdrop becomes a figure that walks and waves, and a whole scene becomes a place a camera flies through. [PICTURES.md](PICTURES.md) is the guide, and the steps and answers are the same. The joints of a figure are proposed here too, and light runs along the streaks of a dark picture. These things differ:

- **Nothing here finds people, things or eyes in a whole scene by itself.** On a Mac Apple's Vision does that. Draw round each thing that stands in front, as the answer asks, and send the two corners of each eye that should blink.
- **A figure from pictures of several sides** needs a Mac. Here `bring` says so and names the one picture to bring in instead.
- **What was hidden** behind a thing is painted in by the Mac's own code, which is built here once with the same C++ compiler as [sculptures](#cloth-sculptures-and-hair). Without a compiler it is filled with soft colours, and the answer says so. Such a place is painted again once there is one.
- **Sizes:** a picture may have up to 67 million pixels. Larger JPEGs are opened smaller, others are refused with a message. A place keeps 2,000 pixels along the longer side, on a Mac 3,000. Building one of 1920 × 1080 took 1.1 GB of memory and about 10 seconds on two processors, one of 2000 × 2000 took 2.2 GB.
- **Without a graphics card** the sheet of a figure is drawn smaller and coarser.
- **Over MCP** and `agent call`, `bring` takes the names of figures and places that are here already. Bring a new picture in on the command line first.

### A film from a folder of pictures

```sh
./run.sh agent film ~/Pictures/trip
./run.sh agent film trip --set '{"shots": {"beach": {"seconds": 6, "camera": {"move": "orbit", "close": 0.4}}}}'
```

This works as in [FILMS.md](FILMS.md): every picture becomes a place with a camera of its own, in the order of the file names, with 2 before 10. The rotation a camera noted is taken into account. The folder is only read, and the film lies in `takes/films`. Since nothing finds people here, whoever stands in front moves only after you draw round them: run the `picture` line of the answer. On Linux a few things are added:

- **What stays out** is listed in `left_out` with the reason: links, pictures of another kind such as HEIC, pictures under 64 pixels, overviews, and those past 200. A damaged picture stops the film and is named.
- **Run it again** and the same film goes on. New pictures come in at their place by name, and those that are gone leave the film. The answer says so in `new` and `gone`. Your corrections stay, and a shot you took out stays away.
- **Two folders of the same name** have a film each, the second is called `trip-2`.
- **Two shots of one scene** are called `halo` and `halo 2`, and `set` finds either by that name.
- As many pictures become places at once as memory holds.
- **Two processes on one place** do not get in each other's way. The first one paints its layers, the second waits and uses them.

Grey pictures with 16 bits keep their tones in figures, places, sculptures and on panels.

A picture fills the frame, so a wide film shows only a part of an upright picture. For mostly upright pictures set `{"aspect": "portrait"}`.

## Films and titles

```sh
./run.sh agent film lightkeeper
./run.sh agent watch movie.mp4
```

[Films](FILMS.md) are made as on the Mac: the same list of shots, answers, sheet and `--stop`. A finished film draws 24 subframes a frame, which takes long without a GPU. Put `"look": {"subframes": 8}` in `film.json` for about a third of the time.

Finished pieces are kept, and the encoder is part of what a piece is made from: after a change of `ASHEN_ENCODER` the film is encoded again, so it never mixes two encoders. With `auto`, a film keeps the encoder it was started with until it is stopped or changed. The renderer is not part of it. Keep one `ASHEN_RENDERER` for a film, or delete its `pieces` folder when you change it.

Where people are in a scene, the lens of a film [follows whoever speaks or acts](FILMS.md#who-stays-sharp). `"focus": false` on the film or a shot keeps everything sharp.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). A computer with no fonts uses the one Pillow carries, which has English letters only. Arabic, Hebrew and Indic titles need FriBidi: `sudo apt install libfribidi0`.

A clip that was trimmed without encoding it again, as a phone does, still holds the frames before its start. Films, panels, `agent watch` and `agent score` leave them out. Only joining such a clip with others by hand needs a clip that was encoded again, and says so.

### Solid letters

Use the JSON shape `text` or Python's `s.text` for letters that stand in the scene, catch light and cast shadows. Use `s.title` for a flat caption.

```sh
./run.sh agent preview examples/solid-letters.json --quality high --size 480x270
./run.sh shot examples/titles.py preview --quality film --size 480x270 --at 4
```

Edit `objects.type.text` in [Solid letters](examples/solid-letters.json). Capitals stand on the baseline facing −Y. The depth, bevel and spacing are fractions of capital height. [Titles](examples/titles.py) uses `letters=True` to animate each shaped cluster around its own center.

The launcher installs pinned HarfBuzz Python bindings and Shapely. Solid letters use outline fonts from the same folders as titles. Fonts and line widths can differ from the Mac. For mixed writing directions, install FriBidi (`sudo apt install libfribidi0` on Debian or Ubuntu). Each line takes its direction from the first strong character. Numbers keep their reading order and the objects returned by `s.text(..., letters=True)` stay in source order. Without FriBidi, use separate objects for different directions. Set `bevel` to zero to reduce triangle count or keep thin strokes sharp.

A damaged font file is passed over. A font whose letters ask for more points than any letter needs ends with a message.

## Quality

Shots and agent scenes take `--quality standard`, `film` or `high`. Film is the default.

The times are from before lamp shadows and metal that mirrors the scene, which add to them.

| Quality | What it adds | 1080p `halo` frame, 4 cores, no GPU |
| --- | --- | ---: |
| `standard` | One pass with the Mac's standard shading | 1.7 s |
| `film` | Four subframes for antialiasing and 180° shutter motion, bloom, local detail and exposure in linear light. This is the Mac's film look. | 5.7 s |
| `high` | Film plus screen-space lighting: ambient occlusion in corners and under objects, reflections of what is on screen, and light collected from the sky and nearby surfaces | 10.6 s |

```sh
./run.sh agent preview halo --quality high
./run.sh shot examples/observatory.py render --size full --quality high
./run.sh agent preview person --quality film --aperture 40 --focus 3
```

For a named subject such as `"focus": "hero"` or `"focus": "auto"`, leave out `--aperture` to let the scene adjust the lens as the subject moves. A Python shot can pass a point or a placed object to `s.camera(..., focus=...)` too. A distance in metres in a Python shot needs `--aperture` as well. Lens blur needs at least two subframes. Use `--aperture 0` for a pinhole, a positive diameter to fix the opening, or add `--focus` in metres to fix the distance too. For a changing lens the receipt's device values describe the last sample.

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here they can only use what is on screen: a reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces read a blurred copy of the image instead of averaging noisy rays, so frames stay clean with four subframes. A `SURFACE` hook works on the finished color, as on the Mac: a color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. High bends the picture behind glass using the measured depth of the mesh. Use closed shapes with outward normals. The material’s `thickness` controls absorption independently of that depth.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. High and Reflections use one depth and normal per pixel. Increase `--subframes` to smooth edges in those modes.

## Movies

Movies are H.264 MP4 (High profile, BT.709), HEVC with `--codec hevc` or ProRes 422 with `--codec prores`, written by FFmpeg. H.264 gets about 26 Mbit/s at 1080p30 and 52 at 1080p60, by the Mac's formula, and HEVC 60 % of that. The limit here is 80 Mbit/s and on the Mac 150, so 4K and 1080p120 movies get fewer bits than there.

Studio renders and films draw the next frame while FFmpeg encodes the last one. This is always on and changes no pixel. If the drawing or FFmpeg fails, or you press Ctrl-C, no part of the movie stays.

Before a movie gets its name, a second FFmpeg reads its packets: the number of frames, their times, the size and the codec have to be right, or there is an error and no movie. An FFmpeg that for five minutes neither takes a frame nor uses the processor is ended with an error. Both hold for Studio, Bridge and `./run.sh encode`. The time that drawing takes does not count.

MP4 is encoded on the CPU unless you choose otherwise. The codec decides the format, and this setting what encodes it:

| `ASHEN_ENCODER` | Effect |
| --- | --- |
| `libx264` | Default. On the CPU, with libx264 for H.264 and libx265 for HEVC |
| `auto` | On an NVIDIA card (NVENC) if a test encode of four frames works, otherwise on the CPU with the reason |
| `h264_nvenc` | On an NVIDIA card. Stops before the first frame if that does not work. A HEVC movie gets `hevc_nvenc` |
| `hevc_nvenc` | The same, and always HEVC, also for a movie that would have been H.264. Not every player opens HEVC |

```sh
ASHEN_ENCODER=auto ./run.sh agent render start --size draft --fps 24
./run.sh full --fps 60 --encoder auto
```

The Bridge movies `preview`, `crossing` and `full` and `./run.sh encode` also take `--encoder`, which wins over the variable. The chosen encoder is printed before the first frame, for example `Encoder h264_nvenc · FFmpeg 8.0.1-3ubuntu2`. The receipt records `encoder`, `encoder_requested` and `ffmpeg_version`: in `plan` for Studio, at the top level for Bridge. A dry run does not test the card, so its plan can say `auto`. ProRes and WebM have their own encoders.

The FFmpeg that Ashen installs has no NVENC. Install your distribution's FFmpeg as well and Ashen finds it. To find it, `auto` and the NVENC encoders start each `ffmpeg` on your `PATH` in turn until one works, so every folder there must be one you trust. `ASHEN_FFMPEG` limits Ashen to one program. NVENC was tested on one GeForce RTX 5060 under WSL2, not on native Linux. That card refused H.264 at 128 × 128 and 4320 × 7680, and accepted 160 × 90 and 3840 × 2160.

The test cannot tell whether the card will last. If it fails later in the movie, Ashen does not start again on the CPU: it stops, names the encoder and keeps no movie file. Render again with `ASHEN_ENCODER=libx264`. Bridge keeps its pictures unless you used `--no-pngs`, so `./run.sh encode takes/NAME --encoder libx264` is enough there.

FFmpeg 7 and 8 both write complete BT.709 colour tags. FFmpeg 8 ignores two of them when they are only given as output options, so Ashen sets them on the frames.

One clip of 120 frames at 1280 × 720 with the same target bit rate, before HEVC got a lower one, measured on 23 December 2026 with this fork's version of that day on an Intel Core i5-14400F with an RTX 5060 under WSL2, while the computer was busy:

| Encoder | Time | PSNR | SSIM |
| --- | ---: | ---: | ---: |
| `libx264` on four cores | 9.0 s | 50.7 dB | 0.996 |
| `h264_nvenc` | 3.4 s | 51.1 dB | 0.996 |
| `hevc_nvenc` | 3.3 s | 51.8 dB | 0.996 |

Higher PSNR and SSIM mean closer to the source. The NVENC files were 1 to 9 % larger, so call the quality equal. Drawing usually takes much longer than encoding.

### How much a movie flickers

```sh
./run.sh flicker takes/NAME/film.mp4
```

This measures how much the brightness of a finished movie jumps from frame to frame, and names the worst part of the picture and the worst second. `--limit`, `--band-limit`, `--second-limit` and `--square-limit` make it exit with 1 above a number, for tests. `./run.sh flicker --help` explains the numbers and what they cannot tell.

## Spoken lines

Dialogue lines can be spoken by [Piper](https://github.com/OHF-Voice/piper1-gpl) or [eSpeak NG](https://github.com/espeak-ng/espeak-ng). Speech is off until you choose an engine:

```sh
ASHEN_SPEECH=piper ./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24
```

Both are separate programs under the GPL, version 3 or later. Ashen starts them, but does not contain, import or download them or any voice. If something is missing, it stops before the first frame and prints the commands, sizes, sources and licences. Piper takes about 79 MB to download and 180 MB on disk, and each voice 63 MB. eSpeak NG is about 12 MB from your distribution. After that no internet is needed.

| `ASHEN_SPEECH` | English | Czech |
| --- | --- | --- |
| `off` (default) | Lines are refused | Lines are refused |
| `piper` | Piper, `en_US-joe-medium` | eSpeak NG, `espeak-cs` |
| `espeak` | eSpeak NG, `espeak-en` | eSpeak NG, `espeak-cs` |

On Linux a line can also have a `language` (`en` or `cs`, default `en`) and a `voice`. The Mac refuses these two fields.

```json
{"dialogue":[
  {"at":0.3,"duration":3,"text":"The morning fog lifts slowly from the quiet harbour."},
  {"at":4,"duration":3,"language":"cs","text":"Mlha se pomalu zvedá."}
]}
```

`cs_CZ-jirka-medium` is a Czech Piper voice that speaks only when a line names it. Its card and the maintainer of Piper call the recordings CC0, but no published statement by the speaker was found. Weak r and ř have been reported. Credit the Hi-Fi TTS dataset (NVIDIA, CC BY 4.0) when you publish with it.

Only the four voices named here can speak, and voice files must match a list of SHA-256 hashes. For each line that Piper speaks, Ashen checks a temporary copy of the voice, 63 MB, and Piper reads that copy. Voice cloning and voices of your own are not supported, so that nobody is imitated without their consent. The speech is computer generated: say so where your audience could take it for a person.

The receipt records the voices, their licences and hashes, and the version of the engine under `sound.speech`. A dry run checks the files and asks the engine for its version, but speaks nothing.

| Setting | Effect |
| --- | --- |
| `ASHEN_SPEECH_HOME` | Folder for the engine and voices. Default `~/.cache/ashen-engine/speech`, or under `XDG_CACHE_HOME` |
| `ASHEN_PIPER`, `ASHEN_ESPEAK` | Use this `piper-tts` or `espeak-ng` program |

Piper 1.9.2 was tested under WSL2, where the same line gave the same sound file twice. eSpeak NG was only tested with a stand-in program. How the voices sound has not been judged by ear.

## Render times

From embw_l0x's guide, measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

For one Windows GPU under WSL2 see the times of [Bridge](#bridge).

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg with libx264 and libx265, or [NVENC](#movies) when asked, instead of VideoToolbox. Files carry the same codec, profile, colour tags and keyframe interval.
- Metal, mirrors and clear glass show what is in the picture. Where a ray leaves the picture or passes behind something, they show the sky, or below the horizon the colour at the picture's lower edge. The Mac traces rays through the whole scene. Glass seen through glass is left out.
- Set sun power to zero or its colour to black to remove the disk and halo from the sky and reflections. They fade in as power times the brightest linear colour channel rises from zero to one. Above one, the disk keeps its usual brightness while direct light grows stronger.
- Lamp shadows come from shadow maps instead of rays. A spotlight takes one map and any other lamp six, and 48 fit at a time. When a scene needs more, the lamps take turns of four subframes, so use `--subframes 24` or more for many bulbs. With the built-in shader, above-average lights can use spare maps to stay on every turn. Changing the active set during an exposure can still affect lights that take turns. The weakest lamps that get no turn cast no shadow. Spread a spotlight up to 120 degrees to keep it at one map.
- High stands in for cinema with screen-space passes, so mirrors, glass and lit rooms look different from the Mac's traced rays.
- `./run.sh agent film` and `watch` work as on the Mac. The [NVIDIA backend](gpu/README.md) draws single shots only.
- Nothing here finds people, things or eyes in a whole picture by itself. Draw round them for a [place](#figures-and-places-from-pictures).
- A figure from [pictures of several sides](PICTURES.md#a-person-from-several-pictures), and shaping a face or figure after a photograph by itself, need a Mac.
- [Sculptures](#cloth-sculptures-and-hair) are coarser, and long hair and fur have fewer and wider strands.
- Dialogue uses [Piper or eSpeak NG](#spoken-lines) instead of the macOS voice, and is off by default.
- Movies have 8 bits per channel, also in HEVC and ProRes.
- Swarms become ordinary triangles, up to 8 million in a scene. Sculptures and models count too.
- The MCP server has one tool more, `ashen_describe`, beside the 17 in [STUDIO.md](STUDIO.md#all-17-tools). It identifies itself as `ashen-opengl`. Check the device and sample counts with `./run.sh agent capabilities`. Studio renders SDR at native resolution with the standard, film and high presets and `--geometry auto` or `--geometry original`. Ray-traced lighting, the cinema and master presets, HDR and MetalFX are Metal only; high is the closest Linux setting.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md).

## If you used an earlier version of this fork

Since 25 December 2026 this fork stands on embw_l0x's version, now at `966a42e1`. Where embw_l0x or nirzaf had solved the same thing, their solution took the place of ours. Default pictures are now the same as in that version, so they differ a little from those of the older fork.

| Before | Now |
| --- | --- |
| `--subject auto`, or `"subject"` in a camera | `"focus": "auto"` in the camera, or a name such as `"hero"` or `"hero.left_hand"`. There is no option for one command |
| `"look": {"subject": "auto"}` in a film | On by itself where there are people. `"focus"` on the film or a shot changes it, and `false` turns it off |
| `"subject": "everything"` | Leave `focus` out, or write `"focus": false` in a film |
| `plan.lens` | Gone. `./run.sh agent inspect SCENE` gives `focus_m` |
| `examples/two-voices.json` | Gone. Try `./run.sh agent describe camera focus` |
| `next` beside an error | `do` |
| Flat pictures in a film from a folder, with `amount` and `way` for the camera, `fit` and `background` | Every picture becomes a [place](PICTURES.md#a-whole-picture-as-a-place). The camera takes `move`, `look`, `strength` and `close` |
| `"pictures": {"cover.png": false}` in a film | Take the shot out with `--set '{"shots": {"cover": null}}'` |
| `"sound": {"harmony": "cuts"}` | Gone. Use `"sound": {"soundtrack": "auto"}` |
| `s.text`, the shape `text` | The same names, now drawn by nirzaf's code. See [solid letters](#solid-letters) |
| Models from files | The same commands, now drawn by nirzaf's code. Files in glTF format are read again once |
| Corrections to the CUDA renderer: water, pixel edges, painted figures, a stop at `lamps` | The same, and it also stops at pictures, places and models from files. [How far it is from OpenGL](gpu/README.md#how-it-differs-from-the-opengl-picture) |

From versions before 24 December 2026:

| Before | Now |
| --- | --- |
| `--figures shaded`, `--area-light disk` or `soft`, `--glass tint` or `refract`, `--smoke blend` | Always on, no option |
| `--codec hevc10`, `--codec hdr` | Gone |
| `--encoder` for `agent render` and `shot` | `ASHEN_ENCODER` |
| NVENC by default | libx264 by default. Set `ASHEN_ENCODER=auto` for the card |
| `--quality standard` by default | `film` by default, with four draws a frame |

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA and has done most of the work on the Linux renderer since. embw_l0x made Studio and the Mac version, and brought the Mac's light, films and titles to Linux. [qxp1X](https://github.com/qxp1X) made the additions of this fork. [LINUX-PORT.md](https://github.com/qxp1X/ashen-engine/blob/main/LINUX-PORT.md#who-made-what) says it in detail. Report problems with this fork in [its issues](https://github.com/qxp1X/ashen-engine/issues), not to them.
