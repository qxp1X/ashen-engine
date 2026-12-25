# Running Ashen on Linux

Modified 2026-12-24 and 2026-12-25 by qxp1X, unofficial Linux work: the guide to what this fork adds and what works differently here.

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present, and so is the Windows GPU under WSL2. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

New on 25 December 2026:

| You want to | Start with |
| --- | --- |
| [Bring in a 3D model](#3d-models-from-files) with its pictures, bones and clips | `./run.sh agent bring robot.glb` |
| [Turn a picture into a figure or a place](#figures-and-places-from-pictures) | `./run.sh agent bring PICTURE` |
| [Sculpt something, or hang up cloth](#cloth-sculptures-and-hair) | `./run.sh agent sculpt smaug --start dragon` |
| [Stand letters in a scene](#letters-in-the-scene) | `./run.sh shot examples/titles.py --at 4` |
| [Make a film from a folder of pictures](#a-film-from-a-folder-of-pictures) | `./run.sh agent film FOLDER` |
| [Keep whoever speaks in focus](#focus-that-follows-who-speaks) | `./run.sh agent render SCENE.json --subject auto` |
| [Ask how to do something](#ask-in-plain-words) | `./run.sh agent describe "how do I ..."` |
| [Encode a Bridge flight while it is drawn](#bridge), without PNGs | `./run.sh full --fps 60 --no-pngs` |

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

embwl0x also offers the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/download/studio-places-1.1/Ashen-Linux-Engine.tar.gz) as a 4 MB download. It draws the same pictures, but has neither Bridge nor [what this fork adds](https://github.com/qxp1X/ashen-engine/blob/main/LINUX-PORT.md#what-this-fork-adds).

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks on the device that Ashen would draw with. `ASHEN_RENDERER=software ./run.sh test` is the reference run.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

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

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser, unless you set `ASHEN_RENDERER=software`. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Bridge

Bridge needs the full repository. Every mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing`, `full`, `full --fps 60`, `still` and `preview`, with `--edit Lower.json`, `--format mp4|webm|both|png`, `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME`.

Linux runs the original Reach passes and GLSL shaders from `Ashen Bridge/` through the original Core renderer, unchanged, so a Linux take shows the original OpenGL look rather than the Mac's Metal re-implementation. [linux/bridge.py](linux/bridge.py) adds the Mac fork's 60 fps frame plan, the four scene settings, the release checks, the resource audit and the receipt. Full-size modes draw 1920 × 1080 with eight jittered passes per frame. The original release refuses software rasterisers because its takes were matched to one GPU. The Linux launcher allows llvmpipe and records it in the receipt (`software_rasteriser`). Pass `--require-gpu` or set `ASHEN_RENDERER=gpu` to stop instead.

PNGs are compressed on up to four threads while the next frame is drawn, as on the Mac. By default one processor stays free for drawing if there is more than one. The files are the same bytes as with a single thread. `--png-writers N` sets the number, from 1 to 16. At most N + 3 finished 1080p frames of 6.2 MB wait in memory. If a file cannot be written, for example because the disk is full, the launcher names it, exits with an error and writes no receipt. In the receipt `save_s` is the time a frame took in its thread, so the sum can exceed the length of the render.

On one PC under WSL2 (Core i5-14400F, RTX 5060), limited to 3 logical CPUs, two PNG threads cut a 1080p frame from 0.68 s to 0.33 s. This is the median of three runs of 40 frames spread over the flight on 24 December 2026, without movie export. With 1 logical CPU and one PNG thread it was 0.64 s instead of 0.68 s. The default of four threads on a computer with more processors has not been timed.

`--png-level N` compresses the PNGs less (1, faster and larger) or more (9, slower and smaller). The pixels are the same at every level. Without it the files are byte for byte those of the original renderer.

On the same PC, `--png-level 1` saved a 1080p frame in 0.12 s instead of 0.53 s, and the files were 11 % larger. We timed ten frames of the flight on 1 logical CPU, saved to memory instead of a disk.

`--no-pngs` sends the frames of `preview`, `crossing` and `full` straight to FFmpeg while the next one is drawn, and writes no PNGs. The encoder, its settings and the pixels it gets are the same as without the option:

```sh
./run.sh full --fps 60 --no-pngs
```

The take then holds the MP4, `settings.json` and `receipt.json`. Without PNGs it cannot be compared or encoded again, and `./run.sh compare` and `./run.sh encode` say so. The option works with every `--encoder`, but only with `--format mp4`, and not together with `--png-writers` or `--png-level`. At most five finished 1080p frames of 6.2 MB wait in memory. The receipt says `"pngs": false` and has the SHA-256 of the pixels of each frame (`rgb_sha256`).

If FFmpeg fails, the disk is full or you press Ctrl-C, no part of the movie and no receipt stays, and the flight has to be drawn again. With PNGs, a failed movie can be encoded again from the pictures. An FFmpeg that for five minutes neither takes a frame nor uses the processor is ended with an error.

The whole command `full --fps 60` (480 frames, libx264) on the same PC, until the MP4 was ready:

| Logical CPUs | Default | `--png-level 1` | `--no-pngs` |
|---|---:|---:|---:|
| 1 | 392.7 s | 219.4 s | 103.0 s |
| 3 | 190.9 s | 122.3 s | 76.3 s |

This is one run of each on 25 December 2026, with nothing else heavy on the computer. The pixels of all 480 frames were the same in all six. On 1 CPU the three MP4 files were the same byte for byte. The `elapsed_s` of a receipt ends before the movie is encoded if PNGs are written, and after it with `--no-pngs`, so do not compare those two numbers.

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

## Ask in plain words

```sh
./run.sh agent describe "how do I blur the background"
./run.sh agent describe s.add
./run.sh agent describe s
```

A question gets up to five answers, the best first: a command, a field of a scene or film, a call for a Python shot, a chapter of a guide or an example. Each has a sentence or two, a line to copy where there is one, and where to read more. Everyday words, plurals and small typing mistakes are fine. In a terminal the answer is plain text, and a program that reads the output gets JSON. An MCP client asks with `ashen_describe` and `{"question": "..."}`.

The answers are read from this copy when you ask: the actions, the scene schema, the calls on `s`, the guides and the examples. Nothing is sent anywhere or written, and no graphics device is opened. If something needs a Mac, the answer says so. If nothing fits, it says that too and names the lists. It understands English only.

`describe s.add` shows one call for a Python shot with every setting, its usual value and an example. `describe s` is one page with all calls, the shader hooks and a small shot that draws. Exact requests such as `describe render fps` answer as before.

Errors keep `error`, `path`, `message` and `line`. Where Ashen is fairly sure what to do, `next` says it, and `where` names the line of your own shot:

```text
"message": "'Stage' object has no attribute 'lampp'", "line": 2,
"where": "/home/me/shot.py, line 2: s.lampp((0, 0, 1))",
"next": "Did you mean s.lamp(pos, color='#ffd2a0', ...)? For example s.lamp((1, -1, 2), \"#ffd2a0\", 20, show=True). ..."
```

## Films and titles

```sh
./run.sh agent film lightkeeper
./run.sh agent watch movie.mp4
```

[Films](FILMS.md) are made as on the Mac: the same list of shots, answers, sheet and `--stop`. Linux also makes [films from pictures](#a-film-from-a-folder-of-pictures). A finished film draws 24 subframes a frame, which takes long without a GPU. Put `"look": {"subframes": 8}` in `film.json` for about a third of the time.

Finished pieces are kept, and `ASHEN_ENCODER` is part of what a piece is made from: after a change the film is encoded again, so it never mixes two encoders. With `auto`, a film keeps the encoder it was started with until the film is stopped or changed, even if the card is busy when you ask how far it is. The renderer is not part of it. Keep one `ASHEN_RENDERER` for a film, or delete its `pieces` folder when you change it.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). A computer with no fonts uses the one Pillow carries, which has English letters only. Arabic, Hebrew and Indic titles need FriBidi: `sudo apt install libfribidi0`.

### Letters in the scene

`s.text` in a Python shot and the shape `text` in a JSON scene work as in [STUDIO.md](STUDIO.md#letters-and-pictures): `font`, `size`, `depth`, `bevel`, `align`, `spacing`, `line`, and `letters=True` for a word in motion letter by letter.

```sh
./run.sh shot examples/titles.py render --quality film
./run.sh agent describe object text
```

Fonts are found by name as for titles, and a line is exactly as long as the same title. The outlines come from the font file: TrueType, OpenType with CFF, collections (`.ttc`) and the named styles of variable TrueType fonts. A variable font with CFF2 outlines and a font that holds only pictures of its letters cannot be cut, and the message names a font that can. A letter the font lacks is taken from another font.

Letters are kept while the program runs. With a bevel wider than the strokes of the font they take longer to cut, and close up small nicks can show along the ridge. Letters that touch are joined, up to 10,000 corners together, and one text has at most 2,000,000 triangles. A JSON scene has room for 750,000.

`spacing` in Arabic and Hebrew keeps the letters joined and in order here. Titles draw such letters one by one, so leave `spacing` out there.

### A film from a folder of pictures

```sh
./run.sh agent film ~/Pictures/trip
```

Every picture becomes a shot, in the order of the file names, with 2 before 10. A camera moves calmly over each one, most shots meet in a plain cut and some in a short blend, and the engine plays chords that change where a shot begins. These are flat pictures: nothing in them moves by itself. No graphics card is needed.

The result is an ordinary [film](FILMS.md) in `takes/films`, named after the folder, so `look`, `next`, `--near`, `--final` and `--stop` work as always. The folder is only read. It needs the command line. MCP cannot open it.

- **What goes in:** up to 200 PNG, JPEG and WebP files that lie directly in the folder. Hidden files, links and folders below are not used. A picture may have up to 100 million pixels, which is checked before it is decoded. The rotation a camera noted and the colour profile are taken into account. An animation gives its first picture.
- **What stays out:** names like *overview* or *thumbnail*, small copies of another picture, pictures under 64 pixels, and a few without a number when the others have one. The answer lists each with the reason in `pictures.left_out`. `--set '{"pictures": {"cover.png": true}}'` takes one in, `false` leaves one out.
- **A damaged file** stops the film with its name and the line that leaves it out.
- **Other shapes:** a picture fills the frame if at least 70% of it is seen that way. Otherwise it is shown whole on a plain dark background. A folder with mostly upright pictures becomes an upright film.
- **Run it again** and the same film goes on. New pictures are put in at their place by name, changed ones are drawn again, renamed ones keep their settings, and missing ones leave the film. The answer says so. Your corrections stay, and a shot you removed stays away.

Correct one shot by its name. The answer has a ready example in `change`.

```sh
./run.sh agent film trip --set '{"shots": {"3 harbor": {"seconds": 6, "camera": {"move": "into", "look": [0.3, 0.4]}}}}'
./run.sh agent film trip --set '{"shots": {"5 car park": null}}'
```

That works in every film, also over MCP: braces with the names of shots change only those, and `null` removes one. Square brackets still replace the whole list.

A picture can be a shot of any film. Name it as the `scene`:

| Field | |
| --- | --- |
| `camera.move` | `push` (default) comes closer, `pull` goes back, `drift` slides sideways, `rise` slides up, `into` goes far in, `still` holds |
| `camera.look` | What it looks at: `[x, y]` from 0 to 1 from the top left of the picture, or a place such as `top left`. It stays in view for the whole shot |
| `camera.amount` | For `push`, `pull` and `into` how much closer, 0.2 is a fifth. For `drift` and `rise` how far, as a share of the view |
| `camera.way` | `left` or `right` for a drift, `up` or `down` for a rise |
| `fit` | `fill` or `whole`. Without it the engine chooses as above. A shot with `look` or `into` fills the frame |
| `background` | Colour around a whole picture and behind a see-through one, default `#24272d` |

`seconds` (default 5), `fade`, `titles` and `cues` work as for any shot. `"sound": {"harmony": "cuts"}` gives any film the music whose chords follow the shots. `look`, `patch` and `from` do not apply to pictures.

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

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here they can only use what is on screen: a reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces read a blurred copy of the image instead of averaging noisy rays, so frames stay clean with four subframes. A `SURFACE` hook works on the finished color, as on the Mac: a color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. Glass in high shows the picture behind it, bent and tinted.

A lens draws eight subframes, also when only `--aperture` asks for it. One that [follows a subject](#focus-that-follows-who-speaks) draws as many as its soft edges need, from 8 to 48. If strongly blurred edges show copies of themselves, add `--subframes 16` or 32. A scene with a focus distance or a focus track, such as `reverse`, opens a 6 mm lens in every quality, as on the Mac. Its `standard` pictures therefore take eight draws. `--aperture 0` closes the lens and draws once.

### Focus that follows who speaks

Give a camera a `subject` and the lens finds its distance and its opening by itself. Without one nothing changes.

```sh
./run.sh agent preview examples/two-voices.json --at 3.6
./run.sh agent render SCENE.json --subject auto
./run.sh agent preview SCENE.json --subject hero.left_hand
```

| `subject` | What is sharp |
| --- | --- |
| `auto` | Whoever speaks. In silence, whoever walks, reaches or turns. Otherwise the person the camera favours: near the middle and facing it |
| `hero`, `hero.left_hand` | This object or part for the whole shot. A person has `head`, `chest`, `left_hand` and `right_hand`. A model has its bones |
| `everything` | All depths |

Set it in `camera` or in one of the `views` of a scene, or with `--subject` for one command. For a whole film write `"look": {"subject": "auto"}` in `film.json`. The `look` of a shot wins over the film. A scene with a focus or subject of its own gives way to its shot, but not to the film. A film takes a subject for JSON scenes only.

Speech is read from the mouth: `person.speech`, or keys of `mouth`. The lines of a sound mix name no speaker, so they count for nothing here. The lens takes about half a second from one face to the next and is there with the first words. A breath does not move it, nor does a word between the lines of somebody else. Only people whose head is in the picture count, and with nobody there everything is sharp. Whether something stands in front of a head is not checked. The whole shot is worked out before its first frame, so a cut starts sharp and a preview shows the same focus as the movie at that second.

The opening follows from how much the picture shows at the subject, so the background is about equally soft in a close-up and in a wide shot. In a tight close-up it stays a little sharper, because the face has to be sharp from the nose to the ears. `--aperture` and `--focus` win over all of this, and `--aperture 0` closes the lens.

Soft edges need more draws than usual: 16 for `two-voices` at 960×540. `plan.lens` of a dry run and of the receipt says how many and how much longer that takes. A number given with `--subframes` is kept. `plan.lens` also lists on whom the lens rests and from when. `inspect` gives `focus_m`, and `framing.NAME.focus` for the subject in use with its share during a move.

Focus keys (`camera.focus` in `tracks`) win over `auto`, and `plan.lens.note` says so. A distance and a subject in the same camera: the distance wins. A name on the command line wins over both. The Mac and Warp cannot do this and stop with a message.

## 3D models from files

```sh
./run.sh agent bring robot.glb
```

`bring` reads `.glb`, `.gltf`, `.fbx`, `.obj`, `.stl` and `.ply` files on Linux as on the Mac: a sheet from four sides and in each clip, a scene to film, `shape: model` in JSON, `s.model` in Python and `ashen_bring` over MCP. [MODELS.md](MODELS.md) is the guide. OpenGL draws the pictures for colour, normals, roughness, metal, occlusion, glow and opacity. Bones, face shapes and clips are worked out on the processor, so shadows, motion blur, water and `--quality high` all see the bent mesh.

- A scene can hold 8 million triangles, counting every copy, and so can one model.
- Mirrored surroundings come from what is on the screen, not from traced rays as on the Mac.
- A picture may have up to 8192 × 8192 pixels in all. Larger JPEGs are opened smaller. Larger pictures of other kinds are left out with a note.
- Reading one file may take a twelfth of the computer's memory, at least 0.75 GB and at most 1.5 GB. A file that needs more is refused with a message. The pictures of a model that is open may then take up to an eighth, at most 1.6 GB. Past that the largest are halved.

## Cloth, sculptures and hair

`./run.sh agent sculpt`, the shape `sculpture`, `s.sculpt`, cloth from `studio.cloth` and hair work here as in [Sculpting](SCULPTING.md):

```sh
./run.sh agent sculpt smaug --start dragon
./run.sh shot examples/standard.py preview --at 2.2
```

The first of them builds a small library from the two C++ files the Mac uses, in a few seconds. That needs a C++ compiler, `clang++` or `g++`: `sudo apt install g++` on Debian or Ubuntu. `CXX` names another one. Nothing is downloaded. Apart from [places from pictures](#figures-and-places-from-pictures), nothing else asks for a compiler on x86_64. The library stays in `.build/native`, in a folder only you can write to, or in `~/.cache/ashen-engine` where `.build` cannot be one. When the sources, the settings or the compiler change, a new one is built.

Sculpting uses every processor. `ASHEN_THREADS=2` sets another number, and the result is the same. Finished parts stay in `.build/clay`, up to 600 MB for all sculptures together. The oldest go first. The dragon takes 112 MB with its bones, the traveler 264 MB.

The first time a large sculpture is made can take a minute or more. After that it is read back.

Sculptures are coarser here than on the Mac, because OpenGL takes every triangle by itself: the dragon has 2.2 million triangles, the traveler 4.4 million. Of long hair and fur every third strand is drawn, three times as wide. Skin, lips, eyes and cloth are shaded like those of a built-in character, without the light that travels under the skin on the Mac. Soft shadows can show a fine pattern at their edges.

A sculpture from somebody else is checked before it is built. Numbers that are none, sizes and counts out of range, and names of parts that are more than small letters, numbers, `-` and `_` end in a message. One step may take up to 4 GB, never more than 60% of the free memory, and 15 minutes.

## Figures and places from pictures

```sh
./run.sh agent bring fox                         # the figure that ships with Ashen
./run.sh agent bring citadel                     # the place that ships with Ashen
./run.sh agent bring drawing.png --kind person
./run.sh agent bring street.jpg --kind place
```

One figure on a plain backdrop becomes a figure that walks and waves, and a whole scene becomes a place a camera flies through. [PICTURES.md](PICTURES.md) is the guide, and the steps and answers are the same. The joints of a figure are proposed here too. These things differ:

- **Nothing here finds people, things or eyes in a whole scene by itself.** On a Mac Apple's Vision does that. Draw round each thing that stands in front, as the answer asks, and send the two corners of each eye that should blink.
- **What was hidden** behind a thing is painted in by the Mac's own code, which is built here once with the same C++ compiler as [sculptures](#cloth-sculptures-and-hair). Without a compiler it is filled with soft colours, and the answer says so. Such a place is painted again once there is one.
- **Sizes:** a picture may have up to 67 million pixels. Larger JPEGs are opened smaller, others are refused with a message. A place keeps 2,000 pixels along the longer side, on a Mac 3,000. Making the fox or the largest place takes up to 3 GB of memory.
- **Without a graphics card** the sheet of a figure is drawn smaller and coarser.
- **Over MCP** `ashen_bring` opens only PNG, JPEG and WebP pictures. Scenes sent over MCP cannot name a picture by its path.

## Movies

Movies are H.264 MP4 (High profile, BT.709), HEVC with `--codec hevc` or ProRes 422 with `--codec prores`, written by FFmpeg. H.264 gets about 26 Mbit/s at 1080p30 and 52 at 1080p60, by the Mac's formula, and HEVC 60 % of that. The limit here is 80 Mbit/s and on the Mac 150, so 4K and 1080p120 movies get fewer bits than there.

Studio renders and films prepare the next frame while the graphics card draws and FFmpeg encodes. This is always on and changes no pixel. If the drawing or FFmpeg fails, or you press Ctrl-C, no part of the movie stays.

MP4 is encoded on the CPU unless you choose otherwise. The codec decides the format, and this setting what encodes it:

| `ASHEN_ENCODER` | Effect |
| --- | --- |
| `libx264` | Default. On the CPU, with libx264 for H.264 and libx265 for HEVC |
| `auto` | On an NVIDIA card (NVENC) if a test encode of four frames works, otherwise on the CPU with the reason |
| `h264_nvenc` | On an NVIDIA card. Stops before the first frame if that does not work. A HEVC movie gets `hevc_nvenc` |
| `hevc_nvenc` | The same, and always HEVC, also for a movie that would have been H.264. Not every player opens HEVC |

**Until 24 December 2026 this fork used `auto` by default.** Set `ASHEN_ENCODER=auto` to keep encoding on the card.

```sh
ASHEN_ENCODER=auto ./run.sh agent render start --size draft --fps 24
./run.sh full --fps 60 --encoder auto
```

The Bridge movies `preview`, `crossing` and `full` and `./run.sh encode` also take `--encoder`, which wins over the variable. The chosen encoder is printed before the first frame, for example `Encoder h264_nvenc · FFmpeg 8.0.1-3ubuntu2`. The receipt records `encoder`, `encoder_requested` and `ffmpeg_version`: in `plan` for Studio, at the top level for Bridge. A dry run does not test the card, so its plan can say `auto`. ProRes and WebM have their own encoders.

The FFmpeg that Ashen installs has no NVENC. Install your distribution's FFmpeg as well and Ashen finds it. To find it, `auto` and the NVENC encoders start each `ffmpeg` on your `PATH` in turn until one works, so every folder there must be one you trust. `ASHEN_FFMPEG` limits Ashen to one program. NVENC was tested on one GeForce RTX 5060 under WSL2, not on native Linux. That card refused H.264 at 128 × 128 and 4320 × 7680, and accepted 160 × 90 and 3840 × 2160.

The test cannot tell whether the card will last. If it fails later in the movie, Ashen does not start again on the CPU: it stops, names the encoder and keeps no movie file. Render again with `ASHEN_ENCODER=libx264`. Bridge keeps its pictures unless you used `--no-pngs`, so `./run.sh encode takes/NAME --encoder libx264` is enough there.

FFmpeg 7 and 8 both write complete BT.709 colour tags. FFmpeg 8 ignores two of them when they are only given as output options, so Ashen sets them on the frames.

One clip of 120 frames at 1280 × 720 with the same target bit rate, before HEVC got a lower one, measured on 23 December 2026 on an Intel Core i5-14400F with an RTX 5060 under WSL2, while the computer was busy:

| Encoder | Time | PSNR | SSIM |
| --- | ---: | ---: | ---: |
| `libx264` on four cores | 9.0 s | 50.7 dB | 0.996 |
| `h264_nvenc` | 3.4 s | 51.1 dB | 0.996 |
| `hevc_nvenc` | 3.3 s | 51.8 dB | 0.996 |

Higher PSNR and SSIM mean closer to the source. The NVENC files were 1 to 9 % larger, so call the quality equal. Drawing usually takes much longer than encoding.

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

Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

On one RTX 5060 through WSL2, limited to 3 logical CPUs of an Intel Core i5-14400F, with two PNG threads and no other heavy work, on 24 December 2026:

| Render | Runs | Time |
| --- | ---: | ---: |
| `./run.sh full --fps 60`, rendering 480 frames | 3 | 161 s (160 to 164), of which drawing 70 s |
| the same, encoding the movie with libx264 | 3 | 35 s |
| the same, encoding with `--encoder h264_nvenc` | 1 | 28 s |
| `./run.sh photo`, the whole command, while other programs kept about 2.5 of 16 logical processors busy | 1 | 8.0 s |

For the Mac fork, [ashenengine.com/mac](https://ashenengine.com/mac/) gives 55.55 seconds for rendering and 15.56 for encoding, measured by embwl0x in one run on an M5 Max, with the Mac's own video encoder. Ours are the middle values of three runs, with libx264 on the processor. So our rendering took 2.9 times as long and our encoding 2.3 times. The Mac saves PNGs on up to four threads and has a renderer of its own, so the numbers do not compare the two computers.

Studio movies of 60 frames at 1080p and 30 fps in quality `film` on the same PC, on 25 December 2026 with nothing else heavy on the computer. Before is commit 7f34628, which did not yet prepare a frame while the last one was drawn and encoded. Each number is the median of three runs, for the movie without starting Python:

| `render` of | 3 logical CPUs, `h264_nvenc`, before and after | 1 logical CPU, `libx264`, before and after |
| --- | ---: | ---: |
| `start` | 3.96 s, 3.33 s | 7.23 s, 6.95 s |
| `person` | 14.47 s, 9.54 s | 17.62 s, 12.20 s |
| `halo` | 12.17 s, 11.63 s | 16.95 s, 16.23 s |

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg instead of VideoToolbox, with libx264 and libx265 unless you choose [NVENC](#movies). Files carry the same codec, profile, colour tags and keyframe interval.
- Metal, mirrors and clear glass show what is in the picture. Where a ray leaves the picture or passes behind something, they show the sky, or below the horizon the colour at the picture's lower edge. The Mac traces rays through the whole scene. Glass seen through glass is left out.
- Lamp shadows come from shadow maps instead of rays. A spotlight takes one map and any other lamp six, and 48 fit at a time. When a scene needs more, the lamps take turns of four subframes, so use `--subframes 24` or more for many bulbs. The weakest lamps that get no turn cast no shadow. Spread a spotlight up to 120 degrees to keep it at one map.
- High stands in for cinema with screen-space passes, so mirrors, glass and lit rooms look different from the Mac's traced rays.
- Letters that stand in the scene are cut by code of their own. The Mac's fonts are not here, so `s.text` with Futura or the default Helvetica Neue uses a plain font such as Liberation Sans, as titles do.
- `./run.sh agent film` and `watch` work as on the Mac. The [NVIDIA backend](gpu/README.md) draws single shots only.
- Finding people, things and eyes in a whole scene by itself needs a Mac, because Apple's Vision does it. Use outlines of your own for a [place](#figures-and-places-from-pictures).
- [Sculptures](#cloth-sculptures-and-hair) are coarser, and long hair and fur have fewer and wider strands.
- Dialogue uses [Piper or eSpeak NG](#spoken-lines) instead of the macOS voice, and is off by default.
- Swarms become ordinary triangles, up to 8 million in a scene. Sculptures and models count too.
- The MCP server identifies itself as `ashen-opengl`. Check the device and sample counts with `./run.sh agent capabilities`. Studio renders SDR at native resolution with the standard, film and high presets and `--geometry auto` or `--geometry original`. Ray-traced lighting, the cinema and master presets, HDR and MetalFX are Metal only; high is the closest Linux setting.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md).

## If you used an earlier version of this fork

Since 24 December 2026 the picture comes from embwl0x's Linux renderer. It draws most of what used to be options here.

| Before | Now |
| --- | --- |
| `--figures shaded`, `--area-light disk`, `--glass tint`, `--smoke blend` | Always on, no option. Smoke is grainy with few draws. `--subframes 32` smooths much of the grain |
| `--glass refract` | Always on. Clear glass bends what the picture shows behind it, except other glass |
| `--area-light soft` | Always on. The area light and lamps cast shadows of their own |
| `--codec hevc10`, `--codec hdr` | Gone. Movies have 8 bits per channel, also inside ProRes and HEVC |
| `--encoder` for `agent render` and `shot` | `ASHEN_ENCODER` |
| NVENC by default | libx264 by default, see [Movies](#movies) |
| `--quality standard` by default | `film` by default, with four draws a frame. Name `--quality standard` for a quick picture |
| `--quality film` without glow | Glow and local detail are on. `--bloom 0 --detail 0` turns them off |
| `lamps` and `MATERIAL` stopped with a message | They draw |

Only the [Warp renderer](gpu/README.md) still stops at `lamps` and shader hooks.

## Who made it

[LINUX-PORT.md](https://github.com/qxp1X/ashen-engine/blob/main/LINUX-PORT.md#who-made-what) says who made what.
