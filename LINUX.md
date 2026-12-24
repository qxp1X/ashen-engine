# Running Ashen on Linux

Modified 2026-12-24 by qxp1X, unofficial Linux work: the guide to what this fork adds and what works differently here.

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present, and so is the Windows GPU under WSL2. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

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

On the same PC, `--png-level 1` saved a 1080p frame in 0.12 s instead of 0.53 s, and the files were 11 % larger. We timed ten frames of the flight on 1 logical CPU, saved to memory instead of a disk. A whole flight with this option has not been timed.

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

## Films and titles

```sh
./run.sh agent film lightkeeper
./run.sh agent watch movie.mp4
```

[Films](FILMS.md) are made as on the Mac: the same list of shots, answers, sheet and `--stop`. A finished film draws 24 subframes a frame, which takes long without a GPU. Put `"look": {"subframes": 8}` in `film.json` for about a third of the time.

Finished pieces are kept, and `ASHEN_ENCODER` is part of what a piece is made from: after a change the film is encoded again, so it never mixes two encoders. With `auto`, a film keeps the encoder it was started with until the film is stopped or changed, even if the card is busy when you ask how far it is. The renderer is not part of it. Keep one `ASHEN_RENDERER` for a film, or delete its `pieces` folder when you change it.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). A computer with no fonts uses the one Pillow carries, which has English letters only. Arabic, Hebrew and Indic titles need FriBidi: `sudo apt install libfribidi0`.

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

A lens draws eight subframes, also when only `--aperture` asks for it. If strongly blurred edges show copies of themselves, add `--subframes 16` or 32. A scene with a focus distance or a focus track, such as `reverse`, opens a 6 mm lens in every quality, as on the Mac. Its `standard` pictures therefore take eight draws. `--aperture 0` closes the lens and draws once.

## Movies

Movies are H.264 MP4 (High profile, BT.709), HEVC with `--codec hevc` or ProRes 422 with `--codec prores`, written by FFmpeg. H.264 gets about 26 Mbit/s at 1080p30 and 52 at 1080p60, by the Mac's formula, and HEVC 60 % of that. The limit here is 80 Mbit/s and on the Mac 150, so 4K and 1080p120 movies get fewer bits than there.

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

The test cannot tell whether the card will last. If it fails later in the movie, Ashen does not start again on the CPU: it stops, names the encoder and keeps no movie file. Render again with `ASHEN_ENCODER=libx264`. Bridge keeps its pictures, so `./run.sh encode takes/NAME --encoder libx264` is enough there.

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

Shots and agent scenes have not been timed on a card since they gained lamp shadows and metal that mirrors the scene.

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg instead of VideoToolbox, with libx264 and libx265 unless you choose [NVENC](#movies). Files carry the same codec, profile, colour tags and keyframe interval.
- Metal, mirrors and clear glass show what is in the picture. Where a ray leaves the picture or passes behind something, they show the sky, or below the horizon the colour at the picture's lower edge. The Mac traces rays through the whole scene. Glass seen through glass is left out.
- Lamp shadows come from shadow maps instead of rays. A spotlight takes one map and any other lamp six, and 48 fit at a time. When a scene needs more, the lamps take turns of four subframes, so use `--subframes 24` or more for many bulbs. The weakest lamps that get no turn cast no shadow. Spread a spotlight up to 120 degrees to keep it at one map.
- High stands in for cinema with screen-space passes, so mirrors, glass and lit rooms look different from the Mac's traced rays.
- Letters that stand in the scene, `s.text` and the shape `text`, need the Mac. Use `s.title`, or a picture of the words with `s.picture`.
- `./run.sh agent film` and `watch` work as on the Mac. The [NVIDIA backend](gpu/README.md) draws single shots only.
- [Bringing in a picture](PICTURES.md), as a figure or a place, or a [3D model](MODELS.md) and [sculpting](SCULPTING.md) need the Mac. A figure that was brought in from a picture also bends, moves and draws here.
- [Studio Places](https://github.com/qxp1X/ashen-engine/blob/main/LINUX-PORT.md#what-does-not-work-on-linux) stops with a message, also for the bundled `citadel`.
- Without a graphics card, panels with a picture, `s.picture` and the shape `picture`, may stay plain. We saw this with llvmpipe from Mesa 26.0.8. Other versions of Mesa were not tried. On an RTX 5060 the picture is there.
- Dialogue uses [Piper or eSpeak NG](#spoken-lines) instead of the macOS voice, and is off by default.
- Swarms become ordinary triangles, up to 8 million in a scene. Cloth from `studio.cloth` needs the Mac, so [Standard](examples/standard.py) stops with a message here.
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

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)). [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)) and got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)). To help, read the [contributing guide](CONTRIBUTING.md).
