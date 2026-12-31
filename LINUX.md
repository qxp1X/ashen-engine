# Running Ashen on Linux

Modified 2026-12-28 by qxp1X, unofficial Linux work: guide to what this fork adds.

Ashen draws through OpenGL and EGL without a display. With no usable GPU driver, Mesa llvmpipe can draw on the CPU. Under WSL2 the Windows GPU draws only [when you ask for it](#the-windows-gpu-under-wsl2). Check the device before committing to a long film. [Optional CUDA](gpu/README.md) covers a smaller set of shots.

## Set up

Use x86_64 or ARM64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/) and internet at setup. Install what’s missing.

| Need | Debian or Ubuntu | Fedora |
| --- | --- | --- |
| GL, EGL and Mesa | `sudo apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri` | `sudo dnf install libglvnd-glx mesa-libEGL mesa-dri-drivers` |
| ARM64 builds of ModernGL and glcontext | `sudo apt install build-essential libgl-dev libx11-dev` | `sudo dnf install gcc-c++ libglvnd-devel libX11-devel` |
| C++17 for dressed people, cloth, sculpture or turning pictures into places | `sudo apt install g++` | `sudo dnf install gcc-c++` |
| Spoken dialogue | `sudo apt install espeak-ng` | `sudo dnf install espeak-ng` |

Already have the engine? Work in its folder and skip the download. For the original Bridge flight clone the [full repository](https://github.com/embwl0x/ashen-engine). Otherwise extract the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) in a fresh folder.

```sh
folder="$(mktemp -d ./Ashen.XXXXXXXX)" &&
curl -fL https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz -o "$folder/engine.tar.gz" &&
tar xzf "$folder/engine.tar.gz" -C "$folder" &&
cd "$folder/ashen-engine"
```

From the folder containing `run.sh`, run

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

The [launcher](linux/run.sh) installs CPython 3.14.11 and [locked packages](linux.lock) including FFmpeg in `.venv-linux/`. Repeat setup after an interruption. Setup and `./run.sh doctor` report the device and check shadows. Open the preview at `file`, read `receipt` and [make the film](AGENTS.md#first-picture). Keep `takes/` with this folder. [Updates](ONBOARDING.md#stay-up-to-date)

### Cloth and strands

Check `cloth.status` and `sculpting.status` in capabilities. Each solver builds in `.build/` on first use with g++ or clang++. Expect `build_on_use` or `cached`. For `compiler_required` install the compiler above. For `source_unavailable` check the files in [NATIVE](mac/studio/cloth.py). After reviewing [Standard](examples/standard.py), try `./run.sh shot examples/standard.py preview --size 320x180 --at 2.2`.

### Pictures, sculptures and voices

- Check `places`, then try `./run.sh agent bring citadel`. For your own [place](PICTURES.md#a-whole-picture-as-a-place), run `./run.sh agent bring PICTURE --kind place`. Outline foreground objects by hand. Linux lacks Apple's Vision. Filling hidden areas needs a compiler even if `places` is true.
- To turn one drawing or photo of a figure on a plain backdrop into a [figure that walks](PICTURES.md#one-command-repeated), try `./run.sh agent bring fox`, then `./run.sh agent bring PICTURE`. It needs the compiler above and no other download. The joints and the shape are worked out on the CPU. The sheet takes a minute or two and about 2 GB of memory. On the CPU a film can take hours, so begin with `--size draft --quality standard --fps 24`.
- For a figure from [several sides](PICTURES.md#several-pictures-on-linux), put pictures named by side in a folder, one or as many as you have, and try `./run.sh agent bring FOLDER --kind person`. It uses the same compiler, and no model is downloaded. On an RTX 5060 under WSL2 four pictures of 1080 x 1350 took 2 to 4 minutes and up to 4.5 GB of memory to the finished sheet, and eight took 5 minutes and 4.4 GB. A film of 6 seconds at 1080 x 1080 and 30 fps took 47 seconds, with 4.1 GB of the card in use, 1 GB of it by other programs. On the CPU all of it takes much longer.
- To [sculpt](SCULPTING.md) here try `./run.sh agent sculpt NAME --start traveler`. Open `look`, read `do` and review `next`. To [export](MODELS.md#open-it-somewhere-else) try `./run.sh agent export NAME --format glb`. Read `left_behind`.
- For a [spoken line](PERFORMANCE.md), check `sound.dialogue` and `espeak-ng --voices`. Run `./run.sh agent render dialogue --mix @examples/dialogue.mix.json`. Set the voice in the mix and match mouth keys in the scene.

### Environment variables

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_WSL_GPU=1` | Draw on the Windows GPU under WSL2. With `0` the CPU draws and no line about the card appears |
| `ASHEN_RENDERER=gpu` | Stop if only the CPU can draw. `software` draws on the CPU even with a GPU. `auto` is the default |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264, and libx265 for HEVC and small copies) |
| `ASHEN_THREE_POSES=1` | Pose a shutter of 16 or more subframes at nine times and let the card fill in the rest (OpenGL 4.3). Off by default, and not for previews or drafts. A frame where that would show a dot is posed in full. A flash or blink shorter than an eighth of the shutter can fall between the nine poses and be lost |
| `ASHEN_THREE_POSES_MIB=2048` | The most card memory the nine poses may take. A frame that would need more, or more than the card says is free, is posed in full |
| `ASHEN_PEACH_FUZZ=0.1` | With [`--lifelike`](#quality) the fine down of a face catches the light, up to 0.2 |
| `ASHEN_SOFT_FILTER=0.5` | With `--lifelike` edges and thin strands come out softer, from 0.35 to 1 pixel |
| `ASHEN_ENCODER=auto` | Encode movies on an [NVIDIA card](#movies-on-an-nvidia-card) if that works |
| `ASHEN_SPEECH=piper` | Read lines that name no voice with [Piper](#piper) |
| `ASHEN_EDIT_LOG=takes/edits.jsonl` | Note [what each edit changed](#what-an-edit-changed) |
| `ASHEN_STEADY_BLEND=1` | Pass evenly through [poses close together](#poses-close-together) |

`ASHEN_RENDERER=gpu` also tries the Windows GPU under WSL2. With `software` the settings `ASHEN_EGL_DEVICE` and `ASHEN_WSL_GPU` have no effect. If the device is not what you asked for, the command stops before it draws and `./run.sh doctor` gives the reason.

### The Windows GPU under WSL2

Under WSL2 Ashen draws on the CPU unless you set `ASHEN_WSL_GPU=1`. Until you choose, each command that draws says so in one line on stderr. `ASHEN_WSL_GPU=0` keeps the CPU without that line. Then it first tries Mesa's d3d12 driver, the way to the Windows GPU, in a short process of its own. `ASHEN_WSL_GPU=1 ./run.sh doctor` names a device such as `D3D12 (NVIDIA GeForce RTX 5060)` if that works. If it does not, a line on stderr says so and the CPU draws. Then update WSL (`wsl --update` in Windows) and the Windows GPU driver, and check that `libgl1-mesa-dri` or `mesa-dri-drivers` is installed.

This is new and was tried on one computer, with a GeForce RTX 5060 and Mesa 26.0. The Bridge `preview` took 13 to 17 seconds there and 55 to 57 on the CPU, while other programs were running. A short film took about as long on both. The pictures of the two differ by about one level of 255 on average. Sculptures were not compared. After that first try Ashen does not go back to the CPU by itself. Each frame of a shot or film is checked as it is read back, and a Bridge flight before its movie is made. When the driver refused something, the command fails and no movie is kept. Run it again without `ASHEN_WSL_GPU`. A GPU and llvmpipe do not draw exactly the same picture, so draw a film on one of them from start to end. If the pieces of a film come from both, `found` says where the first change is.

When `GALLIUM_DRIVER`, `LIBGL_ALWAYS_SOFTWARE`, `ASHEN_EGL_DEVICE` or `ASHEN_GL_BACKEND` is set, that choice stands and `ASHEN_WSL_GPU` has no effect. `GALLIUM_DRIVER=d3d12` set by hand uses the driver without trying it first.

Several films at once [wait their turn](STUDIO.md#several-renders-at-once) by the memory of the computer. Nothing watches the memory of the graphics card. On a card with 8 GB two films at 1080p took up to 4.9 GB in one try, and in another a single shot at 1080p with six helpers brought the card to 7.5 GB, together with the other programs on it. Draw 4K and heavy scenes one at a time.

### Draw on another device

When a card is too full or fails, close other programs that use it, or draw somewhere else:

1. `./run.sh doctor` names the device in use.
2. With several GPUs try `ASHEN_EGL_DEVICE=1 ./run.sh doctor`, then 2 and so on, until it names the one you want.
3. To draw on the CPU run `LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe ./run.sh doctor`. It should name llvmpipe. If it still names an NVIDIA card, add `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.
4. Put the same settings before your own command, such as `ASHEN_EGL_DEVICE=1 ./run.sh agent bring PICTURE`. The CPU gives the same scene and is much slower.

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

For Python, review the script and imports before running. For JSON use [the launcher or MCP](STUDIO.md#one-json-request). Studio writes a new take with `scene.json` or `shot.py`, `receipt.json` and the requested output. FFmpeg encodes H.264 MP4, HEVC MP4 (`--codec hevc`) or ProRes MOV (`--codec prores`). For [audio](SOUND.md) deliver the returned `file`. Use `./run.sh agent score MOVIE` to rescore.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

### Plants and cover

Try `./run.sh agent board growth`. OpenGL uses the same [plants and cover](STUDIO.md#plants-and-cover) as Metal. Both cut the leaf outlines in the picture and its shadows and move them with the wind. Keep groves small here as OpenGL expands the triangles of each copy.

[Land](STUDIO.md#land) can carry woods and streets. Try `./run.sh agent preview examples/inlet.json --size draft`. OpenGL also draws [fire, waves and weather](STUDIO.md#fire-water-and-weather).

### City, flight and pieces

[Daylight](STUDIO.md#daylight) uses the same sky rows, bodies and layers on OpenGL. The first body casts shadows. OpenGL estimates light in shade from the open sky.

Start with [Metropolis](examples/metropolis.json) at street level. For a town, adapt [Harbour](examples/harbour.py). Names are starting settings. Try `./run.sh agent describe town harbour` and change the row. Set `snow` for tracks or `wet` for reflections. In Python use `s.city(seed=4, wet=True)`. OpenGL draws the reflected view at half width and height. For the NVIDIA Warp backend use the small tower tile with `count` or `scale`.

```sh
./run.sh agent preview metropolis --size draft --at .8
./run.sh agent board flight --fps 24
./run.sh agent render beacon --size draft --fps 24 --impacts
./run.sh agent describe s.city,s.fly,object.build,object.break
```

[Flight](examples/flight.json) banks around a moving pillar. [Beacon](examples/beacon.json) assembles and breaks on cue. OpenGL poses each shutter sample separately, so [one name can replace another](examples/sunburst.py) during a frame. Before packing a moving swarm without shadows it drops copies outside both the picture and its reflection. Frozen geometry and shots with a `MOVE` hook keep every copy.

## Import a model

Use [the model workflow](MODELS.md) with a local GLB, glTF, FBX, OBJ, STL, PLY or USD file. Keep its textures beside it. For a single GLB model leave out `--kind`.

```sh
./run.sh agent bring robot.glb
```

Check `models` in capabilities. Open `look`, resolve `missing` textures with `change` and check `notes`. When ready, use the revision in `scene` for a preview with `--quality film`. Use the returned model name in JSON or `s.model`. To correct a model's scale, run `./run.sh agent bring robot --height 1.8` with its name and height in metres. Use the local CLI to read files and change import settings. Use saved model names in scenes over MCP or `agent call`.

A person or an animal without bones can walk too: `./run.sh agent bring hero.glb --kind person` finds its joints on the processor, with nothing to download. [The guide](MODELS.md#a-model-without-bones) says how to check them and put them right. It was tested on Linux only.

OpenGL draws base colour, roughness, metallic, occlusion, normal and glow maps. glTF maps can have separate UV sets (0–7), transforms, wrapping and filters. [Mesh instances](MODELS.md) share geometry and follow animated nodes. Check `notes` for unsupported attributes. Skinning and shape changes run on the CPU before upload. Large animated meshes can be expensive, especially with many subframes. Each pose counts against the [geometry budget](#what-differs-from-the-mac).

For a whole scene follow `world` if offered or run `./run.sh agent bring FILE --kind scene`. [Connect](CONNECT.md) also takes scenes out and keeps edits in step. On Linux, bricks, bark and windows drawn by the shader leave in plain colours.

## Films and titles

Review the Python shots in [Lightkeeper](examples/lightkeeper/film.json) first. Run `./run.sh agent film lightkeeper`. Follow `next` while drawing. Open `look` and check `found` if present. Review any existing movie with `./run.sh agent watch MOVIE`.

[Films](FILMS.md) use the same shot list, sheet and `--stop` as on the Mac. At full size Film starts at 24 subframes per frame. This can be slow without a GPU. Put `"look": {"subframes": 8}` in `film.json` for fewer samples. Review the draft, then use `./run.sh agent film lightkeeper --final` for the finished example.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). Pillow provides a limited fallback for flat titles. For Arabic and Hebrew titles, the engine orders each line before adding letter spacing. Arabic letters in the same word and font stay joined. For mixed directions or joining scripts install FriBidi with `sudo apt install libfribidi0` on Debian or Ubuntu.

### Solid letters

Use the JSON shape `text` or Python's `s.text` for letters that stand in the scene, catch light and cast shadows. Use `s.title` for a flat caption.

```sh
./run.sh agent preview examples/solid-letters.json --quality high --size 480x270
./run.sh shot examples/titles.py preview --quality film --size 480x270 --at 4
```

Edit `objects.type.text` in [Solid letters](examples/solid-letters.json). Capitals stand on the baseline facing −Y. The depth, bevel and spacing are fractions of capital height. [Titles](examples/titles.py) uses `letters=True` to animate each shaped cluster around its own center.

The launcher installs pinned HarfBuzz Python bindings and Shapely. Solid letters use outline fonts from the same folders as titles. A shop sign in a script that no font here has, such as 茶 without a Japanese font, stays a lit board, and a line on stderr says which letter is missing. `sudo apt install fonts-noto-cjk` brings Chinese, Japanese and Korean. Fonts and line widths can differ from the Mac. Each line takes its direction from the first strong character. Numbers keep their reading order and the objects returned by `s.text(..., letters=True)` stay in source order. Without FriBidi, use separate objects for different directions. Set `bevel` to zero to reduce triangle count or keep thin strokes sharp.

## Quality

Shots and agent scenes take `--quality standard`, `film` or `high`. Film is the default. `photo` needs a Mac with ray tracing. On Linux use `--quality high` and omit `--lighting` and `--paths` when adapting a photo shot.

These historical CPU measurements predate lamp shadows and scene reflections.

| Quality | What it adds | 1080p `halo` frame, 4 cores, no GPU |
| --- | --- | ---: |
| `standard` | One raster pass | 1.7 s |
| `film` | Four subframes for antialiasing and 180° shutter motion, bloom, local detail and exposure in linear light. | 5.7 s |
| `high` | Film plus screen-space lighting with ambient occlusion in corners and under objects, reflections of what is on screen, and light collected from the sky and nearby surfaces | 10.6 s |

```sh
./run.sh agent preview halo --quality high
./run.sh shot examples/observatory.py render --size full --quality high
./run.sh agent preview person --quality film --aperture 40 --focus 3
```

For a named subject such as `"focus": "hero"` or `"focus": "auto"`, leave out `--aperture` to let the scene adjust the lens as the subject moves. A Python shot can pass a point or a placed object to `s.camera(..., focus=...)` too. Lens blur needs at least two subframes. Use `--aperture 0` for a pinhole, a positive diameter to fix the opening, or add `--focus` in metres to fix the distance too. For a changing lens the receipt's device values describe the last sample.

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here they can only use what is on screen. A reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces spread what they show as on the Mac, reading a blurred copy of the image to keep the noise low. Paint mirrors nothing until its material has some `reflection`. A `SURFACE` hook works on the finished color, after lighting. A color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. Glass in Film and High bends the picture behind it using the measured depth of the mesh, so use closed shapes with outward normals. The material’s `thickness` controls absorption independently of that depth.

`--lifelike` takes more care over [sculpted people](SCULPTING.md) in any quality. Without it every picture stays as it was.

- **Skin:** sunlight spreads below the surface before it leaves, red the furthest, so shadow edges turn warm and thin places such as ears glow when the sun is behind them. Up close pores and oil break up the shine. The depth of the skin comes from the sun's shadow maps. Lamps and an area light keep the usual skin.
- **Hair:** a lock takes light away and gives it its color the deeper it lies, and shades itself and the skin under it from the light all around.
- **Eyes:** they mirror what stands in front of the face, also behind the camera. The lids shade them, and tears stand along the lower one. One picture per frame is drawn for this, from the face nearest to the camera.
- **Light from all around:** on people it takes the colors of the horizon and the zenith and keeps its strength.

Give it a scene with a [sculpture of a person](SCULPTING.md#use-it-in-a-scene). A `person` is a model and stays as it is.

```sh
./run.sh agent preview portrait.json --quality high --lifelike
```

A Mac traces light through skin and into eyes instead, and has no such option.

Metal, eyes, skin and polished leather look flat under an even sky, because there is nothing in it to mirror. `light.panels` puts soft boxes and black flags around the scene that only shiny things see:

```json
"light": {"panels": [
  {"toward": [0, -1, 0], "size": [360, 180], "color": "#8a8a8e", "power": 0.6},
  {"toward": [-0.1, -1, 0.2], "size": [18, 13], "power": 60},
  {"toward": [-1, -0.3, 0], "size": [14, 80], "color": "#f4f8ff", "power": 4},
  {"toward": [0, 0, -1], "size": [180, 180], "color": "#202022"}
]}
```

Use up to 16 panels. `turn` rotates one in degrees. `toward` is the direction from the scene to the middle of the panel and `size` its width and height in degrees. `[360, 180]` goes all the way round and `[180, 180]` covers one half, such as the ground. A later panel covers those before it. Panels light nothing and never show in the picture, so keep the lamps and put a panel where each soft box would stand. A small bright one makes the spark in an eye and a large dim one a soft sheen on steel. With panels, metal also mirrors them from below instead of taking the bottom of the picture for the ground. They count as far away and do not move with the camera. Without panels every picture stays as it was. A Mac ignores them.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The default is 1 for draft or at least 12 subframes, otherwise 4. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. High and Reflections use one depth and normal per pixel. Increase `--subframes` to smooth edges in those modes.

## Movies on an NVIDIA card

The CPU encodes MP4 with libx264, and HEVC with libx265, unless you choose something else.

| `ASHEN_ENCODER` | What encodes the MP4 |
| --- | --- |
| `libx264` | The CPU. The default |
| `auto` | An NVIDIA card if a test of four frames works. Otherwise the CPU, and a line says why |
| `h264_nvenc` | An NVIDIA card. Stops before the first frame if the test fails. A HEVC movie gets `hevc_nvenc` |
| `hevc_nvenc` | The same, and every MP4 becomes HEVC. Not every player opens it |

```sh
ASHEN_ENCODER=auto ./run.sh agent render start --size draft --fps 24
./run.sh full --fps 60 --encoder auto
```

The Bridge movies and `./run.sh encode` also take `--encoder`, which wins over the variable. The receipt names the encoder and the version of FFmpeg.

The FFmpeg that Ashen installs cannot use the card. Install your distribution's `ffmpeg` too. To find one that can, Ashen starts each `ffmpeg` on your `PATH` in turn, so trust every folder there. `ASHEN_FFMPEG` limits it to one program. If the card fails later in a movie, the command stops and keeps no movie. Run it again with `ASHEN_ENCODER=libx264`.

The setting is part of what a film's piece is made from, so after a change the pieces are drawn again. With `auto` a film keeps the encoder it began with, also when it was stopped and goes on later. If the card fails its test when a stopped film goes on, the whole film is drawn again, encoded on the CPU, and stays there also when the card works again.

This was tried on one GeForce RTX 5060 under WSL2, not on Linux without it.

## Flicker

`./run.sh flicker takes/NAME/film.mp4` measures how much the brightness and the details of a finished movie jump from frame to frame. `--help` explains the numbers and the limits you can set for a test.

## What an edit changed

With `ASHEN_EDIT_LOG=takes/edits.jsonl` each preview of a scene adds a line of JSON to that file: the fields that differ from the preview before at the same time and size, how much of the picture moved and where, the device and the seconds. The reply gets the same as `changed`. A `share` of 0 means that the edit cannot be seen at this moment. Use one file per scene. Movies, plans and previews of several moments are not logged. [The format](linux/lib/studio/edit_log.py)

## Poses close together

A figure eases from one pose to the next and rests in each for a moment. That is right for poses a second apart. Poses recorded at 24 frames a second or more are samples of one motion, and there it stops every joint at every pose. With `ASHEN_STEADY_BLEND=1` a figure passes evenly through poses that are less than 1/23 of a second apart. The time a pose is held with `hold` does not count. Between poses further apart the joints ease as before, and only the height of the hips can differ slightly.

The receipt of a shot or film then says `steady_blend`. A film drawn without the setting is drawn again with it, and the other way round.

## The language of a line

An English voice reads Czech without an error, and nobody understands it. So on Linux a line can say its `language`, `en` or `cs`:

```json
{"at": 4, "duration": 3, "language": "cs", "text": "Mlha se pomalu zvedá."}
```

A Czech line without a voice is read by eSpeak NG. A line that does not look like plain English and has neither a `language` nor a voice of another language stops with a message before anything is drawn. Ashen goes by accents and common Czech words, so a short line without either can still pass as English. Say the language of every line that is not English. The receipt lists each voice with its licence under `sound.speech`, and that of a film under `speech`.

## Piper

Spoken lines use eSpeak NG. A line can use [Piper](https://github.com/OHF-Voice/piper1-gpl) instead if you name one of these voices, in English or Czech:

```json
{"dialogue": [
  {"at": 0.3, "duration": 3, "voice": "en_US-joe-medium", "text": "The morning fog lifts from the harbour."},
  {"at": 4, "duration": 3, "voice": "cs_CZ-jirka-medium", "text": "Mlha se pomalu zvedá."}
]}
```

`ASHEN_SPEECH=piper` gives the English voice to English lines that name none. Piper is a separate program under the GPL, version 3 or later. Ashen neither contains nor downloads it or its voices. If one is missing, the command stops and prints how to install it. `ASHEN_SPEECH_HOME` moves the folder for both and `ASHEN_PIPER` names your own `piper-tts`.

Only these two voices can speak, and their files must match a known hash. You cannot clone a voice or add one, so that nobody is imitated without consent. The speech is made by a computer. Say so where people could take it for a person. If you publish the Czech voice, credit the Hi-Fi TTS dataset (NVIDIA, CC BY 4.0).

## Bridge

Only the full repository has the artwork. Use `./run.sh photo` for the arch or `./run.sh full --fps 60` for the eight-second flight. [Linux Bridge](linux/bridge.py) uses the original OpenGL passes. Full-size modes draw 1920 × 1080 with eight samples at 30 or 60 fps. Draft `still` and `preview` use 6 fps. Add `--require-gpu` to reject software rendering. See [Bridge controls](MAC.md#bridge) for edits, formats, comparison and encoding.

PNGs are saved on four threads while the next frame is drawn. `--png-writers N` takes 1 to 16. The files are the same with any number. `--png-level 1` saves faster and makes larger files, and 9 the reverse. The pixels stay the same.

## What differs from the Mac

- Studio accepts `standard`, `film` and `high`, with native SDR output. For traced light, MetalFX or HDR use a compatible Mac. OpenGL estimates reflections and bounce from visible surfaces. Glass inside glass is approximate.
- Set sun power to zero or its colour to black to remove the disk and halo from the sky and reflections. The disk takes the colour of its light. It fades below a power of one and keeps its brightness above that, while direct light grows stronger.
- Lamp shadows come from shadow maps instead of rays. A spotlight up to 120° takes one map. Wider spots, other lamps and the area light each take six. There is room for 48 maps. With eight or more subframes, lamps can take turns in groups, one group per four subframes. Try `--subframes 24` for many bulbs. With the built-in shader, above-average lights can use spare maps to stay on every turn. Changing the active set during an exposure can still affect lights that take turns. The weakest lamps that get no turn cast no shadow. Sunlight takes the colour of glass. Lamps shine through clear glass without taking its colour.
- OpenGL expands copies and model poses into triangles. The packed scene fits 24 million rows, normally eight million triangles. Sculpture triangles can share a row where their corners meet. Reduce cover, visible copies or model detail if a landscape exceeds it. Sculptures can lose detail even with `--geometry original`.
- Light that runs along the streaks of a [place's picture](PICTURES.md#a-whole-picture-as-a-place) on the Mac stands still here.
- Hair and brow shadows use maps. Backlit ears glow less. In High, skin and eyes reflect sky and ground. Use `--lifelike` for nearby objects in sculpted eyes.
- The MCP server identifies as `ashen-opengl`. Use `ashen_bring` with a saved model name. Import model files and change their settings with the local launcher.

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)), then [much more](https://github.com/embwl0x/ashen-engine/pulls?q=is%3Apr+author%3Anirzaf+is%3Amerged): 3D models, solid letters, cloth, [places from pictures](https://github.com/embwl0x/ashen-engine/pull/50), spoken dialogue, steadier lamps and faster drawing. [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)), got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)) and turned one picture, or several sides of somebody, into a figure here. [ptyll](https://github.com/ptyll) brought sculpting to Linux ([52](https://github.com/embwl0x/ashen-engine/pull/52)), made the color of a stroke stay on that stroke ([53](https://github.com/embwl0x/ashen-engine/pull/53)) and added the optional looks and the shutter filled in from a few poses. [What this fork adds](LINUX-PORT.md). To help, read the [contributing guide](CONTRIBUTING.md).
