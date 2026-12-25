# Ashen Engine for Linux and WSL2 (unofficial fork)

> **Unofficial community fork.** This is [qxp1X/ashen-engine](https://github.com/qxp1X/ashen-engine), a Linux and WSL2 fork of [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) for Mac and Linux. That one is an independent fork of [Nick’s Ashen Engine](https://github.com/nkieswetter/ashen-engine), the original. This fork is not affiliated with Nick, embw_l0x or nirzaf, and none of them endorses it.

Ashen Engine renders short 3D films on your own computer, from JSON scenes or Python shots. On Linux it draws with OpenGL and needs no display and no graphics card.

This fork is based on embw_l0x's version at commit [`966a42e1`](https://github.com/embwl0x/ashen-engine/commit/966a42e167453561898fe1912ec7e7653e218917) of 25 December 2026. **Studio is embw_l0x's work, and the Linux renderer is nirzaf's and embw_l0x's.** Without the options of this fork, the built-in scenes give the same pictures as that version. Only the separate CUDA renderer draws a little differently. What is added here is mostly for the Windows graphics card under WSL2, movies on NVIDIA cards, sculptures and pictures on Linux. If you need none of [the additions](#what-this-fork-adds), use [embw_l0x's version](https://github.com/embwl0x/ashen-engine).

[Linux and WSL2 guide](LINUX.md) · [Who made what](LINUX-PORT.md) · [All features](FEATURES.md) · [CUDA renderer](gpu/README.md) · [Mac version and downloads](https://github.com/embwl0x/ashen-engine)

## Your first picture in three steps

You need Linux, or Windows with WSL2, on an x86_64 computer. For aarch64 see the [guide](LINUX.md#set-up). The first run needs the internet.

1. Install the OpenGL libraries and git. On Ubuntu or Debian:

   ```sh
   sudo apt install git libegl1 libgl1 libgl1-mesa-dri
   ```

   Then install [uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python and the packages.

2. Get the source:

   ```sh
   git clone https://github.com/qxp1X/ashen-engine
   cd ashen-engine
   ```

3. Draw a picture:

   ```sh
   ./run.sh agent preview start --quality film
   ```

The answer names the picture under `file`. Everything Ashen installs stays in this folder, and every run makes a new folder in `takes/`.

If it does not work, run `./run.sh doctor` and look up the message in [the guide](LINUX.md#if-something-stops).

### Then try

```sh
./run.sh agent render halo                      # a movie of three seconds
./run.sh agent film lightkeeper                 # a film of four shots with music and titles
./run.sh agent sculpt sam --start person        # a person made from scratch. Needs a C++ compiler
./run.sh agent bring citadel                    # a picture that a camera flies through
./run.sh photo                                  # one still of Nick's Bridge scene
./run.sh full --fps 60                          # the whole flight, eight seconds
./run.sh agent describe "how do I make letters glow"
```

### Without a graphics card

The same commands work. If Ashen finds no card it can use, it draws on the processor with Mesa's llvmpipe. That is fine for stills and small movies. The whole Bridge flight takes hours that way.

The choice of the card and the NVIDIA encoding of this fork have been tried on one card, a GeForce RTX 5060 through WSL2. Native Linux with a card, AMD and Intel are untested with them.

## What this fork adds

| Addition | How to use it |
| --- | --- |
| Drawing on the Windows graphics card under WSL2, through Mesa's d3d12 driver, with the reason when it does not work | On by default. `ASHEN_RENDERER=auto` uses a card if it can, `gpu` stops if there is none, `software` always uses the processor. [More](LINUX.md#wsl2) |
| Movies encoded on NVIDIA cards (NVENC) | Off by default. Set `ASHEN_ENCODER=auto`, or add `--encoder auto` to Bridge movies. It needs your distribution's `ffmpeg` package. [More](LINUX.md#movies) |
| Studio movies that draw the next frame while FFmpeg encodes the last one, with the same pixels | Always on |
| Bridge PNGs saved on separate threads | Always on. `--png-writers N` and `--png-level N` [change it](LINUX.md#bridge) |
| Bridge flights that go straight into the movie, without PNGs | `./run.sh full --fps 60 --no-pngs`. [What you give up](LINUX.md#bridge) |
| Export that ends an FFmpeg which stands still, names a full disk, and leaves no FFmpeg behind after Ctrl-C | Always on |
| [Sculptures](SCULPTING.md) with skin and hair | `./run.sh agent sculpt ember --start dragon`. It needs a [C++ compiler](LINUX.md#cloth-sculptures-and-hair) once |
| [Figures and places from one picture](PICTURES.md) | `./run.sh agent bring PICTURE`. You draw round people and things yourself. [What differs](LINUX.md#figures-and-places-from-pictures) |
| Films from a [folder of pictures](LINUX.md#a-film-from-a-folder-of-pictures) on Linux, which keep up with the folder | `./run.sh agent film FOLDER` |
| Limits for damaged and hostile [model files](LINUX.md#import-a-model), pictures, sculptures and fonts, more kinds of pictures, and glass from a picture | Always on |
| Pictures on panels and models without a graphics card | Always on |
| Copies of a shape in one glTF file (`EXT_mesh_gpu_instancing`), and many copies with cut-out or see-through pictures drawn together. nirzaf's work, ahead of embw_l0x's version | Always on. [What a file may ask for](LINUX.md#import-a-model) |
| Clips trimmed on a phone, read as a player shows them | Always on |
| Spoken lines in English and Czech | `ASHEN_SPEECH=piper` or `espeak`. You [install the speech program](LINUX.md#spoken-lines) yourself |
| Measuring how much a finished movie flickers | `./run.sh flicker takes/NAME/film.mp4`. [More](LINUX.md#how-much-a-movie-flickers) |
| Questions in plain words that know what works on Linux, and errors that name the next step | `./run.sh agent describe "how do I blur the background"`. Over MCP `ashen_describe`. [More](LINUX.md#ask-how) |
| What an edit changed in the scene and in the picture, as a line of JSON for each preview | Set `ASHEN_EDIT_LOG=takes/edits.jsonl`. [More](LINUX.md#what-an-edit-changed) |
| A [CUDA renderer](gpu/README.md#how-it-differs-from-the-opengl-picture) whose pictures are nearer to those of OpenGL, and which stops at what it cannot draw | Always on when you use it |

One measurement: 240 frames of the Bridge flight at 1080p took 204 s with embw_l0x's version, 174 s with this fork and 45 s with `--no-pngs` and the card's encoder. The first two times are without the movie, the third includes it. That is one run of each on 25 December 2026, on a GeForce RTX 5060 through WSL2 with one logical processor. [More times](LINUX.md#bridge)

Two fixes that began here are part of embw_l0x's version: complete colour tags in movies written by FFmpeg 8 ([#5](https://github.com/embwl0x/ashen-engine/pull/5)) and drawing through an X display with `ASHEN_GL_BACKEND=x11` ([#6](https://github.com/embwl0x/ashen-engine/pull/6)).

## If you used this fork before

This version starts again from embw_l0x's, which had grown a lot. Where embw_l0x or nirzaf had solved the same thing, their solution replaced ours:

- **Focus.** `--subject auto` is gone. Write `"focus": "auto"` in the camera of a scene. In films with people it is on by itself.
- **Letters in the scene.** `s.text` and the shape `text` stay. nirzaf's code cuts and draws them now.
- **Models from files.** The commands stay. nirzaf's code draws and bends them now.
- **Films from a folder of pictures.** Every picture becomes a place with depth, no longer a flat picture. Some settings of a shot have changed.
- **Questions in plain words.** The command stays. It now also uses what embw_l0x wrote about the calls for Python shots.

[Every old option and what to write now](LINUX.md#if-you-used-an-earlier-version-of-this-fork). Pictures differ a little from those of the older fork, because the light, the glass and the shadows come from the new base.

## What differs from the Mac

Ray-traced light, the `cinema` and `master` presets, HDR and MetalFX need a Mac. On Linux `high` is the closest, with reflections and bounced light taken from what is on screen. Bridge looks different too, because Linux runs Nick's original OpenGL shaders. Nothing here finds people, things or eyes in a picture by itself, and a figure from pictures of several sides needs a Mac. The [Linux guide](LINUX.md#what-differs-from-the-mac) has the full list.

For a Mac, use [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine). This fork leaves the Metal renderers as they are, but it edits shared Python files in `mac/studio/`. The [list](LINUX-PORT.md#files-changed) says what for. None of that has been tested on a Mac.

## Guides

[LINUX.md](LINUX.md) is the guide of this fork. The others are embw_l0x's and are written for the Mac: [scenes, shots and MCP](STUDIO.md), [films](FILMS.md), [sound](SOUND.md), [characters](CHARACTERS.md), [pictures](PICTURES.md), [models](MODELS.md), [sculpting](SCULPTING.md), [agents](AGENTS.md). The same commands work here unless the Linux guide says otherwise. "This fork" and "this version" in them mean embw_l0x's, and [QUALITY.md](QUALITY.md) holds the notes and measurements of embw_l0x and nirzaf.

Please report problems with this fork in [its issues](https://github.com/qxp1X/ashen-engine/issues), not to Nick, embw_l0x or nirzaf.

## Credits

- **[Nick](https://github.com/nkieswetter)** created and directed Ashen Engine and Ashen Reach, the world of the Bridge scene.
- **[embw_l0x](https://github.com/embwl0x)** made the Mac fork that this one is built on: the Metal renderers, Studio with its agent and MCP tools, sound, characters, sculpting, models, pictures, films, examples and guides. embw_l0x also brought the Mac's light, films, titles and pictures on panels to Linux. The people to sculpt, the lens that follows who speaks, the first answers in plain words and the films from pictures are embw_l0x's too.
- **[nirzaf](https://github.com/nirzaf)** (M.F.M Fazrin) wrote the first Linux renderer, its Film and High qualities and the CUDA renderer. Since then nirzaf has added models with their bones and pictures, solid letters and cloth on Linux, and has reworked lamps, shadows, glass, reflections and dusty air, the memory all of it takes, and the reading, joining and checking of movies.
- **[qxp1X](https://github.com/qxp1X)** made the additions of this fork. [LINUX-PORT.md](LINUX-PORT.md#what-this-fork-adds) lists them.

Ashen Bridge 0.1.0rc6 artwork © 2026 Nick, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplied without warranty. This also applies to the artwork visible in the Bridge pictures in `docs/`, which embw_l0x rendered in Metal. The fictional terrain is adapted from U.S. Geological Survey 3DEP n44w111 20250122. No endorsement is implied.

## Licences

The [Apache License 2.0](LICENSE) is in the root, with a [notice](NOTICE). If you share the code, pass both on.

| Part | Terms |
| --- | --- |
| Nick's eligible original code, as listed in the notices | [Apache License 2.0](Ashen%20Core/LICENSE.txt) |
| Nick's pictures and textures named in the notices | [CC BY 4.0](Ashen%20Core/CC-BY-4.0.txt) |
| Terrain data | U.S. Geological Survey, outside both licences |
| What embw_l0x added | [Apache License 2.0](LICENSE) |
| nirzaf's work | Copyright of its author, as the [notice](NOTICE) says. It is part of embw_l0x's version, which this fork takes as a whole under the [Apache License 2.0](LICENSE) |
| What this fork added | [Apache License 2.0](LICENSE), without warranty, for its own work only |

The [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md) have the full credits and terms of the original. [LINUX-PORT.md](LINUX-PORT.md#licences) has the details of this fork.
