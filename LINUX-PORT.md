# About this Linux fork

Added 2026-12-28 by qxp1X, unofficial Linux work.

This is an unofficial community fork for Linux and WSL2, published at <https://github.com/qxp1X/ashen-engine>. It builds on [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) at commit `cb912afe`, which is Studio City 1.13. That is an independent fork of [Nick's Ashen Engine](https://github.com/nkieswetter/ashen-engine). Neither of them is affiliated with this fork or endorses it. Report problems with what is listed here in [the issues of this fork](https://github.com/qxp1X/ashen-engine/issues), not to them.

## Who made what

| Who | What |
| --- | --- |
| [Nick](https://github.com/nkieswetter) | Created and directed Ashen Engine: the original Core and Bridge, their shaders, pictures and textures |
| [embwl0x](https://github.com/embwl0x) | Studio, its agent and MCP tools, the Metal renderers, the Mac app, sound, examples and guides |
| [nirzaf](https://github.com/nirzaf) | The Linux renderer and most of what it can do, and the CUDA renderer |
| [ptyll](https://github.com/ptyll) | Sculpting on Linux, lifelike people, panels of light, and less memory for sculptures |
| [qxp1X](https://github.com/qxp1X), this fork | What follows |

Two checks of films began with ideas of nirzaf in the branch `feature/linux-cinematic` of nirzaf/ashen-engine (commits `38ad904` and `27a14a0`). No code was taken from it.

## What this fork adds

The picture on Linux is theirs. Without the settings below, this fork differs where it corrects a fault.

| Addition | Where |
| --- | --- |
| The Windows GPU under WSL2, when asked | [Guide](LINUX.md#the-windows-gpu-under-wsl2) |
| `ASHEN_RENDERER`: stop without a GPU, or draw on the CPU | [Guide](LINUX.md#environment-variables) |
| Movies on an NVIDIA card, when asked, with one encoder for a whole film | [Guide](LINUX.md#movies-on-an-nvidia-card) |
| `./run.sh flicker` | [Guide](LINUX.md#flicker) |
| A log of what each edit changed | [Guide](LINUX.md#what-an-edit-changed) |
| Two Piper voices, English and Czech, and an error instead of Czech read by an English voice | [Guide](LINUX.md#piper) |
| `--png-writers` and `--png-level` for Bridge | [Guide](LINUX.md#bridge) |
| An error when OpenGL refuses a frame, FFmpeg stops early or a disk is full | `linux/lib/ashen_core/renderer.py`, `linux/encode.py`, `linux/lib/media.py` |
| A note when a film was drawn partly on a GPU and partly on the CPU | `mac/studio/film.py` |
| Model files: limits for damaged and unpacking files, more kinds of pictures, sizes of turned models | `mac/studio/model.py`, `gltf.py`, `fbx.py`, `paint.py` |
| Faster packing of people, models and letters, with the same vertices | `mac/studio/flatten.py` |
| Scenes with a finished figure from a picture, such as the fox | `linux/lib/ashen_core/deform.py` |
| Damaged fonts no longer stop a title | `linux/lib/studio/letters.py` |
| CUDA: reflections in water, pixel edges and painted figures closer to OpenGL | [Guide](gpu/README.md) |
| `bash run.sh` works without the permission to execute | `run.sh` |

The commands never look for a newer release by themselves here (`LOOKS` in `mac/studio/update.py`). Releases are embwl0x's and lack these additions, so update a copy of this fork with `git pull`.

`mac/studio/` is shared with the Mac. The changes there were not tested on a Mac.

## Taken early from embwl0x

These changes were made after `cb912afe` and are taken one by one, with their authors. The rest of Studio City 2 and 2.1 is not in this fork.

| Commits at embwl0x | What | By |
| --- | --- | --- |
| `8969f44c` | Skin that faces the eye has no black dots | ptyll |
| `5583e184`, `99a8adce` | [Even poses](LINUX.md#poses-close-together), when asked | ptyll, embwl0x |
| `80b4494b`, `da341591`, `07a0491c`, `98f59d57`, `38767689` | Hair and cloth look back on moments that are kept, also in a crowd. The walks of a crowd take 128 MB in each process at most | ptyll, embwl0x |
| `d735eaad`, `2262eb97` | Helpers start sooner, and a job ends without waiting for them | ptyll, embwl0x |
| `46f4818d`, `a86466d8`, `1436742e`, `c03b932c`, `f359edcd` | Posed sculptures are laid out with less repeated work | ptyll, embwl0x |

Parts for modules that this fork does not have, `mac/studio/weight.py` and `doing.py`, and for lips that open are left out.

## Files changed

Compared with embwl0x's commit `cb912afe`. Each of these files says so near its top.

| File | Change |
| --- | --- |
| `LINUX-PORT.md` | New. This page |
| `LINUX.md` | Guide to what this fork adds |
| `PICTURES.md` | Finished figures can be drawn on Linux |
| `README.md` | The note about this fork |
| `gpu/README.md` | What differs from the OpenGL picture |
| `gpu/backend.py` | Stops at lamps, and pictures nearer to OpenGL's |
| `gpu/kernels.py` | Mirror image, sample pattern and painted figures as in linux/core.glsl |
| `gpu/studio_backend.py` | Lamps and shader hooks stop with a message before the first frame |
| `gpu/test_backend.py` | Tests of the corrections to Warp |
| `linux/bridge.py` | PNGs saved beside the drawing, --png-writers, --png-level and --encoder |
| `linux/core.glsl` | Cutouts keep their colors in Mesa 26.0 without a graphics card, and skin that faces the eye has no holes |
| `linux/encode.py` | Movies on an NVIDIA card, and errors when FFmpeg stops early or a disk is full |
| `linux/flicker.py` | New. Measures how much a movie flickers |
| `linux/gl.py` | ASHEN_RENDERER and the Windows GPU under WSL2 |
| `linux/lib/ashen_core/deform.py` | Figures from pictures, light in the layers of a place, and corners read once |
| `linux/lib/ashen_core/openness.py` | A faster search for skin near eyes |
| `linux/lib/ashen_core/renderer.py` | An error when OpenGL refuses a frame, whether a GPU draws, and parts at rest read once |
| `linux/lib/media.py` | Clips cut without encoding, movies without room for temporary files, and Ctrl-C |
| `linux/lib/studio/dialogue.py` | Piper, the language of a line, and voices in the receipt |
| `linux/lib/studio/edit_log.py` | New. The log of what an edit changed |
| `linux/lib/studio/letters.py` | Damaged fonts do not stop a title |
| `linux/lib/studio/opengl.py` | The movie encoder is settled before the first frame |
| `linux/lib/studio/piper.py` | New. Two Piper voices, their hashes and licences |
| `linux/lib/studio/quality.py` | The plan names the encoder |
| `linux/main.py` | Flicker, the edit log and a line about the Windows GPU |
| `linux/native/bend.cpp` | Sculptures are laid out with less repeated work |
| `linux/run.sh` | Help for the new settings and flicker |
| `linux/tests/test_bridge.py` | New. Tests of the threads that save PNGs |
| `linux/tests/test_edit_log.py` | New. Tests of the edit log |
| `linux/tests/test_encode.py` | Tests of movies that stop, wait or are refused |
| `linux/tests/test_encoders.py` | New. Tests of the choice of the encoder |
| `linux/tests/test_film.py` | New. Tests of films drawn on two devices |
| `linux/tests/test_flatten.py` | Tests of shared corners |
| `linux/tests/test_flicker.py` | New. Tests of the flicker measure |
| `linux/tests/test_fork.py` | New. Tests of these notes, of this table and of the import numbers |
| `linux/tests/test_gl.py` | Tests of the choice of the device |
| `linux/tests/test_lagged_memory.py` | New. Tests of poses and walks that are kept |
| `linux/tests/test_laid.py` | New. Tests of laying out sculptures |
| `linux/tests/test_letters.py` | Tests of damaged fonts |
| `linux/tests/test_lifelike.py` | Test of skin that faces the eye |
| `linux/tests/test_linux.py` | Tests of the start without execute permission, MCP plans and shadows |
| `linux/tests/test_models.py` | Tests of damaged and unusual model files |
| `linux/tests/test_names.py` | New. Test that no Linux file hides one the shared code needs |
| `linux/tests/test_once_for.py` | New. Tests of what is worked out once |
| `linux/tests/test_one_core.py` | Every file is searched, and each exception is named |
| `linux/tests/test_piper.py` | New. Tests of spoken lines |
| `linux/tests/test_places.py` | The words about figures from pictures |
| `linux/tests/test_sculpt.py` | Test of a figure from a picture |
| `linux/tests/test_steady_blend.py` | New. Tests of even poses |
| `linux/tests/test_turns.py` | New. Tests of turns shared out over a limb |
| `linux/tests/test_update.py` | New. Test that nothing looks for a release by itself |
| `mac/studio/bones.py` | What hangs looks back on moments that are worked out once |
| `mac/studio/closer.py` | A film drawn with even poses can be looked at closely |
| `mac/studio/crew.py` | A job ends without waiting for its helpers |
| `mac/studio/dialogue.py` | Places where Linux chooses a voice by the language of a line |
| `mac/studio/fbx.py` | Limits for files that unpack to far more, and damaged ones |
| `mac/studio/figures.py` | The words about figures on Linux |
| `mac/studio/film.py` | One encoder for a film, what drew each piece, voices in the record, file names with raised digits, and even poses |
| `mac/studio/flatten.py` | Corners that share a vertex are packed once, with the same rows, and answers kept for parts at rest |
| `mac/studio/found.py` | Damaged numbers count as a damaged file |
| `mac/studio/gltf.py` | One note for all custom attributes of instances |
| `mac/studio/machine.py` | A share of memory for what each process keeps |
| `mac/studio/model.py` | Polygons of many corners, limits for copies, and points of turned models |
| `mac/studio/models.py` | Limits for copies, sizes of turned models and import numbers above embwl0x's |
| `mac/studio/moves.py` | Even poses when asked, and the walks of a crowd are kept |
| `mac/studio/paint.py` | More kinds of pictures, 32-bit and BC5 ones, and maps one pixel wide |
| `mac/studio/reel.py` | Each frame says what drew it |
| `mac/studio/render.py` | The plan says when poses are even |
| `mac/studio/sound.py` | The language of a line, and voices in the receipt |
| `mac/studio/update.py` | The commands never look for a newer release by themselves |
| `run.sh` | Starts without the permission to execute linux/run.sh |
| `tools/package-linux.sh` | Packs LINUX-PORT.md |

## Taking over a new version

1. Fetch embwl0x's `main`, write down its commit and list every commit since the one named at the top of this page. Read them as data. Take only what is merged there.
2. Merge exactly that commit. Do not rebase or rewrite what is published.
3. Where both sides solve the same thing, theirs is the default. Keep ours only for what theirs provably leaves open, and say so in the commit.
4. **Raise the import numbers in `reader()` in [mac/studio/models.py](mac/studio/models.py).** The number for glTF on Linux, the one for glTF on the Mac and the one for other files must each be higher than the last one here **and** than the one in embwl0x's version. A model that was read once is kept with the number of its reader. With a number used before, an old and different reading of the file stays in use and nothing says so. A merge without a conflict does not check this.
5. Go through new network calls and downloads. Search what came in, for example with `git diff OLD NEW | grep -nE '^\+.*(https?://|urllib|urlopen|http\.client|socket\.|curl|wget|URLSession)'`. For each one say what starts it, where it goes and what it sends. Nothing may go out without a command of the person. Whatever is downloaded and run needs a fixed version and a hash.
6. Keep `LOOKS = False`, and the rule that only the places in `linux/tests/test_one_core.py` may use more than one core.
7. Run the full tests. Compare a few pictures and the peak memory before and after. Make a short film on the CPU and one on a GPU and read it back.
8. Mark each changed file near its top, as in the others: `Modified DATE by qxp1X, unofficial Linux work: what`. Licences ask for that. Bring the commit at the top of this page and the tables up to date. `linux/tests/test_fork.py` finds a file without its mark, a gap in the table and an import number that is too low.

## Licences

The terms of Nick's work are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md). The rest of the engine is under the terms of [LICENSE](LICENSE) and [NOTICE](NOTICE), and so is what this fork adds. FFmpeg, which `./run.sh setup` downloads, Piper and eSpeak NG are separate programs under the GPL. This repository contains none of them and no voice.
