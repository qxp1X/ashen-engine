# About this Linux fork

This is an unofficial community fork for Linux and WSL2, published at <https://github.com/qxp1X/ashen-engine>. It builds on [embwl0x/ashen-engine](https://github.com/embwl0x/ashen-engine) at commit `c5c54830`, which is Studio City 1.12 and seven later pull requests. That is an independent fork of [Nick's Ashen Engine](https://github.com/nkieswetter/ashen-engine). Neither of them is affiliated with this fork or endorses it. Report problems with what is listed here in [the issues of this fork](https://github.com/qxp1X/ashen-engine/issues), not to them.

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
| Movies on an NVIDIA card, when asked | [Guide](LINUX.md#movies-on-an-nvidia-card) |
| `./run.sh flicker` | [Guide](LINUX.md#flicker) |
| A log of what each edit changed | [Guide](LINUX.md#what-an-edit-changed) |
| Two Piper voices, English and Czech | [Guide](LINUX.md#piper) |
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

## Taking over a new version

1. Fetch embwl0x's `main`, write down its commit and list every commit since the one named at the top of this page. Read them as data. Take only what is merged there.
2. Merge exactly that commit. Do not rebase or rewrite what is published.
3. Where both sides solve the same thing, theirs is the default. Keep ours only for what theirs provably leaves open, and say so in the commit.
4. **Raise the import numbers in `reader()` in [mac/studio/models.py](mac/studio/models.py).** The number for glTF on Linux, the one for glTF on the Mac and the one for other files must each be higher than the last one here **and** than the one in embwl0x's version. A model that was read once is kept with the number of its reader. With a number used before, an old and different reading of the file stays in use and nothing says so. A merge without a conflict does not check this.
5. Keep `LOOKS = False`, and the rule that only the places in `linux/tests/test_one_core.py` may use more than one core.
6. Run the full tests. Compare a few pictures and the peak memory before and after. Make a short film on the CPU and one on a GPU and read it back.
7. Bring the commit at the top of this page and the tables up to date.

## Licences

The terms of Nick's work are in the [Core notices](Ashen%20Core/NOTICES.md) and [Bridge notices](Ashen%20Bridge/NOTICES.md). The rest of the engine is under the terms of [LICENSE](LICENSE) and [NOTICE](NOTICE), and so is what this fork adds. FFmpeg, which `./run.sh setup` downloads, Piper and eSpeak NG are separate programs under the GPL. This repository contains none of them and no voice.
