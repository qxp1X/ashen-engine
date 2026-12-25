"""Small shell scripts that answer like FFmpeg, for the tests of movies. No test here needs or touches a graphics card.

A stand-in is asked for its version, its encoders, a movie and the packets of a movie. For the movie it does what the
test says: `last` is the file to write, and raw frames in it count as packets when encode.py checks the movie.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
WHOLE = '/bin/cat >"$last"'  # a movie with every frame
NOISE = '/usr/bin/yes "a warning about this frame" | /usr/bin/head -n {} >&2; '  # 27 bytes a line

SCRIPT = """#!/bin/sh
echo "$*" >>"{folder}/log"
case "$*" in
-version) echo "ffmpeg version {version} Copyright (c) the FFmpeg developers"; exit;;
*-encoders) echo "{listing}"; exit;;
esac
for last; do
    case "$before" in -s) size=$last;; -framerate) rate=$last;; -c:v) encoder=$last;; -i) input=$last;; esac
    before=$last
done
case "$*" in
*framecrc*)
    read -r wide high rate codec <"$input.shape"
    echo "#tb 0: 1/$rate"
    echo "#codec_id 0: $codec"
    echo "#dimensions 0: ${{wide}}x$high"
    count=$(($(/usr/bin/wc -c <"$input") / (wide*high*3))) k=0
    while [ $k -lt $count ]; do echo "0, $k, $k, 1, 99, 0x0"; k=$((k+1)); done;;
*)
    case "$encoder" in *264*) codec=h264;; prores*) codec=prores;; *) codec=hevc;; esac
    echo "${{size%x*}} ${{size#*x}} $rate $codec" >"$last.shape"
    {body};;
esac
"""


def script(folder, body=WHOLE, version="7.0", encoders="libx264"):
    """An FFmpeg in a folder of its own. Its log names every call."""
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "ffmpeg"
    listing = "".join(f" V....D {e:20} words\n" for e in encoders.split())
    exe.write_text(SCRIPT.format(folder=folder, version=version, listing=listing, body=body))
    exe.chmod(0o755)
    return str(exe)
