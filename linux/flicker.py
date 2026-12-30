"""Measure how much a movie flickers, because still pictures cannot show it. Run ./run.sh flicker MOVIE.

Every pixel is compared with the middle between the frames before and after it. What stands still or changes
steadily counts nothing, what jumps and comes back counts most. All numbers are levels of brightness from 0
to 255, scaled so that plain noise gives about 0.8 of its own standard deviation. The answer is one line of JSON:

    flicker   average over the picture and the movie
    high      what only one pixel in a thousand exceeds. Small bright dots show here
    band      the worst of 16 strips across the picture, by its average brightness. Noise cancels out there,
              so it shows light that pumps fast
    worst     the three worst squares of 32 pixels, as left, top, right and bottom
    jumps     seconds at which the whole picture or its worst square stands out from the half second before
              and after, up to 20. Usually cuts, flashes and moves of a few frames. Longer motion is not a
              jump. more_jumps counts the rest
    worst_second   the second that flickers most: its usual flicker over the picture and when. square is the same
              for the worst square of 32 pixels, which can be at another time. No time without flicker
    passed    whether everything keeps to the limits, null without a limit
    warning   what FFmpeg complained about, if it did. The movie may be damaged or cut short

One frame in twenty is left out of the first four, those that jump most, because every cut spoils two. No limit
sees a flash that rare. It shows under jumps, unless it is so small or faint that it adds less than 1 to the
average of its square, or something moves as much at that time.

Flicker for a second or two of a long movie is left out of the first four as well. It shows under worst_second,
and shorter than about half a second under jumps. A cut or one flash does not count in worst_second. Smooth motion
counts a little, in square the more the faster it is. So take these limits from an accepted version too.
What flickers while it crosses a square in less than about half a second mostly gets lost in square as well.
Each limit watches one number: --limit flicker, --band-limit band, --second-limit worst_second and --square-limit
its square. None of them watches jumps.

Light that pumps slowly hardly shows, because it changes almost steadily from one frame to the next. At 60 frames
a second, 3 pulses a second count about a hundredth of 30. The same light gives another number at another rate.

Motion that speeds up, turns or uncovers something counts too, and so do grain and compression. Compare versions
of the same movie at the same size, frame rate and encoder, and take a limit from a version that somebody has
watched and accepted. The numbers of two different movies say nothing about each other.

Every square is remembered for every frame. That takes about 30 MB for a minute of 1920x1080 at 60 frames a
second and 120 MB at 3840x2160. Measure long movies in parts.

./run.sh agent watch says where a person would notice flicker, following each place as it moves. It has no numbers to
compare. This tool gives numbers for two versions of a movie and an exit code for a test.
"""
# Added 2026-12-28 by qxp1X, unofficial Linux work.
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

CELL = 32  # pixels along the side of a square that is searched for the worst place
BANDS = 16  # strips across the picture. Their average brightness hides noise and shows pumping light
SPARE = 20  # one frame in so many is left out, those that jump most. Every cut spoils two
WHITE = 219  # codes between black and white in the brightness of a movie
JUMPS = 20  # moments that the answer lists
AROUND = .5  # seconds before and after a frame that say what is usual there. Time and not frames, so that a move
             # counts as motion after the same time at every rate
FEWEST = 8  # frames before and after it at low rates, more than a cut or a short flash spoils
TOGETHER = 1024  # columns that are sorted at a time, so that a long movie is not copied as a whole
SAID = 500  # letters of a message from FFmpeg. It names the cause first


def _header(words):
    """Width, height and frame rate from the first line that FFmpeg sends."""
    values = {word[0]: word[1:] for word in words}
    try:
        top, _, bottom = values["F"].partition(":")
        found = int(values["W"]), int(values["H"]), int(top)/int(bottom)
    except (KeyError, ValueError, ZeroDivisionError):
        found = 0, 0, 0
    if min(found) <= 0:
        raise ValueError("FFmpeg sent no usable size or frame rate")
    return found


def frames(exe, movie, notes=None):
    """Yield the frame rate once, then the stored brightness of each frame as (height, width) bytes.

    What FFmpeg complained about although it finished is added to the list notes at the end.
    """
    command = [exe, "-nostdin", "-v", "error", "-i", str(movie), "-map", "0:v:0", "-fps_mode", "passthrough",
               "-vf", "scale=out_range=tv,format=yuv420p", "-f", "yuv4mpegpipe", "-"]
    with tempfile.TemporaryFile() as said:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=said)
        try:
            head = process.stdout.readline().decode("ascii", "replace").split()
            if head[:1] == ["YUV4MPEG2"]:
                width, height, fps = _header(head[1:])
                yield fps
                luma, colour = width*height, 2*((width+1)//2)*((height+1)//2)
                while process.stdout.readline().startswith(b"FRAME"):
                    data = process.stdout.read(luma+colour)
                    if len(data) != luma+colour:
                        break
                    yield np.frombuffer(data, np.uint8, luma).reshape(height, width)
            process.stdout.close()
            failed = process.wait()
            said.seek(0)
            # Name the movie without its folder.
            text = said.read().decode(errors="replace").replace(str(movie), movie.name).strip()[:SAID]
            if failed:
                raise ValueError(f"FFmpeg could not read {movie.name}. {text}".strip())
            if text and notes is not None:
                notes.append(text)
        finally:
            process.kill()  # does nothing once it has ended
            process.wait()


def steady(values):
    """The average over time without the frames that jump most, for each column on its own."""
    keep = len(values)-len(values)//SPARE
    found = []
    for first in range(0, np.size(values[0]), TOGETHER):
        part = np.array([np.ravel(row)[first:first+TOGETHER] for row in values])
        part.sort(axis=0)
        found.append(part[:keep].mean(axis=0, dtype=np.float64))
    return np.concatenate(found)


def _reach(fps):
    """Frames before and after a frame that say what is usual there."""
    return max(FEWEST, round(AROUND*fps))


def usual(values, fps):
    """The median of the frames around each one, which cuts and short flashes do not move.

    The median of the whole movie would be nothing if most of it stands still, and all later motion would stand
    out. Near its ends, and in a short movie, the frames that there are decide.
    """
    reach = _reach(fps)
    return np.array([np.median(values[max(0, i-reach):i+reach+1]) for i in range(len(values))])


def standing_out(values, around):
    """How far each value is above what stands out: 1, or four times the usual around it. Above 1 it does."""
    return np.asarray(values)/np.maximum(1, 4*around)


def worst_square(cells, fps):
    """The square with the highest usual flicker in any second: value, frame and square.

    Motion crosses a square and is gone, while flicker stays. So each square has its own median.
    """
    reach, best = _reach(fps), (0., 0, 0)
    for middle in sorted({*range(0, len(cells), reach//4), len(cells)-1}):
        found = np.median(np.array(cells[max(0, middle-reach):middle+reach+1]), axis=0)
        index = int(np.argmax(found))
        if found[index] > best[0]:
            best = float(found[index]), middle, index
    return best


def measure(pictures, fps):
    """Numbers for a run of (height, width) uint8 pictures at a steady rate."""
    unit = 255/WHITE/np.sqrt(6)
    before = now = shape = None
    means, highs, cells, bands = [], [], [], []
    for picture in pictures:
        after = picture.astype(np.int16)
        if shape is None:
            shape = height, width = after.shape
            rows, columns = np.arange(0, height, CELL), np.arange(0, width, CELL)
            area = np.outer(np.diff(rows, append=height), np.diff(columns, append=width))
            count = min(BANDS, height)
            edges = np.arange(count)*height//count
            strip = np.diff(edges, append=height)*width
        elif after.shape != shape:
            raise ValueError("The size of the picture changes in the middle of the movie")
        if before is not None:
            jump = before-2*now+after
            # Signed, so that noise in a band cancels out and only its light as a whole is left.
            bands.append(np.abs(np.add.reduceat(jump.sum(axis=1, dtype=np.int64), edges))/strip*unit)
            np.abs(jump, out=jump)
            sums = np.add.reduceat(np.add.reduceat(jump, rows, axis=0, dtype=np.int64), columns, axis=1)
            cells.append((sums/area*unit).astype(np.float32).ravel())
            means.append(sums.sum()/jump.size*unit)
            total = np.cumsum(np.bincount(jump.ravel(), minlength=511))
            highs.append(np.searchsorted(total, .999*jump.size)*unit)
        before, now = now, after
    if not means:
        raise ValueError("Flicker needs a movie of at least three frames")
    # Frames that stand out are more often a cut or a flash than flicker. Say when, so that somebody can look.
    # A small flash is lost in the average of the picture, but not in its square.
    around, peaks = usual(means, fps), [row.max() for row in cells]
    force = np.maximum(standing_out(means, around), standing_out(peaks, usual(peaks, fps)))
    order = np.argsort(-force, kind="stable")
    loud = [int(i) for i in order if force[i] > 1]
    second, (square, moment, place) = int(np.argmax(around)), worst_square(cells, fps)
    cells, bands = steady(cells), steady(bands)

    def box(index):
        y, x = rows[index//len(columns)], columns[index % len(columns)]
        return [int(x), int(y), int(min(x+CELL, width)), int(min(y+CELL, height))]
    worst = [dict(box=box(index), flicker=round(float(cells[index]), 3))
             for index in np.argsort(-cells, kind="stable")[:3] if cells[index] > 0]
    band = int(np.argmax(bands))
    result = dict(frames=len(means)+2, fps=round(fps, 3), size=[width, height],
                  flicker=round(float(steady(means)[0]), 3), high=round(float(steady(highs)[0]), 3),
                  band=dict(rows=[int(edges[band]), int(edges[band]+strip[band]//width)],
                            flicker=round(float(bands[band]), 3)),
                  worst=worst,
                  worst_second=dict(flicker=round(float(around[second]), 3),
                                    at=round((second+1)/fps, 3) if around[second] else None,
                                    square=dict(flicker=round(square, 3), at=round((moment+1)/fps, 3) if square else None,
                                                box=box(place) if square else None)),
                  jumps=[round((i+1)/fps, 3) for i in sorted(loud[:JUMPS])])
    if len(loud) > JUMPS:
        result["more_jumps"] = len(loud)-JUMPS
    return result


def main(argv):
    from encode import ffmpeg
    parser = argparse.ArgumentParser(prog="./run.sh flicker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("movie", type=Path)
    for name, what in (("--limit", "flicker, the average of the movie,"), ("--band-limit", "the flicker of the worst band"),
                       ("--second-limit", "the flicker of the worst second"),
                       ("--square-limit", "the flicker of the worst square in its worst second")):
        parser.add_argument(name, type=float, metavar="N", help=f"Exit with 1 if {what} is higher")
    args = parser.parse_args(argv)
    if not args.movie.is_file():
        parser.error(f"No movie at {args.movie}")
    notes = []
    try:
        pictures = frames(ffmpeg(), args.movie.resolve(), notes)
        result = measure(pictures, next(pictures, 0))
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": " ".join([str(exc), *notes])}), file=sys.stderr)
        return 2
    if notes:
        result["warning"] = notes[0]
    second = result["worst_second"]
    checks = [found <= limit for found, limit in (
        (result["flicker"], args.limit), (result["band"]["flicker"], args.band_limit),
        (second["flicker"], args.second_limit), (second["square"]["flicker"], args.square_limit)) if limit is not None]
    result["passed"] = all(checks) if checks else None
    print(json.dumps(result, separators=(",", ":")))
    return 1 if result["passed"] is False else 0
