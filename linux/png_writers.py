"""Save the PNGs of a Bridge flight on other threads while the next frame is drawn.

Compressing a 1080p PNG takes several times as long as drawing the frame on a GPU, and
the original Core renderer does one after the other. The Mac launcher already overlaps
the two. Core's own save_png still writes every file here, so names and bytes stay the
same, unless compressed() takes its place. Pillow compresses without holding Python's
global lock, so threads are enough.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
from time import perf_counter

from PIL import Image

LIMIT = 16  # the most threads to ask for
SPARE = 2  # frames that may wait in memory besides one per thread


class NotSaved(RuntimeError):
    """A PNG could not be written, so the take is not complete."""


def default():
    """Up to four threads. If this process may use several processors, one stays free for drawing."""
    return min(4, max(1, (os.process_cpu_count() or 1) - 1))


def compressed(level):
    """Core's save_png with another zlib level. The pixels are the same, the bytes are not."""
    def save(path, rgb):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as temporary:
            name = temporary.name
        try:
            Image.fromarray(rgb).save(name, format="PNG", compress_level=level)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    return save


class Writers:
    """Within the with block, module.save_png hands a frame to a thread and returns.

    When count + SPARE frames are unfinished it waits for the oldest one, so memory stays
    bounded. The block ends when every file is written. An error in a thread is raised at one
    of the next frames, at the latest at the end of the block. Frames still waiting are then dropped.
    level None leaves the files to the module's own save_png.
    """
    def __init__(self, module, count, level=None):
        self.module, self.original, self.count = module, module.save_png, count
        self.save_file = self.original if level is None else compressed(level)
        self.seconds = []  # writing time of each frame, in the order of the frames
        self.unfinished = deque()

    def __enter__(self):
        self.pool = ThreadPoolExecutor(self.count, thread_name_prefix="png")
        self.module.save_png = self.save
        return self

    def __exit__(self, kind, *_):
        self.module.save_png = self.original
        try:
            while kind is None and self.unfinished:
                self.finish()
        finally:
            # Files being written are completed, so no thread or temporary file is left behind.
            self.pool.shutdown(cancel_futures=True)

    def write(self, path, rgb):
        start = perf_counter()
        self.save_file(path, rgb)
        return perf_counter() - start

    def finish(self):
        path, job = self.unfinished.popleft()
        try:
            self.seconds.append(job.result())
        except OSError as exc:
            raise NotSaved(f"Could not save {path.name}: {exc.strerror or exc}. This take is incomplete.") from exc

    def save(self, path, rgb):
        while self.unfinished and (len(self.unfinished) >= self.count + SPARE or self.unfinished[0][1].done()):
            self.finish()
        self.unfinished.append((path, self.pool.submit(self.write, path, rgb)))
