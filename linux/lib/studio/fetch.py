"""Fetch a finished picture from the graphics card while the next one is already being drawn.

Reading a framebuffer waits until the card has drawn everything asked of it, and meanwhile
nobody prepares the next frame. Here the card copies the picture into a buffer of its own
once it is done, and only whoever wants the pixels waits for that. The copy has four bytes
a pixel, which cards write by themselves. With three, Mesa waits and converts on the processor.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import ctypes
from functools import cache

import numpy as np

from gl import LIBRARIES

HEAVY = 256 << 20  # bytes of geometry in one frame. Past that the next frame waits, for the card holds both


@cache
def _flush():
    """glFlush, which ModernGL leaves out: start on what was asked for. Without it the card may wait for more."""
    return ctypes.CDLL(LIBRARIES["libgl"]).glFlush


class Fetch:
    """Call it with a framebuffer of the renderer's size for a function that gives its pixels, top-down RGB8."""

    def __init__(self, ctx, size, keep, lock):
        self.ctx, self.size, self.keep, self.lock = ctx, size, keep, lock
        self.spare, self.raw = [], None  # buffers nobody waits for, and room for one picture as it arrives
        self.sent = 0  # bytes of geometry since the last frame

    def __call__(self, framebuffer):
        width, height = self.size
        buffer = self.spare.pop() if self.spare else self.keep(self.ctx.buffer(reserve=4*width*height, dynamic=True))
        framebuffer.read_into(buffer, components=4, alignment=1)
        _flush()()
        found = []

        def pixels():
            with self.lock:
                if not found:
                    found.append(self.receive(buffer))
                    self.spare.append(buffer)
                return found[0]

        if self.sent > HEAVY:
            pixels()
        self.sent = 0
        return pixels

    def receive(self, buffer):
        width, height = self.size
        if self.raw is None:
            self.raw = np.empty((height, width, 4), np.uint8)
        self.ctx.__enter__()  # another renderer may have drawn since. Its own next call asks for its context again
        buffer.read_into(self.raw)
        out = np.empty((height, width, 3), np.uint8)
        for k in range(3):
            out[..., k] = self.raw[::-1, :, k]
        return out
