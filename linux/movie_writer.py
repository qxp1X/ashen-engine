"""Hand the frames of a movie to FFmpeg while the next one is drawn.

A thread takes the frames from a short queue and passes them to encode.write, so drawing and encoding
overlap, and there is one place that starts FFmpeg, watches over it, checks its movie and publishes it.

Every way out ends FFmpeg and its thread and leaves no part of a movie.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import suppress
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic

import encode

WAITING = 4  # finished frames held for FFmpeg, 6.2 MB each at 1080p, with the one it is reading


class Dropped(Exception):
    """Ends encode.write from inside when the drawing has failed. It then ends FFmpeg."""


class Feed:
    """Within the with block, put() queues a frame for FFmpeg and returns.

    When `waiting` frames are held it waits until FFmpeg has taken one, so memory stays bounded.
    The block ends when the movie is in its place. If FFmpeg fails, one of the next frames
    raises the error of encode.write, at the latest the end of the block.

    The queues are SimpleQueues, without a lock that an interrupt could leave closed. `room`
    holds one True for every frame that may still come and a None once the thread has ended.
    """
    def __init__(self, destination, fps, size, encoder=None, codec="h264", waiting=WAITING):
        encode.check_size(*size)
        self.destination, self.fps, self.size, self.encoder, self.codec = destination, fps, size, encoder, codec
        self.waiting = waiting
        self.watch = self.staging = self.error = None
        self.dropped = False
        self.queue, self.room = SimpleQueue(), SimpleQueue()
        # An FFmpeg that not even a kill can end, on a dead network drive for one, must not hold the launcher.
        self.thread = Thread(target=self.encode, name="movie", daemon=True)

    def __enter__(self):
        try:
            self.thread.start()
            self.take_room()  # FFmpeg runs from here on
        except BaseException:
            self.drop()
            raise
        return self

    def __exit__(self, kind, *_):
        if kind is not None:
            self.drop()
            return
        try:
            self.queue.put(None)
            while self.progress():
                pass
            self.thread.join()
            if self.error:
                self.fail()
        except BaseException:
            self.drop()
            raise

    # In the thread

    def encode(self):
        try:
            encode.write(self.destination, self.frames(), self.fps, *self.size, self.codec, self.encoder, started=self.started)
        except BaseException as exc:
            self.error = exc
        finally:
            self.room.put(None)

    def started(self, watch, staging):
        self.watch, self.staging = watch, staging.resolve()
        for _ in range(self.waiting + 1):  # one of them says that FFmpeg runs
            self.room.put(True)

    def frames(self):
        while True:
            rgb = self.queue.get()
            if self.dropped:
                raise Dropped
            if rgb is None:
                return
            self.seen(rgb)
            yield rgb
            del rgb
            self.room.put(True)

    def seen(self, rgb):
        """A frame just before FFmpeg gets it."""

    # In the drawing thread

    def put(self, rgb):
        self.take_room()
        self.queue.put(rgb)

    def take_room(self):
        if not self.progress():
            self.thread.join()
            self.fail()

    def progress(self):
        """Wait until FFmpeg has started or taken a frame (True) or its thread has ended (None)."""
        while True:
            with suppress(Empty):
                return self.room.get(timeout=1)
            # encode.write ends an FFmpeg that stands still, and then its thread ends. Unless the kill does nothing.
            if self.watch and self.watch.over and monotonic() - self.watch.over > encode.PATIENCE:
                self.error = self.watch.problem()
                self.fail()

    def fail(self):
        raise self.error

    def drop(self):
        """End FFmpeg and the thread. No part of the movie stays, and no whole one that nobody waited for."""
        self.dropped = True
        self.queue.put(None)
        if self.watch:
            self.watch.end()
        if self.thread.ident:
            self.thread.join(2*encode.PATIENCE)
            if not self.thread.is_alive() and not self.error:
                self.destination.unlink(missing_ok=True)
