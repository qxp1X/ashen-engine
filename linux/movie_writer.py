"""Hand the frames of a Bridge flight to FFmpeg while the next one is drawn, without PNGs.

A flight normally saves every frame as a PNG and reads them all again for the movie. Here
Core's save_png is replaced by a short queue. A thread takes the frames from it and passes
them to encode.write, so drawing and encoding overlap and the movie gets the very pixels
that the PNGs would hold. FFmpeg starts before the resource audit, which bars new processes.

Nothing waits without end: an FFmpeg that takes no frame for PATIENCE seconds is ended, and
every way out ends FFmpeg and its thread and leaves no part of a movie.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import suppress
from hashlib import sha256
from queue import Empty, SimpleQueue
import signal
import sys
from threading import Thread, current_thread, main_thread
from time import monotonic, perf_counter

import encode

WAITING = 4  # finished frames held for FFmpeg, 6.2 MB each at 1080p, with the one it is reading
PATIENCE = 300  # seconds without any progress of FFmpeg. libx264 needs under a second for a 1080p frame


class NotEncoded(RuntimeError):
    """FFmpeg did not write the movie, so the take is not complete."""


class Dropped(Exception):
    """Ends encode.write from inside when the drawing has failed. It then ends FFmpeg."""


class MovieWriter:
    """Within the with block, module.save_png queues a frame for FFmpeg and returns.

    When WAITING frames are held it waits until FFmpeg has taken one, so memory stays bounded.
    The block ends when the movie is in its place. If FFmpeg fails, one of the next frames
    raises NotEncoded, at the latest the end of the block.

    The queues are SimpleQueues, without a lock that an interrupt could leave closed. `room`
    holds one True for every frame that may still come and a None once the thread has ended.
    """
    def __init__(self, module, destination, fps, size, encoder):
        encode.check_size(*size)
        self.module, self.original = module, module.save_png
        self.destination, self.fps, self.size, self.encoder = destination, fps, size, encoder
        self.hashes = []  # SHA-256 of the RGB bytes of each frame, rows from the top
        self.finish_s = 0  # from the last frame to the movie in its place
        self.process = self.staging = self.error = None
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
        self.module.save_png = self.save
        return self

    def __exit__(self, kind, *_):
        self.module.save_png = self.original
        if kind is not None:
            self.drop()
            return
        start = perf_counter()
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
        self.finish_s = perf_counter() - start

    # In the thread

    def encode(self):
        try:
            encode.write(self.destination, self.frames(), self.fps, *self.size, encoder=self.encoder, started=self.started)
        except BaseException as exc:
            self.error = exc
        finally:
            self.room.put(None)

    def started(self, process, staging):
        self.process, self.staging = process, staging.resolve()
        for _ in range(WAITING + 1):  # one of them says that FFmpeg runs
            self.room.put(True)

    def frames(self):
        while True:
            rgb = self.queue.get()
            if self.dropped:
                raise Dropped
            if rgb is None:
                return
            self.hashes.append(sha256(rgb).hexdigest())
            yield rgb
            self.room.put(True)

    # In the drawing thread

    def save(self, path, rgb):
        """In place of Core's save_png. The path only names the frame."""
        self.take_room()
        self.queue.put(rgb)

    def take_room(self):
        if not self.progress():
            self.thread.join()
            self.fail()

    def progress(self):
        """Wait until FFmpeg has started or taken a frame (True) or its thread has ended (None)."""
        for _ in range(PATIENCE):  # counted, so that a suspended launcher does not wake up to a long wait
            with suppress(Empty):
                return self.room.get(timeout=1)
        self.drop()
        raise NotEncoded(f"FFmpeg made no progress with {self.encoder.name} for {PATIENCE} seconds and was ended. "
                         "This take is incomplete.")

    def fail(self):
        if isinstance(self.error, (OSError, RuntimeError, ValueError)):
            raise NotEncoded(f"{self.error}\nThis take is incomplete. It has neither a movie nor PNGs.") from self.error
        raise self.error

    def drop(self):
        """End FFmpeg and the thread. No part of the movie stays, and no whole one that nobody waited for."""
        self.dropped = True
        self.queue.put(None)
        if self.process:
            self.process.kill()
        if self.thread.ident:
            self.thread.join(2*encode.PATIENCE)
            if not self.thread.is_alive() and not self.error:
                self.destination.unlink(missing_ok=True)


class Stopped(BaseException):
    """Ctrl-C, SIGTERM or a closed terminal while a movie is written."""


class Stops:
    """After listen(), Ctrl-C, SIGTERM and SIGHUP unwind the with blocks and end in one line instead of a traceback."""
    def __init__(self):
        self.before, self.last = {}, None

    def listen(self):
        if current_thread() is not main_thread():
            return
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(number) != signal.SIG_IGN:  # as nohup and shells do for work in the background
                self.before[number] = signal.signal(number, self.stop)

    def stop(self, number, _):
        # One press reaches this process once, but people press twice. Let the first one tidy up.
        if self.last is None or monotonic() - self.last > 10:
            self.last = monotonic()
            raise Stopped(number)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        stopped = kind is not None and issubclass(kind, Stopped)
        for number, handler in self.before.items():
            # The process ends now. A second press must not turn that into a traceback.
            signal.signal(number, signal.SIG_IGN if stopped else handler)
        if stopped:
            try:
                print("\nStopped. This take is incomplete.", file=sys.stderr, flush=True)
            except OSError:  # the terminal is gone. Python would try again at its end and exit with 120
                sys.stderr = None
            raise SystemExit(128 + error.args[0]) from None
