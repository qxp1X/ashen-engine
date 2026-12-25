"""Hand the frames of a movie to FFmpeg while the next one is drawn.

A thread takes the frames from a short queue and passes them to encode.write, so drawing
and encoding overlap. Studio's encode.stream fills the queue of a Feed itself.

A Bridge flight normally saves every frame as a PNG and reads them all again for the movie.
Under a MovieWriter Core's save_png fills the queue instead, and the movie gets the very pixels
that the PNGs would hold. FFmpeg starts before the resource audit, which bars new processes.

Nothing waits without end: an FFmpeg that takes no frame and does no work for PATIENCE seconds
is ended, and every way out ends FFmpeg and its thread and leaves no part of a movie.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import suppress
from hashlib import sha256
from queue import Empty, SimpleQueue
import signal
import sys
from threading import Thread, current_thread, main_thread
from time import clock_gettime, monotonic, perf_counter

import encode

WAITING = 4  # finished frames held for FFmpeg, 6.2 MB each at 1080p, with the one it is reading
PATIENCE = 300  # seconds in which FFmpeg neither takes a frame nor uses the processor


class NotEncoded(RuntimeError):
    """FFmpeg did not write the movie, so the take is not complete."""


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

    def started(self, process, staging):
        self.process, self.staging = process, staging.resolve()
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
        quiet, worked = 0, None
        while quiet < PATIENCE:  # counted, so that a suspended launcher does not wake up to a long wait
            with suppress(Empty):
                return self.room.get(timeout=1)
            # The last frames of a large movie can take long. The processor time of FFmpeg says that it works on them.
            now = self.work()
            quiet, worked = quiet + 1 if now == worked else 1, now
        self.drop()
        self.stuck()

    def work(self):
        """The processor time of FFmpeg so far. Asked of its clock, for a flight's audit lets nobody open /proc."""
        with suppress(OSError):
            return self.process and clock_gettime(~self.process.pid << 3 | 2)

    def stuck(self):
        name = getattr(self.encoder, "name", self.encoder) or "its encoder"
        raise RuntimeError(f"FFmpeg made no progress with {name} for {PATIENCE} seconds and was ended.")

    def fail(self):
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


class MovieWriter(Feed):
    """Within the with block, module.save_png feeds FFmpeg. Its errors arrive as NotEncoded."""
    def __init__(self, module, destination, fps, size, encoder):
        super().__init__(destination, fps, size, encoder, waiting=WAITING)
        self.module, self.original = module, module.save_png
        self.hashes = []  # SHA-256 of the RGB bytes of each frame, rows from the top
        self.finish_s = 0  # from the last frame to the movie in its place

    def __enter__(self):
        super().__enter__()
        self.module.save_png = self.save
        return self

    def __exit__(self, *problem):
        self.module.save_png = self.original
        start = perf_counter()
        super().__exit__(*problem)
        self.finish_s = perf_counter() - start

    def seen(self, rgb):
        self.hashes.append(sha256(rgb).hexdigest())

    def save(self, path, rgb):
        """In place of Core's save_png. The path only names the frame."""
        self.put(rgb)

    def stuck(self):
        raise NotEncoded(f"FFmpeg made no progress with {self.encoder.name} for {PATIENCE} seconds and was ended. "
                         "This take is incomplete.")

    def fail(self):
        if isinstance(self.error, (OSError, RuntimeError, ValueError)):
            raise NotEncoded(f"{self.error}\nThis take is incomplete. It has neither a movie nor PNGs.") from self.error
        raise self.error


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
