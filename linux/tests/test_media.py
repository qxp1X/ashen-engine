"""Joining movies with sound when FFmpeg has a lot to say, stops early or gets bad sound.

A stand-in complains and then hands over to the real FFmpeg, so a movie that comes out is a real one.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import signal
import sys
from threading import Thread, get_ident
from time import monotonic, sleep
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode
import media
from test_encode import FPS, FRAMES, HEIGHT, WIDTH, Fresh, moving

LIMIT = 30  # seconds until a join counts as stuck
NOISE = '/usr/bin/yes "a warning about this packet" | /usr/bin/head -n 11000 >&2'  # 300 kB, a pipe holds 64


@contextmanager
def limit(seconds, what):
    """Stop what takes longer, so that a hang fails the test and not the whole run."""
    def stop(*_):
        raise TimeoutError(f"{what} still hangs after {seconds} seconds")
    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class Joins(Fresh):
    def setUp(self):
        super().setUp()
        self.real = encode.ffmpeg()
        self.movie = encode.write(self.folder / "silent.mp4", moving(), FPS, WIDTH, HEIGHT, encoder="libx264")
        self.whole = self.folder / "whole.mp4"
        seconds = np.arange(48000*FRAMES//FPS)/48000
        self.sound = np.repeat(.3*np.sin(2*np.pi*440*seconds)[:, None], 2, axis=1).astype("f4")
        self.assertGreater(self.sound.nbytes, 4 << 16)  # far more than a pipe holds

    def join(self, body=None, sound=None):
        """Join through a stand-in that runs body when it is to read sound. Gives up after LIMIT seconds."""
        if body:
            folder = self.folder / "stand-in"
            folder.mkdir(exist_ok=True)
            exe = folder / "ffmpeg"
            exe.write_text(f'#!/bin/sh\ncase " $* " in *" pipe:0 "*)\n{body}\n;; esac\nexec {shlex.quote(self.real)} "$@"\n')
            exe.chmod(0o755)
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
        with limit(LIMIT, "join()"):
            media.join([self.movie], self.whole, self.sound if sound is None else sound)

    def nothing_left(self):
        self.assertEqual([p.name for p in self.folder.iterdir() if p.name.startswith((".media-", "whole"))], [])

    def test_many_warnings_do_not_block_the_sound(self):
        self.join(NOISE)
        self.assertEqual(media.info(self.whole), {**media.info(self.movie), "sound": True})
        heard = media.sound(self.whole)
        self.assertAlmostEqual(len(heard), len(self.sound), delta=2048)
        self.assertAlmostEqual(float(heard[4800:-4800].std()), float(self.sound.std()), delta=.01)

    def test_the_last_words_after_many_warnings_are_the_reason(self):
        with self.assertRaisesRegex(RuntimeError, "^FFmpeg could not join these movies. ") as caught:
            self.join(NOISE + '\n/bin/cat >/dev/null\necho "the real cause" >&2\nexit 1')
        self.assertTrue(str(caught.exception).endswith("this packet\nthe real cause"), caught.exception)
        self.assertLess(len(str(caught.exception)), 400)
        self.nothing_left()

    def test_an_ffmpeg_that_stops_reading_says_why(self):
        """Also when there is more sound left than a pipe holds. That is a broken pipe, which tells nobody anything."""
        for sound in (self.sound, [self.sound[:9600], self.sound[9600:]], self.sound[:500]):
            with self.assertRaisesRegex(RuntimeError, "^FFmpeg could not join these movies. no room$"):
                self.join('echo "no room" >&2\nexit 1', sound)
            self.nothing_left()

    def test_a_full_disk_is_named_when_nothing_can_be_written_at_all(self):
        """Temporary files are often on the disk that is full. The reason must not need one."""
        full = """trap "" XFSZ; ulimit -f 0\necho "No space left on device" >&2\nexit 1"""
        for sound in (self.sound, self.sound[:500]):
            with self.assertRaisesRegex(RuntimeError, "could not join these movies. No space left on device$"):
                self.join(full, sound)
            self.nothing_left()

    def test_a_broken_pipe_of_the_sound_itself_does_not_wait_for_ffmpeg(self):
        """Sound may come from another program that is gone. FFmpeg still waits for more, so its input has to be closed."""
        def sound(first):
            yield self.sound[:first]
            raise BrokenPipeError
        for body in (None, '/bin/cat >/dev/null'):
            for first in (500, 9600):  # fits in the buffer, and does not
                with self.subTest(body=body, first=first):
                    with self.assertRaisesRegex(RuntimeError, "could not join these movies. It stopped before it had all of the sound.$"):
                        self.join(body, sound(first))
                    self.nothing_left()

    def test_errors_and_ctrl_c_in_the_sound_come_through(self):
        """Before the first block or after it. FFmpeg is ended and not left waiting."""
        def sound(first, problem):
            if first:
                yield self.sound[:first]
            raise problem
        for problem in (OSError("no such sound"), KeyboardInterrupt()):
            for first in (0, 500, 9600):
                with self.subTest(problem=problem, first=first):
                    with self.assertRaises(type(problem)) as caught:
                        self.join('/bin/cat >/dev/null', sound(first, problem))
                    self.assertIs(caught.exception, problem)
                    self.nothing_left()

    def test_ctrl_c_ends_an_ffmpeg_that_finishes_its_file(self):
        """It goes on for ten seconds: with all of the sound, without wanting more, or without reading while more is sent."""
        note, main, sent = self.folder / "pid", get_ident(), []

        def interrupt():
            while not (note.is_file() and note.read_text().endswith("\n")):
                sleep(.02)
            sleep(.5)  # join() waits for FFmpeg by now
            sent.append(monotonic())
            signal.pthread_kill(main, signal.SIGINT)

        # A process started in the background of a script may ignore Ctrl-C.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        for name, reads in (("has all of the sound", "/bin/cat >/dev/null"), ("stopped reading", "exec <&-"), ("never reads", ":")):
            with self.subTest(name):
                note.unlink(missing_ok=True)
                hand = Thread(target=interrupt, daemon=True)
                hand.start()
                with self.assertRaises(KeyboardInterrupt):
                    self.join(f'{reads}\nfor last; do :; done\necho half >"$last"\necho $$ >{shlex.quote(str(note))}\nexec /bin/sleep 10')
                self.assertLess(monotonic()-sent.pop(), 3)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(note.read_text()), 0)
                self.nothing_left()

    def test_a_movie_without_all_of_its_sound_is_not_published(self):
        with self.assertRaisesRegex(RuntimeError, "could not join these movies. It stopped before it had all of the sound.$"):
            self.join('for last; do :; done\necho movie >"$last"\nexit 0')
        self.nothing_left()

    def test_bad_sound_ends_ffmpeg(self):
        for sound in ([np.zeros(9600)], [self.sound[:9600], np.zeros(9600)]):
            with self.assertRaisesRegex(ValueError, "two channels"):
                self.join(sound=sound)
            self.nothing_left()


if __name__ == "__main__":
    unittest.main()
