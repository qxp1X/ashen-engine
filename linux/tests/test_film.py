"""How a film is put together from its pieces.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ashen_core import renderer
from studio import film

CPU = "llvmpipe (LLVM 21.1.8, 256 bits)"
CARD = "D3D12 (NVIDIA GeForce RTX 5060)"
SCENE = {"version": "1", "duration": .2, "camera": {"eye": [0, -4, 1], "target": [0, 0, .5]}, "light": {"direction": [1, -1, 1]}}


class Devices(unittest.TestCase):
    """A film that was stopped can go on with another device. All is drawn by Mesa's rasteriser here, only its name changes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)/"boxes"
        (self.folder/"pieces"/film.WORK).mkdir(parents=True)

    def film(self, **shots):
        shots = [{"name": name, "look": {"quality": "standard"}, "scene": {
            **SCENE, "materials": {"paint": {"color": color}}, "objects": {"box": {"shape": "box", "material": "paint"}}}} for name, color in shots.items()]
        return film.Film(self.folder, False, True, {"title": "Boxes", "sound": False, "shots": shots})

    def draw(self, one, pieces, device):
        """Draw some pieces with a device that says this is its name."""
        with patch.object(renderer.Renderer, "kind", property(lambda _: "cpu" if renderer.describe({"GL_RENDERER": device})[1] else "gpu")):
            film.drawn(one, pieces, *[lambda *_: None]*3)

    def finish(self, one):
        with patch.object(film, "noticed", return_value=([], [])):
            film.planned(one, [])
            return film.finish(one, one.timeline, {}, [], None)["found"]

    def test_the_renderer_knows_what_it_is(self):
        with renderer.Renderer(16, 16) as r:
            for name, kind in ((CPU, "cpu"), (CARD, "gpu")):
                with patch.dict(r._device, name=name):
                    self.assertEqual(r.kind, kind)

    def test_a_film_drawn_on_two_devices_says_so(self):
        one = self.film(first="#c04020", second="#2040c0")
        a, b = one.timeline
        self.draw(one, [a], CPU)
        self.draw(one, [b], CARD)
        self.assertTrue(a.good(one.sources) and b.good(one.sources))      # what is drawn stays drawn
        # A question about the film may not open a context.
        with patch.object(renderer, "create_standalone_context", side_effect=AssertionError("a context")):
            found = [f for f in self.finish(one) if f["id"] == "two devices"]
        self.assertEqual([(f["at"], f["shot"], f["wrong"]) for f in found], [(round(b.start/one.fps, 3), "second", True)])

        self.draw(one, [b], CPU)
        self.assertFalse([f for f in self.finish(one) if f["id"] == "two devices"])

        # Pieces that do not tell what drew them, as on a Mac.
        self.draw(one, [b], CARD)
        for piece in (a, b):
            note = piece.file.with_suffix(".json")
            told = json.loads(note.read_text())
            self.assertEqual(told.pop("device"), "cpu" if piece is a else "gpu")
            note.write_text(json.dumps(told))
            self.assertTrue(piece.good(one.sources))
            self.assertFalse([f for f in self.finish(one) if f["id"] == "two devices"])

    def test_a_film_keeps_its_place_until_the_last_piece_shows(self):
        """The next film may begin then. A later shot can take far more memory than the first."""
        said = []
        one = self.film(first="#c04020", second="#2040c0")
        a, b = one.timeline
        film.drawn(one, [a, b], lambda piece: said.append(piece.key), lambda: None, lambda: said.append("shown"))
        self.assertEqual(said, [a.key, *["shown"]*b.frames, b.key])

    def test_one_encoder_for_all_pieces_and_a_note_of_it(self):
        import encode
        one = self.film(first="#c04020", second="#2040c0")
        for encoder in ("libx264", None):
            with patch.object(encode, "stream", wraps=encode.stream) as stream:
                film.drawn(one, one.timeline, *[lambda *_: None]*3, encoder=encoder)
            self.assertEqual([call.kwargs.get("encoder") for call in stream.call_args_list], [encoder]*2)
            self.assertEqual([film.encoded(p) for p in one.timeline], [encoder]*2)

    def test_a_finished_film_notes_that_its_poses_were_even(self):
        """Whoever looks closer at a film later asks the note how it was drawn."""
        import io
        doc = self.film(first="#c04020").doc
        for value, told in (("1", True), ("", None)):
            seen, place = [], []

            @contextmanager
            def turn(waits):
                place.append(callable(waits))
                yield "it shows"
                place.append("the next may begin")

            def finish(one, *_):
                seen.append(film.read(self.folder/"pieces"/"now.json"))
                return {"movie": "draft.mp4", "found": []}
            with (self.subTest(value=value), patch.dict(film.os.environ, {"ASHEN_STEADY_BLEND": value}), patch.object(film, "finish", finish),
                  patch.object(film, "Machine") as machine, patch.object(film.signal, "signal"), patch.object(film, "turn", turn),
                  patch.object(film, "drawn", side_effect=lambda *what: place.append(what[-2])),
                  patch.object(film, "ready", return_value=None), patch.object(film.live, "sweep"), patch.object(film.sys, "stdin", io.StringIO(json.dumps([doc, None])))):
                machine.return_value.__enter__.return_value.told.return_value = {}
                film.lead(self.folder, "draft", True, "run")
            note = film.read(self.folder/"pieces"/"draft.json")
            self.assertNotIn("failed", note)
            self.assertEqual(place, [True, "it shows", "the next may begin"])      # it waits in line before it draws
            self.assertEqual((note["movie"], note.get("steady_blend"), seen[0].get("steady_blend")), ("draft.mp4", told, told))


if __name__ == "__main__":
    unittest.main()
