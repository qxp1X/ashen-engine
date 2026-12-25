"""Settle the movie encoder of a Studio render before its first frame.

Added 2026-12-23 by qxp1X, unofficial Linux work.
"""
import sys

import encode
from .quality import CODECS, resolve
from .schema import Problem


class Export:
    """Mix into a HeadlessStudio whose writer takes an encoder."""
    encoder = None

    def __init__(self, renderer, writer):
        super().__init__(renderer, lambda *args, **settings: writer(*args, encoder=self.encoder, **settings))

    def resolve(self, args, action, size, w, h, frames, fps):
        """The settings of quality.py, and for a render its encoder. An encoder that cannot work stops here."""
        plan, settings = resolve(args, action, size, w, h, frames, fps)
        if action == "render":
            self.settle(plan, args, w, h, fps)
        return plan, settings

    def settle(self, plan, args, w, h, fps):
        try:
            if args.get("dry_run"):
                # A plan starts nothing, so auto stays undecided.
                plan["encoder"] = encode.requested(plan["codec"])
            else:
                self.encoder = encode.select(plan["codec"], None, w, h, fps)
                print(self.encoder, file=sys.stderr, flush=True)
                plan.update(self.encoder.report())
        except (ValueError, RuntimeError) as exc:
            raise Problem("encoder", str(exc)) from None
        if plan["encoder"] == "hevc_nvenc":
            plan.update(codec="hevc", format=CODECS["hevc"])
