"""Settle the movie encoder of a Studio render before its first frame."""
import sys

import encode
from .schema import Problem


class Export:
    """Mix into a HeadlessStudio whose writer takes an encoder."""
    encoder = None

    def __init__(self, renderer, writer):
        super().__init__(renderer, lambda *args, **settings: writer(*args, encoder=self.encoder, **settings))

    def settle(self, plan, args, action, w, h, fps):
        """Add the encoder to the plan of a render. resolve() calls this last. An encoder that cannot work stops here."""
        if action != "render":
            return plan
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
            plan.update(codec="hevc", format="HEVC SDR MP4")
        return plan
