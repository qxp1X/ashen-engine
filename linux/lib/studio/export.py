"""Settle the movie encoder of a Studio render before its first frame."""
import sys

import encode
from .schema import Problem, choice

# A backend adds this to its options for --encoder and an encoder field in requests.
OPTION = {"encoder": {**choice(*encode.ENCODERS), "description":
                      "H.264 or HEVC encoder. auto uses an NVIDIA card if a test encode works. Overrides ASHEN_ENCODER."}}


class Export:
    """Mix into a HeadlessStudio whose writer takes an encoder."""
    encoder = None

    def __init__(self, renderer, writer):
        super().__init__(renderer, lambda *args, **settings: writer(*args, encoder=self.encoder, **settings))

    def resolve(self, args, action, size, w, h, frames, fps):
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        if action != "render":
            if "encoder" in args:
                raise Problem("encoder", "Choose an encoder with render. Previews and boards are PNG files")
            return plan, settings
        try:
            if args.get("dry_run"):
                # A plan starts nothing, so auto stays undecided.
                plan["encoder"] = encode.requested(plan["codec"], args.get("encoder"))
            else:
                self.encoder = encode.select(plan["codec"], args.get("encoder"), w, h, fps)
                print(self.encoder, file=sys.stderr, flush=True)
                plan.update(self.encoder.report())
        except (ValueError, RuntimeError) as exc:
            raise Problem("encoder", str(exc)) from None
        if plan["encoder"] == "hevc_nvenc":
            plan.update(codec="hevc", format="HEVC SDR MP4")
        return plan, settings
