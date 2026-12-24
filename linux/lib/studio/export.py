"""Settle the movie encoder of a Studio render before its first frame."""
import sys

import encode
from .quality import CODECS
from .schema import Problem, choice

CODEC = {"hevc10": "HEVC Main 10 SDR MP4", "hdr": CODECS["hdr"]}  # a backend with film adds this to its codecs

# A backend adds this to its options for --encoder and an encoder field in requests.
OPTION = {"encoder": {**choice(*encode.ENCODERS, "libx265"), "description":
                      "H.264 or HEVC encoder. auto uses an NVIDIA card if a test encode works. libx265 is for "
                      "codecs hevc10 and hdr. Overrides ASHEN_ENCODER."}}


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
        film = args.get("quality") == "film"
        if plan["codec"] in CODEC and not film:
            raise Problem("codec", f"{plan['codec']} needs quality=film. Standard draws in 8 bits per channel")
        plan["bit_depth"] = encode.bit_depth(plan["codec"], film)
        if plan["bit_depth"] == 10:
            settings["depth"] = 16  # FFmpeg rounds to 10 bits once, when it converts to YCbCr
        try:
            if args.get("dry_run"):
                # A plan starts nothing, so auto stays undecided.
                plan["encoder"] = encode.requested(plan["codec"], args.get("encoder"))
            else:
                self.encoder = encode.select(plan["codec"], args.get("encoder"), w, h, fps, film)
                print(self.encoder, file=sys.stderr, flush=True)
                plan.update(self.encoder.report())
        except (ValueError, RuntimeError) as exc:
            raise Problem("encoder", str(exc)) from None
        if plan["codec"] == "h264" and plan["encoder"] == "hevc_nvenc":
            plan.update(codec="hevc", format="HEVC SDR MP4")
        return plan, settings
