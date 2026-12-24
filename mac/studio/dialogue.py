"""Optional local speech, dialogue automation and bounded stereo room tails.

Modified 2026-12-23 by qxp1X, unofficial Linux work: the voice comes from speech.py.
"""
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import speech
from .orchestra import RATE
from .schema import Problem


ROOMS = ("dry","studio","hall")


def spoken(line, ffmpeg, field):
    """Feed plain text to the installed system voice, never shell syntax or paths."""
    def run(args, data=b""):
        try:
            result = subprocess.run(args, input=data, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, timeout=35)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise Problem(field,speech.FAILED) from exc
        if result.returncode:
            raise Problem(field,result.stderr.decode(errors="replace")[-300:] or "Speech conversion failed")
        return result.stdout

    # Trim the synthesizer's preroll and trailing pause before matching phrase
    # duration. FFmpeg tempo changes preserve pitch across the authored beats.
    output = ["-ac","1","-ar",str(RATE),"-f","f32le","pipe:1"]
    base = [ffmpeg,"-v","error","-nostdin","-protocol_whitelist","file,pipe"]
    with tempfile.TemporaryDirectory() as tmp:
        path = speech.speak(line,Path(tmp),run,field)
        pcm = run(base+["-i",path,"-t","60",*output])
    samples = np.frombuffer(pcm,dtype="<f4")
    active = np.flatnonzero(np.abs(samples)>.001)
    if not len(active):
        raise Problem(field,speech.SILENT)
    samples = samples[max(0,active[0]-480):active[-1]+721]
    n = round(line["duration"]*RATE)
    ratio = len(samples)/n
    if not .25<=ratio<=4:
        raise Problem(field,f"Adjust duration nearer to the spoken length of {len(samples)/RATE:.2f} seconds")
    speed = np.sqrt(ratio)
    if abs(ratio-1)>.02:
        raw = run(base+["-f","f32le","-ar",str(RATE),"-ac","1","-i","pipe:0",
                        "-af",f"atempo={speed},atempo={speed}",*output],samples.tobytes())
        samples = np.frombuffer(raw,dtype="<f4")
    if not len(samples):
        raise Problem(field,"Allow a longer spoken phrase")
    # The tempo filter can round a few samples off a phrase. Fit the last
    # partial window and guard both ends against clicks between adjacent lines.
    y = np.interp(np.linspace(0,len(samples)-1,n),np.arange(len(samples)),samples)
    rms = np.sqrt(np.mean(y*y))
    if not np.isfinite(rms) or rms<1e-6:
        raise Problem(field,"Could not fit speech into this time range")
    y *= min(.145/rms,.78/np.max(np.abs(y)))*line.get("gain",1)
    fade = min(n//2,round(.004*RATE))
    edge = np.linspace(0,1,fade)
    y[:fade] *= edge
    y[-fade:] *= edge[::-1]
    return y


def duck(blocks, dialogue, depth):
    """Anticipate the start of each phrase and use the deeper dip at overlaps."""
    pos = 0
    for block in blocks:
        end = pos+len(block)
        gain = np.ones(len(block))
        for line in dialogue:
            a = round(line["at"]*RATE)
            b = a+round(line["duration"]*RATE)
            x = [a-round(.085*RATE),a,b,b+round(.24*RATE)]
            lo,hi = max(pos,x[0]),min(end,x[-1])
            if lo>=hi or line.get("gain",1)==0:
                continue
            fade = np.interp(np.arange(lo,hi),x,[0,1,1,0])
            view = gain[lo-pos:hi-pos]
            np.minimum(view,1-depth*fade*fade*(3-2*fade),out=view)
        block *= gain[:,None]
        yield block
        pos = end


def impulse(room, seed):
    """A small room or a longer hall with distinct left and right reflections."""
    from scipy.signal import butter, sosfilt
    hall = room=="hall"
    delay,rt60 = (.026,1.46) if hall else (.006,.34)
    t = np.arange(round(rt60*RATE))/RATE
    rng = np.random.default_rng(seed)
    ir = np.empty((len(t),2))
    for side in range(2):
        tail = sosfilt(butter(2,[110,4800],btype="bandpass",fs=RATE,output="sos"),
                       rng.standard_normal(len(t)))
        tail *= np.clip((t-delay*2)/.012,0,1)*np.exp(-6.91*t/rt60)
        tail *= (.21 if hall else .09)/np.linalg.norm(tail)
        for i,scale in enumerate((1,1.48,2.16,3.39,4.11)):
            tap = round(RATE*delay*(scale+.13*((i+side)%2)))
            tail[tap] += .134*(-.79)**i
        ir[:,side] = tail
    return ir


def finish(blocks, spec, ffmpeg):
    """Mix phrases one block at a time. Carry speech and reflections across boundaries."""
    from scipy.signal import oaconvolve
    room = spec.get("room","dry")
    ir = impulse(room,spec.get("sound_seed",633)) if room!="dry" else None
    tail = None
    pos = 0
    lines = spec.get("dialogue",[])
    pending = {}
    total = round(spec["seconds"]*RATE)
    peak = 0.
    for block in blocks:
        end = pos+len(block)
        for i,line in enumerate(lines):
            start = round(line["at"]*RATE)
            stop = start+round(line["duration"]*RATE)
            lo,hi = max(pos,start),min(end,stop)
            if hi<=lo or not line.get("gain",1):
                continue
            if i not in pending:
                pending[i] = spoken(line,ffmpeg,f"dialogue.{i}")
            block[lo-pos:hi-pos] += pending[i][lo-start:hi-start,None]
            if hi==stop:
                del pending[i]
        if ir is not None:
            reflections = oaconvolve(.83*block+.17*block[:,::-1],ir,axes=0)
            if tail is not None:
                reflections[:len(tail)] += tail
            block += reflections[:len(block)]
            tail = reflections[len(block):].copy()
            fade = min(round(RATE*.015),len(block))
            if end==total:
                block[-fade:] *= np.linspace(1,0,fade)[:,None]
        level = np.max(np.abs(block),axis=1)
        mask = level>.8
        block[mask] *= ((.8+.12*np.tanh((level[mask]-.8)/.12))/level[mask])[:,None]
        peak = max(peak,float(np.max(np.abs(block))))
        yield block
        pos = end
    spec["generated_peak"] = round(peak,5)
