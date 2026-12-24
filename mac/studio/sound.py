"""Data-only music and cue sheets shared by Studio, MCP and the local CLI.

Modified 2026-12-23 by qxp1X, unofficial Linux work: the voice comes from speech.py.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
from time import perf_counter
import wave

import numpy as np
from . import speech
from .effects import LENGTHS, SURFACES, layer
from .dialogue import ROOMS, duck, finish
from .orchestra import RATE, movements, notes
from .schema import Problem, SEED, array, choice, number, record, validate

STYLES = ("auto","cinematic","astra","ambient","tension","effects","off")
CUE = record(dict(at=number(0,3600), kind=choice(*LENGTHS), duration=number(.02,12),
                  gain=number(0,3), pan=number(-1,1), end_pan=number(-1,1),
                  material=choice(*SURFACES),
                  count=number(1,128,"integer"), every=number(.02,3600),
                  attack=number(0,12),release=number(0,12),
                  wave=choice("sine","triangle","square","saw"),
                  pitch=number(-24,24), hz=number(20,12000), end_hz=number(20,12000)),
             "at","kind")
PART = record(dict(voice=choice("strings","brass","choir"),at=number(0,3600),
                   bpm=number(30,300),gain=number(0,3),
                   notes={"type":"string","description":"Space-separated notes in beats. D3+A3:2 - Bb3 plays a chord, a rest and a note."}),
              "voice","notes")
SURFACE = record(dict(at=number(0,3600),material=choice(*SURFACES)),"at","material")
LINE = record(dict(at=number(0,3600),duration=number(.12,30),gain=number(0,2),
                   text={"type":"string","description":"Up to 320 printable characters without square brackets."},
                   **speech.FIELDS),
              "at","duration","text")
OPTIONS = {
    "soundtrack": {**choice(*STYLES), "description":"auto accents likely cuts. astra follows The Tidal Engine. effects plays only specified parts, cues and clips."},
    "cues": {**array(CUE,0,128),"description":"Timed sound effects in seconds. Example [{\"at\":1.5,\"kind\":\"reveal\"}]."},
    "parts": array(PART,1,16),
    "surfaces": {**array(SURFACE,1,64),"description":"Timed changes of floor material for footstep cues, including repeats. Start with at=0."},
    "room": {**choice(*ROOMS),"description":"Reflections on generated music, speech and effects. Default dry."},
    "dialogue": {**array(LINE,1,32),"description":speech.DESCRIPTION},
    "duck": {**number(0,1),"description":"How much to lower generated music during dialogue. Default 0.72."},
    "music": number(0,1), "effects": number(0,1), "sound_seed": SEED,
}
CLIP = record(dict(file={"type":"string"}, at=number(0,3600), gain=number(0,3),
                   trim=number(0,3600),duration=number(.01,3600)),"file","at")
LOCAL = {"clips":array(CLIP,0,16)}
TAKE = {"type":"string","pattern":r"^(shot|score)-[a-z0-9_]{8}$"}
AUDIO = "AAC stereo 48 kHz"


def defaults(value):
    data = {"soundtrack":value} if isinstance(value,str) else value
    validate(data,record({**OPTIONS,**LOCAL}),"SOUNDTRACK")
    return data


def capabilities():
    return dict(soundtracks=STYLES, cues=list(LENGTHS), voices=PART["properties"]["voice"]["enum"], rate=RATE,
                rooms=list(ROOMS),footstep_materials=list(SURFACES),
                dialogue=bool(speech.available() and shutil.which("ffmpeg")),
                ffmpeg=bool(shutil.which("ffmpeg")),ffprobe=bool(shutil.which("ffprobe")))


def tool(name):
    exe = shutil.which(name)
    if not exe:
        raise Problem("soundtrack", f"Install FFmpeg with {name} on PATH for this operation")
    return exe


def run_media(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise Problem("soundtrack",p.stderr.decode(errors="replace")[-450:] or "Media operation failed")
    return p.stdout


def probe(path):
    if not path.is_file() or path.suffix.lower() not in (".mov",".mp4",".m4v",".mkv",".webm",".avi"):
        raise Problem("film","Choose a local MP4, MOV, M4V, MKV, WebM or AVI video")
    raw = run_media([tool("ffprobe"),"-v","error","-protocol_whitelist","file,pipe",
                     "-show_entries","stream=codec_type,width,height,duration,codec_name:format=duration",
                     "-of","json",str(path)])
    meta = json.loads(raw)
    streams = meta.get("streams",[])
    video = next((s for s in streams if s["codec_type"]=="video"),None)
    if not video:
        raise Problem("film","No video stream found")
    duration = float(video.get("duration",meta.get("format",{}).get("duration",0)))
    return duration, any(s["codec_type"]=="audio" for s in streams), video


def placements(spec):
    """Resolve a surface at each actual contact, even in a repeated cue."""
    for c in spec.get("cues",[]):
        for j in range(c.get("count",1)):
            at = c["at"]+j*c.get("every",0)
            item = dict(c,at=at)
            if item["kind"]=="footstep" and "material" not in item:
                for change in spec.get("surfaces",[]):
                    if change["at"]>at+1e-9:
                        break
                    item["material"] = change["material"]
            yield item


def plan(args, seconds, default="auto", original=False):
    data = {k:v for k,v in args.items() if k in OPTIONS or k in LOCAL}
    data.setdefault("soundtrack","effects" if any(data.get(k) for k in ("parts","cues","clips","dialogue")) else default)
    validate(data, record({**OPTIONS,**LOCAL}),"sound")
    if not .01 <= seconds <= 3600:
        raise Problem("seconds","Choose a duration from 0.01 to 3600 seconds")
    if data["soundtrack"]=="off":
        if len(data)>1:
            raise Problem("soundtrack","Remove the audio options or choose effects")
        return None
    if "duck" in data and not data.get("dialogue"):
        raise Problem("duck","Include dialogue to lower the music during a phrase")
    for i,line in enumerate(data.get("dialogue",[])):
        text = line["text"]
        if not text.strip() or not text.isprintable() or len(text)>320 or "[" in text or "]" in text:
            raise Problem(f"dialogue.{i}.text","Use 1 to 320 printable characters without square brackets")
        if line["at"]+line["duration"]>seconds+1e-9:
            raise Problem(f"dialogue.{i}.duration",f"End this phrase by {seconds:g} seconds")
    spoken = {}
    if data.get("dialogue"):
        spoken = speech.check(data["dialogue"])
        tool("ffmpeg")
    previous = -1
    for i,change in enumerate(data.get("surfaces",[])):
        if not previous<change["at"]<seconds or (i==0 and change["at"]!=0):
            raise Problem(f"surfaces.{i}.at","Start at 0 and give increasing times before the end")
        previous = change["at"]
    for group in ("cues","clips"):
        for i,item in enumerate(data.get(group,[])):
            if item["at"]>=seconds:
                raise Problem(f"{group}.{i}.at",f"Choose a time before {seconds:g} seconds")
            if group=="clips":
                path = Path(item["file"]).expanduser().resolve()
                if not path.is_file():
                    raise Problem(f"clips.{i}.file","Choose a local sound file")
            else:
                kind = item["kind"]
                if "material" in item and kind!="footstep":
                    raise Problem(f"cues.{i}.material","Use material only for footsteps")
                if ("hz" in item or "end_hz" in item) and kind not in ("tone","laser","noise"):
                    raise Problem(f"cues.{i}.hz","Use frequency controls on tone, laser or noise")
                if "wave" in item and kind not in ("tone","laser"):
                    raise Problem(f"cues.{i}.wave","Use wave on a tone or laser")
                if kind=="rise" and not item["at"]:
                    raise Problem(f"cues.{i}.at","A rise ends at its cue time. Choose a time above 0")
                if item.get("count",1)>1 and "every" not in item:
                    raise Problem(f"cues.{i}.every","Set seconds between repeats")
                if item["at"]+(item.get("count",1)-1)*item.get("every",0)>=seconds:
                    raise Problem(f"cues.{i}.count","Last repeat must start before the end")
    if sum(c.get("count",1) for c in data.get("cues",[]))>512:
        raise Problem("cues","Use at most 512 sounds including repeats")
    if "surfaces" in data or any("material" in c for c in data.get("cues",[])):
        counts = {}
        for cue in placements(data):
            if cue["kind"]=="footstep":
                name = cue.get("material","plain")
                counts[name] = counts.get(name,0)+1
        if not counts:
            raise Problem("surfaces","Enable footsteps or add a timed footstep cue")
        data["footfall_counts"] = counts
    events = notes(data.get("parts",[]),seconds)
    if data["soundtrack"]=="effects" and not events and not any(data.get(k) for k in ("cues","clips","dialogue")):
        raise Problem("cues","Add a cue, for example --cue 0:impact")
    return dict(**data,**spoken,seconds=seconds,rate=RATE,
                original="mix" if original and not args.get("replace_audio") else "replace" if original else "none")


def cuts(source, duration):
    # Read only tiny grayscale frames. Bound both cue density and memory.
    cmd = [tool("ffmpeg"),"-nostdin","-v","error","-protocol_whitelist","file,pipe",
           "-i",str(source),"-map","0:v:0","-an","-t",str(duration),"-vf",
           "fps=8,scale=96:54:flags=area,format=gray","-f","rawvideo","-"]
    prev = None
    peaks = []
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        i = 0
        while data := proc.stdout.read(96*54):
            frame = np.frombuffer(data,dtype=np.uint8).astype(np.int16)
            at = i/8
            if prev is not None and len(frame)==len(prev) and .28<at<duration-.25:
                change = np.mean(np.abs(frame-prev))
                if change>32:
                    if not peaks or at-peaks[-1][0]>.85:
                        peaks.append((at,change))
                    elif change>peaks[-1][1]:
                        peaks[-1] = (at,change)
            prev = frame
            i += 1
        if proc.wait():
            raise Problem("soundtrack","Cannot read frames for cut detection. Try --soundtrack cinematic")
    return sorted(at for at,_ in sorted(peaks,key=lambda p:-p[1])[:96])


def arrange(spec, source=None):
    length = spec["seconds"]
    accents = []
    explicit = list(placements(spec))
    if spec["soundtrack"]=="auto" and spec.get("effects",1):
        points = cuts(source,length) if source else []
        if not points:
            points = [round(length*.70,5)]
        for i,at in enumerate(points):
            if all(abs(at-e["at"])>.55 for e in explicit):
                kind = "reveal" if i==len(points)-1 and at>.7 else ("impact","flyby")[i%2]
                accents.append(dict(at=at,kind=kind,gain=.83))
        spec["automatic_cues"] = accents
    cues = sorted([*explicit,*accents],key=lambda c:c["at"])
    total = round(length*RATE)
    seed = spec.get("sound_seed",633)
    fx = spec.get("effects",1)
    events = notes(spec.get("parts",[]),length)
    music = movements(total,spec["soundtrack"],seed,spec.get("music",1),fx,events)
    dialogue = spec.get("dialogue",[])
    if dialogue:
        music = duck(music,dialogue,spec.get("duck",.72))
    blocks = layer(music,cues,fx,seed,total) if cues else music
    if dialogue or spec.get("room","dry")!="dry":
        return finish(blocks,spec,tool("ffmpeg") if dialogue else None)
    return blocks


def write_wave(spec, dest, source=None):
    with wave.open(str(dest),"wb") as file:
        file.setparams((2,2,RATE,0,"NONE","not compressed"))
        for block in arrange(spec,source):
            file.writeframesraw(np.rint(np.clip(block,-1,1)*32767).astype("<i2").tobytes())


def produce(spec, dest, source=None):
    """Only local CLI callers can supply clips. Preserve the encoded picture."""
    clips = spec.get("clips",[])
    mix_original = spec["original"]=="mix"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)/dest.name
        track = Path(tmp)/("track.f32" if source or clips else "mix.wav")
        if not source and not clips:
            write_wave(spec,track)
            os.link(track,dest)
            return
        # Preserve float precision through mixing and AAC encoding.
        with track.open("wb") as out:
            for block in arrange(spec,source):
                out.write(np.clip(block,-1,1).astype("<f4").tobytes())
        cmd = [tool("ffmpeg"),"-nostdin","-v","error","-f","f32le","-ar",str(RATE),"-ac","2"]
        def add_input(f):
            cmd.extend(["-protocol_whitelist","file,pipe","-i",str(f)])
        add_input(track)
        if source:
            add_input(source)
        filters = ["[0:a]volume="+("0.23" if mix_original else "1")+"[score]"]
        tracks = ["[score]"]
        if mix_original:
            tracks.append("[1:a:0]")
        for i,c in enumerate(clips,start=2 if source else 1):
            add_input(Path(c["file"]).expanduser().resolve())
            duration = min(c.get("duration",spec["seconds"]), spec["seconds"]-c["at"])
            start = c.get("trim",0)
            delay = round(c["at"]*RATE)
            filters.append(f"[{i}:a:0]atrim=start={start}:duration={duration},asetpts=PTS-STARTPTS,"
                           f"aresample={RATE},volume={c.get('gain',1)},adelay={delay}S:all=1[c{i}]")
            tracks.append(f"[c{i}]")
        if source:
            cmd += ["-map","1:v:0","-c:v","copy"]
        if len(tracks)>1:
            filters.append("".join(tracks)+f"amix=inputs={len(tracks)}:duration=first:normalize=0,"
                           "alimiter=limit=0.92:level=false:latency=true[mixed]")
            cmd += ["-filter_complex",";".join(filters),"-map","[mixed]"]
        else:
            cmd += ["-map","0:a:0"]
        if source:
            cmd += ["-c:a","aac","-b:a","256k"]
            if dest.suffix in (".mp4",".mov"):
                cmd += ["-movflags","+faststart"]
        else:
            cmd += ["-c:a","pcm_s16le"]
        run_media(cmd+["-ar",str(RATE),"-ac","2","-map_metadata","-1",str(path)])
        os.link(path,dest)


def from_take(takes, take):
    validate(take,TAKE,"take")
    folder = takes/take
    if takes.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise Problem("take","Choose a completed local shot or score ID")
    for name in ("scored","film"):
        for ext in (".mp4",".mov",".mkv"):
            candidate = folder/(name+ext)
            if not candidate.is_symlink() and candidate.is_file():
                return candidate
    raise Problem("take","No completed movie in this take")


def summary(spec):
    """Keep long cue sheets in the receipt and out of the agent's context."""
    result = spec.copy()
    for key in ("cues","automatic_cues","clips","parts","dialogue","surfaces"):
        if len(result.get(key,[]))>4 or (key=="parts" and key in result):
            result[key+"_count"] = len(result.pop(key))
    return result


def create(takes, action, args, *, film=None):
    start = perf_counter()
    if takes.is_symlink():
        raise Problem("take","Use a local takes directory")
    report = dict(action=action)
    if action=="score":
        source = Path(film).expanduser().resolve() if film else from_take(takes,args["take"])
        duration, original, video = probe(source)
        suffix = source.suffix.lower()
        suffix = ".mkv" if suffix in (".mkv",".webm",".avi") else ".mov" if suffix==".mov" else ".mp4"
        report.update(source_film=str(source),video=video,video_copy=True)
        default = "auto"
    else:
        source, duration, original, suffix = None,args["seconds"],False,".wav"
        default = "cinematic"
    spec = plan(args,duration,default,original)
    if not spec:
        raise Problem("soundtrack","Choose a soundtrack for this action")
    report.update(seconds=duration,sound=spec,audio=AUDIO if source else "PCM16 stereo 48 kHz")
    if args.get("dry_run"):
        return dict(report,dry_run=True)
    if source or args.get("clips"):
        tool("ffmpeg")
    directory = Path(tempfile.mkdtemp(prefix=action+"-",dir=takes))
    dest = directory/(("scored" if source else "sound")+suffix)
    produce(spec,dest,source)
    receipt = directory/"receipt.json"
    report.update(file=str(dest),receipt=str(receipt),take=directory.name,elapsed=round(perf_counter()-start,3))
    receipt.write_text(json.dumps(report,indent=2)+"\n")
    return dict(report,sound=summary(spec))
