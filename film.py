"""Run on one private cloud Linux worker with both loopback model services."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from graphs import LINE, flux, wan

COMFY = "http://127.0.0.1:8188"
VOICE = "http://127.0.0.1:9880"


def request(url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=timeout) as response:
        return response.read()


def render(graph, output_node, path):
    from urllib.error import HTTPError
    try:
        job = json.loads(request(COMFY + "/prompt", {"prompt": graph}))["prompt_id"]
    except HTTPError as exc:
        raise ValueError(exc.read().decode()[:4000]) from exc
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        history = json.loads(request(COMFY + "/history/" + job)).get(job)
        if history:
            if history["status"]["status_str"] != "success":
                raise RuntimeError(str(history["status"])[:4000])
            files = [entry for group in history["outputs"][output_node].values() if isinstance(group, list)
                     for entry in group if isinstance(entry, dict) and entry.get("filename")]
            entry, = files
            query = urlencode({k:entry[k] for k in ("filename", "subfolder", "type")})
            path.write_bytes(request(COMFY + "/view?" + query))
            return
        time.sleep(2)
    raise TimeoutError("ComfyUI job " + job + " exceeded one hour. Check its queue before retrying.")


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                       "-show_format", "-of", "json", str(path)]))


def ffmpeg(*args, cwd):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], cwd=cwd, check=True)


def finish(shot, speech, output):
    duration = float(probe(shot)["format"]["duration"])
    spoken = float(probe(speech)["format"]["duration"])
    start = min(1.0, duration - spoken - 0.15)
    if start < 0:
        raise ValueError("Dialogue exceeds shot duration. Shorten the line or extend the Wan shot.")
    def stamp(t):
        return f"00:00:{int(t):02d},{round(t*1000)%1000:03d}"
    with TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch)
        (work/"line.srt").write_text(f"1\n{stamp(start)} --> {stamp(start+spoken)}\n{LINE}\n")
        # Original three-note glass-bell cue, with a decaying overtone.
        tones = [(196, 0), (293.665, 0.8), (369.994, 2.15)]
        notes = [f"0.08*gte(t,{s})*exp(-2.2*abs(t-{s}))*(sin(2*PI*{f}*(t-{s}))+0.22*sin(4*PI*{f}*(t-{s})))" for f,s in tones]
        mix = f"[1:a]adelay={round(start*1000)}:all=1,apad[voice];[voice][2:a]amix=inputs=2:normalize=0,alimiter=limit=0.94[a]"
        ffmpeg("-i", str(shot.resolve()), "-i", str(speech.resolve()), "-f", "lavfi", "-i",
               "aevalsrc='"+ "+".join(notes)+f"':s=48000:d={duration}", "-filter_complex", mix,
               "-map", "0:v:0", "-map", "[a]", "-vf",
               "scale=720:1280,setsar=1,subtitles=line.srt:force_style='FontName=DejaVu Sans,FontSize=16,MarginV=28,Outline=2'",
               "-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-ar", "48000", "-movflags", "+faststart", "final.mp4", cwd=work)
        result = work/"final.mp4"
        streams = probe(result)["streams"]
        if [(s["codec_name"],s.get("width"),s.get("height")) for s in streams] != [("h264",720,1280),("aac",None,None)]:
            raise ValueError("Unexpected final streams")
        ffmpeg("-xerror","-i","final.mp4","-f","null","-",cwd=work)
        result.replace(output)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="mode", required=True)
    subs.add_parser("dry-run")
    run = subs.add_parser("run")
    run.add_argument("--voice", required=True, type=Path, help="Private JSON manifest for your own voice")
    run.add_argument("--out", required=True, type=Path, help="New run directory")
    fin = subs.add_parser("finish")
    for name in ("shot","speech","out"):
        fin.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "dry-run":
        print(json.dumps({"dialogue":LINE,"flux":flux(),"wan":wan("<uploaded keyframe>")}, indent=2))
        return
    if args.out.exists():
        raise ValueError("Output already exists")
    if args.mode == "finish":
        finish(args.shot,args.speech,args.out)
        return
    manifest = json.loads(args.voice.read_text())
    if manifest.get("own_voice_authorized") is not True or not manifest.get("transcript","").strip():
        raise ValueError("Own-voice authorization and exact English transcript required")
    ref = (args.voice.parent / manifest["wav"]).resolve(strict=True)
    seconds = float(probe(ref)["format"]["duration"])
    if not 3 <= seconds <= 10:
        raise ValueError("Reference must be 3–10 seconds")
    request(COMFY + "/system_stats")
    request(VOICE + "/openapi.json")
    args.out.mkdir(parents=True)
    speech, frame, shot = [args.out/name for name in ("dialogue.wav","keyframe.png","shot.mp4")]
    speech.write_bytes(request(VOICE + "/tts", dict(text=LINE,text_lang="en",prompt_lang="en",
        prompt_text=manifest["transcript"],ref_audio_path=str(ref),media_type="wav",streaming_mode=False,seed=417),600))
    probe(speech)
    render(flux(),"7",frame)
    name = "last-light-"+uuid4().hex+".png"
    uploaded = json.loads(subprocess.check_output(["curl","--fail-with-body","-sS","--max-time","120","-F",
        f"image=@{frame};filename={name}",COMFY+"/upload/image"]))
    render(wan(str(Path(uploaded.get("subfolder",""))/uploaded["name"])),"12",shot)
    finish(shot,speech,args.out/"last-light.mp4")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
