"""Private, fixed-input Last Light generation. No user audio or file inputs."""
import asyncio
import json
import os
import base64
import contextvars
import hashlib
import threading
import traceback
import subprocess
import sys
import tempfile
from pathlib import Path

import spaces
import gradio as gr
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
from graphs import flux, wan
from film import finish

COMFY = Path("/tmp/last-light-comfy")
REVISION = "30c259cac8c08ff8d015f9aff3151cb525c9b702"
if not COMFY.exists():
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp)/"ComfyUI"
        subprocess.run(["git","clone","--depth=1","--branch","v0.3.76","https://github.com/Comfy-Org/ComfyUI",str(clone)],check=True)
        if subprocess.check_output(["git","-C",str(clone),"rev-parse","HEAD"],text=True).strip() != REVISION:
            raise RuntimeError("ComfyUI revision mismatch")
        clone.rename(COMFY)
sys.path.insert(0,str(COMFY))
import nodes
import folder_paths
from comfy_api.latest import io
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False,init_api_nodes=False))

for weight in json.loads((ROOT/"weights.json").read_text()):
    repo, remote = weight["url"].split("huggingface.co/")[1].split("/resolve/")
    revision, filename = remote.split("/",1)
    cached = hf_hub_download(repo,filename,revision=revision)
    target = Path(folder_paths.models_dir)/weight["path"]
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        target.symlink_to(cached)

def evaluate(graph, last):
    cache = {}
    for key, step in graph.items():
        cls = nodes.NODE_CLASS_MAPPINGS[step["class_type"]]
        args = {k:cache[v[0]][v[1]] if isinstance(v,list) else v for k,v in step["inputs"].items()}
        if issubclass(cls,io.ComfyNode):
            result = cls.execute(**args).result
        else:
            instance = cls()
            result = getattr(instance,instance.FUNCTION)(**args)
        cache[key] = result
        if key == last:
            return result[0]

@spaces.GPU(duration=85)
def render_film() -> str:
    """Generate Last Light from its original fictional script using FLUX, Wan, and stock dialogue."""
    import av
    work = Path(tempfile.mkdtemp(prefix="last-light-"))
    image_name = work.name+".png"
    frame = Path(folder_paths.get_input_directory())/image_name
    frame.parent.mkdir(parents=True,exist_ok=True)
    try:
        with torch.inference_mode():
            still_graph = flux()
            still_graph["4"]["inputs"].update(width=288,height=512)
            image = evaluate(still_graph,"6")[0].clamp(0,1).mul(255).byte().cpu().numpy()
            Image.fromarray(image).save(frame)
            motion_graph = wan(image_name)
            motion_graph["5"]["inputs"].update(width=288,height=512,length=49)
            motion_graph["9"]["inputs"]["steps"] = 10
            frames = evaluate(motion_graph,"10")
            with av.open(str(work/"shot.mp4"),"w") as container:
                stream = container.add_stream("libx264",rate=12)
                stream.width, stream.height = frames.shape[2], frames.shape[1]
                stream.pix_fmt = "yuv420p"
                for tensor in frames:
                    pixels=tensor.clamp(0,1).mul(255).byte().cpu().numpy()
                    for packet in stream.encode(av.VideoFrame.from_ndarray(pixels,format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
        final = work/"last-light.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","flite=text=There. They saw us.:voice=kal",str(work/"speech.wav")],check=True)
        finish(work/"shot.mp4",work/"speech.wav",final)
        return str(final)
    finally:
        frame.unlink(missing_ok=True)


state = {"stage":"idle"}
lock = threading.Lock()

def worker():
    try:
        path = Path(render_film())
        with lock:
            state.update(stage="complete", path=str(path), size=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except Exception:
        with lock:
            state.update(stage="failed", error=traceback.format_exc()[-3600:])

def start_render() -> str:
    """Start the fixed four-second film once and return its status immediately."""
    with lock:
        if state["stage"] == "idle":
            state["stage"] = "running"
            ctx = contextvars.copy_context()
            threading.Thread(target=ctx.run,args=(worker,),daemon=True).start()
        return state["stage"]

def render_status() -> str:
    """Read film progress and final media checksum without starting a GPU job."""
    with lock:
        return json.dumps({k:v for k,v in state.items() if k != "path"})

def download_film() -> str:
    """Return the completed and verified Last Light MP4."""
    with lock:
        if state["stage"] != "complete":
            raise ValueError(state["stage"])
        return state["path"]

def read_chunk(index: int) -> str:
    """Return one 12000-byte MP4 chunk encoded as base64. Index starts at zero."""
    path = Path(download_film())
    if index < 0 or index * 12000 >= path.stat().st_size:
        raise ValueError("Invalid chunk index")
    with path.open("rb") as handle:
        handle.seek(index*12000)
        return base64.b64encode(handle.read(12000)).decode()

story = json.loads((ROOT/"story.json").read_text())
shots = {}
@spaces.GPU(duration=40)
def shot_gpu(index: int, custom_prompt: str = "", motion_prompt: str = "", seed: int = -1, selected_image: str = "") -> str:
    import av
    work=Path(tempfile.mkdtemp(prefix="lastlight-shot-"))
    key = work.name+".png"
    frame = Path(folder_paths.get_input_directory())/key
    prompt=custom_prompt.strip() or story[index][1]
    with torch.inference_mode():
        g=flux()
        g["5"]["inputs"]["seed"]=417+index if seed < 0 else seed
        g["2"]["inputs"]["text"]=prompt+" Cinematic vertical composition."
        g["4"]["inputs"].update(width=288,height=512)
        if selected_image:
            with Image.open(selected_image) as source:
                source.convert("RGB").save(frame)
        else:
            still=evaluate(g,"6")[0].clamp(0,1).mul(255).byte().cpu().numpy()
            Image.fromarray(still).save(frame)
        g=wan(key)
        g["7"]["inputs"]["text"]=motion_prompt.strip() or prompt+" Natural movement, uninterrupted single shot."
        g["5"]["inputs"].update(width=288,height=512,length=85)
        g["9"]["inputs"].update(steps=6,seed=417+index if seed < 0 else seed)
        frames=evaluate(g,"10")
        with av.open(str(work/"shot.mp4"),"w") as c:
            s=c.add_stream("libx264",rate=12)
            s.width,s.height=288,512
            s.pix_fmt="yuv420p"
            s.options={"crf":"24"}
            for tensor in frames:
                for packet in s.encode(av.VideoFrame.from_ndarray(tensor.clamp(0,1).mul(255).byte().cpu().numpy(),format="rgb24")):
                    c.mux(packet)
            for packet in s.encode():c.mux(packet)
    frame.unlink(missing_ok=True)
    return str(work/"shot.mp4")

def make_shot(index: int) -> str:
    """Generate one silent Wan shot from the eight-shot Last Light script. Zero-based index."""
    if not 0 <= index < len(story): raise ValueError("Unknown shot")
    with lock:
        if index in shots:return shot_status(index)
        shots[index]={"stage":"running"}
    def work():
        try:
            p=Path(shot_gpu(index))
            shots[index]={"stage":"complete","size":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"path":str(p)}
        except Exception:
            shots[index]={"stage":"failed","error":traceback.format_exc()[-2500:]}
    ctx=contextvars.copy_context()
    threading.Thread(target=ctx.run,args=(work,),daemon=True).start()
    return "running"

def shot_status(index: int) -> str:
    """Check a shot's progress and checksum."""
    return json.dumps({k:v for k,v in shots.get(index,{"stage":"idle"}).items() if k!="path"})

def shot_chunk(index: int, chunk: int) -> str:
    """Read a 12000-byte base64 chunk from a completed silent shot."""
    path=Path(shots[index]["path"])
    if not 0<=chunk*12000<path.stat().st_size:raise ValueError("Invalid chunk")
    with path.open("rb") as f:
        f.seek(chunk*12000)
        return base64.b64encode(f.read(12000)).decode()


# Browser-first user workflow. No Codex required.
import shutil

def preset(index):
    return story[int(index)][1], "Natural restrained movement; preserve subject and framing.", story[int(index)][0]

def generate_scene(prompt, motion, seed):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a visual prompt first.")
    if len(prompt) > 2500 or len(motion or "") > 2500:
        raise gr.Error("Keep each prompt under 2500 characters.")
    seed = int(seed)
    if not 0 <= seed <= 2147483647:
        raise gr.Error("Seed must be between 0 and 2147483647.")
    output = shot_gpu(0, prompt, motion or "", seed)
    return output, output, "Complete. Download this shot before closing the session."


@spaces.GPU(duration=25)
def preview_gpu(prompt, seed):
    work=Path(tempfile.mkdtemp(prefix="filmstudio-preview-"))
    with torch.inference_mode():
        g=flux()
        g["2"]["inputs"]["text"]=prompt+" Cinematic vertical composition."
        g["4"]["inputs"].update(width=288,height=512)
        g["5"]["inputs"]["seed"]=int(seed)
        pixels=evaluate(g,"6")[0].clamp(0,1).mul(255).byte().cpu().numpy()
        output=work/"preview.png"
        Image.fromarray(pixels).save(output)
    return str(output)

def generate_preview(prompt, seed):
    if not prompt or not prompt.strip() or len(prompt)>2500:
        raise gr.Error("Enter a visual prompt of 1–2500 characters.")
    if not 0 <= int(seed) <= 2147483647:
        raise gr.Error("Invalid seed.")
    return preview_gpu(prompt.strip(),int(seed))

def animate_preview(image, motion, seed):
    if not image:
        raise gr.Error("Generate or upload a reference image first.")
    if not motion or not motion.strip() or len(motion)>2500:
        raise gr.Error("Enter motion directions of 1–2500 characters.")
    if not 0 <= int(seed) <= 2147483647:
        raise gr.Error("Invalid seed.")
    path=shot_gpu(0,"",motion,int(seed),image)
    return path,path,"Complete. Download your shot."

def join_scenes(files, voice=None, music=None, captions=None, music_volume=0.18):
    if not files or len(files) > 16:
        raise gr.Error("Upload 1–16 clips in story order.")
    work = Path(tempfile.mkdtemp(prefix="filmstudio-edit-"))
    segments = []
    for i, f in enumerate(files):
        target = work / f"scene{i:02d}.mp4"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(f),
            "-t","30","-map","0:v:0","-an","-vf",
            "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24",
            "-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p",str(target)],check=True,timeout=180)
        segments.append(target)
    manifest=work/"concat.txt"
    manifest.write_text("".join(f"file '{s.name}'\n" for s in segments))
    silent=work/"silent.mp4"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-f","concat","-safe","1","-i",str(manifest),"-c","copy",str(silent)],check=True,timeout=180)
    duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(silent)],text=True))
    cmd=["ffmpeg","-nostdin","-v","error","-y","-i",str(silent)]
    if voice: cmd += ["-i",str(voice)]
    if music: cmd += ["-stream_loop","-1","-i",str(music)]
    filters=[]
    if voice and music:
        filters += [f"[1:a]apad,volume=1[v];[2:a]volume={float(music_volume):.2f}[m];[v][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]"]
    elif voice:
        filters += ["[1:a]apad,alimiter=limit=0.95[a]"]
    elif music:
        filters += [f"[1:a]volume={float(music_volume):.2f}[a]"]
    if captions:
        shutil.copyfile(str(captions),work/"captions.srt")
        filters += ["[0:v]subtitles=captions.srt:force_style='FontSize=18,Outline=2,MarginV=42'[vout]"]
    if filters: cmd += ["-filter_complex",";".join(filters)]
    cmd += ["-map","[vout]" if captions else "0:v:0"]
    if voice or music: cmd += ["-map","[a]","-c:a","aac","-b:a","160k"]
    else: cmd += ["-an"]
    cmd += ["-t",str(duration),"-c:v","libx264" if captions else "copy","-movflags","+faststart",str(work/"film.mp4")]
    subprocess.run(cmd,cwd=work,check=True,timeout=300)
    return str(work/"film.mp4"),str(work/"film.mp4"),f"Exported {len(segments)} shots • {duration:.1f} seconds • 720 × 1280"

def studio_check():
    work=Path(tempfile.mkdtemp(prefix="studio-check-"))
    for i in range(2):
        subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","color=c=blue:s=288x512:r=12:d=0.5","-c:v","libx264","-pix_fmt","yuv420p",str(work/f"{i}.mp4")],check=True,timeout=30)
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","sine=frequency=440:duration=1",str(work/"voice.wav")],check=True,timeout=30)
    (work/"test.srt").write_text("1\n00:00:00,000 --> 00:00:00,900\nFixture test\n")
    result,_,summary=join_scenes([work/"0.mp4",work/"1.mp4"],work/"voice.wav",None,work/"test.srt")
    subprocess.run(["ffmpeg","-v","error","-i",result,"-f","null","-"],check=True,timeout=30)
    return summary+"; audio and captions export decoded successfully. Synthetic QA only."

with gr.Blocks(title="Film Studio") as app:
    gr.Markdown("# Film Studio\nCreate cinematic vertical shots with FLUX.1 schnell and Wan 2.2, then assemble a short film. Free ZeroGPU quota applies. Download scenes as you go; temporary server files may disappear after restarts.")
    with gr.Tab("1 · Generate scenes"):
        with gr.Row():
            with gr.Column():
                preset_number=gr.Slider(0,7,step=1,value=0,label="Optional Last Light storyboard preset")
                visual=gr.Textbox(value=story[0][1],label="Visual prompt",lines=5)
                motion=gr.Textbox(value="Natural restrained movement; preserve subject and framing.",label="Motion / camera direction",lines=3)
                dialogue=gr.Textbox(value=story[0][0],label="Dialogue / subtitle note (not synthesized yet)",interactive=True)
                seed=gr.Number(value=417,precision=0,label="Seed")
                preview_btn=gr.Button("1. Generate image preview",variant="primary")
                render_selected=gr.Button("2. Animate selected image",variant="primary")
                render=gr.Button("Direct render (image + video)")
            with gr.Column():
                keyframe=gr.Image(label="Selected keyframe — generate or upload",type="filepath")
                preview=gr.Video(label="Generated shot")
                download=gr.File(label="Download shot")
                status=gr.Textbox(label="Status",interactive=False)
        preset_number.change(preset,preset_number,[visual,motion,dialogue],api_name=False)
        preview_btn.click(generate_preview,[visual,seed],keyframe,api_name="generate_preview",concurrency_limit=1)
        render_selected.click(animate_preview,[keyframe,motion,seed],[preview,download,status],api_name="animate_preview",concurrency_limit=1)
        render.click(generate_scene,[visual,motion,seed],[preview,download,status],api_name="generate_scene",concurrency_limit=1)
    with gr.Tab("2 · Assemble film"):
        gr.Markdown("Upload downloaded clips in the order you want. Optional: add your own licensed narration, background music and SRT captions. This editor does not generate speech.")
        clips=gr.File(file_count="multiple",file_types=[".mp4",".mov",".webm"],label="Ordered scene clips")
        narration=gr.Audio(type="filepath",label="Narration / dialogue (optional)")
        soundtrack=gr.Audio(type="filepath",label="Background music (optional)")
        subs=gr.File(file_types=[".srt"],label="Subtitle file (optional)")
        volume=gr.Slider(0,1,value=0.18,step=0.01,label="Music volume")
        assemble=gr.Button("Export film",variant="primary")
        output=gr.Video(label="Final film")
        final_download=gr.File(label="Download MP4")
        info=gr.Textbox(label="Export summary",interactive=False)
        assemble.click(join_scenes,[clips,narration,soundtrack,subs,volume],[output,final_download,info],api_name="join_scenes")
    with gr.Tab("3 · Diagnostics"):
        check=gr.Button("Test editor (no GPU)")
        result=gr.Textbox(label="Test result")
        check.click(studio_check,[],result,api_name="studio_check")
    with gr.Tab("Legacy tools"):
        gr.Interface(make_shot,gr.Number(precision=0),"text")
        gr.Interface(shot_status,gr.Number(precision=0),"text")
        gr.Interface(shot_chunk,[gr.Number(precision=0),gr.Number(precision=0)],"text")
        gr.Interface(start_render, [], "text")
        gr.Interface(render_status, [], "text")
        gr.Interface(download_film, [], gr.File())
        gr.Interface(read_chunk, gr.Number(precision=0), "text")
app.queue().launch(mcp_server=True)
