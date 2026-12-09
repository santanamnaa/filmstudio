"""ComfyUI API prompts for one continuous shot."""
FRAME = "Portrait film still. Night ferry terminal seen from an empty pier. A single brass signal lantern glows amber in the foreground on the left. Across the foggy blue harbor a small ferry waits in darkness. Restrained film grain, realistic glass and water, no lettering."
MOTION = "Locked camera on the same pier. The near lantern burns steadily. Across the water one small amber light switches on aboard the distant ferry, making a thin reflection in the ripples. Fog drifts gently. Continuous cinematic shot."
LINE = "There. They saw us."
FLUX = "flux1-schnell-fp8.safetensors"
WAN = "wan2.2_ti2v_5B_fp16.safetensors"
TEXT = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan2.2_vae.safetensors"


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def sampler(model, pos, neg, latent, steps, cfg, scheduler):
    return node("KSampler", model=model, positive=pos, negative=neg, latent_image=latent,
                seed=417, steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler, denoise=1.0)


def flux():
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name=FLUX),
        "2": node("CLIPTextEncode", clip=["1", 1], text=FRAME),
        "3": node("ConditioningZeroOut", conditioning=["2", 0]),
        "4": node("EmptySD3LatentImage", width=576, height=1024, batch_size=1),
        "5": sampler(["1", 0], ["2", 0], ["3", 0], ["4", 0], 4, 1.0, "simple"),
        "6": node("VAEDecode", samples=["5", 0], vae=["1", 2]),
        "7": node("SaveImage", images=["6", 0], filename_prefix="LastLight/keyframe"),
    }


def wan(image):
    return {
        "1": node("UNETLoader", unet_name=WAN, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=TEXT, type="wan", device="default"),
        "3": node("VAELoader", vae_name=VAE),
        "4": node("LoadImage", image=image),
        "5": node("Wan22ImageToVideoLatent", vae=["3", 0], width=576, height=1024,
                  length=97, batch_size=1, start_image=["4", 0]),
        "6": node("ModelSamplingSD3", model=["1", 0], shift=8.0),
        "7": node("CLIPTextEncode", clip=["2", 0], text=MOTION),
        "8": node("CLIPTextEncode", clip=["2", 0], text="camera shake, text, abrupt cuts, flickering foreground"),
        "9": sampler(["6", 0], ["7", 0], ["8", 0], ["5", 0], 20, 5.0, "simple"),
        "10": node("VAEDecode", samples=["9", 0], vae=["3", 0]),
        "11": node("CreateVideo", images=["10", 0], fps=24.0),
        "12": node("SaveVideo", video=["11", 0], filename_prefix="LastLight/shot", format="mp4", codec="h264"),
    }
