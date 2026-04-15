# =========================
# handler.py (FIXED & OPTIMIZED)
# =========================

import torch
import runpod
import base64
import io
from PIL import Image
from diffusers import StableDiffusionXLPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pipe = None

MODEL_MAP = {
    "realvisxlLightning.safetensors": "realserver/realvisxlLightning_v40"
}


def load_model(model_name):
    global pipe
    if pipe is None:
        logger.info("Loading SDXL model...")

        model_id = MODEL_MAP.get(
            model_name,
            "stabilityai/stable-diffusion-xl-base-1.0"
        )

        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            use_safetensors=True
        ).to("cuda")

        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()

        logger.info("Model loaded successfully!")


def apply_loras(lora_names, lora_weights):
    if not lora_names:
        return

    for i, lora in enumerate(lora_names):
        try:
            pipe.load_lora_weights(f"/app/loras/{lora}")
            pipe.fuse_lora(lora_scale=lora_weights[i])
            logger.info(f"Loaded LoRA: {lora}")
        except Exception as e:
            logger.error(f"LoRA error: {str(e)}")


def handler(job):
    try:
        job_input = job.get("input", {})

        prompt = job_input.get("prompt")
        negative_prompt = job_input.get("negative_prompt", "")
        model_name = job_input.get("model")

        if not prompt:
            return {"error": "Prompt is required"}

        steps = int(job_input.get("steps_ksampler1", 8))
        cfg = float(job_input.get("cfg_ksampler1", 2.0))
        seed = int(job_input.get("seed", 42))

        lora_names = job_input.get("lora_names", [])
        lora_weights = job_input.get("lora_strength", [])

        load_model(model_name)

        apply_loras(lora_names, lora_weights)

        generator = torch.Generator("cuda").manual_seed(seed)

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=cfg,
            generator=generator
        ).images[0]

        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")

        img_str = base64.b64encode(buffered.getvalue()).decode()

        return {
            "status": "COMPLETED",
            "output": {
                "image": img_str
            }
        }

    except Exception as e:
        return {
            "error": str(e)
        }


runpod.serverless.start({"handler": handler})

