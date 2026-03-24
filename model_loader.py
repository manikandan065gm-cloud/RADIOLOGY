"""
model_loader.py - GPU-optimised with 4-bit quantisation
RTX 4060 8GB VRAM — Phi-2 in 4-bit uses ~2GB VRAM, runs in 15-30s
"""

import logging
import os
from pathlib import Path
from typing import Tuple

import torch

logger = logging.getLogger(__name__)

VISION_MODEL_ID = os.getenv("VISION_MODEL_ID", "openai/clip-vit-base-patch32")
SLM_MODEL_ID = os.getenv("SLM_MODEL_ID", "microsoft/phi-2")
LORA_ADAPTER_PATH = os.getenv("LORA_ADAPTER_PATH", "models/slm_model/lora_adapter")
USE_4BIT = os.getenv("USE_4BIT", "true").lower() == "true"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logger.info(f"Device: {DEVICE} | USE_4BIT: {USE_4BIT}")
if DEVICE == "cuda":
    logger.info(f"GPU: {torch.cuda.get_device_name(0)} | "
                f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

# Singletons
_vision_model = None
_vision_processor = None
_slm_model = None
_slm_tokenizer = None


# ---------------------------------------------------------------------------
# Vision Encoder — lightweight CLIP (600MB, fast)
# ---------------------------------------------------------------------------

def load_vision_encoder():
    global _vision_model, _vision_processor
    if _vision_model is not None:
        return _vision_model, _vision_processor

    logger.info(f"Loading vision encoder: {VISION_MODEL_ID}")
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(VISION_MODEL_ID)
    model = CLIPModel.from_pretrained(
        VISION_MODEL_ID,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()

    _vision_model = model
    _vision_processor = processor
    logger.info("Vision encoder loaded.")
    return _vision_model, _vision_processor


# ---------------------------------------------------------------------------
# Small Language Model — Phi-2 with 4-bit quantisation on GPU
# ---------------------------------------------------------------------------

def load_slm():
    global _slm_model, _slm_tokenizer
    if _slm_model is not None:
        return _slm_model, _slm_tokenizer

    logger.info(f"Loading SLM: {SLM_MODEL_ID} | 4-bit: {USE_4BIT} | device: {DEVICE}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        SLM_MODEL_ID, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if USE_4BIT and DEVICE == "cuda":
        # 4-bit NF4 quantisation — uses ~2GB VRAM instead of 10GB
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            SLM_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Phi-2 loaded in 4-bit NF4 on GPU (~2GB VRAM)")
    elif DEVICE == "cuda":
        # Full float16 on GPU — uses ~6GB VRAM
        model = AutoModelForCausalLM.from_pretrained(
            SLM_MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Phi-2 loaded in float16 on GPU (~6GB VRAM)")
    else:
        # CPU fallback — slow but works
        logger.warning("No GPU detected — running on CPU (slow, ~5 min per report)")
        model = AutoModelForCausalLM.from_pretrained(
            SLM_MODEL_ID,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

    model = _apply_lora_adapter(model)
    model.eval()

    _slm_model = model
    _slm_tokenizer = tokenizer
    logger.info("SLM loaded successfully.")
    return _slm_model, _slm_tokenizer


# ---------------------------------------------------------------------------
# LoRA adapter
# ---------------------------------------------------------------------------

def _apply_lora_adapter(model):
    adapter_path = Path(LORA_ADAPTER_PATH)
    if not adapter_path.exists():
        logger.info("No LoRA adapter found — using base model.")
        return model
    try:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
        logger.info(f"LoRA adapter loaded from {adapter_path}")
    except Exception as exc:
        logger.warning(f"LoRA load failed ({exc}). Using base model.")
    return model


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_visual_features(pil_image, vision_model=None, vision_processor=None):
    if vision_model is None or vision_processor is None:
        vision_model, vision_processor = load_vision_encoder()

    with torch.no_grad():
        inputs = vision_processor(
            images=pil_image, return_tensors="pt"
        ).to(DEVICE)
        # For float16 on GPU
        if DEVICE == "cuda":
            inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v
                      for k, v in inputs.items()}
        feats = vision_model.get_image_features(**inputs)
        return feats, ""


# ---------------------------------------------------------------------------
# LoRA training helper
# ---------------------------------------------------------------------------

def prepare_model_for_lora_training(model):
    from peft import LoraConfig, TaskType, get_peft_model
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model
