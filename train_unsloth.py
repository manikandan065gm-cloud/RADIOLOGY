"""
train_unsloth.py
----------------
Fine-tunes Phi-2 on radiology reports using Unsloth + LoRA.

Usage:
  python training/train_unsloth.py --dataset training/data/all_dataset.json --max_steps 300

Training time on RTX 4060 (8GB):
  100 steps  ->  ~10 minutes  (quick test)
  300 steps  ->  ~35 minutes  (good quality)
  600 steps  ->  ~90 minutes  (best quality)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ADAPTER_OUTPUT = ROOT / "models" / "slm_model" / "lora_adapter"
ADAPTER_OUTPUT.mkdir(parents=True, exist_ok=True)

# GPU info at startup
if torch.cuda.is_available():
    logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
    logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
else:
    logger.warning("No GPU detected — training will be very slow on CPU")


def check_unsloth() -> bool:
    try:
        import unsloth
        logger.info(f"Unsloth version: {unsloth.__version__}")
        return True
    except ImportError:
        print("\n" + "="*60)
        print("Unsloth not installed. Run:")
        print("  pip install unsloth")
        print("  pip install trl datasets")
        print("="*60 + "\n")
        return False


def load_dataset_file(dataset_path: str):
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            f"Run first: python training/prepare_dataset.py --dataset all"
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} training samples from {path.name}")
    return data


def train(
    dataset_path: str,
    max_steps: int = 300,
    batch_size: int = 2,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    output_dir: str = None,
    model_name: str = "microsoft/phi-2",
):
    if not check_unsloth():
        sys.exit(1)

    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import Dataset

    output_path = Path(output_dir) if output_dir else ADAPTER_OUTPUT
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Radiology AI — Unsloth Fine-tuning")
    logger.info(f"Model:         {model_name}")
    logger.info(f"Dataset:       {dataset_path}")
    logger.info(f"Max steps:     {max_steps}")
    logger.info(f"Batch size:    {batch_size} (effective: {batch_size * 4})")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info(f"LoRA rank:     {lora_r}")
    logger.info(f"Output:        {output_path}")
    logger.info("=" * 60)

    # ── 1. Load model with Unsloth ────────────────────────────────────
    logger.info("Loading Phi-2 with Unsloth 4-bit quantisation...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )

    # ── 2. Add LoRA adapters ──────────────────────────────────────────
    logger.info(f"Adding LoRA adapters (r={lora_r})...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing=True,
        random_state=42,
    )
    model.print_trainable_parameters()

    # ── 3. Prepare dataset ────────────────────────────────────────────
    import os
    # Fix for Python 3.14 pickle compatibility issue with datasets fingerprinting
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BAR"] = "1"

    raw_data = load_dataset_file(dataset_path)
    split_idx = int(len(raw_data) * 0.9)
    train_data = raw_data[:split_idx]
    eval_data  = raw_data[split_idx:]
    logger.info(f"Train: {len(train_data)} | Eval: {len(eval_data)}")

    eos = tokenizer.eos_token or ""

    # Use pandas DataFrame → Dataset to avoid Python 3.14 pickle fingerprint bug
    import pandas as pd
    train_df = pd.DataFrame([{"text": s["full_text"] + eos} for s in train_data])
    eval_df  = pd.DataFrame([{"text": s["full_text"] + eos} for s in eval_data])
    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    eval_dataset  = Dataset.from_pandas(eval_df,  preserve_index=False)

    # ── 4. Training arguments ─────────────────────────────────────────
    use_bf16 = torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(output_path / "checkpoints"),
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        fp16=not use_bf16,
        bf16=use_bf16,
        warmup_steps=20,
        logging_steps=10,
        save_steps=50,
        eval_strategy="steps",
        eval_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        report_to="none",
        dataloader_num_workers=0,
        seed=42,
    )

    # ── 5. Trainer ────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        args=training_args,
    )

    # ── 6. Train ──────────────────────────────────────────────────────
    logger.info("Starting training — please wait...")
    stats = trainer.train()

    elapsed = stats.metrics.get("train_runtime", 0)
    loss    = stats.metrics.get("train_loss", 0)
    logger.info(f"Training complete in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    logger.info(f"Final training loss: {loss:.4f}")

    # ── 7. Save adapter ───────────────────────────────────────────────
    logger.info(f"Saving LoRA adapter to {output_path}...")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    print("\n" + "="*60)
    print("FINE-TUNING COMPLETE")
    print("="*60)
    print(f"  Adapter saved : {output_path}")
    print(f"  Training loss : {loss:.4f}")
    print(f"  Time taken    : {elapsed/60:.1f} minutes")
    print()
    print("Next: Restart the backend to auto-load the adapter")
    print("  uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000")
    print("="*60)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Phi-2 on radiology reports")
    parser.add_argument("--dataset",   type=str,   default="training/data/all_dataset.json")
    parser.add_argument("--max_steps", type=int,   default=300)
    parser.add_argument("--batch_size",type=int,   default=2)
    parser.add_argument("--lr",        type=float, default=2e-4)
    parser.add_argument("--lora_r",    type=int,   default=16)
    parser.add_argument("--model",     type=str,   default="microsoft/phi-2")
    parser.add_argument("--output",    type=str,   default=None)
    args = parser.parse_args()

    train(
        dataset_path=args.dataset,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        output_dir=args.output,
        model_name=args.model,
    )
