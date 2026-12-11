"""
merge_lora.py — Merge LoRA weights from Phase 0 SFT into base model weights.

Must be run BEFORE Phase 1 / Phase 2, which train full-precision parameters.

Usage:
    python scripts/merge_lora.py \
        --base_model      /path/to/Qwen3-VL \
        --lora_checkpoint /path/to/phase0/checkpoint-<step> \
        --output_dir      /path/to/phase0/merged

Notes:
    - Only the LLM (and optionally MLP) LoRA adapters are merged.
    - The ZoomOnce adapter weights in the checkpoint are IGNORED — they will be
      freshly initialised by Phase 1 / Phase 2 anyway.
    - The tokenizer / processor / generation_config files are copied from the
      lora_checkpoint (which inherits them from the base model).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="Merge PEFT LoRA weights into base model")
    p.add_argument("--base_model", required=True,
                   help="Path to the original base model (Qwen3-VL-4B-Instruct)")
    p.add_argument("--lora_checkpoint", required=True,
                   help="Path to the LoRA checkpoint produced by Phase 0 SFT")
    p.add_argument("--output_dir", required=True,
                   help="Where to save the merged model")
    p.add_argument("--torch_dtype", default="bfloat16",
                   help="Dtype for merged weights (default: bfloat16)")
    return p.parse_args()

def main():
    args = parse_args()

    lora_ckpt = Path(args.lora_checkpoint)
    output_dir = Path(args.output_dir)

    if not lora_ckpt.exists():
        print(f"LoRA checkpoint not found: {lora_ckpt}")
        sys.exit(1)

    adapter_config = lora_ckpt / "adapter_config.json"
    if not adapter_config.exists():
        print(f"Not a PEFT checkpoint (no adapter_config.json): {lora_ckpt}")
        print("   Make sure you point to a LoRA checkpoint, not a full-model checkpoint.")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Merging LoRA weights")
    print("=" * 60)
    print(f"  Base model      : {args.base_model}")
    print(f"  LoRA checkpoint : {lora_ckpt}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Dtype           : {args.torch_dtype}")
    print()

    import torch
    from transformers import AutoProcessor

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)

    print("Loading base model …")
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.base_model,
            torch_dtype=torch_dtype,
            device_map="cpu",
            trust_remote_code=True,
        )
    except Exception:
        from transformers import AutoModelForCausalLM
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch_dtype,
            device_map="cpu",
            trust_remote_code=True,
        )

    print("Loading LoRA adapter …")
    from peft import PeftModel
    model = PeftModel.from_pretrained(
        base_model,
        str(lora_ckpt),
        torch_dtype=torch_dtype,
    )

    print("Merging LoRA into base weights …")
    merged = model.merge_and_unload()

    print(f"Saving merged model to {output_dir} …")
    merged.save_pretrained(str(output_dir), safe_serialization=True)

    print("Copying processor / tokenizer files …")

    base_gen_cfg = Path(args.base_model) / "generation_config.json"
    if base_gen_cfg.exists():
        shutil.copy2(base_gen_cfg, output_dir / "generation_config.json")
        print(f"  ✓ generation_config.json  (from base_model — always use base to avoid SFT pollution)")

    processor_files = [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.json", "merges.txt",
        "preprocessor_config.json", "processor_config.json",
        "chat_template.jinja",
    ]
    for fname in processor_files:
        for src_dir in [lora_ckpt, Path(args.base_model)]:
            src = src_dir / fname
            if src.exists():
                shutil.copy2(src, output_dir / fname)
                print(f"  ✓ {fname}  (from {src_dir.name})")
                break

    try:
        processor = AutoProcessor.from_pretrained(
            str(lora_ckpt), trust_remote_code=True
        )
        processor.save_pretrained(str(output_dir))
        print("  ✓ processor saved via AutoProcessor")
    except Exception as e:
        print(f"  AutoProcessor save failed ({e}), relying on file copy above")

    print()
    print("=" * 60)
    print("Merge complete!")
    print("=" * 60)
    print(f"Merged model: {output_dir}")
    print()
    print("Next steps:")
    print(f"  # Start Phase 1 (gate calibration):")
    print(f"  export INITIAL_MODEL={output_dir}")
    print(f"  export SKIP_PHASE0=1   # already done")
    print(f"  export SKIP_PHASE1=0   # re-calibrate gate after SFT")
    print(f"  bash scripts/train_zoomin_2phase.sh")
    print("=" * 60)

if __name__ == "__main__":
    main()
