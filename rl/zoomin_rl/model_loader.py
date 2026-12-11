from __future__ import annotations

import json
import os
import sys
from typing import Optional

import torch

if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)

def _resolve_hf_dir(model_path: str) -> str:
    if os.path.exists(os.path.join(model_path, "config.json")):
        return model_path
    nested = os.path.join(model_path, "huggingface")
    if os.path.exists(os.path.join(nested, "config.json")):
        return nested
    return model_path

def _find_file(model_path: str, name: str) -> Optional[str]:
    candidates = [
        os.path.join(model_path, name),
        os.path.join(model_path, "huggingface", name),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def is_zoomin_checkpoint(model_path: str) -> bool:
    return _find_file(model_path, "zoomin_config.json") is not None

def _import_zoomin_wrapper():
    zoomin_src = os.environ.get("ZOOMIN_SRC_PATH", "").strip()
    if zoomin_src and zoomin_src not in sys.path:
        sys.path.insert(0, zoomin_src)
    try:
        from modeling.wrapper import Qwen3VLOnePassZoomin
    except ImportError as e:
        raise ImportError(
            "Cannot import ZoomOnce wrapper from modeling.wrapper. "
            "Set ZOOMIN_SRC_PATH to the src directory."
        ) from e
    return Qwen3VLOnePassZoomin

def _find_peft_paths(model_path: str) -> tuple[Optional[str], Optional[str]]:
    """Return (lora_adapter_path, base_model_path) when training_metadata.json records a LoRA adapter."""
    meta_path = os.path.join(model_path, "training_metadata.json")
    if not os.path.exists(meta_path):
        return None, None
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except Exception:
        return None, None

    if not meta.get("adapter_merged"):
        return None, None

    lora_path = None
    for candidate in ("lora_adapter", "_tmp"):
        d = os.path.join(model_path, candidate)
        if os.path.isdir(d):
            lora_path = d
            break
    if lora_path is None:
        bak = meta.get("lora_adapter_backup", "")
        if bak and os.path.isdir(bak):
            lora_path = bak
    if lora_path is None:
        return None, None

    base_path = meta.get("base_model", "")
    if not (base_path and os.path.isdir(base_path)):
        base_path = meta.get("base_model_backup", "")
    if not (base_path and os.path.isdir(base_path)):
        return None, None

    return lora_path, base_path

def _adapter_use_hs_roi(cfg: dict) -> bool:
    raw = os.environ.get("ADAPTER_USE_HS_ROI", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return bool(cfg.get("adapter_use_hs_roi", False))


def load_zoomin_actor(
    model_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = True,
    device: Optional[torch.device] = None,
):
    cfg_path = _find_file(model_path, "zoomin_config.json")
    if cfg_path is None:
        raise FileNotFoundError(f"zoomin_config.json not found under: {model_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    hf_dir = _resolve_hf_dir(model_path)
    is_moe = "moe" in str(model_path).lower() or "moe" in str(cfg.get("model_type", "")).lower()
    base_cls = Qwen3VLMoeForConditionalGeneration if is_moe else Qwen3VLForConditionalGeneration

    use_cuda = device is not None and device.type == "cuda"
    _use_fa2 = use_cuda and os.environ.get("USE_FLASH_ATTN", "1").strip() not in {"0", "false", "no"}
    _fa2_available = False
    if _use_fa2:
        try:
            import flash_attn  # noqa: F401
            _fa2_available = True
            print("[ZoomInLoader] Flash Attention 2 enabled.", flush=True)
        except ImportError:
            print("[ZoomInLoader] flash_attn not installed; using default attention.", flush=True)

    _peft_merge_enabled = os.environ.get("RL_PEFT_MERGE_FP32", "1").strip() not in {"0", "false", "no"}
    _lora_path, _base_path = _find_peft_paths(model_path) if _peft_merge_enabled else (None, None)

    if _lora_path is not None:
        print(
            f"[ZoomInLoader] PEFT fp32-merge mode:\n"
            f"  base_model : {_base_path}\n"
            f"  lora_adapter: {_lora_path}\n"
            f"  (fp32 merge recovers ~5pp bf16-precision loss; final dtype={torch_dtype})",
            flush=True,
        )
        from peft import PeftModel
        _base_kwargs: dict = dict(
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
        )
        if os.path.isdir(_base_path):
            _base_kwargs["local_files_only"] = True
        if _fa2_available:
            _base_kwargs["attn_implementation"] = "flash_attention_2"
        _raw_base = base_cls.from_pretrained(_base_path, **_base_kwargs)
        _peft_model = PeftModel.from_pretrained(_raw_base, _lora_path, is_trainable=False)
        _merged = _peft_model.merge_and_unload()
        del _peft_model, _raw_base
        if torch_dtype != torch.float32:
            _merged = _merged.to(torch_dtype)
        if use_cuda:
            _merged = _merged.to(device)
        base_model = _merged
    else:
        if _peft_merge_enabled:
            print(
                "[ZoomInLoader] lora_adapter/ not found or base_model not accessible — "
                "loading pre-merged bf16 weights (standard path).",
                flush=True,
            )
        from_pretrained_kwargs: dict = dict(
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
        )
        if use_cuda:
            from_pretrained_kwargs["device_map"] = {"": device}
        else:
            from_pretrained_kwargs["device_map"] = "cpu"
        if _fa2_available:
            from_pretrained_kwargs["attn_implementation"] = "flash_attention_2"
        base_model = base_cls.from_pretrained(hf_dir, **from_pretrained_kwargs)

    processor = AutoProcessor.from_pretrained(hf_dir, trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=trust_remote_code)

    Qwen3VLOnePassZoomin = _import_zoomin_wrapper()
    wrapped = Qwen3VLOnePassZoomin(
        base_model=base_model,
        processor=processor,
        tokenizer=tokenizer,
        roi_layers=cfg.get("roi_layers", [19]),
        inject_layers=cfg.get("inject_layers", [20, 21, 22, 26]),
        vision_extract_layer=cfg.get("vision_extract_layer", -1),
        gate_mode=cfg.get("gate_mode", "hard"),
        chunk_k=cfg.get("chunk_k", 256),
        hard_q_thr=cfg.get("hard_q_thr", 0.7),
        hard_min_area=cfg.get("hard_min_area", 3),
        hard_alpha=cfg.get("hard_alpha", 0.7),
        hard_smooth_k=cfg.get("hard_smooth_k", 1),
        hard_top_k=cfg.get("hard_top_k", 3),
        hard_pad=cfg.get("hard_pad", 0),
        hard_pad_ratio=cfg.get("hard_pad_ratio", 0.25),
        hard_square=cfg.get("hard_square", False),
        adapter_type=cfg.get("adapter_type", "prior_corrected"),
        adapter_ffn_mult=cfg.get("adapter_ffn_mult", 4),
        crossattn_d_head=cfg.get("crossattn_d_head", 1024),
        adapter_use_hs_roi=_adapter_use_hs_roi(cfg),
    )

    gen_cfg_path = _find_file(model_path, "generation_config.json")
    if gen_cfg_path is not None:
        try:
            from transformers import GenerationConfig
            gen_cfg = GenerationConfig.from_pretrained(os.path.dirname(gen_cfg_path))
            base_model.generation_config = gen_cfg
            print(f"[ZoomInLoader] loaded generation_config from {gen_cfg_path}", flush=True)
        except Exception as e:
            print(f"[ZoomInLoader] WARNING: could not load generation_config: {e}", flush=True)

    adapter_path = _find_file(model_path, "zoomin_adapter_state.pt")
    if adapter_path is None:
        print("[ZoomInLoader] WARNING: zoomin_adapter_state.pt not found; using random adapters.", flush=True)
        if device is None or device.type != "cuda":
            wrapped.to(torch_dtype)
        return wrapped

    adapter_state = torch.load(adapter_path, map_location="cpu", weights_only=True)
    fixed = []
    for k, v in adapter_state.items():
        if "beta_raw" in k and torch.is_tensor(v) and v.dim() == 0:
            adapter_state[k] = v.unsqueeze(0)
            fixed.append(k)
    if fixed:
        print(f"[ZoomInLoader] upgraded 0D->1D beta_raw keys: {fixed}", flush=True)

    missing, unexpected = wrapped._adapters.load_state_dict(adapter_state, strict=False)
    if missing:
        print(f"[ZoomInLoader] missing adapter keys: {missing}", flush=True)
    if unexpected:
        print(f"[ZoomInLoader] unexpected adapter keys: {unexpected}", flush=True)
    print(f"[ZoomInLoader] loaded adapter weights from {adapter_path}", flush=True)

    if device is not None and device.type == "cuda":
        wrapped._adapters.to(device=device, dtype=torch.float32)
    else:
        wrapped._adapters.float()
        wrapped.model.to(torch_dtype)

    return wrapped
