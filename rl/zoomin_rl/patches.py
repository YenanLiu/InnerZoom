from __future__ import annotations

import threading
from typing import Any

import torch

from .model_loader import is_zoomin_checkpoint, load_zoomin_actor

_PATCH_LOCK = threading.Lock()
_PATCHED = False

def _dtype_from_kwargs(kwargs: dict[str, Any]) -> torch.dtype:
    dt = kwargs.get("torch_dtype", None)
    return dt if isinstance(dt, torch.dtype) else torch.bfloat16

def apply_runtime_patches() -> None:
    """
    Patch HF AutoModel loaders so VERL can load ZoomOnce wrapper
    without editing VERL source files.
    """
    global _PATCHED
    with _PATCH_LOCK:
        if _PATCHED:
            return

        import transformers

        def _patch_cls(auto_cls):
            orig = auto_cls.from_pretrained
            if hasattr(auto_cls, "_zoomin_orig_from_pretrained"):
                return
            auto_cls._zoomin_orig_from_pretrained = orig

            def _wrapped(cls, pretrained_model_name_or_path, *args, **kwargs):
                path = pretrained_model_name_or_path
                if isinstance(path, str) and is_zoomin_checkpoint(path):
                    dtype = _dtype_from_kwargs(kwargs)
                    print(
                        f"[ZoomInPatch] loading ZoomOnce wrapper for checkpoint: {path}",
                        flush=True,
                    )
                    return load_zoomin_actor(
                        model_path=path,
                        torch_dtype=dtype,
                        trust_remote_code=bool(kwargs.get("trust_remote_code", True)),
                    )
                return cls._zoomin_orig_from_pretrained(path, *args, **kwargs)

            auto_cls.from_pretrained = classmethod(_wrapped)

        _patch_cls(transformers.AutoModel)
        _patch_cls(transformers.AutoModelForCausalLM)
        if hasattr(transformers, "AutoModelForImageTextToText"):
            _patch_cls(transformers.AutoModelForImageTextToText)
        if hasattr(transformers, "AutoModelForVision2Seq"):
            _patch_cls(transformers.AutoModelForVision2Seq)

        _PATCHED = True
        print("[ZoomInPatch] runtime model-loading patches applied.", flush=True)
