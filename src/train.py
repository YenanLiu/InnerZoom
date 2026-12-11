from __future__ import annotations
import gc
import json
import os
import random
import importlib.util
import sys
import math
import shutil
import re
import time
import threading
import traceback
from pathlib import Path
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from accelerate import Accelerator
from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)
from torch.optim.lr_scheduler import LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import compute_weighted_ce_loss
from src.losses_roi_supervision import (
    compute_batch_roi_coverage_loss,
    compute_differentiable_heat_loss,
    compute_roi_coverage_metrics,
    ROICoverageTracker,
)
from src.modeling.adapters import dual_slot_separation_loss, dual_slot_attention_overlap_loss
from src.args import TrainArgs
from src.data.data_processor import make_supervised_data_module
from src.modeling.wrapper import Qwen3VLOnePassZoomin
try:
    from debug.dump_zoomin import dump_zoomin_debug
except Exception:
    dump_zoomin_debug = None
try:
    from src.eval import run_evaluation
    eval_available = True
    eval_import_error = None
except Exception as e:
    eval_available = False
    eval_import_error = f"{type(e).__name__}: {e}"

def _str_to_bool(value):
    """Convert string to boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower_val = value.lower().strip()
        if lower_val in ("true", "1", "yes", "on"):
            return True
        elif lower_val in ("false", "0", "no", "off", ""):
            return False
        else:
            raise ValueError(f"Cannot convert '{value}' to boolean")
    return bool(value)

def parse_args() -> TrainArgs:
    import argparse
    p = argparse.ArgumentParser()
    defaults = asdict(TrainArgs())

    for k, v in defaults.items():
        if v is None:
            p.add_argument(f"--{k}", type=str, default=None)
            continue

        t = type(v)

        if t is bool:
            p.add_argument(f"--{k}", nargs='?', const=not v, type=_str_to_bool, default=v)
        elif isinstance(v, list):
            p.add_argument(f"--{k}", nargs="+", type=int, default=v)
        else:
            p.add_argument(f"--{k}", type=t, default=v)

    return TrainArgs(**vars(p.parse_args()))

def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Parse torch_dtype string to torch.dtype (supports common aliases)."""
    s = (dtype_str or "").lower().strip()
    if s in ("bfloat16", "bf16"):
        return torch.bfloat16
    if s in ("float16", "fp16"):
        return torch.float16
    if s in ("float32", "fp32"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32

def _resolve_train_llm_start(args) -> int | None:
    start = args.train_llm_layers_start
    if args.train_llm_from_roi:
        roi_layers = args.roi_layers or []
        if roi_layers:
            start = min(roi_layers)
    if start is None:
        return None
    start = int(start)
    if start < 0:
        return None
    return start

def _apply_lora_layer_freeze(model, start_layer: int | None) -> None:
    if start_layer is None:
        return
    pattern = re.compile(r"layers\.(\d+)\.")
    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        match = pattern.search(name)
        if not match:
            continue
        layer_idx = int(match.group(1))
        param.requires_grad = layer_idx >= start_layer

def _apply_llm_layer_freeze(llm, start_layer: int | None, train_flag: bool, accelerator: Accelerator) -> bool:
    if start_layer is None or llm is None or not hasattr(llm, "layers"):
        return False
    for i, layer in enumerate(llm.layers):
        _set_requires_grad(layer, bool(train_flag) and i >= start_layer)
    if accelerator is not None and accelerator.is_main_process:
        print(f"Training LLM layers {start_layer}-{len(llm.layers)-1}")
    return True

def _enable_gradient_checkpointing_inputs(model) -> None:
    """Ensure inputs require grad for checkpointing to avoid None gradients."""
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if hasattr(model, "get_input_embeddings"):
        embeddings = model.get_input_embeddings()
        if embeddings is not None:
            def make_inputs_require_grad(module, input, output):
                if output is not None:
                    output.requires_grad_(True)
            embeddings.register_forward_hook(make_inputs_require_grad)

def _disable_cache_for_checkpointing(model) -> None:
    if hasattr(model, "config") and getattr(model.config, "use_cache", None):
        model.config.use_cache = False

def _all_reduce_mean(value: float, accelerator: Accelerator) -> float:
    """Compute mean across all ranks for logging."""
    if accelerator is None or accelerator.num_processes <= 1:
        return float(value)
    try:
        tensor = torch.tensor([float(value)], device=accelerator.device)
        reduced = accelerator.reduce(tensor, reduction="mean")
        return float(reduced.item())
    except Exception:
        return float(value)

def _is_node_main_process(accelerator: Accelerator) -> bool:
    """Print on global main rank and on local_rank=0 for each node."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return bool(accelerator.is_main_process or local_rank == 0)

def _print_oom_diagnostic(phase: str, global_step: int, num_steps: int) -> None:
    """Print a clear CUDA-OOM diagnostic so the crash is never silent."""
    rank = int(os.environ.get("RANK", "0"))
    node = os.environ.get("HOSTNAME", os.environ.get("NODE_NAME", "?"))
    msg = f"\n{'='*70}\n[CUDA OOM] Rank={rank} Node={node} | {phase} | Step={global_step}/{num_steps}\n"
    if torch.cuda.is_available():
        try:
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved  = torch.cuda.memory_reserved()  / 1e9
            msg += f"  GPU memory: allocated={allocated:.1f}GB  reserved={reserved:.1f}GB\n"
        except Exception:
            pass
    max_px = int(os.environ.get("MAX_PIXELS", 0))
    if max_px:
        tiles = max_px // (28 * 28)
        msg += f"  MAX_PIXELS={max_px} ({tiles} tiles) — consider reducing to ≤3584 tiles for 8B+ZeRO-2\n"
    ds_cfg = os.environ.get("DEEPSPEED_CONFIG", "?")
    msg += f"  DEEPSPEED_CONFIG={ds_cfg} — for 8B models prefer zero3 to avoid replicating gradients\n"
    msg += "="*70
    print(msg, flush=True)
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

def _get_or_create_gloo_barrier_group():
    """Create one shared gloo group for CPU-side barriers outside eval.py."""
    try:
        import torch.distributed as dist
        import datetime
        if not (dist.is_available() and dist.is_initialized()):
            return None
        cached = getattr(_get_or_create_gloo_barrier_group, "_cached_group", None)
        if cached is not None:
            return cached
        group = dist.new_group(
            backend="gloo",
            timeout=datetime.timedelta(minutes=30),
            use_local_synchronization=True,
        )
        _get_or_create_gloo_barrier_group._cached_group = group
        return group
    except Exception:
        return None

def _timed_barrier(accelerator: Accelerator, timeout_s: int = 180, tag: str = "barrier") -> None:
    """Fail-fast barrier that prefers gloo to avoid NCCL watchdog issues."""
    if accelerator is None:
        return
    event = threading.Event()
    err = [None]

    def _barrier_thread():
        try:
            import torch.distributed as dist
            gloo_group = _get_or_create_gloo_barrier_group()
            if gloo_group is not None and dist.is_available() and dist.is_initialized():
                dist.barrier(group=gloo_group)
            else:
                accelerator.wait_for_everyone()
            event.set()
        except Exception as e:
            err[0] = e
            event.set()

    thread = threading.Thread(target=_barrier_thread, daemon=True)
    thread.start()

    if not event.wait(timeout=timeout_s):
        print(f"[Rank {accelerator.process_index}] {tag} timeout after {timeout_s}s", flush=True)
        sys.exit(1)
    if err[0]:
        print(f"[Rank {accelerator.process_index}] {tag} error: {err[0]}", flush=True)
        sys.exit(1)

def _prepare_output_dir(args: TrainArgs, accelerator: Accelerator) -> None:
    """Prepare output directory on main rank and synchronize all ranks."""
    output_dir_timeout_s = int(os.environ.get("OUTPUT_DIR_BARRIER_TIMEOUT_S", "1800"))
    delete_stale_async = os.environ.get("OUTPUT_DIR_ASYNC_STALE_DELETE", "1") not in ("0", "false", "False", "no", "NO")

    if accelerator.is_main_process:
        out_dir = str(args.output_dir)
        print(f"[Rank {accelerator.process_index}] Preparing output dir: {out_dir}", flush=True)
        if args.overwrite_output_dir and os.path.exists(out_dir):
            if os.path.isdir(out_dir):
                ts = time.strftime("%Y%m%d_%H%M%S")
                stale_dir = f"{out_dir}.stale.{ts}"
                try:
                    os.replace(out_dir, stale_dir)
                    print(f"[Rank {accelerator.process_index}] Moved existing output dir to: {stale_dir}", flush=True)
                    os.makedirs(out_dir, exist_ok=True)
                    if delete_stale_async:
                        def _cleanup():
                            try:
                                shutil.rmtree(stale_dir, ignore_errors=True)
                                print(f"[Rank {accelerator.process_index}] Deleted stale dir in background: {stale_dir}", flush=True)
                            except Exception as e:
                                print(f"[Rank {accelerator.process_index}] Warning: stale dir cleanup failed: {e}", flush=True)
                        threading.Thread(target=_cleanup, daemon=True).start()
                    else:
                        shutil.rmtree(stale_dir, ignore_errors=True)
                except Exception as e:
                    print(
                        f"[Rank {accelerator.process_index}] Warning: rename stale-dir failed ({e}), "
                        f"falling back to direct delete of {out_dir}",
                        flush=True,
                    )
                    shutil.rmtree(out_dir, ignore_errors=True)
                    os.makedirs(out_dir, exist_ok=True)
            else:
                os.remove(out_dir)
                os.makedirs(out_dir, exist_ok=True)
        else:
            os.makedirs(out_dir, exist_ok=True)

    _timed_barrier(accelerator, timeout_s=output_dir_timeout_s, tag="output-dir")

def _write_checkpoint_marker(path: str, content: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)
    try:
        os.sync()
    except Exception:
        pass

def _wait_for_checkpoint_marker(
    start_marker: str,
    complete_marker: str,
    failed_marker: str,
    timeout_s: int,
    accelerator: Accelerator,
    checkpoint_name: str,
) -> None:
    """Wait for rank 0 to finish checkpoint save without distributed collectives."""
    if accelerator is None or accelerator.is_main_process:
        return

    deadline = time.time() + timeout_s
    warned = False

    while time.time() < deadline:
        if os.path.exists(failed_marker):
            try:
                with open(failed_marker, "r") as f:
                    reason = f.read().strip()
            except Exception:
                reason = "unknown save failure"
            raise RuntimeError(f"Checkpoint {checkpoint_name} failed on main process: {reason}")

        try:
            start_mtime = os.path.getmtime(start_marker)
        except FileNotFoundError:
            start_mtime = None

        if start_mtime is not None:
            try:
                complete_mtime = os.path.getmtime(complete_marker)
                if complete_mtime >= start_mtime:
                    return
            except FileNotFoundError:
                pass
            if not warned:
                print(
                    f"[Rank {accelerator.process_index}] Waiting for main process to finish saving {checkpoint_name}...",
                    flush=True,
                )
                warned = True

        time.sleep(2.0)

    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for checkpoint markers for {checkpoint_name}"
    )

def _setup_tensorboard(args: TrainArgs, accelerator: Accelerator):
    """Setup tensorboard logging if requested (independent of wandb)"""
    if args.report_to and "tensorboard" in args.report_to.lower():
        try:
            from torch.utils.tensorboard import SummaryWriter
            log_dir = args.logging_dir if args.logging_dir else os.path.join(args.output_dir, "logs")
            if accelerator.is_main_process:
                os.makedirs(log_dir, exist_ok=True)
            _timed_barrier(accelerator, timeout_s=180, tag="tensorboard-dir")
            return SummaryWriter(log_dir=log_dir) if accelerator.is_main_process else None
        except ImportError:
            if accelerator.is_main_process:
                print("Warning: tensorboard not available, skipping tensorboard logging (wandb will still work)")
            return None
        except Exception as e:
            if accelerator.is_main_process:
                print(f"Warning: Failed to initialize tensorboard: {e} (wandb will still work)")
            return None
    return None

def _setup_wandb(args: TrainArgs, accelerator: Accelerator):
    """Setup wandb logging if requested (independent of tensorboard)"""
    if not args.report_to or "wandb" not in args.report_to.lower():
        return None
    if not accelerator.is_main_process:
        return None
    try:
        import wandb
        if args.wandb_api_key:
            os.environ["WANDB_API_KEY"] = args.wandb_api_key

        args_dict = asdict(args)
        config_dict = {}
        for key, value in args_dict.items():
            if isinstance(value, (str, int, float, bool, list, type(None))):
                config_dict[key] = value
            else:
                config_dict[key] = str(value)

        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name if args.wandb_run_name else None,
            entity=args.wandb_entity if args.wandb_entity else None,
            config=config_dict,
        )
        return wandb
    except ImportError:
        if accelerator.is_main_process:
            print("Warning: wandb not available, skipping wandb logging (tensorboard will still work)")
        return None
    except Exception as e:
        if accelerator.is_main_process:
            print(f"Warning: Failed to initialize wandb: {e} (tensorboard will still work)")
        return None

def _log_metrics(writer, wandb_logger, metrics: dict, step: int):
    """Log metrics to tensorboard and/or wandb."""
    if not metrics:
        return
    if writer is not None:
        try:
            for key, value in metrics.items():
                if value is not None:
                    writer.add_scalar(key, float(value), step)
        except Exception as e:
            print(f"Warning: Failed to log to tensorboard: {e}")
    if wandb_logger is not None:
        try:
            wandb_metrics = {k: v for k, v in metrics.items() if v is not None}
            if wandb_metrics:
                wandb_logger.log({**wandb_metrics, "global_step": step}, step=step)
        except Exception as e:
            print(f"Warning: Failed to log to wandb: {e}")

def _save_checkpoint_merged(
    model, processor, output_dir, checkpoint_name, args, accelerator, model_cls, model_kwargs
):
    """
    Save checkpoint with automatic adapter merging for PEFT models.
    Thread-safe for multi-GPU distributed training.
    """
    save_start = time.time()

    if accelerator.is_main_process:
        print(f"\n{'='*70}")
        print(f"💾 Saving: {checkpoint_name}")
        print(f"{'='*70}")

    ckpt_dir = os.path.join(output_dir, checkpoint_name)
    start_marker = os.path.join(ckpt_dir, ".save_started")
    complete_marker = os.path.join(ckpt_dir, ".save_complete")
    failed_marker = os.path.join(ckpt_dir, ".save_failed")
    checkpoint_wait_timeout_s = 1800

    if accelerator.is_main_process:
        os.makedirs(ckpt_dir, exist_ok=True)
        for stale_marker in (complete_marker, failed_marker):
            if os.path.exists(stale_marker):
                try:
                    os.remove(stale_marker)
                except Exception:
                    pass
        _write_checkpoint_marker(
            start_marker,
            content=f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {checkpoint_name}\n",
        )
    else:
        _wait_for_checkpoint_marker(
            start_marker=start_marker,
            complete_marker=complete_marker,
            failed_marker=failed_marker,
            timeout_s=checkpoint_wait_timeout_s,
            accelerator=accelerator,
            checkpoint_name=checkpoint_name,
        )

    raw = accelerator.unwrap_model(model)
    to_save = raw.model if hasattr(raw, "model") else raw
    is_peft = hasattr(to_save, "peft_config")

    if accelerator.is_main_process:
        lora_adapter_dir = None
        try:
            if is_peft:
                print(f"[PEFT] Merging adapter into base model...")
                from peft import PeftModel

                lora_adapter_dir = os.path.join(ckpt_dir, "lora_adapter")
                os.makedirs(lora_adapter_dir, exist_ok=True)

                to_save.save_pretrained(lora_adapter_dir, safe_serialization=True)

                num_params = sum(p.numel() for p in to_save.parameters())
                param_gb = num_params * 2 / 1e9
                if param_gb > 50:
                    print(f"Large model detected ({param_gb:.1f}GB params). CPU merge may be slow or OOM.")
                    print(f"    Consider using smaller base model or increase system RAM.")

                _MERGE_EXCLUDE_KEYS = ("device_map", "torch_dtype", "attn_implementation")
                merge_kwargs = {k: v for k, v in model_kwargs.items() if k not in _MERGE_EXCLUDE_KEYS}
                merge_kwargs["device_map"] = "cpu"
                merge_kwargs["torch_dtype"] = torch.float32
                merge_kwargs["attn_implementation"] = "eager"
                merge_kwargs["low_cpu_mem_usage"] = True
                _original_dtype = model_kwargs.get("torch_dtype", torch.bfloat16)
                _mnop = args.model_name_or_path
                _ckpt_pattern = re.compile(r"/checkpoint-\d+$")
                if _ckpt_pattern.search(_mnop):
                    print(
                        f"WARNING: model_name_or_path looks like a checkpoint directory "
                        f"({_mnop}), NOT the original base model. PEFT merge may produce "
                        f"incorrect weights. Pass the original base model path via "
                        f"--model_name_or_path."
                    )
                if os.path.isdir(_mnop):
                    merge_kwargs["local_files_only"] = True

                print(f"[PEFT] Loading base model in fp32 (attn=eager) for merge...")
                base_model = model_cls.from_pretrained(args.model_name_or_path, **merge_kwargs)
                peft_model = PeftModel.from_pretrained(base_model, lora_adapter_dir, is_trainable=False)

                _lora_norms = []
                for _n, _p in peft_model.named_parameters():
                    if "lora_B" in _n and _p.numel() > 0:
                        _lora_norms.append((_n, _p.data.float().norm().item()))
                _nonzero = sum(1 for _, n in _lora_norms if n > 1e-8)
                print(f"[PEFT] LoRA-B verification: {_nonzero}/{len(_lora_norms)} layers have non-zero weights")
                if _nonzero == 0 and len(_lora_norms) > 0:
                    print(
                        "CRITICAL: All LoRA-B weights are zero — adapter was NOT loaded! "
                        "Merged model will be identical to base model (Phase training lost). "
                        "Check lora_adapter/ key format vs PeftModel expectations."
                    )

                merged = peft_model.merge_and_unload()

                if _original_dtype != torch.float32:
                    print(f"[PEFT] Casting merged model from fp32 → {_original_dtype} for saving...")
                    merged = merged.to(_original_dtype)

                merged.save_pretrained(ckpt_dir, safe_serialization=True, max_shard_size="5GB")
                if hasattr(merged, "generation_config") and merged.generation_config:
                    merged.generation_config.save_pretrained(ckpt_dir)

                del base_model, peft_model, merged
                gc.collect()
                torch.cuda.empty_cache()

                print(f"✓ Merged model saved (fp32 merge → {_original_dtype})")

            else:
                print(f"[Standard] Saving full model...")
                try:
                    state_dict = accelerator.get_state_dict(model)
                    if to_save is not raw:
                        state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items() if k.startswith("model.")}
                    to_save.save_pretrained(
                        ckpt_dir,
                        state_dict=state_dict,
                        safe_serialization=True,
                        max_shard_size="5GB",
                        save_function=accelerator.save
                    )
                except Exception as e:
                    print(f"Warning: State gather failed ({e}), using local save")
                    to_save.save_pretrained(ckpt_dir, safe_serialization=True, max_shard_size="5GB")

                if hasattr(to_save, "generation_config") and to_save.generation_config:
                    to_save.generation_config.save_pretrained(ckpt_dir)
                print(f"✓ Model saved")

            if hasattr(raw, "_adapters") and raw._adapters:
                adapter_state = {k: v.cpu() for k, v in raw._adapters.state_dict().items()}
                adapter_save_path = os.path.join(ckpt_dir, "zoomin_adapter_state.pt")
                torch.save(adapter_state, adapter_save_path)
                print(f"✓ ZooMin adapter weights saved → {adapter_save_path}")

            if not args.save_only_model:
                processor.save_pretrained(ckpt_dir)

            _meta_dict = {
                "checkpoint": checkpoint_name,
                "adapter_merged": is_peft,
                "merge_dtype": "float32" if is_peft else None,
                "base_model": args.model_name_or_path,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(os.path.join(ckpt_dir, "training_metadata.json"), 'w') as f:
                json.dump(_meta_dict, f, indent=2)

            if args.mode == "zoomin_onepass":
                with open(os.path.join(ckpt_dir, "zoomin_config.json"), 'w') as f:
                    json.dump({
                        "roi_layers": list(args.roi_layers),
                        "inject_layers": list(args.inject_layers),
                        "vision_extract_layer": args.vision_extract_layer,
                        "gate_mode": args.gate_mode,
                        "chunk_k": args.chunk_k,
                        "hard_q_thr": args.hard_q_thr,
                        "hard_min_area": getattr(args, "hard_min_area", 3),
                        "hard_alpha": getattr(args, "hard_alpha", 0.7),
                        "hard_smooth_k": getattr(args, "hard_smooth_k", 1),
                        "hard_top_k": args.hard_top_k,
                        "hard_pad": getattr(args, "hard_pad", 0),
                        "hard_pad_ratio": args.hard_pad_ratio,
                        "hard_square": getattr(args, "hard_square", False),
                        "adapter_type": args.adapter_type,
                        "crossattn_d_head": getattr(args, "crossattn_d_head", 512),
                        "adapter_ffn_mult": getattr(args, "adapter_ffn_mult", 4),
                        "adapter_use_hs_roi": getattr(args, "adapter_use_hs_roi", True),
                    }, f, indent=2)

            if not args.save_only_model:
                _cleanup_old_checkpoints(output_dir, int(args.save_total_limit), accelerator)

            _write_checkpoint_marker(
                complete_marker,
                content=f"{time.strftime('%Y-%m-%d %H:%M:%S')} complete {checkpoint_name}\n",
            )
            print(f"✓ Sentinel written: {complete_marker}")

        except Exception as e:
            print(f"Save FAILED: {e}")
            traceback.print_exc()
            try:
                _write_checkpoint_marker(failed_marker, content=f"{type(e).__name__}: {e}\n")
            except Exception:
                pass
            if lora_adapter_dir and os.path.exists(lora_adapter_dir):
                shutil.rmtree(lora_adapter_dir, ignore_errors=True)
            raise

    _wait_for_checkpoint_marker(
        start_marker=start_marker,
        complete_marker=complete_marker,
        failed_marker=failed_marker,
        timeout_s=checkpoint_wait_timeout_s,
        accelerator=accelerator,
        checkpoint_name=checkpoint_name,
    )

    if accelerator.is_main_process:
        print(f"✓ Save completed ({time.time() - save_start:.1f}s)\n")

def _run_and_log_evaluation(
    model, processor, tokenizer, args, accelerator, writer, wandb_logger,
    checkpoint_name, global_step, epoch, is_zoomin, eval_available,
    roi_coverage_tracker=None,
):
    """Run evaluation and log metrics. All ranks participate."""
    rank_prefix = f"[Rank {accelerator.process_index}] " if accelerator is not None else ""
    print(f"{rank_prefix}Entering evaluation @ step={global_step}, epoch={epoch+1}", flush=True)

    if not eval_available:
        err_detail = f" Error: {eval_import_error}" if eval_import_error else ""
        print(f"{rank_prefix}Eval skipped: eval module unavailable (failed to import src.eval).{err_detail}", flush=True)
        return False
    if not args.eval_datasets:
        print(f"{rank_prefix}Eval skipped: args.eval_datasets is empty.", flush=True)
        return False

    datasets_to_eval = [d.strip() for d in args.eval_datasets.split(",") if d.strip()]
    if not datasets_to_eval:
        print(f"{rank_prefix}Eval skipped: parsed dataset list is empty.", flush=True)
        return False

    original_mode = model.training
    eval_success = False

    try:
        model.zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()

        if accelerator.is_main_process and is_zoomin:
            raw_model_for_debug = accelerator.unwrap_model(model)
            adapter_scale_info = []
            _using_zero3 = False
            try:
                import deepspeed
                _using_zero3 = (
                    hasattr(deepspeed, "runtime") and
                    getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None) is not None and
                    getattr(accelerator.state.deepspeed_plugin, "zero_stage", 0) == 3
                )
            except Exception:
                pass
            if not _using_zero3:
                for _p in raw_model_for_debug.parameters():
                    if hasattr(_p, "ds_id"):
                        _using_zero3 = True
                    break

            if hasattr(raw_model_for_debug, '_adapters') and raw_model_for_debug._adapters:
                for layer_name, adapter in raw_model_for_debug._adapters.items():
                    if hasattr(adapter, 'scale'):
                        scale_val = adapter.scale.item()
                    else:
                        scale_val = None

                    if _using_zero3:
                        proj_mean = proj_std = None
                    elif hasattr(adapter, 'proj'):
                        try:
                            proj_mean = adapter.proj.weight.data.float().mean().item()
                            proj_std  = adapter.proj.weight.data.float().std().item()
                            if proj_mean != proj_mean or proj_std != proj_std:
                                proj_mean = proj_std = None
                                _using_zero3 = True
                        except Exception:
                            proj_mean = proj_std = None
                    else:
                        proj_mean = proj_std = None

                    adapter_scale_info.append((layer_name, scale_val, proj_mean, proj_std))
            else:
                print(f"[EVAL @ Step {global_step}] WARNING: No adapters found in model!", flush=True)

            roi_cov_str = "N/A"
            if roi_coverage_tracker is not None:
                try:
                    roi_m = roi_coverage_tracker.get_metrics(accelerator=None)
                    if roi_m and roi_m.get('total_samples', 0) > 0:
                        hit1 = roi_m['top1_coverage'] * 100
                        hitk = roi_m['topk_coverage'] * 100
                        n    = roi_m['total_samples']
                        roi_cov_str = f"local Hit@1={hit1:.1f}%  Hit@K={hitk:.1f}%  (n={n})"
                except Exception:
                    pass

            print(f"\n[EVAL DIAG @ Step {global_step} | Epoch {epoch+1}]", flush=True)
            if _using_zero3:
                print(f"  ℹ️  DeepSpeed ZeRO-3 detected: adapter weight stats unavailable outside forward pass (params sharded across ranks)", flush=True)
            if adapter_scale_info:
                scale_log = {}
                for layer_name, scale_val, proj_mean, proj_std in adapter_scale_info:
                    scale_str = f"{scale_val:.6f}" if scale_val is not None else "N/A (no .scale attr)"
                    proj_str  = (f"mean={proj_mean:.6f} std={proj_std:.6f}"
                                 if proj_mean is not None else "mean=N/A std=N/A (ZeRO-3 sharded)")
                    print(f"  Adapter Layer-{layer_name}: scale={scale_str}  proj_weight {proj_str}", flush=True)
                    if scale_val is not None:
                        scale_log[f"eval/adapter_scale_layer{layer_name}"] = scale_val
                if scale_log:
                    _log_metrics(writer, wandb_logger, scale_log, global_step)
            print(f"  ROI Coverage (training tracker): {roi_cov_str}", flush=True)
            print("", flush=True)

        if accelerator.is_main_process and (global_step == 0 or global_step % 100 == 0):
            print(f"\n{'='*80}", flush=True)
            print(f"[DEBUG] Model Parameter Status @ Step {global_step}", flush=True)
            print(f"{'='*80}", flush=True)
            raw_model_for_debug = accelerator.unwrap_model(model)
            print(f"Model type: {type(raw_model_for_debug)}", flush=True)
            print(f"Is zoomin wrapper: {hasattr(raw_model_for_debug, '_adapters')}", flush=True)
            mlp_params_found = 0
            mlp_params_trainable = 0
            sample_mlp_params = []
            for name, param in raw_model_for_debug.named_parameters():
                if 'mlp' in name.lower() or 'merger' in name.lower():
                    mlp_params_found += 1
                    if param.requires_grad:
                        mlp_params_trainable += 1
                        if len(sample_mlp_params) < 3:
                            sample_mlp_params.append((name, param.data.mean().item(), param.data.std().item()))
            print(f"\nMLP Parameters: found={mlp_params_found}, trainable={mlp_params_trainable}", flush=True)
            if sample_mlp_params:
                for name, mean, std in sample_mlp_params:
                    print(f"  {name[:60]}: mean={mean:.6f}, std={std:.6f}", flush=True)
            else:
                print(f"  WARNING: No trainable MLP parameters found!", flush=True)
            print(f"{'='*80}\n", flush=True)

        raw_model = accelerator.unwrap_model(model)
        base_model = raw_model.model if hasattr(raw_model, "model") else raw_model
        if hasattr(base_model, "config") and not getattr(base_model.config, "name_or_path", None):
            base_model.config.name_or_path = args.model_name_or_path

        eval_metrics = run_evaluation(
            model=raw_model,
            processor=processor,
            tokenizer=tokenizer,
            datasets=datasets_to_eval,
            output_dir=os.path.join(args.output_dir, "eval_results"),
            checkpoint_name=checkpoint_name,
            global_step=global_step,
            epoch=epoch,
            is_zoomin=is_zoomin,
            task=args.eval_task,
            inst_style=args.eval_inst_style,
            language=args.eval_language,
            gt_type=args.eval_gt_type,
            batch_size=args.eval_batch_size,
            use_demo_format=args.eval_use_demo_format,
            accelerator=accelerator,
            max_new_tokens=args.eval_max_new_tokens,
        )

        if eval_metrics:
            if accelerator is not None and accelerator.num_processes > 1:
                rank = int(accelerator.process_index)
                world = int(accelerator.num_processes)
                summary_items = []
                total_weight = 0
                weighted_action = 0.0
                for ds_name, metrics in eval_metrics.items():
                    action_acc = float(metrics.get("action_acc", 0.0))
                    num_total = int(metrics.get("num_total", 0))
                    summary_items.append(f"{ds_name}:{action_acc*100:.2f}%({num_total})")
                    weighted_action += action_acc * num_total
                    total_weight += num_total
                weighted = (weighted_action / total_weight * 100.0) if total_weight > 0 else 0.0
                print(
                    f"[Rank {rank}/{world}] Eval@{global_step} weighted_action={weighted:.2f}% | "
                    + " | ".join(summary_items),
                    flush=True,
                )
            if accelerator.is_main_process:
                print(f"\n{'='*80}", flush=True)
                print(f"[GLOBAL EVALUATION @ Step {global_step} | Epoch {epoch+1}]", flush=True)
                print(f"{'='*80}", flush=True)
                total_weight = 0
                weighted_action = 0.0
                total_expected = 0
                for ds_name, metrics in eval_metrics.items():
                    action_acc = float(metrics.get("action_acc", 0.0))
                    text_acc = float(metrics.get("text_acc", 0.0))
                    icon_acc = float(metrics.get("icon_acc", 0.0))
                    num_total = int(metrics.get("num_total", 0))
                    expected_total = int(metrics.get("expected_total", 0))
                    successful = int(metrics.get("successful_samples", 0))
                    skipped = int(metrics.get("skipped_samples", 0))
                    weighted_action += action_acc * num_total
                    total_weight += num_total
                    total_expected += expected_total

                    print(
                        f"  {ds_name:<20} action={action_acc*100:>6.2f}% text={text_acc*100:>6.2f}% icon={icon_acc*100:>6.2f}% | {num_total}/{expected_total} samples (skip={skipped})",
                        flush=True,
                    )
                    _log_metrics(writer, wandb_logger, {
                        f"eval/{ds_name}/action_acc": action_acc,
                        f"eval/{ds_name}/text_acc": text_acc,
                        f"eval/{ds_name}/icon_acc": icon_acc,
                        f"eval/{ds_name}/num_total": num_total,
                    }, global_step)
                if total_weight > 0:
                    print(f"{'-'*80}", flush=True)
                    completeness = total_weight / total_expected * 100 if total_expected > 0 else 0
                    weighted_avg = weighted_action / total_weight * 100
                    print(f"  {'WEIGHTED AVERAGE':<20} action={weighted_avg:>6.2f}% | {total_weight}/{total_expected} samples ({completeness:.1f}% complete)", flush=True)

                    ds_accs = [float(m.get("action_acc", 0.0)) * 100
                               for m in eval_metrics.values() if int(m.get("num_total", 0)) > 0]
                    macro_avg = sum(ds_accs) / len(ds_accs) if ds_accs else 0.0

                    CORE_DS = {"os_g", "os_g_refine", "screenspot_pro", "screenspot_v2"}
                    core_accs = [float(m.get("action_acc", 0.0)) * 100
                                 for ds, m in eval_metrics.items()
                                 if ds in CORE_DS and int(m.get("num_total", 0)) > 0]
                    core_avg = sum(core_accs) / len(core_accs) if core_accs else 0.0

                    print(f"  {'MACRO AVERAGE':<20} action={macro_avg:>6.2f}% (equal weight, 5 datasets)", flush=True)
                    print(f"  {'CORE AVERAGE':<20} action={core_avg:>6.2f}% (os_g+refine+pro+v2)", flush=True)
                    _log_metrics(writer, wandb_logger, {
                        "eval/summary/weighted_avg_action": weighted_avg / 100,
                        "eval/summary/macro_avg_action":   macro_avg / 100,
                        "eval/summary/core_avg_action":    core_avg / 100,
                    }, global_step)
                print(f"{'='*80}\n", flush=True)
        else:
            print(f"{rank_prefix}[Eval@Step {global_step}] No metrics returned (check eval logs).", flush=True)

        eval_success = True

    except Exception as e:
        print(f"[Rank {accelerator.process_index}] Eval error: {e}", flush=True)
        traceback.print_exc()

    finally:
        try:
            model.train() if original_mode else model.eval()
        except Exception as e:
            print(f"[Rank {accelerator.process_index}] Warning: failed to restore train/eval mode: {e}", flush=True)
        if original_mode and bool(getattr(args, "gradient_checkpointing", False)):
            try:
                raw_model = accelerator.unwrap_model(model)
                ckpt_target = raw_model.model if hasattr(raw_model, "model") else raw_model
                _disable_cache_for_checkpointing(ckpt_target)
                _enable_gradient_checkpointing_inputs(ckpt_target)
                if hasattr(ckpt_target, "gradient_checkpointing_enable"):
                    ckpt_target.gradient_checkpointing_enable()
            except Exception as e:
                print(
                    f"[Rank {accelerator.process_index}] Warning: failed to restore gradient-checkpointing state after eval: {e}",
                    flush=True,
                )
        try:
            model.zero_grad()
        except Exception as e:
            print(f"[Rank {accelerator.process_index}] Warning: zero_grad failed after eval: {e}", flush=True)
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Rank {accelerator.process_index}] Warning: empty_cache failed after eval: {e}", flush=True)

        try:
            _timed_barrier(accelerator, timeout_s=180, tag="eval-post")
        except Exception as barrier_err:
            print(f"[Rank {accelerator.process_index}] Eval barrier failed: {barrier_err}", flush=True)

    return eval_success

def _cleanup_old_checkpoints(output_dir: str, save_total_limit: int, accelerator: Accelerator):
    if save_total_limit <= 0 or not accelerator.is_main_process:
        return
    step_ckpts, epoch_ckpts = [], []
    for item in os.listdir(output_dir):
        p = os.path.join(output_dir, item)
        if not (item.startswith("checkpoint-") and os.path.isdir(p)):
            continue
        if item.startswith("checkpoint-") and not item.startswith("checkpoint-epoch-") and item.split("-")[-1].isdigit():
            step_ckpts.append((int(item.split("-")[-1]), item))
        elif item.startswith("checkpoint-epoch-") and item.split("checkpoint-epoch-")[-1].isdigit():
            epoch_ckpts.append((int(item.split("checkpoint-epoch-")[-1]), item))

    def _trim(lst):
        if len(lst) > save_total_limit:
            lst.sort(key=lambda x: x[0])
            for _, d in lst[:-save_total_limit]:
                dp = os.path.join(output_dir, d)
                if os.path.exists(dp):
                    shutil.rmtree(dp)
                    print(f"Removed old checkpoint: {d}")
    _trim(step_ckpts)
    _trim(epoch_ckpts)

def _set_requires_grad(module, flag: bool):
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = bool(flag)

def _detect_is_moe(model_name_or_path: str) -> bool:
    """Detect if model is MoE via config."""
    cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    blob = (" ".join(getattr(cfg, "architectures", []) or []) + " " + str(getattr(cfg, "model_type", "") or "")).lower()
    return "moe" in blob

def main():
    args = parse_args()

    seed = int(getattr(args, "seed", 42) or 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

    use_flash_attn = args.attn_impl and "flash" in str(args.attn_impl).lower()
    if use_flash_attn:
        os.environ.setdefault("ATTN_IMPL", "flash_attention_2")
    os.environ.setdefault("TRANSFORMERS_USE_FAST_IMAGE_PROCESSOR", "0")

    os.makedirs(args.output_dir, exist_ok=True)

    torch_dtype = _get_torch_dtype(args.torch_dtype)
    deepspeed_plugin = None
    if args.deepspeed:
        if importlib.util.find_spec("deepspeed") is None:
            print(f"Warning: DeepSpeed not available (args.deepspeed='{args.deepspeed}'), ignoring deepspeed config")
            print("  To use DeepSpeed, install it with: pip install deepspeed")
            deepspeed_plugin = None
        else:
            from accelerate.utils import DeepSpeedPlugin

            ds = str(args.deepspeed)
            if os.path.exists(ds):
                deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=ds)
            elif ds.lower() in ["zero1", "zero2", "zero3"]:
                zero_stage = int(ds[-1])
                deepspeed_plugin = DeepSpeedPlugin(
                    zero_stage=zero_stage,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    gradient_clipping=float(args.max_grad_norm),
                    zero3_init_flag=True if zero_stage == 3 else False,
                    zero3_save_16bit_model=True if zero_stage == 3 else False,
                )
            elif ds.lower() == "zero":
                deepspeed_plugin = DeepSpeedPlugin(
                    zero_stage=3,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    gradient_clipping=float(args.max_grad_norm),
                    zero3_init_flag=True,
                    zero3_save_16bit_model=True,
                )
            else:
                print(f"Warning: Unknown deepspeed config '{ds}', ignoring")
                deepspeed_plugin = None

    mixed_precision = None
    if torch_dtype == torch.bfloat16:
        mixed_precision = "bf16"
    elif torch_dtype == torch.float16:
        mixed_precision = "fp16"

    import datetime as _dt
    _nccl_timeout_s = int(os.environ.get("TORCH_NCCL_TIMEOUT_SEC", "7200"))
    try:
        from accelerate.utils import InitProcessGroupKwargs as _IPGKwargs
        _pg_kwargs = _IPGKwargs(timeout=_dt.timedelta(seconds=_nccl_timeout_s))
        _kwargs_handlers = [_pg_kwargs]
    except Exception:
        _kwargs_handlers = []

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        deepspeed_plugin=deepspeed_plugin,
        mixed_precision=mixed_precision,
        rng_types=[],
        kwargs_handlers=_kwargs_handlers if _kwargs_handlers else None,
    )

    if accelerator.is_main_process:
        print(f"\n=== Accelerator Configuration ===")
        print(f"Mixed precision: {mixed_precision}")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"DeepSpeed: {'enabled (stage ' + str(deepspeed_plugin.zero_stage) + ')' if deepspeed_plugin else 'disabled'}")
        print(f"=================================\n")

    _prepare_output_dir(args, accelerator)

    writer = _setup_tensorboard(args, accelerator)
    wandb_logger = _setup_wandb(args, accelerator)
    if accelerator.is_main_process:
        if writer is not None:
            log_dir = args.logging_dir if args.logging_dir else os.path.join(args.output_dir, "logs")
            print(f"TensorBoard logs will be saved to: {log_dir}")
            print(f"  View with: tensorboard --logdir={log_dir} --port=6006")

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)

    if args.max_length > 0:
        tokenizer.model_max_length = int(args.max_length)
        if accelerator.is_main_process:
            print(f"Set tokenizer.model_max_length to {tokenizer.model_max_length}")

    ip = getattr(processor, "image_processor", None)
    if ip is not None:
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = int(args.min_pixels)
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = int(args.max_pixels)

    is_moe = _detect_is_moe(args.model_name_or_path)
    model_cls = Qwen3VLMoeForConditionalGeneration if is_moe else Qwen3VLForConditionalGeneration

    model_kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": None,
        "trust_remote_code": True,
    }
    if use_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    resume_checkpoint = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint.lower() == "auto":
            if os.path.exists(args.output_dir):
                checkpoints = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
                if checkpoints:
                    checkpoints_with_step = []
                    for ckpt in checkpoints:
                        try:
                            if ckpt.startswith("checkpoint-epoch-"):
                                continue
                            step = int(ckpt.split("-")[-1])
                            checkpoints_with_step.append((step, ckpt))
                        except:
                            pass
                    if checkpoints_with_step:
                        checkpoints_with_step.sort(reverse=True)
                        resume_checkpoint = os.path.join(args.output_dir, checkpoints_with_step[0][1])
                        if accelerator.is_main_process:
                            print(f"[Auto-Resume] Found latest checkpoint: {resume_checkpoint}")
        else:
            resume_checkpoint = args.resume_from_checkpoint
            if not os.path.isabs(resume_checkpoint):
                resume_checkpoint = os.path.join(os.getcwd(), resume_checkpoint)

        if resume_checkpoint and not os.path.exists(resume_checkpoint):
            if accelerator.is_main_process:
                print(f"WARNING: Checkpoint not found: {resume_checkpoint}")
                print(f"Falling back to base model: {args.model_name_or_path}")
            resume_checkpoint = None

    model_path = resume_checkpoint if resume_checkpoint else args.model_name_or_path

    if accelerator.is_main_process:
        print(f"{'='*70}")
        if resume_checkpoint:
            print(f"🔄 Resuming from checkpoint:")
            print(f"   {model_path}")
            if os.path.exists(os.path.join(model_path, "training_metadata.json")):
                with open(os.path.join(model_path, "training_metadata.json"), 'r') as f:
                    metadata = json.load(f)
                if metadata.get("adapter_merged", False):
                    print(f"   Type: Merged full model (adapter already merged)")
                else:
                    print(f"   Type: Adapter checkpoint")
            elif os.path.exists(os.path.join(model_path, "adapter_config.json")):
                print(f"   Type: LoRA adapter checkpoint")
            else:
                print(f"   Type: Full model checkpoint")
        else:
            print(f"Starting from base model:")
            print(f"   {model_path}")
        print(f"Model class: {model_cls.__name__}")
        print(f"Torch dtype: {torch_dtype}")
        print(f"Flash attention: {use_flash_attn}")
        print(f"{'='*70}\n")

    base = model_cls.from_pretrained(model_path, **model_kwargs)

    if accelerator.is_main_process:
        print(f"Model loaded successfully!")
        print(f"Model type: {type(base).__name__}")
        try:
            total_params = sum(p.numel() for p in base.parameters())
            trainable_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
            if total_params > 0:
                print(f"Total parameters: {total_params:,}")
                print(f"Trainable parameters (before freezing): {trainable_params:,}")
                print(f"Note: Parameter freezing will be applied next. Check logs below for final trainable count.")
            else:
                print("Parameter count will be available after accelerator.prepare()")
            print(f"Model device: {next(base.parameters()).device}")
        except Exception as e:
            print(f"Note: Cannot count parameters yet (DeepSpeed ZeRO may distribute params later)")

    if args.gradient_checkpointing:
        _disable_cache_for_checkpointing(base)
        _enable_gradient_checkpointing_inputs(base)
        base.gradient_checkpointing_enable()

    is_zoomin = str(args.mode).lower() == "zoomin_onepass"

    llm = None
    train_llm_start = _resolve_train_llm_start(args)

    has_peft_adapter = hasattr(base, "peft_config") and base.peft_config

    if args.lora_enable:
        try:
            from peft import LoraConfig, get_peft_model, TaskType  # noqa: F401
            if accelerator.is_main_process:
                print("LoRA enabled")

            if has_peft_adapter:
                if accelerator.is_main_process:
                    print("✓ LoRA adapter already loaded from checkpoint")
                    print(f"   Adapter config: {base.peft_config}")
            else:
                if accelerator.is_main_process:
                    print("Applying new LoRA adapter...")
                for p in base.parameters():
                    p.requires_grad = False
                lora_config = LoraConfig(
                    r=args.lora_r or 64,
                    lora_alpha=args.lora_alpha or 128,
                    lora_dropout=args.lora_dropout or 0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                base = get_peft_model(base, lora_config)

            _apply_lora_layer_freeze(base, train_llm_start)

            if args.gradient_checkpointing:
                _disable_cache_for_checkpointing(base)
                if hasattr(base, 'enable_input_require_grads'):
                    base.enable_input_require_grads()
                if hasattr(base.get_base_model(), 'gradient_checkpointing_enable'):
                    base.get_base_model().gradient_checkpointing_enable()
                elif hasattr(base, 'gradient_checkpointing_enable'):
                    base.gradient_checkpointing_enable()

            if accelerator.is_main_process:
                base.print_trainable_parameters()
        except ImportError:
            if accelerator.is_main_process:
                print("Warning: PEFT library not available. Install with: pip install peft")
            raise ImportError("PEFT library is required for LoRA support")
    else:
        _set_requires_grad(base, False)
        vision = getattr(base, "vision_model", None) or getattr(base, "visual", None)
        _set_requires_grad(vision, bool(args.tune_mm_vision))
        merger = getattr(vision, "merger", None) if vision is not None else None
        _set_requires_grad(merger, bool(args.tune_mm_mlp))
        if hasattr(base, "model") and hasattr(base.model, "language_model"):
            llm = base.model.language_model
        elif hasattr(base, "language_model"):
            llm = base.language_model

        if _apply_llm_layer_freeze(llm, train_llm_start, args.tune_mm_llm, accelerator):
            pass
        elif is_zoomin and args.freeze_before_roi and llm is not None and hasattr(llm, "layers"):
            roi_layers = args.roi_layers or []
            if roi_layers:
                min_roi_layer = min(roi_layers)
                for i in range(min_roi_layer):
                    _set_requires_grad(llm.layers[i], False)
                for i in range(min_roi_layer, len(llm.layers)):
                    _set_requires_grad(llm.layers[i], bool(args.tune_mm_llm))
                if accelerator.is_main_process:
                    print(f"Progressive training (freeze_before_roi=True): Frozen layers 0-{min_roi_layer-1}, training layers {min_roi_layer}-{len(llm.layers)-1}")
            else:
                _set_requires_grad(llm, bool(args.tune_mm_llm))
        elif llm is not None:
            _set_requires_grad(llm, bool(args.tune_mm_llm))

        if hasattr(base, "lm_head"):
            _set_requires_grad(base.lm_head, bool(args.tune_mm_llm))

    if is_zoomin:
        model = Qwen3VLOnePassZoomin(
            base_model=base,
            processor=processor,
            tokenizer=tokenizer,
            roi_layers=args.roi_layers,
            inject_layers=args.inject_layers,
            vision_extract_layer=args.vision_extract_layer,
            gate_mode=args.gate_mode,
            chunk_k=args.chunk_k,
            hard_q_thr=args.hard_q_thr,
            hard_top_k=args.hard_top_k,
            hard_pad_ratio=args.hard_pad_ratio,
            adapter_type=args.adapter_type,
            adapter_ffn_mult=args.adapter_ffn_mult,
            crossattn_d_head=args.crossattn_d_head,
            adapter_use_hs_roi=args.adapter_use_hs_roi,
        )
        def _red(msg: str) -> str:
            """ANSI red, visible in the terminal and in logs."""
            return f"\033[1;31m{msg}\033[0m"

        _adapter_load_ok = False
        if model_path and os.path.isdir(model_path):
            adapter_ckpt = os.path.join(model_path, "zoomin_adapter_state.pt")
            if os.path.exists(adapter_ckpt):
                try:
                    _adapter_state_list = [None]
                    if accelerator.is_main_process:
                        _adapter_state_list[0] = torch.load(
                            adapter_ckpt, map_location="cpu", weights_only=True
                        )
                        print(f"✓ ZooMin adapter weights loaded on rank 0 from {adapter_ckpt}")
                    if accelerator.num_processes > 1:
                        import torch.distributed as dist
                        dist.broadcast_object_list(_adapter_state_list, src=0)
                    adapter_state = _adapter_state_list[0]
                    if adapter_state is not None:
                        missing, unexpected = model._adapters.load_state_dict(adapter_state, strict=False)
                        if accelerator.is_main_process:
                            if missing or unexpected:
                                print(_red("!" * 70), flush=True)
                                print(_red("  [ADAPTER LOAD WARNING] zoomin_adapter_state.pt did not load completely."), flush=True)
                                print(_red(f"  model_path : {model_path}"), flush=True)
                                if missing:
                                    print(_red(f"  Missing keys ({len(missing)}): {missing}"), flush=True)
                                if unexpected:
                                    print(_red(f"  Unexpected keys ({len(unexpected)}): {unexpected}"), flush=True)
                                print(_red("  → Check that the saved adapter matches adapter_type."), flush=True)
                                print(_red("!" * 70), flush=True)
                            else:
                                print(f"✓ ZooMin adapter weights restored on all ranks (all keys matched)", flush=True)
                                _adapter_load_ok = True
                    else:
                        if accelerator.is_main_process:
                            print(_red("!" * 70), flush=True)
                            print(_red("  [ADAPTER LOAD ERROR] adapter_state is None after broadcast."), flush=True)
                            print(_red(f"  model_path : {model_path}"), flush=True)
                            print(_red("  → adapter weights did not reach this rank; using random init."), flush=True)
                            print(_red("!" * 70), flush=True)
                except Exception as e:
                    if accelerator.is_main_process:
                        print(_red("!" * 70), flush=True)
                        print(_red(f"  [ADAPTER LOAD EXCEPTION] exception while loading zoomin_adapter_state.pt."), flush=True)
                        print(_red(f"  model_path : {model_path}"), flush=True)
                        print(_red(f"  Exception  : {e}"), flush=True)
                        print(_red("  → the adapter will be randomly initialized, so ROI injection starts from scratch."), flush=True)
                        print(_red("!" * 70), flush=True)
            else:
                if accelerator.is_main_process:
                    print(_red("!" * 70), flush=True)
                    print(_red("  [ADAPTER LOAD ERROR] zoomin_adapter_state.pt was not found."), flush=True)
                    print(_red(f"  looked in: {adapter_ckpt}"), flush=True)
                    print(_red(f"  model_path: {model_path}"), flush=True)
                    print(_red("  possible causes:"), flush=True)
                    print(_red("    1. Phase 2 did not finish, or the checkpoint save failed"), flush=True)
                    print(_red("    2. RESUME_FROM / BASE_MODEL points at the wrong directory"), flush=True)
                    print(_red("    3. Phase 2 ran in plain mode and did not save an adapter"), flush=True)
                    print(_red("  → the adapter will be randomly initialized and Phase 3 quality will drop."), flush=True)
                    print(_red("!" * 70), flush=True)
        else:
            if accelerator.is_main_process:
                print(_red("!" * 70), flush=True)
                print(_red("  [ADAPTER LOAD SKIP] model_path is not a local directory; skipping adapter load"), flush=True)
                print(_red(f"  model_path : {model_path}"), flush=True)
                print(_red("  → for Phase 2/3 continuation, model_path must be the checkpoint directory"), flush=True)
                print(_red("!" * 70), flush=True)

        if not _adapter_load_ok and accelerator.is_main_process:
            print(_red("=" * 70), flush=True)
            print(_red("  [CRITICAL] the ZoomOnce adapter was not loaded from the previous checkpoint."), flush=True)
            print(_red(f"  model_path : {model_path}"), flush=True)
            print(_red("  adapter state: random init (near-zero output; Phase 2 weights were not loaded)"), flush=True)
            print(_red("  training continues, but ROI injection starts from scratch."), flush=True)
            print(_red("  Stop the process manually (Ctrl+C) if you do not want to continue."), flush=True)
            print(_red("=" * 70), flush=True)
        if hasattr(model, "_adapters"):
            _set_requires_grad(model._adapters, bool(args.tune_zoomin_adapter))
        if llm is None:
            if hasattr(base, "model") and hasattr(base.model, "language_model"):
                llm = base.model.language_model
            elif hasattr(base, "language_model"):
                llm = base.language_model
        if llm is not None and hasattr(llm, "layers"):
            inject_layers = [int(x) for x in (args.inject_layers or [])]
            valid_layers = [li for li in inject_layers if 0 <= li < len(llm.layers)]
            if not bool(args.tune_zoomin_decoder):
                for li in valid_layers:
                    _set_requires_grad(llm.layers[li], False)
            elif not bool(args.tune_mm_llm):
                for li in valid_layers:
                    _set_requires_grad(llm.layers[li], True)

        if is_zoomin and bool(getattr(args, "gate_only_training", False)) and llm is not None and hasattr(llm, "layers"):
            roi_layers_list = [int(x) for x in (args.roi_layers or [])]
            gate_layer_idx = min(roi_layers_list) if roi_layers_list else 19
            for i, layer in enumerate(llm.layers):
                _set_requires_grad(layer, i == gate_layer_idx)
            if hasattr(base, "lm_head"):
                _set_requires_grad(base.lm_head, False)
            if accelerator.is_main_process:
                print(f"[Phase 1] gate_only_training=True: only layer {gate_layer_idx} is trainable; every other LLM layer is frozen")
                print(f"[Phase 1] heat_loss → Layer {gate_layer_idx} q_proj/k_proj (gate calibration)")
                print(f"[Phase 1] action_acc should stay flat until Phase 2; that is expected")

        if args.gradient_checkpointing:
            if getattr(args, "adapter_type", "") == "iterative_dual_slot":
                import warnings
                warnings.warn(
                    "[Qwen3VLOnePassZoomin] adapter_type='iterative_dual_slot' is INCOMPATIBLE "
                    "with gradient_checkpointing=True.  Auto-disabling gradient checkpointing "
                    "to avoid silent gradient corruption.  "
                    "To save memory: reduce batch size, use activation offloading, or switch "
                    "to adapter_type='dual_slot' which is gradient-checkpointing-compatible.",
                    stacklevel=2,
                )
                args.gradient_checkpointing = False
                if accelerator.is_main_process:
                    print(
                        "[iterative_dual_slot] gradient_checkpointing auto-disabled "
                        "(cross-layer _slot_states are incompatible with per-layer recompute). "
                        "Training continues with gradient_checkpointing=False."
                    )
            if args.gradient_checkpointing and hasattr(model.model, 'gradient_checkpointing_enable'):
                _disable_cache_for_checkpointing(model.model)
                _enable_gradient_checkpointing_inputs(model.model)
                model.model.gradient_checkpointing_enable()
            if args.gradient_checkpointing and accelerator.is_main_process:
                print("✓ Gradient checkpointing re-configured for zoomin wrapper")
    else:
        model = base

    data_module = make_supervised_data_module(
        processor=processor,
        data_args=type(
            "DataArgs",
            (),
            {
                "dataset_use": args.dataset_use,
                "model_type": "qwen3vl",
                "min_pixels": int(args.min_pixels),
                "max_pixels": int(args.max_pixels),
                "data_packing": False,
                "data_flatten": False,
                "include_thinking_loss": bool(args.include_thinking_loss),
                "loss_include_tags": bool(args.loss_include_tags),
                "dataset_num_proc": int(args.dataset_num_proc),
            },
        )(),
    )

    train_dataset = data_module["train_dataset"]
    eval_dataset = None
    split_ratio = float(args.split_dataset_ratio)
    if 0.0 < split_ratio < 1.0:
        total_size = len(train_dataset)
        train_size = int((1.0 - split_ratio) * total_size)
        train_dataset, eval_dataset = random_split(train_dataset, [train_size, total_size - train_size])
        if accelerator.is_main_process:
            print(f"Split dataset: train={train_size}, eval={total_size - train_size}")

    train_loader_generator = torch.Generator()
    train_loader_generator.manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        generator=train_loader_generator,
        num_workers=max(0, int(args.dataloader_num_workers)),
        collate_fn=data_module["data_collator"],
        drop_last=True,
    )

    eval_loader = None
    if eval_dataset is not None:
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(0, int(args.dataloader_num_workers)),
            collate_fn=data_module["data_collator"],
        )

    if accelerator.num_processes > 1:
        _timed_barrier(accelerator, timeout_s=300, tag="post-parameter-config")
        if accelerator.is_main_process:
            print("✓ All ranks synchronized after parameter configuration")

    _adapter_scale_params: list = []
    _other_trainable_params: list = []
    _raw_model_for_pg = model.module if hasattr(model, 'module') else model
    _inner = _raw_model_for_pg
    for _ in range(5):
        if hasattr(_inner, '_adapters'):
            break
        _inner = getattr(_inner, 'module', _inner)
    _adapter_scale_ids: set = set()
    if is_zoomin and hasattr(_inner, '_adapters') and _inner._adapters:
        for _adp in _inner._adapters.values():
            if hasattr(_adp, 'scale') and _adp.scale is not None and _adp.scale.requires_grad:
                _adapter_scale_params.append(_adp.scale)
                _adapter_scale_ids.add(id(_adp.scale))
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in _adapter_scale_ids:
            continue
        _other_trainable_params.append(p)
    trainable_params = _other_trainable_params + _adapter_scale_params

    param_groups = [
        {"params": _other_trainable_params, "lr": float(args.lr), "weight_decay": float(args.weight_decay)},
        {"params": _adapter_scale_params,   "lr": float(args.lr), "weight_decay": 0.0,
         "name": "adapter_scale"},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    if accelerator.is_main_process:
        print(f"\n{'='*60}")
        print(f"Final Training Configuration")
        print(f"{'='*60}")
        n_trainable = sum(p.numel() for p in trainable_params)
        n_total = sum(p.numel() for p in model.parameters())
        if n_total > 0:
            print(f"Trainable parameters: {n_trainable:,} / {n_total:,} ({n_trainable / n_total * 100:.2f}%)")
            print(f"Frozen parameters: {n_total - n_trainable:,}")
        else:
            print(f"Note: Parameter count unavailable with DeepSpeed ZeRO-3")
        print(f"\nTraining mode: {args.mode}")
        print(f"  - tune_mm_llm: {args.tune_mm_llm}")
        print(f"  - tune_mm_vision: {args.tune_mm_vision}")
        print(f"  - tune_mm_mlp: {args.tune_mm_mlp}")
        print(f"  - freeze_before_roi: {args.freeze_before_roi}")
        print(f"  - roi_layers: {args.roi_layers}")
        num_gpus = accelerator.num_processes
        effective_batch_per_gpu = args.batch_size * args.gradient_accumulation_steps
        global_batch_size = effective_batch_per_gpu * num_gpus
        print(f"Batch size (per GPU): {args.batch_size}")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Effective batch size (per GPU): {effective_batch_per_gpu}")
        print(f"Number of GPUs: {num_gpus}")
        print(f"Global batch size (all GPUs): {global_batch_size}")
        if _adapter_scale_params:
            print(f"Optimizer: adapter.scale params={len(_adapter_scale_params)} → weight_decay=0.0 (no L2 penalty)")
        print(f"Optimizer: other params={len(_other_trainable_params)} → weight_decay={args.weight_decay}")

    optimizer = torch.optim.AdamW(param_groups, lr=float(args.lr), weight_decay=float(args.weight_decay))

    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    if eval_loader is not None:
        eval_loader = accelerator.prepare(eval_loader)

    accum = int(args.gradient_accumulation_steps)
    num_steps_per_epoch = max(1, math.ceil(len(loader) / accum))
    num_steps = int(math.ceil(float(args.num_epochs) * num_steps_per_epoch))
    warmup_ratio = float(args.warmup_ratio)
    num_warmup_steps = int(warmup_ratio * num_steps) if warmup_ratio > 0 else max(10, num_steps // 20)

    adapter_alpha_target = float(args.adapter_alpha_target)
    adapter_warmup_steps = int(args.adapter_warmup_steps)

    initial_lr = float(args.lr)
    min_lr = float(args.min_lr)
    min_lr_ratio = min_lr / initial_lr if initial_lr > 0 else 0.0
    num_cycles = 0.5

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        progress = float(current_step - num_warmup_steps) / float(max(1, num_steps - num_warmup_steps))
        progress = min(1.0, progress)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        return cosine_decay * (1.0 - min_lr_ratio) + min_lr_ratio

    scheduler = LambdaLR(optimizer, lr_lambda)

    if accelerator.is_main_process:
        try:
            unwrapped = accelerator.unwrap_model(model)
            n_total = sum(p.numel() for p in unwrapped.parameters())
            n_trainable = sum(p.numel() for p in unwrapped.parameters() if p.requires_grad)
            if n_total > 0:
                print(f"\n=== Model Parameters (after prepare) ===")
                print(f"Total parameters: {n_total:,}")
                print(f"Trainable parameters: {n_trainable:,} ({n_trainable / n_total * 100:.2f}%)")
                print(f"Frozen parameters: {n_total - n_trainable:,}")
        except Exception as e:
            print(f"Note: Could not count parameters after prepare: {e}")

    using_deepspeed = deepspeed_plugin is not None
    use_autocast = (not using_deepspeed) and torch.cuda.is_available() and (torch_dtype in (torch.bfloat16, torch.float16))
    use_scaler = (not using_deepspeed) and torch.cuda.is_available() and (torch_dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if use_scaler else None

    if accelerator.is_main_process:
        print(f"\n=== Mixed Precision Configuration ===")
        print(f"torch_dtype: {torch_dtype}")
        print(f"DeepSpeed manages precision: {using_deepspeed}")
        print(f"Manual autocast: {use_autocast}")
        print(f"GradScaler: {use_scaler}")
        print(f"=====================================\n")

    if accelerator.num_processes > 1:
        _timed_barrier(accelerator, timeout_s=300, tag="pre-training-start")
        if accelerator.is_main_process:
            print("\n✓ All ranks ready to start training")

    model.train()
    global_step = 0
    did_first_forward_dump = False

    roi_coverage_tracker = ROICoverageTracker() if args.enable_roi_supervision and is_zoomin else None

    roi_extraction_stats = {
        "total_batches": 0,
        "successful_batches": 0,
        "total_coords_extracted": 0,
        "failed_batches": 0,
    }

    if accelerator.is_main_process:
        world_size = int(getattr(accelerator, "num_processes", 1))
        global_batch_per_step = int(args.batch_size) * int(args.gradient_accumulation_steps) * world_size
        print("\n" + "="*60)
        print("*** Starting Training ***")
        print(f"Total epochs: {args.num_epochs}")
        print(f"World size (total GPUs): {world_size}")
        print(f"Steps per epoch (micro-batches per rank): {len(loader)}")
        print(f"Optimizer steps per epoch (global): {num_steps_per_epoch}")
        print(f"Effective global batch per optimizer step: {global_batch_per_step}")
        print("Total steps are global optimizer steps (already accounts for multi-GPU sharding).")
        print(f"Logging every {args.logging_steps} steps")
        print(f"Saving checkpoint every {args.save_steps} steps")
        print(f"Running evaluation every {args.eval_steps} micro-batches")
        if roi_coverage_tracker:
            print(f"ROI Coverage Tracking: Enabled")
        print("="*60 + "\n")

    if eval_available and args.eval_datasets:
        if accelerator.is_main_process:
            print("\n" + "="*60)
            print("*** Running Initial Evaluation (Epoch 0, Step 0) ***")
            print("="*60 + "\n")
        checkpoint_name = "checkpoint-epoch-0-step-0"
        initial_success = _run_and_log_evaluation(
            model, processor, tokenizer, args, accelerator, writer, wandb_logger,
            checkpoint_name, 0, 0, is_zoomin, eval_available,
            roi_coverage_tracker=roi_coverage_tracker,
        )
        _timed_barrier(accelerator, timeout_s=300, tag="initial-eval")
        if accelerator.is_main_process:
            if initial_success:
                print("\n" + "="*60)
                print("*** Initial Evaluation Complete, Starting Training ***")
                print("="*60 + "\n")
            else:
                print("\n" + "="*60)
                print("*** WARNING: Initial Evaluation Failed! Check eval logs. ***")
                print("="*60 + "\n")
    elif accelerator.is_main_process:
        if not eval_available:
            print("[Eval] Initial evaluation skipped: src.eval import failed.", flush=True)
            if eval_import_error:
                print(f"[Eval] Import error detail: {eval_import_error}", flush=True)
        elif not args.eval_datasets:
            print("[Eval] Initial evaluation skipped: eval_datasets is empty.", flush=True)

    max_epochs = int(math.ceil(float(args.num_epochs)))
    global_micro_batch = 0
    last_eval_micro_batch = -1
    for epoch in range(max_epochs):
        if roi_coverage_tracker is not None:
            roi_coverage_tracker.reset()

        if accelerator.is_main_process:
            print(f"\n{'='*60}")
            print(f"*** Epoch {epoch + 1}/{args.num_epochs} ***")
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                print(f"[Memory Start] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
            print(f"{'='*60}\n")
        pbar = tqdm(loader, disable=not accelerator.is_main_process, miniters=accum, mininterval=1.0)

        step_loss_sum = 0.0
        step_ce_loss_sum = 0.0
        step_roi_loss_sum = 0.0
        step_slot_sep_sum = 0.0
        step_cos_sim_sum  = 0.0
        step_micro_count = 0
        micro_batch_idx = 0

        for batch_idx, batch in enumerate(pbar):
            global_micro_batch += 1
            is_last_batch = (batch_idx + 1) == len(loader)

            if args.enable_roi_supervision and is_zoomin and "orig_sizes" in batch and "labels" in batch:
                try:
                    orig_sizes = batch["orig_sizes"]
                    labels = batch["labels"]
                    processor_or_tokenizer = getattr(model, 'processor', None) or getattr(model, 'tokenizer', None)

                    gt_coords_for_vis = []
                    for idx in range(labels.shape[0]):
                        label_text = processor_or_tokenizer.decode(labels[idx][labels[idx] != -100], skip_special_tokens=False)
                        coord_match = re.search(r'"coordinate"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', label_text)
                        if coord_match:
                            x = int(coord_match.group(1))
                            y = int(coord_match.group(2))
                            gt_coords_for_vis.append((x / 1000.0, y / 1000.0))

                    if gt_coords_for_vis:
                        unwrapped_model = accelerator.unwrap_model(model)
                        if hasattr(unwrapped_model, '_zoomin_cache'):
                            if unwrapped_model._zoomin_cache is None:
                                from types import SimpleNamespace
                                unwrapped_model._zoomin_cache = SimpleNamespace(gt_coords=gt_coords_for_vis)
                            else:
                                unwrapped_model._zoomin_cache.gt_coords = gt_coords_for_vis
                except Exception as e:
                    if accelerator.is_main_process and global_step % 100 == 0:
                        print(f"[ROI Warning] Failed to extract GT coords before forward: {e}")

            with torch.autocast(device_type="cuda", dtype=torch_dtype, enabled=use_autocast):
                try:
                    out = model(**{k: v for k, v in batch.items() if k not in ["image_paths", "orig_sizes"]})
                except RuntimeError as _fwd_err:
                    if "out of memory" in str(_fwd_err).lower():
                        _print_oom_diagnostic("forward", global_step, num_steps)
                    raise

                if "answer_mask" in batch and "think_mask" in batch:
                    answer_w = float(args.answer_loss_weight)
                    think_w = float(args.think_loss_weight)
                    loss = compute_weighted_ce_loss(
                        logits=out.logits,
                        labels=batch["labels"],
                        answer_mask=batch["answer_mask"],
                        think_mask=batch["think_mask"],
                        answer_w=answer_w,
                        think_w=think_w,
                    )
                else:
                    loss = out.loss

                ce_loss = loss.detach().item()
                roi_loss_value = 0.0

                try:
                    if args.enable_roi_supervision and is_zoomin and "orig_sizes" in batch:
                        roi_extraction_stats["total_batches"] += 1
                        try:
                            target_coords = []
                            image_sizes = []
                            orig_sizes = batch["orig_sizes"]
                            labels = batch["labels"]
                            processor_or_tokenizer = getattr(model, 'processor', None) or getattr(model, 'tokenizer', None)

                            for idx in range(labels.shape[0]):
                                label_text = processor_or_tokenizer.decode(labels[idx][labels[idx] != -100], skip_special_tokens=False)
                                coord_match = re.search(r'"coordinate"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', label_text)
                                if coord_match:
                                    x = int(coord_match.group(1))
                                    y = int(coord_match.group(2))
                                    target_coords.append((x / 1000.0, y / 1000.0))
                                    image_sizes.append(tuple(orig_sizes[idx].tolist()))
                                    roi_extraction_stats["total_coords_extracted"] += 1

                            if target_coords:
                                roi_extraction_stats["successful_batches"] += 1
                                unwrapped_model = accelerator.unwrap_model(model)

                                if hasattr(unwrapped_model, '_zoomin_cache') and unwrapped_model._zoomin_cache is not None:
                                    unwrapped_model._zoomin_cache.gt_coords = target_coords

                                if roi_coverage_tracker is not None:
                                    batch_metrics = compute_roi_coverage_metrics(unwrapped_model, target_coords, image_sizes)
                                    roi_coverage_tracker.update(batch_metrics)

                                _bbox_roi_loss = compute_batch_roi_coverage_loss(
                                    unwrapped_model, target_coords, image_sizes,
                                    margin=args.roi_margin, weight=args.roi_coverage_weight,
                                    step_id=(global_step + 1)
                                )
                                roi_loss = compute_differentiable_heat_loss(
                                    unwrapped_model, target_coords, image_sizes,
                                    weight=args.roi_coverage_weight,
                                )
                                roi_loss_value = float(_bbox_roi_loss)
                                loss = loss + roi_loss

                                if global_step % 20 == 0 and accelerator.is_main_process:
                                    diff_val = roi_loss.detach().item()
                                    has_grad = any(
                                        h is not None and h.requires_grad
                                        for h in (unwrapped_model._zoomin_cache.heat_vis_grad
                                                  if hasattr(unwrapped_model, '_zoomin_cache') else [])
                                    )
                                    print(
                                        f"[ROI Loss] step={global_step}/{num_steps}, "
                                        f"bbox_loss(display)={roi_loss_value:.4f}, "
                                        f"heat_loss(backprop)={diff_val:.4f} [grad={'ON' if has_grad else 'OFF(gate frozen)'}], "
                                        f"n_coords={len(target_coords)}, ce_loss={ce_loss:.4f}",
                                        flush=True,
                                    )
                            else:
                                roi_extraction_stats["failed_batches"] += 1
                                if global_step % 50 == 0 and accelerator.is_main_process:
                                    print(f"[ROI Warning] step={global_step}: No coords extracted in this batch!")
                        except Exception as e:
                            roi_extraction_stats["failed_batches"] += 1
                            if os.environ.get("DEBUG_ROI_SUPERVISION", "0") == "1":
                                print(f"[ROI Supervision] Error: {e}")
                                traceback.print_exc()
                            pass
                    if args.slot_sep_weight > 0.0 and is_zoomin:
                        if args.adapter_type == "iterative_dual_slot" and global_step == 1 and accelerator.is_main_process:
                            print(
                                "[INFO] slot_sep_weight > 0 with adapter_type='iterative_dual_slot': "
                                "separation loss applied on z_updated (slot-0=focus, slot-1=ctx, dim=d_slot). ✓",
                                flush=True,
                            )
                        try:
                            _uw = accelerator.unwrap_model(model)
                            _aux_list = getattr(
                                getattr(_uw, '_zoomin_cache', None),
                                'slot_aux_list', []
                            )
                            if _aux_list:
                                _z_sep_terms, _attn_sep_terms = [], []
                                _z_cos_vals, _attn_cos_vals = [], []
                                for _aux in _aux_list:
                                    if 'z_focus' in _aux and 'z_ctx' in _aux:
                                        _z_sep_terms.append(
                                            dual_slot_separation_loss(
                                                _aux['z_focus'], _aux['z_ctx']
                                            )
                                        )
                                        with torch.no_grad():
                                            _zf = torch.nn.functional.normalize(
                                                _aux['z_focus'].detach(), dim=-1)
                                            _zc = torch.nn.functional.normalize(
                                                _aux['z_ctx'].detach(),   dim=-1)
                                            _z_cos_vals.append(
                                                (_zf * _zc).sum(dim=-1).mean().item()
                                            )
                                    _s_attn = _aux.get('slot_attn', None)
                                    if _s_attn is not None:
                                        _attn_sep_terms.append(
                                            dual_slot_attention_overlap_loss(_s_attn)
                                        )
                                        with torch.no_grad():
                                            _af = torch.nn.functional.normalize(
                                                _s_attn[:, 0, :].detach(), dim=-1)
                                            _ac = torch.nn.functional.normalize(
                                                _s_attn[:, 1, :].detach(), dim=-1)
                                            _attn_cos_vals.append(
                                                (_af * _ac).sum(dim=-1).mean().item()
                                            )
                                _all_sep_terms = _z_sep_terms + _attn_sep_terms
                                if _all_sep_terms:
                                    _sep_loss = torch.stack(_all_sep_terms).mean()
                                    if torch.isfinite(_sep_loss):
                                        loss = loss + args.slot_sep_weight * _sep_loss
                                    else:
                                        _sep_loss = _sep_loss.new_zeros(())
                                        if accelerator.is_main_process:
                                            print(
                                                f"[SlotSep] WARNING step={global_step}: "
                                                f"sep_loss is non-finite ({float(_sep_loss.detach().item()):.4g}), "
                                                "skipping this step's sep_loss to prevent NaN propagation.",
                                                flush=True,
                                            )
                                    _sep_v = float(_sep_loss.detach().item())
                                    _cos_v = float(
                                        sum(_z_cos_vals) / len(_z_cos_vals)
                                    ) if _z_cos_vals else float(
                                        sum(_attn_cos_vals) / len(_attn_cos_vals)
                                    ) if _attn_cos_vals else 0.0
                                    _attn_cos_v = float(
                                        sum(_attn_cos_vals) / len(_attn_cos_vals)
                                    ) if _attn_cos_vals else -1.0
                                    step_slot_sep_sum += _sep_v
                                    step_cos_sim_sum  += _cos_v
                                    if global_step % 20 == 0 and accelerator.is_main_process:
                                        print(
                                            f"[SlotSep] step={global_step}/{num_steps}, "
                                            f"sep_loss={_sep_v:.4f}, "
                                            f"z_cos={_cos_v:.4f} "
                                            f"attn_cos={_attn_cos_v:.4f} "
                                            f"(w={args.slot_sep_weight})",
                                            flush=True,
                                        )
                        except Exception as _sep_err:
                            if os.environ.get("DEBUG_ROI_SUPERVISION", "0") == "1":
                                print(f"[SlotSep] Error: {_sep_err}", flush=True)

                finally:
                    if is_zoomin:
                        unwrapped_model = accelerator.unwrap_model(model)
                        if hasattr(unwrapped_model, '_reset_zoomin_cache'):
                            unwrapped_model._reset_zoomin_cache()

            if not using_deepspeed:
                loss = loss / accum

            try:
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    accelerator.backward(loss)
            except RuntimeError as _bwd_err:
                if "out of memory" in str(_bwd_err).lower():
                    _print_oom_diagnostic("backward", global_step, num_steps)
                raise

            loss_for_log = float(loss.detach().item())
            if not using_deepspeed:
                loss_for_log = loss_for_log * accum
            step_loss_sum += loss_for_log
            step_ce_loss_sum += ce_loss
            step_roi_loss_sum += roi_loss_value

            del out
            step_micro_count += 1
            micro_batch_idx += 1
            is_actual_step = (batch_idx + 1) % accum == 0 or is_last_batch

            if accelerator.is_main_process and (batch_idx + 1) % 5 == 0:
                progress_info = f"next_step" if is_actual_step else f"progress_{step_micro_count}/{accum}"
                print(f"[Batch {batch_idx+1}] {progress_info} | loss={loss.item():.3f}", flush=True)

            if using_deepspeed:
                if is_actual_step:
                    if float(args.max_grad_norm) > 0:
                        accelerator.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            else:
                if is_actual_step:
                    if float(args.max_grad_norm) > 0:
                        if use_scaler:
                            scaler.unscale_(optimizer)
                        accelerator.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))

                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad()

                    if (global_step + 1) % 5 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()

                    if (global_step + 1) % 100 == 0 and torch.cuda.is_available():
                        reserved_gb = torch.cuda.memory_reserved() / 1e9
                        allocated_gb = torch.cuda.memory_allocated() / 1e9

                        if reserved_gb > 70.0:
                            if accelerator.is_main_process:
                                print(f"\n[Step {global_step+1}/{num_steps}] ⚠️ CRITICAL: Memory {reserved_gb:.1f}GB!", flush=True)
                                print("[Memory] Performing emergency deep cleanup...", flush=True)
                            gc.collect()
                            gc.collect()
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            new_reserved = torch.cuda.memory_reserved() / 1e9
                            if accelerator.is_main_process:
                                print(f"[Memory] After cleanup: {new_reserved:.1f}GB (freed {reserved_gb-new_reserved:.1f}GB)\n")
                        elif reserved_gb > 0:
                            fragmentation = (reserved_gb - allocated_gb) / reserved_gb
                            if fragmentation > 0.35:
                                if accelerator.is_main_process:
                                    print(f"[Step {global_step+1}/{num_steps}] Fragmentation {fragmentation*100:.1f}%, deep cleanup...", flush=True)
                                gc.collect()
                                gc.collect()
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats()

            if is_actual_step:
                avg_loss = step_loss_sum / max(1, step_micro_count)
                avg_ce_loss = step_ce_loss_sum / max(1, step_micro_count)
                avg_roi_loss = step_roi_loss_sum / max(1, step_micro_count)
                avg_slot_sep  = step_slot_sep_sum / max(1, step_micro_count)
                avg_cos_sim   = step_cos_sim_sum  / max(1, step_micro_count)
                step_loss_sum = 0.0
                step_ce_loss_sum = 0.0
                step_roi_loss_sum = 0.0
                step_slot_sep_sum = 0.0
                step_cos_sim_sum  = 0.0
                step_micro_count = 0
                micro_batch_idx = 0
                step_id = global_step + 1
                do_log = int(args.logging_steps) > 0 and (step_id % int(args.logging_steps) == 0)
                do_save = int(args.save_steps) > 0 and (step_id % int(args.save_steps) == 0)
                eval_interval_micro_batches = int(args.eval_steps)
                do_eval = (
                    eval_interval_micro_batches > 0
                    and (global_micro_batch % eval_interval_micro_batches) == 0
                )
                global_avg_loss = float(avg_loss)
                global_avg_ce_loss = float(avg_ce_loss)
                global_avg_roi_loss = float(avg_roi_loss)
                global_avg_slot_sep = float(avg_slot_sep)
                global_avg_cos_sim  = float(avg_cos_sim)

                if _is_node_main_process(accelerator):
                    print(f"\n{'='*80}", flush=True)
                    _step_line = (
                        f"[Epoch {epoch+1}/{max_epochs}] [Step {step_id}/{num_steps}] "
                        f"GLOBAL Loss={global_avg_loss:.4f} | CE={global_avg_ce_loss:.4f} | "
                        f"ROI={global_avg_roi_loss:.4f}"
                    )
                    if args.slot_sep_weight > 0.0:
                        _step_line += (
                            f" | SlotSep={global_avg_slot_sep:.4f}"
                            f" CosSim={global_avg_cos_sim:.3f}"
                        )
                    print(_step_line, flush=True)
                    print(f"{'='*80}\n", flush=True)
                    sys.stdout.flush()
                    _desc = (
                        f"ep={epoch+1}/{max_epochs} step={step_id}/{num_steps} "
                        f"loss={global_avg_loss:.4f} ce={global_avg_ce_loss:.4f} "
                        f"roi={global_avg_roi_loss:.4f}"
                    )
                    if args.slot_sep_weight > 0.0:
                        _desc += f" sep={global_avg_slot_sep:.4f} cos={global_avg_cos_sim:.3f}"
                    pbar.set_description(_desc)
                    pbar.refresh()

                roi_metrics = None
                if roi_coverage_tracker is not None and accelerator.is_main_process:
                    roi_metrics = roi_coverage_tracker.get_metrics(accelerator=None)

                if accelerator.is_main_process and do_log:
                    lr = scheduler.get_last_lr()[0]
                    log_msg = (
                        f"[Epoch {epoch+1}/{max_epochs}] [Step {step_id}/{num_steps}] "
                        f"GLOBAL Loss: {global_avg_loss:.4f}, CE: {global_avg_ce_loss:.4f}, "
                        f"ROI: {global_avg_roi_loss:.4f}, LR: {lr:.2e}"
                    )
                    if args.slot_sep_weight > 0.0:
                        log_msg += (
                            f", SlotSep: {global_avg_slot_sep:.4f}"
                            f" (w={args.slot_sep_weight}), CosSim: {global_avg_cos_sim:.3f}"
                        )

                    if roi_extraction_stats["total_batches"] > 0:
                        hit_rate = roi_extraction_stats["successful_batches"] / roi_extraction_stats["total_batches"]
                        avg_coords = roi_extraction_stats["total_coords_extracted"] / max(1, roi_extraction_stats["successful_batches"])
                        log_msg += f", ROI: {hit_rate:.1%} hit ({roi_extraction_stats['successful_batches']}/{roi_extraction_stats['total_batches']}), avg_coords={avg_coords:.1f}"

                    metrics_to_log = {
                        "train/loss": global_avg_loss,
                        "train/ce_loss": global_avg_ce_loss,
                        "train/roi_loss": global_avg_roi_loss,
                        "train/learning_rate": lr,
                        "train/epoch": epoch
                    }
                    if args.slot_sep_weight > 0.0:
                        metrics_to_log.update({
                            "train/slot_sep_loss": global_avg_slot_sep,
                            "train/slot_cos_sim":  global_avg_cos_sim,
                        })

                    if roi_extraction_stats["total_batches"] > 0:
                        metrics_to_log.update({
                            "train/roi_extraction_hit_rate": roi_extraction_stats["successful_batches"] / roi_extraction_stats["total_batches"],
                            "train/roi_avg_coords": roi_extraction_stats["total_coords_extracted"] / max(1, roi_extraction_stats["successful_batches"])
                        })

                    if roi_metrics is not None and roi_metrics['total_samples'] > 0:
                        hit1 = roi_metrics['top1_coverage'] * 100
                        hitk = roi_metrics['topk_coverage'] * 100
                        log_msg += f", Hit@1: {hit1:.1f}%, Hit@K: {hitk:.1f}%"
                        metrics_to_log.update({
                            "train/roi_top1_coverage": roi_metrics['top1_coverage'],
                            "train/roi_topk_coverage": roi_metrics['topk_coverage'],
                            "train/roi_avg_num_rois": roi_metrics['avg_num_rois']
                        })
                    elif roi_coverage_tracker is not None:
                        log_msg += ", ROI: no valid GT coords in batch"

                    print(log_msg, flush=True)
                    _log_metrics(writer, wandb_logger, metrics_to_log, step_id)
                if do_save:
                    checkpoint_name = f"checkpoint-{step_id}"
                    _save_checkpoint_merged(model, processor, args.output_dir, checkpoint_name, args, accelerator, model_cls, model_kwargs)
                if do_eval:
                    eval_name = f"checkpoint-{step_id}" if do_save else f"eval-step-{step_id}"
                    if accelerator.is_main_process:
                        print(f"[Step {step_id}/{num_steps}] Starting evaluation...", flush=True)
                    _run_and_log_evaluation(model, processor, tokenizer, args, accelerator, writer, wandb_logger, eval_name, step_id, epoch, is_zoomin, eval_available, roi_coverage_tracker=roi_coverage_tracker)
                    last_eval_micro_batch = global_micro_batch
                    if accelerator.is_main_process:
                        print(f"[Step {step_id}/{num_steps}] Evaluation complete, entering sync barrier...", flush=True)
                    _timed_barrier(accelerator, timeout_s=300, tag=f"eval-{step_id}")
                    if accelerator.is_main_process:
                        print(f"[Step {step_id}/{num_steps}] Sync barrier passed, resuming training...", flush=True)
                global_step = step_id

                if global_step >= num_steps:
                    if accelerator.is_main_process:
                        print(f"\n[Training Complete] Reached {global_step} steps (target: {num_steps} steps for {args.num_epochs} epochs)")
                    break

        if global_step >= num_steps:
            final_ckpt_name = checkpoint_name if checkpoint_name else f"checkpoint-{global_step}"

            _last_step_save_fired = bool(do_save) and (checkpoint_name == f"checkpoint-{global_step}")
            if not _last_step_save_fired:
                final_ckpt_name = f"checkpoint-{global_step}"
                if accelerator.is_main_process:
                    print(f"\n[Training Complete] Saving final checkpoint {final_ckpt_name} "
                          f"(SAVE_STEPS={args.save_steps} did not fire at last step)...", flush=True)
                _save_checkpoint_merged(model, processor, args.output_dir, final_ckpt_name, args, accelerator, model_cls, model_kwargs)
                checkpoint_name = final_ckpt_name

            eval_steps = int(args.eval_steps)
            if eval_steps > 0 and last_eval_micro_batch >= 0:
                _steps_since = global_micro_batch - last_eval_micro_batch
            else:
                _steps_since = global_micro_batch
            _already_evaluated = eval_steps > 0 and _steps_since < min(100, max(1, eval_steps // 10))
            if not _already_evaluated:
                if accelerator.is_main_process:
                    print(f"\n[Training Complete] Reached {global_step} steps — running final evaluation ({final_ckpt_name})...", flush=True)
                _run_and_log_evaluation(model, processor, tokenizer, args, accelerator, writer, wandb_logger, final_ckpt_name, global_step, epoch, is_zoomin, eval_available, roi_coverage_tracker=roi_coverage_tracker)
                if accelerator.is_main_process:
                    print(f"[Training Complete] Final evaluation done.", flush=True)
            else:
                if accelerator.is_main_process:
                    print(f"\n[Training Complete] Reached {global_step} steps — skipping final eval (already evaluated at this step).", flush=True)
            break

        checkpoint_name = f"checkpoint-epoch-{epoch}"
        if accelerator.is_main_process:
            print(f"\n{'='*60}\n*** Epoch {epoch + 1} Completed! ***\nTotal steps: {global_step}\n")

        if roi_coverage_tracker is not None:
            roi_coverage_tracker.print_metrics(prefix=f"Epoch {epoch + 1} ROI Coverage", accelerator=accelerator)

        if accelerator.is_main_process:
            print(f"Saving {checkpoint_name}...\n{'='*60}\n")
        _save_checkpoint_merged(model, processor, args.output_dir, checkpoint_name, args, accelerator, model_cls, model_kwargs)

        if accelerator.is_main_process:
            print(f"[Rank {accelerator.process_index}] Performing deep memory cleanup at epoch end...")
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            if accelerator.is_main_process:
                print(f"[Memory] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
                if reserved > 0:
                    fragmentation = (reserved - allocated) / reserved * 100
                    print(f"[Memory] Fragmentation: {fragmentation:.1f}%")
                    if fragmentation > 30:
                        print(f"[Memory] WARNING: High fragmentation detected!")

        eval_steps = int(args.eval_steps)
        if eval_steps > 0 and last_eval_micro_batch >= 0:
            steps_since_last_eval = global_micro_batch - last_eval_micro_batch
        else:
            steps_since_last_eval = global_micro_batch
        already_evaluated = eval_steps > 0 and steps_since_last_eval < min(100, max(1, eval_steps // 10))
        if not already_evaluated:
            if accelerator.is_main_process:
                print(f"[Epoch {epoch}] Starting epoch-end evaluation...")
            _run_and_log_evaluation(model, processor, tokenizer, args, accelerator, writer, wandb_logger, checkpoint_name, global_step, epoch, is_zoomin, eval_available, roi_coverage_tracker=roi_coverage_tracker)
            if accelerator.is_main_process:
                print(f"[Epoch {epoch}] Epoch-end evaluation complete")
        else:
            if accelerator.is_main_process:
                print("Skipping epoch-end evaluation (already evaluated)")

        if accelerator.is_main_process:
            print(f"[Epoch {epoch}] Entering end-of-epoch sync barrier...")
        _timed_barrier(accelerator, timeout_s=180, tag=f"end-of-epoch-{epoch}")
        if accelerator.is_main_process:
            print(f"[Epoch {epoch}] End-of-epoch barrier passed")

    if accelerator.is_main_process:
        print("\n" + "="*60)
        print("*** Training Completed Successfully! ***")
        print(f"Total steps trained: {global_step}")
        print(f"Model saved to: {args.output_dir}")
        print("="*60 + "\n")

    if writer is not None and accelerator.is_main_process:
        writer.close()
    if wandb_logger is not None:
        wandb_logger.finish()

if __name__ == "__main__":
    main()
