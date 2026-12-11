#!/usr/bin/env python3
"""Multi-GPU evaluation"""
import os
import sys
import argparse
import torch
import torch.distributed as dist
from pathlib import Path
from datetime import timedelta

if not hasattr(torch.compiler, 'is_compiling'):
    def _is_compiling():
        return False
    torch.compiler.is_compiling = _is_compiling

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import models.qwen3vl  # noqa: F401
except ImportError as _e:
    print(
        f"[eval_only] note: optional shim `models.qwen3vl` not found ({_e}); "
        "falling back to in-tree GenerationConfig compat in src/eval.py.",
        flush=True,
    )

from src.eval import run_evaluation, print_trainer_style_eval_summary

def _zoomin_cfg_fallbacks(cfg: dict):
    """Defaults for missing zoomin_config.json keys — MUST match TrainArgs / train.py save, not ad-hoc literals."""
    from src.args import TrainArgs

    ta = TrainArgs()

    def z(key, default):
        if key not in cfg:
            return default
        v = cfg[key]
        return default if v is None else v

    hp = z("hard_pad", 0)
    if isinstance(hp, bool):
        hp = 0

    out = dict(
        roi_layers=list(z("roi_layers", list(ta.roi_layers))),
        inject_layers=list(z("inject_layers", list(ta.inject_layers))),
        vision_extract_layer=int(z("vision_extract_layer", ta.vision_extract_layer)),
        gate_mode=str(z("gate_mode", ta.gate_mode)),
        chunk_k=int(z("chunk_k", ta.chunk_k)),
        hard_q_thr=float(z("hard_q_thr", ta.hard_q_thr)),
        hard_top_k=int(z("hard_top_k", ta.hard_top_k)),
        hard_pad_ratio=float(z("hard_pad_ratio", ta.hard_pad_ratio)),
        hard_min_area=int(z("hard_min_area", 3)),
        hard_alpha=float(z("hard_alpha", 0.7)),
        hard_smooth_k=int(z("hard_smooth_k", 1)),
        hard_pad=int(hp),
        hard_square=bool(z("hard_square", False)),
        adapter_type=str(z("adapter_type", ta.adapter_type)),
        adapter_ffn_mult=int(z("adapter_ffn_mult", ta.adapter_ffn_mult)),
        crossattn_d_head=int(z("crossattn_d_head", ta.crossattn_d_head)),
        adapter_dropout=float(z("adapter_dropout", 0.0)),
        adapter_use_hs_roi=bool(z("adapter_use_hs_roi", ta.adapter_use_hs_roi)),
    )

    _ENV_OVERRIDES = {
        "ZOOMIN_HARD_Q_THR":     ("hard_q_thr",     float),
        "ZOOMIN_HARD_TOP_K":     ("hard_top_k",     int),
        "ZOOMIN_HARD_PAD_RATIO": ("hard_pad_ratio", float),
        "ZOOMIN_HARD_PAD":       ("hard_pad",       int),
        "ZOOMIN_HARD_MIN_AREA":  ("hard_min_area",  int),
        "ZOOMIN_HARD_ALPHA":     ("hard_alpha",     float),
        "ZOOMIN_HARD_SMOOTH_K":  ("hard_smooth_k",  int),
        "ZOOMIN_HARD_SQUARE":    ("hard_square",    lambda v: str(v).strip().lower() in ("1", "true", "yes", "y", "t")),
        "ZOOMIN_CHUNK_K":        ("chunk_k",        int),
    }
    _applied = []
    for env_key, (cfg_key, caster) in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_key, "")
        if raw == "":
            continue
        try:
            new_val = caster(raw)
        except Exception as exc:
            print(f"[eval_only] WARN: bad {env_key}={raw!r} ({exc}); keeping {cfg_key}={out[cfg_key]}", flush=True)
            continue
        old_val = out.get(cfg_key)
        if new_val != old_val:
            out[cfg_key] = new_val
            _applied.append(f"{cfg_key}: {old_val!r} -> {new_val!r}")
    if _applied:
        print("[eval_only] ZoomIn env overrides applied:\n  " + "\n  ".join(_applied), flush=True)
    return out

def parse_bool(value):
    if isinstance(value, bool):
        return value
    return value.lower() in ('yes', 'true', 't', 'y', '1')

def parse_zoomin_mode(value):
    """Tri-state parser for --is_zoomin.

    Returns one of: "auto", "true", "false".

    "auto" (default) → auto-detect from model_path: if zoomin_adapter_state.pt
    exists, wrap with Qwen3VLOnePassZoomin; otherwise load as pure Qwen3-VL.
    "true"  → force the zoomin wrapper (legacy behaviour; warns if no adapter).
    "false" → force pure Qwen3-VL (skip wrapper even if adapter present).
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    v = str(value).strip().lower()
    if v in ("auto", "a", ""):
        return "auto"
    if v in ("yes", "true", "t", "y", "1"):
        return "true"
    if v in ("no", "false", "f", "n", "0"):
        return "false"
    raise argparse.ArgumentTypeError(
        f"--is_zoomin must be one of auto/true/false (got {value!r})"
    )

def _detect_zoomin_adapter(model_path: str):
    """Return (has_adapter_weights, has_zoomin_config, adapter_pt_path).

    Detection is based on the two artefacts that train.py writes alongside the
    HF checkpoint when ``mode == "zoomin_onepass"``:
      - zoomin_adapter_state.pt  (adapter state-dict, primary signal)
      - zoomin_config.json       (wrapper hyper-params, secondary signal)

    A pure Qwen3-VL SFT / public checkpoint (e.g. MAI-UI-8B-6400, Qwen3_8B_Combine_*)
    has neither file → we must NOT install the ROI gate + KV-inject hooks,
    otherwise the adapter runs with random weights and silently corrupts every
    layer in ``inject_layers``.
    """
    adapter_pt = os.path.join(model_path, "zoomin_adapter_state.pt")
    zoomin_cfg = os.path.join(model_path, "zoomin_config.json")
    return os.path.isfile(adapter_pt), os.path.isfile(zoomin_cfg), adapter_pt

def _place_zoomin_adapters_per_device_map(model, base_model):
    """Upfront-place each ZoomOnce adapter on the same GPU as its inject_layer.

    Background
    ----------
    With ``MODEL_DEVICE_MAP=auto`` HF Accelerate shards ``base_model``'s LM
    layers across multiple GPUs, but the ``Qwen3VLOnePassZoomin`` wrapper's
    ``_adapters`` ModuleDict is constructed AFTER ``from_pretrained`` and is
    NOT visible to the device map → its parameters stay on CPU until the
    KV-inject hook fires.  ``wrapper.py:1196`` does have a runtime self-heal
    (``adapter.to(device=hs.device)`` on first mismatch) so correctness is
    preserved, but:
      - First forward pays the cost of a full CPU→GPU state-dict transfer.
      - For ``adapter_type="iterative_dual_slot"`` the single shared adapter
        is invoked from EVERY ``inject_layer``; if those span multiple GPUs
        the adapter ping-pongs between devices on every forward, which is
        both slow and a moving target for debugging.

    What this does
    --------------
    Reads ``base_model.hf_device_map``, finds the device hosting each
    ``inject_layer``, and calls ``adapter.to(device=...)`` ONCE upfront so
    that:
      - Per-layer adapter types (crossattn / prior_corrected / dual_slot /
        pooled): each ``_adapters[str(li)]`` lands on the same GPU as
        layer ``li`` — zero runtime migrations, zero cross-GPU traffic in
        the inject path.
      - Shared adapter (``iterative_dual_slot``): the single
        ``_adapters["_iterative_shared"]`` lands on the device hosting the
        MAJORITY of ``inject_layers``.  Only the minority pay one inter-GPU
        K/V transport per forward (PyTorch will auto-dispatch hs.to(adapter_dev)
        and back), and the adapter itself never moves.

    Critically only ``device`` is changed.  ``dtype`` is preserved (typically
    fp32, as the wrapper's ``_plain_adapter_params()`` expects); changing it
    would re-introduce the dtype-mismatch bug noted at ``wrapper.py:1185-1196``.

    Returns
    -------
    A list of ``(adapter_key, target_device, reason)`` for logging.  Empty
    list iff hf_device_map is absent (DP mode or single-GPU node), in which
    case the caller should fall through to the standard ``model.to(cuda:N)``
    path.
    """
    dmap = getattr(base_model, "hf_device_map", None) or {}
    if not dmap:
        return []

    def _resolve_layer_device(layer_idx):
        for prefix in (
            "model.language_model.layers.",
            "language_model.layers.",
            "model.layers.",
            "layers.",
        ):
            key = f"{prefix}{layer_idx}"
            if key in dmap:
                return str(dmap[key])
        suffix = f".layers.{layer_idx}"
        for key, dev in dmap.items():
            if key.endswith(suffix):
                return str(dev)
        return None

    inject_layers = [int(x) for x in getattr(model, "_inject_layers", [])]
    layer_devs = {li: _resolve_layer_device(li) for li in inject_layers}

    placements = []
    for key in list(model._adapters.keys()):
        if key == "_iterative_shared":
            from collections import Counter
            dev_counts = Counter(d for d in layer_devs.values() if d is not None)
            if not dev_counts:
                continue
            target_dev, count = dev_counts.most_common(1)[0]
            reason = (
                f"shared adapter for inject_layers={inject_layers}; "
                f"majority ({count}/{len(inject_layers)}) live on {target_dev}"
            )
        else:
            try:
                li = int(key)
            except ValueError:
                continue
            target_dev = layer_devs.get(li)
            if target_dev is None:
                continue
            reason = f"inject_layer {li}"

        model._adapters[key].to(device=target_dev)
        placements.append((key, target_dev, reason))

    return placements

def _verify_adapter_values_preserved(model, adapter_state, tol: float = 1e-6):
    """Assert post-placement adapter weights match the loaded checkpoint values.

    PyTorch's ``.to(device=...)`` is supposed to be bit-exact for floating
    point tensors (no dtype change → just a memcpy across devices).  This
    catches the edge case where placement somehow silently dropped a tensor
    or zero-inited it.

    Returns ``(num_checked, max_abs_diff, mismatches)``.  ``mismatches`` is
    a list of ``(key, max_abs_diff)`` for any key whose post-placement value
    deviates from the checkpoint by more than ``tol``.
    """
    mismatches = []
    max_abs = 0.0
    n_checked = 0
    for full_key, ckpt_val in adapter_state.items():
        if not torch.is_tensor(ckpt_val):
            continue
        parts = full_key.split(".", 1)
        mod_key = parts[0]
        attr_path = parts[1] if len(parts) > 1 else ""
        try:
            obj = model._adapters[mod_key]
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            current = obj.data.detach().to("cpu", dtype=torch.float32)
        except Exception:
            continue
        diff = (current - ckpt_val.detach().to("cpu", dtype=torch.float32)).abs().max().item()
        n_checked += 1
        if diff > max_abs:
            max_abs = diff
        if diff > tol:
            mismatches.append((full_key, diff))
    return n_checked, max_abs, mismatches

def _apply_image_processor_pixels(processor, args):
    """Align with zoomOnce/src/train.py (ip.min_pixels / max_pixels) and models/qwen3vl.py factor formula."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return None
    patch = getattr(ip, "patch_size", 16)
    merge = getattr(ip, "merge_size", 2)
    fsq = (patch * merge) ** 2
    if args.max_pixels is not None:
        max_px = int(args.max_pixels)
    else:
        max_px = fsq * int(args.max_factor)
    if args.min_pixels is not None:
        min_px = int(args.min_pixels)
    else:
        min_px = fsq * int(args.min_factor)
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = min_px
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = max_px
    return patch, merge, min_px, max_px

def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU evaluation. Uses src.eval.run_evaluation; defaults match eval_* in src/args.py.",
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--datasets", type=str, nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=100, help="same as args.eval_batch_size (default 100)")
    parser.add_argument(
        "--is_zoomin",
        type=parse_zoomin_mode,
        default="auto",
        help=(
            "ZoomOnce wrapper mode: auto|true|false (default auto).\n"
            "  auto  = detect zoomin_adapter_state.pt under model_path;\n"
            "          present → load the ZoomIn wrapper; absent → load plain Qwen3-VL\n"
            "          (do not attach the ROI gate and KV-inject hook to an SFT-only / "
            "public Qwen3-VL checkpoint, where a random adapter would break inference).\n"
            "  true  = force the ZoomIn wrapper (warn if the adapter file is missing).\n"
            "  false = force plain Qwen3-VL and ignore any adapter in the checkpoint."
        ),
    )
    parser.add_argument("--task", type=str, default="all", help="same as args.eval_task")
    parser.add_argument("--inst_style", type=str, default="instruction", help="same as args.eval_inst_style")
    parser.add_argument("--language", type=str, default="en", help="same as args.eval_language")
    parser.add_argument("--gt_type", type=str, default="positive", help="same as args.eval_gt_type")
    parser.add_argument(
        "--use_demo_format",
        type=parse_bool,
        default=True,
        help="same as args.eval_use_demo_format (default true, matching training demo.json)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="same as args.eval_max_new_tokens (default 128)",
    )
    parser.add_argument(
        "--sample_timeout",
        type=float,
        default=120.0,
        help="per-sample timeout in seconds (same default as run_evaluation)",
    )
    parser.add_argument(
        "--max_factor",
        type=int,
        default=16384,
        help="max_pixels = (patch*merge)^2 * max_factor（Qwen3-VL: 1024*16384=16,777,216，aligned with the RL pixel cap）",
    )
    parser.add_argument(
        "--min_factor",
        type=int,
        default=64,
        help="min_pixels = (patch*merge)^2 * min_factor（Qwen3-VL: 1024*64=65,536，aligned with the RL pixel cap）",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=None,
        help="if set, writes image_processor.max_pixels and overrides --max_factor",
    )
    parser.add_argument(
        "--min_pixels",
        type=int,
        default=None,
        help="if set, writes image_processor.min_pixels and overrides --min_factor",
    )
    parser.add_argument(
        "--log_json",
        type=str,
        default=None,
        help="Rank 0 only: write merge_rl_ckpts-compatible metrics JSON (metrics.overall.*).",
    )
    parser.add_argument(
        "--run_label",
        type=str,
        default=None,
        help="Human-readable id for logs (e.g. ckpt subfolder). Default: env EVAL_RUN_LABEL, else basename(model_path).",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        help=(
            "Attention backend: 'flash_attention_2' | 'eager' | 'sdpa' | None (auto).\n"
            "SFT checkpoints (LoRA-trained): 'flash_attention_2' matches training.\n"
            "RL checkpoints: leave None or pass 'eager' to match RL training default."
        ),
    )
    parser.add_argument(
        "--model_device_map",
        type=str,
        default="",
        help=(
            "If non-empty, pass this value as `device_map=` to `from_pretrained`,\n"
            "skip the post-load `model.to(cuda:local_rank)`, and let HuggingFace\n"
            "Accelerate spread the model across ALL visible GPUs on this rank\n"
            "(intra-rank tensor parallel).  Empty (default) = legacy per-rank\n"
            "data-parallel (1 full model per GPU).\n"
            "\n"
            "Recommended values:\n"
            "  ''        — DP, 1 model copy per GPU (current behaviour).\n"
            "  'auto'    — HF auto-shards layers across all visible GPUs on this\n"
            "              rank; combine with NPROC_PER_NODE=1 (1 rank per node,\n"
            "              the rank owns all 8 GPUs).  Per-GPU peak drops ~75%\n"
            "              at the cost of wall-clock ~8x vs DP=8.\n"
            "  'balanced'— same idea, more balanced layer-per-GPU placement.\n"
            "\n"
            "Use this when MAX_PIXELS=12,845,056 5K screenspot_pro frames OOM\n"
            "your 80G HBM (KV cache + activation peak ~50G + weights 16G).\n"
            "ZoomOnce wrapper (is_zoomin=True) under TP is experimental — ROI gate\n"
            "+ KV-inject hooks cross device boundaries and may degrade silently;\n"
            "prefer DP for is_zoomin=True checkpoints."
        ),
    )
    parser.add_argument(
        "--system_prompt_style",
        type=str,
        default="auto",
        choices=["auto", "grounding_think", "liangyu_combine"],
        help=(
            "System-prompt preset (default: auto):\n"
            "  auto              = grounding_think (always; use LIANGYU_COMBINE_MODE=1\n"
            "                      for LiangYu's qwen3_combine checkpoints)\n"
            "  grounding_think   = zoomOnce SFT/RL convention (<grounding_think>+<answer>)\n"
            "  liangyu_combine   = verbatim copy of get_qwen3_vl_prompt_msg() in\n"
            "                      ScreenSpot-Pro-GUI-Grounding/models/qwen3_combine.py.\n"
            "                      Use with --text_before_image and --max_new_tokens 256\n"
            "                      to exactly replicate LiangYu's qwen3_combine pipeline.\n"
            "  Mismatch with the model's training prompt typically costs 3-10pp on "
            "screenspot_pro / UI-Vision."
        ),
    )
    parser.add_argument(
        "--text_before_image",
        type=parse_bool,
        default=False,
        help=(
            "When True, build user message with instruction text BEFORE the image token,\n"
            "matching LiangYu's qwen3_combine.py get_qwen3_vl_prompt_msg() layout\n"
            "(magic_prompt=False branch: [{type:text,text:instr+'\\n'},{type:image,...}]).\n"
            "Default False (image first, standard zoomOnce order). Set True together\n"
            "with --system_prompt_style liangyu_combine to 1:1 replicate LiangYu's\n"
            "qwen3_combine eval. Env: TEXT_BEFORE_IMAGE."
        ),
    )
    parser.add_argument(
        "--print_samples",
        type=int,
        default=0,
        help=(
            "Dump the FULL input + raw output + parsed coordinate of the first N "
            "samples (rank 0 only by default). Useful for visually verifying that "
            "system_prompt / coordinate space / output format are aligned with the "
            "model's training distribution. Set 10 for the first run on a new ckpt; "
            "0 disables (default). Env var EVAL_PRINT_SAMPLES has the same effect; "
            "EVAL_PRINT_SAMPLES_ALL_RANKS=1 makes every rank print."
        ),
    )
    parser.add_argument(
        "--liangyu_mode",
        type=lambda s: str(s).strip().lower() in ("1", "true", "yes", "y", "on"),
        default=False,
        help=(
            "Replicate ScreenSpot-Pro-GUI-Grounding/eval_screenspot_pro.py + "
            "osworld-g/qwen25_vllm_osworld_g.py 1:1 (per-sample dynamic screen "
            "resolution, OS-G-specific FN_CALL template with 'return wait for "
            "infeasible' hint, /resized_W normalization, guide_text priming). "
            "Default off — set 1/true/yes to enable. Overrides --system_prompt_style "
            "for the inference path. Env: LIANGYU_MODE."
        ),
    )
    parser.add_argument(
        "--magic_prompt",
        type=lambda s: str(s).strip().lower() in ("1", "true", "yes", "y", "on"),
        default=False,
        help=(
            "Wrap user instruction with 'Please complete the following tasks by "
            "clicking using `left_click` function: ...' for screenspot/screenspot_v2/"
            "screenspot_pro/ui_vision. OS-G datasets always use 'via mouse click or "
            "wait: ...' regardless of this flag. LiangYu's run_ss_all.sh defaults to "
            "true; set to match the run you're replicating. Env: MAGIC_PROMPT."
        ),
    )
    parser.add_argument(
        "--use_guide_text",
        type=lambda s: str(s).strip().lower() in ("1", "true", "yes", "y", "on"),
        default=True,
        help=(
            "Prepend the assistant turn with `<tool_call>\\n{...action=\"left_click\","
            "coordinate=[` to force the model into a left_click choice (matches "
            "qwen2_5vl.py:208). Without this MAI-UI-8B drifts into mouse_move / "
            "freeform output. Default on. Set 0/false to disable for A/B. "
            "Env: USE_GUIDE_TEXT."
        ),
    )
    parser.add_argument(
        "--two_stage_zoom",
        type=lambda s: str(s).strip().lower() in ("1", "true", "yes", "y", "on"),
        default=False,
        help=(
            "When True, after the first forward pass returns a usable point, "
            "crop a (W/2 × H/2) box centred on that point (edge-clamped with "
            "reverse-direction padding), resize it back to the original (W, H), "
            "and run a second forward pass on the zoomed image. The second-pass "
            "coordinate is mapped back to the original image frame. Triggered "
            "only when the original image is > 256 px on both sides AND the "
            "first pass parsed successfully; falls back to the first-pass "
            "result silently otherwise. Works with both --liangyu_mode and the "
            "standard inference path. ORTHOGONAL to --is_zoomin (which is the "
            "model-architecture ROI-injection flag — they may be combined). "
            "Default off. Env: EVAL_TWO_STAGE_ZOOM."
        ),
    )
    args = parser.parse_args()
    if args.run_label is None or not str(args.run_label).strip():
        args.run_label = (os.environ.get("EVAL_RUN_LABEL") or "").strip() or None
    if args.run_label is None:
        args.run_label = os.path.basename(os.path.normpath(args.model_path))

    _zoomin_mode = args.is_zoomin
    _has_adapter, _has_zoomin_cfg, _adapter_pt = _detect_zoomin_adapter(args.model_path)
    if _zoomin_mode == "auto":
        args.is_zoomin = bool(_has_adapter)
        if args.is_zoomin:
            _model_flavor = "zoomOnce-trained (has ZoomIn adapter)"
        else:
            _model_flavor = "LiangYu-style / pure Qwen3-VL (no ZoomIn adapter)"
        _zoomin_detect_msg = (
            f"[is_zoomin=auto] zoomin_adapter_state.pt={'found' if _has_adapter else 'MISSING'}, "
            f"zoomin_config.json={'found' if _has_zoomin_cfg else 'MISSING'}\n"
            f"                 → model flavor: {_model_flavor}\n"
            f"                 → resolved is_zoomin={args.is_zoomin}"
        )
    elif _zoomin_mode == "true":
        args.is_zoomin = True
        if not _has_adapter:
            _safety_override = os.environ.get(
                "EVAL_ALLOW_ZOOMIN_WITHOUT_ADAPTER", ""
            ).strip().lower() in ("1", "true", "yes", "y")
            if not _safety_override:
                raise SystemExit(
                    "\n[eval_only] Refusing to launch: IS_ZOOMIN=true was forced "
                    "but no zoomin_adapter_state.pt found under\n"
                    f"             {args.model_path}\n"
                    "  This usually means the checkpoint is a pure Qwen3-VL "
                    "(SFT-only / public release) ckpt such as MAI-UI-8B-6400 or\n"
                    "  Qwen3_8B_Combine_Stage2, which was never trained with the "
                    "ZoomIn ROI adapter.  Running with IS_ZOOMIN=true on these would\n"
                    "  (a) install ROI gate + KV-inject with random weights "
                    "(corrupts inject_layers), and\n"
                    "  (b) auto-pick the 'grounding_think' system prompt (OOD for "
                    "tool_call-trained ckpts).\n"
                    "  Pick ONE of the following and retry:\n"
                    "    - unset IS_ZOOMIN          # default 'auto' — recommended\n"
                    "    - IS_ZOOMIN=auto           # explicit auto-detect\n"
                    "    - IS_ZOOMIN=false          # force pure Qwen3-VL\n"
                    "  Only override with EVAL_ALLOW_ZOOMIN_WITHOUT_ADAPTER=1 if you "
                    "*really* want random-adapter ZoomIn (debug only)."
                )
        _zoomin_detect_msg = (
            f"[is_zoomin=true] forced ZoomIn wrapper "
            f"(adapter weights {'found' if _has_adapter else 'MISSING → wrapper will run with RANDOM adapter init (override via EVAL_ALLOW_ZOOMIN_WITHOUT_ADAPTER=1)'})"
        )
    else:
        args.is_zoomin = False
        _zoomin_detect_msg = (
            f"[is_zoomin=false] forced pure Qwen3-VL "
            f"(ignoring adapter weights {'present' if _has_adapter else 'absent'} in checkpoint)"
        )

    _sps = (args.system_prompt_style or "auto").strip().lower()
    if _sps == "auto":
        _resolved_sps = "grounding_think" if args.is_zoomin else "tool_call"
    else:
        _resolved_sps = _sps
    _sps_msg = (
        f"[system_prompt=auto] is_zoomin={args.is_zoomin} → using preset '{_resolved_sps}'"
        if _sps == "auto"
        else f"[system_prompt={_sps}] forced preset '{_resolved_sps}'"
    )
    if (os.environ.get("EVAL_SYSTEM_PROMPT") or "").strip():
        _sps_msg += "  (will be OVERRIDDEN by EVAL_SYSTEM_PROMPT env)"
    if args.liangyu_mode:
        _sps_msg += (
            "\n                 [liangyu_mode=1] system_prompt_style preset is BYPASSED — "
            "per-sample\n                 prompts will be built by build_liangyu_messages "
            "(screenspot/OS-G split,\n                 dynamic resolution, "
            f"magic_prompt={args.magic_prompt}, use_guide_text={args.use_guide_text})"
        )

    _device_map_arg = (args.model_device_map or "").strip()
    _use_tp = bool(_device_map_arg)
    _tp_msg = None
    if _use_tp:
        _local_ws_env = int(
            os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC_PER_NODE", "1") or "1")
        )
        _ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        _tp_msg = (
            f"[model_device_map='{_device_map_arg}'] intra-rank TP enabled — "
            f"{_ngpu} GPU(s) visible to this rank.\n"
            f"                 LOCAL_WORLD_SIZE={_local_ws_env} (expect 1 for full-node TP)."
        )
        if _local_ws_env > 1:
            _tp_msg += (
                "\n                 ⚠  LOCAL_WORLD_SIZE > 1 with TP: each rank's "
                "model_device_map='" + _device_map_arg + "' will try to fan out\n"
                "                    across the SAME physical GPUs that other "
                "ranks on this node already own → OOM / device conflicts.\n"
                "                    Re-launch with NPROC_PER_NODE=1 if you want full-node TP."
            )
        if args.is_zoomin:
            _tp_msg += (
                "\n                 [ZoomOnce-TP] is_zoomin=True + device_map sharding:"
                "\n                    • Each adapter sub-module will be PRE-PLACED on the "
                "same GPU as its inject_layer"
                "\n                      via base_model.hf_device_map → zero runtime "
                "adapter migrations (wrapper.py:1196 self-heal disabled in practice)."
                "\n                    • adapter_type='iterative_dual_slot' (single shared "
                "adapter): placed on the device hosting the"
                "\n                      majority of inject_layers; the minority pay only "
                "one hidden-state .to(adapter_dev) hop per forward."
                "\n                    • Every loaded ckpt tensor is bit-exact-verified after "
                "placement; mismatch → hard RuntimeError."
                "\n                    • ROI gate (install_zoomin_prefill_roi) already does "
                "roi_lm.to(hidden_states.device) at line 227,"
                "\n                      so no extra placement needed there."
                "\n                    Result: numerically identical to DP, only inter-GPU "
                "P2P overhead for KV cache reads in inject layers."
                "\n                    Recommended: run a 1-dataset A/B vs DP on the same "
                "ckpt for sanity before trusting full results."
            )

    rank = 0
    world_size = 1
    local_rank = 0
    is_distributed = False

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        is_distributed = True
        if not dist.is_initialized():
            dist.init_process_group(
                backend='nccl',
                timeout=timedelta(seconds=3600)
            )

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        if not _use_tp:
            torch.cuda.set_device(local_rank)

        if rank == 0:
            local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC_PER_NODE", 1)))
            est_nodes = max(1, world_size // max(1, local_ws))
            print(
                f"Distributed: world_size={world_size} (~{est_nodes} node(s), LOCAL_WORLD_SIZE={local_ws})",
                flush=True,
            )
            print("=" * 72, flush=True)
            print(_zoomin_detect_msg, flush=True)
            print(_sps_msg, flush=True)
            if _tp_msg is not None:
                print(_tp_msg, flush=True)
            print("=" * 72, flush=True)
    else:
        print("=" * 72, flush=True)
        print(_zoomin_detect_msg, flush=True)
        print(_sps_msg, flush=True)
        if _tp_msg is not None:
            print(_tp_msg, flush=True)
        print("=" * 72, flush=True)

    if is_distributed:
        dist.barrier()
        if rank == 0:
            print(
                f"\n{'='*72}\n"
                f"  EVAL RUN  |  checkpoint / model id:  {args.run_label}\n"
                f"  model_path: {args.model_path}\n"
                f"{'='*72}\n",
                flush=True,
            )
            print("Loading model components...")

    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration
    os.environ.setdefault("TRANSFORMERS_USE_FAST_IMAGE_PROCESSOR", "0")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    pm = _apply_image_processor_pixels(processor, args)
    if rank == 0 and pm is not None:
        _p, _m, _mn, _mx = pm
        print(
            f"[eval_only] image_processor: patch={_p} merge={_m} min_pixels={_mn} max_pixels={_mx} "
            f"(max_factor={args.max_factor}, min_factor={args.min_factor})",
            flush=True,
        )
    elif rank == 0 and pm is None:
        print("[eval_only] image_processor: missing, skip min/max_pixels", flush=True)

    if is_distributed:
        dist.barrier()

    try:
        from src.train import _detect_is_moe
        is_moe = _detect_is_moe(args.model_path)
    except:
        is_moe = False

    if rank == 0:
        print(f"Model type: {'MoE' if is_moe else 'Standard'}")
        print(f"Loading model weights to CPU...")

    import json as _json
    _peft_lora_path = None
    _peft_base_model_path = None
    _peft_detect_reason = []
    _meta_path = os.path.join(args.model_path, "training_metadata.json")
    if os.path.exists(_meta_path):
        try:
            with open(_meta_path) as _f:
                _meta = _json.load(_f)
            _peft_detect_reason.append(
                f"training_metadata.json: adapter_merged={_meta.get('adapter_merged')}, "
                f"base_model={_meta.get('base_model')}"
            )
            if _meta.get("adapter_merged"):
                for _candidate in ("lora_adapter", "_tmp"):
                    _d = os.path.join(args.model_path, _candidate)
                    if os.path.isdir(_d):
                        _peft_lora_path = _d
                        _peft_detect_reason.append(f"found {_candidate}/ in checkpoint dir → PEFT mode")
                        break
                if _peft_lora_path is None and _meta.get("lora_adapter_backup"):
                    _lora_bak = _meta["lora_adapter_backup"]
                    if os.path.isdir(_lora_bak):
                        _peft_lora_path = _lora_bak
                        _peft_detect_reason.append(
                            f"lora_adapter not in checkpoint dir; using NAS backup → {_lora_bak}"
                        )
                    else:
                        _peft_detect_reason.append(
                            f"lora_adapter_backup={_lora_bak} not accessible"
                        )
                if _peft_lora_path is None:
                    _peft_detect_reason.append(
                        "adapter_merged=True but lora_adapter/ not found locally or on NAS → MERGED mode fallback"
                    )

                if _peft_lora_path is not None and _meta.get("base_model"):
                    _primary_base = _meta["base_model"]
                    if os.path.isdir(_primary_base):
                        _peft_base_model_path = _primary_base
                        _peft_detect_reason.append(f"base_model accessible: {_primary_base}")
                    else:
                        _peft_detect_reason.append(
                            f"base_model not accessible: {_primary_base}"
                        )
                        _base_bak = _meta.get("base_model_backup", "")
                        if _base_bak and os.path.isdir(_base_bak):
                            _peft_base_model_path = _base_bak
                            _peft_detect_reason.append(
                                f"using base_model NAS backup: {_base_bak}"
                            )
                        else:
                            _peft_detect_reason.append(
                                f"base_model_backup={_base_bak!r} also not accessible → MERGED mode fallback"
                            )
                            _peft_lora_path = None
        except Exception as _meta_e:
            _peft_detect_reason.append(f"training_metadata.json parse error: {_meta_e}")
    else:
        _peft_detect_reason.append("training_metadata.json: NOT FOUND")
        for _candidate in ("lora_adapter", "_tmp"):
            _d = os.path.join(args.model_path, _candidate)
            _d_cfg = os.path.join(_d, "adapter_config.json")
            if os.path.isdir(_d) and os.path.exists(_d_cfg):
                try:
                    with open(_d_cfg) as _f:
                        _adapter_cfg = _json.load(_f)
                    _base_from_adapter = _adapter_cfg.get("base_model_name_or_path", "")
                    if _base_from_adapter and os.path.isdir(_base_from_adapter):
                        _peft_lora_path = _d
                        _peft_base_model_path = _base_from_adapter
                        _peft_detect_reason.append(
                            f"no training_metadata.json but found {_candidate}/adapter_config.json "
                            f"→ base={_base_from_adapter} → PEFT mode"
                        )
                        break
                    else:
                        _peft_detect_reason.append(
                            f"found {_candidate}/adapter_config.json but base_model_name_or_path="
                            f"'{_base_from_adapter}' is not an existing directory → skip"
                        )
                except Exception as _ae:
                    _peft_detect_reason.append(f"{_candidate}/adapter_config.json parse error: {_ae}")

    if rank == 0:
        print(f"\n[PEFT-detect] checkpoint: {args.model_path}", flush=True)
        for _r in _peft_detect_reason:
            print(f"  {_r}", flush=True)
        if _peft_lora_path:
            print(
                f"[PEFT-detect] PEFT mode — base+LoRA (exact training-eval numerics)\n"
                f"  base_model: {_peft_base_model_path}\n"
                f"  lora_path:  {_peft_lora_path}",
                flush=True,
            )
        else:
            print(
                "[PEFT-detect] Merged mode — bf16 LoRA merge precision loss "
                "(typically -3–5pp vs training eval).\n"
                "  To fix: ensure checkpoint directory has lora_adapter/ sub-folder AND training_metadata.json.",
                flush=True,
            )

    base_model_class = Qwen3VLMoeForConditionalGeneration if is_moe else Qwen3VLForConditionalGeneration

    _attn_impl = args.attn_implementation
    if _attn_impl is None:
        _attn_impl = os.environ.get("EVAL_ATTN_IMPL", "").strip() or None
    if _attn_impl is None:
        _attn_impl = "flash_attention_2"
    if rank == 0:
        print(f"[eval_only] attn_implementation={_attn_impl}", flush=True)

    _eval_dtype_str = os.environ.get("EVAL_TORCH_DTYPE", "bfloat16").strip().lower()
    _dtype_map = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                  "float32": torch.float32, "fp32": torch.float32,
                  "float16": torch.float16, "fp16": torch.float16}
    _load_dtype = _dtype_map.get(_eval_dtype_str, torch.bfloat16)
    if rank == 0:
        print(f"[eval_only] load dtype={_eval_dtype_str} ({_load_dtype})", flush=True)

    _load_device_map = _device_map_arg if _use_tp else "cpu"
    _base_load_kwargs = dict(
        torch_dtype=_load_dtype,
        device_map=_load_device_map,
        trust_remote_code=True,
        attn_implementation=_attn_impl,
    )

    if _peft_lora_path:
        from peft import PeftModel
        _peft_load_kwargs = dict(_base_load_kwargs)
        if os.path.isdir(_peft_base_model_path):
            _peft_load_kwargs["local_files_only"] = True
        _raw_base = base_model_class.from_pretrained(_peft_base_model_path, **_peft_load_kwargs)
        _peft_model = PeftModel.from_pretrained(_raw_base, _peft_lora_path, is_trainable=False)
        base_model = _peft_model.base_model.model
        del _peft_model
        if rank == 0:
            print("[eval_only] PEFT mode: LoRA applied dynamically via LoraLinear (no merge) — exact training-eval numerics.", flush=True)
    else:
        base_model = base_model_class.from_pretrained(
            args.model_path,
            **_base_load_kwargs,
        )

    if not hasattr(base_model.config, 'name_or_path') or not base_model.config.name_or_path:
        base_model.config.name_or_path = args.model_path

    if is_distributed:
        dist.barrier()
        if rank == 0:
            print("All ranks loaded model to CPU, moving to GPU...")

    if args.is_zoomin:
        from src.modeling.wrapper import Qwen3VLOnePassZoomin
        import json

        config_path = os.path.join(args.model_path, "zoomin_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                cfg = json.load(f)
        else:
            cfg = {}

        zc = _zoomin_cfg_fallbacks(cfg)
        if rank == 0 and not cfg:
            print(
                "[eval_only] WARNING: missing zoomin_config.json — using TrainArgs defaults for wrapper "
                "(may NOT match your checkpoint; prefer a saved HF dir from train.py).",
                flush=True,
            )
        elif rank == 0:
            print(
                f"[eval_only] zoomin resolved: gate_mode={zc['gate_mode']} chunk_k={zc['chunk_k']} "
                f"adapter_type={zc['adapter_type']} d_head={zc['crossattn_d_head']} "
                f"inject_layers={zc['inject_layers']}",
                flush=True,
            )

        model = Qwen3VLOnePassZoomin(
            base_model=base_model,
            processor=processor,
            tokenizer=tokenizer,
            roi_layers=zc["roi_layers"],
            inject_layers=zc["inject_layers"],
            vision_extract_layer=zc["vision_extract_layer"],
            gate_mode=zc["gate_mode"],
            chunk_k=zc["chunk_k"],
            hard_top_k=zc["hard_top_k"],
            hard_pad_ratio=zc["hard_pad_ratio"],
            hard_pad=zc["hard_pad"],
            hard_square=zc["hard_square"],
            hard_q_thr=zc["hard_q_thr"],
            hard_min_area=zc["hard_min_area"],
            hard_alpha=zc["hard_alpha"],
            hard_smooth_k=zc["hard_smooth_k"],
            adapter_type=zc["adapter_type"],
            adapter_ffn_mult=zc["adapter_ffn_mult"],
            crossattn_d_head=zc["crossattn_d_head"],
            adapter_dropout=zc["adapter_dropout"],
            adapter_use_hs_roi=zc["adapter_use_hs_roi"],
        )

        adapter_pt = os.path.join(args.model_path, "zoomin_adapter_state.pt")
        if os.path.exists(adapter_pt):
            try:
                adapter_state = torch.load(adapter_pt, map_location="cpu")
            except AttributeError as _e:
                if "DTensor" not in str(_e):
                    raise
                import pickle, io
                class _DTensorCompatUnpickler(pickle.Unpickler):
                    def find_class(self, mod, name):
                        if name == "DTensor":
                            try:
                                return super().find_class(mod, name)
                            except AttributeError:
                                from torch._tensor import Tensor as _T
                                return _T
                        return super().find_class(mod, name)
                import zipfile, pathlib
                _zf = zipfile.ZipFile(adapter_pt)
                _data = _zf.read("archive/data.pkl")
                _up = _DTensorCompatUnpickler(io.BytesIO(_data))
                raise RuntimeError(
                    f"\n\n[eval_only] Cannot load {adapter_pt}:\n"
                    "  The file contains DTensor objects (saved by FSDP2 training on a newer PyTorch).\n"
                    "  Convert the checkpoint from DTensor to plain CPU tensors, then rerun.\n"
                ) from _e
            adapter_state = {
                k: (v.to_local().detach().cpu() if hasattr(v, "to_local") else v)
                for k, v in adapter_state.items()
            }
            missing, unexpected = model._adapters.load_state_dict(adapter_state, strict=False)
            if rank == 0:
                print(f"[ZoomOnce] Loaded adapter weights from {adapter_pt}", flush=True)

                model_keys  = set(model._adapters.state_dict().keys())
                ckpt_keys   = set(adapter_state.keys())
                only_in_ckpt  = ckpt_keys - model_keys
                only_in_model = model_keys - ckpt_keys

                total_params_ckpt  = sum(v.numel() for v in adapter_state.values() if torch.is_tensor(v))
                total_params_model = sum(p.numel() for p in model._adapters.parameters())

                print(
                    f"[Step2-Adapter] keys: ckpt={len(ckpt_keys)}, model={len(model_keys)}  "
                    f"params: ckpt={total_params_ckpt:,}, model={total_params_model:,}",
                    flush=True,
                )
                if missing:
                    print(f"  Missing keys ({len(missing)}) — remain random: {missing}", flush=True)
                if unexpected:
                    print(f"  ⚠  Unexpected keys ({len(unexpected)}) — ignored: {unexpected}", flush=True)
                if only_in_ckpt:
                    print(f"  ⚠  Only-in-ckpt (ignored): {sorted(only_in_ckpt)[:10]}", flush=True)
                if only_in_model:
                    print(f"  Only-in-model (stays random): {sorted(only_in_model)[:10]}", flush=True)
                if not missing and not only_in_model:
                    print("  All adapter keys matched and loaded.", flush=True)

                print("[Step2-Adapter] Weight stats (sample):", flush=True)
                _sample_keys = sorted(ckpt_keys)[:5]
                for _k in _sample_keys:
                    _v = adapter_state[_k].float()
                    print(
                        f"  {_k}: shape={tuple(_v.shape)}  "
                        f"mean={_v.mean():.4e}  std={_v.std():.4e}  norm={_v.norm():.4f}",
                        flush=True,
                    )
                _verify_key = next(iter(model_keys & ckpt_keys), None)
                if _verify_key:
                    _v_ckpt  = adapter_state[_verify_key].float()
                    _parts   = _verify_key.split(".", 1)
                    _mod_key = _parts[0]
                    _param_suffix = _parts[1] if len(_parts) > 1 else ""
                    try:
                        _submod = model._adapters[_mod_key]
                        _obj = _submod
                        for _attr in _param_suffix.split("."):
                            _obj = getattr(_obj, _attr)
                        _v_model = _obj.data.cpu().float()
                        _max_diff = (_v_model - _v_ckpt).abs().max().item()
                        _match = "match" if _max_diff < 1e-3 else f"MISMATCH max_diff={_max_diff:.4e}"
                        print(f"  Load verify '{_verify_key}': {_match}", flush=True)
                    except Exception as _ve:
                        print(f"  Load verify '{_verify_key}': skip ({_ve})", flush=True)

            if _use_tp:
                _placements = _place_zoomin_adapters_per_device_map(model, base_model)
                if rank == 0:
                    if _placements:
                        print(
                            f"[ZoomOnce-TP] Pre-placed {len(_placements)} adapter sub-module(s) "
                            f"per base_model.hf_device_map:",
                            flush=True,
                        )
                        for _ak, _adev, _areason in _placements:
                            print(f"  _adapters[{_ak!r}] -> {_adev}   ({_areason})", flush=True)
                    else:
                        print(
                            "[ZoomOnce-TP] No hf_device_map found on base_model — "
                            "adapters left on CPU; wrapper will self-heal on first forward.",
                            flush=True,
                        )

                    _n_checked, _max_abs, _mismatches = _verify_adapter_values_preserved(
                        model, adapter_state, tol=1e-6
                    )
                    if _mismatches:
                        _msg = (
                            f"[ZoomOnce-TP] POST-PLACEMENT WEIGHT MISMATCH on "
                            f"{len(_mismatches)} / {_n_checked} keys (max abs diff {_max_abs:.4e}):\n"
                            + "\n".join(f"    {k}: {d:.4e}" for k, d in _mismatches[:10])
                            + ("\n    ..." if len(_mismatches) > 10 else "")
                        )
                        raise RuntimeError(_msg)
                    else:
                        print(
                            f"[ZoomOnce-TP] All {_n_checked} adapter tensors preserved bit-exactly "
                            f"after device placement (max |Δ| = {_max_abs:.2e}).",
                            flush=True,
                        )
        else:
            if rank == 0:
                print(f"[ZoomOnce] WARNING: {adapter_pt} not found – adapter uses random init!", flush=True)
    else:
        model = base_model

    if is_distributed:
        if not _use_tp:
            model = model.to(f'cuda:{local_rank}')

        dist.barrier()

        if _use_tp:
            _accel_device = "cuda:0"
        else:
            _accel_device = f"cuda:{local_rank}"

        class SimpleAccelerator:
            def __init__(self, rank, world_size, device):
                self.process_index = rank
                self.num_processes = world_size
                self.device = device
                self.is_main_process = (rank == 0)

            def gather_object(self, obj):
                gathered = [None] * self.num_processes
                dist.all_gather_object(gathered, obj)
                return gathered

            def wait_for_everyone(self):
                dist.barrier()

        accelerator = SimpleAccelerator(rank, world_size, _accel_device)
        is_main = (rank == 0)

        if is_main:
            if _use_tp:
                print(
                    f"Model ready  |  TP across all GPUs of each of {world_size} rank(s)  "
                    f"|  run_label={args.run_label}",
                    flush=True,
                )
            else:
                print(f"Model ready on all {world_size} GPUs  |  run_label={args.run_label}")
            print(f"Datasets: {args.datasets}\n")
    else:
        print(
            f"\n{'='*72}\n"
            f"  EVAL RUN  |  checkpoint / model id:  {args.run_label}\n"
            f"  model_path: {args.model_path}\n"
            f"{'='*72}\n",
            flush=True,
        )
        print("Running in single-GPU mode")
        accelerator = None
        is_main = True
        if not _use_tp:
            model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    if is_main:
        print(f"\n[DEBUG] Model state before evaluation:")
        print(f"  Model type: {type(model).__name__}")
        print(f"  Model device: {next(model.parameters()).device}")
        _hf_dmap = None
        for _candidate in (model, getattr(model, "model", None)):
            if _candidate is None:
                continue
            _hf_dmap = getattr(_candidate, "hf_device_map", None)
            if _hf_dmap:
                break
        if _hf_dmap:
            from collections import Counter
            _dev_hist = Counter(str(d) for d in _hf_dmap.values())
            print(f"  hf_device_map: {len(_hf_dmap)} modules, "
                  f"placement: {dict(_dev_hist)}", flush=True)
            _items = list(_hf_dmap.items())
            for _k, _v in _items[:3]:
                print(f"    {_k:60s} -> {_v}", flush=True)
            if len(_items) > 6:
                print(f"    ...", flush=True)
            for _k, _v in _items[-3:]:
                print(f"    {_k:60s} -> {_v}", flush=True)
        print(f"  Has config: {hasattr(model, 'config')}")
        if hasattr(model, 'config'):
            config = model.config
            print(f"  Config has name_or_path: {hasattr(config, 'name_or_path')}")
            if hasattr(config, 'name_or_path'):
                print(f"  name_or_path: {config.name_or_path}")
            print(f"  Config has _name_or_path: {hasattr(config, '_name_or_path')}")
        print()

    dataset_metrics = run_evaluation(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        datasets=args.datasets,
        output_dir=args.output_dir,
        checkpoint_name="eval_only",
        global_step=0,
        epoch=0,
        is_zoomin=args.is_zoomin,
        task=args.task,
        inst_style=args.inst_style,
        language=args.language,
        gt_type=args.gt_type,
        batch_size=args.batch_size,
        use_demo_format=args.use_demo_format,
        accelerator=accelerator,
        sample_timeout=args.sample_timeout,
        max_new_tokens=args.max_new_tokens,
        system_prompt_style=args.system_prompt_style,
        print_samples=args.print_samples,
        liangyu_mode=args.liangyu_mode,
        magic_prompt=args.magic_prompt,
        use_guide_text=args.use_guide_text,
        text_before_image=args.text_before_image,
        two_stage_zoom=args.two_stage_zoom,
    )

    if accelerator is not None and accelerator.num_processes > 1 and dataset_metrics:
        rank = int(accelerator.process_index)
        world = int(accelerator.num_processes)
        summary_items = []
        total_weight = 0
        weighted_action = 0.0
        for ds_name, metrics in dataset_metrics.items():
            action_acc = float(metrics.get("action_acc", 0.0))
            num_total = int(metrics.get("num_total", 0))
            summary_items.append(f"{ds_name}:{action_acc*100:.2f}%({num_total})")
            weighted_action += action_acc * num_total
            total_weight += num_total
        weighted = (weighted_action / total_weight * 100.0) if total_weight > 0 else 0.0
        print(
            f"[Rank {rank}/{world}] run_label={args.run_label} | Eval@eval_only weighted_action={weighted:.2f}% | "
            + " | ".join(summary_items),
            flush=True,
        )

    if is_main and dataset_metrics:
        print(f"\n[GLOBAL TABLE] checkpoint / model id: {args.run_label}\n", flush=True)
        print_trainer_style_eval_summary(dataset_metrics, global_step=0, epoch=0)

    if is_main:
        print("\n" + "="*60)
        print(f"✓ Evaluation finished  |  {args.run_label}  (metrics are all-reduced across ranks)")
        print("="*60 + "\n")

        if args.log_json:
            import json as _json

            overall: dict = {}
            if dataset_metrics and len(args.datasets) == 1:
                ds = args.datasets[0]
                m = dataset_metrics.get(ds, {})
                nt = int(m.get("num_total", 0))
                nc = int(m.get("num_correct_action", 0))
                overall = {
                    "action_acc": float(m.get("action_acc", 0.0)),
                    "num_correct_action": nc,
                    "num_total": nt,
                    "text_acc": float(m.get("text_acc", 0.0)),
                    "icon_acc": float(m.get("icon_acc", 0.0)),
                }
            elif dataset_metrics:
                total_n = sum(int(v.get("num_total", 0)) for v in dataset_metrics.values())
                total_c = sum(int(v.get("num_correct_action", 0)) for v in dataset_metrics.values())
                overall = {
                    "action_acc": (total_c / total_n) if total_n else 0.0,
                    "num_correct_action": total_c,
                    "num_total": total_n,
                    "text_acc": 0.0,
                    "icon_acc": 0.0,
                }
            report = {"metrics": {"overall": overall}, "eval_run_label": args.run_label}
            _lp = os.path.abspath(args.log_json)
            _parent = os.path.dirname(_lp)
            if _parent:
                os.makedirs(_parent, exist_ok=True)
            with open(args.log_json, "w", encoding="utf-8") as f:
                _json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"[eval_only] Wrote {args.log_json}", flush=True)

if __name__ == "__main__":
    main()
