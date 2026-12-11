from __future__ import annotations
from typing import List, Optional

import contextlib
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from .zoomin_cache import ZoominCache
from .adapters import (
    PreMergeROIAdapter,
    ROITokenCrossAttnAdapter,
    PriorCorrectedCrossAttnAdapter,
    PriorCorrectedDualSlotROIAdapter,
    IterativeDualSlotROIAdapter,
    DualSlotState,
)
from .install_zoomin_onepass import install_zoomin_prefill_roi
from .roi_utils import get_token_positions_batch

def _zoomonce_quiet() -> bool:
    """When True, suppress verbose [ZoomOnce] forward/generate/DIAG prints (see ZOOMONCE_QUIET)."""
    return os.environ.get("ZOOMONCE_QUIET", "").strip().lower() in ("1", "true", "yes")

def log_zoomin_roi_debug(
    model,
    gt_coords_norm=None,
    prefix: str = "[ZoomIn]",
    sample_ids=None,
    inject_layers=None,
):
    """Print a comprehensive ZoomIn ROI-selection + injection summary.

    Call this immediately after model.generate() / model.forward() to inspect:
      1. Which ROI bbox was selected (ori_bbox + padded bbox in grid space)
      2. Whether the GT point falls inside the selected ROI
      3. Which LM token IDs (absolute) are injected into each inject layer
      4. The injection adapter type and layer list

    Args:
        model:            Qwen3VLOnePassZoomin wrapper, or any object whose
                          ._zoomin_cache holds a populated ZoominCache.
        gt_coords_norm:   Per-sample GT coordinates in [0,1] normalised space.
                          Accepts:
                            - None                   → GT info skipped
                            - (x, y)                 → applied to all samples
                            - [(x0,y0),(x1,y1), …]  → one entry per batch item
                          Coordinates may also be given in 0–1000 integer space;
                          values > 1 are auto-divided by 1000.
        prefix:           Log prefix string, e.g. "[ROLLOUT]" or "[DIAGNOSE]".
        sample_ids:       Optional list of identifiers (str/int) per batch item,
                          printed alongside each sample log line.
        inject_layers:    Optional list[int] of inject layer indices; printed in
                          the header when provided.
    """
    zc = None
    _wrapper = None
    if hasattr(model, "_zoomin_cache"):
        zc = model._zoomin_cache
        _wrapper = model
    elif hasattr(model, "model") and hasattr(model.model, "_zoomin_cache"):
        zc = model.model._zoomin_cache
        _wrapper = model

    if zc is None:
        print(f"{prefix}[ROI-DBG] ZoominCache not found on model — skipping.", flush=True)
        return

    _snap_dbg   = getattr(_wrapper, "_last_prefill_debug",       None) if _wrapper is not None else None
    _snap_roi   = getattr(_wrapper, "_last_prefill_roi_lm_idx",  None) if _wrapper is not None else None
    _snap_patch = getattr(_wrapper, "_last_prefill_roi_patch_idx", None) if _wrapper is not None else None

    if _snap_dbg:
        dbg_list       = _snap_dbg
        roi_lm_list    = _snap_roi   if _snap_roi   is not None else []
        roi_patch_list = _snap_patch if _snap_patch is not None else []
    else:
        dbg_list       = getattr(zc, "debug", [])
        roi_lm_list    = getattr(zc, "roi_lm_idx", [])
        roi_patch_list = getattr(zc, "roi_patch_idx", [])

    B = len(dbg_list)

    if B == 0:
        print(f"{prefix}[ROI-DBG] zc.debug is empty (no prefill ran?)", flush=True)
        return

    def _maybe_norm(coord):
        if coord is None:
            return None
        x, y = float(coord[0]), float(coord[1])
        if x > 1.0 or y > 1.0:
            x /= 1000.0; y /= 1000.0
        return (x, y)

    if gt_coords_norm is None:
        gt_list = [None] * B
    elif (
        isinstance(gt_coords_norm, (list, tuple))
        and len(gt_coords_norm) > 0
        and gt_coords_norm[0] is not None
        and not isinstance(gt_coords_norm[0], (list, tuple))
    ):
        gt_list = [_maybe_norm(gt_coords_norm)] * B
    else:
        gt_list = []
        for i in range(B):
            if i < len(gt_coords_norm):
                gt_list.append(_maybe_norm(gt_coords_norm[i]))
            else:
                gt_list.append(None)

    adapter_type_str = "?"
    inj_layers_str = str(inject_layers) if inject_layers is not None else "?"
    if hasattr(model, "_adapter_type"):
        adapter_type_str = model._adapter_type
    elif hasattr(model, "_adapter_type_str"):
        adapter_type_str = model._adapter_type_str
    if inject_layers is None and hasattr(model, "_inject_layers"):
        inj_layers_str = str(model._inject_layers)

    print(
        f"\n{prefix}[ROI-DBG] ══════════════════════ ZoomIn ROI + Inject Summary ══════════════════════",
        flush=True,
    )
    print(
        f"{prefix}[ROI-DBG] batch_size={B}  adapter_type={adapter_type_str}  inject_layers={inj_layers_str}",
        flush=True,
    )

    for b in range(B):
        sid = sample_ids[b] if (sample_ids is not None and b < len(sample_ids)) else b
        dbg = dbg_list[b] if b < len(dbg_list) else {}

        roi_lm = roi_lm_list[b] if b < len(roi_lm_list) else None
        roi_patch = roi_patch_list[b] if b < len(roi_patch_list) else None
        n_inj = int(roi_lm.numel()) if roi_lm is not None else 0

        mh = dbg.get("mh", "?")
        mw = dbg.get("mw", "?")
        ori_bboxes = dbg.get("ori_bboxes", [])
        roi_bboxes = dbg.get("roi_bboxes", [])
        gate_layer = dbg.get("layer_idx", "?")
        gate_mode  = dbg.get("gate_mode", "?")
        err        = dbg.get("error", None)

        print(f"{prefix}[ROI-DBG] ── sample[{sid}] ──────────────────────────────────────", flush=True)
        print(f"{prefix}[ROI-DBG]   grid=({mh}×{mw})  gate_layer={gate_layer}  mode={gate_mode}", flush=True)

        if err:
            print(f"{prefix}[ROI-DBG]   ⚠ gate error: {err}", flush=True)

        if not roi_bboxes:
            print(f"{prefix}[ROI-DBG]   ROI bbox : (none — ROI selection failed or empty)", flush=True)
        else:
            _grid_area = (mh * mw) if isinstance(mh, int) and isinstance(mw, int) and mh > 0 and mw > 0 else None
            for ki, (ob, rb) in enumerate(zip(ori_bboxes, roi_bboxes)):
                ox0, oy0, ox1, oy1 = ob
                rx0, ry0, rx1, ry1 = rb
                rw = rx1 - rx0 + 1
                rh = ry1 - ry0 + 1
                _cov_str = ""
                if _grid_area:
                    _bbox_cov = rw * rh / _grid_area
                    _cov_str = f"  bbox_cov={_bbox_cov:.3f} ({rw*rh}/{_grid_area} grid-cells)"
                print(
                    f"{prefix}[ROI-DBG]   ROI[{ki}] ori_bbox=(col{ox0}..{ox1},row{oy0}..{oy1})  "
                    f"padded_bbox=(col{rx0}..{rx1},row{ry0}..{ry1}) [{rw}×{rh} grid-cells]{_cov_str}",
                    flush=True,
                )
            _tr = dbg.get("bbox_token_ratio")
            if _tr is not None and _grid_area:
                print(
                    f"{prefix}[ROI-DBG]   Coverage : token_ratio={_tr:.3f}  bbox_ratio={dbg.get('bbox_area_ratio', '?'):.3f}"
                    f"  (roi_tokens={n_inj} / n_vis={_grid_area})",
                    flush=True,
                )

        gt_xy = gt_list[b]
        if gt_xy is not None and isinstance(mh, int) and isinstance(mw, int) and mh > 0 and mw > 0:
            gx_norm, gy_norm = gt_xy
            gt_col = gx_norm * mw
            gt_row = gy_norm * mh
            print(
                f"{prefix}[ROI-DBG]   GT point : norm=({gx_norm:.4f},{gy_norm:.4f})  "
                f"grid=col{gt_col:.2f},row{gt_row:.2f}",
                flush=True,
            )
            if roi_bboxes:
                any_contains = False
                for ki, rb in enumerate(roi_bboxes):
                    rx0, ry0, rx1, ry1 = rb
                    inside = (rx0 <= gt_col <= rx1) and (ry0 <= gt_row <= ry1)
                    if inside:
                        any_contains = True
                    status = "✓ INSIDE" if inside else "✗ OUTSIDE"
                    print(
                        f"{prefix}[ROI-DBG]   GT vs ROI[{ki}]: {status}  "
                        f"(roi_col=[{rx0},{rx1}], roi_row=[{ry0},{ry1}])",
                        flush=True,
                    )
                if any_contains:
                    print(f"{prefix}[ROI-DBG]   → GT IS CONTAINED in ROI ✓", flush=True)
                else:
                    print(f"{prefix}[ROI-DBG]   → GT NOT CONTAINED in ROI ✗ (ROI missed the target!)", flush=True)
            else:
                print(f"{prefix}[ROI-DBG]   GT containment: N/A (no ROI bbox)", flush=True)
        elif gt_xy is not None:
            print(f"{prefix}[ROI-DBG]   GT point provided but mh/mw invalid — skipping containment check", flush=True)
        else:
            print(f"{prefix}[ROI-DBG]   GT point : (not provided)", flush=True)

        if roi_lm is None or roi_lm.numel() == 0:
            print(f"{prefix}[ROI-DBG]   Inject   : NO tokens injected (roi_lm_idx empty)", flush=True)
        else:
            lm_ids = roi_lm.cpu().tolist()
            pat_ids = roi_patch.cpu().tolist() if roi_patch is not None else []
            _max_show = 20
            if len(lm_ids) <= _max_show:
                ids_str = str(lm_ids)
            else:
                ids_str = str(lm_ids[:_max_show]) + f" … (+{len(lm_ids)-_max_show} more)"
            if len(pat_ids) <= _max_show:
                patch_str = str(pat_ids)
            else:
                patch_str = str(pat_ids[:_max_show]) + f" … (+{len(pat_ids)-_max_show} more)"
            print(
                f"{prefix}[ROI-DBG]   Inject   : {n_inj} tokens  "
                f"lm_token_ids={ids_str}",
                flush=True,
            )
            print(
                f"{prefix}[ROI-DBG]             patch_ids={patch_str}",
                flush=True,
            )

        if b == 0:
            print(
                f"{prefix}[ROI-DBG]   Mechanism: adapter({adapter_type_str}) enriches hidden-states at "
                f"ROI LM positions → re-projected through W_K/W_V at layers {inj_layers_str} "
                f"(Q and MLP see original hs; only K,V are overridden)",
                flush=True,
            )

    print(
        f"{prefix}[ROI-DBG] ═══════════════════════════════════════════════════════════════════════",
        flush=True,
    )

def save_zoomin_roi_visualization(
    model,
    images,
    gt_coords_norm=None,
    gt_bboxes_norm=None,
    pred_coords_norm=None,
    save_dir: str | None = None,
    tag: str = "",
    sample_ids=None,
    image_names=None,
):
    """Save a side-by-side ROI visualization for each sample in the batch.

    Args:
        model:            Qwen3VLOnePassZoomin wrapper (or any object with
                          ._zoomin_cache).
        images:           PIL Image, or list[PIL Image | None], one per batch
                          sample.  Pass None for a sample if the image is
                          unavailable; only the heatmap panel will be shown.
        gt_coords_norm:   Same format as log_zoomin_roi_debug — None, (x,y),
                          or [(x0,y0), …]. Values > 1 are divided by 1000.
        pred_coords_norm: Predicted coordinate(s) from the model output.
                          Same format as gt_coords_norm — None, (x,y),
                          or [(x0,y0), …]. Values > 1 are divided by 1000.
                          Drawn as a blue circle on the image panel.
        save_dir:         Directory for PNG output.  Falls back to env var
                          ZOOMIN_ROI_VIS_DIR, then ./zoomin_roi_vis.
        tag:              Filename prefix, e.g. "rollout_step42" or
                          "diagnose_condB_idx3".
        sample_ids:       Optional per-sample identifiers for filenames.
    """
    if os.environ.get("ZOOMIN_DISABLE_VIS", "0").strip() == "1":
        return

    if save_dir is None:
        save_dir = os.environ.get("ZOOMIN_ROI_VIS_DIR", "").strip() or "zoomin_roi_vis"
    os.makedirs(save_dir, exist_ok=True)

    zc = None
    _wrapper_vis = None
    if hasattr(model, "_zoomin_cache"):
        zc = model._zoomin_cache
        _wrapper_vis = model
    elif hasattr(model, "model") and hasattr(model.model, "_zoomin_cache"):
        zc = model.model._zoomin_cache
        _wrapper_vis = model
    if zc is None:
        return

    _snap_dbg_vis = getattr(_wrapper_vis, "_last_prefill_debug", None) if _wrapper_vis is not None else None
    _snap_roi_vis = getattr(_wrapper_vis, "_last_prefill_roi_lm_idx", None) if _wrapper_vis is not None else None
    if _snap_dbg_vis:
        dbg_list    = _snap_dbg_vis
        roi_lm_list = _snap_roi_vis if _snap_roi_vis is not None else []
    else:
        dbg_list    = getattr(zc, "debug", [])
        roi_lm_list = getattr(zc, "roi_lm_idx", [])

    B = len(dbg_list)
    if B == 0:
        return

    if not isinstance(images, (list, tuple)):
        images = [images] * B
    img_list = list(images) + [None] * max(0, B - len(images))

    def _maybe_norm(coord):
        if coord is None:
            return None
        x, y = float(coord[0]), float(coord[1])
        if x > 1.0 or y > 1.0:
            x /= 1000.0; y /= 1000.0
        return (x, y)

    def _maybe_norm_bbox(bbox):
        """Normalise [x0,y0,x1,y1] from 0-1000 to 0-1 if needed."""
        if bbox is None:
            return None
        try:
            x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            if x0 > 1.0 or y0 > 1.0 or x1 > 1.0 or y1 > 1.0:
                x0 /= 1000.0; y0 /= 1000.0; x1 /= 1000.0; y1 /= 1000.0
            return (x0, y0, x1, y1)
        except Exception:
            return None

    if gt_coords_norm is None:
        gt_list = [None] * B
    elif (
        isinstance(gt_coords_norm, (list, tuple))
        and len(gt_coords_norm) > 0
        and gt_coords_norm[0] is not None
        and not isinstance(gt_coords_norm[0], (list, tuple))
    ):
        gt_list = [_maybe_norm(gt_coords_norm)] * B
    else:
        gt_list = []
        for i in range(B):
            if i < len(gt_coords_norm):
                gt_list.append(_maybe_norm(gt_coords_norm[i]))
            else:
                gt_list.append(None)

    if gt_bboxes_norm is None:
        gt_bbox_list = [None] * B
    else:
        gt_bbox_list = []
        for i in range(B):
            gt_bbox_list.append(_maybe_norm_bbox(gt_bboxes_norm[i]) if i < len(gt_bboxes_norm) else None)

    if pred_coords_norm is None:
        pred_list = [None] * B
    elif (
        isinstance(pred_coords_norm, (list, tuple))
        and len(pred_coords_norm) > 0
        and pred_coords_norm[0] is not None
        and not isinstance(pred_coords_norm[0], (list, tuple))
    ):
        pred_list = [_maybe_norm(pred_coords_norm)] * B
    else:
        pred_list = []
        for i in range(B):
            if i < len(pred_coords_norm):
                pred_list.append(_maybe_norm(pred_coords_norm[i]))
            else:
                pred_list.append(None)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("[ZoomIn][VIS] matplotlib not available — skip visualization.", flush=True)
        return

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    _ROI_PALETTE = [
        ("#00FF44", "#00CCAA"),
        ("#FF8800", "#FFAA44"),
        ("#FF44FF", "#CC00CC"),
        ("#FFD700", "#FF8C00"),
        ("#00BFFF", "#0055FF"),
    ]

    for b in range(B):
        sid     = sample_ids[b] if (sample_ids is not None and b < len(sample_ids)) else b
        dbg     = dbg_list[b] if b < len(dbg_list) else {}
        pil     = img_list[b] if b < len(img_list) else None
        gt_xy   = gt_list[b]
        gt_bbox = gt_bbox_list[b]
        pred_xy = pred_list[b]

        mh = dbg.get("mh", 0)
        mw = dbg.get("mw", 0)
        ori_bboxes = dbg.get("ori_bboxes", [])
        roi_bboxes = dbg.get("roi_bboxes", [])
        heat_flat  = dbg.get("heat_vis", None)

        gt_norm = gt_xy

        heat2d = None
        if heat_flat is not None and mh > 0 and mw > 0:
            try:
                _h = heat_flat.detach().float().cpu() if hasattr(heat_flat, "detach") else heat_flat
                import torch as _torch
                _h = _torch.as_tensor(_h).float()
                if _h.numel() == mh * mw:
                    heat2d = _h.reshape(mh, mw).numpy()
            except Exception:
                pass

        has_img  = pil is not None
        has_heat = heat2d is not None
        n_panels = int(has_img) + int(has_heat)
        if n_panels == 0:
            continue

        fig, axes = plt.subplots(1, n_panels, figsize=(8 * n_panels, 7))
        if n_panels == 1:
            axes = [axes]

        ax_idx = 0

        if has_img:
            ax = axes[ax_idx]; ax_idx += 1
            try:
                import numpy as np
                img_arr = np.array(pil)
                W_img, H_img = pil.size
            except Exception:
                has_img = False

            if has_img:
                ax.imshow(img_arr)

                for ki, rb in enumerate(roi_bboxes):
                    _pc, _oc = _ROI_PALETTE[ki % len(_ROI_PALETTE)]
                    col0, row0, col1, row1 = rb
                    if mw > 0 and mh > 0:
                        px0 = col0 * W_img / mw
                        py0 = row0 * H_img / mh
                        pw  = (col1 - col0 + 1) * W_img / mw
                        ph  = (row1 - row0 + 1) * H_img / mh
                        rect = mpatches.Rectangle(
                            (px0, py0), pw, ph,
                            linewidth=3, edgecolor=_pc, facecolor="none",
                            label=f"top{ki+1} padded",
                        )
                        ax.add_patch(rect)
                        ax.text(
                            px0 + 4, py0 + max(ph * 0.12, 18),
                            f"top{ki+1}",
                            fontsize=13, weight="bold", color=_pc,
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75),
                            zorder=14,
                        )

                for ki, ob in enumerate(ori_bboxes):
                    _pc, _oc = _ROI_PALETTE[ki % len(_ROI_PALETTE)]
                    col0, row0, col1, row1 = ob
                    if mw > 0 and mh > 0:
                        px0 = col0 * W_img / mw
                        py0 = row0 * H_img / mh
                        pw  = (col1 - col0 + 1) * W_img / mw
                        ph  = (row1 - row0 + 1) * H_img / mh
                        rect = mpatches.Rectangle(
                            (px0, py0), pw, ph,
                            linewidth=2, edgecolor=_oc, facecolor="none",
                            linestyle="--",
                            label=f"top{ki+1} ori",
                        )
                        ax.add_patch(rect)

                if gt_bbox is not None:
                    _gb_x0 = gt_bbox[0] * W_img
                    _gb_y0 = gt_bbox[1] * H_img
                    _gb_w  = (gt_bbox[2] - gt_bbox[0]) * W_img
                    _gb_h  = (gt_bbox[3] - gt_bbox[1]) * H_img
                    _gb_rect = mpatches.Rectangle(
                        (_gb_x0, _gb_y0), _gb_w, _gb_h,
                        linewidth=4, edgecolor="lime", facecolor="lime",
                        alpha=0.18, zorder=9, label="GT bbox",
                    )
                    ax.add_patch(_gb_rect)
                    _gb_border = mpatches.Rectangle(
                        (_gb_x0, _gb_y0), _gb_w, _gb_h,
                        linewidth=4, edgecolor="lime", facecolor="none",
                        zorder=9,
                    )
                    ax.add_patch(_gb_border)

                if gt_norm is not None:
                    gx_px = gt_norm[0] * W_img
                    gy_px = gt_norm[1] * H_img
                    _gx_1000 = int(round(gt_norm[0] * 1000))
                    _gy_1000 = int(round(gt_norm[1] * 1000))
                    ax.plot(gx_px, gy_px, marker="*", markersize=22,
                            color="red", markeredgecolor="yellow",
                            markeredgewidth=2, zorder=10, label="GT center")
                    contained = dbg.get("gt_in_roi", None)
                    _in_str = ("✓IN ROI" if contained else "✗NOT IN ROI") if contained is not None else ""
                    ax.annotate(
                        f"GT ({_gx_1000},{_gy_1000}) {_in_str}",
                        xy=(gx_px, gy_px),
                        xytext=(min(gx_px + W_img * 0.05, W_img * 0.78), max(gy_px - H_img * 0.08, H_img * 0.05)),
                        fontsize=11, weight="bold", color="yellow",
                        bbox=dict(boxstyle="round,pad=0.4", facecolor="red", alpha=0.88),
                        arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5),
                        zorder=11,
                    )

                if pred_xy is not None:
                    px_px = pred_xy[0] * W_img
                    py_px = pred_xy[1] * H_img
                    _px_1000 = int(round(pred_xy[0] * 1000))
                    _py_1000 = int(round(pred_xy[1] * 1000))
                    ax.plot(px_px, py_px, marker="o", markersize=16,
                            color="deepskyblue", markeredgecolor="navy",
                            markeredgewidth=2, zorder=12, label="Pred point")
                    _hit_str = ""
                    if roi_bboxes and mh > 0 and mw > 0:
                        _pc_ = pred_xy[0] * mw
                        _pr_ = pred_xy[1] * mh
                        _in_roi = any(
                            rb[0] <= _pc_ <= rb[2] and rb[1] <= _pr_ <= rb[3]
                            for rb in roi_bboxes
                        )
                        _hit_str = " ✓ROI" if _in_roi else " ✗ROI"
                    ax.annotate(
                        f"Pred ({_px_1000},{_py_1000}){_hit_str}",
                        xy=(px_px, py_px),
                        xytext=(min(px_px + W_img * 0.05, W_img * 0.78), min(py_px + H_img * 0.08, H_img * 0.90)),
                        fontsize=10, weight="bold", color="white",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="navy", alpha=0.88),
                        arrowprops=dict(arrowstyle="->", color="deepskyblue", lw=1.5),
                        zorder=13,
                    )

                ax.set_title(
                    f"[{tag}] sample={sid}\n"
                    f"Image + ROI bbox  grid=({mh}×{mw})",
                    fontsize=11,
                )
                ax.legend(loc="upper right", fontsize=8)
                ax.axis("off")

        if has_heat:
            ax = axes[ax_idx]; ax_idx += 1
            import numpy as np
            heat_show = heat2d
            im = ax.imshow(heat_show, cmap="hot", aspect="auto", origin="upper")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for ki, rb in enumerate(roi_bboxes):
                _pc, _oc = _ROI_PALETTE[ki % len(_ROI_PALETTE)]
                col0, row0, col1, row1 = rb
                rw = col1 - col0 + 1
                rh = row1 - row0 + 1
                rect = mpatches.Rectangle(
                    (col0 - 0.5, row0 - 0.5), rw, rh,
                    linewidth=3, edgecolor=_pc, facecolor="none",
                    label=f"top{ki+1} padded",
                )
                ax.add_patch(rect)
                ax.text(
                    col0 + 0.2, row0 + max(rh * 0.12, 1.2),
                    f"top{ki+1}",
                    fontsize=10, weight="bold", color=_pc,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.75),
                    zorder=14,
                )

            for ki, ob in enumerate(ori_bboxes):
                _pc, _oc = _ROI_PALETTE[ki % len(_ROI_PALETTE)]
                col0, row0, col1, row1 = ob
                rw = col1 - col0 + 1
                rh = row1 - row0 + 1
                rect = mpatches.Rectangle(
                    (col0 - 0.5, row0 - 0.5), rw, rh,
                    linewidth=2, edgecolor=_oc, facecolor="none",
                    linestyle="--",
                    label=f"top{ki+1} ori",
                )
                ax.add_patch(rect)

            if gt_norm is not None and mh > 0 and mw > 0:
                gt_col = gt_norm[0] * mw
                gt_row = gt_norm[1] * mh
                _gx_1000 = int(round(gt_norm[0] * 1000))
                _gy_1000 = int(round(gt_norm[1] * 1000))
                ax.plot(gt_col, gt_row, marker="*", markersize=18,
                        color="red", markeredgecolor="yellow",
                        markeredgewidth=2, zorder=10, label="GT point")
                contained = dbg.get("gt_in_roi", None)
                _in_str = ("✓IN ROI" if contained else "✗NOT IN ROI") if contained is not None else ""
                ax.annotate(
                    f"GT ({_gx_1000},{_gy_1000}) {_in_str}",
                    xy=(gt_col, gt_row),
                    xytext=(min(gt_col + mw * 0.05, mw * 0.78), max(gt_row - mh * 0.1, mh * 0.05)),
                    fontsize=10, weight="bold", color="yellow",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="red", alpha=0.88),
                    arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5),
                    zorder=11,
                )

            if pred_xy is not None and mh > 0 and mw > 0:
                pr_col = pred_xy[0] * mw
                pr_row = pred_xy[1] * mh
                _px_1000 = int(round(pred_xy[0] * 1000))
                _py_1000 = int(round(pred_xy[1] * 1000))
                ax.plot(pr_col, pr_row, marker="o", markersize=14,
                        color="deepskyblue", markeredgecolor="navy",
                        markeredgewidth=2, zorder=12, label="Pred point")
                _hit_str = ""
                if roi_bboxes:
                    _in_roi = any(
                        rb[0] <= pr_col <= rb[2] and rb[1] <= pr_row <= rb[3]
                        for rb in roi_bboxes
                    )
                    _hit_str = " ✓ROI" if _in_roi else " ✗ROI"
                ax.annotate(
                    f"Pred ({_px_1000},{_py_1000}){_hit_str}",
                    xy=(pr_col, pr_row),
                    xytext=(min(pr_col + mw * 0.05, mw * 0.78), min(pr_row + mh * 0.08, mh * 0.90)),
                    fontsize=9, weight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="navy", alpha=0.88),
                    arrowprops=dict(arrowstyle="->", color="deepskyblue", lw=1.5),
                    zorder=13,
                )

            ax.set_xlabel("grid col (width)")
            ax.set_ylabel("grid row (height)")
            ax.set_title(
                f"[{tag}] sample={sid}\n"
                f"Attention heatmap  grid=({mh}×{mw})",
                fontsize=11,
            )
            ax.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        safe_tag = tag.replace("/", "_").replace(" ", "_").replace("[", "").replace("]", "")
        _img_name_b = image_names[b] if (image_names is not None and b < len(image_names)) else None
        if _img_name_b:
            import os as _os_fn
            _img_stem = _os_fn.path.splitext(_os_fn.path.basename(str(_img_name_b)))[0]
            import re as _re_fn
            _img_stem = _re_fn.sub(r"[^\w\-\.]", "_", _img_stem)[:60]
            fname = f"{_img_stem}__{safe_tag}.png"
        else:
            fname = f"{safe_tag}_s{sid}_{ts}.png"
        save_path = os.path.join(save_dir, fname)
        try:
            plt.savefig(save_path, dpi=120, bbox_inches="tight")
            print(f"[ZoomIn][VIS] saved → {save_path}", flush=True)
        except Exception as _e:
            print(f"[ZoomIn][VIS] save failed: {_e}", flush=True)
        finally:
            plt.close(fig)

def _fsdp2_param_storage(p: torch.Tensor | None):
    """Tensor backing a parameter; FSDP2 often keeps DTensor on ``Parameter.data``."""
    if p is None:
        return None
    if isinstance(p, nn.Parameter):
        return p.data if p.data is not None else p
    return p

def _fsdp2_has_full_tensor(p: torch.Tensor | None) -> bool:
    s = _fsdp2_param_storage(p)
    return s is not None and hasattr(s, "full_tensor")

def _fsdp2_param_full_tensor(
    p: torch.Tensor | None, *, device: torch.device | None = None, dtype: torch.dtype | None = None
):
    """``full_tensor()`` for Shard/Replicate DTensor; no-op plain tensor."""
    if p is None:
        return None
    s = _fsdp2_param_storage(p)
    if s is not None and hasattr(s, "full_tensor"):
        out = s.full_tensor()
        if device is not None or dtype is not None:
            out = out.to(device=device or out.device, dtype=dtype or out.dtype)
        return out
    if isinstance(p, nn.Parameter):
        t = p.data
        if device is not None or dtype is not None:
            t = t.to(device=device or t.device, dtype=dtype or t.dtype)
        return t
    if device is not None or dtype is not None:
        return p.to(device=device or p.device, dtype=dtype or p.dtype)
    return p

class Qwen3VLOnePassZoomin(nn.Module):
    """
    One-pass:
      - hook vision.blocks[vision_extract_layer] to capture pre-merge hidden states
      - group them into (V_post, merge_unit, d_vis) aligned with LLM placeholder tokens
      - use ROI indices (post token index space) to gather groups and inject into LM hidden states
    Assumption (your setting): each sample has exactly ONE image, but image sizes vary across batch.
    """
    def __init__(
        self,
        base_model: nn.Module,
        processor,
        tokenizer,
        roi_layers: List[int],
        inject_layers: List[int],
        vision_extract_layer: int = -1,
        gate_mode: str = "hard",
        chunk_k: int = 256,
        hard_q_thr: float = 0.90,
        hard_min_area: int = 3,
        hard_alpha: float = 0.7,
        hard_smooth_k: int = 1,
        hard_top_k: int = 1,
        hard_pad: int = 0,
        hard_pad_ratio: float = 0.30,
        hard_square: bool = False,
        adapter_dropout: float = 0.0,
        adapter_type: str = "pooled",
        adapter_ffn_mult: int = 4,
        crossattn_d_head: int = 256,
        adapter_use_hs_roi: bool = True,
    ):
        super().__init__()
        self.model = base_model
        self.processor = processor
        self.tokenizer = tokenizer
        self._debug_inject_stats = os.environ.get("ZOOMIN_DEBUG_INJECT_STATS", "0") == "1"
        self._bypass_inject = os.environ.get("ZOOMIN_BYPASS_INJECT", "0") == "1"
        self._forward_active = False

        self._zoomin_cache = ZoominCache()
        self.model._zoomin_cache = self._zoomin_cache

        cfg = getattr(self.model, "config", None)
        if cfg is None:
            raise RuntimeError("base_model.config not found")

        vision_cfg = getattr(cfg, "vision_config", None)
        text_cfg = getattr(cfg, "text_config", None)
        if vision_cfg is None or text_cfg is None:
            raise RuntimeError("vision_config or text_config not found")

        self.spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 1))
        self.merge_unit = self.spatial_merge_size * self.spatial_merge_size

        d_vis = int(getattr(vision_cfg, "hidden_size", 1024))
        d_lm = int(getattr(text_cfg, "hidden_size", 4096))

        _valid_adapter_types = {
            "pooled", "crossattn", "prior_corrected",
            "dual_slot", "iterative_dual_slot",
        }
        if adapter_type not in _valid_adapter_types:
            raise ValueError(f"adapter_type must be one of {_valid_adapter_types}, got {adapter_type!r}")
        self._adapter_type = adapter_type

        self._inject_layers = [int(x) for x in inject_layers]
        self._adapters = nn.ModuleDict()
        _ITERATIVE_KEY = "_iterative_shared"

        for li in self._inject_layers:
            if adapter_type == "crossattn":
                self._adapters[str(li)] = ROITokenCrossAttnAdapter(
                    d_vis=d_vis, d_lm=d_lm,
                    d_head=int(crossattn_d_head),
                    dropout=float(adapter_dropout),
                )
            elif adapter_type == "prior_corrected":
                self._adapters[str(li)] = PriorCorrectedCrossAttnAdapter(
                    d_vis=d_vis, d_lm=d_lm,
                    d_head=int(crossattn_d_head),
                    dropout=float(adapter_dropout),
                    use_hs_roi=bool(adapter_use_hs_roi),
                )
            elif adapter_type == "dual_slot":
                self._adapters[str(li)] = PriorCorrectedDualSlotROIAdapter(
                    d_vis=d_vis, d_lm=d_lm,
                    d_head=int(crossattn_d_head),
                    dropout=float(adapter_dropout),
                    use_hs_roi=bool(adapter_use_hs_roi),
                )
            elif adapter_type == "iterative_dual_slot":
                if _ITERATIVE_KEY not in self._adapters:
                    self._adapters[_ITERATIVE_KEY] = IterativeDualSlotROIAdapter(
                        d_vis=d_vis, d_lm=d_lm,
                        d_head=int(crossattn_d_head),
                        dropout=float(adapter_dropout),
                        use_hs_roi=bool(adapter_use_hs_roi),
                    )
            else:
                self._adapters[str(li)] = PreMergeROIAdapter(
                    d_vis=d_vis, d_lm=d_lm,
                    dropout=float(adapter_dropout),
                    ffn_mult=int(adapter_ffn_mult),
                )

        self._slot_states: List[Optional[DualSlotState]] = []
        self._iterative_dual_slot_gc_warned = False
        self._adapter_type_str = adapter_type
        self._init_adapters_like_hf()

        install_zoomin_prefill_roi(
            model=self.model,
            target_layers=[int(x) for x in roi_layers],
            gate_mode=str(gate_mode),
            chunk_k=int(chunk_k),
            hard_q_thr=float(hard_q_thr),
            hard_min_area=int(hard_min_area),
            hard_alpha=float(hard_alpha),
            hard_smooth_k=int(hard_smooth_k),
            hard_top_k=int(hard_top_k),
            hard_pad=int(hard_pad),
            hard_pad_ratio=float(hard_pad_ratio),
            hard_square=bool(hard_square),
        )

        self.vision_extract_layer = int(vision_extract_layer)

        self._register_vision_premerge_hook()
        self._register_lm_kv_inject_hook()

    @staticmethod
    def _get_dist_rank() -> int:
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                return torch.distributed.get_rank()
        except Exception:
            pass
        try:
            return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        except Exception:
            return 0

    @classmethod
    def _rank_zero_print(cls, msg: str) -> None:
        if cls._get_dist_rank() == 0:
            print(msg, flush=True)

    def _init_adapters_like_hf(self) -> None:
        init_fn = None
        if hasattr(self.model, "_init_weights"):
            init_fn = self.model._init_weights
        elif hasattr(self.model, "model") and hasattr(self.model.model, "_init_weights"):
            init_fn = self.model.model._init_weights
        if init_fn is None:
            return
        for adapter in self._adapters.values():
            adapter.apply(init_fn)
            if hasattr(adapter, "reset_special_inits"):
                adapter.reset_special_inits()

    def _get_visual(self) -> nn.Module:
        if hasattr(self.model, "model") and hasattr(self.model.model, "visual"):
            return self.model.model.visual
        if hasattr(self.model, "visual"):
            return self.model.visual
        raise RuntimeError("visual module not found")

    def _get_lm_layers(self) -> nn.ModuleList:
        if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            return self.model.model.language_model.layers
        if hasattr(self.model, "language_model"):
            return self.model.language_model.layers
        raise RuntimeError("language_model.layers not found")

    def _register_vision_premerge_hook(self):
        visual = self._get_visual()
        blocks = getattr(visual, "blocks", None)
        if blocks is None:
            raise RuntimeError("visual.blocks not found")

        depth = len(blocks)
        li = self.vision_extract_layer
        if li < 0:
            li = depth + li
        li = max(0, min(li, depth - 1))
        self.vision_extract_layer = li

        m = self.spatial_merge_size
        merge_unit = self.merge_unit

        def _normalize_output_to_per_image_list(output: torch.Tensor, grid_thw: torch.Tensor):
            """
            split the output per image;
            the vision-block output is either 1) packed (sum_tokens, d_vis), all images concatenated, or 2) padded per image (num_images_total, Lmax, d_vis)
            Convert various possible shapes to a list of per-image tensors [Ti*Hi*Wi, C].
            Supported:
              - output: (sum_tokens, C)
              - output: (B, Lmax, C)  -> use exact per-image len from grid_thw.prod
            """
            if output.ndim == 2:
                per_split_sizes = grid_thw.prod(dim=1).tolist()
                return list(torch.split(output, per_split_sizes, dim=0))
            elif output.ndim == 3:
                num_images_total = grid_thw.size(0)
                if output.size(0) != num_images_total:
                    raise ValueError(f"Vision block output has shape {tuple(output.shape)} but grid_thw has {num_images_total} images.")
                per_image = []
                lens = grid_thw.prod(dim=1).tolist()
                for i, ln in enumerate(lens):
                    per_image.append(output[i, :ln, :].contiguous())
                return per_image
            else:
                raise ValueError(f"Unsupported vision block output dim: {output.ndim}")

        def _vision_hook(module, inputs, output):
            """
            output: pre-merge hidden states from the selected vision block
                    shape: (seq_len_total, d_vis)
                each decoder layer's hidden states are post-merge
            We need to build per-sample grouped tokens aligned to post-merge token positions:
              groups: (B, Vmax, merge_unit, d_vis)
            """
            zc = self._zoomin_cache

            grid_thw = getattr(zc, "_tmp_image_grid_thw", None)
            image_nums = getattr(zc, "_tmp_image_nums", None)
            if grid_thw is None or image_nums is None:
                return output

            if isinstance(output, (tuple, list)):
                out = output[0]
            else:
                out = output

            if (out is None or (not torch.is_tensor(out))) or out.ndim not in (2, 3):
                return output

            per_image_pre = _normalize_output_to_per_image_list(out, grid_thw)

            per_image_groups = []
            for img_i, (pre_tok, thw) in enumerate(zip(per_image_pre, grid_thw.tolist())):
                t, h, w = int(thw[0]), int(thw[1]), int(thw[2])

                if h % m != 0 or w % m != 0:
                    raise ValueError(
                        f"grid_thw[{img_i}] (t={t},h={h},w={w}) not divisible by spatial_merge_size={m}. "
                        "This will break pre/post alignment."
                    )

                pre_len = t * h * w
                if pre_tok.size(0) != pre_len:
                    raise ValueError(
                        f"Pre token length mismatch for image {img_i}: expected {pre_len}, got {pre_tok.size(0)}"
                    )

                post_len = (t * (h // m) * (w // m))
                if pre_len != post_len * merge_unit:
                    raise ValueError(
                        f"Alignment invariant broken: pre_len={pre_len}, post_len*merge_unit={post_len*merge_unit}"
                    )
                groups = pre_tok.view(post_len, merge_unit, pre_tok.size(-1))
                per_image_groups.append(groups)

            B = int(image_nums.numel())
            grouped_per_sample = []
            idx = 0
            for b in range(B):
                n_img = int(image_nums[b].item())
                if n_img <= 0:
                    grouped_per_sample.append(out.new_zeros((0, merge_unit, out.size(-1))))
                    continue

                imgs = per_image_groups[idx:idx+n_img]
                idx += n_img
                grouped_per_sample.append(torch.cat(imgs, dim=0))

            lens = [int(x.size(0)) for x in grouped_per_sample]
            Vmax = max(lens) if lens else 0
            if Vmax == 0:
                zc.pre_groups = out.new_zeros((B, 0, merge_unit, out.size(-1)))
                zc.pre_lens = lens
                return output

            pre_groups = out.new_zeros((B, Vmax, merge_unit, out.size(-1)))
            for b in range(B):
                g = grouped_per_sample[b]
                if g.numel() == 0:
                    continue
                pre_groups[b, :g.size(0)] = g

            zc.pre_groups = pre_groups
            zc.pre_lens = lens

            if not getattr(self, "_vision_hook_diag_done", False):
                self._vision_hook_diag_done = True
                _r = Qwen3VLOnePassZoomin._get_dist_rank()
                if _r == 0 and not _zoomonce_quiet():
                    print(
                        f"[ZoomOnce][DIAG] _vision_hook: pre_groups populated "
                        f"shape={tuple(pre_groups.shape)}, lens={lens}, Vmax={Vmax}, "
                        f"pre_groups_norm={float(pre_groups.norm()):.4f}",
                        flush=True,
                    )

            return output

        blocks[self.vision_extract_layer].register_forward_hook(_vision_hook)

    def _register_lm_kv_inject_hook(self):
        layers = self._get_lm_layers()

        def _compute_kv_overrides(hs: torch.Tensor, layer_idx: int):
            """
            Return dict {b: (roi_lm, mixed)} where mixed has shape (n, D) and is
            the enriched hidden-state to be projected through W_K / W_V.
            Returns empty dict when injection should be skipped.
            """
            zc = self._zoomin_cache
            if getattr(zc, "batch_info", None) is None:
                return {}
            pre_groups = getattr(zc, "pre_groups", None)
            pre_lens   = getattr(zc, "pre_lens",   None)
            if pre_groups is None or pre_lens is None:
                return {}
            if hs.dim() != 3:
                return {}

            B, S, D = hs.shape
            if len(zc.roi_lm_idx) != B or len(zc.roi_patch_idx) != B:
                return {}

            _adapter_key = str(layer_idx)
            if _adapter_key in self._adapters:
                adapter = self._adapters[_adapter_key]
            elif "_iterative_shared" in self._adapters and layer_idx in self._inject_layers:
                adapter = self._adapters["_iterative_shared"]
            else:
                adapter = None
            if adapter is None:
                return {}

            adapter_params = list(adapter.parameters())
            if adapter_params:
                _p0 = adapter_params[0]
                _is_dtensor = _fsdp2_has_full_tensor(_p0)
                if _is_dtensor:
                    _target_device = hs.device
                    _target_dtype  = hs.dtype

                    @contextlib.contextmanager
                    def _plain_adapter_ctx():
                        _saved = {}
                        for _n, _p in list(adapter.named_parameters()):
                            if not _fsdp2_has_full_tensor(_p):
                                continue
                            _parts = _n.rsplit(".", 1)
                            if len(_parts) == 2:
                                _owner = adapter
                                for _seg in _parts[0].split("."):
                                    _owner = getattr(_owner, _seg)
                                _attr = _parts[1]
                            else:
                                _owner, _attr = adapter, _n
                            _saved[(_owner, _attr)] = _p
                            _plain = _fsdp2_param_full_tensor(
                                _p, device=_target_device, dtype=_target_dtype
                            )
                            if isinstance(_p, nn.Parameter):
                                _owner._parameters[_attr] = nn.Parameter(
                                    _plain, requires_grad=_p.requires_grad
                                )
                            else:
                                _owner._parameters[_attr] = _plain
                        try:
                            yield
                        finally:
                            for (_owner, _attr), _orig in _saved.items():
                                _owner._parameters[_attr] = _orig

                    _adapter_ctx = _plain_adapter_ctx()
                elif _p0.device != hs.device:
                    adapter.to(device=hs.device)
                    _adapter_ctx = contextlib.nullcontext()
                else:
                    _adapter_ctx = contextlib.nullcontext()
            else:
                _adapter_ctx = contextlib.nullcontext()

            overrides = {}

            with _adapter_ctx:
                for b in range(B):
                    roi_lm    = zc.roi_lm_idx[b].to(device=hs.device)
                    roi_patch = zc.roi_patch_idx[b].to(device=hs.device)

                    if roi_lm.numel() == 0 or roi_patch.numel() == 0:
                        continue

                    roi_lm = roi_lm[(roi_lm >= 0) & (roi_lm < S)]
                    if roi_lm.numel() == 0:
                        continue

                    Vb = int(pre_lens[b])
                    if roi_patch.device != pre_groups.device:
                        roi_patch = roi_patch.to(device=pre_groups.device)
                    roi_patch = roi_patch[(roi_patch >= 0) & (roi_patch < Vb)]
                    if roi_patch.numel() == 0:
                        continue

                    n = min(int(roi_lm.numel()), int(roi_patch.numel()))
                    if n == 0:
                        continue
                    roi_lm    = roi_lm[:n]
                    roi_patch = roi_patch[:n]

                    groups  = pre_groups[b, roi_patch.to(pre_groups.device)].to(
                        device=hs.device, dtype=hs.dtype
                    )
                    hs_roi  = hs[b, roi_lm]

                    text_sum = None
                    if getattr(adapter, "uses_text_summary", False):
                        bi = zc.batch_info
                        if (
                            bi is not None
                            and hasattr(bi, "user_text_ranges")
                            and b < len(bi.user_text_ranges)
                        ):
                            u0, u1 = int(bi.user_text_ranges[b][0]), int(bi.user_text_ranges[b][1])
                            if 0 <= u0 < u1 <= S:
                                txt_hs   = hs[b, u0:u1].to(device=hs_roi.device, dtype=hs_roi.dtype)
                                text_sum = txt_hs.mean(0, keepdim=True).expand(n, -1)

                    _f32_saved: dict = {}
                    for _mn, _mp in list(adapter.named_parameters()):
                        if (isinstance(_mp, nn.Parameter)
                                and _mp.dtype != torch.float32
                                and not hasattr(_mp, "full_tensor")):
                            _f32_saved[_mn] = _mp.data
                            _mp_parts = _mn.rsplit(".", 1)
                            if len(_mp_parts) == 2:
                                _mp_mod = adapter.get_submodule(_mp_parts[0])
                                _mp_mod._parameters[_mp_parts[1]] = nn.Parameter(
                                    _mp.data.float(), requires_grad=_mp.requires_grad
                                )
                            else:
                                adapter._parameters[_mn] = nn.Parameter(
                                    _mp.data.float(), requires_grad=_mp.requires_grad
                                )

                    _groups_f32   = groups.float()
                    _hs_roi_f32   = hs_roi.float()
                    _text_sum_f32 = text_sum.float() if text_sum is not None else None

                    _autocast_off = torch.amp.autocast(
                        device_type=hs.device.type, enabled=False
                    )

                    _need_sep_aux = getattr(self, '_forward_active', True)

                    with _autocast_off:
                        if isinstance(adapter, IterativeDualSlotROIAdapter):
                            _is_recompute = not getattr(self, '_forward_active', True)
                            if _is_recompute:
                                _saved = getattr(self, '_prev_slot_states', {}).get(
                                    (layer_idx, b), None
                                )
                                if _saved is not None:
                                    prev_state = DualSlotState(
                                        z_slots=_saved.z_slots.detach(),
                                        log_prior=_saved.log_prior.detach(),
                                        step=_saved.step,
                                    )
                                else:
                                    prev_state = None
                            else:
                                prev_state = self._slot_states[b] if b < len(self._slot_states) else None
                                _pss = getattr(self, '_prev_slot_states', None)
                                if _pss is None:
                                    self._prev_slot_states = {}
                                    _pss = self._prev_slot_states
                                _pss[(layer_idx, b)] = prev_state

                            mixed, new_state, _iter_aux = adapter(
                                _groups_f32, _hs_roi_f32, state=prev_state,
                                text_summary=_text_sum_f32, return_aux=True,
                            )

                            if b < len(self._slot_states) and not _is_recompute:
                                self._slot_states[b] = new_state
                            _z_upd = _iter_aux.get("z_updated", None)
                            _s_attn = _iter_aux.get("slot_attn_sep",
                                                    _iter_aux.get("slot_attn", None))
                            if _z_upd is not None:
                                _z_focus = _z_upd[:, 0, :].contiguous()
                                _z_ctx   = _z_upd[:, 1, :].contiguous()
                                if _need_sep_aux:
                                    zc.slot_aux_list.append({
                                        "z_focus":   _z_focus,
                                        "z_ctx":     _z_ctx,
                                        "slot_attn": _s_attn,
                                    })
                        elif isinstance(adapter, PriorCorrectedDualSlotROIAdapter):
                            mixed, _aux = adapter(_groups_f32, _hs_roi_f32,
                                                  text_summary=_text_sum_f32, return_aux=True)
                            if _need_sep_aux:
                                zc.slot_aux_list.append(_aux)
                        elif getattr(adapter, "uses_text_summary", False):
                            mixed = adapter(_groups_f32, _hs_roi_f32, text_summary=_text_sum_f32)
                        else:
                            mixed = adapter(_groups_f32, _hs_roi_f32)

                    for _mn, _orig_data in _f32_saved.items():
                        _mp_parts = _mn.rsplit(".", 1)
                        if len(_mp_parts) == 2:
                            _mp_mod = adapter.get_submodule(_mp_parts[0])
                            _cur = _mp_mod._parameters.get(_mp_parts[1])
                            _mp_mod._parameters[_mp_parts[1]] = nn.Parameter(
                                _orig_data, requires_grad=_cur.requires_grad if _cur is not None else True
                            )
                        else:
                            _cur = adapter._parameters.get(_mn)
                            adapter._parameters[_mn] = nn.Parameter(
                                _orig_data, requires_grad=_cur.requires_grad if _cur is not None else True
                            )

                    overrides[b] = (roi_lm, mixed.to(dtype=hs.dtype))

                    if getattr(self, '_debug_kv_accum', None) is not None:
                        try:
                            from .debug_dump import accumulate_kv_override
                            accumulate_kv_override(self, layer_idx, b, _groups_f32, _hs_roi_f32, mixed, adapter)
                        except Exception:
                            pass

            if not getattr(self, "_inject_diag_done", False):
                self._inject_diag_done = True
                _r = Qwen3VLOnePassZoomin._get_dist_rank()
                if _r == 0 and not _zoomonce_quiet():
                    if overrides:
                        _total_n = sum(rlm.numel() for rlm, _ in overrides.values())
                        _mixed_norms = [f"b{b}={float(m.norm()):.3f}" for b, (_, m) in overrides.items()]
                        print(
                            f"[ZoomOnce][DIAG] inject (layer {layer_idx}): {len(overrides)} samples, "
                            f"{_total_n} tokens injected, mixed_norms=[{', '.join(_mixed_norms)}]",
                            flush=True,
                        )
                    else:
                        print(
                            f"[ZoomOnce][DIAG] inject (layer {layer_idx}): EMPTY overrides! "
                            f"batch_info={'set' if getattr(zc, 'batch_info', None) is not None else 'None'}, "
                            f"pre_groups={'set' if getattr(zc, 'pre_groups', None) is not None else 'None'}, "
                            f"roi_lm_idx_len={len(getattr(zc, 'roi_lm_idx', []))}, "
                            f"B={hs.shape[0]}, S={hs.shape[1]}",
                            flush=True,
                        )

            return overrides

        def _attn_pre_hook_factory(layer_idx):
            """
            Pre-hook on self_attn: compute adapter output and stash it in
            zc._tmp_kv_overrides.  Does NOT modify hidden_states → Q is clean.
            Supports both positional and keyword-arg calling conventions.
            """
            def _attn_pre_hook(module, args, kwargs=None):
                if args and isinstance(args[0], torch.Tensor):
                    hs = args[0]
                elif kwargs and isinstance(kwargs.get("hidden_states"), torch.Tensor):
                    hs = kwargs["hidden_states"]
                else:
                    self._zoomin_cache._tmp_kv_overrides = {}
                    return

                if self._bypass_inject:
                    self._zoomin_cache._tmp_kv_overrides = {}
                    return

                overrides = _compute_kv_overrides(hs, layer_idx)
                self._zoomin_cache._tmp_kv_overrides = overrides

                if (
                    self._debug_inject_stats
                    and overrides
                    and os.environ.get("RANK", "0") == "0"
                    and not _zoomonce_quiet()
                ):
                    total_n = sum(roi_lm.numel() for roi_lm, _ in overrides.values())
                    print(
                        f"[zoomin-kv][layer={layer_idx}] injecting into {total_n} vision tokens "
                        f"for {len(overrides)} batch items",
                        flush=True,
                    )
            return _attn_pre_hook

        def _kv_proj_post_hook_factory(proj_name):
            """
            Post-hook on k_proj or v_proj: re-project enriched hidden states
            through the same weight matrix, overwrite output at roi positions.

            F.linear is used instead of module(enriched) to avoid hook recursion.

            Note: k_norm is applied AFTER this hook (inside the attention forward),
            so the enriched K will still be normalised. ✅
            """
            def _kv_proj_hook(module, input, output):
                zc = self._zoomin_cache
                overrides = getattr(zc, "_tmp_kv_overrides", None)
                if not overrides:
                    return output

                output = output.clone()

                for b, (roi_lm, enriched) in overrides.items():
                    if b >= output.shape[0] or roi_lm.numel() == 0:
                        continue

                    _w = module.weight.full_tensor() if hasattr(module.weight, "full_tensor") else module.weight
                    _b = (module.bias.full_tensor() if hasattr(module.bias, "full_tensor") else module.bias) if module.bias is not None else None
                    proj_out = F.linear(
                        enriched.to(dtype=_w.dtype),
                        _w,
                        _b,
                    )
                    orig_proj_at_roi = None
                    if self._debug_inject_stats and os.environ.get("RANK", "0") == "0":
                        orig_proj_at_roi = output[b, roi_lm].detach().clone()

                    output[b, roi_lm] = proj_out.to(dtype=output.dtype)

                    if orig_proj_at_roi is not None and not _zoomonce_quiet():
                        delta = (
                            proj_out.to(dtype=orig_proj_at_roi.dtype) - orig_proj_at_roi
                        ).norm(p=2).item()
                        print(
                            f"[zoomin-kv][{proj_name}][b={b}] "
                            f"applied {roi_lm.numel()} overrides, ‖ΔK/V‖₂={delta:.4f}",
                            flush=True,
                        )
                return output
            return _kv_proj_hook

        for li in self._inject_layers:
            if li < 0 or li >= len(layers):
                continue
            attn = layers[li].self_attn

            attn.register_forward_pre_hook(
                _attn_pre_hook_factory(li), with_kwargs=True
            )
            attn.k_proj.register_forward_hook(_kv_proj_post_hook_factory("k_proj"))
            attn.v_proj.register_forward_hook(_kv_proj_post_hook_factory("v_proj"))

    def forward(self, **inputs):
        """
        Prepare batch_info (including mh/mw/mt) + init roi containers for gate.
        IMPORTANT: no extra vision forward — hook runs during normal model forward.
        """
        zc = self._zoomin_cache
        user_text_override = inputs.pop("zoomin_user_text_range", None)

        input_ids = inputs.get("input_ids", None)
        attention_mask = inputs.get("attention_mask", None)
        image_grid_thw = inputs.get("image_grid_thw", None)
        pixel_values = inputs.get("pixel_values", None)

        B = int(input_ids.size(0)) if (torch.is_tensor(input_ids) and input_ids is not None) else 0
        _past_kv = inputs.get("past_key_values", None)

        def _pkv_is_populated(pkv) -> bool:
            """True iff past_key_values contains actual stored keys (not just an empty cache)."""
            if pkv is None:
                return False
            if isinstance(pkv, (tuple, list)):
                return len(pkv) > 0 and pkv[0] is not None
            if hasattr(pkv, "get_seq_length"):
                try:
                    return int(pkv.get_seq_length()) > 0
                except Exception:
                    pass
            if hasattr(pkv, "key_cache"):
                return len(getattr(pkv, "key_cache", [])) > 0
            # Unknown cache type: treat as populated to be safe (preserves old behaviour
            return True

        _is_decode_step = (
            _pkv_is_populated(_past_kv)
            or (torch.is_tensor(input_ids) and input_ids.size(1) == 1)
        )
        is_prefill_with_image = (
            input_ids is not None
            and image_grid_thw is not None
            and pixel_values is not None
            and torch.is_tensor(input_ids)
            and torch.is_tensor(image_grid_thw)
            and torch.is_tensor(pixel_values)
            and B > 0
            and not _is_decode_step
        )

        if is_prefill_with_image and int(image_grid_thw.size(0)) != B:
            is_prefill_with_image = False

        if is_prefill_with_image:
            dev = input_ids.device

            zc.roi_lm_idx = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(B)]
            zc.roi_patch_idx = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(B)]
            zc.debug = [{} for _ in range(B)]

            zc.heat_vis_grad = [None] * B
            self._slot_states = [None] * B
            self._forward_active = True
            zc.slot_aux_list = []
            self._prev_slot_states = {}

            bi = get_token_positions_batch(inputs, self.processor)

            if torch.is_tensor(user_text_override) and user_text_override.ndim == 2 and int(user_text_override.size(0)) == B:
                for b in range(B):
                    u0 = int(user_text_override[b, 0].item())
                    u1 = int(user_text_override[b, 1].item())
                    if u0 >= 0 and u1 >= u0:
                        bi.user_text_ranges[b] = (u0, u1)

                        if os.environ.get("ZOOMIN_DEBUG_PRINT_INSTR", "0") == "1":
                            try:
                                real_len = int(attention_mask[b].sum().item()) if torch.is_tensor(attention_mask) else int(input_ids.size(1))
                                uu0 = max(0, min(u0, real_len - 1))
                                uu1 = max(0, min(u1, real_len - 1))
                                if uu1 >= uu0:
                                    ids_span = input_ids[b, uu0:uu1 + 1].detach().cpu().tolist()
                                    txt = self.tokenizer.decode(ids_span, skip_special_tokens=False)
                                    print(f"[zoomin][b={b}] user_instruction_span=({uu0},{uu1}) decoded={txt!r}")
                            except Exception as e:
                                print(f"[zoomin][b={b}] Failed to decode instruction span: {e}")

            m = int(self.spatial_merge_size)

            if image_grid_thw.ndim != 2 or image_grid_thw.size(-1) != 3:
                raise ValueError(f"image_grid_thw must be (B,3), got {tuple(image_grid_thw.shape)}")

            if int(image_grid_thw.size(0)) != B:
                raise ValueError(
                    f"Expected image_grid_thw.shape[0]==B (one image per sample). "
                    f"Got {image_grid_thw.size(0)} vs B={B}."
                )

            mh, mw, mt = [], [], []
            for b in range(B):
                t, h, w = map(int, image_grid_thw[b].tolist())
                if h % m != 0 or w % m != 0:
                    raise ValueError(
                        f"Sample {b}: grid_thw(t={t},h={h},w={w}) not divisible by spatial_merge_size={m}."
                    )
                mt.append(t)
                mh.append(h // m)
                mw.append(w // m)

            bi.mh = mh
            bi.mw = mw

            try:
                bi.mt = mt
            except Exception:
                pass

            zc.batch_info = bi
            for b in range(B):
                v0, v1 = bi.user_img_ranges[b]
                n_vis = int(v1 - v0 + 1)
                expected = int(mt[b] * mh[b] * mw[b])

                if n_vis < expected:
                    raise AssertionError(
                        f"VIS TOKEN TOO SHORT: b={b}, n_vis={n_vis}, expected={expected}, "
                        f"(v0,v1)={(int(v0),int(v1))}, thw={image_grid_thw[b].tolist()}, m={m}"
                    )

                if len(zc.debug) == B:
                    zc.debug[b].update(dict(
                        v0=int(v0), v1=int(v1),
                        n_vis=int(n_vis),
                        expected=int(expected),
                        extra=int(n_vis - expected),
                        mt=int(mt[b]), mh=int(mh[b]), mw=int(mw[b]),
                    ))

            zc._tmp_image_grid_thw = image_grid_thw
            zc._tmp_image_nums = torch.ones((B,), device=dev, dtype=torch.long)

        else:
            zc.batch_info = None
            zc._tmp_image_grid_thw = None
            zc._tmp_image_nums = None
            self._slot_states = []

        if is_prefill_with_image:
            assert zc.batch_info is not None and len(zc.roi_lm_idx) == B, \
                f"Invalid zoomin cache state: batch_info={zc.batch_info is not None}, roi_len={len(zc.roi_lm_idx)}, B={B}"

        if not getattr(self, "_forward_diag_done", False):
            self._forward_diag_done = True
            has_mm = pixel_values is not None and image_grid_thw is not None
            pkv_populated = _pkv_is_populated(_past_kv)
            if not _zoomonce_quiet():
                self._rank_zero_print(
                    "[ZoomOnce] forward() entered: "
                    f"B={B}, has_mm={bool(has_mm)}, prefill={bool(is_prefill_with_image)}, "
                    f"pkv_type={type(_past_kv).__name__}, pkv_populated={pkv_populated}"
                )

        out = self.model(**inputs)

        self._forward_active = False

        if is_prefill_with_image:
            self._last_prefill_roi_lm_idx = list(zc.roi_lm_idx)
            self._last_prefill_debug = list(zc.debug)
            self._last_prefill_roi_patch_idx = list(getattr(zc, "roi_patch_idx", []))

            _dump_file = os.environ.get("ZOOMIN_ROI_DUMP_FILE", "").strip()
            if _dump_file:
                try:
                    import os as _os2
                    _dump_dict: dict = {}
                    if _os2.path.exists(_dump_file):
                        try:
                            _dump_dict = torch.load(_dump_file, map_location="cpu", weights_only=False)
                            if not isinstance(_dump_dict, dict):
                                _dump_dict = {}
                        except Exception:
                            _dump_dict = {}
                    _patch_snap = self._last_prefill_roi_patch_idx
                    _keys_snap  = getattr(zc, "sample_keys", [])
                    _n_dump = getattr(self, "_roi_dump_counter", 0)
                    for _bi, _pt in enumerate(_patch_snap):
                        if _bi < len(_keys_snap) and _keys_snap[_bi]:
                            _k = str(_keys_snap[_bi])
                        else:
                            _k = f"sample_{_n_dump + _bi}"
                        _dump_dict[_k] = _pt.cpu().tolist() if isinstance(_pt, torch.Tensor) else []
                    self._roi_dump_counter = _n_dump + len(_patch_snap)
                    _tmp = _dump_file + ".tmp"
                    torch.save(_dump_dict, _tmp)
                    _os2.replace(_tmp, _dump_file)
                    print(f"[ZoomIn-ROI-Dump] Saved {len(_patch_snap)} entries to {_dump_file} (total={len(_dump_dict)})", flush=True)
                except Exception as _de:
                    print(f"[ZoomIn-ROI-Dump] Failed: {_de}", flush=True)

        if is_prefill_with_image and not getattr(self, "_forward_post_diag_done", False):
            self._forward_post_diag_done = True
            _r = Qwen3VLOnePassZoomin._get_dist_rank()
            if _r == 0 and not _zoomonce_quiet():
                _pre_g = getattr(zc, "pre_groups", None)
                _roi = zc.roi_lm_idx
                _roi_n = sum(r.numel() for r in _roi) if _roi else 0
                _logits_shape = tuple(out.logits.shape) if hasattr(out, 'logits') else 'N/A'
                print(
                    f"[ZoomOnce][DIAG] forward() post-model: "
                    f"pre_groups_shape={tuple(_pre_g.shape) if _pre_g is not None else None}, "
                    f"roi_lm_idx_total_tokens={_roi_n}, "
                    f"slot_aux_list_len={len(zc.slot_aux_list)}, "
                    f"out_logits_shape={_logits_shape}",
                    flush=True,
                )
        zc._tmp_image_grid_thw = None
        zc._tmp_image_nums = None
        return out

    def _reset_zoomin_cache(self) -> None:
        """Clear zoomin cache to avoid stale state between calls."""
        zc = self._zoomin_cache
        zc.batch_info = None
        zc.roi_lm_idx = []
        zc.roi_patch_idx = []
        zc.debug = []
        zc._tmp_image_grid_thw = None
        zc._tmp_image_nums = None
        zc.pre_groups = None
        zc.pre_lens = None
        zc.heat_vis_grad = []
        zc.sample_keys = []
        self._slot_states = []
        zc.slot_aux_list = []
        self._prev_slot_states = {}
        self._forward_active = False
        self._last_prefill_debug = []
        self._last_prefill_roi_lm_idx = []
        self._last_prefill_roi_patch_idx = []
        self._inject_diag_done = False
        self._forward_diag_done = False
        self._forward_post_diag_done = False
        if hasattr(self, "model") and hasattr(self.model, "_roi_gate_diag_done"):
            self.model._roi_gate_diag_done = False

    def _prepare_zoomin_batch_info(self, **inputs):
        """
        Set up ZoominCache.batch_info (image geometry, token ranges) WITHOUT
        running a full model forward.  This is the lightweight pre-step that the
        monkey-patched ROI attention needs before the actual forward/generate.

        Called by generate() so we avoid the previously wasteful "throw-away
        forward + real forward" double-prefill pattern.
        """
        zc = self._zoomin_cache
        user_text_override = inputs.get("zoomin_user_text_range", None)

        input_ids      = inputs.get("input_ids", None)
        attention_mask = inputs.get("attention_mask", None)
        image_grid_thw = inputs.get("image_grid_thw", None)
        pixel_values   = inputs.get("pixel_values", None)

        B = int(input_ids.size(0)) if (torch.is_tensor(input_ids) and input_ids is not None) else 0

        is_prefill_with_image = (
            input_ids is not None
            and image_grid_thw is not None
            and pixel_values is not None
            and torch.is_tensor(input_ids)
            and torch.is_tensor(image_grid_thw)
            and torch.is_tensor(pixel_values)
            and B > 0
        )

        if not is_prefill_with_image:
            return

        dev = input_ids.device

        zc.roi_lm_idx   = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(B)]
        zc.roi_patch_idx = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(B)]
        zc.debug         = [{} for _ in range(B)]
        zc.heat_vis_grad = [None] * B
        self._slot_states = [None] * B

        bi = get_token_positions_batch(inputs, self.processor)

        if torch.is_tensor(user_text_override) and user_text_override.ndim == 2 and int(user_text_override.size(0)) == B:
            for b in range(B):
                u0 = int(user_text_override[b, 0].item())
                u1 = int(user_text_override[b, 1].item())
                if u0 >= 0 and u1 >= u0:
                    bi.user_text_ranges[b] = (u0, u1)

        m = int(self.spatial_merge_size)
        if image_grid_thw.ndim != 2 or image_grid_thw.size(-1) != 3:
            raise ValueError(f"image_grid_thw must be (B,3), got {tuple(image_grid_thw.shape)}")
        if int(image_grid_thw.size(0)) != B:
            raise ValueError(
                f"Expected image_grid_thw.shape[0]==B (one image per sample). "
                f"Got {image_grid_thw.size(0)} vs B={B}."
            )

        mh, mw, mt = [], [], []
        for b in range(B):
            t, h, w = map(int, image_grid_thw[b].tolist())
            if h % m != 0 or w % m != 0:
                raise ValueError(
                    f"Sample {b}: grid_thw(t={t},h={h},w={w}) not divisible by"
                    f" spatial_merge_size={m}."
                )
            mt.append(t); mh.append(h // m); mw.append(w // m)

        bi.mh = mh; bi.mw = mw
        try:
            bi.mt = mt
        except Exception:
            pass

        zc.batch_info           = bi
        zc._tmp_image_grid_thw  = image_grid_thw
        zc._tmp_image_nums      = torch.ones((B,), device=dev, dtype=torch.long)

    _plain_adapter_diag_done = False

    @contextlib.contextmanager
    def _plain_adapter_params(self):
        """Materialize FSDP2 DTensor adapter params as plain float32 tensors.

        Single-GPU runs keep adapter params as plain tensors; this context only
        promotes their dtype.  In multi-GPU FSDP2 rollout/generate, adapter hooks
        may otherwise observe shard DTensors and inject with incomplete weights,
        which collapses rollout accuracy.

        Float32 promotion rationale
        ---------------------------
        After commit c3309a0, adapter params are stored as bf16 in FSDP2
        (model_dtype=bf16).  The visual-prior log_softmax, gate sigmoid, and
        cross-attn bmm inside the adapter forward are precision-sensitive.
        Running them in float32 matches the eval/diagnose setting where the
        adapter checkpoint is loaded as float32 (torch.load with map_location="cpu"
        preserves the saved dtype, typically float32 from training).
        The adapter output is cast back to hs.dtype (bf16) at the injection site
        so the main model is unaffected.
        """
        saved: dict = {}
        n_materialized = 0
        n_cast_f32 = 0
        n_plain = 0
        for adapter in self._adapters.values():
            for mod in adapter.modules():
                for pname, param in list(mod._parameters.items()):
                    if param is None:
                        continue
                    if _fsdp2_has_full_tensor(param):
                        saved[(id(mod), pname, mod)] = param
                        plain = _fsdp2_param_full_tensor(param).float()
                        if isinstance(param, nn.Parameter):
                            mod._parameters[pname] = nn.Parameter(
                                plain, requires_grad=param.requires_grad
                            )
                        else:
                            mod._parameters[pname] = plain
                        n_materialized += 1
                    elif param.dtype != torch.float32:
                        saved[(id(mod), pname, mod)] = param
                        plain_f32 = param.data.float()
                        if isinstance(param, nn.Parameter):
                            mod._parameters[pname] = nn.Parameter(
                                plain_f32, requires_grad=param.requires_grad
                            )
                        else:
                            mod._parameters[pname] = plain_f32
                        n_cast_f32 += 1
                    else:
                        n_plain += 1

        if not Qwen3VLOnePassZoomin._plain_adapter_diag_done:
            Qwen3VLOnePassZoomin._plain_adapter_diag_done = True
            if not _zoomonce_quiet():
                self._rank_zero_print(
                    f"[ZoomOnce] _plain_adapter_params: materialized {n_materialized} DTensor→f32, "
                    f"cast_to_f32={n_cast_f32}, already_f32={n_plain} "
                    f"(n_adapters={len(self._adapters)})"
                )
                if n_materialized == 0 and (n_cast_f32 > 0 or n_plain > 0):
                    sample_param = next(
                        (
                            p
                            for adapter in self._adapters.values()
                            for p in adapter.parameters()
                            if p is not None
                        ),
                        None,
                    )
                    if sample_param is not None:
                        import torch.distributed as _dist
                        _is_fsdp2_root = hasattr(self, "_is_root") or (
                            hasattr(self.__class__, "__mro__")
                            and any("FSDPModule" in c.__name__ for c in self.__class__.__mro__)
                        )
                        _multi_gpu = _dist.is_available() and _dist.is_initialized() and _dist.get_world_size() > 1
                        if not (_is_fsdp2_root and _multi_gpu):
                            self._rank_zero_print(
                                "[ZoomOnce] WARNING: no FSDP2 DTensor found on adapter params "
                                "(checked Parameter.data); using local tensors as-is. "
                                f"type={type(sample_param).__name__}, "
                                f"shape={tuple(sample_param.shape)}, device={sample_param.device}"
                            )
                        else:
                            self._rank_zero_print(
                                "[ZoomOnce] _plain_adapter_params: adapter params are plain tensors — "
                                "FSDP2 root already all-gathered them before forward(); "
                                f"cast_to_f32={n_cast_f32} (correct, promoted for precision)."
                            )
        try:
            yield
        finally:
            for (_, pname, mod), orig in saved.items():
                mod._parameters[pname] = orig

    def generate(self, **inputs):
        """
        ZoomIn-aware generation with FSDP2 root-module routing.

        Previously this ran a throw-away full forward (to populate ZoominCache)
        then called self.model.generate() — effectively doing two full prefills.

        Now we only set up batch_info (cheap: just token-range parsing + geometry),
        then let self.model.generate() do the single real prefill.  The
        monkey-patched ROI attention will fire during that prefill and populate
        roi_lm_idx / roi_patch_idx, which the inject_layers pre-forward hooks
        use to apply adapter injection — exactly as during training.

        FSDP2 FIX
        ----------
        self (Qwen3VLOnePassZoomin) is the FSDP2 root module.
        self.model.generate() internally calls self.model(input_ids, ...) for
        every prefill / decode step.  That call bypasses the FSDP2 root
        pre-forward hook on self, so the first inner FSDP module (layers.0)
        tries to claim the "root" role, setting _is_root=True on itself.
        When compute_log_prob later calls self(...)  (the real root), it finds
        layers.0 already lazily-initialised as a root → RuntimeError.

        Fix: install a trampoline on self.model.forward that routes every
        generate()-internal model call back through self.__call__() (the FSDP2
        root), thus ensuring the root pre-forward hook fires for each step.
        The trampoline temporarily restores the original forward before calling
        self() to avoid infinite recursion:
          trampoline → restore_orig → self() → self.forward() → self.model() → orig_forward ✓
        """
        if not hasattr(self, "_gen_call_cnt"):
            self._gen_call_cnt = 0
        self._gen_call_cnt += 1
        if os.environ.get("ZOOMIN_DEBUG_DUMP_DIR"):
            self._debug_kv_accum = {}
            self._debug_sample_keys = list(getattr(self._zoomin_cache, "sample_keys", []))
        else:
            self._debug_kv_accum = None
        _gcnt = self._gen_call_cnt
        _r = Qwen3VLOnePassZoomin._get_dist_rank()
        if _r == 0 and not _zoomonce_quiet():
            _ids = inputs.get("input_ids", None)
            _pv  = inputs.get("pixel_values", None)
            _thw = inputs.get("image_grid_thw", None)
            _bsz    = int(_ids.size(0)) if torch.is_tensor(_ids) else -1
            _seqlen = int(_ids.size(1)) if torch.is_tensor(_ids) and _ids.ndim >= 2 else -1
            print(
                f"[ZoomOnce][GEN#{_gcnt}] START: B={_bsz}, seq_len={_seqlen}, "
                f"has_pixel_values={torch.is_tensor(_pv)}, "
                f"has_image_grid_thw={torch.is_tensor(_thw)}",
                flush=True,
            )

        self._reset_zoomin_cache()
        self._prepare_zoomin_batch_info(**inputs)

        _orig_forward = self.model.forward
        _wrapper_self = self
        _tramp_prefill_cnt = [0]

        def _fsdp_root_trampoline(**kwargs):
            _wrapper_self.model.forward = _orig_forward
            try:
                _t_ids = kwargs.get("input_ids", None)
                _t_pv  = kwargs.get("pixel_values", None)
                _is_pf = (
                    torch.is_tensor(_t_ids)
                    and _t_ids.dim() >= 2
                    and int(_t_ids.size(1)) > 1
                )
                if _is_pf:
                    _tramp_prefill_cnt[0] += 1
                    if _r == 0 and not _zoomonce_quiet():
                        print(
                            f"[ZoomOnce][GEN#{_gcnt}][TRAMP] prefill #{_tramp_prefill_cnt[0]}: "
                            f"input_ids={tuple(_t_ids.shape)}, "
                            f"has_pixel_values={torch.is_tensor(_t_pv)}",
                            flush=True,
                        )
                return _wrapper_self(**kwargs)
            finally:
                _wrapper_self.model.forward = _fsdp_root_trampoline

        self.model.forward = _fsdp_root_trampoline
        try:
            _gen_result = self.model.generate(**inputs)

            if _r == 0 and not _zoomonce_quiet():
                _seqs = _gen_result.sequences if hasattr(_gen_result, "sequences") else _gen_result
                _seq_shape = tuple(_seqs.shape) if torch.is_tensor(_seqs) else "N/A"
                _snap_roi = getattr(self, "_last_prefill_roi_lm_idx", [])
                _roi_lens = [r.numel() for r in _snap_roi] if _snap_roi else []
                print(
                    f"[ZoomOnce][GEN#{_gcnt}] DONE: seq_shape={_seq_shape}, "
                    f"snapshot_roi_lens={_roi_lens}, "
                    f"trampoline_prefill_calls={_tramp_prefill_cnt[0]}",
                    flush=True,
                )

            if os.environ.get("ZOOMIN_DEBUG_DUMP_DIR"):
                try:
                    from .debug_dump import dump_generate_result
                    dump_generate_result(self, inputs, _gen_result)
                except Exception as _dde:
                    if _r == 0:
                        print(f'[DEBUG-DUMP] error: {_dde}', flush=True)

            return _gen_result
        finally:
            self.model.forward = _orig_forward

    @property
    def config(self):
        """Delegate to base model config (required by verl/HF internals)."""
        return self.model.config

    @config.setter
    def config(self, value):
        self.model.config = value

    def can_generate(self) -> bool:
        """verl checkpoint manager calls this to decide whether to save generation_config."""
        return self.model.can_generate()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing, always using use_reentrant=True.

        ZoomOnce forward hooks are stateful: the _forward_active guard and
        slot_aux_list differ between the original forward and the checkpoint
        recomputation pass.  PyTorch's use_reentrant=False mode performs a
        strict tensor-count consistency check (saved tensors in forward must
        equal saved tensors in recomputation); that check fires a
        CheckpointError when ZoomOnce hooks run because the two counts diverge.

        use_reentrant=True uses the older, non-strict recomputation mechanism
        that works correctly with stateful hooks.
        """
        kwargs = dict(gradient_checkpointing_kwargs or {})
        if kwargs.get("use_reentrant", None) is False:
            kwargs["use_reentrant"] = True
        elif "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = True
        self.model.gradient_checkpointing_enable(kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    @property
    def generation_config(self):
        return getattr(self.model, "generation_config", None)

    @generation_config.setter
    def generation_config(self, value):
        self.model.generation_config = value

    @property
    def _no_split_modules(self):
        """
        verl/FSDP uses this to determine which Transformer-layer class NOT to split across
        FSDP units (i.e., the granularity of sharding).  Without this proxy, FSDP falls back
        to wrapping the whole model as one unit → OOM on 8B+ models.
        Example value on Qwen3-VL: ['Qwen2_5_VLDecoderLayer']
        """
        return getattr(self.model, "_no_split_modules", None)

    def get_output_embeddings(self):
        """Required by verl's can_generate() / GenerationMixin checks."""
        return self.model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None):
        return self.model.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.model.prepare_inputs_for_generation(*args, **kwargs)
