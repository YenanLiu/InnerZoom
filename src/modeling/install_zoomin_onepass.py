from __future__ import annotations
from typing import List, Optional

import os
import torch
import torch.nn.functional as F
from torch import nn

from .zoomin_cache import ZoominCache
from .roi_utils import (
    text_to_vision_heat_from_qk_chunked,
    select_best_component,
    union_topk_bbox_token_indices,
)

_ROI_COVERAGE_STATS: list = []

def dump_roi_coverage_stats(reset: bool = False) -> dict:
    """Print and return aggregate ROI coverage statistics collected so far.

    Args:
        reset: If True, clear the accumulator after printing.

    Returns:
        dict with keys: n, mean_token_ratio, median_token_ratio,
                        p25_token_ratio, p75_token_ratio,
                        min_token_ratio, max_token_ratio,
                        mean_bbox_ratio (same for bbox_ratio).
    """
    import statistics

    stats = _ROI_COVERAGE_STATS
    if not stats:
        print("[ROI-COVERAGE] No samples collected yet.", flush=True)
        return {}

    tr = [s["token_ratio"] for s in stats]
    br = [s["bbox_ratio"] for s in stats]

    def _pct(lst, p):
        sorted_lst = sorted(lst)
        idx = (len(sorted_lst) - 1) * p / 100
        lo, hi = int(idx), min(int(idx) + 1, len(sorted_lst) - 1)
        return sorted_lst[lo] + (sorted_lst[hi] - sorted_lst[lo]) * (idx - lo)

    result = dict(
        n=len(tr),
        mean_token_ratio=statistics.mean(tr),
        median_token_ratio=statistics.median(tr),
        p25_token_ratio=_pct(tr, 25),
        p75_token_ratio=_pct(tr, 75),
        min_token_ratio=min(tr),
        max_token_ratio=max(tr),
        mean_bbox_ratio=statistics.mean(br),
        median_bbox_ratio=statistics.median(br),
        p25_bbox_ratio=_pct(br, 25),
        p75_bbox_ratio=_pct(br, 75),
        min_bbox_ratio=min(br),
        max_bbox_ratio=max(br),
    )
    print(
        f"[ROI-COVERAGE] n={result['n']}\n"
        f"  token_ratio (roi_tokens/n_vis): "
        f"mean={result['mean_token_ratio']:.3f}  median={result['median_token_ratio']:.3f}  "
        f"p25={result['p25_token_ratio']:.3f}  p75={result['p75_token_ratio']:.3f}  "
        f"min={result['min_token_ratio']:.3f}  max={result['max_token_ratio']:.3f}\n"
        f"  bbox_ratio  (bbox_area/grid):  "
        f"mean={result['mean_bbox_ratio']:.3f}  median={result['median_bbox_ratio']:.3f}  "
        f"p25={result['p25_bbox_ratio']:.3f}  p75={result['p75_bbox_ratio']:.3f}  "
        f"min={result['min_bbox_ratio']:.3f}  max={result['max_bbox_ratio']:.3f}",
        flush=True,
    )
    if reset:
        _ROI_COVERAGE_STATS.clear()
    return result

def install_zoomin_prefill_roi(
    model: nn.Module,
    target_layers: List[int],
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
):
    """
    Patch Qwen3VLTextAttention forward of chosen layers (prefill-only):
      - compute heat (user_text -> vision tokens)
      - hard gate: connected component on (mh, mw)
      - store per-sample:
          zc.roi_lm_idx[b]    (absolute LM token indices)
          zc.roi_patch_idx[b] (0..V_post-1 indices within the vision placeholder span)
    """
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    except Exception as e:
        raise ImportError(f"Need transformers Qwen3-VL internals: {e}")

    layers = model.model.language_model.layers

    valid = []
    for li in target_layers:
        if 0 <= int(li) < len(layers):
            attn = layers[int(li)].self_attn
            if attn.__class__.__name__ == "Qwen3VLTextAttention":
                valid.append(int(li))

    def _patched_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        is_decode = (cache_position is not None) and (cache_position[0].item() != 0)
        if is_decode:
            return self._original_forward(
                hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, cache_position=cache_position, **kwargs
            )

        zc: Optional[ZoominCache] = getattr(model, "_zoomin_cache", None)
        if zc is None or zc.batch_info is None:
            return self._original_forward(
                hidden_states, position_embeddings, attention_mask,
                past_key_values=past_key_values, cache_position=cache_position, **kwargs
            )

        B, S, _ = hidden_states.shape
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        was_training = self.training
        if was_training:
            self.eval()

        try:
            for b in range(B):
                (u0, u1) = zc.batch_info.user_text_ranges[b]
                (v0, v1) = zc.batch_info.user_img_ranges[b]
                mh = int(zc.batch_info.mh[b])
                mw = int(zc.batch_info.mw[b])

                if len(zc.debug) != B:
                    zc.debug = [{} for _ in range(B)]

                if u1 < u0:
                    zc.debug[b].update(dict(
                        layer_idx=int(self.layer_idx),
                        u0=int(u0), u1=int(u1),
                        v0=int(v0), v1=int(v1),
                        mh=int(mh), mw=int(mw),
                        n_vis=int(v1 - v0 + 1),
                        gate_mode=str(gate_mode),
                        error=f"user_text_range invalid: u1({u1}) < u0({u0})",
                    ))
                    continue

                n_vis = int(v1 - v0 + 1)
                if n_vis <= 0 or mh <= 0 or mw <= 0:
                    zc.debug[b].update(dict(
                        layer_idx=int(self.layer_idx),
                        u0=int(u0), u1=int(u1),
                        v0=int(v0), v1=int(v1),
                        mh=int(mh), mw=int(mw),
                        n_vis=int(n_vis),
                        gate_mode=str(gate_mode),
                        error="n_vis<=0 or mh<=0 or mw<=0",
                    ))
                    continue

                heat_vis = text_to_vision_heat_from_qk_chunked(
                    q=query_states[b:b+1],
                    k=key_states[b:b+1],
                    user_text_range=(u0, u1),
                    user_img_range=(v0, v1),
                    chunk_k=int(chunk_k),
                )
                if heat_vis is None:
                    if len(zc.debug) != B:
                        zc.debug = [{} for _ in range(B)]
                    dbg = zc.debug[b]
                    dbg.update(dict(
                        layer_idx=int(self.layer_idx),
                        u0=int(u0), u1=int(u1),
                        v0=int(v0), v1=int(v1),
                        mh=int(mh), mw=int(mw),
                        n_vis=int(n_vis),
                        gate_mode=str(gate_mode),
                        error="heat_vis is None",
                    ))
                    continue

                if hasattr(zc, 'heat_vis_grad') and len(zc.heat_vis_grad) == B:
                    zc.heat_vis_grad[b] = heat_vis

                    _n_vis_exact = mh * mw
                    _n_text = max(1, int(u1) - int(u0) + 1)
                    if was_training and _n_vis_exact > 0 and _n_text <= 512 and _n_vis_exact <= 8192:
                        _q_t = query_states[b:b+1, :, int(u0):int(u1)+1, :]
                        _k_v = key_states[b:b+1, :, int(v0):int(v0)+_n_vis_exact, :]
                        _H_q = _q_t.shape[1]
                        _H_k = _k_v.shape[1]
                        if _H_k != _H_q and _H_q % _H_k == 0:
                            _k_v = _k_v.repeat_interleave(_H_q // _H_k, dim=1)
                        _sc = float(query_states.shape[-1]) ** -0.5
                        _logits_tv = torch.einsum(
                            "bhqd,bhkd->bhqk", _q_t, _k_v
                        ) * _sc
                        _h_soft = F.softmax(
                            _logits_tv.float(), dim=-1
                        ).to(_q_t.dtype)
                        _h_soft = _h_soft.mean(dim=1)
                        _h_soft = _h_soft.max(dim=1).values
                        _h_soft = _h_soft.squeeze(0)
                        _h_soft = _h_soft / _h_soft.sum().clamp(min=1e-8)
                        zc.heat_vis_grad[b] = _h_soft

                comps = None
                roi_lm = torch.empty((0,), dtype=torch.long)
                roi_patch = torch.empty((0,), dtype=torch.long)
                ori_bboxes = []
                roi_bboxes = []

                if gate_mode == "hard":
                    if heat_vis.numel() == mh * mw:
                        heat_2d = heat_vis.reshape(mh, mw).float()

                        gt_coord = None
                        if hasattr(zc, 'gt_coords') and isinstance(zc.gt_coords, list) and b < len(zc.gt_coords):
                            gt_coord = zc.gt_coords[b]

                        comp = select_best_component(
                            heat_2d,
                            q_thr=float(hard_q_thr),
                            min_area=int(hard_min_area),
                            alpha=float(hard_alpha),
                            smooth_k=int(hard_smooth_k),
                            top_k=int(hard_top_k),
                            gt_coord_normalized=gt_coord,
                        )
                        if comp is not None:
                            comps = comp if isinstance(comp, list) else [comp]
                            roi_lm_cpu, roi_bboxes, ori_bboxes = union_topk_bbox_token_indices(
                                comps,
                                img_index_range=(v0, v1),
                                pad=int(hard_pad),
                                pad_ratio=float(hard_pad_ratio),
                                square=bool(hard_square),
                            )
                            if roi_lm_cpu.numel() > 0:
                                roi_lm = roi_lm_cpu.to(device=hidden_states.device)
                                roi_patch = (roi_lm - int(v0)).clamp_min(0)

                            _grid_area = mh * mw
                            if _grid_area > 0:
                                _token_ratio = roi_lm_cpu.numel() / _grid_area
                                _bbox_ratio = sum(
                                    (rb[2] - rb[0] + 1) * (rb[3] - rb[1] + 1)
                                    for rb in roi_bboxes
                                ) / _grid_area
                                _ROI_COVERAGE_STATS.append({
                                    "token_ratio": _token_ratio,
                                    "bbox_ratio":  _bbox_ratio,
                                    "n_vis":       int(n_vis),
                                })
                                zc.debug[b]["bbox_token_ratio"] = _token_ratio
                                zc.debug[b]["bbox_area_ratio"]  = _bbox_ratio

                if len(zc.roi_lm_idx) != B:
                    zc.roi_lm_idx = [torch.empty((0,), dtype=torch.long, device=hidden_states.device) for _ in range(B)]
                if len(zc.roi_patch_idx) != B:
                    zc.roi_patch_idx = [torch.empty((0,), dtype=torch.long, device=hidden_states.device) for _ in range(B)]

                assert 0 <= b < B, f"Batch index {b} out of range [0, {B})"
                assert b < len(zc.roi_lm_idx), f"ROI list length {len(zc.roi_lm_idx)} < batch index {b}"

                zc.roi_lm_idx[b] = roi_lm
                zc.roi_patch_idx[b] = roi_patch

                dbg = zc.debug[b]
                if not dbg or dbg.get("layer_idx", -1) <= self.layer_idx:
                    dbg.update(dict(
                        layer_idx=int(self.layer_idx),
                        u0=int(u0), u1=int(u1),
                        v0=int(v0), v1=int(v1),
                        mh=int(mh), mw=int(mw),
                        n_vis=int(n_vis),
                        gate_mode=str(gate_mode),
                    ))
                dbg["heat_vis"] = heat_vis.detach().float().cpu()
                dbg["comps"] = comps
                dbg["roi_lm_idx"] = roi_lm.detach().cpu()
                dbg["roi_patch_idx"] = roi_patch.detach().cpu()
                dbg["ori_bboxes"] = ori_bboxes
                dbg["roi_bboxes"] = roi_bboxes

                gt_in_roi = None
                if gt_coord is not None and roi_bboxes and mh > 0 and mw > 0:
                    gx_n, gy_n = float(gt_coord[0]), float(gt_coord[1])
                    if gx_n > 1.0 or gy_n > 1.0:
                        gx_n /= 1000.0; gy_n /= 1000.0
                    gt_col = gx_n * mw
                    gt_row = gy_n * mh
                    gt_in_roi = any(
                        rb[0] <= gt_col <= rb[2] and rb[1] <= gt_row <= rb[3]
                        for rb in roi_bboxes
                    )
                    dbg["gt_coord_norm"] = (gx_n, gy_n)
                    dbg["gt_grid"] = (gt_col, gt_row)
                dbg["gt_in_roi"] = gt_in_roi

                try:
                    import torch.distributed as _dist
                    _r = _dist.get_rank() if _dist.is_initialized() else 0
                except Exception:
                    _r = 0
                _verbose_roi = os.environ.get("ZOOMIN_VERBOSE_ROI_LOG", "0").strip() in ("1", "true")
                _first_time = not getattr(model, "_roi_gate_diag_done", False)
                _quiet = os.environ.get("ZOOMONCE_QUIET", "").strip().lower() in ("1", "true", "yes")
                if _r == 0 and not _quiet and (_first_time or _verbose_roi):
                    if _first_time:
                        model._roi_gate_diag_done = True
                    _bbox_str = ""
                    if roi_bboxes:
                        _bbox_str = "  padded_bboxes(col0,row0,col1,row1)=" + str(
                            [(rb[0], rb[1], rb[2], rb[3]) for rb in roi_bboxes]
                        )
                    if ori_bboxes:
                        _bbox_str += "  ori_bboxes=" + str(
                            [(ob[0], ob[1], ob[2], ob[3]) for ob in ori_bboxes]
                        )
                    _gt_str = ""
                    if gt_in_roi is not None:
                        _gc = dbg.get("gt_grid", (None, None))
                        _gt_str = (
                            f"  gt_grid=(col{_gc[0]:.2f},row{_gc[1]:.2f})"
                            f"  gt_in_roi={'✓' if gt_in_roi else '✗'}"
                        )
                    _cov_str = ""
                    _tr = dbg.get("bbox_token_ratio")
                    _br = dbg.get("bbox_area_ratio")
                    if _tr is not None:
                        _cov_str = (
                            f"  token_cov={_tr:.3f}"
                            f"  bbox_cov={_br:.3f}"
                            f"  [cumulative n={len(_ROI_COVERAGE_STATS)}"
                            f" mean_token={sum(s['token_ratio'] for s in _ROI_COVERAGE_STATS)/len(_ROI_COVERAGE_STATS):.3f}]"
                        )
                    print(
                        f"[ZoomOnce][ROI] layer={self.layer_idx} b={b}: "
                        f"roi_lm_tokens={roi_lm.numel()} roi_patch_tokens={roi_patch.numel()} "
                        f"user_text=({u0},{u1}) vis=({v0},{v1}) grid=({mh}×{mw})"
                        f"{_bbox_str}{_gt_str}{_cov_str}",
                        flush=True,
                    )
        finally:
            if was_training:
                self.train()

        return self._original_forward(
            hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, cache_position=cache_position, **kwargs
        )

    for li in valid:
        attn = layers[li].self_attn
        if not hasattr(attn, "_original_forward"):
            attn._original_forward = attn.forward
        attn.forward = _patched_forward.__get__(attn, attn.__class__)
        attn.layer_idx = li

    return model
