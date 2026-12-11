from __future__ import annotations
import os
from datetime import datetime
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from .zoomin_cache import ZoominBatchInfo

def _tid(tokenizer, s: str) -> int:
    ids = tokenizer.encode(s, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{s} is not a single token under this tokenizer (got {len(ids)} ids)")
    return ids[0]

@torch.no_grad()
def get_token_positions_batch(inputs: Dict[str, torch.Tensor], processor) -> ZoominBatchInfo:
    """
    Returns per-sample (sys_text_range, user_img_range, user_text_range) in *input_ids* positions.
    Supports both message orderings:
      Image-first: <|im_start|>user <|vision_start|>...<|vision_end|> user_text <|im_end|>
      Text-first:  <|im_start|>user user_text <|vision_start|>...<|vision_end|> <|im_end|>
                   (used in RL training data where "<image>" is appended at the end of instruction)

    Note: mh/mw are filled as zeros here; wrapper.forward will overwrite with correct values.

    IMPORTANT — padding-side awareness
    -----------------------------------
    VERL uses LEFT-padding for RL training batches (compute_log_prob / old_log_prob) so
    that variable-length prompt+response sequences can be packed into a rectangular tensor.
    In a left-padded sequence the real tokens occupy the LAST `real_len` positions:

        input_ids[b] = [PAD PAD ... <|im_start|>system... <|im_start|>user... response]
        attn_mask[b] = [  0   0 ...            1 ...                  1 ...         1]

    The original code used `input_ids[b, :real_len]`, which takes the FIRST `real_len`
    tokens — i.e., all padding — so `<|im_start|>` / `<|vision_start|>` were never found,
    yielding `user_img_pos = (0, -1)` and triggering `AssertionError: VIS TOKEN TOO SHORT`.

    Fix: compute `start_idx = argmax(attn_mask)`, i.e. the index of the first real token.
    For right-padded sequences (SFT) `start_idx = 0` so behaviour is unchanged.
    All returned positions are shifted by `start_idx` so they remain valid absolute
    indices into the full `input_ids` tensor (needed by the ZoomIn attention hooks).
    """
    input_ids_all = inputs["input_ids"]
    attn_mask_all = inputs.get("attention_mask", None)
    tok = processor.tokenizer

    IM_START = _tid(tok, "<|im_start|>")
    IM_END   = _tid(tok, "<|im_end|>")
    V_START  = _tid(tok, "<|vision_start|>")
    V_END    = _tid(tok, "<|vision_end|>")

    B = input_ids_all.size(0)
    sys_ranges, img_ranges, user_text_ranges = [], [], []

    for b in range(B):
        if attn_mask_all is not None:
            mask_b = attn_mask_all[b]
            real_len = int(mask_b.sum().item())
            if real_len > 0:
                start_idx = int((mask_b != 0).to(torch.long).argmax().item())
            else:
                start_idx = 0
        else:
            real_len = int(input_ids_all.size(1))
            start_idx = 0
        ids = input_ids_all[b, start_idx:start_idx + real_len].tolist()

        segments = []
        i, n = 0, len(ids)
        while i < n:
            if ids[i] == IM_START:
                j = i + 1
                while j < n and ids[j] != IM_END:
                    j += 1
                if j >= n:
                    break
                segments.append((i, j))
                i = j + 1
            else:
                i += 1

        sys_text_pos = (0, -1)
        user_img_pos = (0, -1)
        user_text_pos = (0, -1)

        if len(segments) >= 1:
            s0, e0 = segments[0]
            sys_text_pos = (start_idx + s0 + 1, start_idx + e0 - 1)

        if len(segments) >= 2:
            s1, e1 = segments[1]
        elif len(segments) == 1:
            s1, e1 = segments[0]
            sys_text_pos = (0, -1)
        else:
            s1 = e1 = None

        if s1 is not None:
            vs = next((k for k in range(s1, e1 + 1) if ids[k] == V_START), None)
            ve = next((k for k in range(s1, e1 + 1) if ids[k] == V_END), None)

            if vs is not None and ve is not None:
                user_img_pos = (start_idx + vs + 1, start_idx + ve - 1)
                ut0_after, ut1_after = ve + 1, e1 - 1
                ut0_before, ut1_before = s1 + 1, vs - 1

                if ut0_after <= ut1_after:
                    user_text_pos = (start_idx + ut0_after, start_idx + ut1_after)
                elif ut0_before <= ut1_before:
                    user_text_pos = (start_idx + ut0_before, start_idx + ut1_before)
                else:
                    user_text_pos = (0, -1)
            else:
                ut0, ut1 = (s1 + 1, e1 - 1)
                user_text_pos = (start_idx + ut0, start_idx + ut1)

        sys_ranges.append(sys_text_pos)
        img_ranges.append(user_img_pos)
        user_text_ranges.append(user_text_pos)

    return ZoominBatchInfo(
        sys_text_ranges=sys_ranges,
        user_img_ranges=img_ranges,
        user_text_ranges=user_text_ranges,
        mh=[0] * B,
        mw=[0] * B
    )

def smooth_heatmap(heat: torch.Tensor, k: int = 3):
    assert heat.dim() == 2
    pad = k // 2
    x = heat[None, None]
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    x = F.avg_pool2d(x, kernel_size=k, stride=1)
    return x.squeeze(0).squeeze(0)

def connected_components_8_gpus(mask: torch.Tensor, max_iter: int = 512):
    assert mask.dtype == torch.bool and mask.dim() == 2
    H, W = mask.shape
    device = mask.device

    idx = (torch.arange(H*W, device=device, dtype=torch.float32).view(1, 1, H, W) + 1)
    INF = 1e9
    labels = torch.where(mask.view(1, 1, H, W), idx, torch.full_like(idx, INF))

    for _ in range(max_iter):
        old = labels
        x = F.pad(old, (1, 1, 1, 1), mode="constant", value=INF)
        min_nb = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=0)
        labels = torch.where(mask.view(1, 1, H, W), min_nb, torch.full_like(old, INF))
        if torch.all(labels == old):
            break

    labels_hw = labels[0, 0]
    labels_hw = torch.where(mask, labels_hw, torch.zeros_like(labels_hw))
    if mask.sum() == 0:
        return labels_hw.to(torch.int64), 0

    labels_i64 = labels_hw.to(torch.int64)
    uniq = torch.unique(labels_i64[mask])
    uniq_sorted, _ = torch.sort(uniq)
    comp_ids = torch.searchsorted(uniq_sorted, labels_i64[mask])
    out = torch.zeros_like(labels_i64)
    out[mask] = comp_ids + 1
    return out, int(uniq_sorted.numel())

def select_best_component(
    heat: torch.Tensor,
    q_thr: float = 0.90,
    min_area: int = 3,
    alpha: float = 0.7,
    smooth_k: int = 1,
    top_k: int = 1,
    gt_coord_normalized=None,
    pixel_values=None,
):
    assert heat.ndim == 2
    device = heat.device
    H, W = heat.shape

    if smooth_k and smooth_k > 1:
        heat = smooth_heatmap(heat, smooth_k)

    thr = torch.quantile(heat.flatten(), float(q_thr))
    mask = heat >= thr

    save_vis = os.environ.get("SAVE_ROI_VIS", "0") == "1"

    labels, K = connected_components_8_gpus(mask)
    if K == 0:
        return None if top_k == 1 else []

    lab = labels.flatten()
    h = heat.flatten()
    num = K + 1

    area = torch.bincount(lab, minlength=num).to(torch.float32)
    sum_heat = torch.zeros(num, device=device, dtype=h.dtype)
    sum_heat.scatter_add_(0, lab, h)
    mean_heat = sum_heat / area.clamp_min(1.0)

    ys = torch.arange(H, device=device, dtype=torch.int64).view(H, 1).expand(H, W).reshape(-1)
    xs = torch.arange(W, device=device, dtype=torch.int64).view(1, W).expand(H, W).reshape(-1)
    big = torch.tensor(10**9, device=device, dtype=torch.int64)

    y0 = torch.full((num,), big, device=device, dtype=torch.int64)
    x0 = torch.full((num,), big, device=device, dtype=torch.int64)
    y1 = torch.full((num,), -big, device=device, dtype=torch.int64)
    x1 = torch.full((num,), -big, device=device, dtype=torch.int64)

    fg = lab > 0
    y0.scatter_reduce_(0, lab[fg], ys[fg], reduce="amin", include_self=True)
    x0.scatter_reduce_(0, lab[fg], xs[fg], reduce="amin", include_self=True)
    y1.scatter_reduce_(0, lab[fg], ys[fg], reduce="amax", include_self=True)
    x1.scatter_reduce_(0, lab[fg], xs[fg], reduce="amax", include_self=True)

    score = sum_heat * torch.pow(area.clamp_min(0.0), float(alpha))
    score = score.clone()
    score[0] = torch.tensor(-1e30, device=device, dtype=score.dtype)
    score[area < float(min_area)] = torch.tensor(-1e30, device=device, dtype=score.dtype)

    if torch.all(score <= -1e20):
        return None if top_k == 1 else []

    kk = min(int(top_k), K)
    top_scores, top_cids = torch.topk(score, k=kk, largest=True)

    results = []
    for idx, (cid_t, sc_t) in enumerate(zip(top_cids, top_scores)):
        cid = int(cid_t.item())
        sc = float(sc_t.item())
        if sc <= -1e20:
            continue

        comp_x0 = int(x0[cid].clamp(0, W-1).item())
        comp_y0 = int(y0[cid].clamp(0, H-1).item())
        comp_x1 = int(x1[cid].clamp(0, W-1).item())
        comp_y1 = int(y1[cid].clamp(0, H-1).item())
        comp_area = int(area[cid].item())

        results.append(dict(
            cid=cid,
            score=sc,
            area=comp_area,
            sum_heat=float(sum_heat[cid].item()),
            mean_heat=float(mean_heat[cid].item()),
            x0=comp_x0,
            y0=comp_y0,
            x1=comp_x1,
            y1=comp_y1,
            mh=H,
            mw=W,
        ))

    if save_vis and len(results) > 0:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches

            vis_dir = os.environ.get("ROI_VIS_DIR")
            if not vis_dir:
                output_dir = os.environ.get("OUTPUT_DIR")
                if output_dir:
                    vis_dir = os.path.join(output_dir, "roi_debug_vis")
                else:
                    vis_dir = "/tmp/roi_debug"
            os.makedirs(vis_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

            _, axes = plt.subplots(1, 4, figsize=(24, 6))

            heat_np = heat.detach().cpu().numpy()
            im0 = axes[0].imshow(heat_np, cmap='hot', aspect='auto')
            axes[0].set_title(f'Original Heatmap\n{W}×{H}, range=[{heat_np.min():.6f}, {heat_np.max():.6f}]')
            axes[0].set_xlabel('Width')
            axes[0].set_ylabel('Height')
            plt.colorbar(im0, ax=axes[0])

            mask_np = mask.detach().cpu().numpy().astype(float)
            im1 = axes[1].imshow(mask_np, cmap='gray', aspect='auto')
            axes[1].set_title(f'Binary Mask (threshold={thr:.6f})\n{mask.sum().item()}/{mask.numel()} pixels selected')
            axes[1].set_xlabel('Width')
            axes[1].set_ylabel('Height')
            plt.colorbar(im1, ax=axes[1])

            im2 = axes[2].imshow(heat_np, cmap='hot', aspect='auto')

            for idx, res in enumerate(results):
                x0, y0, x1, y1 = res['x0'], res['y0'], res['x1'], res['y1']
                w_box = x1 - x0 + 1
                h_box = y1 - y0 + 1
                rect = patches.Rectangle((x0-0.5, y0-0.5), w_box, h_box,
                                         linewidth=3, edgecolor='cyan', facecolor='none')
                axes[2].add_patch(rect)
                axes[2].text(x0, y0-1, f'ROI #{idx}: {w_box}×{h_box}',
                           color='cyan', fontsize=11, weight='bold',
                           bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8))
            axes[2].set_title(f'ROI Selection (top {len(results)})\nq_thr={q_thr:.2f}')
            axes[2].set_xlabel('Width')
            axes[2].set_ylabel('Height')
            plt.colorbar(im2, ax=axes[2])

            import numpy as np
            base_img = np.ones((H, W, 3)) * 0.3

            heat_normalized = (heat_np - heat_np.min()) / (heat_np.max() - heat_np.min() + 1e-8)
            from matplotlib import cm
            heat_colored = cm.hot(heat_normalized)[:, :, :3]

            blended = base_img * 0.3 + heat_colored * 0.7
            blended = np.clip(blended, 0, 1)

            for idx, res in enumerate(results):
                x0, y0, x1, y1 = res['x0'], res['y0'], res['x1'], res['y1']
                w_box = x1 - x0 + 1
                h_box = y1 - y0 + 1
                rect = patches.Rectangle((x0-0.5, y0-0.5), w_box, h_box,
                                         linewidth=4, edgecolor='lime', facecolor='none',
                                         linestyle='-', alpha=0.9)
                axes[3].add_patch(rect)

            if gt_coord_normalized is not None:
                gt_x_px = gt_coord_normalized[0] * W
                gt_y_px = gt_coord_normalized[1] * H

                circle_outer = patches.Circle((gt_x_px, gt_y_px), radius=3.5,
                                             edgecolor='yellow', facecolor='none',
                                             linewidth=5, linestyle='-', zorder=8)
                axes[3].add_patch(circle_outer)

                circle_inner = patches.Circle((gt_x_px, gt_y_px), radius=1.5,
                                             edgecolor='red', facecolor='red',
                                             linewidth=2, alpha=0.8, zorder=9)
                axes[3].add_patch(circle_inner)

                axes[3].plot(gt_x_px, gt_y_px, marker='*', markersize=50,
                           color='red', markeredgecolor='yellow', markeredgewidth=4,
                           zorder=10)

                axes[3].annotate(f'★ GT Point\n({gt_x_px:.1f}, {gt_y_px:.1f})',
                               xy=(gt_x_px, gt_y_px),
                               xytext=(gt_x_px + W*0.15, gt_y_px + H*0.1),
                               fontsize=14, weight='bold', color='yellow',
                               bbox=dict(boxstyle='round,pad=0.8', facecolor='red',
                                       edgecolor='yellow', linewidth=3, alpha=0.95),
                               arrowprops=dict(arrowstyle='->', color='yellow', lw=3),
                               zorder=11)

                title_text = f'Blended: ROI (Lime) + GT★ (Red/Yellow)'
            else:
                title_text = f'Blended: ROI (Lime) Only'

            axes[3].set_title(title_text, fontsize=12, weight='bold')
            axes[3].set_xlabel('Width')
            axes[3].set_ylabel('Height')

            plt.tight_layout()
            save_path = os.path.join(vis_dir, f'roi_heatmap_{timestamp}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            pass

    if top_k == 1:
        return results[0] if len(results) else None
    return results

def dilate_bbox_connected_components(bbox, H, W, pad=0, pad_ratio=0.3, square=False):
    x0, y0, x1, y1 = bbox
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    extra = int(round(max(w, h) * pad_ratio))
    p = int(pad) + extra

    x0_pad = max(0, x0 - p)
    y0_pad = max(0, y0 - p)
    x1_pad = min(W - 1, x1 + p)
    y1_pad = min(H - 1, y1 + p)

    if not square:
        return x0_pad, y0_pad, x1_pad, y1_pad

    cx = (x0_pad + x1_pad) / 2
    cy = (y0_pad + y1_pad) / 2
    side = max(x1_pad - x0_pad + 1, y1_pad - y0_pad + 1)
    half = side // 2
    x0_pad = int(cx - half)
    y0_pad = int(cy - half)
    x1_pad = int(cx + half)
    y1_pad = int(cy + half)

    x0_pad = max(0, x0_pad)
    y0_pad = max(0, y0_pad)
    x1_pad = min(W - 1, x1_pad)
    y1_pad = min(H - 1, y1_pad)
    return x0_pad, y0_pad, x1_pad, y1_pad

def bbox_to_token_indices(bbox, H, W, v_start, v_end, device="cpu"):
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(x0, W - 1))
    y0 = max(0, min(y0, H - 1))
    x1 = max(0, min(x1, W - 1))
    y1 = max(0, min(y1, H - 1))
    if x1 < x0 or y1 < y0:
        return torch.empty((0,), dtype=torch.long)

    ys = torch.arange(y0, y1 + 1, device=device, dtype=torch.long)
    xs = torch.arange(x0, x1 + 1, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    flat = yy.reshape(-1) * W + xx.reshape(-1)
    idx = v_start + flat
    idx = idx[(idx >= v_start) & (idx <= v_end)]
    return idx

def union_topk_bbox_token_indices(
    comps,
    img_index_range,
    pad=0,
    pad_ratio=0.0,
    square=False,
):
    v_start, v_end = img_index_range
    if comps is None or len(comps) == 0:
        return torch.empty((0,), dtype=torch.long), [], []

    ori_bboxes, roi_bboxes, roi_token_indices = [], [], []
    for idx, comp in enumerate(comps):
        x0, y0, x1, y1 = comp["x0"], comp["y0"], comp["x1"], comp["y1"]
        x0_pad, y0_pad, x1_pad, y1_pad = dilate_bbox_connected_components(
            (x0, y0, x1, y1), comp["mh"], comp["mw"], pad, pad_ratio, square
        )
        ori_bboxes.append((x0, y0, x1, y1))
        roi_bboxes.append((x0_pad, y0_pad, x1_pad, y1_pad))
        roi_token_indices.append(bbox_to_token_indices(
            roi_bboxes[-1], comp["mh"], comp["mw"], v_start, v_end, device="cpu"
        ))

    if len(roi_token_indices) == 0:
        return torch.empty((0,), dtype=torch.long), roi_bboxes, ori_bboxes

    roi_token_idx = torch.unique(torch.cat(roi_token_indices, dim=0))
    roi_token_idx, _ = torch.sort(roi_token_idx)
    roi_token_idx = roi_token_idx[(roi_token_idx >= v_start) & (roi_token_idx <= v_end)]
    return roi_token_idx, roi_bboxes, ori_bboxes

@torch.no_grad()
def text_to_vision_heat_from_qk_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    user_text_range: Tuple[int, int],
    user_img_range: Tuple[int, int],
    scaling: Optional[float] = None,
    chunk_k: int = 512,
    eps: float = 1e-12,
):
    """
    Calculate heatmap from QK, matching demo_exp/heatmap.py exactly.
    Key difference: computes full attention weights (softmax over entire sequence),
    then extracts text-to-vision portion, matching heatmap.py behavior.
    """
    assert q.dim() == 4 and k.dim() == 4
    B, H, Q_len, D = q.shape
    B2, Hk, K_len, D2 = k.shape
    assert B == B2 and D == D2

    u0, u1 = user_text_range
    v0, v1 = user_img_range
    u0 = max(0, int(u0)); u1 = min(Q_len - 1, int(u1))
    v0 = max(0, int(v0)); v1 = min(K_len - 1, int(v1))
    if u1 < u0 or v1 < v0:
        return None

    if scaling is None:
        scaling = D ** -0.5

    if Hk != H:
        if H % Hk != 0:
            raise ValueError(f"H={H} must be divisible by Hk={Hk}")
        r = H // Hk
        k = k.repeat_interleave(r, dim=1)

    q = q.float()
    k = k.float()

    all_attn_weights_chunks = []

    for s in range(0, K_len, int(chunk_k)):
        e = min(s + int(chunk_k), K_len)
        k_chunk = k[:, :, s:e, :]

        logits_chunk = torch.einsum("bhqd,bhkd->bhqk", q, k_chunk) * float(scaling)
        all_attn_weights_chunks.append(logits_chunk)

    all_logits = torch.cat(all_attn_weights_chunks, dim=-1)

    attn_weights_full = F.softmax(all_logits, dim=-1)
    attn_text_to_vis = attn_weights_full[:, :, u0:u1+1, v0:v1+1]

    attn_text_to_vis = attn_text_to_vis.mean(dim=1)

    heat = attn_text_to_vis.max(dim=1).values

    heat = heat.mean(dim=0)

    heat_sum = heat.sum()
    if heat_sum > eps:
        heat = heat / (heat_sum + eps)
    else:
        heat = torch.ones_like(heat) / heat.numel()
    return heat
