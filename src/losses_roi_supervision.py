#!/usr/bin/env python3
"""
ROI Supervision Loss for ZoomOnce Training
Supervises hard ROI selection so the chosen boxes cover the target coordinate.

Two losses:
  1. compute_batch_roi_coverage_loss  ← legacy: a Python float wrapped as a tensor, no real gradient, log only
  2. compute_differentiable_heat_loss ← differentiable: backprops through the QK attention heatmap into the gate
"""

import os
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional

_LAST_ROI_LOG_STEP = None

def scale_roi_to_original(roi_bbox, resize_size, orig_size):
    """
    Scale an ROI bbox from resized-image coordinates to original-image coordinates.

    Args:
        roi_bbox: (x0, y0, x1, y1) - bbox in resized-image coordinates
        resize_size: (mh, mw) - resized image size
        orig_size: (H, W) - original image size

    Returns:
        (x0_orig, y0_orig, x1_orig, y1_orig) - bbox in original-image coordinates
    """
    x0, y0, x1, y1 = roi_bbox
    mh, mw = resize_size
    H, W = orig_size

    scale_x = W / mw if mw > 0 else 1.0
    scale_y = H / mh if mh > 0 else 1.0

    x0_orig = max(0.0, min(x0 * scale_x, W))
    y0_orig = max(0.0, min(y0 * scale_y, H))
    x1_orig = max(0.0, min(x1 * scale_x, W))
    y1_orig = max(0.0, min(y1 * scale_y, H))

    return (x0_orig, y0_orig, x1_orig, y1_orig)

def compute_roi_coverage_loss(
    selected_rois: List[Tuple[float, float, float, float]],
    target_coord: Tuple[float, float],
    image_size: Tuple[int, int],
    resize_size: Tuple[int, int] = None,
    margin: float = 0.0,
    compactness_weight: float = 0.2,
    target_roi_ratio: float = 0.15
) -> float:
    """
    ROI coverage loss that combines coverage and compactness.

    Args:
        selected_rois: [(x0,y0,x1,y1), ...] selected ROIs in resized-image pixel coordinates
        target_coord: (x, y) target coordinate, normalized to [0, 1] on the original image
        image_size: (H, W) original image size
        resize_size: (mh, mw) resized image size; if set, ROIs are scaled back to the original size
        margin: tolerance that lets the ROI sit slightly off the target (default 0)
        compactness_weight: weight of the compactness term (default 0.2)
        target_roi_ratio: target ROI area as a fraction of the image (default 15%)

    Returns:
        loss: scalar loss
        - if nothing covers the target: a distance loss in about [0, 1.4]
        - if something covers the target: a compactness loss that prefers a smaller ROI
    """
    if not selected_rois:
        return 1.0

    H, W = image_size
    image_area = H * W
    target_x_px = target_coord[0] * W
    target_y_px = target_coord[1] * H

    if resize_size is not None:
        selected_rois = [scale_roi_to_original(roi, resize_size, image_size) for roi in selected_rois]

    covering_rois = []
    for roi_bbox in selected_rois:
        x0, y0, x1, y1 = roi_bbox

        x0_m = x0 - margin * W
        y0_m = y0 - margin * H
        x1_m = x1 + margin * W
        y1_m = y1 + margin * H

        if x0_m <= target_x_px <= x1_m and y0_m <= target_y_px <= y1_m:
            covering_rois.append((x0, y0, x1, y1))

    if covering_rois:
        min_area = float('inf')
        best_roi = None
        for roi in covering_rois:
            x0, y0, x1, y1 = roi
            area = (x1 - x0) * (y1 - y0)
            if area < min_area:
                min_area = area
                best_roi = roi

        roi_ratio = min_area / image_area

        if roi_ratio > target_roi_ratio:
            compactness_loss = compactness_weight * (roi_ratio - target_roi_ratio) / (1.0 - target_roi_ratio)
        else:
            compactness_loss = 0.0

        return compactness_loss

    min_distance = float('inf')
    for roi_bbox in selected_rois:
        x0, y0, x1, y1 = roi_bbox

        dx = max(x0 - target_x_px, 0, target_x_px - x1)
        dy = max(y0 - target_y_px, 0, target_y_px - y1)
        distance = (dx**2 + dy**2) ** 0.5
        min_distance = min(min_distance, distance)

    diagonal = (H**2 + W**2) ** 0.5
    normalized_distance = min_distance / diagonal

    return normalized_distance

def extract_roi_info_from_cache(model, batch_idx: int = 0) -> Optional[dict]:
    """
    Read the selected ROI boxes and sizes from the model's ZoominCache.

    Args:
        model: model instance
        batch_idx: sample index in the batch

    Returns:
        dict with:
            - roi_bboxes: [(x0,y0,x1,y1), ...] - bbox in resized-image coordinates
            - resize_size: (mh, mw) - resized image size
        or None
    """
    debug_mode = os.environ.get("DEBUG_ROI_SUPERVISION", "0") == "1"

    try:
        if not hasattr(model, '_zoomin_cache') or model._zoomin_cache is None:
            if debug_mode:
                print(f"[ROI Debug] extract_roi_info: model has no _zoomin_cache")
            return None

        zc = model._zoomin_cache

        if not hasattr(zc, 'debug') or zc.debug is None:
            if debug_mode:
                print(f"[ROI Debug] extract_roi_info: zc.debug is None or missing")
            return None

        if batch_idx >= len(zc.debug):
            if debug_mode:
                print(f"[ROI Debug] extract_roi_info: batch_idx {batch_idx} >= len(zc.debug) {len(zc.debug)}")
            return None

        debug_info = zc.debug[batch_idx]

        if not debug_info or not isinstance(debug_info, dict):
            if debug_mode:
                print(f"[ROI Debug] extract_roi_info: debug_info[{batch_idx}] is empty or not a dict")
            return None

        if 'roi_bboxes' in debug_info and 'mh' in debug_info and 'mw' in debug_info:
            roi_bboxes = debug_info['roi_bboxes']
            mh = debug_info['mh']
            mw = debug_info['mw']

            if not roi_bboxes:
                if debug_mode:
                    print(f"[ROI Debug] extract_roi_info[{batch_idx}]: roi_bboxes is empty, using full image as fallback")
                roi_bboxes = [(0, 0, mw - 1, mh - 1)]

            return {
                'roi_bboxes': roi_bboxes,
                'resize_size': (mh, mw)
            }
        else:
            if debug_mode:
                missing = []
                if 'roi_bboxes' not in debug_info:
                    missing.append('roi_bboxes')
                if 'mh' not in debug_info:
                    missing.append('mh')
                if 'mw' not in debug_info:
                    missing.append('mw')
                print(f"[ROI Debug] extract_roi_info[{batch_idx}]: Missing fields: {missing}, available: {list(debug_info.keys())}")

        return None
    except Exception as e:
        return None

def compute_batch_roi_coverage_loss(
    model,
    target_coords: List[Tuple[float, float]],
    image_sizes: List[Tuple[int, int]],
    margin: float = 0.05,
    weight: float = 0.5,
    step_id: Optional[int] = None
) -> torch.Tensor:
    """
    ROI coverage loss for the whole batch.

    Args:
        model: model instance
        target_coords: per-sample target coordinates [(x, y), ...], normalized on the original image
        image_sizes: per-sample original sizes [(H, W), ...]
        margin: tolerance
        weight: loss weight

    Returns:
        loss: a scalar tensor
    """
    if not target_coords:
        return torch.tensor(0.0, device=next(model.parameters()).device)

    losses = []
    roi_info_list = []

    for batch_idx, (target_coord, image_size) in enumerate(zip(target_coords, image_sizes)):
        roi_info = extract_roi_info_from_cache(model, batch_idx)

        if roi_info is None:
            continue

        selected_rois = roi_info['roi_bboxes']
        resize_size = roi_info['resize_size']

        loss_value = compute_roi_coverage_loss(
            selected_rois,
            target_coord,
            image_size,
            resize_size=resize_size,
            margin=margin
        )

        losses.append(loss_value)

        mh, mw = resize_size
        heatmap_area = mh * mw

        if selected_rois:
            x0, y0, x1, y1 = selected_rois[0]
            roi_w = x1 - x0 + 1
            roi_h = y1 - y0 + 1
            roi_area = roi_w * roi_h
            coverage = (roi_area / heatmap_area) * 100 if heatmap_area > 0 else 0
            roi_info_list.append(f"B{batch_idx}:{mw}x{mh}|{roi_w}x{roi_h}({coverage:.0f}%)|L={loss_value:.3f}")

    global _LAST_ROI_LOG_STEP
    global_rank = int(os.environ.get("RANK", os.environ.get("GLOBAL_RANK", "0")))
    roi_log_global_rank = int(os.environ.get("ROI_LOG_GLOBAL_RANK", "0"))
    roi_log_every_steps = max(1, int(os.environ.get("ROI_LOG_EVERY_STEPS", "20")))
    roi_log_sample_idx = max(0, int(os.environ.get("ROI_LOG_SAMPLE_IDX", "0")))
    roi_log_single_sample = os.environ.get("ROI_LOG_SINGLE_SAMPLE", "1") == "1"

    should_log = bool(roi_info_list and global_rank == roi_log_global_rank)
    if should_log and step_id is not None:
        if step_id == _LAST_ROI_LOG_STEP:
            should_log = False
        elif step_id % roi_log_every_steps != 0:
            should_log = False
        else:
            _LAST_ROI_LOG_STEP = step_id

    if should_log:
        if roi_log_single_sample:
            idx = min(roi_log_sample_idx, len(roi_info_list) - 1)
            print(f"[ROI Batch] step={step_id} {roi_info_list[idx]}", flush=True)
        else:
            print(f"[ROI Batch] step={step_id} {' '.join(roi_info_list)}", flush=True)

    if not losses:
        if os.environ.get("DEBUG_ROI_SUPERVISION", "0") == "1":
            print(f"[ROI Debug] No valid ROI info found for any sample in batch (checked {len(target_coords)} samples)")
        return torch.tensor(0.0, device=next(model.parameters()).device)

    avg_loss = sum(losses) / len(losses)
    weighted_loss = weight * avg_loss

    return torch.tensor(weighted_loss, device=next(model.parameters()).device, requires_grad=True)

def check_roi_coverage_single(
    target_coord: Tuple[float, float],
    roi_bbox: Tuple[float, float, float, float],
    image_size: Tuple[int, int],
    resize_size: Tuple[int, int] = None
) -> bool:
    """
    Whether one ROI covers the target coordinate.

    Args:
        target_coord: (x, y) target coordinate, normalized to [0, 1]
        roi_bbox: (x0, y0, x1, y1) ROI bbox, possibly in resized coordinates
        image_size: (H, W) original image size
        resize_size: (mh, mw) resized size; if set, the ROI is scaled

    Returns:
        True if the ROI covers the target
    """
    H, W = image_size
    target_x_px = target_coord[0] * W
    target_y_px = target_coord[1] * H

    if resize_size is not None:
        roi_bbox = scale_roi_to_original(roi_bbox, resize_size, image_size)

    x0, y0, x1, y1 = roi_bbox
    return (x0 <= target_x_px <= x1 and y0 <= target_y_px <= y1)

def compute_roi_coverage_metrics(
    model,
    target_coords: List[Tuple[float, float]],
    image_sizes: List[Tuple[int, int]]
) -> dict:
    """ROI coverage metrics (top-1 and top-k)"""
    if not target_coords:
        return {
            'top1_coverage': 0.0, 'topk_coverage': 0.0, 'total_samples': 0,
            'top1_hits': 0, 'topk_hits': 0, 'avg_num_rois': 0.0
        }

    total_samples = len(target_coords)
    top1_hits = topk_hits = total_num_rois = 0

    for batch_idx, (target_coord, image_size) in enumerate(zip(target_coords, image_sizes)):
        roi_info = extract_roi_info_from_cache(model, batch_idx)
        if roi_info is None or not roi_info['roi_bboxes']:
            continue

        selected_rois = roi_info['roi_bboxes']
        resize_size = roi_info['resize_size']
        total_num_rois += len(selected_rois)

        top1_covered = check_roi_coverage_single(target_coord, selected_rois[0], image_size, resize_size)
        if top1_covered:
            top1_hits += 1
            topk_hits += 1
        else:
            if any(check_roi_coverage_single(target_coord, roi, image_size, resize_size)
                   for roi in selected_rois[1:]):
                topk_hits += 1

    return {
        'top1_coverage': top1_hits / total_samples if total_samples > 0 else 0.0,
        'topk_coverage': topk_hits / total_samples if total_samples > 0 else 0.0,
        'total_samples': total_samples,
        'top1_hits': top1_hits,
        'topk_hits': topk_hits,
        'avg_num_rois': total_num_rois / total_samples if total_samples > 0 else 0.0
    }

class ROICoverageTracker:
    """
    Running ROI coverage statistics.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        """Reset the counters"""
        self.total_samples = 0
        self.top1_hits = 0
        self.topk_hits = 0
        self.total_num_rois = 0

    def update(self, metrics: dict):
        """Update the counters"""
        self.total_samples += metrics['total_samples']
        self.top1_hits += metrics['top1_hits']
        self.topk_hits += metrics['topk_hits']
        self.total_num_rois += int(metrics['avg_num_rois'] * metrics['total_samples'])

    def get_metrics(self, accelerator=None) -> dict:
        """Current metrics, with an optional distributed reduction

        Args:
            accelerator: Accelerator instance for distributed training.
                         If provided, will all_reduce metrics across all ranks.
        """
        if accelerator is not None and accelerator.num_processes > 1:
            import torch
            local_stats = torch.tensor([
                self.total_samples,
                self.top1_hits,
                self.topk_hits,
                self.total_num_rois
            ], dtype=torch.long, device=accelerator.device)

            global_stats = accelerator.reduce(local_stats, reduction="sum")
            global_stats = global_stats.cpu().tolist()

            total_samples = int(global_stats[0])
            top1_hits = int(global_stats[1])
            topk_hits = int(global_stats[2])
            total_num_rois = int(global_stats[3])
        else:
            total_samples = self.total_samples
            top1_hits = self.top1_hits
            topk_hits = self.topk_hits
            total_num_rois = self.total_num_rois

        if total_samples == 0:
            return {
                'top1_coverage': 0.0, 'topk_coverage': 0.0, 'total_samples': 0,
                'top1_hits': 0, 'topk_hits': 0, 'avg_num_rois': 0.0
            }

        return {
            'top1_coverage': top1_hits / total_samples,
            'topk_coverage': topk_hits / total_samples,
            'total_samples': total_samples,
            'top1_hits': top1_hits,
            'topk_hits': topk_hits,
            'avg_num_rois': total_num_rois / total_samples
        }

    def print_metrics(self, prefix="ROI Coverage", accelerator=None):
        """Print metrics, with an optional distributed reduction

        CRITICAL: This method calls get_metrics() which contains accelerator.reduce(),
        a collective operation that requires ALL ranks to participate.
        However, only main_process should print the results.

        Args:
            prefix: print prefix
            accelerator: Accelerator instance for distributed training
        """
        metrics = self.get_metrics(accelerator=accelerator)

        if accelerator is None or accelerator.is_main_process:
            print(f"\n{'='*60}")
            print(f"{prefix} Metrics")
            if accelerator is not None and accelerator.num_processes > 1:
                print(f"(Global stats from {accelerator.num_processes} ranks)")
            print(f"{'='*60}")
            print(f"Total Samples:    {metrics['total_samples']}")
            print(f"Avg # ROIs:       {metrics['avg_num_rois']:.2f}")
            print(f"Top-1 Coverage:   {metrics['top1_coverage']*100:.2f}% ({metrics['top1_hits']}/{metrics['total_samples']})")
            print(f"Top-K Coverage:   {metrics['topk_coverage']*100:.2f}% ({metrics['topk_hits']}/{metrics['total_samples']})")
            print(f"{'='*60}\n")

def compute_differentiable_heat_loss(
    model,
    target_coords: List[Tuple[float, float]],
    image_sizes: List[Tuple[int, int]],
    weight: float = 1.0,
    sigma: float = 1.5,
) -> torch.Tensor:
    """
    Differentiable ROI heatmap loss. The old coverage loss had no gradient.

    How it works
    ----
    At layer 19 the gate builds heat_vis from QK^T then softmax (text-to-patch attention).
    A Gaussian soft-target cross-entropy pulls that attention onto the ground-truth coordinate.

    Gradient path
    --------
    loss → heat_vis(n_vis,) → QK^T softmax → query_states/key_states
         -> q_proj / k_proj / q_norm / k_norm (layer 19)

    Which phases
    -----------
    - If layer 19 is frozen, heat_vis.requires_grad is False: the value is meaningful but the gradient is 0,
      so parameters are unchanged and the call is safe.
    - When layer 19 is trainable, the gradient trains the gate's spatial attention.

    Args
    ----
    model         : ZoominWrapper (has _zoomin_cache)
    target_coords : [(x_norm, y_norm), ...] in [0, 1] on the original image
    image_sizes   : [(H, W), ...] original sizes (unused; kept so the signature matches)
    weight        : loss weight (args.roi_coverage_weight)
    sigma         : Gaussian soft-target sigma in patch cells, default 1.5
                    small: near one-hot; large: a looser coverage target

    Returns
    ----
    a scalar tensor added to the total loss.
    If no sample is valid, returns a zero tensor with requires_grad=False.
    """
    device = next(model.parameters()).device

    zc = getattr(model, '_zoomin_cache', None)
    if zc is None or not hasattr(zc, 'heat_vis_grad') or not zc.heat_vis_grad:
        return torch.zeros(1, device=device).squeeze()

    losses: List[torch.Tensor] = []

    for b, target_coord in enumerate(target_coords):
        if b >= len(zc.heat_vis_grad) or zc.heat_vis_grad[b] is None:
            continue

        heat = zc.heat_vis_grad[b]

        debug_info = (zc.debug[b] if (hasattr(zc, 'debug') and b < len(zc.debug)) else {})
        mh = debug_info.get('mh', 0)
        mw = debug_info.get('mw', 0)
        if mh <= 0 or mw <= 0 or heat.numel() != mh * mw:
            continue

        gt_col = min(int(target_coord[0] * mw), mw - 1)
        gt_row = min(int(target_coord[1] * mh), mh - 1)

        rows = torch.arange(mh, device=heat.device, dtype=heat.dtype)
        cols = torch.arange(mw, device=heat.device, dtype=heat.dtype)
        rr, cc = torch.meshgrid(rows, cols, indexing='ij')
        gauss = torch.exp(-((rr - gt_row).pow(2) + (cc - gt_col).pow(2)) / (2.0 * sigma ** 2))
        gauss = gauss.view(-1)
        gauss = gauss / gauss.sum().clamp_min(1e-8)

        loss_b = -(gauss * heat.clamp(min=1e-8).log()).sum()
        losses.append(loss_b)

    if not losses:
        return torch.zeros(1, device=device).squeeze()

    return weight * torch.stack(losses).mean()

def debug_print_roi_coverage(
    model,
    target_coords: List[Tuple[float, float]],
    image_sizes: List[Tuple[int, int]],
    batch_idx: int = 0
):
    """Debug print of ROI coverage (only when DEBUG_ROI_SUPERVISION=1)"""
    if os.environ.get("DEBUG_ROI_SUPERVISION", "0") != "1" or batch_idx >= len(target_coords):
        return

    roi_info = extract_roi_info_from_cache(model, batch_idx)
    if roi_info is None:
        print(f"[ROI Debug] Sample {batch_idx}: No ROI info")
        return

    resize_size = roi_info['resize_size']
    mh, mw = resize_size

    print(f"[ROI] B{batch_idx}: {mw}x{mh} {len(roi_info['roi_bboxes'])}ROIs")
