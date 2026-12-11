from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

@dataclass
class ZoominBatchInfo:
    sys_text_ranges: List[Tuple[int, int]]
    user_img_ranges: List[Tuple[int, int]]
    user_text_ranges: List[Tuple[int, int]]
    mh: List[int]
    mw: List[int]

class ZoominCache:
    """
    Per-forward cache container (stored on base model as model._zoomin_cache).
    gate writes: roi_lm_idx / roi_patch_idx / debug / heat_vis_grad
    vision hook writes: pre_groups / pre_lens
    """
    def __init__(self):
        self.batch_info: Optional[ZoominBatchInfo] = None
        self.roi_lm_idx: List[torch.Tensor] = []
        self.roi_patch_idx: List[torch.Tensor] = []
        self.debug: List[Dict[str, Any]] = []
        self._tmp_image_grid_thw: Optional[torch.Tensor] = None
        self._tmp_image_nums: Optional[torch.Tensor] = None
        self.pre_groups: Optional[torch.Tensor] = None
        self.pre_lens: Optional[List[int]] = None

        self.sample_keys: List[str] = []
        self.heat_vis_grad: List[Optional[torch.Tensor]] = []
        self.slot_aux_list: list = []
