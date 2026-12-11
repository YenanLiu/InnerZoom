from __future__ import annotations

import json
import os
import random
import re
import time
import torch
import transformers

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from torch.utils.data import Dataset
from collections.abc import Sequence as ABCSequence
from PIL import Image
from . import data_list
from .rope2d import get_rope_index_3

IGNORE_INDEX = -100
local_rank = None

def rank0_print(*args):
    if local_rank == 0:
        print(*args)

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def _maybe_alias_data_root(p: Path) -> Path:
    return p

def _make_abs_paths(base: Path, files: str) -> str:
    p = Path(files)
    if p.is_absolute():
        resolved = _maybe_alias_data_root(p)
    else:
        resolved = _maybe_alias_data_root((base / files).resolve())
    import errno as _errno_mod
    _max_exist_attempts = 5
    for _attempt in range(_max_exist_attempts):
        try:
            if resolved.exists():
                return f"{resolved}"
            raise FileNotFoundError(
                f"Image file not found: {resolved} (original path: {files}, base_path: {base})"
            )
        except OSError as e:
            if getattr(e, "errno", None) == _errno_mod.ESTALE and _attempt < _max_exist_attempts - 1:
                print(
                    f"[_make_abs_paths] NFS ESTALE on exists() check for {resolved} "
                    f"(attempt {_attempt + 1}/{_max_exist_attempts}), retrying in 5s..."
                )
                time.sleep(5)
                continue
            raise FileNotFoundError(
                f"Image file not found (OSError errno={getattr(e,'errno','?')}): {resolved} "
                f"(original path: {files}, base_path: {base})"
            ) from e
    raise FileNotFoundError(
        f"Image file not found after {_max_exist_attempts} attempts: {resolved} "
        f"(original path: {files}, base_path: {base})"
    )

def _normalize_media_list(v):
    if v is None: return []
    if isinstance(v, str): return [v]
    if isinstance(v, list): return [x for x in v if isinstance(x, str)]
    return []

def _build_media_pools(item: Dict[str, Any], base_path: Path) -> list[dict]:
    """
    zoomOnce: only support images for your `images + messages` training data.
    Supported keys:
      - image (str | list[str])
      - images (list[str])
    """
    images = _normalize_media_list(item.get("image")) or _normalize_media_list(item.get("images"))
    return [{"type": "image", "image": _make_abs_paths(base_path, img)} for img in images]

def _split_text_with_media_tokens(text: str) -> List[str]:
    return re.split(r"(<image>)", text)

def _consume_media_placeholders(text: str, image_pool: list[dict]) -> List[Dict[str, Any]]:
    """
    Convert text with <image> placeholders to Qwen3VL format.
    Qwen3VL standard format: [{"type": "image", ...}, {"type": "text", "text": "..."}]
    Image always comes before text, regardless of input order.
    """
    segments = _split_text_with_media_tokens(text)
    content: List[Dict[str, Any]] = []
    text_parts = []

    for seg in segments:
        if seg == "<image>":
            if not image_pool:
                raise ValueError("Number of <image> placeholders exceeds the number of provided images")
            content.append(image_pool.pop(0))
        elif seg:
            text_parts.append(seg)

    if text_parts:
        content.append({"type": "text", "text": "".join(text_parts)})

    return content

def _build_messages_from_messages(item: Dict[str, Any], base_path: Path) -> List[Dict[str, Any]]:
    """
    Schema:
      {"images":[...], "messages":[{"role":"system"|"user"|"assistant","content":"..."}]}

    - Only user turns are allowed to contain <image> placeholders.
    - system/assistant turns are treated as plain text (placeholders are NOT consumed there).
    """
    image_pool = _build_media_pools(item, base_path)

    raw_msgs = item.get("messages")
    if not isinstance(raw_msgs, list):
        raise ValueError("Expected `messages` to be a list.")

    messages: List[Dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(text, str):
            continue

        if role == "user":
            content = _consume_media_placeholders(text, image_pool)
            messages.append({"role": role, "content": content})
        else:
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    if image_pool:
        raise ValueError(f"{len(image_pool)} image(s) remain unused (not consumed by placeholders)")
    return messages

def update_processor_pixels(processor, data_args):
    ip = processor.image_processor
    if hasattr(ip, "min_pixels") and hasattr(ip, "max_pixels"):
        ip.min_pixels = data_args.min_pixels
        ip.max_pixels = data_args.max_pixels

    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size["shortest_edge"] = data_args.min_pixels
        ip.size["longest_edge"] = data_args.max_pixels

    return processor

def _build_messages(item: Dict[str, Any], base_path: Path) -> List[Dict[str, Any]]:
    if "messages" in item:
        return _build_messages_from_messages(item, base_path)
    raise ValueError("Unsupported sample schema: expected `messages` + `images`.")

def _find_subseq(
    hay: List[int],
    needle: List[int],
    start: int = 0,
    end_inclusive: Optional[int] = None,
) -> int:
    """
    Backward-compatible subsequence search.
    - Old callers pass (hay, needle, start)
    - New callers may additionally pass end_inclusive to restrict search range.
    Returns first index or -1 if not found.
    """
    if not needle:
        return -1
    if end_inclusive is None:
        end_inclusive = len(hay) - 1
    end_inclusive = min(end_inclusive, len(hay) - 1)
    start = max(0, int(start))
    n = len(needle)
    last = end_inclusive - n + 1
    for i in range(start, last + 1):
        if hay[i:i + n] == needle:
            return i
    return -1

def _encode_marker(tokenizer: transformers.PreTrainedTokenizer, s: str) -> List[int]:
    return tokenizer.encode(s, add_special_tokens=False)

def _span_between(seg: List[int], open_ids: List[int], close_ids: List[int], include_tags: bool) -> Optional[Tuple[int, int]]:
    oi = _find_subseq(seg, open_ids, 0)
    if oi < 0:
        return None
    ci = _find_subseq(seg, close_ids, oi + len(open_ids))
    if ci < 0:
        return None

    if include_tags:
        a = oi
        b = ci + len(close_ids)
    else:
        a = oi + len(open_ids)
        b = ci

    a = max(0, min(a, len(seg)))
    b = max(0, min(b, len(seg)))
    if b <= a:
        return None
    return (a, b)

def _extract_image_paths_from_messages(messages: List[Dict[str, Any]]) -> List[str]:
    paths: List[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for it in c:
                if isinstance(it, dict) and it.get("type") == "image":
                    p = it.get("image")
                    if isinstance(p, str):
                        paths.append(p)
    return paths

def _extract_user_instruction_text(messages: List[Dict[str, Any]]) -> str:
    """
    Extract user instruction text only (exclude images / placeholders).
    messages are expected to be Qwen3VL-style:
      {"role":"user","content":[{"type":"image",...},{"type":"text","text":"..."}]}
    """
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c.replace("<image>", "").strip()
        if isinstance(c, list):
            parts: List[str] = []
            for it in c:
                if isinstance(it, dict) and it.get("type") == "text":
                    t = it.get("text")
                    if isinstance(t, str) and t:
                        parts.append(t)
            return "".join(parts).replace("<image>", "").strip()
    return ""

@torch.no_grad()
def _build_supervision_masks_for_assistant_span(
    input_ids_1d: List[int],
    span_start: int,
    span_end: int,
    tokenizer: transformers.PreTrainedTokenizer,
    include_thinking_loss: bool,
    include_tags: bool,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Build supervision positions within [span_start, span_end) (assistant content region).

    Returns:
      - label_pos: absolute positions to supervise (labels != IGNORE_INDEX)
      - answer_pos: subset positions belonging to <answer>...</answer> (or fallback answer region)
      - think_pos: subset positions belonging to <grounding_think>...</grounding_think> (optional)
    """
    think_open = _encode_marker(tokenizer, "<grounding_think>")
    think_close = _encode_marker(tokenizer, "</grounding_think>")
    ans_open = _encode_marker(tokenizer, "<answer>")
    ans_close = _encode_marker(tokenizer, "</answer>")

    seg = input_ids_1d[span_start:span_end]

    think_span = _span_between(seg, think_open, think_close, include_tags=include_tags)
    ans_span = _span_between(seg, ans_open, ans_close, include_tags=include_tags)

    label_pos: List[int] = []
    answer_pos: List[int] = []
    think_pos: List[int] = []

    def _add_range(dst: List[int], abs_a: int, abs_b: int):
        dst.extend(range(abs_a, abs_b))

    if ans_span is None and think_span is None:
        _add_range(answer_pos, span_start, span_end)
        label_pos = answer_pos.copy()
        return label_pos, answer_pos, think_pos

    if ans_span is not None:
        a, b = ans_span
        _add_range(answer_pos, span_start + a, span_start + b)
    else:
        if think_span is None:
            _add_range(answer_pos, span_start, span_end)
        else:
            ta, tb = think_span
            if ta > 0:
                _add_range(answer_pos, span_start, span_start + ta)
            if tb < len(seg):
                _add_range(answer_pos, span_start + tb, span_end)

    if include_thinking_loss and think_span is not None:
        ta, tb = think_span
        _add_range(think_pos, span_start + ta, span_start + tb)

    label_pos = list(dict.fromkeys(answer_pos + think_pos))
    return label_pos, answer_pos, think_pos

def preprocess_qwen_visual(sources, data_args=None) -> Dict[str, Any]:
    """
    Dataset item now returns:
      - messages: list[dict]  (Qwen chat format, same as your test script)
      - image_paths: list[str]
      - include_thinking_loss / loss_include_tags: flags (for collator)
    Tokenization + labels/masks are built in collator after images are known.
    """
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")

    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    messages = _build_messages(source, base_path)
    image_paths = _extract_image_paths_from_messages(messages)

    include_thinking_loss = bool(getattr(data_args, "include_thinking_loss", False)) if data_args is not None else False
    include_tags = bool(getattr(data_args, "loss_include_tags", False)) if data_args is not None else False

    return {
        "messages": messages,
        "image_paths": image_paths,
        "include_thinking_loss": include_thinking_loss,
        "loss_include_tags": include_tags,
    }

class LazySupervisedDataset(Dataset):
    def __init__(self, processor, data_args):
        super().__init__()

        dataset = [s.strip() for s in data_args.dataset_use.split(",") if s.strip()]
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")

        if data_args.model_type != "qwen3vl":
            raise ValueError(f"model_type: {data_args.model_type} not supported")

        self.get_rope_index = get_rope_index_3

        list_data_dict: List[Dict[str, Any]] = []
        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                with open(data["annotation_path"], "r", encoding="utf-8") as f:
                    annotations = json.load(f)

            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(annotations, int(len(annotations) * sampling_rate))

            for ann in annotations:
                if isinstance(ann, list):
                    for sub_ann in ann:
                        if isinstance(sub_ann, dict):
                            sub_ann["data_path"] = data["data_path"]
                            list_data_dict.append(sub_ann)
                elif isinstance(ann, dict):
                    ann["data_path"] = data["data_path"]
                    list_data_dict.append(ann)

        random.shuffle(list_data_dict)

        processor = update_processor_pixels(processor, data_args)
        self.processor = processor
        self.data_args = data_args
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.list_data_dict = list_data_dict

        if getattr(data_args, "data_packing", False) or getattr(data_args, "data_flatten", False):
            raise ValueError("data_packing/data_flatten is not supported in zoomOnce slim data_processor.")

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        original_i = i
        import errno as _errno_mod
        for attempt_idx in range(3):
            try:
                sources = self.list_data_dict[i]
                if isinstance(sources, dict):
                    sources = [sources]
                return self._get_item(sources)
            except Exception as e:
                import traceback
                error_msg = f"[Try #{attempt_idx + 1}] Failed to fetch sample {i}.\n"
                error_msg += f"Sample data: {sources if 'sources' in locals() else 'N/A'}\n"
                error_msg += f"Exception: {e}\n"
                error_msg += f"Traceback:\n{traceback.format_exc()}"
                print(error_msg)
                if attempt_idx < 2:
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    is_nfs_issue = isinstance(e, OSError) and getattr(e, "errno", None) == _errno_mod.ESTALE
                    is_file_missing = isinstance(e, (FileNotFoundError, OSError))
                    sleep_secs = 10 if is_nfs_issue else (3 if is_file_missing else 1)
                    time.sleep(sleep_secs)
        raise RuntimeError(f"Failed to fetch sample {original_i} after 3 retries. Check error messages above for details.")

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        return preprocess_qwen_visual(sources, data_args=self.data_args)

def pad_and_cat_position_ids(position_ids_list: List[torch.Tensor]) -> torch.Tensor:
    """
    Expect per item: (3, 1, T). Pad along T and concat along B (dim=1).
    Pad value should be 0.
    """
    max_len = max(t.shape[-1] for t in position_ids_list)
    padded = []
    for t in position_ids_list:
        if t.dim() != 3 or t.size(0) != 3:
            raise ValueError(f"Unexpected position_ids shape {tuple(t.shape)}; expected (3,1,T)")
        pad_len = max_len - t.shape[-1]
        if pad_len > 0:
            t = torch.nn.functional.pad(t, (0, pad_len), mode="constant", value=0)
        padded.append(t)
    return torch.cat(padded, dim=1)

def _batch_process_images_with_processor(processor, pil_images: List[Image.Image]) -> Dict[str, torch.Tensor]:
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        raise ValueError("processor.image_processor is required for batching images in collator")

    try:
        out = ip(images=pil_images, return_tensors="pt")
    except TypeError:
        out = ip(pil_images, return_tensors="pt")

    if "pixel_values" not in out:
        raise ValueError("image_processor output must contain 'pixel_values'")
    if "image_grid_thw" not in out:
        raise ValueError("image_processor output missing 'image_grid_thw'")
    return out

@dataclass
class DataCollatorForSupervisedDataset(object):
    processor: Any
    merge_size: int
    get_rope_index: Any

    @property
    def tokenizer(self) -> transformers.PreTrainedTokenizer:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            raise ValueError("processor.tokenizer is required")
        return tok

    def __call__(self, instances: ABCSequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        tok = self.tokenizer

        messages_list: List[List[Dict[str, Any]]] = []
        image_paths_list: List[List[str]] = []
        include_thinking_loss_list: List[bool] = []
        include_tags_list: List[bool] = []

        for ins in instances:
            msgs = ins.get("messages", None)
            if not isinstance(msgs, list):
                raise ValueError("Each instance must contain `messages` (list[dict])")
            messages_list.append(msgs)

            paths = ins.get("image_paths") or []
            if not isinstance(paths, list):
                raise ValueError(f"image_paths must be list[str], got {type(paths)}")
            image_paths_list.append(paths)

            include_thinking_loss_list.append(bool(ins.get("include_thinking_loss", False)))
            include_tags_list.append(bool(ins.get("loss_include_tags", False)))

        for i, paths in enumerate(image_paths_list):
            if len(paths) != 1:
                raise ValueError(f"Expected exactly 1 image per sample, got {len(paths)} at sample {i}")

        pil_images: List[Image.Image] = []
        orig_sizes: List[Tuple[int, int]] = []
        for i, paths in enumerate(image_paths_list):
            p = paths[0]
            last_img_err: Optional[Exception] = None
            _max_attempts = 10
            for img_attempt in range(_max_attempts):
                try:
                    with Image.open(p) as im:
                        im_rgb = im.convert("RGB")
                        pil_images.append(im_rgb)
                        orig_sizes.append((im_rgb.height, im_rgb.width))
                    last_img_err = None
                    break
                except OSError as e:
                    import errno as _errno_mod
                    last_img_err = e
                    is_stale = (getattr(e, 'errno', None) == _errno_mod.ESTALE)
                    sleep_secs = 10 if is_stale else 1
                    print(
                        f"[Collator] OSError opening image {p} "
                        f"(attempt {img_attempt + 1}/{_max_attempts}, "
                        f"errno={getattr(e, 'errno', '?')}, stale={is_stale}): {e}. "
                        f"Retrying in {sleep_secs}s..."
                    )
                    time.sleep(sleep_secs)
            if last_img_err is not None:
                print(
                    f"[Collator] WARNING: Failed to load image {p} after {_max_attempts} attempts. "
                    f"Using black placeholder image to skip this sample. Error: {last_img_err}"
                )
                placeholder = Image.new("RGB", (224, 224), color=(0, 0, 0))
                pil_images.append(placeholder)
                orig_sizes.append((224, 224))

        text_list = [
            self.processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            for msgs in messages_list
        ]

        if not hasattr(self, '_collator_call_count'):
            self._collator_call_count = 0
        self._collator_call_count += 1
        _print_input = os.environ.get("PRINT_MODEL_INPUT", "0") == "1"
        if _print_input and self._collator_call_count <= int(os.environ.get("PRINT_MODEL_INPUT_MAX", "3")):
            _rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
            if _rank == 0:
                print(f"\n{'='*80}", flush=True)
                print(f"[TRAIN INPUT] batch #{self._collator_call_count} | sample 0/{len(text_list)}", flush=True)
                print(f"{'='*80}", flush=True)
                print(text_list[0], flush=True)
                print(f"{'='*80}\n", flush=True)

        enc = self.processor(
            text=text_list,
            images=pil_images,
            padding=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        pixel_values = enc.get("pixel_values", None)
        image_grid_thw = enc.get("image_grid_thw", None)

        if pixel_values is None or image_grid_thw is None:
            raise ValueError("processor(...) must return pixel_values and image_grid_thw for Qwen3-VL")

        max_len = tok.model_max_length
        input_ids = input_ids[:, :max_len]
        attention_mask = attention_mask[:, :max_len]

        IGNORE_INDEX = -100
        B, T = input_ids.shape
        labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)
        answer_mask = torch.zeros((B, T), dtype=torch.bool)
        think_mask = torch.zeros((B, T), dtype=torch.bool)

        def _tid(tokenizer, s: str) -> int:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{s} is not a single token (got {len(ids)} ids)")
            return ids[0]

        IM_START = _tid(tok, "<|im_start|>")
        IM_END   = _tid(tok, "<|im_end|>")
        nl_ids = tok.encode("\n", add_special_tokens=False)
        NL = nl_ids[0] if len(nl_ids) == 1 else None

        zoomin_user_text_range = torch.full((B, 2), -1, dtype=torch.long)

        for b in range(B):
            real_len = int(attention_mask[b].sum().item())
            ids_1d = input_ids[b, :real_len].tolist()

            segments = []
            i = 0
            n = len(ids_1d)
            while i < n:
                if ids_1d[i] == IM_START:
                    j = i + 1
                    while j < n and ids_1d[j] != IM_END:
                        j += 1
                    if j < n:
                        segments.append((i, j))
                        i = j + 1
                    else:
                        break
                else:
                    i += 1

            if len(segments) == 0:
                continue

            if len(segments) >= 2:
                us, ue = segments[1]
                V_END = _tid(tok, "<|vision_end|>")
                ve_pos = None
                for k in range(us, ue + 1):
                    if ids_1d[k] == V_END:
                        ve_pos = k
                        break

                instr = _extract_user_instruction_text(messages_list[b])
                instr_ids_candidates: List[List[int]] = []
                if isinstance(instr, str):
                    s_strip = instr.strip()
                    for cand in [instr, s_strip, s_strip + "\n", "\n" + s_strip, s_strip + " ", " " + s_strip]:
                        if cand:
                            ids = tok.encode(cand, add_special_tokens=False)
                            if ids:
                                instr_ids_candidates.append(ids)

                search_start = (ve_pos + 1) if ve_pos is not None else (us + 1)
                search_end = ue - 1

                for needle in instr_ids_candidates:
                    pos = _find_subseq(ids_1d, needle, start=search_start, end_inclusive=search_end)
                    if pos >= 0:
                        zoomin_user_text_range[b, 0] = int(pos)
                        zoomin_user_text_range[b, 1] = int(pos + len(needle) - 1)
                        break

                if zoomin_user_text_range[b, 0] < 0 and search_start < search_end:
                    zoomin_user_text_range[b, 0] = int(search_start)
                    zoomin_user_text_range[b, 1] = int(search_end)
                    if os.environ.get("ZOOMIN_DEBUG_PRINT_INSTR", "0") == "1":
                        print(f"[zoomin][b={b}] WARNING: Instruction matching failed, using fallback range ({search_start}, {search_end})")
                        print(f"[zoomin][b={b}] Extracted instruction text: {instr!r}")
                        print(f"[zoomin][b={b}] Tried {len(instr_ids_candidates)} tokenization variants")

            s, e = segments[-1]

            span_start = None
            if NL is not None:
                for k in range(s + 1, e):
                    if ids_1d[k] == NL:
                        span_start = k + 1
                        break
            if span_start is None:
                span_start = min(s + 2, e)

            span_end = e

            include_thinking_loss = include_thinking_loss_list[b]
            include_tags = include_tags_list[b]

            label_pos, ans_pos, th_pos = _build_supervision_masks_for_assistant_span(
                input_ids_1d=ids_1d,
                span_start=span_start,
                span_end=span_end,
                tokenizer=tok,
                include_thinking_loss=include_thinking_loss,
                include_tags=include_tags,
            )

            for p in label_pos:
                if 0 <= p < T:
                    labels[b, p] = input_ids[b, p]
            for p in ans_pos:
                if 0 <= p < T:
                    answer_mask[b, p] = True
            for p in th_pos:
                if 0 <= p < T:
                    think_mask[b, p] = True

        pos_ids, _ = self.get_rope_index(
            self.merge_size,
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            second_per_grid_ts=None,
        )
        pos_ids = pos_ids[:, :, :input_ids.size(1)]

        batch = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            answer_mask=answer_mask,
            think_mask=think_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            position_ids=pos_ids,
            image_paths=image_paths_list,
            orig_sizes=torch.tensor(orig_sizes, dtype=torch.long),
            zoomin_user_text_range=zoomin_user_text_range,
        )
        return batch

def make_supervised_data_module(processor, data_args) -> Dict:
    train_dataset = LazySupervisedDataset(processor, data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(
        processor=train_dataset.processor,
        merge_size=train_dataset.merge_size,
        get_rope_index=train_dataset.get_rope_index,
    )
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
