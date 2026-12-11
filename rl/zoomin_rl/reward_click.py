from __future__ import annotations

import json
import math
import os
import re
import threading
from typing import Iterable

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_COORD_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")
_FORMAT_RE = re.compile(
    r"^\s*(?:<grounding_think>)?.*?</grounding_think>\s*<answer>\s*\{\"coordinate\":\s*\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\]\s*\}\s*</answer>\s*$",
    re.DOTALL,
)
_JSON_COORD_BLOCK_RE = re.compile(r"\{[^{}]*\"coordinate\"[^{}]*\}")
_GROUNDING_THINK_RE = re.compile(r"<grounding_think>(.*?)</grounding_think>", re.DOTALL)

def _truthy_env(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}

_REWARD_STRICT_FORMAT = _truthy_env("REWARD_STRICT_FORMAT", "0")

_LOG_TRAJ = _truthy_env("RL_LOG_TRAJ", "0")
_LOG_THINK_MAX = int(os.getenv("RL_LOG_THINK_MAX", "500"))

_BATCH_SIZE = int(os.getenv("BATCH_SIZE", "512"))
_ROLLOUT_NUM = int(os.getenv("ROLLOUT_NUM", "8"))
_TOTAL_EPOCHS = int(os.getenv("TOTAL_EPOCHS", "3"))
_STEP_SIZE = max(1, _BATCH_SIZE * _ROLLOUT_NUM)
_TOTAL_STEPS_CACHE: int | None = None

def _safe_total_steps() -> int:
    global _TOTAL_STEPS_CACHE
    if _TOTAL_STEPS_CACHE is not None:
        return _TOTAL_STEPS_CACHE
    train_file = os.getenv("TRAIN_FILE", "").strip()
    if not train_file:
        _TOTAL_STEPS_CACHE = 0
        return 0
    try:
        import pandas as pd

        n = len(pd.read_parquet(train_file, columns=["data_source"]))
        steps_per_epoch = math.ceil(n / max(1, _BATCH_SIZE))
        _TOTAL_STEPS_CACHE = steps_per_epoch * max(1, _TOTAL_EPOCHS)
    except Exception:
        _TOTAL_STEPS_CACHE = 0
    return _TOTAL_STEPS_CACHE

class _StepStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.global_step = 0
        self.reset()

    def reset(self):
        self.n = 0
        self.r_sum = 0.0
        self.r_min = float("inf")
        self.r_max = float("-inf")
        self.full = 0
        self.zero = 0
        self.fmt_ok = 0
        self.parse_fail = 0
        self.char_sum = 0
        self.prompt_count = 0
        self.prompt_has_click = 0
        self.prompt_has_fmt = 0
        self._cur_prompt_any_click = False
        self._cur_prompt_any_fmt = False
        self._xerr_sum = 0.0
        self._yerr_sum = 0.0
        self._xerr_n = 0
        self._yerr_n = 0

    def _record_xy_err(self, x: int, y: int, gt: object):
        if x < 0 or y < 0 or gt is None:
            return
        try:
            gt_list = list(gt)
            if not gt_list:
                return
            if isinstance(gt_list[0], (list, tuple)):
                box = list(gt_list[0])
            else:
                box = gt_list
            if len(box) < 4:
                return
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            self._xerr_sum += abs(x - cx)
            self._yerr_sum += abs(y - cy)
            self._xerr_n += 1
            self._yerr_n += 1
        except Exception:
            pass

    def update(self, reward: float, fmt_ok: bool, parse_fail: bool, text_len: int,
               uid: str = "", img_path: str = "", gt: object = None,
               pred_x: int = -1, pred_y: int = -1):
        with self.lock:
            self.n += 1
            self.r_sum += reward
            self.r_min = min(self.r_min, reward)
            self.r_max = max(self.r_max, reward)
            self.full += int(reward >= 1.0)
            self.zero += int(reward == 0.0)
            self.fmt_ok += int(fmt_ok)
            self.parse_fail += int(parse_fail)
            self.char_sum += int(text_len)
            if reward < 1.0 and pred_x >= 0 and pred_y >= 0:
                self._record_xy_err(pred_x, pred_y, gt)

            ridx = (self.n - 1) % _ROLLOUT_NUM

            if ridx == 0:
                self._cur_prompt_any_click = reward >= 1.0
                self._cur_prompt_any_fmt = fmt_ok
            else:
                self._cur_prompt_any_click = self._cur_prompt_any_click or (reward >= 1.0)
                self._cur_prompt_any_fmt = self._cur_prompt_any_fmt or fmt_ok
            if ridx == _ROLLOUT_NUM - 1:
                self.prompt_count += 1
                self.prompt_has_click += int(self._cur_prompt_any_click)
                self.prompt_has_fmt += int(self._cur_prompt_any_fmt)

            if self.n >= _STEP_SIZE:
                self.global_step += 1
                self._print()
                self.reset()
                _SAMPLE_PRINTER.notify_step_reset()
                _ALL_SAMPLES_PRINTER.notify_step_reset()

    def _print(self):
        total = _safe_total_steps()
        pct = f"{(self.global_step / total) * 100:.1f}%" if total > 0 else "-"
        total_s = str(total) if total > 0 else "?"
        mean_r = self.r_sum / max(1, self.n)
        mean_chars = self.char_sum / max(1, self.n)
        token_est = mean_chars / 4.0

        print("\n" + "=" * 62, flush=True)
        print(
            f"  RL Step {self.global_step:>4} / {total_s:<6} ({pct})   [click_reward]",
            flush=True,
        )
        print("-" * 62, flush=True)
        print(
            f"  trajectories {self.n:>6,} ({_BATCH_SIZE} prompts x {_ROLLOUT_NUM} rollouts)",
            flush=True,
        )
        print("-" * 62, flush=True)
        print("  Per-rollout:", flush=True)
        print(
            f"     click ok   {self.full:>6,} / {self.n}  ({(self.full/max(1,self.n))*100:5.1f}%)",
            flush=True,
        )
        print(
            f"     format ok  {self.fmt_ok:>6,} / {self.n}  ({(self.fmt_ok/max(1,self.n))*100:5.1f}%)",
            flush=True,
        )
        print(
            f"     zero       {self.zero:>6,} / {self.n}  ({(self.zero/max(1,self.n))*100:5.1f}%)",
            flush=True,
        )
        if self.prompt_count > 0:
            print("-" * 62, flush=True)
            print(f"  Per-prompt best-of-{_ROLLOUT_NUM}:", flush=True)
            print(
                f"     click ok   {self.prompt_has_click:>6,} / {self.prompt_count}  "
                f"({(self.prompt_has_click/max(1,self.prompt_count))*100:5.1f}%)",
                flush=True,
            )
            print(
                f"     format ok  {self.prompt_has_fmt:>6,} / {self.prompt_count}  "
                f"({(self.prompt_has_fmt/max(1,self.prompt_count))*100:5.1f}%)",
                flush=True,
            )
        print("-" * 62, flush=True)
        print(
            f"  Reward mean={mean_r:+.4f}  max={self.r_max:+.4f}  min={self.r_min:+.4f}",
            flush=True,
        )
        print(
            f"  Response length mean={mean_chars:>6.0f} chars (~{token_est:.0f} tokens)",
            flush=True,
        )
        if self._xerr_n > 0:
            mean_xe = self._xerr_sum / self._xerr_n
            mean_ye = self._yerr_sum / self._yerr_n
            print("-" * 62, flush=True)
            print(
                f"  Miss xy-error (failed rollouts, n={self._xerr_n}):",
                flush=True,
            )
            print(
                f"     mean |Δx| = {mean_xe:6.1f}   mean |Δy| = {mean_ye:6.1f}  "
                f"  (0-1000 scale; Δx<<Δy → x ambiguity not the issue)",
                flush=True,
            )
        print("=" * 62, flush=True)

_STATS = _StepStats()

_PRINT_SAMPLE_ROLLOUTS = _truthy_env("RL_PRINT_SAMPLE_ROLLOUTS", "0")
_PRINT_SAMPLE_STEP = int(os.getenv("RL_PRINT_SAMPLE_STEP", "1"))

_PRINT_ALL_ROLLOUTS = _truthy_env("RL_PRINT_ALL_ROLLOUTS", "0")
_PRINT_ALL_STEP = int(os.getenv("RL_PRINT_ALL_STEP", "1"))

class _SamplePrinter:
    def __init__(self):
        self._lock = threading.Lock()
        self._cur_step = 0
        self._target_uid: str | None = None
        self._full_prompt: str = ""
        self._buf: list = []
        self._printed = False

    def notify_step_reset(self):
        with self._lock:
            self._cur_step += 1
            self._target_uid = None
            self._buf = []

    def record(self, uid: str, img_path: str, gt,
               solution_str: str, x: int, y: int, reward: float,
               full_prompt: str = ""):
        if not _PRINT_SAMPLE_ROLLOUTS:
            return
        with self._lock:
            step = self._cur_step + 1
            if step != _PRINT_SAMPLE_STEP:
                return
            if self._printed:
                return
            if self._target_uid is None:
                self._target_uid = uid
                self._full_prompt = full_prompt
            if uid != self._target_uid:
                return
            self._buf.append((solution_str, x, y, reward, img_path, gt))
            if len(self._buf) >= _ROLLOUT_NUM:
                self._do_print()
                self._printed = True

    def _do_print(self):
        sep = "█" * 72
        thin = "─" * 72
        thick = "═" * 72
        img_path = self._buf[0][4]
        gt = self._buf[0][5]

        print(f"\n{sep}", flush=True)
        print(f"[SAMPLE-ROLLOUTS] step={_PRINT_SAMPLE_STEP}  uid={self._target_uid!r}",
              flush=True)
        print(f"  image : {img_path}", flush=True)
        print(f"  gt    : {gt}", flush=True)

        if self._full_prompt:
            print(f"\n{thick}", flush=True)
            print("  FULL PROMPT", flush=True)
            print(thick, flush=True)
            print(self._full_prompt, flush=True)
            print(thick, flush=True)
        else:
            print("  [full_prompt not available]", flush=True)

        print(f"\n{thin}", flush=True)
        print(f"  {_ROLLOUT_NUM} ROLLOUTS", flush=True)
        print(thin, flush=True)
        for i, (txt, x, y, rew, _, _) in enumerate(self._buf):
            hit = "✓" if rew >= 1.0 else "✗"
            print(f"\n  {hit} Rollout {i+1}/{_ROLLOUT_NUM}  "
                  f"pred=({x}, {y})  reward={rew:.1f}", flush=True)
            print(thin, flush=True)
            print(txt, flush=True)
            print(thin, flush=True)
        print(f"{sep}\n", flush=True)

_SAMPLE_PRINTER = _SamplePrinter()

class _AllSamplesPrinter:
    def __init__(self):
        self._lock = threading.Lock()
        self._cur_step = 0
        self._data: dict = {}

    def record(self, uid: str, img_path: str, gt,
               solution_str: str, x: int, y: int, reward: float,
               full_prompt: str = ""):
        if not _PRINT_ALL_ROLLOUTS:
            return
        with self._lock:
            step = self._cur_step + 1
            if step != _PRINT_ALL_STEP and _PRINT_ALL_STEP != -1:
                return
            if uid not in self._data:
                self._data[uid] = {
                    "img": img_path,
                    "gt": gt,
                    "prompt": full_prompt,
                    "rollouts": [],
                }
            self._data[uid]["rollouts"].append((solution_str, x, y, reward))

    def notify_step_reset(self):
        with self._lock:
            step = self._cur_step + 1
            should_print = (
                _PRINT_ALL_ROLLOUTS
                and self._data
                and (step == _PRINT_ALL_STEP or _PRINT_ALL_STEP == -1)
            )
            if should_print:
                self._do_print()
            self._cur_step += 1
            self._data = {}

    def _do_print(self):
        EQ   = "═" * 72
        THICK = "█" * 72
        THIN = "─" * 72
        n_samples = len(self._data)
        total_hit = sum(
            sum(1 for _, _, _, r in info["rollouts"] if r >= 1.0)
            for info in self._data.values()
        )
        total_roll = sum(len(info["rollouts"]) for info in self._data.values())
        print(f"\n{EQ}", flush=True)
        print(
            f"  ALL SAMPLES DUMP — Step {_PRINT_ALL_STEP} "
            f"({n_samples} samples, {total_hit}/{total_roll} rollouts correct)",
            flush=True,
        )
        print(EQ, flush=True)

        for s_idx, (uid, info) in enumerate(self._data.items()):
            img  = info["img"]
            gt   = info["gt"]
            prompt = info["prompt"]
            rollouts = info["rollouts"]
            n_hit = sum(1 for _, _, _, r in rollouts if r >= 1.0)

            print(f"\n{THICK}", flush=True)
            print(
                f"  SAMPLE {s_idx + 1}/{n_samples}  "
                f"[{n_hit}/{len(rollouts)} correct]  uid=...{uid[-16:]}",
                flush=True,
            )
            print(THICK, flush=True)
            print(f"  image : {img}", flush=True)
            print(f"  gt    : {gt}", flush=True)

            if prompt:
                print(f"\n{THIN}", flush=True)
                print("  FULL PROMPT", flush=True)
                print(THIN, flush=True)
                print(prompt, flush=True)
                print(THIN, flush=True)

            print(f"\n  {len(rollouts)} ROLLOUTS:", flush=True)
            for i, (text, px, py, reward) in enumerate(rollouts):
                hit   = "✓" if reward >= 1.0 else "✗"
                coord = f"({px},{py})" if px >= 0 else "PARSE_FAIL"
                print(
                    f"\n  {hit} Rollout {i+1}/{len(rollouts)}"
                    f"  pred={coord}  reward={reward:.1f}",
                    flush=True,
                )
                print(THIN, flush=True)
                print(text.strip(), flush=True)
                print(THIN, flush=True)

        print(f"\n{EQ}", flush=True)
        print(f"  END ALL SAMPLES DUMP — Step {_PRINT_ALL_STEP}", flush=True)
        print(EQ, flush=True)

_ALL_SAMPLES_PRINTER = _AllSamplesPrinter()

def _clip_0_1000(v: float) -> float:
    return min(1000.0, max(0.0, float(v)))

def _extract_xy(text: str) -> tuple[int, int]:
    m = _ANSWER_RE.search(text)
    scope = m.group(1) if m else text
    mm = _COORD_RE.findall(scope)
    if len(mm) != 1:
        return -1, -1
    x, y = mm[0]
    return int(round(float(x))), int(round(float(y)))

def _extract_xy_from_json_fragment(s: str) -> tuple[int, int]:
    try:
        data = json.loads(s)
    except Exception:
        return -1, -1
    coords = data.get("coordinate")
    if coords is None and isinstance(data.get("arguments"), dict):
        coords = data["arguments"].get("coordinate")
    if not isinstance(coords, list) or len(coords) not in (2, 4):
        return -1, -1
    try:
        if len(coords) == 2:
            x, y = float(coords[0]), float(coords[1])
        else:
            x = (float(coords[0]) + float(coords[2])) / 2.0
            y = (float(coords[1]) + float(coords[3])) / 2.0
    except Exception:
        return -1, -1
    return int(round(x)), int(round(y))

def _extract_xy_relaxed(text: str) -> tuple[int, int]:
    m = _ANSWER_RE.search(text)
    if m:
        seg = m.group(1).strip()
        lb = seg.find("{")
        rb = seg.rfind("}")
        if lb != -1:
            frag = seg[lb : rb + 1] if rb != -1 and rb >= lb else seg[lb:]
            x, y = _extract_xy_from_json_fragment(frag)
            if x >= 0 and y >= 0:
                return x, y
        x, y = _extract_xy(seg)
        if x >= 0 and y >= 0:
            return x, y

    tc = _TOOL_CALL_RE.search(text)
    if tc:
        seg = tc.group(1).strip()
        lb = seg.find("{")
        if lb != -1:
            x, y = _extract_xy_from_json_fragment(seg[lb:])
            if x >= 0 and y >= 0:
                return x, y

    for m in _JSON_COORD_BLOCK_RE.finditer(text):
        x, y = _extract_xy_from_json_fragment(m.group(0))
        if x >= 0 and y >= 0:
            return x, y

    for m in _COORD_RE.finditer(text):
        x = int(round(float(m.group(1))))
        y = int(round(float(m.group(2))))
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            return x, y
    return -1, -1

def _is_inside(x: int, y: int, gt: Iterable) -> bool:
    gt = list(gt)
    if not gt:
        return False
    if isinstance(gt[0], (list, tuple)):
        xx = _clip_0_1000(x)
        yy = _clip_0_1000(y)
        for box in gt:
            x0, y0, x1, y1 = map(float, box[:4])
            if x0 <= xx <= x1 and y0 <= yy <= y1:
                return True
        return False

    x0, y0, x1, y1 = map(float, gt[:4])
    xx = _clip_0_1000(x)
    yy = _clip_0_1000(y)
    return x0 <= xx <= x1 and y0 <= yy <= y1

def _print_traj_log(txt: str, x: int, y: int, gt, reward: float) -> None:
    if not _LOG_TRAJ:
        return
    hit = "✓" if reward >= 1.0 else "✗"
    coord_str = f"({x},{y})" if x >= 0 else "PARSE_FAIL"
    think_m = _GROUNDING_THINK_RE.search(txt)
    thinking = think_m.group(1).strip() if think_m else txt.strip()
    thinking = thinking.replace("\n", " ")
    if _LOG_THINK_MAX > 0 and len(thinking) > _LOG_THINK_MAX:
        thinking = thinking[:_LOG_THINK_MAX] + "…"
    print(f"[TRAJ {hit}] pred={coord_str}  gt={gt}", flush=True)
    print(f"  think: {thinking}", flush=True)

def click_reward(data_source, solution_str, ground_truth, extra_info=None):
    txt = (solution_str or "").strip()
    _uid        = str((extra_info or {}).get("uid", ""))
    _img_path   = str((extra_info or {}).get("path", ""))
    _full_prompt = str((extra_info or {}).get("full_prompt", ""))
    if _REWARD_STRICT_FORMAT:
        fmt_ok = _FORMAT_RE.fullmatch(txt) is not None
        if not fmt_ok:
            _print_traj_log(txt, -1, -1, ground_truth, 0.0)
            _SAMPLE_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                   full_prompt=_full_prompt)
            _ALL_SAMPLES_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                        full_prompt=_full_prompt)
            _STATS.update(0.0, fmt_ok=False, parse_fail=False, text_len=len(txt),
                          uid=_uid, img_path=_img_path, gt=ground_truth)
            return 0.0
        x, y = _extract_xy(txt)
        parse_fail = x < 0 or y < 0
        if parse_fail:
            _print_traj_log(txt, -1, -1, ground_truth, 0.0)
            _SAMPLE_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                   full_prompt=_full_prompt)
            _ALL_SAMPLES_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                        full_prompt=_full_prompt)
            _STATS.update(0.0, fmt_ok=True, parse_fail=True, text_len=len(txt),
                          uid=_uid, img_path=_img_path, gt=ground_truth)
            return 0.0
    else:
        x, y = _extract_xy_relaxed(txt)
        fmt_ok = x >= 0 and y >= 0
        parse_fail = not fmt_ok
        if parse_fail:
            _print_traj_log(txt, -1, -1, ground_truth, 0.0)
            _SAMPLE_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                   full_prompt=_full_prompt)
            _ALL_SAMPLES_PRINTER.record(_uid, _img_path, ground_truth, txt, -1, -1, 0.0,
                                        full_prompt=_full_prompt)
            _STATS.update(0.0, fmt_ok=False, parse_fail=True, text_len=len(txt),
                          uid=_uid, img_path=_img_path, gt=ground_truth)
            return 0.0

    reward = 1.0 if _is_inside(x, y, ground_truth) else 0.0
    _print_traj_log(txt, x, y, ground_truth, reward)
    _SAMPLE_PRINTER.record(_uid, _img_path, ground_truth, txt, x, y, reward,
                           full_prompt=_full_prompt)
    _ALL_SAMPLES_PRINTER.record(_uid, _img_path, ground_truth, txt, x, y, reward,
                                full_prompt=_full_prompt)
    _STATS.update(reward, fmt_ok=True, parse_fail=parse_fail, text_len=len(txt),
                  uid=_uid, img_path=_img_path, gt=ground_truth,
                  pred_x=x, pred_y=y)
    return reward
