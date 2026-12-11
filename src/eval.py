"""
Evaluation script for zoomOnce training checkpoints.
Supports multiple datasets and can be called during checkpoint saving.
"""
from __future__ import annotations
import os
import sys
import json
import copy
import traceback
import importlib.util
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from itertools import product
from tqdm import tqdm
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _load_module_from_path(module_name: str, file_path: Path):
    """Load a module from an absolute file path to avoid sys.path naming conflicts."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

def _find_eval_utils_root() -> Path:
    """Locate the directory containing eval_utils.py and datasets/data_processing.py.

    Search order:
      1. EVAL_UTILS_DIR env var (explicit override, e.g. when only zoomOnce/ is deployed)
      2. PROJECT_ROOT (3 levels up from this file — works in the full repo checkout)
      3. PROJECT_ROOT.parent (4 levels up — handles nested deployment layouts)
      4. Path(__file__).parent.parent (zoomOnce/ root — for collocated copies)
    """
    _this = Path(__file__).resolve()
    _candidates = []

    _env_override = os.environ.get("EVAL_UTILS_DIR", "").strip()
    if _env_override:
        _candidates.append(Path(_env_override))

    _candidates += [
        _this.parent.parent.parent,
        _this.parent.parent.parent.parent,
        _this.parent.parent,
    ]

    for _root in _candidates:
        if (_root / "eval_utils.py").exists() and (_root / "datasets" / "data_processing.py").exists():
            return _root

    return _this.parent.parent.parent

try:
    _eval_root = _find_eval_utils_root()
    if str(_eval_root) not in sys.path:
        sys.path.insert(0, str(_eval_root))

    _eval_utils_path = _eval_root / "eval_utils.py"
    _eval_utils = _load_module_from_path("_zoomonce_eval_utils", _eval_utils_path)
    evaluate_fine_grained = _eval_utils.evaluate_fine_grained
    evaluate_seeclick_paper_style = _eval_utils.evaluate_seeclick_paper_style
    evaluate_leaderboard_simple_style = _eval_utils.evaluate_leaderboard_simple_style
    evaluate_leaderboard_detailed_style = _eval_utils.evaluate_leaderboard_detailed_style
    evaluate_overall = _eval_utils.evaluate_overall
    eval_sample_positive_gt = _eval_utils.eval_sample_positive_gt
    eval_sample_negative_gt = _eval_utils.eval_sample_negative_gt
    evaluate_osworld_g_buckets = _eval_utils.evaluate_osworld_g_buckets
    evaluate_ui_vision_categories = _eval_utils.evaluate_ui_vision_categories

    _data_proc_path = _eval_root / "datasets" / "data_processing.py"
    _data_proc = _load_module_from_path("_zoomonce_data_processing", _data_proc_path)
    json_to_tasks = _data_proc.json_to_tasks

    try:
        from src.data.data_processor import _build_messages_from_messages
    except ImportError:
        _dp_path = Path(__file__).resolve().parent / "data" / "data_processor.py"
        _dp_mod = _load_module_from_path("src.data.data_processor", _dp_path)
        _build_messages_from_messages = _dp_mod._build_messages_from_messages
except Exception as e:
    print(f"Warning: Could not import evaluation utilities: {type(e).__name__}: {e}")
    print("Evaluation will not be available. Make sure eval_utils.py, datasets/data_processing.py, and src.data.data_processor are accessible.")
    print(f"  PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"  Tip: set EVAL_UTILS_DIR=/path/to/dir/containing/eval_utils.py to override search")
    print(f"  eval_utils.py exists: {(PROJECT_ROOT / 'eval_utils.py').exists()}")
    print(f"  datasets/data_processing.py exists: {(PROJECT_ROOT / 'datasets' / 'data_processing.py').exists()}")
    print(f"  sys.path = {sys.path}")
    print(f"Full traceback:\n{traceback.format_exc()}")
    raise

DATASET_IMG_PATHS = {
    "screenspot_pro": "",
    "ui_vision": "",
    "screenspot_v2": "",
    "I2E": "",
    "MMBench": "",
    "showclick": "",
    "os_g_refine": "",
    "os_g": "",
}
BASE_DIR = PROJECT_ROOT
DATASET_TEST_PATHS = {
    "screenspot_pro": f"{BASE_DIR}/datasets/data/annotations",
    "ui_vision": f"{BASE_DIR}/datasets/ui_vision_data/annotations",
    "screenspot_v2": f"{BASE_DIR}/datasets/screenspot_v2_data/pro_format_data",
    "I2E": f"{BASE_DIR}/datasets/I2E",
    "MMBench": f"{BASE_DIR}/datasets/MMbench",
    "showclick": f"{BASE_DIR}/datasets/showclick",
    "os_g_refine": f"{BASE_DIR}/datasets/osworld-g/sspro_format",
    "os_g": f"{BASE_DIR}/datasets/osworld-g/sspro_format_ori",
}

_ZOOMONCE_ROOT = Path(__file__).parent.parent
_SSPRO_CANDIDATES = [
    _ZOOMONCE_ROOT / "ScreenSpot-Pro-GUI-Grounding",
    _ZOOMONCE_ROOT.parent / "ScreenSpot-Pro-GUI-Grounding",
]
for _sspro in _SSPRO_CANDIDATES:
    if (_sspro / "osworld-g" / "sspro_format_ori").is_dir():
        DATASET_TEST_PATHS["screenspot_pro"] = str(_sspro / "data" / "annotations")
        DATASET_TEST_PATHS["ui_vision"]       = str(_sspro / "ui_vision_data" / "annotations")
        DATASET_TEST_PATHS["screenspot_v2"]   = str(_sspro / "screenspot_v2_data" / "pro_format_data")
        DATASET_TEST_PATHS["os_g_refine"]     = str(_sspro / "osworld-g" / "sspro_format")
        DATASET_TEST_PATHS["os_g"]            = str(_sspro / "osworld-g" / "sspro_format_ori")
        break

def _apply_benchmark_env_overrides() -> None:
    """When set, align with merge_rl_ckpts / cluster: BENCHMARK_<NAME>_IMGS and BENCHMARK_<NAME>_TEST."""
    for name in list(DATASET_IMG_PATHS.keys()):
        k = name.upper().replace("-", "_")
        img = os.environ.get(f"BENCHMARK_{k}_IMGS")
        if img and str(img).strip():
            DATASET_IMG_PATHS[name] = str(img).strip()
        ann = os.environ.get(f"BENCHMARK_{k}_TEST")
        if ann and str(ann).strip():
            DATASET_TEST_PATHS[name] = str(ann).strip()

_apply_benchmark_env_overrides()
DATASET_PIXEL_BUDGETS: Dict[str, Tuple[int, int]] = {
    "screenspot_pro":  (10_485_760, 12_845_056),
    "screenspot_v2":   (4_194_304,  12_845_056),
    "ui_vision":       (4_194_304,  12_845_056),
    "os_g":            (4_194_304,  12_845_056),
    "os_g_refine":     (6_553_600,  12_845_056),
}

def _apply_dataset_pixel_budget_env_overrides() -> None:
    """Override per-dataset (min, max) via env BUDGET_<NAME>_MIN / BUDGET_<NAME>_MAX."""
    for name in list(DATASET_PIXEL_BUDGETS.keys()):
        k = name.upper().replace("-", "_")
        mn, mx = DATASET_PIXEL_BUDGETS[name]
        mn_env = os.environ.get(f"BUDGET_{k}_MIN")
        mx_env = os.environ.get(f"BUDGET_{k}_MAX")
        if mn_env and mn_env.strip().isdigit():
            mn = int(mn_env)
        if mx_env and mx_env.strip().isdigit():
            mx = int(mx_env)
        DATASET_PIXEL_BUDGETS[name] = (mn, mx)

_apply_dataset_pixel_budget_env_overrides()

def _pixel_budget_enabled() -> bool:
    return os.environ.get("EVAL_PER_DATASET_PIXELS", "1").strip().lower() not in ("0", "false", "no", "off")

def _apply_dataset_pixel_budget(
    model,
    dataset_name: str,
    global_defaults: Tuple[int, int],
) -> Optional[Tuple[int, int]]:
    """Set image_processor.{min,max}_pixels for the upcoming dataset.

    If the dataset has a tuned budget in DATASET_PIXEL_BUDGETS, apply it.
    Otherwise restore ``global_defaults`` (the values set at model load via
    eval_only.py's --min_pixels / --max_pixels / --min_factor / --max_factor).
    Returns the (min, max) pair actually applied, or ``None`` if budgeting is
    disabled or no image_processor is reachable.
    """
    if not _pixel_budget_enabled():
        return None
    ip = getattr(getattr(model, "processor", None), "image_processor", None)
    if ip is None:
        return None
    mn, mx = DATASET_PIXEL_BUDGETS.get(dataset_name, global_defaults)
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = int(mn)
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = int(mx)
    return (int(mn), int(mx))

DEFAULT_INSTRUCTION_STYLES = ["instruction"]
DEFAULT_LANGUAGES = ["en"]
DEFAULT_GT_TYPES = ["positive"]

DEFAULT_EVAL_SYSTEM_PROMPT = (
    "You are a GUI grounding agent. \n\n"
    "## Task\n"
    "Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.\n"
    "First, you should carefully examine the screenshot and analyze the user's instructions, "
    " translate the user's instruction into a effective reasoning process, and then provide the final coordinate.\n\n"
    "## Output Format\n"
    "Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:\n\n"
    "<grounding_think>\n"
    "...\n"
    "</grounding_think>\n"
    "<answer>\n"
    "{\"coordinate\": [x,y]}\n"
    "</answer>\n\n"
    "## Input Instruction\n"
)

QWEN_TOOL_CALL_SYSTEM_PROMPT = (
    "\n\n# Tools\n\n"
    "\n\nYou may call one or more functions to assist with the user query.\n\n"
    "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n\n"
    "<tools>\n"
    "{\"type\": \"function\", \"function\": {\"name\": \"computer_use\", \"description\": "
    "\"Use a mouse and keyboard to interact with a computer, and take screenshots.\\n"
    "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. "
    "You must click on desktop icons to start applications.\\n"
    "* Some applications may take time to start or process actions, so you may need to wait and take "
    "successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window "
    "doesn't open, try wait and taking another screenshot.\\n"
    "* The screen's resolution is 1000x1000.\\n"
    "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a "
    "screenshot to determine the coordinates of the element before moving the cursor.\\n"
    "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting "
    "your cursor position so that the tip of the cursor visually falls on the element that you want to click.\\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. "
    "Don't click boxes on their edges.\", \"parameters\": {\"properties\": {\"action\": {\"description\": "
    "\"The action to perform. The available actions are:\\n"
    "* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\\n"
    "* `type`: Type a string of text on the keyboard.\\n"
    "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\\n"
    "* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\\n"
    "* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.\\n"
    "* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen "
    "(simulated as double-click since it's the closest action).\\n"
    "* `scroll`: Performs a scroll of the mouse scroll wheel.\\n"
    "* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).\\n"
    "* `wait`: Wait specified seconds for the change to happen.\\n"
    "* `terminate`: Terminate the current task and report its completion status.\\n"
    "* `answer`: Answer a question.\", "
    "\"enum\": [\"key\", \"type\", \"mouse_move\", \"left_click\", \"left_click_drag\", \"right_click\", "
    "\"middle_click\", \"double_click\", \"triple_click\", \"scroll\", \"hscroll\", \"wait\", \"terminate\", \"answer\"], "
    "\"type\": \"string\"}, \"keys\": {\"description\": \"Required only by `action=key`.\", \"type\": \"array\"}, "
    "\"text\": {\"description\": \"Required only by `action=type` and `action=answer`.\", \"type\": \"string\"}, "
    "\"coordinate\": {\"description\": \"(x, y): The x (pixels from the left edge) and y (pixels from the top edge) "
    "coordinates to move the mouse to.\", \"type\": \"array\"}, "
    "\"pixels\": {\"description\": \"The amount of scrolling to perform. Positive values scroll up, negative values "
    "scroll down. Required only by `action=scroll` and `action=hscroll`.\", \"type\": \"number\"}, "
    "\"time\": {\"description\": \"The seconds to wait. Required only by `action=wait`.\", \"type\": \"number\"}, "
    "\"status\": {\"description\": \"The status of the task. Required only by `action=terminate`.\", "
    "\"type\": \"string\", \"enum\": [\"success\", \"failure\"]}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n"
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call>\n"
)

LIANGYU_COMBINE_SYSTEM_PROMPT = (
    "You are a GUI grounding agent. \n"
    "## Task\n"
    "Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.\n"
    "First, you should carefully examine the screenshot and analyze the user's instructions,  translate the user's instruction into a effective reasoning process, and then provide the final coordinate.\n"
    "## Output Format\n"
    "Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:\n"
    "<grounding_think>...</grounding_think>\n"
    "<answer>\n"
    "{\"coordinate\": [x,y]}\n"
    "</answer>\n"
    "## Input instruction\n"
)

_SYSTEM_PROMPT_PRESETS = {
    "grounding_think":   DEFAULT_EVAL_SYSTEM_PROMPT,
    "liangyu_combine":   LIANGYU_COMBINE_SYSTEM_PROMPT,
}

def resolve_system_prompt(style: str, is_zoomin: bool) -> str:
    """Resolve --system_prompt_style → actual system prompt text.

    style ∈ {auto, grounding_think, liangyu_combine} (case-insensitive).
    "auto"  → grounding_think (for both zoomin and pure Qwen3-VL checkpoints).
              Use LIANGYU_COMBINE_MODE=1 / --system_prompt_style liangyu_combine
              when evaluating LiangYu's qwen3_combine checkpoints.
    EVAL_SYSTEM_PROMPT env still takes priority over preset (set inside EvalModel).
    """
    s = (style or "auto").strip().lower()
    if s == "auto":
        s = "grounding_think"
    if s not in _SYSTEM_PROMPT_PRESETS:
        raise ValueError(
            f"system_prompt_style must be auto / grounding_think / liangyu_combine (got {style!r})"
        )
    return _SYSTEM_PROMPT_PRESETS[s]

LIANGYU_OSG_DATASETS = {"os_g", "os_g_refine"}

LIANGYU_GUIDE_TEXT = (
    '<tool_call>\n{"name": "computer_use", "arguments": '
    '{"action": "left_click", "coordinate": ['
)
_LIANGYU_SCREENSPOT_TOOL_TEMPLATE = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name_for_human": "computer_use", "name": "computer_use", '
    '"description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\\n'
    "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. "
    "You must click on desktop icons to start applications.\\n"
    "* Some applications may take time to start or process actions, so you may need to wait and take "
    "successive screenshots to see the results of your actions. E.g. if you click on Firefox and a "
    "window doesn't open, try wait and taking another screenshot.\\n"
    "* The screen's resolution is {{screen_width}}x{{screen_height}}.\\n"
    "* Whenever you intend to move the cursor to click on an element like an icon, you should consult "
    "a screenshot to determine the coordinates of the element before moving the cursor.\\n"
    "* If you tried clicking on a program or link but it failed to load, even after waiting, try "
    "adjusting your cursor position so that the tip of the cursor visually falls on the element that "
    "you want to click.\\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the "
    'element. Don\'t click boxes on their edges unless asked.", "parameters": {"properties": '
    '{"action": {"description": "The action to perform. The available actions are:\\n'
    "* `key`: Performs key down presses on the arguments passed in order, then performs key releases "
    "in reverse order.\\n"
    "* `type`: Type a string of text on the keyboard.\\n"
    "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\\n"
    "* `left_click`: Click the left mouse button.\\n"
    "* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the "
    "screen.\\n"
    "* `right_click`: Click the right mouse button.\\n"
    "* `middle_click`: Click the middle mouse button.\\n"
    "* `double_click`: Double-click the left mouse button.\\n"
    "* `scroll`: Performs a scroll of the mouse scroll wheel.\\n"
    "* `wait`: Wait specified seconds for the change to happen.\\n"
    '* `terminate`: Terminate the current task and report its completion status.", '
    '"enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", '
    '"middle_click", "double_click", "scroll", "wait", "terminate"], "type": "string"}, '
    '"keys": {"description": "Required only by `action=key`.", "type": "array"}, '
    '"text": {"description": "Required only by `action=type`.", "type": "string"}, '
    '"coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the '
    "top edge) coordinates to move the mouse to. Required only by `action=mouse_move` and "
    '`action=left_click_drag`.", "type": "array"}, '
    '"pixels": {"description": "The amount of scrolling to perform. Positive values scroll up, '
    'negative values scroll down. Required only by `action=scroll`.", "type": "number"}, '
    '"time": {"description": "The seconds to wait. Required only by `action=wait`.", '
    '"type": "number"}, '
    '"status": {"description": "The status of the task. Required only by `action=terminate`.", '
    '"type": "string", "enum": ["success", "failure"]}}, '
    '"required": ["action"], "type": "object"}, '
    '"args_format": "Format the arguments as a JSON object."}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)

def _liangyu_screenspot_system_blocks(screen_width: int, screen_height: int) -> List[Dict[str, str]]:
    """Build the two-block system content for screenspot/screenspot_v2/ui_vision/screenspot_pro.

    Returns a *list* of {"type": "text", "text": ...} dicts exactly as
    get_qwen2_5vl_prompt_msg does — the "You are a helpful assistant." preamble
    is a separate text block, not concatenated into the tool spec.  Qwen's chat
    template renders multiple text blocks by concatenation, so the final system
    message reads "You are a helpful assistant.\\n\\n# Tools\\n\\n..."
    """
    tool_text = (_LIANGYU_SCREENSPOT_TOOL_TEMPLATE
                 .replace("{{screen_width}}", str(int(screen_width)))
                 .replace("{{screen_height}}", str(int(screen_height))))
    return [
        {"type": "text", "text": "You are a helpful assistant."},
        {"type": "text", "text": tool_text},
    ]

_LIANGYU_OSG_FN_CALL_TEMPLATE = (
    "You are a helpful assistant.\n\n"
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    "{tool_descs}\n"
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n'
    "</tool_call>\n\n"
    "Additionally, if you think the task is infeasible (e.g., the task is not related to the "
    'image), return <tool_call>\\n{{"name": "computer_use", "arguments": {{"action": "wait", '
    '"time": 10}}}}\\n</tool_call>\n'
)

def _liangyu_osg_tool_descs(screen_width: int, screen_height: int) -> str:
    """Serialize ComputerUse.function exactly the way qwen_agent's BaseTool does.

    LiangYu's OS-G script imports the ComputerUse class from agent_function_call.py
    and serializes computer_use.function via json.dumps.  qwen_agent's BaseTool
    constructs `.function` from the class' description/parameters; the resulting
    JSON has fields {"type":"function", "function":{"name", "description",
    "parameters"}}.  We hand-build the equivalent dict here so eval doesn't
    have a hard dependency on qwen_agent being installed.
    """
    description = (
        "Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
        "* This is an interface to a desktop GUI. You do not have access to a terminal or "
        "applications menu. You must click on desktop icons to start applications.\n"
        "* Some applications may take time to start or process actions, so you may need to "
        "wait and take successive screenshots to see the results of your actions. E.g. if you "
        "click on Firefox and a window doesn't open, try wait and taking another screenshot.\n"
        f"* The screen's resolution is {int(screen_width)}x{int(screen_height)}.\n"
        "* Whenever you intend to move the cursor to click on an element like an icon, you "
        "should consult a screenshot to determine the coordinates of the element before "
        "moving the cursor.\n"
        "* If you tried clicking on a program or link but it failed to load, even after "
        "waiting, try adjusting your cursor position so that the tip of the cursor visually "
        "falls on the element that you want to click.\n"
        "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center "
        "of the element. Don't click boxes on their edges unless asked."
    )
    action_desc = (
        "The action to perform. The available actions are:\n"
        "* `key`: Performs key down presses on the arguments passed in order, then performs "
        "key releases in reverse order.\n"
        "* `type`: Type a string of text on the keyboard.\n"
        "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n"
        "* `left_click`: Click the left mouse button.\n"
        "* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate "
        "on the screen.\n"
        "* `right_click`: Click the right mouse button.\n"
        "* `middle_click`: Click the middle mouse button.\n"
        "* `double_click`: Double-click the left mouse button.\n"
        "* `scroll`: Performs a scroll of the mouse scroll wheel.\n"
        "* `wait`: Wait specified seconds for the change to happen.\n"
        "* `terminate`: Terminate the current task and report its completion status."
    )
    parameters = {
        "properties": {
            "action": {
                "description": action_desc,
                "enum": [
                    "key", "type", "mouse_move", "left_click", "left_click_drag",
                    "right_click", "middle_click", "double_click", "scroll", "wait", "terminate",
                ],
                "type": "string",
            },
            "keys": {"description": "Required only by `action=key`.", "type": "array"},
            "text": {"description": "Required only by `action=type`.", "type": "string"},
            "coordinate": {
                "description": (
                    "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) "
                    "coordinates to move the mouse to. Required only by `action=mouse_move` "
                    "and `action=left_click_drag`."
                ),
                "type": "array",
            },
            "pixels": {
                "description": (
                    "The amount of scrolling to perform. Positive values scroll up, negative "
                    "values scroll down. Required only by `action=scroll`."
                ),
                "type": "number",
            },
            "time": {
                "description": "The seconds to wait. Required only by `action=wait`.",
                "type": "number",
            },
            "status": {
                "description": "The status of the task. Required only by `action=terminate`.",
                "type": "string",
                "enum": ["success", "failure"],
            },
        },
        "required": ["action"],
        "type": "object",
    }
    fn_obj = {
        "type": "function",
        "function": {
            "name": "computer_use",
            "description": description,
            "parameters": parameters,
        },
    }
    return json.dumps(fn_obj, ensure_ascii=False)

def _liangyu_osg_system_text(screen_width: int, screen_height: int) -> str:
    """Build OS-G system prompt = FN_CALL_TEMPLATE.format(tool_descs=...)."""
    return _LIANGYU_OSG_FN_CALL_TEMPLATE.format(
        tool_descs=_liangyu_osg_tool_descs(screen_width, screen_height)
    )

def build_liangyu_messages(
    image_path: str,
    instruction: str,
    screen_width: int,
    screen_height: int,
    dataset_name: str,
    magic_prompt: bool = False,
) -> List[Dict[str, Any]]:
    """Return the [system, user] message list LiangYu feeds to apply_chat_template.

    For OS-G datasets the user prompt is ALWAYS magic-wrapped ("via mouse click
    or wait: ...") regardless of the magic_prompt flag — that's by design in
    qwen25_vllm_osworld_g.py and we mirror it exactly.  For screenspot family
    the magic_prompt flag controls whether the "by clicking using `left_click`
    function" wrapper is applied.
    """
    is_osg = dataset_name in LIANGYU_OSG_DATASETS

    if is_osg:
        system_content = [
            {"type": "text", "text": _liangyu_osg_system_text(screen_width, screen_height)}
        ]
        user_text = (
            f"Please complete the following tasks via mouse click or wait: {instruction}"
        )
    else:
        system_content = _liangyu_screenspot_system_blocks(screen_width, screen_height)
        if magic_prompt:
            user_text = (
                "Please complete the following tasks by clicking using "
                f"`left_click` function: {instruction}"
            )
        else:
            user_text = instruction

    return [
        {"role": "system", "content": system_content},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": user_text},
            ],
        },
    ]

def parse_liangyu_response(
    raw_response: str,
    resized_width: int,
    resized_height: int,
    dataset_name: str = "",
) -> Dict[str, Any]:
    """Parse model output using LiangYu's exact (split → json.loads) rules.

    Two extra behaviours vs the existing parse_answer_response:
    1. Normalizes coordinates by (resized_width, resized_height) — matches the
       "screen resolution is {W}x{H}" claim in the system prompt.  Dividing by
       1000.0 (our legacy default) is only correct if the model was trained
       with a fixed 1000x1000 convention; LiangYu trains/evals with dynamic
       resolution, so /1000 is a guaranteed-wrong −5~15pp.
    2. action=="wait" → point=[-1.0, -1.0].  Combined with our OS-G refusal
       scoring (point<0 ⇒ refusal correct) this lets the model legitimately
       refuse on refusal samples.  Without this trigger, OS-G refusal recall
       is 0 for tool_call-trained models.

    Caller is expected to pass `raw_response = guide_text + model_output`
    truncated at the last '}' (LiangYu's exact recipe in qwen2_5vl.py:228-230).
    """
    result: Dict[str, Any] = {
        "result": "positive",
        "format": "x1y1x2y2",
        "raw_response": raw_response,
        "bbox": None,
        "point": None,
    }
    try:
        parts = raw_response.split('<tool_call>\n')
        if len(parts) >= 2:
            body = parts[1].split('\n</tool_call>')[0]
        else:
            body = raw_response.split('\n</tool_call>')[0]
        action = json.loads(body)

        action_type = action.get("arguments", {}).get("action", "")
        if action_type == "wait":
            result["point"] = [-1.0, -1.0]
            result["format"] = "wait"
            return result

        coords = action["arguments"]["coordinate"]
        if len(coords) == 2:
            point_x, point_y = float(coords[0]), float(coords[1])
        elif len(coords) == 4:
            x1, y1, x2, y2 = (float(c) for c in coords)
            point_x = (x1 + x2) / 2.0
            point_y = (y1 + y2) / 2.0
        else:
            return result
        if resized_width > 0 and resized_height > 0:
            result["point"] = [point_x / float(resized_width), point_y / float(resized_height)]
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return result

def _extract_coords_from_json(json_str: str):
    """Try to extract [x, y] from a JSON string with 'coordinate' or 'arguments.coordinate' key."""
    import json as _json
    deficit = json_str.count('{') - json_str.count('}')
    if deficit > 0:
        json_str = json_str + '}' * deficit
    try:
        data = _json.loads(json_str)
    except _json.JSONDecodeError:
        return None
    coords = data.get('coordinate')
    if coords is None and isinstance(data.get('arguments'), dict):
        coords = data['arguments'].get('coordinate')
    if not isinstance(coords, list) or len(coords) not in (2, 4):
        return None
    if len(coords) == 2:
        return float(coords[0]), float(coords[1])
    return float(coords[0] + coords[2]) / 2, float(coords[1] + coords[3]) / 2

def parse_answer_response(response: str) -> Dict[str, Any]:
    """Robust multi-format coordinate parser.

    Handles (in priority order):
      1. <answer>{"coordinate": [x,y]}</answer>           — trained format
      2. <tool_call>{"arguments":{"coordinate":[x,y]}}</tool_call> — base-model tool-call format
      3. Any JSON blob containing "coordinate" key         — bare JSON fallback
      4. Regex: first pair of integers in [x, y] range    — last-resort pattern match

    Works at Step 0 (base model, no format prior) and after training,
    so no guide_text forcing is needed.
    """
    result_dict: Dict[str, Any] = {
        "result": "positive",
        "format": "xy",
        "raw_response": response,
        "bbox": None,
        "point": None,
    }

    def _set_point(x, y):
        result_dict["point"] = [float(x) / 1000.0, float(y) / 1000.0]

    if '<answer>' in response:
        a_start = response.find('<answer>') + len('<answer>')
        a_end = response.find('</answer>', a_start)
        segment = response[a_start:a_end].strip() if a_end != -1 else response[a_start:].strip()
        brace = segment.find('{')
        if brace != -1:
            xy = _extract_coords_from_json(segment[brace:segment.rfind('}') + 1] if '}' in segment else segment[brace:])
            if xy:
                _set_point(*xy)
                return result_dict

    if '<tool_call>' in response:
        tc_start = response.find('<tool_call>') + len('<tool_call>')
        tc_end = response.find('</tool_call>', tc_start)
        segment = response[tc_start:tc_end].strip() if tc_end != -1 else response[tc_start:].strip()
        brace = segment.find('{')
        if brace != -1:
            xy = _extract_coords_from_json(segment[brace:])
            if xy:
                _set_point(*xy)
                return result_dict

    import re as _re
    for m in _re.finditer(r'\{[^{}]*"coordinate"[^{}]*\}', response):
        xy = _extract_coords_from_json(m.group())
        if xy:
            _set_point(*xy)
            return result_dict

    for m in _re.finditer(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]', response):
        x, y = int(m.group(1)), int(m.group(2))
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            _set_point(x, y)
            return result_dict

    return result_dict

class EvalModel:
    """Wrapper for model inference during evaluation."""

    def __init__(self, model, processor, tokenizer, is_zoomin=False, use_demo_format=False,
                 system_prompt: Optional[str] = None,
                 system_prompt_style: str = "auto",
                 max_new_tokens: int = 256,
                 print_samples: int = 0,
                 liangyu_mode: bool = False,
                 magic_prompt: bool = False,
                 use_guide_text: bool = True,
                 text_before_image: bool = False,
                 two_stage_zoom: bool = False):
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.is_zoomin = is_zoomin
        self.liangyu_mode = bool(liangyu_mode)
        self.magic_prompt = bool(magic_prompt)
        self.use_guide_text = bool(use_guide_text)
        self._text_before_image = bool(text_before_image)
        _two_stage_zoom_env = os.environ.get("EVAL_TWO_STAGE_ZOOM", "").strip().lower()
        if not bool(two_stage_zoom) and _two_stage_zoom_env in ("1", "true", "yes", "y", "on"):
            two_stage_zoom = True
        self.two_stage_zoom = bool(two_stage_zoom)
        self._current_dataset_name: str = ""
        self.use_demo_format = use_demo_format
        self._debug_messages_limit = int(os.environ.get("EVAL_DEBUG_MESSAGES", "0") or "0")
        self._debug_messages_count = 0
        self._force_base_generate = os.environ.get("EVAL_FORCE_BASE_GENERATE", "0") == "1"
        _ps_env = os.environ.get("EVAL_PRINT_SAMPLES", "").strip()
        self._print_samples_limit = int(print_samples) if int(print_samples) > 0 else (
            int(_ps_env) if _ps_env.isdigit() else 0
        )
        self._print_samples_count = 0
        self._print_only_rank0 = os.environ.get("EVAL_PRINT_SAMPLES_ALL_RANKS", "0") != "1"
        self._max_new_tokens = max(1, int(max_new_tokens))
        if system_prompt is None:
            env_prompt = os.environ.get("EVAL_SYSTEM_PROMPT", "").strip()
            if env_prompt:
                system_prompt = env_prompt
                self._system_prompt_source = "EVAL_SYSTEM_PROMPT env"
            else:
                system_prompt = resolve_system_prompt(system_prompt_style, is_zoomin)
                _resolved = (
                    "grounding_think" if system_prompt is DEFAULT_EVAL_SYSTEM_PROMPT
                    else "liangyu_combine" if system_prompt is LIANGYU_COMBINE_SYSTEM_PROMPT
                    else "custom"
                )
                self._system_prompt_source = (
                    f"preset(style={system_prompt_style},is_zoomin={is_zoomin}) → {_resolved}"
                )
        else:
            self._system_prompt_source = "explicit kwarg"
        self.system_prompt = system_prompt or None
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[EvalModel] system_prompt source: {self._system_prompt_source}; "
                f"len={len(self.system_prompt or '')} chars",
                flush=True,
            )
            if self.liangyu_mode:
                print(
                    f"[EvalModel] LIANGYU MODE ENABLED — replicating "
                    f"ScreenSpot-Pro-GUI-Grounding pipeline 1:1:\n"
                    f"             • static `system_prompt` is IGNORED — per-sample\n"
                    f"               prompt is built with dynamic screen resolution\n"
                    f"             • OS-G datasets use FN_CALL_TEMPLATE with explicit\n"
                    f"               'return wait for infeasible task' instruction\n"
                    f"             • magic_prompt={self.magic_prompt} "
                    f"(always-on for os_g/os_g_refine; for screenspot family\n"
                    f"               only when MAGIC_PROMPT=1 / --magic_prompt)\n"
                    f"             • use_guide_text={self.use_guide_text} "
                    f"(prepend `left_click,coordinate=[` to force action choice)\n"
                    f"             • coordinate normalization: /resized_W /resized_H "
                    f"(NOT /1000.0)",
                    flush=True,
                )
            if self.two_stage_zoom:
                print(
                    f"[EvalModel] TWO-STAGE ZOOM ENABLED — 1:1 port of "
                    f"GUI_Eval/models/qwen3_combine_zoom.py:\n"
                    f"             • trigger: first-pass point parsed AND original "
                    f"image W>256 AND H>256\n"
                    f"             • crop:    centred (W/2 × H/2) box around the "
                    f"first-pass prediction, edge-\n"
                    f"                        clamped with reverse-direction padding\n"
                    f"             • resize:  cropped region is upsampled back to "
                    f"(W, H) before the\n"
                    f"                        second forward pass\n"
                    f"             • inference: same path as first pass "
                    f"({'liangyu_mode' if self.liangyu_mode else 'standard'})\n"
                    f"             • coords:  second-pass [0..1] is mapped back to "
                    f"the original image\n"
                    f"                        via crop_offset + actual_crop_size, "
                    f"then re-normalised\n"
                    f"             • failure modes: invalid sample / second-pass "
                    f"parse fail → fall\n"
                    f"                        back to first-pass result silently "
                    f"(non-fatal)",
                    flush=True,
                )
        self.model.eval()

        _tok = getattr(processor, 'tokenizer', None) or tokenizer
        _eos_ids: set = set()
        for _tok_str in ("<|im_end|>", "<|endoftext|>"):
            _tid = _tok.convert_tokens_to_ids(_tok_str)
            if _tid not in (_tok.unk_token_id, None, -1):
                _eos_ids.add(int(_tid))
        self._eos_token_ids: list = sorted(_eos_ids)

        from transformers import GenerationConfig
        base_model = model.model if is_zoomin and hasattr(model, 'model') else model
        model_config = getattr(base_model, 'config', None)
        if model_config is None:
            raise AttributeError(f"Model {type(base_model)} has no 'config' attribute")

        model_path = None
        if hasattr(model_config, 'name_or_path') and model_config.name_or_path:
            model_path = model_config.name_or_path
        elif hasattr(model_config, '_name_or_path') and model_config._name_or_path:
            model_path = model_config._name_or_path

        gen_cfg = None
        if model_path:
            try:
                gen_cfg = GenerationConfig.from_pretrained(
                    model_path, trust_remote_code=True
                ).to_dict()
            except Exception as e:
                print(f"Warning: Cannot load generation_config from {model_path}: {e}")

        if gen_cfg is None:
            gen_cfg = GenerationConfig.from_model_config(model_config).to_dict()

        gen_cfg.update({
            "max_new_tokens": 512,
            "do_sample": False,
            "enable_thinking": False,
            "eos_token_id": getattr(model_config, 'eos_token_id', None),
            "pad_token_id": getattr(model_config, 'pad_token_id', None),
        })
        for key in ['temperature', 'top_p', 'top_k']:
            gen_cfg.pop(key, None)

        final_gen_cfg = GenerationConfig(**gen_cfg)
        _old_cfg = getattr(base_model, "generation_config", None)
        _orig_hash = getattr(_old_cfg, "_original_object_hash", None) if _old_cfg is not None else None
        if _orig_hash is None:
            try:
                _orig_hash = hash(final_gen_cfg)
            except TypeError:
                _orig_hash = id(final_gen_cfg)
        final_gen_cfg._original_object_hash = _orig_hash
        base_model.generation_config = final_gen_cfg

        _inner = None
        if hasattr(base_model, "peft_config"):
            try:
                _inner = base_model.base_model.model
            except AttributeError:
                pass
        elif hasattr(base_model, "base_model") and hasattr(base_model.base_model, "model"):
            _inner = base_model.base_model.model
        if _inner is not None and _inner is not base_model:
            _inner.generation_config = final_gen_cfg
            print(
                f"[EvalModel] Propagated generation_config to inner {type(_inner).__name__} "
                f"(do_sample={final_gen_cfg.do_sample}, max_new_tokens={final_gen_cfg.max_new_tokens})",
                flush=True,
            )

    def _ensure_user_has_image_placeholder(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensure user message contains <image> placeholder for chat template."""
        fixed = []
        user_fixed = False
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user" or user_fixed:
                fixed.append(msg)
                continue
            content = msg.get("content")
            if isinstance(content, str):
                if "<image>" not in content:
                    content = f"{content}\n<image>".strip()
                fixed.append({**msg, "content": content})
            elif isinstance(content, list):
                text_parts = []
                for it in content:
                    if isinstance(it, dict) and it.get("type") == "text":
                        t = it.get("text")
                        if isinstance(t, str) and t:
                            text_parts.append(t)
                text = "".join(text_parts).strip()
                if "<image>" not in text:
                    text = f"{text}\n<image>".strip()
                fixed.append({**msg, "content": text})
            else:
                fixed.append(msg)
            user_fixed = True
        return fixed

    def _reset_zoomin_cache(self) -> None:
        """Clear zoomin cache to avoid stale training-state leakage into eval."""
        if not self.is_zoomin:
            return
        zc = getattr(self.model, "_zoomin_cache", None)
        if zc is None and hasattr(self.model, "model"):
            zc = getattr(self.model.model, "_zoomin_cache", None)
        if zc is None:
            return
        zc.batch_info = None
        zc.roi_lm_idx = []
        zc.roi_patch_idx = []
        zc.debug = []
        zc._tmp_image_grid_thw = None
        zc._tmp_image_nums = None
        zc.pre_groups = None
        zc.pre_lens = None

    def _build_messages(self, image_path: str, instruction: str, raw_item: Optional[Dict] = None) -> List[Dict]:
        """Build messages using the same logic as training."""
        if raw_item is not None:
            base_path = Path(image_path).parent if isinstance(image_path, str) else Path(".")
            messages = _build_messages_from_messages(raw_item, base_path)
        elif isinstance(image_path, str):
            if self._text_before_image:
                instr_text = (instruction or "").strip()
                user_content = []
                if instr_text:
                    user_content.append({"type": "text", "text": instr_text + "\n"})
                user_content.append({"type": "image", "image": image_path})
            else:
                user_text = instruction or ""
                if "<image>" not in user_text:
                    user_text = f"{user_text}\n<image>".strip()

                parts = [p for p in user_text.split("<image>") if p is not None]
                text_joined = "".join(parts).strip()
                user_content = [{"type": "image", "image": image_path}]
                if text_joined:
                    user_content.append({"type": "text", "text": text_joined})
            messages = [{
                "role": "user",
                "content": user_content
            }]
        else:
            raise ValueError("For standard format, image_path must be a string path")

        if self.system_prompt:
            has_system = any(isinstance(m, dict) and m.get("role") == "system" for m in messages)
            if not has_system:
                messages = [{"role": "system", "content": self.system_prompt}] + messages

        if self._debug_messages_limit > 0 and self._debug_messages_count < self._debug_messages_limit:
            try:
                import json as _json
                print(f"[EVAL_DEBUG_MESSAGES] idx={self._debug_messages_count} image_path={image_path}")
                print(_json.dumps(messages, ensure_ascii=True, indent=2))
            except Exception as e:
                print(f"[EVAL_DEBUG_MESSAGES] Failed to dump messages: {e}")
            self._debug_messages_count += 1

        return messages

    def _generate_from_text(self, text_input: str, image: Image.Image,
                            max_new_tokens: int, sample_id: Optional[str] = None,
                            _stats: Optional[Dict[str, Any]] = None) -> str:
        """Tokenize text_input + image, run generate, return decoded response string.

        Returns empty string on any exception (OOM, CUDA error, etc.).

        When `_stats` is supplied (mutable dict), the following keys are
        written into it so the caller can roll up timing / cost telemetry:
          - input_tokens         : prompt length in tokens (post-tokenisation)
          - output_tokens        : newly generated tokens (excludes prompt)
          - image_pixels         : W*H of the PIL image (pre-processor)
          - image_size           : [W, H] of the PIL image
          - preprocess_ms        : processor(text+image) wall time
          - generate_ms          : model.generate wall time (CUDA-sync'd via
                                   the inplace device transfer above)
          - decode_ms            : processor.decode wall time
          - total_ms             : entire helper end-to-end (preprocess +
                                   generate + decode + device transfer)
          - max_new_tokens       : the budget passed in
          - error                : exception class name on failure (omitted on
                                   success). When set, *_tokens are 0.
        """
        import time
        func_start = time.time()
        if _stats is not None:
            _stats["max_new_tokens"] = int(max_new_tokens)
            _stats["image_size"] = [int(image.width), int(image.height)]
            _stats["image_pixels"] = int(image.width) * int(image.height)
        try:
            pp_start = time.time()
            inputs = self.processor(text=[text_input], images=[image], padding=True, return_tensors="pt")
            base_model = self.model.model if self.is_zoomin and hasattr(self.model, 'model') else self.model
            device = next(base_model.parameters()).device
            for k, v in list(inputs.items()):
                if torch.is_tensor(v):
                    inputs[k] = v.to(device)
            pp_time = time.time() - pp_start
            if _stats is not None:
                _stats["preprocess_ms"] = round(pp_time * 1000.0, 3)
                _stats["input_tokens"] = int(inputs.input_ids.shape[1])
            gen_start = time.time()
            _eos_kwarg = {"eos_token_id": self._eos_token_ids} if self._eos_token_ids else {}
            with torch.no_grad():
                if self.is_zoomin and hasattr(self.model, "model") and self._force_base_generate:
                    generated_ids = self.model.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **_eos_kwarg)
                else:
                    generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **_eos_kwarg)
            gen_time = time.time() - gen_start
            if gen_time > 20.0 and sample_id:
                print(f"[Inference SLOW] Sample {sample_id} took {gen_time:.1f}s", flush=True)
            trimmed = generated_ids[0][inputs.input_ids.shape[1]:]
            dec_start = time.time()
            response = self.processor.decode(trimmed, skip_special_tokens=False)
            dec_time = time.time() - dec_start
            self._last_roi_debug = None
            if self.is_zoomin:
                try:
                    _w = self.model
                    _dbg_list = getattr(_w, "_last_prefill_debug", None)
                    if not _dbg_list and hasattr(_w, "model"):
                        _dbg_list = getattr(_w.model, "_last_prefill_debug", None)
                    if _dbg_list:
                        _d0 = _dbg_list[0]
                        _rbs = _d0.get("roi_bboxes") or []
                        self._last_roi_debug = {
                            "roi_bboxes": [
                                [int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])]
                                for rb in _rbs
                            ],
                            "mh": int(_d0.get("mh", 0) or 0),
                            "mw": int(_d0.get("mw", 0) or 0),
                        }
                except Exception:
                    self._last_roi_debug = None
            self._last_slot_cos = None
            if self.is_zoomin:
                try:
                    _w = self.model
                    _zc = getattr(_w, "_zoomin_cache", None)
                    if _zc is None and hasattr(_w, "model"):
                        _zc = getattr(_w.model, "_zoomin_cache", None)
                    _aux = list(getattr(_zc, "slot_aux_list", []) or [])
                    _per_layer = []
                    _all_cos = []
                    _attn_per_layer = []
                    _attn_all = []
                    for _e in _aux:
                        _zf = _e.get("z_focus"); _zx = _e.get("z_ctx")
                        if _zf is not None and _zx is not None:
                            _c = torch.nn.functional.cosine_similarity(
                                _zf.float(), _zx.float(), dim=-1
                            ).flatten()
                            _per_layer.append(float(_c.mean().item()))
                            _all_cos.append(_c.detach())
                        _sa = _e.get("slot_attn")
                        if _sa is not None and _sa.ndim == 3 and _sa.size(1) == 2:
                            _ac = torch.nn.functional.cosine_similarity(
                                _sa[:, 0, :].float(), _sa[:, 1, :].float(), dim=-1
                            ).flatten()
                            _attn_per_layer.append(float(_ac.mean().item()))
                            _attn_all.append(_ac.detach())
                    if _all_cos:
                        _cat = torch.cat(_all_cos)
                        _acat = torch.cat(_attn_all) if _attn_all else None
                        self._last_slot_cos = {
                            "per_layer": _per_layer,
                            "mean": float(_cat.mean().item()),
                            "abs_mean": float(_cat.abs().mean().item()),
                            "n_pos": int(_cat.numel()),
                            "attn_per_layer": _attn_per_layer,
                            "attn_mean": (float(_acat.mean().item()) if _acat is not None else None),
                        }
                except Exception:
                    self._last_slot_cos = None
            if _stats is not None:
                _stats["generate_ms"] = round(gen_time * 1000.0, 3)
                _stats["decode_ms"] = round(dec_time * 1000.0, 3)
                _stats["output_tokens"] = int(trimmed.shape[0])
                _stats["total_ms"] = round((time.time() - func_start) * 1000.0, 3)
            del inputs, generated_ids, trimmed
            return response
        except torch.cuda.OutOfMemoryError as oom_e:
            print(f"[OOM] max_new_tokens={max_new_tokens} sample={sample_id}: {oom_e}", flush=True)
            torch.cuda.empty_cache()
            if _stats is not None:
                _stats.setdefault("input_tokens", 0)
                _stats.setdefault("output_tokens", 0)
                _stats["error"] = "OutOfMemoryError"
                _stats["total_ms"] = round((time.time() - func_start) * 1000.0, 3)
            return ""
        except Exception as e:
            print(f"[GenerateError] max_new_tokens={max_new_tokens} sample={sample_id}: {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
            if _stats is not None:
                _stats.setdefault("input_tokens", 0)
                _stats.setdefault("output_tokens", 0)
                _stats["error"] = type(e).__name__
                _stats["total_ms"] = round((time.time() - func_start) * 1000.0, 3)
            return ""

    def _build_text_input(self, messages: List[Dict]) -> str:
        """Apply chat template with enable_thinking=False and ensure image placeholder is present."""
        kwargs = {"enable_thinking": False}
        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        if "<|vision_start|>" not in text_input and "<image>" not in text_input:
            fallback_messages = self._ensure_user_has_image_placeholder(messages)
            text_input = self.processor.apply_chat_template(
                fallback_messages, tokenize=False, add_generation_prompt=True, **kwargs
            )
        return text_input

    def _run_inference(self, messages: List[Dict], image: Image.Image, sample_id: Optional[str] = None,
                       _io_record: Optional[Dict[str, Any]] = None,
                       _stats: Optional[Dict[str, Any]] = None) -> str:
        """Run single-pass inference using the training-aligned system prompt.

        enable_thinking=False → skips Qwen3's native <think> block so the model
        outputs <grounding_think>+<answer> directly, matching the training format.

        If _io_record is provided (mutable dict), text_input is recorded into it so
        the caller can pretty-print the full sample I/O after parsing.
        """
        text_input = self._build_text_input(messages)
        if _io_record is not None:
            _io_record["text_input"] = text_input

        if not hasattr(self, '_eval_input_print_count'):
            self._eval_input_print_count = 0
        _print_input = os.environ.get("PRINT_MODEL_INPUT", "0") == "1"
        _print_max = int(os.environ.get("PRINT_MODEL_INPUT_MAX", "3"))
        if _print_input and self._eval_input_print_count < _print_max:
            self._eval_input_print_count += 1
            print(f"\n{'='*80}", flush=True)
            print(f"[EVAL INPUT] sample #{self._eval_input_print_count} | id={sample_id}", flush=True)
            print(f"{'='*80}", flush=True)
            print(text_input, flush=True)
            print(f"{'='*80}\n", flush=True)

        return self._generate_from_text(
            text_input, image, max_new_tokens=self._max_new_tokens, sample_id=sample_id,
            _stats=_stats,
        )

    def _maybe_print_full_io(self,
                             sample_id: Optional[str],
                             image_path: str,
                             instruction: str,
                             text_input: str,
                             raw_response: str,
                             parsed: Dict[str, Any]) -> None:
        """Dump the first N (sample → model input → raw output → parsed point) records
        so the user can eyeball whether prompt / output format / coordinate space are
        aligned with the model's training distribution.

        Controlled by --print_samples (CLI) or EVAL_PRINT_SAMPLES env (default 0).
        By default only rank 0 prints (EVAL_PRINT_SAMPLES_ALL_RANKS=1 to override).
        """
        if self._print_samples_limit <= 0:
            return
        if self._print_samples_count >= self._print_samples_limit:
            return
        if self._print_only_rank0 and int(os.environ.get("RANK", "0")) != 0:
            return

        self._print_samples_count += 1
        n = self._print_samples_count
        total = self._print_samples_limit
        bar = "═" * 90
        print(f"\n{bar}", flush=True)
        print(f"║ [EVAL SAMPLE {n}/{total}] id={sample_id}", flush=True)
        print(f"║ image_path : {image_path}", flush=True)
        print(f"║ instruction: {instruction!r}", flush=True)
        if self.liangyu_mode:
            _ds = self._current_dataset_name or "(unset)"
            _osg = _ds in LIANGYU_OSG_DATASETS
            print(
                f"║ sys_prompt : LIANGYU_MODE (built per-sample for dataset={_ds},"
                f" template={'os_g_FN_CALL' if _osg else 'screenspot_tool_spec'},"
                f" magic={self.magic_prompt}, guide_text={self.use_guide_text})",
                flush=True,
            )
        else:
            print(f"║ sys_prompt : {self._system_prompt_source}", flush=True)
        print(f"║ is_zoomin  : {self.is_zoomin}", flush=True)
        print(bar, flush=True)
        print(f"───── MODEL INPUT (apply_chat_template output, fed to processor) ─────", flush=True)
        print(text_input, flush=True)
        print(f"───── RAW MODEL OUTPUT ───────────────────────────────────────────────", flush=True)
        print(raw_response if raw_response else "(empty)", flush=True)
        print(f"───── PARSED RESULT ──────────────────────────────────────────────────", flush=True)
        pt = parsed.get("point")
        if pt is None:
            print(f"  point      : None  (parse_answer_response returned no coordinate)", flush=True)
        else:
            print(f"  point (norm 0-1): [{pt[0]:.4f}, {pt[1]:.4f}]", flush=True)
        print(f"  format     : {parsed.get('format')}", flush=True)
        print(f"  result     : {parsed.get('result')}", flush=True)
        print(f"{bar}\n", flush=True)

    def set_current_dataset(self, dataset_name: str) -> None:
        """Tell EvalModel which dataset is about to be evaluated.

        Only consulted in liangyu_mode — _liangyu_one_pass uses this to switch
        between the OS-G FN_CALL prompt and the screenspot tool-spec prompt.
        Safe to call in non-liangyu mode (no-op effect on inference).
        """
        self._current_dataset_name = str(dataset_name or "")

    def _liangyu_one_pass(self, instruction: str, image: Image.Image,
                          image_path: str,
                          sample_id: Optional[str] = None,
                          _is_zoom_second_pass: bool = False,
                          _pass_stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """LiangYu-mode single forward pass — 1:1 port of CustomQwen2_5VL_VLLM_Model.

        Accepts an already-opened PIL image (caller is responsible for open/close),
        so the same helper can be reused by the two-stage zoom second pass (which
        feeds a cropped+resized PIL, not a file path).

        Per-sample sequence (matches qwen2_5vl.py:296-362 and qwen25_vllm_osworld_g.py
        :115-176 line-for-line, modulo HF generate ↔ vLLM generate swap):
          1. smart_resize(h, w, factor=patch*merge, min_pixels, max_pixels) — same
             call the image_processor would make internally, but invoked up-front
             so we can stamp (resized_w, resized_h) into the prompt.
          2. Build messages with dataset-specific template (OS-G vs screenspot).
          3. apply_chat_template → text_input.
          4. Optionally append guide_text = `<tool_call>\\n{"name":"computer_use",
             "arguments":{"action":"left_click","coordinate":[`.  This is the
             single most impactful alignment knob — it eliminates the entire
             `mouse_move` / freeform-text failure mode.
          5. Run HF generate (do_sample=False ≡ vLLM temperature=0.0 greedy).
          6. Prepend guide_text back to the raw output, truncate at last `}`.
          7. Parse via parse_liangyu_response (json.loads on split('<tool_call>\\n')[1]).

        image_path is used purely for the message template placeholder and for
        debug logs — it does NOT have to point to the same bytes as `image`
        (and is intentionally not re-opened here).
        """
        from qwen_vl_utils import smart_resize

        ip = self.processor.image_processor
        patch = int(getattr(ip, "patch_size", 16))
        merge = int(getattr(ip, "merge_size", 2))
        factor = patch * merge
        min_px = int(getattr(ip, "min_pixels", 28 * 28))
        max_px = int(getattr(ip, "max_pixels", 12_845_056))
        resized_h, resized_w = smart_resize(
            image.height, image.width,
            factor=factor, min_pixels=min_px, max_pixels=max_px,
        )

        dataset_name = self._current_dataset_name or ""
        messages = build_liangyu_messages(
            image_path if isinstance(image_path, str) else "<image>",
            instruction or "",
            screen_width=resized_w,
            screen_height=resized_h,
            dataset_name=dataset_name,
            magic_prompt=self.magic_prompt,
        )

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        if self.use_guide_text:
            text_input = text_input + LIANGYU_GUIDE_TEXT

        _io_record: Dict[str, Any] = {"text_input": text_input}

        if not hasattr(self, '_eval_input_print_count'):
            self._eval_input_print_count = 0
        _print_input = os.environ.get("PRINT_MODEL_INPUT", "0") == "1"
        _print_max = int(os.environ.get("PRINT_MODEL_INPUT_MAX", "3"))
        if _print_input and self._eval_input_print_count < _print_max:
            self._eval_input_print_count += 1
            _pass_tag = "LiangYu/ZOOM2" if _is_zoom_second_pass else "LiangYu"
            print(f"\n{'='*80}", flush=True)
            print(f"[EVAL INPUT-{_pass_tag}] sample #{self._eval_input_print_count} "
                  f"| id={sample_id} | dataset={dataset_name} "
                  f"| resized={resized_w}x{resized_h}", flush=True)
            print(f"{'='*80}", flush=True)
            print(text_input, flush=True)
            print(f"{'='*80}\n", flush=True)

        model_output = self._generate_from_text(
            text_input, image,
            max_new_tokens=self._max_new_tokens,
            sample_id=sample_id,
            _stats=_pass_stats,
        )
        if _pass_stats is not None:
            _pass_stats["resized_size"] = [int(resized_w), int(resized_h)]
            _pass_stats["resized_pixels"] = int(resized_w) * int(resized_h)
            _pass_stats["dataset_name"] = dataset_name
            _pass_stats["mode"] = "liangyu"

        if self.use_guide_text:
            raw_response = LIANGYU_GUIDE_TEXT + model_output
        else:
            raw_response = model_output
        cut = raw_response.rfind('}')
        raw_for_parse = raw_response[:cut + 1] if cut != -1 else raw_response

        parsed = parse_liangyu_response(
            raw_for_parse, resized_w, resized_h, dataset_name=dataset_name
        )
        parsed["raw_response"] = raw_response

        if not _is_zoom_second_pass:
            try:
                self._maybe_print_full_io(
                    sample_id=sample_id or "unknown",
                    image_path=image_path if isinstance(image_path, str) else "(PIL.Image)",
                    instruction=instruction or "",
                    text_input=_io_record.get("text_input", ""),
                    raw_response=raw_response,
                    parsed=parsed,
                )
            except Exception as _pe:
                print(f"[EvalModel:LiangYu] _maybe_print_full_io error (non-fatal): {_pe}",
                      flush=True)

        return parsed

    def _standard_one_pass(self, instruction: str, image: Image.Image,
                           image_path: str,
                           messages: Optional[List[Dict]] = None,
                           raw_item: Optional[Dict] = None,
                           sample_id: Optional[str] = None,
                           _is_zoom_second_pass: bool = False,
                           _pass_stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Standard (non-liangyu) single forward pass on an already-opened PIL.

        Caller is responsible for opening/closing `image`.  `image_path` is
        only used for the `_build_messages` placeholder (Qwen3-VL chat template
        only inspects the *presence* of the image entry, not its bytes — the
        actual pixels reach the model via `_generate_from_text(... image=...)`).
        That makes this helper safe to call with a cropped PIL while keeping
        the original `image_path` string for templating, which is exactly what
        the two-stage zoom second pass needs.
        """
        if messages is None:
            messages = self._build_messages(image_path, instruction, raw_item)

        _io_record: Dict[str, Any] = {}
        response = self._run_inference(
            messages, image, sample_id=sample_id, _io_record=_io_record,
            _stats=_pass_stats,
        )
        parsed = parse_answer_response(response)
        if _pass_stats is not None:
            _pass_stats["mode"] = "standard"

        if not _is_zoom_second_pass:
            try:
                self._maybe_print_full_io(
                    sample_id=sample_id or "unknown",
                    image_path=image_path if isinstance(image_path, str) else "(PIL.Image)",
                    instruction=instruction or "",
                    text_input=_io_record.get("text_input", ""),
                    raw_response=response,
                    parsed=parsed,
                )
            except Exception as _pe:
                print(f"[EvalModel] _maybe_print_full_io error (non-fatal): {_pe}", flush=True)

        return parsed

    def _two_stage_zoom_second_pass(self,
                                    instruction: str,
                                    image_path,
                                    original_image: Image.Image,
                                    parsed_first: Dict[str, Any],
                                    messages: Optional[List[Dict]] = None,
                                    raw_item: Optional[Dict] = None,
                                    sample_id: Optional[str] = None,
                                    ) -> Optional[Dict[str, Any]]:
        """Optional second-pass zoom-in, 1:1 port of LiangYu's qwen3_combine_zoom.

        Mirrors GUI_Eval/models/qwen3_combine_zoom.py:199-321 line-for-line:
          - Trigger only when the first pass returned a usable point AND the
            original image is > 256 px on both sides.
          - Crop a (W/2 × H/2) window centered on the first-pass prediction,
            with edge-clamping and reverse-direction padding so the crop
            actually reaches the target size whenever possible.
          - Resize the crop back to the original (W, H) so the model receives
            "high-res input" the second time.
          - Re-run the *same* inference path (liangyu or standard) on the
            zoomed PIL.
          - Map the second-pass coordinate back to the original image frame
            using the recorded crop offset + the *actual* crop size.

        Returns:
          A new parsed dict (with `point` in original-image normalised coords
          and a `zoom_in_success=True` marker) on success, or None when the
          sample doesn't qualify / the second pass failed to parse.  Callers
          should fall back to `parsed_first` when this returns None.
        """
        first_point = parsed_first.get("point") if isinstance(parsed_first, dict) else None
        if first_point is None:
            return None
        try:
            if float(first_point[0]) < 0.0 or float(first_point[1]) < 0.0:
                return None
        except (TypeError, ValueError, IndexError):
            return None
        orig_w, orig_h = original_image.width, original_image.height
        if not (orig_w > 256 and orig_h > 256):
            return None

        pred_cx = int(first_point[0] * orig_w)
        pred_cy = int(first_point[1] * orig_h)

        crop_target_w = orig_w // 2
        crop_target_h = orig_h // 2
        half_w = crop_target_w // 2
        half_h = crop_target_h // 2

        left = max(0, pred_cx - half_w)
        top = max(0, pred_cy - half_h)
        right = min(orig_w, pred_cx + half_w)
        bottom = min(orig_h, pred_cy + half_h)

        if right - left < crop_target_w:
            if left == 0:
                right = min(orig_w, crop_target_w)
            else:
                left = max(0, orig_w - crop_target_w)
        if bottom - top < crop_target_h:
            if top == 0:
                bottom = min(orig_h, crop_target_h)
            else:
                top = max(0, orig_h - crop_target_h)

        actual_crop_w = right - left
        actual_crop_h = bottom - top
        if actual_crop_w <= 0 or actual_crop_h <= 0:
            return None

        cropped_image = original_image.crop((left, top, right, bottom))
        try:
            resized_crop_img = cropped_image.resize((orig_w, orig_h))
        finally:
            try:
                cropped_image.close()
            except Exception:
                pass

        second_stats: Dict[str, Any] = {"pass_index": 2}
        try:
            if self.liangyu_mode and messages is None:
                parsed_second = self._liangyu_one_pass(
                    instruction, resized_crop_img, image_path,
                    sample_id=sample_id, _is_zoom_second_pass=True,
                    _pass_stats=second_stats,
                )
            else:
                parsed_second = self._standard_one_pass(
                    instruction, resized_crop_img, image_path,
                    messages=messages, raw_item=raw_item,
                    sample_id=sample_id, _is_zoom_second_pass=True,
                    _pass_stats=second_stats,
                )
        finally:
            try:
                resized_crop_img.close()
            except Exception:
                pass

        second_point = parsed_second.get("point") if isinstance(parsed_second, dict) else None
        if second_point is None:
            return {
                "_zoom_second_pass_unparseable": True,
                "_second_pass_stats": second_stats,
            }

        norm_x_crop, norm_y_crop = float(second_point[0]), float(second_point[1])
        pixel_x_crop = norm_x_crop * actual_crop_w
        pixel_y_crop = norm_y_crop * actual_crop_h
        final_abs_x = left + pixel_x_crop
        final_abs_y = top + pixel_y_crop
        final_norm_x = final_abs_x / orig_w
        final_norm_y = final_abs_y / orig_h

        merged = dict(parsed_first)
        merged["point"] = [final_norm_x, final_norm_y]
        merged["zoom_in_success"] = True
        merged["zoom_in_crop_offset"] = [int(left), int(top)]
        merged["zoom_in_actual_crop_size"] = [int(actual_crop_w), int(actual_crop_h)]
        merged["raw_response_first_pass"] = parsed_first.get("raw_response", "")
        if isinstance(parsed_second, dict) and parsed_second.get("raw_response") is not None:
            merged["raw_response"] = parsed_second["raw_response"]
        merged["_second_pass_stats"] = second_stats
        return merged

    def ground_only_positive(self, instruction: str, image_path: str,
                             messages: Optional[List[Dict]] = None,
                             raw_item: Optional[Dict] = None,
                             sample_id: Optional[str] = None) -> Dict[str, Any]:
        """Run inference for positive samples.

        sample_id is purely for display in --print_samples dumps; callers that
        don't supply one will see "unknown" in the printout.

        liangyu_mode short-circuit: when enabled AND no caller-supplied
        messages are passed (the common path through run_evaluation), we route
        to _liangyu_one_pass so the prompt/parser exactly mirror LiangYu's
        ScreenSpot-Pro-GUI-Grounding script.  Callers that pass `messages=`
        explicitly (e.g. RL training-time eval with a custom template) keep
        the standard code path so we don't break those workflows.

        two_stage_zoom: when enabled, after the first pass succeeds we run a
        second pass on a centre-cropped + upsampled region around the first
        prediction (LiangYu's qwen3_combine_zoom recipe).  Falls back silently
        to the first-pass result whenever the second pass doesn't qualify or
        fails to parse.
        """
        import time as _time
        sample_start_ms = _time.time()

        image_opened = False
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
            image_opened = True
        else:
            image = image_path

        first_stats: Dict[str, Any] = {"pass_index": 1}
        second_stats: Optional[Dict[str, Any]] = None
        zoom_triggered = False
        zoom_in_success = False

        try:
            if self.liangyu_mode and messages is None:
                parsed = self._liangyu_one_pass(
                    instruction, image, image_path, sample_id=sample_id,
                    _pass_stats=first_stats,
                )
            else:
                parsed = self._standard_one_pass(
                    instruction, image, image_path,
                    messages=messages, raw_item=raw_item, sample_id=sample_id,
                    _pass_stats=first_stats,
                )

            _roi_dbg = getattr(self, "_last_roi_debug", None)
            if isinstance(parsed, dict) and _roi_dbg is not None:
                parsed["roi_bboxes"] = _roi_dbg.get("roi_bboxes")
                parsed["mh"] = _roi_dbg.get("mh")
                parsed["mw"] = _roi_dbg.get("mw")
            _slot_cos = getattr(self, "_last_slot_cos", None)
            if isinstance(parsed, dict) and _slot_cos is not None:
                parsed["slot_cos_mean"] = _slot_cos.get("mean")
                parsed["slot_cos_abs_mean"] = _slot_cos.get("abs_mean")
                parsed["slot_cos_per_layer"] = _slot_cos.get("per_layer")
                parsed["slot_attn_cos_mean"] = _slot_cos.get("attn_mean")
                parsed["slot_attn_cos_per_layer"] = _slot_cos.get("attn_per_layer")

            if self.two_stage_zoom:
                try:
                    zoom_parsed = self._two_stage_zoom_second_pass(
                        instruction=instruction,
                        image_path=image_path,
                        original_image=image,
                        parsed_first=parsed,
                        messages=messages,
                        raw_item=raw_item,
                        sample_id=sample_id,
                    )
                    if zoom_parsed is not None:
                        zoom_triggered = True
                        second_stats = zoom_parsed.pop("_second_pass_stats", None)
                        if zoom_parsed.get("_zoom_second_pass_unparseable"):
                            zoom_in_success = False
                        else:
                            zoom_in_success = bool(zoom_parsed.get("zoom_in_success", False))
                            parsed = zoom_parsed
                except Exception as ze:
                    print(
                        f"[two_stage_zoom] sample={sample_id} second-pass error "
                        f"(keeping first-pass): {type(ze).__name__}: {ze}",
                        flush=True,
                    )

            sample_total_ms = round((_time.time() - sample_start_ms) * 1000.0, 3)
            first_pass_ms = float(first_stats.get("total_ms", 0.0))
            second_pass_ms = float(second_stats.get("total_ms", 0.0)) if second_stats else 0.0

            parsed["timing_first_pass_ms"] = first_pass_ms
            parsed["timing_second_pass_ms"] = second_pass_ms
            parsed["timing_total_ms"] = sample_total_ms
            parsed["timing_generate_first_pass_ms"] = float(first_stats.get("generate_ms", 0.0))
            parsed["timing_generate_second_pass_ms"] = (
                float(second_stats.get("generate_ms", 0.0)) if second_stats else 0.0
            )
            parsed["tokens_first_pass_input"]  = int(first_stats.get("input_tokens", 0))
            parsed["tokens_first_pass_output"] = int(first_stats.get("output_tokens", 0))
            parsed["tokens_second_pass_input"]  = (
                int(second_stats.get("input_tokens", 0)) if second_stats else 0
            )
            parsed["tokens_second_pass_output"] = (
                int(second_stats.get("output_tokens", 0)) if second_stats else 0
            )
            parsed["pixels_first_pass"]  = int(first_stats.get("image_pixels", image.width * image.height))
            parsed["pixels_second_pass"] = (
                int(second_stats.get("image_pixels", 0)) if second_stats else 0
            )
            parsed["zoom_triggered"] = bool(zoom_triggered)
            parsed.setdefault("zoom_in_success", bool(zoom_in_success))

            return parsed
        finally:
            if image_opened and hasattr(image, 'close'):
                image.close()

    def ground_allow_negative(self, instruction: str, image_path: str,
                              messages: Optional[List[Dict]] = None,
                              raw_item: Optional[Dict] = None,
                              sample_id: Optional[str] = None) -> Dict[str, Any]:
        """Run inference for negative samples."""
        return self.ground_only_positive(instruction, image_path, messages, raw_item, sample_id=sample_id)

def load_dataset_tasks(
    dataset_name: str,
    task: str = "all",
    inst_style: str = "instruction",
    language: str = "en",
    gt_type: str = "positive",
    use_demo_format: bool = False,
) -> List[Dict[str, Any]]:
    """Load and prepare tasks for a specific dataset."""
    debug_load = os.environ.get("EVAL_DEBUG_LOAD", "0") == "1"
    def _is_rank0_env() -> bool:
        for k in ("RANK", "SLURM_PROCID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "ACCELERATE_PROCESS_INDEX"):
            v = os.environ.get(k)
            if v is not None and str(v).strip() != "":
                try:
                    return int(v) == 0
                except Exception:
                    return False
        return True
    debug_print = debug_load and _is_rank0_env()

    test_path = DATASET_TEST_PATHS.get(dataset_name)
    if not test_path or not os.path.exists(test_path):
        raise ValueError(f"Dataset {dataset_name} not found at {test_path}")

    task_files = [f for f in os.listdir(test_path) if f.endswith(".json")] if task == "all" else [f"{t}.json" for t in task.split(",")]

    if _is_rank0_env():
        print(f"[load_dataset_tasks] Dataset: {dataset_name}")
        print(f"[load_dataset_tasks]   Test path: {test_path}")
        print(f"[load_dataset_tasks]   Path exists: {os.path.exists(test_path)}")
        print(f"[load_dataset_tasks]   Task filter: {task}")
        print(f"[load_dataset_tasks]   Found {len(task_files)} task files: {task_files[:10]}{'...' if len(task_files) > 10 else ''}")

    tasks_to_run = []
    inst_styles = DEFAULT_INSTRUCTION_STYLES if inst_style == "all" else [inst_style]
    languages = DEFAULT_LANGUAGES if language == "all" else [language]
    gt_types = DEFAULT_GT_TYPES if gt_type == "all" else [gt_type]

    if _is_rank0_env():
        print(f"[load_dataset_tasks]   inst_styles: {inst_styles}, languages: {languages}, gt_types: {gt_types}")

    def _looks_like_demo(task_data: Any) -> bool:
        if not isinstance(task_data, list) or not task_data:
            return False
        sample = task_data[0]
        return isinstance(sample, dict) and any(k in sample for k in ("messages", "images", "image"))

    for task_file in task_files:
        task_path = os.path.join(test_path, task_file)
        if not os.path.exists(task_path):
            continue

        if use_demo_format:
            with open(task_path, 'r', encoding='utf-8') as f:
                task_data = json.load(f)
            use_demo_for_file = _looks_like_demo(task_data)
            if not use_demo_for_file:
                task_data = json_to_tasks(task_path)
        else:
            task_data = json_to_tasks(task_path)
            use_demo_for_file = False

        if _is_rank0_env():
            file_sample_count = len(task_data) if isinstance(task_data, list) else 0
            print(f"[load_dataset_tasks]     {task_file}: {file_sample_count} samples (demo_format={use_demo_for_file})")

        task_filename = os.path.splitext(task_file)[0]

        for inst_style, lang, gt, task_instance in product(inst_styles, languages, gt_types, task_data):
            task_instance = copy.deepcopy(task_instance)

            if use_demo_for_file:
                messages = task_instance.get("messages", [])
                instruction = ""
                for msg in messages:
                    if msg.get("role") == "user":
                        instruction = msg.get("content", "").replace("<image>", "").strip()
                        break

                image_size = task_instance.get("image_size", [])
                img_size = image_size[0] if image_size and isinstance(image_size[0], list) else (image_size if image_size else [0, 0])

                task_instance.update({
                    "task_filename": task_filename,
                    "gt_type": gt,
                    "instruction_style": inst_style,
                    "language": lang,
                    "dataset_name": dataset_name,
                    "prompt_to_evaluate": instruction,
                    "messages": messages,
                    "img_size": img_size,
                    "_use_demo_format": True,
                })
            else:
                task_instance.update({
                    "task_filename": task_filename,
                    "gt_type": gt,
                    "instruction_style": inst_style,
                    "language": lang,
                    "dataset_name": dataset_name,
                    "_use_demo_format": False,
                })

                if lang == "cn":
                    if inst_style != 'instruction' or gt != 'positive':
                        continue
                    task_instance["prompt_to_evaluate"] = task_instance.get("instruction_cn", task_instance.get("instruction", ""))
                else:
                    task_instance["prompt_to_evaluate"] = task_instance.get("instruction", "")

            tasks_to_run.append(task_instance)

    if _is_rank0_env():
        print(f"[load_dataset_tasks]   TOTAL tasks to run after filtering: {len(tasks_to_run)}")
        print(f"[load_dataset_tasks]   Expansion factor: {len(inst_styles)} inst_styles × {len(languages)} languages × {len(gt_types)} gt_types = {len(inst_styles)*len(languages)*len(gt_types)}x")
        if len(tasks_to_run) == 0:
            print(f"[load_dataset_tasks]   ⚠️ WARNING: No tasks loaded! This will cause evaluation to show all zeros.")
            print(f"[load_dataset_tasks]   Check: 1) Are .json files present? 2) Are files non-empty? 3) Are filters too strict?")

    return tasks_to_run

def _get_image_path(sample: Dict, img_path: str, use_demo_format: bool) -> Optional[str]:
    """Extract image path from sample."""
    if use_demo_format:
        images = sample.get("images")
        if images is None:
            images = sample.get("image")
        image_path = None
        if isinstance(images, list) and images:
            image_path = images[0]
        elif isinstance(images, str):
            image_path = images
        if image_path:
            if os.path.isabs(image_path):
                return image_path
            return os.path.join(img_path, image_path)
        original_path = sample.get("_original_img_path")
        if original_path and os.path.exists(original_path):
            return original_path
        img_filename = sample.get("img_filename", "")
        if img_filename:
            return os.path.join(img_path, img_filename)
        image_path = sample.get("image_path", "")
        return os.path.join(img_path, image_path) if image_path else None
    else:
        original_path = sample.get("_original_img_path")
        if original_path and os.path.exists(original_path):
            return original_path
        img_filename = sample.get("img_filename", "")
        if img_filename:
            return os.path.join(img_path, img_filename)
        image_path = sample.get("image_path", "")
        return os.path.join(img_path, image_path) if image_path else None

def _prepare_raw_item(sample: Dict, use_demo_format: bool) -> Optional[Dict]:
    """Prepare raw item for message building."""
    if use_demo_format:
        messages = sample.get("messages")
        images = sample.get("images")
        image = sample.get("image")
        if messages or images or image:
            return {
                "messages": messages or [],
                "images": images if images is not None else image if image is not None else [],
            }
    return None

def evaluate_dataset(
    model: EvalModel,
    dataset_name: str,
    img_path: str,
    task: str = "all",
    inst_style: str = "instruction",
    language: str = "en",
    gt_type: str = "positive",
    batch_size: int = 100,
    use_demo_format: bool = False,
    accelerator=None,
    sample_timeout: float = 120.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Evaluate a single dataset (supports distributed evaluation).

    Args:
        sample_timeout: Maximum time (seconds) allowed for processing a single sample

    Returns:
        Tuple of (results_list, stats_dict) where stats_dict contains:
        - total_tasks: total number of tasks assigned to this rank
        - successful: number of successfully processed samples
        - skipped: number of skipped/failed samples
        - expected_global_total: expected total across all ranks (for validation)
    """
    import time
    rank_eval = accelerator.process_index if accelerator else 0
    is_main = (rank_eval == 0)

    rank_str = f"[Rank {rank_eval}]" if accelerator else ""

    if hasattr(model, "set_current_dataset"):
        model.set_current_dataset(dataset_name)

    dataset_timeout = float(os.environ.get("EVAL_DATASET_TIMEOUT", "480"))
    eval_start_time = time.time()

    if is_main:
        print(f"Loading tasks for dataset: {dataset_name}")
    load_start = time.time()
    tasks_to_run = load_dataset_tasks(dataset_name, task, inst_style, language, gt_type, use_demo_format=use_demo_format)
    load_elapsed = time.time() - load_start
    total_tasks_all = len(tasks_to_run)

    _sample_limit = int(os.environ.get("EVAL_SAMPLE_LIMIT", "0") or "0")
    if _sample_limit > 0 and total_tasks_all > _sample_limit:
        import random as _rnd
        _seed = int(os.environ.get("EVAL_SAMPLE_SEED", "42") or "42")
        _rng = _rnd.Random(_seed)
        _idx = list(range(total_tasks_all))
        _rng.shuffle(_idx)
        _idx = sorted(_idx[:_sample_limit])
        tasks_to_run = [tasks_to_run[i] for i in _idx]
        if is_main:
            print(
                f"[EVAL_SAMPLE_LIMIT={_sample_limit} seed={_seed}] "
                f"Dataset {dataset_name}: subsampled {len(tasks_to_run)}/{total_tasks_all} tasks.",
                flush=True,
            )

    elapsed = time.time() - eval_start_time
    if elapsed > dataset_timeout:
        print(f"{rank_str} ⚠️ TIMEOUT: Dataset {dataset_name} loading took {elapsed:.1f}s (exceeded {dataset_timeout}s). Skipping evaluation.", flush=True)
        return [], {
            "total_tasks": 0,
            "successful": 0,
            "skipped": 0,
            "expected_global_total": total_tasks_all,
            "timeout": True,
            "partial": True,
        }

    if accelerator is not None and accelerator.num_processes > 1:
        rank = accelerator.process_index
        world_size = accelerator.num_processes
        tasks_to_run = tasks_to_run[rank::world_size]
        if rank == 0:
            print(f"\n{'='*60}")
            print(f"[Distributed Sharding] Dataset: {dataset_name}")
            print(f"  Total tasks (global): {total_tasks_all}")
            print(f"  World size: {world_size} ranks")
            print(f"  Tasks per rank: ~{total_tasks_all // world_size}")
            print(f"  Rank 0 tasks: {len(tasks_to_run)}")
            print(f"  Sharding: tasks[rank::world_size]")
            print(f"{'='*60}\n")
    else:
        if is_main:
            print(f"Loaded {len(tasks_to_run)} tasks (single process mode)")

    total_tasks_local = len(tasks_to_run)
    skipped_count = 0
    successful_count = 0

    print(f"{rank_str} Starting evaluation of {dataset_name}: {total_tasks_local} tasks (load time: {load_elapsed:.1f}s, timeout: {dataset_timeout}s)", flush=True)

    error_reasons = {
        "image_not_found": 0,
        "inference_error": 0,
        "timeout": 0,
        "parse_error": 0,
        "other": 0,
    }

    def create_error_response(gt_type, reason="other"):
        error_reasons[reason] = error_reasons.get(reason, 0) + 1
        base = {"raw_response": "ERROR", "bbox": None, "point": None, "error_reason": reason}
        return {**base, "result": gt_type} if gt_type == "negative" else {**base, "result": "positive", "format": "x1y1x2y2"}

    def process_sample(sample, gt_type):
        """Process a single sample and return response."""
        sample_id = sample.get("sample_id") or sample.get("id", "unknown")
        sample_start = time.time()

        try:
            sample_use_demo = sample.get("_use_demo_format", use_demo_format)
            image_full_path = _get_image_path(sample, img_path, sample_use_demo)
            if not image_full_path or not os.path.exists(image_full_path):
                if not image_full_path:
                    print(f"{rank_str} SKIP: {sample_id} - image path is None", flush=True)
                else:
                    print(f"{rank_str} SKIP: {sample_id} - image not found: {image_full_path}", flush=True)
                return create_error_response(gt_type, reason="image_not_found")

            instruction = sample.get("prompt_to_evaluate", "")
            raw_item = _prepare_raw_item(sample, sample_use_demo)
            method = model.ground_allow_negative if gt_type == "negative" else model.ground_only_positive

            result = method(
                instruction=instruction,
                image_path=image_full_path,
                raw_item=raw_item,
                sample_id=str(sample_id),
            )

            elapsed = time.time() - sample_start
            if elapsed > 30.0:
                print(f"{rank_str} SLOW: sample {sample_id} took {elapsed:.1f}s", flush=True)

            return result

        except TimeoutError as e:
            elapsed = time.time() - sample_start
            print(f"{rank_str} TIMEOUT: sample {sample_id} ({elapsed:.1f}s): {str(e)[:100]}", flush=True)
            return create_error_response(gt_type, reason="timeout")
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            elapsed = time.time() - sample_start
            print(f"{rank_str} PARSE_ERROR: sample {sample_id} ({elapsed:.1f}s): {str(e)[:100]}", flush=True)
            return create_error_response(gt_type, reason="parse_error")
        except Exception as e:
            elapsed = time.time() - sample_start
            error_msg = str(e)
            if "out of memory" in error_msg.lower() or "oom" in error_msg.lower():
                print(f"{rank_str} OOM: sample {sample_id} ({elapsed:.1f}s)", flush=True)
                return create_error_response(gt_type, reason="inference_error")
            else:
                print(f"{rank_str} ERROR: sample {sample_id} ({elapsed:.1f}s): {error_msg[:150]}", flush=True)
                return create_error_response(gt_type, reason="inference_error")

    results = []
    timeout_occurred = False

    elapsed = time.time() - eval_start_time
    if elapsed > dataset_timeout:
        timeout_occurred = True
        print(f"{rank_str} ⚠️ TIMEOUT: Dataset {dataset_name} exceeded {dataset_timeout}s before starting evaluation loop. Skipping.", flush=True)
    else:
        for batch_start in tqdm(range(0, len(tasks_to_run), batch_size), desc=f"Eval {dataset_name}", disable=(not is_main)):
            elapsed = time.time() - eval_start_time
            if elapsed > dataset_timeout:
                timeout_occurred = True
                remaining = len(tasks_to_run) - batch_start
                print(f"{rank_str} ⚠️ TIMEOUT: Dataset {dataset_name} evaluation exceeded {dataset_timeout}s timeout. "
                      f"Processed {batch_start}/{total_tasks_local} tasks, {remaining} remaining. "
                      f"Returning partial results.", flush=True)
                break

            batch_samples = tasks_to_run[batch_start:batch_start + batch_size]

            if batch_start % (batch_size * 10) == 0:
                elapsed = time.time() - eval_start_time
                print(f"{rank_str} Progress: {batch_start}/{total_tasks_local} (elapsed: {elapsed:.1f}s, timeout: {dataset_timeout}s)", flush=True)

            positive_samples = [s for s in batch_samples if s["gt_type"] == "positive"]
            negative_samples = [s for s in batch_samples if s["gt_type"] == "negative"]
            positive_responses = [process_sample(s, "positive") for s in positive_samples]
            negative_responses = [process_sample(s, "negative") for s in negative_samples]

            pos_idx = neg_idx = 0
            for sample in batch_samples:
                gt_type = sample["gt_type"]

                if gt_type == "positive":
                    response = positive_responses[pos_idx]
                    bbox = sample.get("bbox", [])
                    _is_refusal_marker = (
                        isinstance(bbox, (list, tuple))
                        and len(bbox) >= 4
                        and all(v == 0 for v in bbox[:4])
                    )
                    if _is_refusal_marker:
                        pt = response.get("point")
                        if pt is None:
                            correctness = "correct"
                        elif (
                            isinstance(pt, (list, tuple))
                            and len(pt) >= 2
                            and float(pt[0]) < 0
                            and float(pt[1]) < 0
                        ):
                            correctness = "correct"
                        else:
                            correctness = "wrong"
                    else:
                        if bbox and len(bbox) >= 4 and all(0 <= v <= 1 for v in bbox[:4]):
                            sample_for_eval = {"bbox": bbox, "img_size": [1, 1]}
                        else:
                            sample_for_eval = sample
                        correctness = eval_sample_positive_gt(sample_for_eval, response)
                    pos_idx += 1
                else:
                    response = negative_responses[neg_idx]
                    correctness = eval_sample_negative_gt(sample, response)
                    neg_idx += 1

                results.append({
                    "sample_id": sample.get("sample_id") or sample.get("id", "N/A"),
                    "dataset_name": dataset_name,
                    "task_filename": sample.get("task_filename", "N/A"),
                    "img_filename": sample.get("img_filename") or (sample.get("images", [""])[0] if use_demo_format else ""),
                    "instruction": sample.get("prompt_to_evaluate", ""),
                    "gt_type": gt_type,
                    "bbox": sample.get("bbox"),
                    "img_size": sample.get("img_size"),
                    "raw_response": response.get("raw_response"),
                    "predicted_point": response.get("point"),
                    "correctness": correctness,
                    "roi_bboxes": response.get("roi_bboxes"),
                    "mh": response.get("mh"),
                    "mw": response.get("mw"),
                    "slot_cos_mean": response.get("slot_cos_mean"),
                    "slot_cos_abs_mean": response.get("slot_cos_abs_mean"),
                    "slot_cos_per_layer": response.get("slot_cos_per_layer"),
                    "slot_attn_cos_mean": response.get("slot_attn_cos_mean"),
                    "slot_attn_cos_per_layer": response.get("slot_attn_cos_per_layer"),
                    "platform": sample.get("platform"),
                    "application": sample.get("application"),
                    "instruction_style": sample.get("instruction_style", inst_style),
                    "language": sample.get("language", language),
                    "ui_type": sample.get("ui_type"),
                    "timing_first_pass_ms":  response.get("timing_first_pass_ms"),
                    "timing_second_pass_ms": response.get("timing_second_pass_ms"),
                    "timing_total_ms":       response.get("timing_total_ms"),
                    "timing_generate_first_pass_ms":  response.get("timing_generate_first_pass_ms"),
                    "timing_generate_second_pass_ms": response.get("timing_generate_second_pass_ms"),
                    "tokens_first_pass_input":   response.get("tokens_first_pass_input"),
                    "tokens_first_pass_output":  response.get("tokens_first_pass_output"),
                    "tokens_second_pass_input":  response.get("tokens_second_pass_input"),
                    "tokens_second_pass_output": response.get("tokens_second_pass_output"),
                    "pixels_first_pass":  response.get("pixels_first_pass"),
                    "pixels_second_pass": response.get("pixels_second_pass"),
                    "zoom_triggered":    response.get("zoom_triggered"),
                    "zoom_in_success":   response.get("zoom_in_success"),
                    "zoom_in_crop_offset":      response.get("zoom_in_crop_offset"),
                    "zoom_in_actual_crop_size": response.get("zoom_in_actual_crop_size"),
                })

                if response.get("raw_response") == "ERROR":
                    skipped_count += 1
                else:
                    successful_count += 1

    rank = accelerator.process_index if accelerator else 0
    elapsed_total = time.time() - eval_start_time

    if timeout_occurred:
        print(f"[Rank {rank}] {dataset_name}: PARTIAL - {successful_count}/{len(results)} ok, {skipped_count} skip "
              f"(processed {len(results)}/{total_tasks_local} tasks, {elapsed_total:.1f}s, TIMEOUT)", flush=True)
    else:
        print(f"[Rank {rank}] {dataset_name}: {successful_count}/{total_tasks_local} ok, {skipped_count} skip "
              f"(global={total_tasks_all}, elapsed: {elapsed_total:.1f}s)", flush=True)

    if skipped_count > 0 and sum(error_reasons.values()) > 0:
        print(f"[Rank {rank}] {dataset_name} - Error breakdown:", flush=True)
        for reason, count in sorted(error_reasons.items(), key=lambda x: -x[1]):
            if count > 0:
                pct = count / skipped_count * 100 if skipped_count > 0 else 0
                print(f"  - {reason}: {count} ({pct:.1f}%)", flush=True)

    return results, {
        "total_tasks": len(results) if timeout_occurred else total_tasks_local,
        "successful": successful_count,
        "skipped": skipped_count,
        "expected_global_total": total_tasks_all,
        "error_reasons": dict(error_reasons),
        "timeout": timeout_occurred,
        "partial": timeout_occurred,
    }

def evaluate_all_datasets(
    model: EvalModel,
    datasets: List[str],
    task: str,
    inst_style: str,
    language: str,
    gt_type: str,
    batch_size: int,
    use_demo_format: bool = False,
    accelerator=None,
    sample_timeout: float = 120.0,
    gloo_group=None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, int]]]:
    """Evaluate multiple datasets (supports distributed evaluation).

    Args:
        sample_timeout: Maximum time (seconds) allowed for processing a single sample
        gloo_group: Optional pre-created gloo process group for barriers.
            Using gloo instead of NCCL avoids the NCCL watchdog (which kills
            the process after 600s) when EvalModel init takes > 10 minutes on
            some nodes.  Create this group with dist.new_group(backend='gloo')
            BEFORE EvalModel initialization so all ranks are at the same point.

    Returns:
        Tuple of (all_results, all_stats) where:
        - all_results: Dict mapping dataset_name to results list
        - all_stats: Dict mapping dataset_name to stats dict
    """
    import time
    import torch.distributed as dist
    all_results = {}
    all_stats = {}

    rank = accelerator.process_index if accelerator else 0
    is_main = (rank == 0)

    _ip_at_start = getattr(getattr(model, "processor", None), "image_processor", None)
    _global_pixel_defaults: Tuple[int, int] = (
        int(getattr(_ip_at_start, "min_pixels", 65_536)),
        int(getattr(_ip_at_start, "max_pixels", 12_845_056)),
    )
    if is_main and _pixel_budget_enabled():
        budgets_summary = ", ".join(
            f"{n}=({mn:,},{mx:,})" for n, (mn, mx) in DATASET_PIXEL_BUDGETS.items()
        )
        print(
            f"[run_evaluation] per-dataset pixel budgets ENABLED "
            f"(EVAL_PER_DATASET_PIXELS=1): {budgets_summary}",
            flush=True,
        )
        print(
            f"[run_evaluation] datasets not in the table fall back to "
            f"global defaults: min={_global_pixel_defaults[0]:,}, "
            f"max={_global_pixel_defaults[1]:,}",
            flush=True,
        )

    def _barrier(tag: str) -> None:
        """Barrier using gloo group if available, falling back to default (NCCL).

        Gloo is preferred: it is CPU-based and does NOT have the NCCL watchdog
        that kills the process when a collective takes > 600 s.
        """
        if accelerator is None or accelerator.num_processes <= 1:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        rank_str = f"[Rank {accelerator.process_index}]"
        print(f"{rank_str} Entering {tag}...", flush=True)
        try:
            if gloo_group is not None:
                dist.barrier(group=gloo_group)
            else:
                dist.barrier()
            print(f"{rank_str} {tag} passed", flush=True)
        except Exception as barrier_e:
            print(f"{rank_str} ⚠️ {tag} failed: {barrier_e}", flush=True)

    _barrier("pre-evaluation barrier (syncing all ranks)")

    for ds_idx, dataset_name in enumerate(datasets):
        if ds_idx > 0:
            _barrier(f"inter-dataset barrier before {dataset_name}")

        dataset_valid = dataset_name in DATASET_IMG_PATHS
        skip_reason = ""
        if not dataset_valid:
            skip_reason = f"dataset_name '{dataset_name}' not in DATASET_IMG_PATHS"
        else:
            img_path = DATASET_IMG_PATHS[dataset_name]
            if not os.path.exists(img_path):
                dataset_valid = False
                skip_reason = f"image path '{img_path}' does not exist"

        if accelerator is not None and accelerator.num_processes > 1:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                valid_tensor = torch.tensor([1 if dataset_valid else 0], dtype=torch.long)
                try:
                    if gloo_group is not None:
                        dist.all_reduce(valid_tensor, op=dist.ReduceOp.MIN, group=gloo_group)
                    else:
                        valid_tensor_gpu = valid_tensor.to(accelerator.device)
                        dist.all_reduce(valid_tensor_gpu, op=dist.ReduceOp.MIN)
                        valid_tensor = valid_tensor_gpu.cpu()
                except Exception as ar_e:
                    rank_str_ar = f"[Rank {accelerator.process_index}]" if accelerator else ""
                    print(f"{rank_str_ar} ⚠️ Validity all_reduce failed for {dataset_name}: {ar_e}", flush=True)
                dataset_valid = bool(valid_tensor.item())

        if not dataset_valid:
            rank_str = f"[Rank {accelerator.process_index}] " if accelerator else ""
            print(f"{rank_str}⚠️ SKIPPING Dataset {dataset_name}: {skip_reason}", flush=True)
            all_results[dataset_name] = []
            all_stats[dataset_name] = {"total_tasks": 0, "successful": 0, "skipped": 0, "expected_global_total": 0}
            continue

        img_path = DATASET_IMG_PATHS[dataset_name]

        applied_budget = _apply_dataset_pixel_budget(
            model, dataset_name, _global_pixel_defaults,
        )

        if is_main:
            print(f"\n{'='*60}")
            print(f"Evaluating dataset: {dataset_name}")
            if applied_budget is not None:
                _mn, _mx = applied_budget
                _ds_tuned = dataset_name in DATASET_PIXEL_BUDGETS
                _src = "tuned" if _ds_tuned else "global default"
                print(f"  pixel budget [{_src}]: min={_mn:,}  max={_mx:,}")
            print(f"{'='*60}")

        dataset_timeout = float(os.environ.get("EVAL_DATASET_TIMEOUT", "480"))
        rank_str = f"[Rank {accelerator.process_index}] " if accelerator else ""
        dataset_start_time = time.time()

        try:
            results, stats = evaluate_dataset(
                model=model,
                dataset_name=dataset_name,
                img_path=img_path,
                task=task,
                inst_style=inst_style,
                language=language,
                gt_type=gt_type,
                batch_size=batch_size,
                use_demo_format=use_demo_format,
                accelerator=accelerator,
                sample_timeout=sample_timeout,
            )
            all_results[dataset_name] = results
            all_stats[dataset_name] = stats

            elapsed = time.time() - dataset_start_time
            if elapsed > dataset_timeout * 0.8:
                print(f"{rank_str}⚠️ Dataset {dataset_name} took {elapsed:.1f}s (close to timeout {dataset_timeout}s)", flush=True)
            elif elapsed > 300:
                print(f"{rank_str}⚠️ Dataset {dataset_name} took {elapsed:.1f}s (slow)", flush=True)

        except Exception as e:
            elapsed = time.time() - dataset_start_time
            rank_info = f"[Rank {accelerator.process_index}]" if accelerator else ""
            error_msg = str(e)
            if "timeout" in error_msg.lower() or elapsed >= dataset_timeout:
                print(f"{rank_info} ⚠️ TIMEOUT evaluating {dataset_name} after {elapsed:.1f}s: {error_msg[:200]}", flush=True)
                all_results[dataset_name] = []
                all_stats[dataset_name] = {"total_tasks": 0, "successful": 0, "skipped": 0, "timeout": True}
            else:
                print(f"{rank_info} Error evaluating {dataset_name} after {elapsed:.1f}s: {error_msg[:200]}", flush=True)
                traceback.print_exc()
                all_results[dataset_name] = []
                all_stats[dataset_name] = {"total_tasks": 0, "successful": 0, "skipped": 0}

    _barrier("final post-evaluation barrier")

    return all_results, all_stats

def _compute_timing_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Roll up per-sample timing/cost telemetry into a per-dataset summary.

    Designed for direct comparison of zoom vs no-zoom runs.  The two
    headline numbers for "what does zoom cost me" are:
      - extra_wall_time_ms     : sum(timing_second_pass_ms) over the whole
                                  dataset.  This is the raw extra latency the
                                  zoom path added on top of the first pass.
      - relative_compute_overhead : extra_wall_time_ms / sum(first_pass_ms).
                                     Closer to 1.0 → zoom roughly doubles the
                                     per-dataset wall time; 0.0 → no overhead.

    The rest of the keys give you a finer breakdown (per-pass mean / p50 /
    p90 / p99 / max, plus aggregate token & pixel counts as a FLOPs proxy)
    so you can attribute the overhead to "second forward dominates"
    vs "second forward is small but triggers on every sample".

    Robust to:
      - results=[] (returns minimal structure with num_samples=0)
      - mixed runs where some samples carry timing fields and some don't
        (e.g. error paths in evaluate_dataset short-circuit before
        inference, leaving timing_* = None) — those are excluded from
        the percentile / mean computations.
    """
    def _values(key: str, only_if_zoom: bool = False) -> List[float]:
        out: List[float] = []
        for r in results:
            if only_if_zoom and not r.get("zoom_triggered"):
                continue
            v = r.get(key)
            if v is None:
                continue
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                continue
        return out

    def _stats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {
                "count": 0,
                "sum": 0.0, "mean": 0.0,
                "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "min": 0.0,
            }
        s = sorted(vals)
        n = len(s)

        def _pct(p: float) -> float:
            i = max(0, min(n - 1, int(round(p / 100.0 * (n - 1)))))
            return float(s[i])

        return {
            "count": n,
            "sum":  round(sum(s), 3),
            "mean": round(sum(s) / n, 3),
            "p50":  round(_pct(50), 3),
            "p90":  round(_pct(90), 3),
            "p99":  round(_pct(99), 3),
            "max":  round(s[-1], 3),
            "min":  round(s[0], 3),
        }

    num_total = len(results)
    num_with_timing = sum(1 for r in results if r.get("timing_first_pass_ms") is not None)
    num_zoom_triggered = sum(1 for r in results if r.get("zoom_triggered"))
    num_zoom_success = sum(1 for r in results if r.get("zoom_in_success"))

    first_ms = _values("timing_first_pass_ms")
    second_ms = _values("timing_second_pass_ms")
    second_ms_only = _values("timing_second_pass_ms", only_if_zoom=True)
    total_ms = _values("timing_total_ms")
    gen_first_ms = _values("timing_generate_first_pass_ms")
    gen_second_ms = _values("timing_generate_second_pass_ms", only_if_zoom=True)

    out_tok_first = _values("tokens_first_pass_output")
    in_tok_first = _values("tokens_first_pass_input")
    out_tok_second = _values("tokens_second_pass_output", only_if_zoom=True)
    in_tok_second = _values("tokens_second_pass_input", only_if_zoom=True)
    pix_first = _values("pixels_first_pass")
    pix_second = _values("pixels_second_pass", only_if_zoom=True)

    sum_first = sum(first_ms)
    sum_second = sum(second_ms)
    sum_total = sum(total_ms)
    summary: Dict[str, Any] = {
        "num_samples": num_total,
        "num_with_timing": num_with_timing,
        "num_error_or_skipped": num_total - num_with_timing,
        "num_zoom_triggered": num_zoom_triggered,
        "num_zoom_success": num_zoom_success,
        "zoom_trigger_rate": (num_zoom_triggered / num_with_timing) if num_with_timing > 0 else 0.0,
        "zoom_success_rate": (num_zoom_success / num_zoom_triggered) if num_zoom_triggered > 0 else 0.0,
        "wall_time_first_pass_ms_total":  round(sum_first,  3),
        "wall_time_second_pass_ms_total": round(sum_second, 3),
        "wall_time_per_sample_ms_total":  round(sum_total,  3),
        "extra_wall_time_ms": round(sum_second, 3),
        "relative_compute_overhead": (sum_second / sum_first) if sum_first > 0 else 0.0,
        "throughput_samples_per_second_per_rank": (
            (num_with_timing / (sum_total / 1000.0)) if sum_total > 0 else 0.0
        ),
        "timing_first_pass_ms":  _stats(first_ms),
        "timing_second_pass_ms_all": _stats(second_ms),
        "timing_second_pass_ms_zoom_only": _stats(second_ms_only),
        "timing_total_per_sample_ms": _stats(total_ms),
        "generate_first_pass_ms": _stats(gen_first_ms),
        "generate_second_pass_ms_zoom_only": _stats(gen_second_ms),
        "tokens_first_pass_input":  _stats(in_tok_first),
        "tokens_first_pass_output": _stats(out_tok_first),
        "tokens_second_pass_input_zoom_only":  _stats(in_tok_second),
        "tokens_second_pass_output_zoom_only": _stats(out_tok_second),
        "pixels_first_pass":  _stats(pix_first),
        "pixels_second_pass_zoom_only": _stats(pix_second),
        "num_forward_passes_total": int(num_with_timing) + int(num_zoom_triggered),
        "_units": {
            "*_ms": "milliseconds",
            "*_tokens*": "token count (post-tokenizer)",
            "*pixels*": "raw PIL image W*H (pre-smart_resize)",
            "throughput_samples_per_second_per_rank":
                "samples / sum(timing_total_ms) — single-rank effective rate; "
                "multiply by num_ranks for cluster throughput when ranks are "
                "data-parallel and roughly balanced",
            "extra_wall_time_ms":
                "sum(second_pass_ms) — pure additional wall time the zoom path "
                "spent over the no-zoom baseline (= 0 when zoom is off)",
            "relative_compute_overhead":
                "sum(second_pass_ms) / sum(first_pass_ms). 0.0 = zoom off / never "
                "triggered; ≈1.0 = each triggered second pass is roughly as expensive "
                "as the first; >1.0 = second pass is more expensive per sample (e.g. "
                "longer output) than the first.",
        },
    }
    return summary

def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute evaluation metrics for results."""
    result_report = {"details": results, "metrics": {}}

    result_report["metrics"]["fine_grained"] = evaluate_fine_grained(results)
    result_report["metrics"]["seeclick_style"] = evaluate_seeclick_paper_style(results)
    result_report["metrics"]["leaderboard_simple_style"] = evaluate_leaderboard_simple_style(results)
    result_report["metrics"]["leaderboard_detailed_style"] = evaluate_leaderboard_detailed_style(results)
    result_report["metrics"]["overall"] = evaluate_overall(results)
    result_report["metrics"]["timing_summary"] = _compute_timing_summary(results)

    if results:
        first_sample = results[0]
        application = first_sample.get("application", "") or ""
        dataset_name = first_sample.get("dataset_name", "") or ""

        if application and ("osworld" in application.lower() or "os_g" in dataset_name or "os-g" in dataset_name):
            bucket_stats = evaluate_osworld_g_buckets(results)
            if bucket_stats:
                result_report["metrics"]["osworld_g_buckets"] = bucket_stats

        if dataset_name and "ui_vision" in dataset_name.lower():
            category_stats = evaluate_ui_vision_categories(results)
            if category_stats:
                result_report["metrics"]["ui_vision_categories"] = category_stats

    return result_report

def _extract_dataset_metrics(dataset_name, global_counts, dataset_results, metrics):
    """Extract metrics for a dataset from global_counts or gathered results."""
    if global_counts and dataset_name in global_counts:
        gc = global_counts[dataset_name]
        return {
            "total_samples": int(gc.get("num_total", 0)),
            "action_acc": gc.get("num_correct_action", 0) / max(1, gc.get("num_total", 1)),
            "text_acc": gc.get("text_correct", 0) / max(1, gc.get("text_total", 1)),
            "icon_acc": gc.get("icon_correct", 0) / max(1, gc.get("icon_total", 1)),
            "is_global": True
        }
    else:
        overall = metrics.get("metrics", {}).get("overall", {})
        return {
            "total_samples": len(dataset_results),
            "action_acc": overall.get('action_acc', 0),
            "text_acc": overall.get('text_acc', 0),
            "icon_acc": overall.get('icon_acc', 0),
            "is_global": False
        }

def save_eval_results(
    results: Dict[str, List[Dict[str, Any]]],
    output_dir: str,
    global_step: int,
    epoch: int,
    global_counts: Dict[str, Dict[str, int]] = None,
):
    """Save evaluation results to JSON files."""
    os.makedirs(output_dir, exist_ok=True)

    for dataset_name, dataset_results in results.items():
        if (not dataset_results) and (not (global_counts and dataset_name in global_counts)):
            continue

        metrics = compute_metrics(dataset_results) if dataset_results else {"details": [], "metrics": {}}

        if dataset_results:
            per_task = {}
            for item in dataset_results:
                if task_name := item.get("task_filename"):
                    per_task.setdefault(task_name, []).append(item)
            if per_task:
                metrics.setdefault("metrics", {})["per_task_overall"] = {
                    task_name: {**evaluate_overall(task_results), "num_samples": len(task_results)}
                    for task_name, task_results in per_task.items()
                }

        if global_counts and dataset_name in global_counts:
            gc = global_counts[dataset_name]
            if int(gc.get("num_total", 0)) > 0:
                metrics.setdefault("metrics", {})["overall_global"] = {
                    "action_acc": gc["num_correct_action"] / gc["num_total"],
                    "text_acc": gc.get("text_correct", 0) / max(1, gc.get("text_total", 1)),
                    "icon_acc": gc.get("icon_correct", 0) / max(1, gc.get("icon_total", 1)),
                    "num_total": gc["num_total"],
                    "num_correct_action": gc["num_correct_action"],
                    "_note": "all_reduce across all ranks"
                }

        output_file = os.path.join(output_dir, f"eval_ckpt{global_step}_{dataset_name}.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        m = _extract_dataset_metrics(dataset_name, global_counts, dataset_results, metrics)
        print(f"\nSaved: {output_file}")
        print(f"{'='*60}")
        print(f"{dataset_name} (Step {global_step}, Epoch {epoch}) - {'Global' if m['is_global'] else 'Partial'}")
        print(f"{'='*60}")
        print(f"Samples: {m['total_samples']}, Action: {m['action_acc']:.4f}, Text: {m['text_acc']:.4f}, Icon: {m['icon_acc']:.4f}")
        if per_task_metrics := metrics.get("metrics", {}).get("per_task_overall"):
            task_summary = ', '.join(f"{k}={v.get('action_acc', 0):.3f}" for k, v in sorted(per_task_metrics.items())[:3])
            print(f"Per-task: {task_summary}...")
        print(f"{'='*60}\n")

def print_trainer_style_eval_summary(
    eval_metrics: Dict[str, Dict[str, Any]],
    global_step: int,
    epoch: int,
) -> None:
    """
    Same [GLOBAL EVALUATION] table as zoomOnce/src/train.py::_run_and_log_evaluation
    (main-process block: weighted / macro / core averages).
    Safe to call from eval_only.py on rank 0 after run_evaluation().
    """
    if not eval_metrics:
        return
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
        skipped = int(metrics.get("skipped_samples", 0))
        successful = int(metrics.get("successful_samples", 0))
        weighted_action += action_acc * num_total
        total_weight += num_total
        total_expected += expected_total
        print(
            f"  {ds_name:<20} action={action_acc*100:>6.2f}% text={text_acc*100:>6.2f}% icon={icon_acc*100:>6.2f}% | "
            f"{num_total}/{expected_total} samples (ok={successful}, skip={skipped})",
            flush=True,
        )
    if total_weight > 0:
        print(f"{'-'*80}", flush=True)
        completeness = total_weight / total_expected * 100 if total_expected > 0 else 0
        weighted_avg = weighted_action / total_weight * 100
        print(
            f"  {'WEIGHTED AVERAGE':<20} action={weighted_avg:>6.2f}% | "
            f"{total_weight}/{total_expected} samples ({completeness:.1f}% complete)",
            flush=True,
        )

        ds_accs = [
            float(m.get("action_acc", 0.0)) * 100
            for m in eval_metrics.values()
            if int(m.get("num_total", 0)) > 0
        ]
        macro_avg = sum(ds_accs) / len(ds_accs) if ds_accs else 0.0

        core_ds = {"os_g", "os_g_refine", "screenspot_pro", "screenspot_v2"}
        core_accs = [
            float(m.get("action_acc", 0.0)) * 100
            for ds, m in eval_metrics.items()
            if ds in core_ds and int(m.get("num_total", 0)) > 0
        ]
        core_avg = sum(core_accs) / len(core_accs) if core_accs else 0.0

        print(f"  {'MACRO AVERAGE':<20} action={macro_avg:>6.2f}% (equal weight per dataset)", flush=True)
        print(
            f"  {'CORE AVERAGE':<20} action={core_avg:>6.2f}% (os_g+refine+pro+v2)",
            flush=True,
        )
    print(f"{'='*80}\n", flush=True)

def run_evaluation(
    model,
    processor,
    tokenizer,
    datasets: List[str],
    output_dir: str,
    checkpoint_name: str,
    global_step: int,
    epoch: int,
    is_zoomin: bool = False,
    task: str = "all",
    inst_style: str = "instruction",
    language: str = "en",
    gt_type: str = "positive",
    batch_size: int = 100,
    use_demo_format: bool = False,
    accelerator=None,
    sample_timeout: float = 120.0,
    max_new_tokens: int = 256,
    system_prompt_style: str = "auto",
    print_samples: int = 0,
    liangyu_mode: bool = False,
    magic_prompt: bool = False,
    use_guide_text: bool = True,
    text_before_image: bool = False,
    two_stage_zoom: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Main evaluation function to be called during training (supports distributed).

    Args:
        sample_timeout: Maximum time (seconds) allowed for processing a single sample
        liangyu_mode: When True, replicate ScreenSpot-Pro-GUI-Grounding/eval_screenspot_pro.py
            and osworld-g/qwen25_vllm_osworld_g.py inference exactly (per-sample
            dynamic resolution, dataset-specific prompts, guide_text priming,
            /resized_W normalization).  Use this to A/B against LiangYu's
            published baseline; off-mode preserves the existing zoomOnce path.
        magic_prompt: Wrap user instruction with "Please complete the following
            tasks by clicking using `left_click` function: ..." for screenspot
            family.  Always-on for os_g/os_g_refine regardless of this flag.
            Only meaningful when liangyu_mode=True.
        use_guide_text: Prepend the assistant turn with `<tool_call>\n{...
            action=left_click, coordinate=[` to force the model into a
            left_click choice (matches LiangYu's qwen2_5vl.py:208).  Without
            this MAI-UI-8B drifts into mouse_move / freeform output and we
            lose ~5pp on screenspot_pro.  Only meaningful when liangyu_mode=True.
        two_stage_zoom: When True, run a second forward pass on a centre-cropped
            + upsampled region around the first-pass prediction (1:1 port of
            GUI_Eval/models/qwen3_combine_zoom.py).  Orthogonal to is_zoomin
            (which is the model-architecture-level ROI-injection flag).  Works
            with both liangyu_mode and the standard inference path.  Trigger:
            first-pass point parsed AND original image W>256 AND H>256.  Falls
            back silently to the first-pass result when the second pass doesn't
            qualify or fails to parse.  Env: EVAL_TWO_STAGE_ZOOM.

    Returns:
        Dict mapping dataset_name to metrics dict containing overall metrics
    """
    rank = accelerator.process_index if accelerator else 0
    is_main = (rank == 0)

    if is_main:
        print(f"\n{'='*60}")
        print(f"Starting Evaluation (Step {global_step}, Epoch {epoch})")
        print(f"Datasets: {datasets}")
        print(f"Format: {'demo.json' if use_demo_format else 'standard'}")
        print(f"{'='*60}\n")
    else:
        print(f"[Rank {rank}] Starting evaluation", flush=True)

    gloo_group = None
    if accelerator is not None and accelerator.num_processes > 1:
        import torch.distributed as dist
        import datetime
        if dist.is_available() and dist.is_initialized():
            try:
                gloo_group = dist.new_group(
                    backend='gloo',
                    timeout=datetime.timedelta(minutes=30),
                    use_local_synchronization=True,
                )
                print(f"[Rank {rank}] Gloo barrier group created (no NCCL barrier, timeout=30min)", flush=True)
            except Exception as e:
                print(f"[Rank {rank}] ⚠️ Failed to create gloo group (will use NCCL fallback): {e}", flush=True)

    try:
        eval_model = EvalModel(
            model, processor, tokenizer,
            is_zoomin=is_zoomin,
            use_demo_format=use_demo_format,
            system_prompt_style=system_prompt_style,
            max_new_tokens=max_new_tokens,
            print_samples=print_samples,
            liangyu_mode=liangyu_mode,
            magic_prompt=magic_prompt,
            use_guide_text=use_guide_text,
            text_before_image=text_before_image,
            two_stage_zoom=two_stage_zoom,
        )
        print(f"[Rank {rank}] EvalModel initialized successfully", flush=True)
    except Exception as e:
        print(f"[Rank {rank}] FATAL: Failed to initialize EvalModel: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise

    try:
        local_results, local_stats = evaluate_all_datasets(
            model=eval_model,
            datasets=datasets,
            task=task,
            inst_style=inst_style,
            language=language,
            gt_type=gt_type,
            batch_size=batch_size,
            use_demo_format=use_demo_format,
            accelerator=accelerator,
            sample_timeout=sample_timeout,
            gloo_group=gloo_group,
        )
        print(f"[Rank {rank}] Evaluation completed, preparing to sync", flush=True)
    except Exception as e:
        if accelerator is not None:
            print(f"[Rank {accelerator.process_index}] Evaluation failed: {e}", flush=True)
        else:
            print(f"Evaluation failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        local_results = {ds: [] for ds in datasets}
        local_stats = {ds: {"total_tasks": 0, "successful": 0, "skipped": 0} for ds in datasets}

    def _local_overall_counts(results_list: List[Dict[str, Any]]) -> Dict[str, int]:
        total = len(results_list)
        correct = sum(1 for r in results_list if r.get("correctness") == "correct")
        wrong_format = sum(1 for r in results_list if r.get("correctness") == "wrong_format")
        text_total = sum(1 for r in results_list if r.get("ui_type") == "text")
        text_correct = sum(1 for r in results_list if r.get("ui_type") == "text" and r.get("correctness") == "correct")
        icon_total = sum(1 for r in results_list if r.get("ui_type") == "icon")
        icon_correct = sum(1 for r in results_list if r.get("ui_type") == "icon" and r.get("correctness") == "correct")
        return {
            "num_total": int(total),
            "num_correct_action": int(correct),
            "wrong_format_num": int(wrong_format),
            "text_total": int(text_total),
            "text_correct": int(text_correct),
            "icon_total": int(icon_total),
            "icon_correct": int(icon_correct),
        }

    local_counts = {ds: _local_overall_counts(local_results.get(ds, [])) for ds in datasets}
    global_counts: Dict[str, Dict[str, int]] = {ds: dict(local_counts[ds]) for ds in datasets}
    for ds in datasets:
        global_counts[ds]["successful_samples"] = int(local_stats.get(ds, {}).get("successful", 0))
        global_counts[ds]["skipped_samples"] = int(local_stats.get(ds, {}).get("skipped", 0))

    expected_totals = {}
    for ds in datasets:
        expected_totals[ds] = int(local_stats.get(ds, {}).get("expected_global_total", 0))

    _reduced_fields = [
        "num_total",
        "num_correct_action",
        "wrong_format_num",
        "text_total",
        "text_correct",
        "icon_total",
        "icon_correct",
        "successful_samples",
        "skipped_samples",
    ]

    counts_globally_aggregated = (accelerator is None or getattr(accelerator, "num_processes", 1) <= 1)

    if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
        import json as _json
        import time as _time

        n_ranks = int(accelerator.num_processes)
        fs_dir = os.path.join(
            output_dir, f"_eval_counts_step{global_step}_epoch{epoch}"
        )
        try:
            os.makedirs(fs_dir, exist_ok=True)
        except Exception as mkdir_e:
            print(f"[Rank {rank}] [FS-agg] mkdir failed: {mkdir_e}", flush=True)

        counts_payload = {}
        for ds in datasets:
            row = dict(local_counts.get(ds, {}))
            row["successful_samples"] = int(local_stats.get(ds, {}).get("successful", 0))
            row["skipped_samples"] = int(local_stats.get(ds, {}).get("skipped", 0))
            counts_payload[ds] = row

        counts_file = os.path.join(fs_dir, f"rank_{rank}_counts.json")
        try:
            tmp_file = counts_file + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                _json.dump(counts_payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_file, counts_file)
        except Exception as write_e:
            print(f"[Rank {rank}] [FS-agg] write failed: {write_e}", flush=True)

        rank_files = [os.path.join(fs_dir, f"rank_{r}_counts.json") for r in range(n_ranks)]
        missing = set(range(n_ranks))
        poll_timeout = float(os.environ.get("EVAL_FS_AGG_TIMEOUT", "600"))
        deadline = _time.time() + poll_timeout
        log_every = 30.0
        next_log = _time.time() + log_every
        while missing and _time.time() < deadline:
            for r in list(missing):
                if os.path.exists(rank_files[r]):
                    missing.discard(r)
            if missing:
                if is_main and _time.time() >= next_log:
                    present = n_ranks - len(missing)
                    print(
                        f"[FS-agg] waiting for ranks: {present}/{n_ranks} present "
                        f"({present/n_ranks*100:.1f}%), missing sample={sorted(list(missing))[:10]}",
                        flush=True,
                    )
                    next_log = _time.time() + log_every
                _time.sleep(0.5)

        if missing and is_main:
            print(
                f"[FS-agg] TIMEOUT after {poll_timeout:.0f}s: "
                f"{len(missing)}/{n_ranks} rank files still missing "
                f"(missing={sorted(list(missing))[:20]})",
                flush=True,
            )

        agg = {ds: {k: 0 for k in _reduced_fields} for ds in datasets}
        files_read = 0
        for r in range(n_ranks):
            if r in missing:
                continue
            try:
                with open(rank_files[r], "r", encoding="utf-8") as f:
                    data = _json.load(f)
            except Exception as read_e:
                if is_main:
                    print(f"[FS-agg] Failed to read rank {r}: {read_e}", flush=True)
                continue
            for ds in datasets:
                ds_row = data.get(ds, {})
                for k in _reduced_fields:
                    agg[ds][k] += int(ds_row.get(k, 0))
            files_read += 1

        coverage = files_read / max(n_ranks, 1)
        min_coverage = float(os.environ.get("EVAL_FS_AGG_MIN_COVERAGE", "1.0"))
        global_counts = agg
        counts_globally_aggregated = (coverage >= min_coverage)
        if is_main:
            tag = "OK" if counts_globally_aggregated else "PARTIAL"
            print(
                f"[FS-agg] {tag}: aggregated {files_read}/{n_ranks} rank files "
                f"({coverage*100:.1f}% >= {min_coverage*100:.0f}%? -> "
                f"{counts_globally_aggregated})",
                flush=True,
            )

        done_marker = os.path.join(fs_dir, f"rank_{rank}_read_done")
        try:
            with open(done_marker, "w") as f:
                f.write("done")
        except Exception:
            pass
        if is_main:
            done_markers = [os.path.join(fs_dir, f"rank_{r}_read_done") for r in range(n_ranks)]
            missing_done = set(range(n_ranks))
            cleanup_deadline = _time.time() + 60.0
            while missing_done and _time.time() < cleanup_deadline:
                for r in list(missing_done):
                    if os.path.exists(done_markers[r]):
                        missing_done.discard(r)
                if missing_done:
                    _time.sleep(0.5)
            try:
                import shutil as _shutil
                _shutil.rmtree(fs_dir, ignore_errors=True)
            except Exception:
                pass

    num_ranks = getattr(accelerator, "num_processes", 1) if accelerator is not None else 1
    env_flag = os.environ.get("EVAL_GATHER_DETAILS", "").strip()
    if env_flag != "":
        gather_details = env_flag not in ("0", "false", "False", "no", "NO")
    else:
        gather_details = num_ranks <= 1
    if is_main:
        print(f"[DEBUG] EVAL_GATHER_DETAILS={env_flag or '<auto>'} -> gather_details={gather_details} (num_ranks={num_ranks})", flush=True)

    THRESHOLD = float(os.environ.get("EVAL_COMPLETENESS_THRESHOLD", "0.95"))

    incomplete = []
    for ds in datasets:
        expected = expected_totals.get(ds, 0)
        actual = int(global_counts.get(ds, {}).get("num_total", 0))
        if expected > 0:
            completeness = actual / expected
            missing = expected - actual
            status = "✓" if actual == expected else "⚠" if completeness >= THRESHOLD else "✗"
            if actual < expected:
                incomplete.append((ds, expected, actual, completeness, missing))

    if is_main:
        print(f"\n{'='*60}")
        print(f"Completeness Check (threshold: {THRESHOLD*100:.0f}%)")
        if not counts_globally_aggregated and getattr(accelerator, "num_processes", 1) > 1:
            print(f"FS aggregation INCOMPLETE — some ranks failed to write their counts.")
            print(f"    Numbers below reflect ONLY the ranks that wrote successfully.")
        print(f"{'='*60}")
        for ds in datasets:
            expected = expected_totals.get(ds, 0)
            actual = int(global_counts.get(ds, {}).get("num_total", 0))
            if expected > 0:
                completeness = actual / expected
                status = "✓" if actual == expected else "⚠" if completeness >= THRESHOLD else "✗"
                print(f"  {ds}: {actual}/{expected} ({completeness*100:.1f}%) {status}")
        print(f"{'='*60}\n")

    if incomplete:
        total_exp = sum(e for _, e, _, _, _ in incomplete)
        total_act = sum(a for _, _, a, _, _ in incomplete)
        overall_comp = total_act / total_exp if total_exp > 0 else 0
        total_miss = total_exp - total_act

        if overall_comp < THRESHOLD:
            if is_main:
                print(f"INCOMPLETE: {overall_comp*100:.1f}% < {THRESHOLD*100:.0f}%")
                print(f"Missing {total_miss} samples. Training aborted.")
                if not counts_globally_aggregated and getattr(accelerator, "num_processes", 1) > 1:
                    print(f"Likely cause: FS aggregation timed out — one or more ranks died or could not write their counts file.")
                else:
                    print(f"Likely cause: real evaluator-side failures (per-rank logs above show which samples were skipped).")
                print(f"Adjust with: export EVAL_COMPLETENESS_THRESHOLD=0.90")
                raise RuntimeError(f"Eval incomplete: {overall_comp*100:.1f}% < {THRESHOLD*100:.0f}%")
        else:
            if is_main:
                print(f"⚠ PARTIAL: {overall_comp*100:.1f}% >= {THRESHOLD*100:.0f}% (acceptable)\n")

    results = local_results
    stats = local_stats

    if accelerator is not None and accelerator.num_processes > 1 and gather_details:
        import json
        import time

        gathered_results = {}
        gathered_stats = {}

        def _timed_wait_for_everyone(timeout_s: int = 180, tag: str = "barrier") -> bool:
            """Barrier helper that prefers gloo and degrades instead of exiting."""
            import threading

            event = threading.Event()
            err = [None]

            def _barrier_thread():
                try:
                    if gloo_group is not None:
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
                return False
            if err[0]:
                print(f"[Rank {accelerator.process_index}] {tag} error: {err[0]}", flush=True)
                return False
            return True

        def cleanup_results_for_gather(results_dict):
            """Truncate long strings to reduce I/O."""
            cleaned = {}
            for dataset_name, results_list in results_dict.items():
                cleaned[dataset_name] = []
                for item in results_list:
                    cleaned_item = item.copy()
                    if "instruction" in cleaned_item and isinstance(cleaned_item["instruction"], str):
                        if len(cleaned_item["instruction"]) > 500:
                            cleaned_item["instruction"] = cleaned_item["instruction"][:500] + "..."
                    if "raw_response" in cleaned_item and isinstance(cleaned_item["raw_response"], str):
                        if len(cleaned_item["raw_response"]) > 1000:
                            cleaned_item["raw_response"] = cleaned_item["raw_response"][:1000] + "..."
                    cleaned[dataset_name].append(cleaned_item)
            return cleaned

        if is_main:
            print(f"[Rank {rank}] Using file-based gathering for eval details", flush=True)
        gather_start = time.time()

        temp_dir = os.path.join(output_dir, f"_temp_gather_step{global_step}_epoch{epoch}")
        os.makedirs(temp_dir, exist_ok=True)
        rank = accelerator.process_index

        rank_results_file = os.path.join(temp_dir, f"rank_{rank}_results.json")

        try:
            print(f"[Rank {rank}] Writing results to {rank_results_file}", flush=True)
            payload = cleanup_results_for_gather(local_results)
            tmp_file = rank_results_file + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_file, rank_results_file)
            print(f"[Rank {rank}] Successfully wrote results", flush=True)
        except Exception as e:
            print(f"[Rank {rank}] Write failed: {e}, creating empty fallback", flush=True)
            try:
                tmp_file = rank_results_file + ".tmp"
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump({ds: [] for ds in datasets}, f, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_file, rank_results_file)
                print(f"[Rank {rank}] Empty fallback created", flush=True)
            except Exception as fallback_err:
                print(f"[Rank {rank}] Fallback also failed: {fallback_err}", flush=True)

        print(f"[Rank {rank}] Entering barrier (timeout=540s)", flush=True)
        if not _timed_wait_for_everyone(timeout_s=180, tag="eval-file-gather-pre"):
            print(
                f"[Rank {rank}] WARNING: detail gather pre-barrier failed, "
                "falling back to summary-only metrics",
                flush=True,
            )
            gather_details = False
        print(f"[Rank {rank}] Passed write barrier, entering post-write barrier...", flush=True)

        if gather_details and not _timed_wait_for_everyone(timeout_s=30, tag="eval-post-write"):
            print(
                f"[Rank {rank}] WARNING: detail gather post-write barrier failed, "
                "falling back to summary-only metrics",
                flush=True,
            )
            gather_details = False
        if gather_details:
            print(f"[Rank {rank}] Passed post-write barrier, {'starting async gather' if is_main else 'returning to training'}", flush=True)

        if gather_details and is_main:
            print(f"All ranks released to training, gathering {accelerator.num_processes} rank files in background...")
            start_time = time.time()

            rank_payloads: list[dict] = []
            files_found = 0
            missing_ranks = set(range(accelerator.num_processes))
            rank_files = [os.path.join(temp_dir, f"rank_{r}_results.json") for r in range(accelerator.num_processes)]

            deadline = time.time() + 60.0
            while missing_ranks and time.time() < deadline:
                to_remove = []
                for r in missing_ranks:
                    if os.path.exists(rank_files[r]):
                        to_remove.append(r)
                for r in to_remove:
                    missing_ranks.remove(r)
                if missing_ranks:
                    time.sleep(0.05)

            if missing_ranks:
                missing_ratio = len(missing_ranks) / accelerator.num_processes
                print(
                    f"{len(missing_ranks)}/{accelerator.num_processes} rank files missing after 60s. "
                    f"Missing ratio: {missing_ratio*100:.1f}%",
                    flush=True,
                )
                if missing_ratio > 0.10:
                    print(f"WARNING: {missing_ratio*100:.1f}% ranks missing (> 10%), metrics may be INACCURATE.", flush=True)
                    print(f"Missing ranks sample: {sorted(list(missing_ranks))[:20]}...", flush=True)

            for r in range(accelerator.num_processes):
                rank_file = rank_files[r]
                if r in missing_ranks or (not os.path.exists(rank_file)):
                    rank_payloads.append({})
                    continue
                try:
                    with open(rank_file, "r", encoding="utf-8") as f:
                        rank_payloads.append(json.load(f))
                    files_found += 1
                except Exception as e:
                    print(f"Warning: Failed to read rank {r}: {e}", flush=True)
                    rank_payloads.append({})

            for dataset_name in datasets:
                combined_results: list[dict] = []
                for r, rank_data in enumerate(rank_payloads):
                    if not isinstance(rank_data, dict):
                        continue
                    rank_samples = rank_data.get(dataset_name, [])
                    if rank_samples:
                        combined_results.extend(rank_samples)
                gathered_results[dataset_name] = combined_results

                gc_ds = global_counts.get(dataset_name, {})
                gathered_stats[dataset_name] = {
                    "total_tasks": int(gc_ds.get("num_total", 0)),
                    "successful": int(gc_ds.get("successful_samples", len(combined_results))),
                    "skipped": int(gc_ds.get("skipped_samples", 0)),
                }

                elapsed = time.time() - start_time
                print(
                    f"Gathered {len(combined_results)} detail samples for {dataset_name} from "
                    f"{files_found}/{accelerator.num_processes} ranks "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

            print(f"Background gather completed in {time.time() - gather_start:.1f}s")

        if is_main:
            import shutil
            try:
                shutil.rmtree(temp_dir)
                print(f"Cleaned up {temp_dir}", flush=True)
            except Exception as e:
                print(f"Cleanup failed: {e}", flush=True)

        if is_main:
            total_gathered = sum(len(v) for v in gathered_results.values())
            total_local = sum(len(v) for v in local_results.values())

            print(f"[DEBUG] Gathering summary:", flush=True)
            print(f"  Local results: {total_local} samples", flush=True)
            print(f"  Gathered results: {total_gathered} samples", flush=True)
            expected_global = sum(expected_totals.get(ds, 0) for ds in datasets)
            print(f"  Expected total (dataset size): {expected_global} samples", flush=True)

            if expected_global > 0 and total_gathered < expected_global * 0.95:
                completeness = (total_gathered / expected_global * 100) if expected_global > 0 else 0
                print(f"\n{'='*60}", flush=True)
                print(f"WARNING: Partial Gather of Evaluation Details", flush=True)
                print(f"{'='*60}", flush=True)
                print(f"Gathered: {total_gathered} detailed results", flush=True)
                print(f"Expected: {expected_global} samples", flush=True)
                print(f"Completeness: {completeness:.1f}%", flush=True)
                print(f"\nNote: Overall metrics (action accuracy) are still accurate via all_reduce.", flush=True)
                print(f"However, per-task breakdowns may be based on partial data.", flush=True)
                print(f"This usually indicates shared filesystem issues during result gathering.", flush=True)
                print(f"{'='*60}\n", flush=True)

            if total_gathered > 0:
                results = gathered_results
                stats = gathered_stats
                print(f"[DEBUG] Using gathered results ({total_gathered} detailed samples)", flush=True)
                if total_gathered >= expected_global * 0.95:
                    print(f"[DEBUG] Gather completeness: EXCELLENT ({total_gathered}/{expected_global} samples)", flush=True)
                else:
                    print(f"[DEBUG] Gather completeness: PARTIAL ({total_gathered}/{expected_global} samples)", flush=True)
                    print(f"[DEBUG] Note: Overall metrics are still accurate (from all_reduce), per-task details may be incomplete", flush=True)
            else:
                print(f"[WARNING] Gathering returned no results!", flush=True)
                print(f"[WARNING] This is unexpected since evaluation completeness check passed.", flush=True)
                print(f"[WARNING] Falling back to local results only (details will be partial).", flush=True)

    elif accelerator is not None and accelerator.num_processes > 1 and not gather_details:
        if is_main:
            print("[INFO] Skipping per-sample details gather (overall metrics still exact via all_reduce).", flush=True)

    dataset_metrics = {}
    if is_main:
        _gather_incomplete = False
        if gather_details:
            for ds in datasets:
                got = len(results.get(ds, []))
                exp = int(global_counts.get(ds, {}).get("num_total", 0))
                if exp > 0 and got != exp:
                    _gather_incomplete = True
                    break

        if gather_details and _gather_incomplete:
            print("[WARNING] Detected partial gather of evaluation details.", flush=True)
            for ds in datasets:
                got = len(results.get(ds, []))
                exp = int(global_counts.get(ds, {}).get("num_total", 0))
                if exp > 0 and got != exp:
                    print(f"[WARNING]  - {ds}: gathered_details={got}, expected_global={exp}", flush=True)
            print("[WARNING] Overall metrics will use all_reduce counts (accurate).", flush=True)

        save_eval_results(results if gather_details else {}, output_dir, global_step, epoch, global_counts=global_counts)

        for dataset_name in datasets:
            local_ds_results = local_results.get(dataset_name, [])
            miss_samples = [
                r for r in local_ds_results
                if r.get("correctness") == "wrong_format"
                and r.get("raw_response") not in (None, "", "ERROR")
            ][:5]
            if miss_samples:
                print(f"  📋 [Rank 0] ParseMiss examples for {dataset_name} (up to 5):", flush=True)
                for i, ms in enumerate(miss_samples, 1):
                    raw = (ms.get("raw_response") or "").strip().replace("\n", "↵")
                    instr = (ms.get("instruction") or "")[:60]
                    sid = ms.get("sample_id", "?")
                    print(f"    [{i}] id={sid} instr={instr!r}")
                    print(f"        response={raw[:200]!r}")

    if is_main:
        print(f"\n{'='*60}")
        print(f"Evaluation Statistics Summary")
        print(f"{'='*60}")

        for dataset_name in datasets:
            gc_ds = global_counts.get(dataset_name, {})
            num_total = int(gc_ds.get("num_total", 0))
            num_correct = int(gc_ds.get("num_correct_action", 0))
            text_total = int(gc_ds.get("text_total", 0))
            text_correct = int(gc_ds.get("text_correct", 0))
            icon_total = int(gc_ds.get("icon_total", 0))
            icon_correct = int(gc_ds.get("icon_correct", 0))
            successful = int(gc_ds.get("successful_samples", 0))
            skipped = int(gc_ds.get("skipped_samples", 0))
            parse_miss = int(gc_ds.get("wrong_format_num", 0))

            if num_total == 0:
                continue

            action_acc = (num_correct / num_total) if num_total > 0 else 0.0
            text_acc = (text_correct / text_total) if text_total > 0 else 0.0
            icon_acc = (icon_correct / icon_total) if icon_total > 0 else 0.0
            parse_miss_rate = parse_miss / num_total if num_total > 0 else 0.0

            print(f"\n  {'='*58}")
            print(f"  {dataset_name.upper()} | Samples: {num_total} | Successful: {successful} | Skipped: {skipped}")
            print(f"  📍 Action: {action_acc*100:.2f}%  📝 Text: {text_acc*100:.2f}%  🎨 Icon: {icon_acc*100:.2f}%")
            print(f"  ParseMiss: {parse_miss}/{num_total} ({parse_miss_rate*100:.1f}%)  "
                  f"Wrong: {num_total-num_correct-parse_miss}/{num_total}  Correct: {num_correct}/{num_total}")
            print(f"  {'='*58}")

    for dataset_name in datasets:
        gc_ds = global_counts.get(dataset_name, {})
        num_total = int(gc_ds.get("num_total", 0))
        if num_total == 0:
            continue
        num_correct = int(gc_ds.get("num_correct_action", 0))
        text_total = int(gc_ds.get("text_total", 0))
        text_correct = int(gc_ds.get("text_correct", 0))
        icon_total = int(gc_ds.get("icon_total", 0))
        icon_correct = int(gc_ds.get("icon_correct", 0))
        successful = int(gc_ds.get("successful_samples", 0))
        skipped = int(gc_ds.get("skipped_samples", 0))
        parse_miss = int(gc_ds.get("wrong_format_num", 0))
        action_acc = num_correct / num_total
        text_acc = (text_correct / text_total) if text_total > 0 else 0.0
        icon_acc = (icon_correct / icon_total) if icon_total > 0 else 0.0
        parse_miss_rate = parse_miss / num_total
        dataset_metrics[dataset_name] = {
            "num_total": num_total,
            "num_correct_action": num_correct,
            "action_acc": action_acc,
            "text_acc": text_acc,
            "icon_acc": icon_acc,
            "successful_samples": successful,
            "skipped_samples": skipped,
            "parse_miss": parse_miss,
            "parse_miss_rate": parse_miss_rate,
            "total_samples": num_total,
            "expected_total": expected_totals.get(dataset_name, 0),
        }

    if is_main and global_counts:
        print(f"\n{'='*70}")
        print(f"📈 OVERALL EVALUATION SUMMARY (Step {global_step}, Epoch {epoch})")
        print(f"{'='*70}")
        print(f"  {'Dataset':<20} {'Samples':<10} {'Action Acc':<15} {'Text Acc':<15} {'Icon Acc':<15}")
        print(f"  {'-'*68}")

        total_all = 0
        correct_all = 0
        text_total_all = 0
        text_correct_all = 0
        icon_total_all = 0
        icon_correct_all = 0

        for ds_name in sorted(global_counts.keys()):
            gc = global_counts[ds_name]
            n = int(gc.get("num_total", 0))
            c = int(gc.get("num_correct_action", 0))
            tt = int(gc.get("text_total", 0))
            tc = int(gc.get("text_correct", 0))
            it = int(gc.get("icon_total", 0))
            ic = int(gc.get("icon_correct", 0))

            total_all += n
            correct_all += c
            text_total_all += tt
            text_correct_all += tc
            icon_total_all += it
            icon_correct_all += ic

            action_acc = (c / n * 100) if n > 0 else 0.0
            text_acc = (tc / tt * 100) if tt > 0 else 0.0
            icon_acc = (ic / it * 100) if it > 0 else 0.0

            print(f"  {ds_name:<20} {n:<10} {action_acc:>6.2f}%       {text_acc:>6.2f}%       {icon_acc:>6.2f}%")

        print(f"  {'-'*68}")
        overall_action = (correct_all / total_all * 100) if total_all > 0 else 0.0
        overall_text = (text_correct_all / text_total_all * 100) if text_total_all > 0 else 0.0
        overall_icon = (icon_correct_all / icon_total_all * 100) if icon_total_all > 0 else 0.0

        print(f"  {'AVERAGE':<20} {total_all:<10} {overall_action:>6.2f}%       {overall_text:>6.2f}%       {overall_icon:>6.2f}%")
        print(f"{'='*70}\n")

    if accelerator is not None and getattr(accelerator, "num_processes", 1) > 1:
        try:
            import time as _time
            n_ranks = int(accelerator.num_processes)
            barrier_dir = os.path.join(
                output_dir, f"_eval_final_barrier_step{global_step}_epoch{epoch}"
            )
            try:
                os.makedirs(barrier_dir, exist_ok=True)
            except Exception:
                pass
            marker = os.path.join(barrier_dir, f"rank_{accelerator.process_index}.done")
            try:
                with open(marker, "w") as f:
                    f.write("done")
            except Exception as e:
                if is_main:
                    print(f"[final-FS-barrier] write failed: {e}", flush=True)

            if is_main:
                print(f"Entering final sync barrier (FS)...", flush=True)
                markers = [os.path.join(barrier_dir, f"rank_{r}.done") for r in range(n_ranks)]
                missing = set(range(n_ranks))
                final_timeout = float(os.environ.get("EVAL_FS_FINAL_BARRIER_TIMEOUT", "120"))
                deadline = _time.time() + final_timeout
                while missing and _time.time() < deadline:
                    for r in list(missing):
                        if os.path.exists(markers[r]):
                            missing.discard(r)
                    if missing:
                        _time.sleep(0.5)
                if missing:
                    print(
                        f"[final-FS-barrier] timeout: "
                        f"{len(missing)}/{n_ranks} ranks did not arrive "
                        f"(missing={sorted(list(missing))[:10]})",
                        flush=True,
                    )
                else:
                    print(f"Final sync barrier passed", flush=True)
                try:
                    import shutil as _shutil
                    _shutil.rmtree(barrier_dir, ignore_errors=True)
                except Exception:
                    pass
        except Exception as e:
            if is_main:
                print(f"ERROR in final FS sync barrier: {e}", flush=True)

    return dataset_metrics

if __name__ == "__main__":
    import argparse
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration
    from zoomOnce.src.modeling.wrapper import Qwen3VLOnePassZoomin
    from zoomOnce.src.train import _detect_is_moe

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--datasets", type=str, nargs="+", required=True, help="Datasets to evaluate")
    parser.add_argument("--output_dir", type=str, default="./eval_results", help="Output directory")
    parser.add_argument("--task", type=str, default="all", help="Task filter")
    parser.add_argument("--inst_style", type=str, default="instruction", help="Instruction style")
    parser.add_argument("--language", type=str, default="en", help="Language")
    parser.add_argument("--gt_type", type=str, default="positive", help="GT type")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size")
    parser.add_argument("--is_zoomin", action="store_true", help="Whether model uses zoomin")
    parser.add_argument("--use_demo_format", action="store_true", help="Use demo.json format (with messages field)")

    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    is_moe = _detect_is_moe(args.model_path)
    base_model_class = Qwen3VLMoeForConditionalGeneration if is_moe else Qwen3VLForConditionalGeneration
    base_model = base_model_class.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = Qwen3VLOnePassZoomin(
        base_model=base_model,
        processor=processor,
        tokenizer=tokenizer,
        roi_layers=[19, 20],
        inject_layers=[20, 21, 26],
    ) if args.is_zoomin else base_model

    run_evaluation(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        datasets=args.datasets,
        output_dir=args.output_dir,
        checkpoint_name="standalone",
        global_step=0,
        epoch=0,
        is_zoomin=args.is_zoomin,
        task=args.task,
        inst_style=args.inst_style,
        language=args.language,
        gt_type=args.gt_type,
        batch_size=args.batch_size,
        use_demo_format=args.use_demo_format,
    )

    try:
        import torch.distributed as _dist
        if _dist.is_available() and _dist.is_initialized():
            _dist.destroy_process_group()
    except Exception:
        pass
    import sys as _sys
    _sys.exit(0)
