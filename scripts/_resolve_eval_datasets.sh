#!/bin/bash

resolve_eval_datasets() {
    local raw="${1:-}"
    python3 - "$raw" <<'PY'
import sys

ABBREV = {
    "OSW-GR": "os_g_refine", "osw-gr": "os_g_refine",
    "OSW-G": "os_g", "osw-g": "os_g",
    "SS-Pro": "screenspot_pro", "ss-pro": "screenspot_pro", "SSPRO": "screenspot_pro",
    "UI-V": "ui_vision", "ui-v": "ui_vision",
    "MM-Bench": "MMBench", "mm-bench": "MMBench", "MMBench": "MMBench", "mmbench": "MMBench",
    "SP-V2": "screenspot_v2", "SS-V2": "screenspot_v2", "sp-v2": "screenspot_v2",
}
VALID = frozenset({
    "screenspot_v2", "os_g", "os_g_refine", "ui_vision", "screenspot_pro", "MMBench",
})

raw = sys.argv[1].replace(" ", ",")
out = []
seen = set()
for tok in raw.split(","):
    tok = tok.strip()
    if not tok:
        continue
    name = ABBREV.get(tok, tok)
    if name not in VALID:
        known = ", ".join(sorted(VALID | set(ABBREV.keys())))
        sys.exit(f"[FATAL] Unknown dataset {tok!r}. Use abbrev or full name. Known: {known}")
    if name in seen:
        continue
    seen.add(name)
    out.append(name)
if not out:
    sys.exit("[FATAL] resolve_eval_datasets: empty dataset list")
print(",".join(out))
PY
}
