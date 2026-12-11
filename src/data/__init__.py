"""
zoomOnce training dataset registry (minimal).

We keep only what is needed for your `images + messages` schema training.
"""

from __future__ import annotations

import re

data_dict = {}

def parse_sampling_rate(dataset_name: str) -> float:
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0

def data_list(dataset_names: list[str]):
    config_list = []
    for dataset_name in dataset_names:
        dataset_name = dataset_name.strip()
        if not dataset_name:
            continue
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name_clean = re.sub(r"%(\d+)$", "", dataset_name)

        dataset_name_clean = dataset_name_clean.strip()
        if dataset_name_clean.startswith("/") or dataset_name_clean.endswith((".json", ".jsonl")):
            config = {
                "annotation_path": dataset_name_clean,
                "data_path": "",
                "sampling_rate": sampling_rate,
            }
            config_list.append(config)
        elif dataset_name_clean in data_dict:
            config = data_dict[dataset_name_clean].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name_clean} (not in registry and not a valid file path)")
    return config_list
