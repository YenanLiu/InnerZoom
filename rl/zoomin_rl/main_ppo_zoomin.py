from __future__ import annotations

import sys

from .patches import apply_runtime_patches


def main() -> None:
    apply_runtime_patches()
    sys.argv[0] = "verl.trainer.main_ppo"
    from verl.trainer.main_ppo import main as verl_main

    verl_main()


if __name__ == "__main__":
    main()
