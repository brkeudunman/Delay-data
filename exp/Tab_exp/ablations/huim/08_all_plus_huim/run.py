"""huim/08_all_plus_huim/run.py — thin wrapper around the shared ablation runner (see config.yaml)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.runner import main  # noqa: E402

if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
