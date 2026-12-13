"""
03_2020_train_late/run.py — runs ../02_2020_train/run.py with this folder's config.yaml;
outputs land in this folder (csvs/, txt/). See README.md for the definitions.

    uv run python exp/Tab_exp/shap_huim_extractions/03_2020_train_late/run.py
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = [str(HERE.parent / "02_2020_train" / "run.py"), "--config", str(HERE / "config.yaml"),
            *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
