"""Run-folder names on Drive <-> arm paths in the repo.

An arm is named by its path relative to exp/Tab_exp/ablations/ ("huim/03_shap_plus_huim",
"followups/09_encoding_swap"). Its Drive run folder is that path with "/" -> "__".
"""
from pathlib import Path

ABLATIONS_DIR = Path(__file__).resolve().parents[1]


def run_folder_name(arm_rel: str) -> str:
    return arm_rel.replace("/", "__")


def arm_rel_from_folder(folder: str) -> str:
    return folder.replace("__", "/")
