"""Where the arms live: exp/Tab_exp/ablations/<group>/<arm>/, grouped by method.

    baseline/   all features (01, 01b) and random subsets (07)
    shap/       SHAP rankings: MLP (02, 02b), CatBoost (10), XGBoost (11), TabPFN (13)
    huim/       HUIM pattern arms (03, 04, 08)
    llm/        LLM-Select rankings (05) and their arms (06, 06.1, 06.2)
    fusion/     SHAP x LLM rank fusion (12)
    followups/  checks that explain other arms' results (09)

No imports beyond the standard library: colab/ and queue/ import this too.
"""
from pathlib import Path

ABLATIONS_DIR = Path(__file__).resolve().parents[1]
ARM_GROUPS = ("baseline", "shap", "huim", "llm", "fusion", "followups")


def glob_arms(pattern: str, ablations_dir: Path = ABLATIONS_DIR) -> list[Path]:
    """Files matching <group>/*/<pattern> in every arm group, e.g. glob_arms("results.csv")."""
    return sorted(p for g in ARM_GROUPS for p in (ablations_dir / g).glob(f"*/{pattern}"))
