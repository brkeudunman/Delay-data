"""
tabpfn_utils.py — shared by rank.py (Part A) and tabpfn_classify.py (Part B).

Data and encoding come from the shared runner (common/data.py, common/features.py), so
TabPFN sees exactly the rows, split and train-fit encoding of the runner arms. TabPFN
itself (tabpfn 8.1.0, the version pinned in uv.lock) is set up here.

Weights and licence (read from the installed package, tabpfn 8.1.0):
  * v2.5 / v2.6 / v3 (v3 = the package default) are licence-gated: the first download calls
    tabpfn.browser_auth.ensure_license_accepted, which reads the API key from the TABPFN_TOKEN
    environment variable (fallbacks: ~/.cache/tabpfn/auth_token, ~/.tabpfn/token). Without a
    key it would open a browser / prompt on a TTY; TABPFN_NO_BROWSER=1 turns that into an error.
  * v2 is not gated (direct download from Hugging Face).
  * Once a checkpoint is in the cache dir (TABPFN_MODEL_CACHE_DIR, default %APPDATA%/tabpfn
    on Windows, ~/.cache/tabpfn on Linux) no key is needed.
Pre-training limits (inference_config.py): v2 10,000 rows / 500 features, v2.5 50,000 /
2,000; v2.6 / v3 store theirs in the checkpoint. A context of <= 10,000 rows is within all.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ABL = HERE.parents[1]
if str(ABL) not in sys.path:
    sys.path.insert(0, str(ABL))

from common import data as D  # noqa: E402
from common.features import build_features  # noqa: E402
from common.runner import TEST_HASH_REGISTRY, load_config, parse_args  # noqa: E402

REF_ARM = ABL / "baseline/01b_baseline_matched_training"   # all features, reference training config
VERSIONS = ("v2", "v2.5", "v2.6", "v3")
GATED = {"v2.5", "v2.6", "v3"}                      # tabpfn.model_loading._download_model
TOKEN_HELP = """No TabPFN API key configured, and the {version} weights are not cached yet.
TabPFN {version} weights are licence-gated. To run:
  1. Log in at https://ux.priorlabs.ai, accept the licence (Licenses tab), copy your API key
     from https://ux.priorlabs.ai/account
  2. Set it in the environment of this process: TABPFN_TOKEN=<key>
     (Colab: add a secret named TABPFN_TOKEN; the notebook puts it into the environment.)
Or use --model-version v2 (not gated, older model)."""


def load_cfg(data_dir: str | None = None, target: str | None = None) -> dict:
    """01b's resolved config (base_config + 01b), as the runner builds it."""
    cfg = load_config(REF_ARM, parse_args(["--target", target] if target else []))
    if data_dir:
        cfg["paths"]["data_dir"] = Path(data_dir).as_posix()
    return cfg


def require_tabpfn_access(version: str) -> None:
    """Fail fast, before minutes of data loading, if the weights cannot be obtained.
    Never prompts (TABPFN_NO_BROWSER=1) and never prints the key."""
    if version not in VERSIONS:
        raise SystemExit(f"--model-version must be one of {VERSIONS}, got {version!r}")
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    if version not in GATED:
        return
    from tabpfn.browser_auth import get_cached_token
    from tabpfn.model_loading import resolve_model_path
    paths, *_ = resolve_model_path(None, "classifier", version)
    if paths[0].exists():
        return
    if get_cached_token() is None:
        raise SystemExit(TOKEN_HELP.format(version=version))


def device_arg(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def avoid_math_attention() -> bool:
    """tabpfn lets test rows attend to the context through PyTorch's GQA path when the GPU
    has compute capability >= 8 (attention_gqa_check.gqa_is_supported). GQA runs only on the
    FLASH (or MATH) SDPA kernel; where FLASH is missing (sm_120 / RTX 50xx with torch 2.7)
    SDPA falls back to MATH, which materialises the full test x context attention matrix
    (24 GB for 3,700 test rows at 10k context -> CUDA OOM). Then use tabpfn's own non-GQA
    path (repeat K/V heads, memory-efficient kernel), the one it takes on T4 (sm_75): same
    math, so predictions are unchanged. Returns True if the patch was applied."""
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.zeros(1, 2, 8, 64, device="cuda", dtype=torch.float16)
    try:
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
        return False
    except RuntimeError:
        import tabpfn.architectures.shared.scaled_dot_product_attention as sdpa
        sdpa.gqa_is_supported = lambda: False
        print("  [tabpfn] no FLASH attention kernel on this GPU: GQA path off (see avoid_math_attention)")
        return True


def make_classifier(version: str, *, n_estimators: int, device: str, seed: int,
                    cat_idx: list[int], fit_mode: str):
    """TabPFNClassifier with the version's default settings (create_default_for_version)."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    if device_arg(device) == "cuda":
        avoid_math_attention()
    return TabPFNClassifier.create_default_for_version(
        ModelVersion(version), n_estimators=n_estimators, device=device_arg(device),
        random_state=seed, categorical_features_indices=cat_idx, fit_mode=fit_mode)


def stratified_sample(y: pd.Series, n: int, seed: int) -> pd.Index:
    """n rows of y's index, class proportions kept (all rows if n >= len(y))."""
    if n >= len(y):
        return y.index
    from sklearn.model_selection import train_test_split
    keep, _ = train_test_split(y.index, train_size=n, stratify=y.to_numpy(), random_state=seed)
    return pd.Index(keep)


def to_numpy(X: pd.DataFrame) -> np.ndarray:
    """Label codes (int64) and scaled floats as one float64 matrix; TabPFN is told which
    columns are categorical by index (cat_indices)."""
    return X.to_numpy(dtype=np.float64)


def cat_indices(columns, cat_features) -> list[int]:
    cats = set(cat_features)
    return [i for i, c in enumerate(columns) if c in cats]


def positive_column(clf) -> int:
    classes = [int(c) for c in clf.classes_]
    if classes != [0, 1]:
        raise RuntimeError(f"expected binary classes [0, 1], got {classes}")
    return 1


def predict_pos(clf, A: np.ndarray, batch: int) -> np.ndarray:
    """P(class 1) for every row of A, predicted in batches of `batch` rows."""
    col = positive_column(clf)
    parts = [clf.predict_proba(A[i:i + batch])[:, col] for i in range(0, len(A), batch)]
    return np.concatenate(parts) if parts else np.zeros(0)


def check_test_hash_readonly(cfg: dict, digest: str) -> str:
    """Like common.data.check_test_hash, but never writes the shared registry: the test
    set must be the one every runner arm with this data/target/split was scored on."""
    d = cfg["data"]
    key = (f"{d['file']}|target={cfg['run']['target']}|thr={cfg['run']['delay_threshold']}"
           f"|train<={d['train_days_max']}|val<={d['val_days_max']}")
    reg = json.loads(Path(TEST_HASH_REGISTRY).read_text()) if Path(TEST_HASH_REGISTRY).exists() else {}
    entry = reg.get(key)
    if entry is None:
        raise SystemExit(f"no registered test_hash for {key!r} in {TEST_HASH_REGISTRY}: "
                         "run a runner arm with this target first")
    if entry["test_hash"] != digest:
        raise SystemExit(f"test_hash mismatch for {key!r}: got {digest}, registry has "
                         f"{entry['test_hash']} (from {entry['first_arm']!r}). Not the runner's test set.")
    return key


def versions() -> dict:
    import importlib.metadata as m
    out = {}
    for p in ("tabpfn", "shap", "torch", "scikit-learn", "pandas", "numpy"):
        try:
            out[p] = m.version(p)
        except m.PackageNotFoundError:
            out[p] = None
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        out["gpu"] = "unknown"
    return out


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def min(self) -> float:
        return (time.time() - self.t0) / 60
