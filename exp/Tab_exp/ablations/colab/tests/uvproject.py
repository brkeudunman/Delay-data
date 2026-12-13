"""Test utility: a tiny locked uv project, standing in for the repo's pyproject.toml + uv.lock."""
import subprocess
from pathlib import Path

PYPROJECT = """[project]
name = "fake"
version = "0"
requires-python = ">=3.12"
dependencies = [{deps}]
"""


def write_locked_project(root: Path) -> Path:
    """pyproject.toml without dependencies, .python-version 3.12 (like the repo's), uv.lock."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(PYPROJECT.format(deps=""))
    (root / ".python-version").write_text("3.12\n")
    subprocess.run(["uv", "lock", "-q"], cwd=root, check=True, capture_output=True)
    return root


def make_lock_stale(root: Path) -> None:
    """Add a dependency to pyproject.toml without re-locking."""
    (root / "pyproject.toml").write_text(PYPROJECT.format(deps='"six"'))
