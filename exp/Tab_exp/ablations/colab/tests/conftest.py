import sys
from pathlib import Path

# colab/ modules are scripts (no package): make them importable as top-level modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
