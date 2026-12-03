import sys
from pathlib import Path

# Add harness to sys.path so contract types are importable from knowledge submodules
_harness = next(
    (d / "harness" for d in Path(__file__).resolve().parents
     if (d / "harness" / "contract.py").exists()),
    None,
)
if _harness:
    sys.path.insert(0, str(_harness))

from knowledge.system import KnowledgeSystem  # noqa: E402


def build():
    return KnowledgeSystem()
