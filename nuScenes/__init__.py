"""Resolve the pinned Syn2RealDepth package from this checkout."""

from pathlib import Path

_root = Path(__file__).resolve().parents[1] / "vendor/Synthetic2Real-Depth/nuScenes"
if not (_root / "manydepth/layers.py").is_file():
    raise ModuleNotFoundError(
        "Missing Syn2RealDepth. Run: python -m rgdepth.setup"
    )
__path__.append(str(_root))
