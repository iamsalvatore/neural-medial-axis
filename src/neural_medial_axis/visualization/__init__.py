"""Figures and animations of an extraction. Needs the optional ``visualization`` dependencies."""

from importlib.util import find_spec

_missing = [name for name in ("contourpy", "matplotlib") if find_spec(name) is None]
if _missing:
    raise ImportError(
        f"figures need {', '.join(_missing)}: pip install 'neural-medial-axis[visualization]'"
    )
