"""Poster copies of the two result figures: narrower than the report's, so the same fonts print larger.

Run from the project root, after the executive summary's assets can be built:

    uv run python write-ups/poster/make_figures.py
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("make_assets", HERE.parent / "executive_summary" / "make_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

if __name__ == "__main__":
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    assets.figure_generator(figures / "generator.pdf", size=(4.6, 1.45))
    assets.figure_eeg(figures / "eeg_limits.pdf", size=(4.6, 1.5), panels=("participants", "learning"))
    print(f"Wrote {figures}/generator.pdf and eeg_limits.pdf")
