from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
ROOT = PACKAGE_DIR.parent
ASSETS_DIR = PACKAGE_DIR / "assets"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ROMA_TRE_LOGO = ASSETS_DIR / "roma_tre_logo.svg"
SEARCH_DIRS = [DATA_DIR, MODELS_DIR, ROOT / "yelp_data", Path("/content/drive/MyDrive/yelp_data")]


def find(name: str) -> Path | None:
    """cerca un file in data/, models/ o nella cartella yelp_data usata su colab."""
    for folder in SEARCH_DIRS:
        if (folder / name).exists():
            return folder / name
    return None
