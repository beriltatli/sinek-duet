"""Project paths.

On Colab the project root lives on Google Drive and raw downloads go to the
ephemeral /content/data. Both can be overridden with environment variables
(SINEK_ROOT, SINEK_DATA), which is how the modules are tested off-Colab.
"""
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("SINEK_ROOT", "/content/drive/MyDrive/sinek-duet"))
RAW_DATA = Path(os.environ.get("SINEK_DATA", "/content/data"))

CODE = ROOT / "flyduet"
CACHE = ROOT / "data_cache"
RESULTS = ROOT / "results"
ASSETS_RAW = ROOT / "assets" / "raw"
PLAYER = ROOT / "player"
DOCS = ROOT / "docs"

SUBDIRS = [CODE, CACHE, RESULTS, ASSETS_RAW, PLAYER, DOCS]


def ensure_dirs():
    for d in SUBDIRS + [RAW_DATA]:
        d.mkdir(parents=True, exist_ok=True)


def free_gb(path):
    return shutil.disk_usage(str(path)).free / 1e9
