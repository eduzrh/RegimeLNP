"""Central paths for the RegimeLNP repository."""
from __future__ import annotations

import os
from pathlib import Path

# src/regimelnp/paths.py -> repository root
ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


CACHE_DIR = _env("REGIMENLP_CACHE_DIR", ROOT / "cache_regime")
BASE_CACHE_DIR = _env("REGIMENLP_BASE_CACHE", ROOT / "cache_base")
RESULTS_DIR = _env("REGIMENLP_RESULTS_DIR", ROOT / "results")
FIGURES_DIR = _env("REGIMENLP_FIGURES_DIR", ROOT / "figures")
DATA_DIR = _env("REGIMENLP_DATA_DIR", ROOT / "data")
RAW_LNPDB_CSV = DATA_DIR / "LNPDB.csv"
RAW_ALL_DATA_CSV = DATA_DIR / "all_data_all.csv"
MD_STABILITY_CSV = DATA_DIR / "misc" / "il_atom_dict_LM_2019.csv"
LNPDB_GITHUB_RAW = "https://raw.githubusercontent.com/evancollins1/LNPDB/main/data"

for _d in (CACHE_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EXTERNAL_STUDIES = ("LM_2019", "SL_2020", "BL_2023", "ZC_2023")
CANONICAL_SUBGROUPS = {
    "LM_2019": {"model_type": "HeLa", "n": 1080},
    "SL_2020": {"model_type": "IGROV1", "n": 91},
    "BL_2023": {"model_type": "A549", "n": 720},
    "ZC_2023": {"model_type": "Mouse_B6", "n": 31},
}
AGILE_STUDY = "YX_2024"
