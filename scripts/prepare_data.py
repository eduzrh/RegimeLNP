#!/usr/bin/env python3
"""Build the RegimeLNP cache (`cache_regime/`) from the public LNPDB tables.

This is a thin wrapper around :mod:`regimelnp.prepare_data`.  Run with
``--download`` to fetch the raw LNPDB metadata files from the public LNPDB
repository first (the delivered `data/LNPDB.csv` is reused automatically).

Examples
--------
    python scripts/prepare_data.py --download
    python scripts/prepare_data.py --workers 8 --sim-tau 0.8
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regimelnp.prepare_data import main  # noqa: E402

if __name__ == "__main__":
    main()
