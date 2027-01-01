"""Model presets for RegimeLNP and its paper ablations."""

from __future__ import annotations

from typing import Dict

BASE = dict(
    d_model=128,
    n_heads=4,
    n_layers=3,
    mode_dim=64,
    n_modes=8,
    tau=0.2,
    alpha_init=0.0,
    dropout=0.1,
    encoder_type="unit",
    use_bias=True,
    use_global=True,
    use_input_norm=True,
    pool_skip=True,
    include_il_whole=False,
    p_head=0.3,
    rho=0.25,
    mask_mode="structured",
    use_modes=True,
    use_context_gate=True,
    beta_mmr=0.5,
    lam_bal=0.05,
    lam_orth=0.01,
    lambda_rank=1.0,
    lambda_mode=0.1,
    lambda_mmr=0.2,
    lambda_phys=0.1,
    rank_gamma=2.0,
    rank_margin=1e-4,
    leaky_global=False,
)

RICH_GLOBAL = {
    **BASE,
    "use_rich_context": True,
    "use_rich_global": True,
    "use_rich_global_skip": True,
}

PRESETS: Dict[str, Dict] = {
    "regimelnp": dict(BASE),
    "regimelnp_rich": dict(RICH_GLOBAL),
    # Table 4 / Figure 6 ablations
    "abl_unit_enc": {**BASE, "encoder_type": "morgan"},
    "abl_no_bias": {**BASE, "use_bias": False},
    "abl_no_global": {**BASE, "use_global": False},
    "abl_il_whole": {**BASE, "include_il_whole": True},
    "abl_no_modes": {**BASE, "use_modes": False},
    "abl_no_bal_orth": {**BASE, "lam_bal": 0.0, "lam_orth": 0.0},
    "abl_no_gate": {**BASE, "use_context_gate": False},
    "abl_no_mmr": {**BASE, "lambda_mmr": 0.0},
    "abl_random_mask": {**BASE, "mask_mode": "uniform", "p_head": 0.0},
    "abl_no_phys": {**BASE, "lambda_phys": 0.0},
    "abl_leaky_global": {**BASE, "leaky_global": True},
    "abl_no_rank": {**BASE, "lambda_rank": 0.0},
}

# Sensitivity presets (used by the robustness script)
SENSITIVITY_GRID = {
    "K": {
        "K4": {**BASE, "n_modes": 4},
        "K8": {**BASE, "n_modes": 8},
        "K16": {**BASE, "n_modes": 16},
        "K32": {**BASE, "n_modes": 32},
    },
    "p_head": {
        "p10": {**BASE, "p_head": 0.1},
        "p30": {**BASE, "p_head": 0.3},
        "p50": {**BASE, "p_head": 0.5},
    },
    "rho": {
        "rho15": {**BASE, "rho": 0.15},
        "rho25": {**BASE, "rho": 0.25},
        "rho40": {**BASE, "rho": 0.40},
    },
}

for _axis, _grid in SENSITIVITY_GRID.items():
    for _name, _kw in _grid.items():
        PRESETS[f"sens_{_name}"] = dict(_kw)
