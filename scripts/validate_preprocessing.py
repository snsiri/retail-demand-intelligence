"""Choose the ML preprocessing (demand scale x target transform) on a VALIDATION window.

The real test window (last `test_weeks`) is cut off entirely; the comparison runs on the
`test_weeks` weeks before it. This is how `forecasting.scale` and `forecasting.target_transform`
in configs/config.yaml were chosen, so the test-window results are not tuned on the test window.

    python scripts/validate_preprocessing.py      # requires the data step: python -m src.pipeline --steps data
                                                  # and forecasting outputs (weekly_panel.parquet)
Writes reports/preprocessing_validation.csv
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.evaluation.metrics import summarise  # noqa: E402
from src.features.demand import make_supervised  # noqa: E402
from src.forecasting.backtest import run_backtest  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402

MODELS = ["historical_average", "ridge", "random_forest", "xgboost_lags_only", "xgboost"]


def main() -> None:
    cfg0 = load_config()
    set_seed(cfg0["seed"])
    panel = pd.read_parquet(Path(cfg0["paths"]["processed_dir"]) / "weekly_panel.parquet")
    weeks = sorted(panel["week"].unique())
    cutoff = weeks[-(cfg0["forecasting"]["test_weeks"] + 1)]
    panel = panel[panel["week"] <= cutoff]
    print(f"Validation window ends {cutoff:%Y-%m-%d}; test window excluded.")

    rows = []
    for scale in ["rolling", "expanding"]:
        for target in ["none", "log1p"]:
            cfg = copy.deepcopy(cfg0)
            cfg["forecasting"].update(scale=scale, target_transform=target, models=MODELS)
            bt = run_backtest(panel, make_supervised(panel, cfg), cfg)
            rows.append(summarise(bt.forecasts).assign(scale=scale, target_transform=target))
            print(f"  done: scale={scale}, target={target}")
    res = pd.concat(rows, ignore_index=True)
    out = Path(cfg0["paths"]["reports_dir"]) / "preprocessing_validation.csv"
    res.to_csv(out, index=False)
    print(res.pivot_table(index="model", columns=["scale", "target_transform"], values="WAPE").round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
