"""Verify XGBoost objective adapters and actual CUDA execution on a tiny fixture."""

import argparse
import json

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.models import fit, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    frame = pd.DataFrame(
        {
            "search_id": np.repeat([f"s{i}" for i in range(24)], 4),
            "item_id": [str(i) for i in range(96)],
            "category": ["a", "a", "b", "b"] * 24,
            "location_id": ["1"] * 96,
            "pctr": [0.1, 0.2, 0.3, 0.4] * 24,
            "pctr_share": [0.1, 0.2, 0.3, 0.4] * 24,
            "target": [0, 1, 0, 3] * 24,
            "query_size": [4] * 96,
        }
    )
    devices = {}
    for kind in ["xgb_norm", "xgb_poisson", "xgb_rank"]:
        bundle = fit(frame, kind, 5, 2, a.gpu, {"min_child_samples": 1, "l2": 1})
        scores = predict(bundle, frame, 3)
        assert len(scores) == len(frame) and np.isfinite(scores).all()
        config = json.loads(bundle["model"].get_booster().save_config())
        device = config["learner"]["generic_param"]["device"]
        if a.gpu and not device.startswith("cuda"):
            raise RuntimeError(f"GPU requested but {kind} used {device}")
        devices[kind] = device
        print("XGBoost adapter OK", kind, device, flush=True)
    (C.METADATA / "xgboost_smoke.json").write_text(json.dumps(devices, indent=2))


if __name__ == "__main__":
    main()
