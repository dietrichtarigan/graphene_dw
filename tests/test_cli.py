from __future__ import annotations

import json
from pathlib import Path

from graphene_dw.cli import main


def test_cli_run_creates_h5(tmp_path: Path) -> None:
    cfg = {
        "model": {
            "nx": 4,
            "ny": 4,
            "periodic_x": False,
            "m0": 0.2,
            "mass_type": "uniform",
            "W": 0.0,
            "seed": 0,
        },
        "solver": {"k": 8, "use_shift_invert": True, "dense_threshold": 100},
        "observables": {"ldos_e0": 0.0, "ldos_de": 0.2, "dos_bins": 64},
        "runtime": {"output_dir": str(tmp_path / "results"), "base_seed": 7, "resume": True},
    }
    cfg_path = tmp_path / "cfg.json"
    out_path = tmp_path / "out.h5"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["run", "--config", str(cfg_path), "--output", str(out_path)])
    assert code == 0
    assert out_path.exists()
