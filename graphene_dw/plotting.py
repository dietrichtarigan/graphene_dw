from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from .io import load_hdf5_result


plt.style.use("seaborn-v0_8-whitegrid")


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def plot_dos(data: dict, out_path: str | Path) -> Path:
    arr = data["arrays"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(arr["dos_energy"], arr["dos"], lw=2)
    ax.set_xlabel("Energy E")
    ax.set_ylabel("DOS(E)")
    ax.set_title("Density of States")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_ldos_map(data: dict, out_path: str | Path) -> Path:
    arr = data["arrays"]
    coords = arr["coords"]
    ldos = arr["ldos"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=ldos, s=26, cmap="magma")
    fig.colorbar(sc, ax=ax, label="LDOS window weight")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Spatial LDOS Near Target Energy")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_ldos_linecut(data: dict, out_path: str | Path) -> Path:
    arr = data["arrays"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(arr["y_line"], arr["ldos_line"], marker="o", lw=1.5)
    ax.set_xlabel("y")
    ax.set_ylabel("<LDOS>_x")
    ax.set_title("LDOS Linecut Across Domain Wall")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_sweep_summary(input_files: Iterable[str | Path], out_path: str | Path, x_key: str = "W", y_key: str = "m0") -> Path:
    xs: list[float] = []
    ys: list[float] = []
    vals: list[float] = []
    for fp in input_files:
        d = load_hdf5_result(fp)
        p = d["params"]
        xs.append(float(p.get(x_key, p.get("disorder_strength", 0.0))))
        ys.append(float(p.get(y_key, 0.0)))
        vals.append(float(d["scalars"].get("mean_ipr", 0.0)))

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    sc = ax.scatter(xs, ys, c=vals, s=70, cmap="viridis", edgecolor="black", linewidth=0.3)
    fig.colorbar(sc, ax=ax, label="mean IPR")
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title("Sweep Summary: Localization Trend")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_standard_plots(input_h5: str | Path, out_dir: str | Path) -> list[Path]:
    out = _ensure_dir(out_dir)
    data = load_hdf5_result(input_h5)
    made = [
        plot_dos(data, out / "dos.png"),
        plot_ldos_map(data, out / "ldos_map.png"),
        plot_ldos_linecut(data, out / "ldos_linecut.png"),
    ]
    return made
