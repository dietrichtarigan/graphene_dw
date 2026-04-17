from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .utils import runtime_metadata

LOGGER = logging.getLogger(__name__)


def _write_dict_as_attrs(group: h5py.Group, payload: dict[str, Any]) -> None:
    for key, value in payload.items():
        if isinstance(value, (dict, list, tuple)):
            group.attrs[key] = json.dumps(value, sort_keys=True)
        elif value is None:
            group.attrs[key] = "null"
        else:
            group.attrs[key] = value


def atomic_save_hdf5(
    out_path: str | Path,
    params: dict[str, Any],
    arrays: dict[str, np.ndarray],
    scalars: dict[str, Any],
    metadata_extra: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
) -> Path:
    """Write one simulation point to HDF5 using temp-file then atomic rename."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    md = runtime_metadata(metadata_extra or {})

    with h5py.File(tmp, "w") as h5:
        g_params = h5.create_group("params")
        _write_dict_as_attrs(g_params, params)

        g_meta = h5.create_group("metadata")
        _write_dict_as_attrs(g_meta, md)

        g_manifest = h5.create_group("manifest")
        manifest_payload = {
            "format_version": "1.0",
            "metadata": md,
            "run_manifest": manifest or {},
        }
        g_manifest.create_dataset(
            "json",
            data=np.asarray(json.dumps(manifest_payload, sort_keys=True), dtype=h5py.string_dtype()),
        )

        g_scalars = h5.create_group("scalars")
        _write_dict_as_attrs(g_scalars, scalars)

        g_arrays = h5.create_group("arrays")
        for name, arr in arrays.items():
            g_arrays.create_dataset(name, data=np.asarray(arr), compression="gzip")

    os.replace(tmp, path)
    return path


def load_hdf5_result(path: str | Path) -> dict[str, Any]:
    """Load simulation data into Python dictionaries and arrays."""
    out: dict[str, Any] = {"params": {}, "metadata": {}, "scalars": {}, "arrays": {}, "manifest": {}}
    with h5py.File(path, "r") as h5:
        for group_name in ("params", "metadata", "scalars"):
            grp = h5[group_name]
            for k, v in grp.attrs.items():
                if isinstance(v, bytes):
                    v = v.decode("utf-8")
                if isinstance(v, str):
                    try:
                        out[group_name][k] = json.loads(v)
                        continue
                    except Exception:
                        pass
                out[group_name][k] = v

        for name, ds in h5["arrays"].items():
            out["arrays"][name] = ds[...]

        if "manifest" in h5 and "json" in h5["manifest"]:
            raw = h5["manifest"]["json"][()]
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            try:
                out["manifest"] = json.loads(raw)
            except Exception:
                out["manifest"] = {"raw": raw}

    return out
