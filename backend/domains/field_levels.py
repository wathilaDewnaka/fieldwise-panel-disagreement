"""Per-field rating LEVELS for the paper's level-aware evaluation
(paper/analysis/level_aware.py, level_extra.py, network_level.py).

The level of a field is where the panel sits on it, not how much it disagrees:
  * LIDC-IDRI: the panel's mean rating 1..5, the mean of `opinion_fields` (one vote
    per distinct reader).
  * Chákṣu: the panel's mean RECORDED value. The ratios (ACDR, VCDR, HCDR) as
    recorded; each size field divided by its median over the cohort's images from
    the same camera, so pixel scale does not differ between cameras. The histogram
    levels of `opinion_fields` cannot serve here: for the size fields they bin each
    expert's value divided by the panel's own mean, which removes the size. A field
    no expert recorded takes the cohort median of that field.

Nothing here reads a model or a split; the level of an item depends on its own
panel alone (and, for the Chákṣu sizes, on the per-camera median of panel means).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.config import paths


def chaksu_levels(files) -> dict:
    """{file name: (10,) camera-normalised mean recorded values} for Chákṣu .npz files."""
    from backend.domains.report_condition import CHAKSU_ATTRS, CHAKSU_RATIOS, chaksu_fields
    table = chaksu_fields(Path(paths().chaksu_raw))
    raw, cam = {}, {}
    for p in files:
        z = np.load(p, allow_pickle=True)
        rows = table[str(z["series_uid"])].values()
        m = np.array([[_num(r.get(a)) for a in CHAKSU_ATTRS] for r in rows], float)
        m[~(m > 0)] = np.nan
        name = Path(p).name
        with np.errstate(all="ignore"):
            raw[name] = np.nanmean(m, 0)
        cam[name] = str(z["device"])
    n_ratio = len(CHAKSU_RATIOS)
    out = {}
    for c in sorted(set(cam.values())):
        fs = [f for f in raw if cam[f] == c]
        med = np.nanmedian(np.stack([raw[f] for f in fs]), 0)
        for f in fs:
            v = raw[f].copy()
            v[n_ratio:] = v[n_ratio:] / med[n_ratio:]
            out[f] = v
    fill = np.nanmedian(np.stack(list(out.values())), 0)
    return {f: np.where(np.isfinite(v), v, fill) for f, v in out.items()}


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def histogram_levels(files) -> dict:
    """{file name: (P,) mean of each field's rating histogram} (LIDC-IDRI, LNDb)."""
    out = {}
    for p in files:
        H = np.asarray(np.load(p, allow_pickle=True)["opinion_fields"], float)
        H = H / np.clip(H.sum(1, keepdims=True), 1e-9, None)
        out[Path(p).name] = H @ np.arange(1, H.shape[1] + 1)
    return out


