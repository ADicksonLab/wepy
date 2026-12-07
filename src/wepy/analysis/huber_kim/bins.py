"""Bin occupancy and weight summaries from the Huber-Kim resampler records.

``HuberKimResampler`` writes one record per occupied bin per cycle with the
fields ``bin_idx``, ``target_count``, ``pre_count``, ``post_count``,
``bin_weight`` and ``ideal_weight`` (in ``runs/<run>/resampler``).
"""

import numpy as np
import pandas as pd

RESAMPLER_FIELDS = (
    "bin_idx", "target_count", "pre_count", "post_count", "bin_weight", "ideal_weight",
)


def resampler_table(wepy_h5, run_idx):
    """All resampler records of a run as a DataFrame (one row per bin per cycle)."""
    grp = wepy_h5.run(run_idx)["resampler"]
    missing = [f for f in RESAMPLER_FIELDS if f not in grp]
    if missing:
        raise ValueError(f"run {run_idx} has no Huber-Kim resampler fields {missing}")
    data = {"cycle_idx": np.asarray(grp["_cycle_idxs"][:]).reshape(-1)}
    for f in RESAMPLER_FIELDS:
        data[f] = np.asarray(grp[f][:]).reshape(-1)
    return pd.DataFrame(data).sort_values(["cycle_idx", "bin_idx"]).reset_index(drop=True)


def occupancy(wepy_h5, run_idx, value="pre_count"):
    """Cycles x bins table of one resampler field (unoccupied bins are 0).

    ``value='pre_count'`` gives walkers per bin after dynamics (before
    resampling); ``'bin_weight'`` gives the probability in each bin.
    """
    table = resampler_table(wepy_h5, run_idx)
    pivot = table.pivot(index="cycle_idx", columns="bin_idx", values=value).fillna(0)
    return pivot.astype(table[value].dtype) if value.endswith("count") else pivot


def cycle_summary(wepy_h5, run_idx):
    """One row per cycle: walker counts, occupied bins, highest bin, total weight."""
    table = resampler_table(wepy_h5, run_idx)
    g = table.groupby("cycle_idx")
    return pd.DataFrame({
        "n_walkers_pre": g["pre_count"].sum(),
        "n_walkers_post": g["post_count"].sum(),
        "n_bins_occupied": g["bin_idx"].count(),
        "highest_bin": g["bin_idx"].max(),
        "total_weight": g["bin_weight"].sum(),
    })


def bin_visits(wepy_h5, run_idx):
    """Per bin: cycles occupied, first cycle reached, min and max bin weight."""
    table = resampler_table(wepy_h5, run_idx)
    g = table.groupby("bin_idx")
    return pd.DataFrame({
        "cycles_occupied": g["cycle_idx"].count(),
        "first_cycle": g["cycle_idx"].min(),
        "min_weight": g["bin_weight"].min(),
        "max_weight": g["bin_weight"].max(),
    })
