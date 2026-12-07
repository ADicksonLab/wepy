"""Detect runs that the general wepy analysis functions cannot handle."""

import numpy as np

from wepy.analysis.huber_kim.lineage import resampling_steps, walkers_per_cycle_from_steps

UNSAFE_GENERAL = (
    "wepy.analysis.parents.resampling_panel (and parent_panel, net_parent_table, ContigTree)",
    "WepyHDF5.get_run_trace_fields / get_trace_fields / run_trace_to_mdtraj",
)
SAFE_REPLACEMENTS = (
    "wepy.analysis.huber_kim.parent_table / contig_parent_table",
    "wepy.analysis.parents.ancestors (unchanged, with the table above)",
    "wepy.analysis.huber_kim.get_trace_fields / trace_to_mdtraj",
)


def check_run(wepy_h5, run_idx):
    """Describe one run's resampling structure.

    Returns a dict with the walker-count range, the maximum number of
    resampling steps per cycle, and whether the general wepy lineage and
    frame functions are safe to use on it.
    """
    steps = resampling_steps(wepy_h5, run_idx)
    n_walkers = walkers_per_cycle_from_steps(steps)
    max_steps = max(len(s) for s in steps)
    variable = bool(n_walkers.min() != n_walkers.max())
    general_ok = not variable and max_steps == 1
    return {
        "run_idx": int(run_idx),
        "n_cycles": len(steps),
        "min_walkers": int(n_walkers.min()),
        "max_walkers": int(n_walkers.max()),
        "variable_population": variable,
        "max_steps_per_cycle": int(max_steps),
        "general_functions_safe": general_ok,
    }


def check_file(wepy_h5, verbose=True):
    """Check every run in an open WepyHDF5 file; optionally print a summary."""
    results = [check_run(wepy_h5, int(r)) for r in wepy_h5.run_idxs]
    if verbose:
        for res in results:
            print(
                f"run {res['run_idx']}: {res['n_cycles']} cycles, "
                f"{res['min_walkers']}-{res['max_walkers']} walkers, "
                f"up to {res['max_steps_per_cycle']} resampling steps per cycle"
            )
        if not all(r["general_functions_safe"] for r in results):
            print("Do NOT use on this file:")
            for name in UNSAFE_GENERAL:
                print(f"  - {name}")
            print("Use instead:")
            for name in SAFE_REPLACEMENTS:
                print(f"  - {name}")
        else:
            print("Fixed walker count and one step per cycle: general wepy functions are safe.")
    return results
