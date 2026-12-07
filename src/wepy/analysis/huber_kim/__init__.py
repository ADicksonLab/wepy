"""Analysis utilities for Huber-Kim (variable-population) WE runs.

Use these instead of the general wepy functions for files written with
:class:`wepy.resampling.resamplers.huber_kim.HuberKimResampler`:

- ``wepy.analysis.parents.resampling_panel`` (and ``parent_panel``,
  ``net_parent_table``, ``ContigTree``) assume one fixed-width resampling
  step per cycle and fail on Huber-Kim files.
- ``WepyHDF5.get_run_trace_fields`` / ``run_trace_to_mdtraj`` assume frame
  index == cycle index and silently return frames from the wrong cycle when
  the walker count changes.

Nothing in the general wepy analysis pipeline is modified; REVO and WExplore
users are unaffected. See README.md in this folder for a worked example.
"""

from wepy.analysis.huber_kim.bins import (
    bin_visits,
    cycle_summary,
    occupancy,
    resampler_table,
)
from wepy.analysis.huber_kim.checks import check_file, check_run
from wepy.analysis.huber_kim.frames import (
    FrameIndexer,
    get_trace_fields,
    trace_frames,
    trace_to_mdtraj,
    walkers_per_cycle,
)
from wepy.analysis.huber_kim.lineage import (
    Contig,
    ancestors,
    contig_parent_table,
    cycle_net_parents,
    parent_table,
    parent_table_from_steps,
    post_resampling_weights,
    resampling_steps,
    steps_from_records,
)

__all__ = [
    "check_file", "check_run",
    "resampling_steps", "steps_from_records", "parent_table", "parent_table_from_steps", "cycle_net_parents",
    "contig_parent_table", "Contig", "ancestors", "post_resampling_weights",
    "FrameIndexer", "walkers_per_cycle", "trace_frames", "get_trace_fields", "trace_to_mdtraj",
    "resampler_table", "occupancy", "cycle_summary", "bin_visits",
]
