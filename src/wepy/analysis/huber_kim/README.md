# `wepy.analysis.huber_kim`

Analysis utilities for weighted-ensemble runs made with
`wepy.resampling.resamplers.huber_kim.HuberKimResampler`.

Huber–Kim (binned WE) differs from REVO and WExplore in two ways that matter
for analysis:

1. **The walker count changes** from cycle to cycle (occupied bins × walkers per bin).
2. **Each cycle has many resampling steps** (one per split or merge), each with
   its own width.

The general wepy analysis code assumes a fixed walker count and one step per
cycle. Nothing in it has been changed, so REVO/WExplore users are unaffected.
For Huber–Kim files, use this package instead.

## Do not use on Huber–Kim files

| General function | What goes wrong |
|---|---|
| `wepy.analysis.parents.resampling_panel` (and `parent_panel`, `net_parent_table`, `ContigTree`) | Crashes with `IndexError` (records are grouped into steps in the wrong order). |
| `WepyHDF5.get_run_trace_fields`, `get_trace_fields`, `run_trace_to_mdtraj` | **Silently returns frames from the wrong cycle** for walker slots that are not occupied every cycle (frame index ≠ cycle index). |

`wepy.analysis.parents.ancestors` itself is fine: it only needs a correct
parent table. It is re-exported here unchanged.

## Use instead

| Task | Function |
|---|---|
| Check a file | `check_file(wh)` |
| Parent table for one run | `parent_table(wh, run_idx)` |
| Parent table across continued runs (run 0 → run 1 …) | `contig_parent_table(wh, [0, 1])` → `Contig` |
| Lineage of a walker | `ancestors(table, cycle_idx, walker_idx)` |
| Frames / coordinates for a lineage | `get_trace_fields(wh, trace, fields, run_idx=… or contig=…)` |
| mdtraj trajectory for a lineage | `trace_to_mdtraj(wh, trace, run_idx=… or contig=…)` |
| (slot, cycle) → frame index | `FrameIndexer(walkers_per_cycle(wh, run_idx))` |
| Bin occupancy / weights | `resampler_table`, `occupancy`, `cycle_summary`, `bin_visits` |

## Conventions

- `parent_table[c][j]` = the walker (trajectory slot) in cycle `c` that
  walker `j` of cycle `c + 1` descends from. The table is ragged: row `c` has
  one entry per walker of cycle `c + 1`.
- A trace is a list of `(walker_idx, cycle_idx)`, oldest first, as returned by
  `ancestors`. With a `Contig`, `cycle_idx` is the *global* cycle across runs
  (`contig.local(c)` gives `(run_idx, cycle_in_run)`).
- Stored trajectory frames (and walker pickles from `WalkerPklReporter`) are
  the walkers **after dynamics, before resampling**.
- Continued runs: `contig_parent_table` checks the stored weights to decide
  whether the next run started from the previous run's last frames (what a
  restart from `WalkerPklReporter` pickles gives, `join='frames'`) or from its
  resampled walkers (`join='resampled'`), and raises if neither matches.

## Example

```python
from wepy.hdf5 import WepyHDF5
import wepy.analysis.huber_kim as hk

wh = WepyHDF5("wepy.results.h5", mode="r")
with wh:
    hk.check_file(wh)                              # prints which functions are safe

    contig = hk.contig_parent_table(wh, [0, 1])    # or: table = hk.parent_table(wh, 0)
    last = contig.n_cycles - 1
    trace = hk.ancestors(contig.parent_table, last, 0)

    traj = hk.trace_to_mdtraj(wh, trace, contig=contig)
    traj.save_dcd("lineage_walker0.dcd")

    print(hk.bin_visits(wh, 1))                    # cycles per bin, first visit, weights
```
