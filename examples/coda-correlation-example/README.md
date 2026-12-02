# Coda Correlation Manual and Example

This manual demonstrates how to compute and stack inter-receiver coda cross-correlations across multiple seismic events in parallel (MPI) using `CS_InterRcv` from `sacpy.correlation_stack`.

---

## Workflow Overview

Given multi-event three-component (`Z`, `N`, `E`) seismograms stored in HDF5 files, `CS_InterRcv` performs the following steps:

1. **Time Windowing & Component Rotation**: Cuts the coda time window `cut_time_range` and rotates horizontal components (`N`, `E`) into event–receiver radial/transverse (`ERR`, `ERT`) or inter-receiver radial/transverse (`IRR`, `IRT`).
2. **Pre-processing**: Applies running-absolute-mean temporal normalization (`wtlen`, `wt_f1`, `wt_f2`) and spectral whitening (`wflen`) to traces participating in selected pairs.
3. **Spectral Cross-Correlation & Stacking**: Computes cross-correlations in the frequency domain (accelerated within `speedup_critical_frequency_band`) and accumulates them into distance bins on each MPI rank.
4. **MPI Reduction & Post-processing**: Reduces the stacked spectra across all MPI ranks to rank 0, transforms back to the time domain (`irfft`), and applies bandpass filtering, causal/acausal folding, time cutting, tapering, normalization, HDF5 output, and plotting.

5. **[Optional] Pair Selection**: Selects station pairs based on epicentral/azimuthal geometry (`daz_range`, `gcd_range`), station locations (`stlc_rect_boxes`), and/or great-circle path centers (`gc_center_rect_boxes`, `gc_center_circles`).

---

## Input HDF5 Data Format

Each input `.h5` file represents one event and contains:

| Dataset | Shape | Description |
| :--- | :--- | :--- |
| `dat` | `(3 * nsta, npts)` | 3-component (`Z`, `N`, `E`) waveforms ordered row-wise as `Z0, N0, E0, Z1, N1, E1, ...` (`float32`) |
| `hdr/stlo` | `(nsta,)` | Station longitudes in degrees |
| `hdr/stla` | `(nsta,)` | Station latitudes in degrees |
| `hdr/evlo` | `(nsta,)` or `(1,)` | Event longitude in degrees |
| `hdr/evla` | `(nsta,)` or `(1,)` | Event latitude in degrees |

---

## Example Script

Below is the example script for computing coda-correlation stack:

```python
#!/usr/bin/env python3

from mpi4py import MPI
mpi_comm = MPI.COMM_WORLD.Dup()
mpi_rank = mpi_comm.Get_rank()
mpi_ncpu = mpi_comm.Get_size()

import os, os.path
from glob import glob
import numpy as np
from h5py import File as h5_File
import pickle

from sacpy.correlation_stack import CS_InterRcv
from sacpy.utils import Logger, mpi_makedirs, TimeSummary


wd = 'your_working_directory'
#### Time window and distance bin settings
delta = 1
t0, t1 = 3*3600, 9*3600
cut_time_range = (t0, t1)
dist_range, dist_step = (0.5, 179.5), 1.0
#### Temporal normalization and spectral whitening settings
wtlen, wt_f1, wt_f2 = 128.0, 0.02, 0.066666
wflen = 0.02
whiten_taper_halfsize = 50
#### Post-processing settings
final_filter_band = (0.02, 0.066)
fold = True
cut  = (100, 3000)
taper_sec = 30
#### Input event HDF5 files distributed across MPI ranks
global_fnms = sorted(glob('your_input_files_directory/*h5'))[:4]
local_fnms = np.array_split(global_fnms, mpi_ncpu)[mpi_rank]
####
mpi_makedirs(mpi_comm, wd)
#### Component pairs to correlate and stack
vol = [ [(CS_InterRcv.Z,   CS_InterRcv.Z),   'Z-Z'    ],
        ]
###
for cc_pair, cc_tag in vol:
    #################################################################################
    mpi_comm.Barrier()
    #################################################################################
    log_dir = '%s/%s' % (wd, cc_tag)
    logger = Logger(log_dir=log_dir, mpi_comm=mpi_comm, rank_only='0')
    h5_ofnm = '%s/cc_%s.h5'  % (wd, cc_tag)
    fignm   = '%s/cc_%s.jpg' % (wd, cc_tag)
    pkl_fnm = '%s/cc_%s.pkl' % (wd, cc_tag)
    app = CS_InterRcv(  cc_pair,
                        delta=delta, nt=0, cut_time_range=cut_time_range,
                        dist_range=dist_range, dist_step=dist_step,
                        wtlen=wtlen, wt_f1=wt_f1, wt_f2=wt_f2, wflen=wflen, whiten_taper_halfsize=whiten_taper_halfsize,
                        speedup_critical_frequency_band=(0.02, 0.07),
                        log_print=logger, mpi_comm=mpi_comm)
    for idx, fnm in enumerate(local_fnms):
        with h5_File(fnm, 'r') as fid:
            zne_mat = fid['dat'][:]
            stlo_rad = np.deg2rad( fid['hdr/stlo'][:] ).astype(np.float32)
            stla_rad = np.deg2rad( fid['hdr/stla'][:] ).astype(np.float32)
            evlo_rad = np.deg2rad( fid['hdr/evlo'][:] ).astype(np.float32)
            evla_rad = np.deg2rad( fid['hdr/evla'][:] ).astype(np.float32)
        infost = '%d/%d %s' % (idx, len(local_fnms), fnm)
        app.add(zne_mat, stlo_rad, stla_rad, evlo_rad, evla_rad, infostr=infost,
                    flag_save_pair_selection_matrix=True,
                    intermediate_outfnm_prefix=False )
    #################################################################################
    result = app.mpi_finish(filter_band=final_filter_band, fold=fold, cut=cut, taper_sec=taper_sec, norm=True, ofnm=h5_ofnm)
    #################################################################################
    if mpi_rank == 0:
        app.plot(fignm, title=cc_tag)
        app.mpi_comm = None
    logger.close()
    mpi_comm.Barrier()
```


## Key Parameters

### 1. Component Pairs (`ch_pair_type`)

`CS_InterRcv` supports any pair `(ch1, ch2)` formed from the following 7 components:

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `CS_InterRcv.Z` | `0` | Vertical component (`Z`) |
| `CS_InterRcv.IRR` | `1` | Inter-receiver radial component (`IRR`, along the station–station great circle) |
| `CS_InterRcv.IRT` | `2` | Inter-receiver transverse component (`IRT`, perpendicular to the station–station great circle) |
| `CS_InterRcv.N` | `3` | North component (`N`) |
| `CS_InterRcv.E` | `4` | East component (`E`) |
| `CS_InterRcv.ERR` | `5` | Event–receiver radial component (`ERR`, along the source–receiver great circle) |
| `CS_InterRcv.ERT` | `6` | Event–receiver transverse component (`ERT`, perpendicular to the source–receiver great circle) |

### 2. Time, Distance Binning & Pre-processing (`CS_InterRcv.__init__`)

- `delta` (`float`): Sampling interval in seconds (e.g., `1.0`).
- `cut_time_range` (`tuple(float, float)`): Start and end time `(t0, t1)` in seconds to cut the coda window (e.g., `(3*3600, 7*3600)` for 3–7 hours after origin time).
- `dist_range` (`tuple(float, float)`), `dist_step` (`float`): Center range `(dist_min, dist_max)` and step size in degrees for stacking bins (e.g., `(0.5, 179.5)` with `1.0` degree step creates bins centered at `0.5°, 1.5°, ..., 179.5°`).
- `wtlen`, `wt_f1`, `wt_f2` (`float`): Half-window length in seconds (`wtlen`) and bandpass corner frequencies (`wt_f1`, `wt_f2` in Hz) for running-absolute-mean temporal normalization. Set `wtlen=None` to disable.
- `wflen` (`float`): Smoothing half-window width in Hz for spectral whitening. Set `wflen=None` to disable.
- `whiten_taper_halfsize` (`int`): Taper half-width in number of samples applied during temporal normalization and spectral whitening.
- `speedup_critical_frequency_band` (`tuple(float, float)`), `speedup_critical_level` (`float`): Restricts frequency-domain cross-correlation and whitening calculations to the active frequency band `[fmin, fmax]` (in Hz) to significantly speed up computation and reduce memory usage.

### 3. [Optional] Station-Pair Selection Criteria (`CS_InterRcv.__init__`)

- `daz_range` (`tuple` or array in degrees): Azimuth difference range `(daz_min, daz_max)` between two stations with respect to the source (modulo $180^\circ$).
- `gcd_range` (`tuple` or array in degrees): Range `(gcd_min, gcd_max)` of the source's angular distance to the great-circle plane connecting a station pair.
- `gc_center_rect_boxes` (`tuple` or `(N, 4)` array in degrees): Rectangular box(es) `(lon_min, lon_max, lat_min, lat_max)` on the northern hemisphere for selecting pairs by the normal/center of their great-circle plane (longitude in `[0, 360]`).    
- `gc_center_circles` (`tuple` or `(N, 3)` array in degrees): Circular area(s) `(lon_center, lat_center, radius)` for great-circle plane center selection.
- `stlc_rect_boxes` (`tuple` or `(N, 4)` array in degrees): Rectangular box(es) `(lon_min, lon_max, lat_min, lat_max)` requiring both stations to lie within the specified region(s).

### 4. Post-processing (`app.mpi_finish` / `app.finish`)

- `filter_band` (`tuple(float, float)`): Bandpass filter corners `(fmin, fmax)` in Hz applied to the stacked correlogram.
- `fold` (`bool`): If `True`, folds causal (`t > 0`) and acausal (`t < 0`) branches into the positive lag time axis `[0, tmax]`.
- `cut` (`tuple(float, float)`): Lag-time window `(tmin, tmax)` in seconds to cut the stacked correlogram (e.g., `(100, 3000)`).
- `taper_sec` (`float`): Taper width in seconds applied to both ends of each stacked trace.
- `norm` (`bool`): If `True`, normalizes each distance bin trace by its maximum amplitude.
- `ofnm` (`str`): Output HDF5 file path.

---

## Running the Script

Run with `mpirun` across multiple processes:

```bash
mpirun -np 4 python3 your_script_filename.py
```

---

## Output Files

For each component pair `<cc_tag>` (e.g., `IRR-IRR`), the script produces:

1. **`<wd>/cc_<cc_tag>.h5`**: Stacked correlogram HDF5 file containing:
   - `dat`: 2D `float32` array of shape `(nbins, nt)` with the stacked correlation waveforms.
   - `stack_count`: 1D `int32` array of shape `(nbins,)` recording the number of station pairs stacked in each distance bin.
   - HDF5 attributes: `cc_time` (`(t1, t2, delta)`), `stack_bin_centers`, `stack_bin_edges`, `stack_bin_step`, `filter_band`, `flag_fold`, `flag_cut`, `taper_sec`, `flag_norm`.
2. **`<wd>/cc_<cc_tag>.jpg`**: Correlogram image showing the 2D wavefield (`Time` vs. `Distance`) in the upper panel and the pair-count histogram in the lower panel.
3. **`<wd>/<cc_tag>/log_*.txt`**: Per-rank execution logs and timing breakdown from `Logger` and `TimeSummary`.

---

## Reading and Plotting Output Correlograms

You can reload, post-process, and plot the output `.h5` correlogram files using `rd_proc_correlogram` and `plot_correlogram` from `sacpy.correlation_stack`:

- **`rd_proc_correlogram(h5file, filter_band=(0.02, 0.06666), taper_sec=50, taper_dist_range=(-1.0, 180.0), cut_sec=(0, 3000), norm=100)`**:
  Reads the stacked correlogram from `h5file` and sequentially applies:
  1. Bandpass filtering (`filter_band`),
  2. Tapering (`taper_sec`) for traces within `taper_dist_range`,
  3. Time window cutting (`cut_sec`),
  4. Trace normalization (`norm=True` for max-amplitude normalization, `norm=False` for none, or a number in `(0, 100]` for percentile normalization).

  Returns `(stack_mat, stack_count, stack_bin_centers, (cc_t1, cc_t2, delta))`.

- **`plot_correlogram(stack_mat, stack_count, stack_bin_centers, cc_time_range, ...)`**:
  Plots the 2D correlogram wavefield (`ax`) and optional station-pair count histogram (`hax`), supporting both image mode (`plot_im=True`) and wiggle waveform mode (`plot_waveforms=True`).

### Example: Multi-Component Correlogram Comparison

```python
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sacpy.utils import mpi_makedirs
from sacpy.correlation_stack import plot_correlogram, rd_proc_correlogram

plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 6

wd = 'your_working_directory'
mpi_makedirs(None, wd)
fnms = ['your_output_directory1/cc_Z-Z.h5', 
        'your_output_directory2/cc_Z-Z.h5', 
        'your_output_directory3/cc_Z-Z.h5', 
]
vmin, vmax = -0.6, 0.6
cc_cmap = 'bone_r'

fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(
    2, 3, figsize=(10, 6),
    gridspec_kw={'height_ratios': [10, 1], 'hspace': 0.02, 'wspace': 0.05}
)

for ax, axh, fnm in zip((ax1, ax2, ax3), (ax4, ax5, ax6), fnms):
    cc_tag = fnm.split('/')[-1].replace('.h5', '').replace('cc_', '')
    tmp = rd_proc_correlogram(fnm, filter_band=(0.02, 0.06666),
                              taper_sec=250, taper_dist_range=(-1, 30),
                              cut_sec=None, norm=True)
    stack_mat, stack_count, stack_bin_centers, (cc_t1, cc_t2, delta) = tmp
    plot_correlogram(stack_mat, stack_count, stack_bin_centers, (cc_t1, cc_t2),
                     vmin=vmin, vmax=vmax, cmap=cc_cmap, bar_color='#7A8397',
                     ax=ax, hax=axh)
    ax.set_title('%s' % cc_tag)

for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
    ax.set_xlim((0, 180))
    ax.set_xticks(np.arange(0, 181, 30))
for ax in [ax1, ax2, ax3]:
    ax.set_xticklabels([])
    ax.set_ylim((cc_t1, 3000))
    ax.grid(True, lw=0.5)
for ax in [ax4, ax5, ax6]:
    ax.set_xlabel('Inter-Receiver Distance ($\\degree$)', fontsize=6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: '%.0e' % x))
ax4.set_ylabel('Number of\nreceiver pairs')
for ax in [ax2, ax3, ax5, ax6]:
    ax.set_yticklabels([])
    ax.set_ylabel('')

figname = '%s/cc.jpg' % wd
plt.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.1)
```



## Citations

Please consider cite:

1. Wang, S., Tkalčić, H. Scanning for planetary cores with single-receiver intersource correlations. Nat Astron 6, 1272–1279 (2022). [https://doi.org/10.1038/s41550-022-01796-8](https://doi.org/10.1038/s41550-022-01796-8)
2. Wang, S., Tkalčić, H. Seismic event coda-correlation's formation: implications for global seismology. GJI, 222(2), pp.1283-1294 (2020). [https://doi.org/10.1093/gji/ggaa259](https://doi.org/10.1093/gji/ggaa259)