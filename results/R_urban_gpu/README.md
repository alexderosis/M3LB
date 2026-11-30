# R_urban_gpu: laptop references for checking urban's solved wind on a GPU

What `bede/verify.sub` compares a device build against, through
`bede/compare_urban.py`. Made 2026-11-30 on the laptop (Apple M3, Kokkos
Threads backend, 4 threads, FP64) at commit 6cf2276 plus the flow-timing line
added to `demonstrator/urban.cpp` the same day.

| file | what |
|---|---|
| `blocks_heights.npy`, `blocks_meta.json` | the block city: `python3 tools/block_city.py results/R_urban_gpu/blocks` regenerates them byte for byte |
| `ref_2000.txt`, `ref_20000.txt` | urban's log at 2000 and 20000 wind steps: the references |
| `calibration/contract_{off,fast}_{2000,20000}.txt` | the same runs built with `-ffp-contract=off` and `=fast` |

The command, from the repo root (the only differences in `verify.sub` are the
paths and the absence of `--kokkos-num-threads`):

```bash
./build/demonstrator/urban -geom results/R_urban_gpu/blocks -out <dir> -mode solved -lateral periodic -bearing 270 -visc 8 -flow-steps 2000 -flow-tol 0 -diff 5 -minutes 1 -out-every 60 -src 30 48 1 --kokkos-num-threads=4
```

`-flow-tol 0` runs every step. Since the outlet fix of 2026-11-28 this case
does not settle -- its mean speed swings by a few per cent between probes --
so a tolerance-based stop would end two runs at different steps and make them
incomparable.

## What a rounding difference does to these numbers

A GPU does not round like the laptop: nvcc fuses multiply-adds by default.
Before deciding what to gate, the laptop was made to round differently too, by
rebuilding urban with FMA contraction off and fully on:

* **The arithmetic did change.** Of the 614,400 concentration values in the
  last frame, 3,719 to 4,716 differ between builds, by at most 3.3e-14 of the
  plume's peak at 2000 steps and 6.9e-14 at 20000 -- about four times more over
  ten times the steps, which is accumulation, not amplification.
* **No printed number moved.** Every row of the wind solve's mean |u| (nine
  significant figures, 4 and 40 rows), the peak speed, the three divergence
  statistics and the scalar mass agree to the last printed digit, at both
  lengths, for both rebuilds.

So the unsteadiness in this case is not chaotic over 20000 steps, and both
lengths can be gated: `compare_urban.py` asks for 1e-7 relative on the mean
|u| rows -- a hundred times the print resolution -- and one unit in the last
printed digit elsewhere. For scale, the outlet defect fixed on 2026-11-28
moved the mean |u| by per cent.

## Laptop throughput, for comparison

The wind solve (D3Q27 TRT, Esoteric Pull, FP64) ran at 30-38 MLUPS on four
threads of the M3; the D3Q7 scalar at 250-330. The verify job prints the
device's figures beside these.
