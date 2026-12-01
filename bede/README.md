# Running M3LB on Bede

Bede is the N8 CIR supercomputer at Durham. This directory runs the **Kokkos
tree** (`src/`, `demonstrator/`) on its GPUs, and in particular the solved
urban wind of `demonstrator/urban`. The CUDA code under `GPU/` cannot do that
job: it has no fluid outlet and no height-field driver (`CLAUDE.md`, "GPU/ is
D3Q27 only").

Facts about Bede below are from its documentation as read on 2026-11-30
(<https://bede-documentation.readthedocs.io>, source at
<https://github.com/N8-CIR-Bede/documentation>). Where the docs are silent, this
file says so instead of guessing.

---

## The two GPU families

| | GH200 | V100 |
|---|---|---|
| CPU | Grace, **aarch64** | POWER9, **ppc64le** |
| GPU per node | 1 x H100 96 GB (one node: 2 x 144 GB) | 4 x V100 32 GB |
| nodes | 8 | 32 |
| partitions | `gh`, `ghtest` | `gpu`, `test` (and `infer`, T4) |
| build on | `ghlogin -A <project>` (no GPU there) | `login1`/`login2`, which have V100s |
| CUDA module | `cuda/12.6.2` (documented) | **not documented** -- see below |
| Kokkos arch | `HOPPER90` | `VOLTA70` |
| build tree | `build-gh` | `build-v100` |

A binary for one does not run on the other. `bede/env.sh` keys everything off
`uname -m`, so the same commands work on both.

**Start on GH200**: more memory, several times the bandwidth, and a toolchain the
docs confirm. Use the V100s for many runs at once once the build is proven there.

**The V100 side has one hard requirement nobody has checked yet.** This tree is
C++20, so nvcc needs a gcc of 10 or newer (RHEL 8's system gcc is 8), and the
V100 is sm_70, which CUDA 13 no longer compiles for. So it needs a **CUDA 12**
module and a **gcc >= 10** module on ppc64le. Find them with
`module avail cuda gcc` and pass them as `BEDE_MODULES`; `env.sh` refuses to
guess and checks both versions before anything slow starts.

Limits that shape the jobs: every job needs `-A <project>`; `gpu` and `gh` cap
at **48 h**, `test` and `ghtest` at **30 min**; a job is given CPU cores and RAM
in proportion to its GPUs (one GH200 GPU = the whole node). No per-user job
limits are documented.

---

## One-time setup

```bash
ssh bede.dur.ac.uk          # the first login sets up MFA
cd /nobackup/projects/<project>
mkdir -p $USER && cd $USER
git clone -b mhd https://github.com/alexderosis/M3LB.git
```

**`-b mhd` matters**: GitHub's default branch is `main`, which has no `bede/`
directory and not the outlet fix of 2026-11-28.

Work in `/nobackup/projects/<project>`: fast Lustre, no quota, **not backed
up**. Home and `/projects/<project>` are 20 GB each. Treat the checkout as a
build directory that happens to contain a git clone; the copy that matters is
on GitHub, and results you want to keep come back to the laptop.

**No internet?** The docs do not say whether login nodes reach GitHub.
`build.sh` downloads two things from it -- Kokkos, and on GH200 a CMake if the
system one is older than the 3.22 Kokkos 5 requires (the docs give 3.20.2) --
and if either download fails it stops and prints the path it wanted. On the
laptop:

```bash
git clone --depth 1 -b 5.2.1 https://github.com/kokkos/kokkos.git kokkos-5.2.1-src
```

```bash
curl -fLO https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-aarch64.tar.gz
```

```bash
rsync -a kokkos-5.2.1-src cmake-3.31.6-linux-aarch64.tar.gz bede.dur.ac.uk:/nobackup/projects/<project>/$USER/
```

The Kokkos version must match `LBM_KOKKOS_VERSION` in `CMakeLists.txt`; the
CMake tarball is checked against Kitware's SHA-256 before it is unpacked. On
ppc64le Kitware ships no binary, so there a newer CMake has to come from
`module avail cmake` (the docs list only 3.18.4) and go into `BEDE_MODULES`.

---

## Build

GH200, from a Bede login node:

```bash
ghlogin -A <project> -c 8 --mem 32G --time 3:00:00
```

Give `--mem` explicitly: the docs say ghlogin's default is 16 GB in one
sentence and 1 GB in the next.

```bash
cd /nobackup/projects/<project>/$USER/M3LB && bash bede/build.sh
```

V100, on a login node:

```bash
BEDE_MODULES="<gcc module> <cuda 12 module>" bash bede/build.sh
```

The first run builds Kokkos 5.2.1 with its own `nvcc_wrapper` and installs it
**beside** the checkout (`kokkos-5.2.1-cuda-HOPPER90`), so re-cloning the repo
does not cost it again. That is the route the Colab T4 build took; the
project's own Kokkos download cannot be used for CUDA, because Kokkos wants its
`nvcc_wrapper` as the compiler before it has been fetched. Then it builds
`test_streaming` and `urban`, FP64, each target separately so that one nvcc
rejects does not stop the others. More targets: `bash bede/build.sh poiseuille
regularized`.

**The last nvcc build of this tree before Bede was Colab's, on 2026-08-23**, and
nothing before Bede records `urban` being compiled by nvcc at all (the Colab
build list does not include it). The first GH200 build (2026-12-01) stopped
`test_streaming` on one table in `src/boundary/Specular.hpp`, written after the
Colab build, that host compilers accept and nvcc does not; it is fixed, and its
banner says why. Nothing else in what `urban` and `test_streaming` include was
found by reading, but reading is not compiling. The nvcc restrictions this tree
works around are argued where they bite (`grep -rn NVCC src/`). Keep the
compiler output.

**Check the build before you queue for a GPU.** `build.sh` ends with
`built in build-gh: test_streaming urban` when both compiled, or
`FAILED: <targets>`. A verify job submitted after a failed build waits for a GPU
and then fails at the same compile.

---

## Verify -- before any production run

```bash
sbatch -A <project> -p ghtest bede/verify.sub         # GH200, from inside ghlogin
```

```bash
BEDE_MODULES="..." sbatch -A <project> -p test bede/verify.sub    # V100, from a login node
```

Submit from the repo root. It checks the build is FP64, recompiles whatever a
`git pull` changed, then:

1. **`tests/test_streaming`**: Esoteric Pull against TwoLattice through an open
   channel, once per outlet code. Bit-exact or FAIL. This is the first device
   run of the 2026-11-28 outlet fix; on a GPU the defect it removed would have
   been a real race, not a systematic error.
2. **`urban` on the block city** (`tools/block_city.py`), 2000 and 20000 wind
   steps, compared by `bede/compare_urban.py` with the laptop's logs in
   `results/R_urban_gpu/`. What is gated and why is in that folder's README.
3. **The wind solve's MLUPS**, printed beside the laptop's.

`VERIFY PASSED` or `VERIFY FAILED` is the last line of `bede_verify-<job>.log`;
the full logs are in `runs/bede_verify/<job>/`.

---

## Production

```bash
GEOM=geom/mcr BEARINGS="240 250 260 270" sbatch -A <project> -p gh --array=0-3 --time=6:00:00 bede/urban.sub
```

Make the geometry on the laptop with `tools/osm_city.py` (use `--lat/--lon`,
never `--place`, and `--fallback type` for new work -- `CLAUDE.md` says why) and
copy the `_heights.npy` / `_meta.json` pair over; Bede does not need to reach
OpenStreetMap. Every setting is an environment variable; the header of
`urban.sub` lists them, with four things to know first: the wind solve no longer
settles, so it runs a fixed `FLOW_STEPS`; urban cannot checkpoint, so a run must
fit in 48 h; one GPU per run; and memory.

Sizing, from the allocations (about 400 B a cell in FP64, 220 in FP32; not yet
measured on a device):

| grid | cells | FP64 | fits |
|---|---|---|---|
| 2 km at 5 m (400 x 400 x 60) | 9.6 M | ~4 GB | both |
| 2 km at 2.5 m | 77 M | ~31 GB | H100; V100 only in FP32 |
| 2 km at 2 m | 150 M | ~60 GB | H100 |

Output lands in `runs/urban/<geom>_b<bearing>_<job>/`: `run.log`, the wind as
`wind.vtk` and the concentration frames under `vtk/`. Bring back what you need
with `rsync`; `/nobackup` is not backed up.

---

## What these runs are, physically

Not an LES of the atmospheric boundary layer. The tree has **no subgrid
model**: the wind is a TRT solve at an effective viscosity (`VISC`, 8 m^2/s by
default) that a 5 m grid can carry, which is laminar-like flow around the
buildings -- channelling, wakes, recirculation, no resolved turbulence. A GPU
buys resolution, but without a closure the viscosity cannot follow it down: 2
and 4 m^2/s went non-finite on the Manchester crop, measured before the outlet
fix and worth re-testing on the block city first. See `doc/m3lb.tex`
Known limitations, item `lim:outletrev`, for which earlier urban numbers predate
that fix.
