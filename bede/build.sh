#!/bin/bash
#==============================================================================
#  Build the Kokkos tree for Bede's GPUs: Kokkos once per architecture, then
#  the two targets the verify job needs (urban, test_streaming).
#
#  Run it on a node of the architecture you will RUN on:
#      GH200 (aarch64):  ghlogin -A <project> -c 16 --time 2:00:00
#                        bash bede/build.sh
#      V100 (ppc64le):   on login1/login2 (bede.dur.ac.uk)
#                        BEDE_MODULES="<gcc module> <cuda 12 module>" bash bede/build.sh
#  More targets:  bash bede/build.sh poiseuille regularized ...
#
#  WHY KOKKOS IS INSTALLED SEPARATELY. The project can fetch Kokkos itself, and
#  does on a laptop, but not for CUDA: Kokkos wants CMAKE_CXX_COMPILER to be its
#  own nvcc_wrapper, which does not exist until Kokkos has been fetched. This is
#  the route the Colab T4 build took (colab_gpu_test.ipynb, section 3), and
#  CMakeLists.txt's resolution order already prefers an installed Kokkos.
#
#  NETWORK. Kokkos' source comes from GitHub. Bede's docs do not say whether the
#  login nodes reach the internet; if the clone fails, copy a checkout from a
#  machine that does (bede/README.md shows how) to the path printed below.
#
#  THE STUBS. ghlogin has no GPU and so no libcuda; linking needs the stub that
#  ships with the toolkit, per Bede's docs. It is set HERE and not in env.sh: on
#  a GPU node a stub libcuda ahead of the real driver fails every launch.
#
#  TARGETS ARE BUILT ONE BY ONE, so a case nvcc rejects does not stop the ones
#  it accepts. Not every executable in this tree compiles under nvcc (the
#  Colab notes record decaying_flows), and none of these has been tried on a
#  V100 or an H100 yet.
#==============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# shellcheck source=bede/env.sh
source bede/env.sh

JOBS=${JOBS:-$(nproc)}
export LD_LIBRARY_PATH=/usr/lib64:${CUDA_HOME:+$CUDA_HOME/lib64/stubs:}${LD_LIBRARY_PATH:-}

#---- 1. Kokkos, once per architecture ----------------------------------------
if [ ! -x "$BEDE_KOKKOS/bin/nvcc_wrapper" ]; then
  SRC=${BEDE_KOKKOS_SRC:-$(dirname "$ROOT")/kokkos-$KV-src}
  if [ ! -f "$SRC/CMakeLists.txt" ]; then
    echo "== cloning Kokkos $KV into $SRC"
    if ! git clone --depth 1 -b "$KV" https://github.com/kokkos/kokkos.git "$SRC"; then
      echo "Could not clone Kokkos. Copy a Kokkos $KV checkout to $SRC" >&2
      echo "(see bede/README.md, 'No internet'), then re-run." >&2
      exit 1
    fi
  fi
  echo "== building Kokkos $KV for $BEDE_ARCH into $BEDE_KOKKOS"
  BK=$(dirname "$ROOT")/kokkos-$KV-build-$BEDE_ARCH
  cmake -S "$SRC" -B "$BK" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$BEDE_KOKKOS" \
        -DCMAKE_CXX_COMPILER="$SRC/bin/nvcc_wrapper" \
        -DCMAKE_CXX_STANDARD=20 \
        -DKokkos_ENABLE_SERIAL=ON \
        -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_LAMBDA=ON \
        -DKokkos_ARCH_"$BEDE_ARCH"=ON
  cmake --build "$BK" -j "$JOBS" --target install
else
  echo "== Kokkos found at $BEDE_KOKKOS"
fi

#---- 2. the tree, FP64 --------------------------------------------------------
# FP64 because both GPUs run it at half the FP32 rate (not 1/32 or 1/64 as on a
# consumer card), and because the verify job compares against FP64 references.
cmake -S "$ROOT" -B "$ROOT/$BEDE_BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="$BEDE_KOKKOS/bin/nvcc_wrapper" \
      -DCMAKE_PREFIX_PATH="$BEDE_KOKKOS" \
      -DLBM_PRECISION=double > /dev/null

TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=(test_streaming urban)
ok=(); bad=()
for t in "${TARGETS[@]}"; do
  echo "== building $t"
  if cmake --build "$ROOT/$BEDE_BUILD" --target "$t" -j "$JOBS"; then ok+=("$t"); else bad+=("$t"); fi
done
echo
echo "built in $BEDE_BUILD: ${ok[*]:-none}"
if [ ${#bad[@]} -gt 0 ]; then
  echo "FAILED: ${bad[*]}   -- the compiler output is above; keep it"
  exit 1
fi
