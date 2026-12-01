# bede/env.sh -- SOURCED by build.sh and the job scripts, never run.
#
# Bede has two GPU families on two CPU architectures, and a binary built for one
# does not run on the other (Bede's docs: "Software must be compiled for each
# CPU architecture"). So everything here keys off `uname -m`:
#
#   aarch64  GH200: one H100 96 GB per node, partitions gh / ghtest
#            Kokkos arch HOPPER90, build tree build-gh
#   ppc64le  POWER9 + 4 x V100 32 GB per node, partitions gpu / test
#            Kokkos arch VOLTA70,  build tree build-v100
#
# Sets BEDE_KIND, BEDE_ARCH, BEDE_BUILD (relative to the repo root),
# BEDE_KOKKOS (the Kokkos install prefix) and loads the modules.
#
# MODULES. The only module Bede's documentation names for CUDA is cuda/12.6.2,
# documented on the Grace-Hopper side, so that is the aarch64 default. The
# ppc64le side is NOT documented, and there it matters twice over: this tree is
# C++20, so nvcc needs a gcc of 10 or newer and RHEL 8's system gcc is 8; and
# the V100 is sm_70, which CUDA 13 no longer compiles for. So on ppc64le this
# refuses to guess -- set BEDE_MODULES to what `module avail cuda gcc` offers,
# e.g.  BEDE_MODULES="gcc/12.2 cuda/12.4"  -- and the checks below say whether
# the result is usable. BEDE_MODULES overrides the aarch64 default as well.
#
# The Kokkos install lives BESIDE the checkout, not in it, so that deleting or
# re-cloning the repository does not cost the Kokkos build. Override with
# BEDE_KOKKOS.
#
# CMAKE. Kokkos 5 needs CMake 3.22 or newer (its cmake_minimum_required), and
# Bede's docs give 3.20.2 as the aarch64 default and a 3.18.4 module on ppc64le.
# build.sh fetches Kitware's binary BESIDE the checkout when the system one is
# too old; it is put on PATH here, so that the job scripts' `cmake --build` runs
# the same cmake that configured the tree.

ROOT=${ROOT:-${M3LB_ROOT:-$PWD}}
KV=$(sed -n 's/^set(LBM_KOKKOS_VERSION "\([0-9.]*\)".*/\1/p' "$ROOT/CMakeLists.txt")
if [ -z "$KV" ]; then
  echo "bede/env.sh: cannot read LBM_KOKKOS_VERSION from $ROOT/CMakeLists.txt" >&2
  return 1
fi

case "$(uname -m)" in
  aarch64)
    BEDE_KIND=gh;   BEDE_ARCH=HOPPER90; BEDE_BUILD=build-gh
    : "${BEDE_MODULES:=cuda/12.6.2}" ;;
  ppc64le)
    BEDE_KIND=v100; BEDE_ARCH=VOLTA70;  BEDE_BUILD=build-v100
    if [ -z "${BEDE_MODULES:-}" ]; then
      echo "bede/env.sh: this is a ppc64le (POWER9/V100) node -- Bede's login nodes are." >&2
      echo "             For the GH200, start  ghlogin -A <project> -c 8 --mem 32G --time 3:00:00" >&2
      echo "             and run this again inside it. For the V100s, set BEDE_MODULES to a" >&2
      echo "             CUDA 12 module and a gcc >= 10 module, from:  module avail cuda gcc" >&2
      return 1
    fi ;;
  *)
    echo "bede/env.sh: $(uname -m) is not a Bede architecture (aarch64 or ppc64le)" >&2
    return 1 ;;
esac

BEDE_KOKKOS=${BEDE_KOKKOS:-$(dirname "$ROOT")/kokkos-$KV-cuda-$BEDE_ARCH}

BEDE_CMAKE_VERSION=3.31.6
BEDE_CMAKE_DIR=$(dirname "$ROOT")/cmake-$BEDE_CMAKE_VERSION-linux-$(uname -m)
[ -x "$BEDE_CMAKE_DIR/bin/cmake" ] && export PATH="$BEDE_CMAKE_DIR/bin:$PATH"
bede_cmake_version() { cmake --version 2>/dev/null | sed -n 's/^cmake version \([0-9.]*\).*/\1/p'; }
bede_cmake_ok() {
  local v; v=$(bede_cmake_version)
  [ -n "$v" ] && [ "$(printf '%s\n' 3.22 "$v" | sort -V | head -1)" = 3.22 ]
}

# `module` is a shell function defined by the login profile. A script started as
# `bash bede/build.sh` from a login shell may not inherit it; initialise it here
# rather than fail on the first module load with "command not found".
if ! type module > /dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    # shellcheck disable=SC1090
    [ -f "$f" ] && . "$f" && break
  done
fi

# shellcheck disable=SC2086   # word splitting of the module list is intended
module load $BEDE_MODULES || { echo "bede/env.sh: module load $BEDE_MODULES failed" >&2; return 1; }

# The two version checks that decide whether a build can work at all, made
# before anything slow starts.
if ! command -v nvcc > /dev/null; then
  echo "bede/env.sh: no nvcc after loading '$BEDE_MODULES'" >&2; return 1
fi
CUDA_MAJOR=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
GCC_MAJOR=$(g++ -dumpfullversion 2>/dev/null | cut -d. -f1)
if [ "${CUDA_MAJOR:-0}" -lt 12 ]; then
  echo "bede/env.sh: CUDA $CUDA_MAJOR cannot compile C++20; need CUDA 12" >&2; return 1
fi
if [ "$BEDE_KIND" = v100 ] && [ "$CUDA_MAJOR" -ge 13 ]; then
  echo "bede/env.sh: CUDA $CUDA_MAJOR has dropped sm_70 (V100); load a CUDA 12 module" >&2; return 1
fi
if [ "${GCC_MAJOR:-0}" -lt 10 ]; then
  echo "bede/env.sh: g++ $GCC_MAJOR is too old for C++20; load a gcc >= 10 module" >&2; return 1
fi
echo "bede: $BEDE_KIND ($(uname -m)), Kokkos $KV arch $BEDE_ARCH, CUDA $CUDA_MAJOR, g++ $GCC_MAJOR, cmake $(bede_cmake_version), modules: $BEDE_MODULES"
