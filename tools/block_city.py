#!/usr/bin/env python3
"""A synthetic block city in the HeightField format, for checking the solved
urban wind on a new machine.

    python3 tools/block_city.py results/R_urban_gpu/blocks

writes <prefix>_heights.npy + <prefix>_meta.json, the pair
src/io/HeightField.hpp reads and demonstrator/urban takes as -geom.

WHY A SYNTHETIC CITY AND NOT A REAL ONE. A reference that has to travel to a
cluster must be reproducible from the repository alone, offline, in seconds.
An OpenStreetMap raster needs a network query whose answer drifts (CLAUDE.md
records 99.91 % agreement seven weeks apart) and a 4 MB cache to pin it. This
is stdlib-only and deterministic: a fixed linear congruential generator, so
the same bytes come out on any machine and the committed copy under
results/R_urban_gpu can be regenerated and compared with `cmp`.

WHAT IT IS. 160 x 96 x 40 cells at 5 m: 800 m along the wind, 480 m across,
200 m tall. 40 m square blocks on a 60 m pitch -- 20 m streets -- with heights
15-50 m, and one 100 m tower in the third row, which is what puts a wake in the
field worth looking at. 100 m of open fetch upstream and at least 200 m
downstream. The y period is a whole number of blocks and the first and last
rows are streets, so with -lateral periodic the seam mismatch is exactly zero
(urban prints it).

It is the case on which FluidSolver's outlet defect was diagnosed and its fix
measured on 2026-11-28 (peak 46.3 -> 13.8 m/s): see the run_step banner.

INDEX ORDER is i*ny + j, easting slow, as HeightField.hpp requires. The
transposed j*nx + i rotates the city and changes no total.
"""
import array
import json
import os
import sys

NX, NY, NZ, DX = 160, 96, 40, 5.0
BLOCK, STREET = 8, 4                  # cells: 40 m blocks, 20 m streets
X0, XEND_CLEAR = 20, 40               # 100 m fetch, >= 200 m behind the city
TOWER = (2, 4)                        # (row along x, column along y)


def heights():
    seed = 12345

    def rnd():                        # glibc's LCG constants; any fixed choice works
        nonlocal seed
        seed = (1103515245 * seed + 12345) % (1 << 31)
        return seed / float(1 << 31)

    h = [0.0] * (NX * NY)
    for bi, i0 in enumerate(range(X0, NX - XEND_CLEAR - BLOCK + 1, BLOCK + STREET)):
        for bj, j0 in enumerate(range(2, NY - BLOCK + 1, BLOCK + STREET)):
            H = 15.0 + 35.0 * rnd()
            if (bi, bj) == TOWER:
                H = 100.0
            for i in range(i0, i0 + BLOCK):
                for j in range(j0, j0 + BLOCK):
                    h[i * NY + j] = H
    return h


def npy_write(path, data, shape):
    hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }" % shape
    pad = 64 - (10 + len(hdr) + 1) % 64
    hdr = hdr + " " * (pad if pad != 64 else 0) + "\n"
    buf = array.array("f", data)
    if sys.byteorder == "big":
        buf.byteswap()
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr.encode("latin-1"))
        f.write(buf.tobytes())


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: block_city.py <out_prefix>")
    out = sys.argv[1]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    h = heights()
    npy_write(out + "_heights.npy", h, (NX, NY))
    built = sum(1 for v in h if v > 0) / len(h)
    with open(out + "_meta.json", "w") as f:
        json.dump({"place": "synthetic block city (tools/block_city.py)",
                   "nx": NX, "ny": NY, "nz": NZ, "dx": DX, "dz": DX,
                   "built_fraction": built}, f, indent=2)
        f.write("\n")
    print(f"{out}: {NX}x{NY}x{NZ} at {DX} m, built {100 * built:.1f}%, "
          f"tallest {max(h):.0f} m")


if __name__ == "__main__":
    main()
