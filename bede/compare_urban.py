#!/usr/bin/env python3
"""Compare two demonstrator/urban logs: a reference and a run to be checked.

    python3 bede/compare_urban.py REF.log RUN.log [--gate]

Reads only what urban PRINTS -- the convergence table of the wind solve, the
peak speed, the three divergence statistics and the scalar's mass table -- so it
needs no field files and works on any two logs of the same case. With --gate it
exits 1 unless every gated number agrees; without, it only reports.

WHAT IS GATED, AND AT WHAT TOLERANCE. Every row of the wind solve's mean |u|
(printed to nine significant figures) must agree to REL_MEAN relative, and the
peak, the divergence RMS values and the scalar's in-domain mass to one unit in
the last digit printed. A device does not round like the laptop -- nvcc fuses
multiply-adds by default -- so bit agreement is not the test. What a rounding
difference CAN do to these numbers was measured on the laptop by recompiling
with -ffp-contract=off and =fast (results/R_urban_gpu/README.md has the
figures); REL_MEAN sits far above that and far below anything a wrong boundary
or a wrong kernel produces (the outlet defect moved the mean by per cent).

Both logs must say FP64 and must have run the same steps; a mismatch there is
reported as a failure of the comparison rather than of the code.
"""
import math
import re
import sys

REL_MEAN = 1e-7


def parse(path):
    d = {"probe": {}, "scalar": {}, "precision": None}
    num = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"
    for line in open(path, errors="replace"):
        m = re.search(r"Urban pollutant dispersion\s+\S+\s+(FP\d+)", line)
        if m:
            d["precision"] = m.group(1)
        m = re.match(rf"^\s+(\d+)\s+({num})\s+({num})\s*$", line)
        if m:
            d["probe"][int(m.group(1))] = (float(m.group(2)), m.group(2))
        m = re.search(rf"solved: peak \|u\| ({num}) lattice", line)
        if m:
            d["peak"] = (float(m.group(1)), m.group(1))
        m = re.search(rf"div u:\s+RMS ({num}) \(max ({num})\) over (\d+) (open|wall-adjacent|cells 3)", line)
        if m:
            key = {"open": "div_open", "wall-adjacent": "div_wall", "cells 3": "div_interior"}[m.group(4)]
            d[key] = (float(m.group(1)), m.group(1))
        m = re.match(rf"^\s+({num})\s+({num})\s+({num})\s+({num})%\s+({num})%\s+({num})\s+({num})\s*$", line)
        if m:
            d["scalar"][m.group(1)] = (float(m.group(2)), m.group(2))
        m = re.search(rf"flow:\s+(\d+) steps, ({num}) s stepping \(({num}) MLUPS\) \+ ({num}) s probing", line)
        if m:
            d["flow"] = (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
        m = re.search(rf"(\d+) steps in ({num}) s wall\s+\(({num}) MLUPS\)", line)
        if m:
            d["scalar_mlups"] = float(m.group(3))
    return d


def last_digit_unit(text):
    """One unit in the last printed digit of a number written as text."""
    mant, _, exp = text.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-decimals + (int(exp) if exp else 0))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gate = "--gate" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    ref, run = parse(args[0]), parse(args[1])
    rows, ok = [], True

    def check(name, a, b, tol, rel):
        nonlocal ok
        if a is None or b is None:
            rows.append((name, a and a[1], b and b[1], "", "MISSING"))
            ok = False
            return
        diff = abs(a[0] - b[0])
        shown = diff / abs(a[0]) if rel and a[0] != 0 else diff
        good = shown <= tol
        ok &= good
        rows.append((name, a[1], b[1], f"{shown:.2e}", "ok" if good else "FAIL"))

    if ref["precision"] != "FP64" or run["precision"] != "FP64":
        print(f"precision: reference {ref['precision']}, run {run['precision']} -- both must be FP64")
        ok = False
    steps_ref, steps_run = sorted(ref["probe"]), sorted(run["probe"])
    if steps_ref != steps_run:
        print(f"the wind solves sampled different steps ({len(steps_ref)} vs {len(steps_run)} rows); "
              "were they run with the same -flow-steps and -flow-tol 0?")
        ok = False
    for s in steps_ref:
        check(f"mean |u| at {s:>6d}", ref["probe"].get(s), run["probe"].get(s), REL_MEAN, True)
    for key, name in (("peak", "peak |u| (lattice)"), ("div_open", "div u RMS, open"),
                      ("div_wall", "div u RMS, wall-adjacent"), ("div_interior", "div u RMS, interior")):
        a, b = ref.get(key), run.get(key)
        tol = last_digit_unit(a[1]) * 1.0001 if a else 0.0
        check(name, a, b, tol, False)
    for t in ref["scalar"]:
        a, b = ref["scalar"][t], run["scalar"].get(t)
        check(f"scalar mass at t = {t} s", a, b, last_digit_unit(a[1]) * 1.0001, False)

    w = max(len(r[0]) for r in rows) if rows else 10
    print(f"  {'quantity':<{w}}  {'reference':>16}  {'this run':>16}  {'diff':>9}")
    for r in rows:
        print(f"  {r[0]:<{w}}  {str(r[1]):>16}  {str(r[2]):>16}  {r[3]:>9}  {r[4]}")
    if "flow" in run:
        n, ts, mlups, tp = run["flow"]
        rf = ref.get("flow")
        print(f"\n  wind solve: {n} steps, {mlups:.0f} MLUPS stepping, probes {tp:.1f} s"
              + (f"   (reference machine: {rf[2]:.0f} MLUPS)" if rf else ""))
    verdict = "PASS" if ok else "FAIL"
    print(f"\n  VERDICT: {verdict}" + ("" if gate else "   (reported, not gated)"))
    sys.exit(0 if (ok or not gate) else 1)


if __name__ == "__main__":
    main()
