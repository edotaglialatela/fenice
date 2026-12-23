"""How often the error bar of a load (`fenice.loads`) holds the exact load: double-wedge sections in supersonic flow.

    python cases/validation/verification/load_bars.py            # results/validation/load_bars/  (12 sections, about 2 minutes)
    python cases/validation/verification/load_bars.py --full     # 48 sections

Shock-expansion theory gives the drag, lift and quarter-chord moment of a double wedge exactly (`fenice.exact.diamond_airfoil`). The
sections are drawn at random (nose half-angle 10-16 degrees, Mach 1.9-3.5, angle of attack 0.5-4 degrees, a random offset from the
grid; MUSCL, WENO5-Z and first order), each runs at 96, 48 and 24 cells per chord, and the module judges the three runs as it does for
a user. The script counts the loads that get a bar, and the bars that hold the exact value.

Bands, set from the 24 sections of seed 1 and tested on the 24 of seed 2 (17 of 20 bars held): at least 70 % of the bars hold,
and no exact value is more than 5 bars away. They guard the rules of the module; the share itself is the result.
"""
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fenice
from fenice import exact, loads, study
from ibm_wedge import CASE, P1

STUDY = "load_bars"
CELLS = (96, 48, 24)
T_END, T_FROM = 2.5, 1.25
BAND_HOLD, BAND_FAR = 0.70, 5.0


def sections(seed, count):
    rng, out = np.random.default_rng(seed), []
    while len(out) < count:
        angle, mach, alpha = round(rng.uniform(10, 16), 2), round(rng.uniform(1.9, 3.5), 2), round(rng.uniform(0.5, 4), 2)
        dx, dy = rng.uniform(0, 0.05, 2).round(4)
        if angle + alpha > 19:
            continue
        try:
            known = exact.diamond_airfoil(mach, angle, alpha)
        except ValueError:   # detached shock
            continue
        i = len(out)
        rec = ("muscl", "weno5", "none")[i % 3 if i % 6 < 5 else 0]
        out.append(dict(name=f"seed{seed}_{i}", angle=angle, mach=mach, alpha=alpha, dx=float(dx), dy=float(dy), rec=rec, exact=[float(v) for v in known]))
    return out


def judge(s):
    d = study.study_dir(STUDY) / "cases" / s["name"]
    d.mkdir(parents=True, exist_ok=True)
    half = 0.5 * math.tan(math.radians(s["angle"]))
    (d / "section.dat").write_text(f"double wedge\n1 0\n0.5 {half!r}\n0 0\n0.5 {-half!r}\n1 0\n")
    case = study.write_case(STUDY, s["name"], CASE.format(p=P1, dat=(d / "section.dat").as_posix()).replace("u = 2.0", f"u = {s['mach']}"))
    runs = []
    for n in CELLS:
        out = study.study_dir(STUDY) / f"{s['name']}_{n}"
        fenice.run(case, f"nx={2 * n}", f"ny={3 * n // 2}", "Lx=2", "Ly=1.5", f"ibm_cx={0.5 + s['dx']}", f"ibm_cy={0.7 + s['dy']}", f"ibm_aoa={s['alpha']}",
                   f"u_in={s['mach']}", f"t_end={T_END}", f"reconstruction={s['rec']}",
                   f"time_scheme=SSP Runge-Kutta {3 if s['rec'] == 'weno5' else 2}", "monitor_interval=4", out_root=out, threads=2, polite=True)
        runs.append(fenice.read_monitor(study.case_output(out))[:-1])
    return loads.assess(runs, (1.0, 2.0, 4.0), T_FROM, min(float(m["t"][-1]) for m in runs))


def main():
    full = "--full" in sys.argv
    todo = sections(1, 24) + sections(2, 24) if full else sections(1, 12)
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 3)) as pool:
        judged = list(pool.map(judge, todo))
    rows, given, held, far = [], 0, 0, 0.0
    for s, bars in zip(todo, judged):
        print(f"{s['name']}: half-angle {s['angle']}, Mach {s['mach']}, {s['alpha']} deg, {s['rec']}")
        for b, known in zip(bars, s["exact"]):
            error = abs(b.value - known)
            if b.bar is not None:
                given, held, far = given + 1, held + (error <= b.bar), max(far, error / b.bar)
            print(f"  exact {known:.4g}: {b.text()}" + ("" if b.bar is None or error <= b.bar else "   MISSES"))
            rows.append(dict(section=s["name"], load=b.name, exact=known, value=b.value, bar=b.bar, order=b.order, reason=b.reason, values=b.values))
    share = held / max(given, 1)
    passed = given > 0 and share >= BAND_HOLD and far <= BAND_FAR
    summary = dict(sections=len(todo), loads=len(rows), with_bar=given, held=held, farthest_in_bars=far, passed=passed, rows=rows)
    (study.study_dir(STUDY) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{given} of {len(rows)} loads get a bar; {held} bars hold the exact value ({100 * share:.0f} %), the farthest is {far:.1f} bars away: "
          + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
