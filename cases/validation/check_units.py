"""One flow in two sets of units: a cylinder in air given in SI and the same Reynolds and Mach numbers with diameter, density and speed 1.

The equations keep their form when the units change, so the drag and lift coefficients must agree to roundoff. A constant with
a dimension anywhere in the solver (a floor, a tolerance on a length) would show here. Uniform mesh and AMR; a cylinder of 2 cm (thin
boundary layer) and one of 14 micrometres (Reynolds number 100, where the viscous terms carry the flow).

The body lies off the grid nodes: a circle that touches grid lines is cut there or not by the last bit of its coordinates.

    python cases/validation/check_units.py
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import fenice
from fenice import air

# (what, diameter [m], band): the largest difference of a coefficient, relative to the largest drag coefficient of the run. The viscous
# time step is guarded by 1e-12 s, which counts for the small body only.
BODIES = (("2 cm", 0.02, 1e-8), ("14 micrometres", 1.43e-5, 1e-5))
MACH, STEPS = 0.3, 200

CASE = """[case]
name = "Cylinder in {name} units"
requires_viscous = true
[mesh]
Lx = {Lx!r}
Ly = {Ly!r}
nx = 80
ny = 60
[thermo]
gamma = {gamma!r}
[physics]
use_viscous = true
mu = {mu!r}
pr = {pr!r}
[boundaries]
bc_xmin = "vel_inlet"
bc_xmax = "transmissive"
bc_ymin = "wall"
bc_ymax = "wall"
u_in = {U!r}
rho_in = {rho!r}
p_out = {p!r}
[numerics]
reconstruction = "muscl"
[run]
t_end = {t_end!r}
save_interval = 100000
[ibm]
use_ibm = true
ibm_shape = "Cylinder"
ibm_radius = {R!r}
ibm_cx = {cx!r}
ibm_cy = {cy!r}
[amr]
use_amr = {amr}
amr_max_level = 2
[initial]
state = {{ rho = "rho_in", u = "u_in", v = "0.05*u_in", p = "p_out" }}
[[force]]
name = "body"
reference_length = {D!r}
reference_density = {rho!r}
reference_velocity = {U!r}
interval = 5
"""


def coefficients(folder, name, D, U, rho, p, mu, amr):
    """[(Cd, Cl)] of the run in the given units."""
    case = Path(folder) / f"{name}_{amr}"
    case.mkdir()
    (case / "case.toml").write_text(CASE.format(name=name, Lx=8 * D, Ly=6 * D, gamma=air.GAMMA, pr=air.PRANDTL, mu=mu, U=U, rho=rho, p=p, D=D,
                                                R=D / 2, cx=2.5137 * D, cy=3.0291 * D, t_end=1000 * D / U, amr="true" if amr else "false"))
    out = case / "out"
    run = subprocess.run([str(fenice.exe()), "--case", str(case), "--no-logo", "--set", f"output_root={out}", "--set", f"max_steps={STEPS}"],
                         capture_output=True, text=True, encoding="utf-8")
    files = list(out.rglob("*force*.csv")) + list(out.rglob("*body*.csv"))
    if run.returncode or not files:
        raise SystemExit(f"FAIL the run in {name} units: {run.stdout[-1500:]}{run.stderr[-500:]}")
    with open(files[0], encoding="utf-8") as f:
        return [(float(r["Cd"]), float(r["Cl"])) for r in csv.DictReader(f)]


def main():
    kelvin, pascal = air.standard_atmosphere(0.0)
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for what, D, band in BODIES:
            f = air.flow(mach=MACH, temperature=kelvin, pressure=pascal, length=D)
            for amr in (False, True):
                folder = Path(tmp) / f"{what.replace(' ', '_')}_{amr}"
                folder.mkdir()
                si = coefficients(folder, "SI", D, f["speed"], f["density"], pascal, f["viscosity"], amr)
                one = coefficients(folder, "unit", 1.0, 1.0, 1.0, 1.0 / (air.GAMMA * f["mach"] ** 2), 1.0 / f["reynolds"], amr)
                scale = max(abs(cd) for cd, _ in one)
                worst = max(abs(a - b) for u, v in zip(si, one) for a, b in zip(u, v)) / scale
                ok = len(si) == len(one) > 10 and worst <= band
                failed += not ok
                print(f"{'PASS' if ok else 'FAIL'} cylinder of {what}, Re {f['reynolds']:.3g}, {'AMR' if amr else 'uniform'}: Cd {si[-1][0]:.6f} in SI, "
                      f"{one[-1][0]:.6f} with unit values; largest difference {worst:.1e} (band {band:g})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
