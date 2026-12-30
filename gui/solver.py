"""Bridge between the GUI and the native ``fenice`` executable.

The C++ solver is the single source of truth for the available test cases and
their default parameters (``fenice --list-cases`` / ``--print-config``); the
GUI only collects parameters and launches the solver with them.
"""
from __future__ import annotations

import functools
import os
import subprocess
import tempfile

import fenice

ROOT_DIR = str(fenice.ROOT)


class SolverNotFound(RuntimeError):
    """Raised when the C++ solver has not been built."""


def solver_exe() -> str:
    """The solver executable (see fenice.exe: $FENICE_EXE, else build/release/fenice)."""
    try:
        return fenice.exe()
    except FileNotFoundError as e:
        raise SolverNotFound(str(e)) from None


def _run(*args: str) -> str:
    res = subprocess.run([solver_exe(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"fenice {' '.join(args)} failed:\n{res.stderr or res.stdout}")
    return res.stdout


@functools.lru_cache(maxsize=None)
def available_cases() -> tuple[str, ...]:
    """Registry keys of the test cases the GUI offers, in registry order (the cases that only check the code stay on the command line)."""
    return tuple(line.strip() for line in _run("--list-gui-cases").splitlines() if line.strip())


@functools.lru_cache(maxsize=None)
def available_templates() -> tuple[tuple[str, str], ...]:
    """The starter templates as (name, description); use one as the case ``template:<name>``. Empty if the solver predates them."""
    try:
        out = _run("--list-templates")
    except RuntimeError:
        return ()
    rows = (line.split("\t", 1) for line in out.splitlines() if line.strip())
    return tuple((r[0], r[1] if len(r) > 1 else "") for r in rows)


def check_run(params: dict) -> list[tuple[str, str]]:
    """Problems of the run *params* describes, as (level, message) with level "error" or "warning" (``fenice --check-case``).

    Keys that have no effect and notes are left out: the dialog sends every field, so most switched-off ones would show up.
    A parameter the solver rejects comes back as an error; an unusable solver gives an empty list.
    """
    fd, cfg = tempfile.mkstemp(prefix="fenice_", suffix=".cfg")
    os.close(fd)
    try:
        write_config(params, cfg)
        res = subprocess.run([solver_exe(), "--config", cfg, "--check-case", "--no-logo"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    except (SolverNotFound, OSError):
        return []
    finally:
        os.remove(cfg)
    if res.returncode == 2:
        return [("error", (res.stderr or res.stdout).strip().replace("[ERROR] ", ""))]
    found = []
    for line in res.stdout.splitlines():
        level, _, message = line.partition(": ")
        if level in ("error", "warning"):
            found.append((level, message))
    return found


@functools.lru_cache(maxsize=None)
def case_defaults(name: str) -> dict[str, str]:
    """Fully resolved parameters (baseline + case DEFAULTS) for test case *name*, as strings."""
    out = _run("--case", name, "--print-config")
    return dict(line.split(" = ", 1) for line in out.splitlines() if " = " in line)


@functools.lru_cache(maxsize=None)
def baseline_defaults() -> dict[str, str]:
    """{parameter: the solver's own default} of every parameter, in the solver's order (``fenice --print-parameters``)."""
    rows = (line.split("\t") for line in _run("--print-parameters").splitlines() if "\t" in line)
    return {row[0]: row[2] if len(row) > 2 else "" for row in rows}


def force_box(text: str, three_d: bool) -> list[float] | None:
    """The refined box of ``amr_force_box`` as [x0, x1, y0, y1] or, in 3-D, also z0, z1; None if the text is empty. ValueError if it is not one."""
    values = [float(v) for v in str(text).replace(",", " ").split()]
    if not values:
        return None
    if len(values) not in ((4, 6) if three_d else (4,)) or any(a >= b for a, b in zip(values[::2], values[1::2])):
        raise ValueError("x0 x1 y0 y1" + (" (and z0 z1)" if three_d else "") + ", each lower bound below the upper one")
    return values


# The immersed body's keys beyond its shape, centre and radius, as the setup forms show them: (key, label, tooltip, 3-D only,
# may be empty). Empty fields are not sent: the solver's default applies (parameters.md has the full description of each key).
BODY_SHAPE_KEYS = (
    ("ibm_chord", "Chord", "Airfoil chord [m] (NACA and Airfoil shapes); Surface: the reference length", False, False),
    ("ibm_aoa", "Angle of attack [deg]", "Nose up for a flow along +x, about the quarter chord (NACA and Airfoil shapes) or the origin of a surface's file", False, False),
    ("ibm_scale", "Metres per file unit", "Surface: metres per unit of the STL file (0.001 for millimetres)", True, False),
    ("ibm_area", "Reference area", "Surface: reference area of the coefficients [m^2] (0: the chord squared)", True, False),
)
BODY_MOTION_KEYS = (
    ("ibm_vx", "Velocity x", "Prescribed velocity of the body [m/s] (with a mass: its initial velocity)", False, False),
    ("ibm_vy", "Velocity y", "Prescribed velocity of the body [m/s] (with a mass: its initial velocity)", False, False),
    ("ibm_vz", "Velocity z", "Prescribed velocity of a sphere or a surface [m/s] (with a mass or a density: its initial velocity)", True, False),
    ("ibm_omega", "Angular velocity", "Prescribed angular velocity [rad/s], counter-clockwise about the centre (the quarter chord of "
     "an airfoil; a sphere: about z); with an inertia the initial one", False, False),
    ("ibm_omega_x", "Angular velocity x", "Sphere, Surface: angular velocity about the x axis through its centre (a surface: its file's origin) [rad/s]", True, False),
    ("ibm_omega_y", "Angular velocity y", "Sphere, Surface: angular velocity about the y axis through its centre (a surface: its file's origin) [rad/s]", True, False),
    ("ibm_omega_from", "Rotate from t", "The prescribed rotation starts at this time; before it the angle is held", False, False),
    ("ibm_omega_until", "Rotate until t", "The prescribed rotation stops at this time and the angle is held (0: never stops)", False, False),
    ("ibm_mass", "Mass", "Above zero the flow drives the translation [kg per unit depth in 2-D, kg in 3-D]", False, False),
    ("ibm_inertia", "Moment of inertia", "Above zero the flow drives the rotation about the centre [kg m^2 per unit depth in 2-D]",
     False, False),
    ("ibm_density", "Density", "Surface: above zero the body is free to move and turn; mass, centre of mass and inertia come from its shape [kg/m^3]", True, False),
    ("ibm_stiff_x", "Spring x", "Spring pulling the driven body back to its placement [N/m per unit depth in 2-D]", False, False),
    ("ibm_stiff_y", "Spring y", "Spring pulling the driven body back to its placement [N/m per unit depth in 2-D]", False, False),
    ("ibm_stiff_z", "Spring z", "Spring pulling the driven sphere or surface back to its placement [N/m]", True, False),
    ("ibm_damp_x", "Damper x", "Damping of the driven body [N s/m per unit depth in 2-D]", False, False),
    ("ibm_damp_y", "Damper y", "Damping of the driven body [N s/m per unit depth in 2-D]", False, False),
    ("ibm_damp_z", "Damper z", "Damping of the driven sphere or surface [N s/m]", True, False),
    ("ibm_stiff_theta", "Torsional spring", "Pulls the driven angle back to zero [N m/rad per unit depth]", False, False),
    ("ibm_damp_theta", "Torsional damper", "Damps the driven rotation [N m s/rad per unit depth]", False, False),
    ("ibm_cm_x", "Centre of mass x", "2-D, translation and rotation both driven: centre of mass relative to the pivot in the body frame [m] "
     "(empty: at the pivot; set both)", False, True),
    ("ibm_cm_y", "Centre of mass y", "2-D, translation and rotation both driven: centre of mass relative to the pivot in the body frame [m] "
     "(empty: at the pivot; set both)", False, True),
)
BODY_KEYS = BODY_SHAPE_KEYS + BODY_MOTION_KEYS

# Optional numbers of the numerics, side and output boxes: (key, label, tooltip). An empty field stands for the solver's default.
OPTIONAL_KEYS = (
    ("dt_max", "Max time step [s]", "Largest physical time step (0 or empty: only the CFL limit and the output times)"),
    ("write_interval_time", "Snapshot every [s]", "Snapshots and checkpoints at exact multiples of this time (0 or empty: off); "
     "steps are clipped to land on them"),
    ("weno_epsilon", "WENO epsilon", "WENO smoothness regularisation relative to the data of the stencil (default 1e-6); "
     "larger weighs the stencils closer to the linear ones"),
    ("nrbc_sigma", "Outlet pull towards p_out (nrbc_sigma)", "Non-reflecting outlet: relaxation of the pressure towards p_out (default 0.28; 0: none)"),
    ("nrbc_beta", "Outlet transverse terms (nrbc_beta)", "Non-reflecting outlet: the transverse terms count with the weight 1 - beta, beta from 0 (full) to 1 (none); "
     "negative (the default): the Mach number averaged over the side"),
    ("max_steps", "Stop after N steps", "The run ends after this many steps, whatever its end time (0 or empty: no limit). For a short trial"),
)

# Source terms: (key, label, 3-D only). Expressions of x, y, z, t and the numbers of the case.
SOURCE_KEYS = (
    ("source_rho", "Mass [kg/m\u00b3/s]", False), ("source_mx", "Momentum x [N/m\u00b3]", False), ("source_my", "Momentum y [N/m\u00b3]", False),
    ("source_mz", "Momentum z [N/m\u00b3]", True), ("source_E", "Energy [W/m\u00b3]", False),
)
# Side values that change in time, from a file: (key, label)
TABLE_KEYS = (("u_in_table", "u_in from a file"), ("v_in_table", "v_in from a file"), ("rho_in_table", "rho_in from a file"), ("p_out_table", "p_out from a file"))


def is_airfoil(shape: str) -> bool:
    """True for the shapes that read ibm_chord and ibm_aoa (a NACA section, an airfoil file or a surface), not a cylinder or a sphere."""
    return str(shape).strip().lower() not in ("cylinder", "sphere", "")


def shape_key_shown(key: str, shape: str) -> bool:
    """Whether the body's shape `shape` reads `key` of BODY_SHAPE_KEYS."""
    return str(shape).strip().lower() == "surface" if key in ("ibm_scale", "ibm_area") else is_airfoil(shape)


def write_config(params: dict, path: str) -> None:
    """Write ``key = value`` lines (the solver's --config format)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Generated by the Fenice GUI\n")
        for key, value in params.items():
            f.write(f"{key} = {value}\n")


def save_case(params: dict, name: str) -> str:
    """Save the run described by *params* as a new case called *name* (``fenice --save-case``).

    The case is written to ``cases/<folder>/case.toml`` and the case list is refreshed.
    Returns the path of the written file; raises RuntimeError with the solver's message.
    """
    fd, cfg = tempfile.mkstemp(prefix="fenice_", suffix=".cfg")
    os.close(fd)
    try:
        write_config(params, cfg)
        out = _run("--config", cfg, "--save-case", name)
    finally:
        os.remove(cfg)
    available_cases.cache_clear()
    case_defaults.cache_clear()
    for line in out.splitlines():
        if line.startswith("[CASE] Wrote "):
            return line[len("[CASE] Wrote "):].split(" (from ")[0]
    return ""
