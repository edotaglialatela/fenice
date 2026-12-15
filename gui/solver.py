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
    res = subprocess.run([solver_exe(), *args], capture_output=True, text=True)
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
        res = subprocess.run([solver_exe(), "--config", cfg, "--check-case", "--no-logo"], capture_output=True, text=True)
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
def case_explicit(name: str) -> frozenset:
    """The keys the case file itself sets (the rest are the solver's baseline)."""
    out = _run("--case", name, "--print-case-defaults")
    return frozenset(line.split(" = ", 1)[0].strip() for line in out.splitlines() if " = " in line)


# What the GUI starts the AMR fields at (a case that sets one of them keeps its own value): all three indicator variables, the refine and
# join thresholds at 0.11; the remesh interval is the solver's default.
AMR_GUI_DEFAULTS = {"amr_indicator": "density+velocity+pressure", "amr_refine_threshold": "0.11", "amr_derefine_threshold": "0.11"}


# The immersed body's keys beyond its shape, centre and radius, as the setup forms show them: (key, label, tooltip, 3-D only,
# may be empty). Empty fields are not sent: the solver's default applies (parameters.md has the full description of each key).
BODY_SHAPE_KEYS = (
    ("ibm_chord", "Chord", "Airfoil chord [m] (NACA and Airfoil shapes)", False, False),
    ("ibm_aoa", "Angle of attack [deg]", "Nose up for a flow along +x, about the quarter chord (NACA and Airfoil shapes)", False, False),
)
BODY_MOTION_KEYS = (
    ("ibm_vx", "Velocity x", "Prescribed velocity of the body [m/s] (with a mass: its initial velocity)", False, False),
    ("ibm_vy", "Velocity y", "Prescribed velocity of the body [m/s] (with a mass: its initial velocity)", False, False),
    ("ibm_vz", "Velocity z", "Prescribed velocity of a sphere [m/s] (with a mass: its initial velocity)", True, False),
    ("ibm_omega", "Angular velocity", "Prescribed angular velocity [rad/s], counter-clockwise about the centre (the quarter chord of "
     "an airfoil; a sphere: about z); with an inertia the initial one", False, False),
    ("ibm_omega_x", "Angular velocity x", "Sphere: angular velocity about the x axis through its centre [rad/s]", True, False),
    ("ibm_omega_y", "Angular velocity y", "Sphere: angular velocity about the y axis through its centre [rad/s]", True, False),
    ("ibm_omega_from", "Rotate from t", "The prescribed rotation starts at this time; before it the angle is held", False, False),
    ("ibm_omega_until", "Rotate until t", "The prescribed rotation stops at this time and the angle is held (0: never stops)", False, False),
    ("ibm_mass", "Mass", "Above zero the flow drives the translation [kg per unit depth in 2-D, kg in 3-D]", False, False),
    ("ibm_inertia", "Moment of inertia", "Above zero the flow drives the rotation about the centre [kg m^2 per unit depth in 2-D]",
     False, False),
    ("ibm_stiff_x", "Spring x", "Spring pulling the driven body back to its placement [N/m per unit depth in 2-D]", False, False),
    ("ibm_stiff_y", "Spring y", "Spring pulling the driven body back to its placement [N/m per unit depth in 2-D]", False, False),
    ("ibm_stiff_z", "Spring z", "Spring pulling the driven sphere back to its placement [N/m]", True, False),
    ("ibm_damp_x", "Damper x", "Damping of the driven body [N s/m per unit depth in 2-D]", False, False),
    ("ibm_damp_y", "Damper y", "Damping of the driven body [N s/m per unit depth in 2-D]", False, False),
    ("ibm_damp_z", "Damper z", "Damping of the driven sphere [N s/m]", True, False),
    ("ibm_stiff_theta", "Torsional spring", "Pulls the driven angle back to zero [N m/rad per unit depth]", False, False),
    ("ibm_damp_theta", "Torsional damper", "Damps the driven rotation [N m s/rad per unit depth]", False, False),
    ("ibm_cm_x", "Centre of mass x", "2-D, translation and rotation both driven: centre of mass relative to the pivot in the body frame [m] "
     "(empty: at the pivot; set both)", False, True),
    ("ibm_cm_y", "Centre of mass y", "2-D, translation and rotation both driven: centre of mass relative to the pivot in the body frame [m] "
     "(empty: at the pivot; set both)", False, True),
)
BODY_KEYS = BODY_SHAPE_KEYS + BODY_MOTION_KEYS

# Optional numbers of the numerics and output boxes: (key, label, tooltip). An empty field is not sent: the case's value, or the
# solver's default, applies.
OPTIONAL_KEYS = (
    ("dt_max", "Max time step [s]", "Largest physical time step (0 or empty: only the CFL limit and the output times)"),
    ("write_interval_time", "Snapshot every [s]", "Snapshots and checkpoints at exact multiples of this time (0 or empty: off); "
     "steps are clipped to land on them"),
    ("weno_epsilon", "WENO epsilon", "WENO smoothness regularisation relative to the data of the stencil (default 1e-6); "
     "larger weighs the stencils closer to the linear ones"),
)


def is_airfoil(shape: str) -> bool:
    """True for the shapes that read ibm_chord and ibm_aoa (a NACA section or an airfoil file), not a cylinder or a sphere."""
    return str(shape).strip().lower() not in ("cylinder", "sphere", "")


def amr_gui_defaults(name: str) -> dict[str, str]:
    """AMR_GUI_DEFAULTS without the keys the case sets itself."""
    try:
        explicit = case_explicit(name)
    except Exception:   # noqa: BLE001 - the solver is not available: the plain defaults
        explicit = frozenset()
    return {k: v for k, v in AMR_GUI_DEFAULTS.items() if k not in explicit}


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
