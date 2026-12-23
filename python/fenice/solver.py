"""Locate and run the fenice executable."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (python/fenice/solver.py)
RESULTS = ROOT / "results"
_NAME = "fenice.exe" if os.name == "nt" else "fenice"


def _checkout_of(path: Path):
    """The source checkout (a folder holding cpp/apps/main.cpp) that contains path, or None."""
    for d in (path, *path.parents):
        if (d / "cpp" / "apps" / "main.cpp").is_file():
            return d
    return None


def exe():
    """Path of the solver: $FENICE_EXE if set, else the build of the checkout the current directory is in (a worktree runs
    its own solver, never the one next to the installed package), else the build next to this package; in that checkout
    build/release/fenice, else the most recently built build/*/fenice. Raises FileNotFoundError with the build command."""
    env = os.environ.get("FENICE_EXE")
    if env:
        if not Path(env).is_file():
            raise FileNotFoundError(f"FENICE_EXE points to a missing file: {env}")
        return str(env)
    root = _checkout_of(Path.cwd().resolve()) or ROOT   # inside a checkout only its own build counts
    release = root / "build" / "release" / _NAME
    if release.is_file():
        return str(release)
    built = sorted((root / "build").glob(f"*/{_NAME}"), key=lambda p: p.stat().st_mtime, reverse=True)
    if built:
        return str(built[0])
    raise FileNotFoundError(f"fenice is not built in {root}: run .\\cpp\\build.ps1 (Windows) or "
                            "cmake --preset release && cmake --build --preset release (Linux / macOS)")


def study_threads():
    """OpenMP threads of a study run: $FENICE_STUDY_THREADS, default 2 (the machine stays usable)."""
    try:
        return max(1, int(os.environ.get("FENICE_STUDY_THREADS", "2")))
    except ValueError:
        return 2


def run(case, *sets, out_root=None, mpi=0, dump=None, threads=None, check=True, capture=True, polite=False):
    """Run `case` (name, folder or case.toml) with `--set` overrides ("nx=200", ...).

    out_root: output_root (results go to out_root/<case>/); mpi: number of MPI ranks
    (> 1: under mpiexec); dump: write the final state to this .npz; threads: OpenMP threads;
    polite: start the solver at below-normal priority (Windows; elsewhere a no-op).
    Returns the CompletedProcess (stdout / stderr captured unless capture=False)."""
    cmd = [exe(), "--case", str(case), "--no-logo"]
    if out_root is not None:
        cmd += ["--set", f"output_root={out_root}"]
    if dump is not None:
        cmd += ["--set", f"dump_state={dump}"]
    if threads:
        cmd += ["--threads", str(threads)]
    for s in sets:
        cmd += ["--set", s]
    if mpi and mpi > 1:
        cmd = ["mpiexec", "-n", str(mpi)] + cmd + ["--set", "use_mpi=true", "--set", f"n_cpus={mpi}", "--mpi-child"]
    else:
        cmd += ["--set", "use_mpi=false"]
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if polite and os.name == "nt" else 0
    res = subprocess.run(cmd, check=False, capture_output=capture, text=True, encoding="utf-8", errors="replace",
                         creationflags=flags)
    if check and res.returncode != 0:   # the captured output is what says why: show its tail before raising
        for name, text in (("stdout", res.stdout), ("stderr", res.stderr)):
            if text:
                tail = chr(10).join(text.splitlines()[-40:])
                print(f"--- {name} (last 40 lines) of the failed run ---" + chr(10) + tail, file=sys.stderr)
        res.check_returncode()
    return res
