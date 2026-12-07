"""Helpers shared by the validation scripts: one folder per study under
results/validation/<study>/, cached runs (re-run only with --force), one figure style, and
figures saved there and, with --docs, copied into docs/img/."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from .budget import run_budgeted
from .solver import RESULTS, ROOT, run, study_threads

PARTIAL = 75   # exit code of a study stopped by its budget (the next call continues it); EX_TEMPFAIL
_deadline = None

DOCS_IMG = ROOT / "docs" / "img"


class _StudyParser(argparse.ArgumentParser):
    """Carries --budget and --threads into the environment variables the runner reads, once the arguments are parsed."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        if ns.budget is not None:
            os.environ["FENICE_STUDY_BUDGET"] = str(ns.budget)
        if ns.threads is not None:
            os.environ["FENICE_STUDY_THREADS"] = str(ns.threads)
        return ns


def parser(description):
    """argparse parser with the options every study has: --docs, --force, --mpi, --budget, --threads."""
    ap = _StudyParser(description=description)
    ap.add_argument("--docs", action="store_true", help="also copy the figures into docs/img/")
    ap.add_argument("--force", action="store_true", help="re-run the simulations even if their results exist")
    ap.add_argument("--mpi", type=int, default=0, metavar="N", help="run the solver on N MPI ranks (default: OpenMP)")
    ap.add_argument("--budget", type=float, default=None, metavar="MINUTES",
                    help="wall-time budget of the simulations: stop at the next checkpoint (exit 75), the next call "
                         "continues ($FENICE_STUDY_BUDGET)")
    ap.add_argument("--threads", type=int, default=None, metavar="N",
                    help="OpenMP threads of a study run (default 2, $FENICE_STUDY_THREADS)")
    return ap


def study_dir(study):
    """results/validation/<study>/ (created)."""
    d = RESULTS / "validation" / study
    d.mkdir(parents=True, exist_ok=True)
    return d


def budget_left():
    """Minutes left of the study's wall-time budget ($FENICE_STUDY_BUDGET, counted from the first run), or None."""
    global _deadline
    env = os.environ.get("FENICE_STUDY_BUDGET")
    if not env:
        return None
    if _deadline is None:
        _deadline = time.time() + float(env) * 60.0
    return max(0.0, (_deadline - time.time()) / 60.0)


def run_cached(study, tag, case, *sets, mpi=0, threads=None, force=False, done="final.npz", chunk_steps=200):
    """Run `case` with the `--set` overrides into results/validation/<study>/<tag>/, unless
    that run already finished and force is False: a file matching the glob `done` (default:
    the final state final.npz) exists in the run folder.
    The solver runs at below-normal priority on `threads` OpenMP threads ($FENICE_STUDY_THREADS, default 2).
    With a budget ($FENICE_STUDY_BUDGET, minutes) the run goes in chunks of `chunk_steps` steps and, when the budget is
    spent, the process exits with code PARTIAL: the next call resumes from the checkpoint.
    Returns the run folder: final.npz plus the case's output folder (snapshots, monitor)."""
    d = study_dir(study) / tag
    dump = d / "final.npz"
    if force or not any(d.glob(done)):
        if force and d.exists():   # a forced run starts over, not from an old checkpoint
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        print(f"[RUN] {study}/{tag}: {case} {' '.join(sets)}", flush=True)
        if not (mpi and mpi > 1):   # an MPI rank keeps its usual single thread
            threads = threads or study_threads()
        left = budget_left()
        resumable = any(d.glob("*/*_restart.npz")) and not force   # a partial run, stopped by an earlier budget
        # a run the caller limits to a few steps (max_steps=) is short by construction and is not chunked: the chunk's own
        # max_steps would override it (the MMS truncation-error runs became 200-step runs under a budget)
        if (left is None and not resumable) or any(s.startswith("max_steps=") for s in sets):
            run(case, *sets, out_root=d, mpi=mpi, dump=dump, threads=threads, polite=True)
        else:
            res = run_budgeted(case, *sets, out_root=d, budget_minutes=left, chunk_steps=chunk_steps, dump=dump,
                               threads=threads, mpi=mpi)
            if res["state"] == "partial":
                print(f"[PARTIAL] {study}/{tag}: budget spent after {res['steps']} steps; call again to continue",
                      flush=True)
                sys.exit(PARTIAL)
    return d


def case_output(run_dir):
    """The case's output folder inside a run folder (the one holding the .pvd)."""
    pvd = next((p.parent for p in Path(run_dir).glob("*/*.pvd")), None)
    # a run imported without its snapshots (monitors and final state only) still has its output folder
    return pvd or next(p.parent for p in Path(run_dir).glob("*/*_monitor.csv"))


# Figure widths in inches. FULL is the text width of the paper (A4, 2.5 cm margins); the docs column (800 px) shows a FULL figure at
# the same proportions, so text drawn at the sizes of use_style() reads at the body size in both. Build a figure at FULL (or HALF for
# two side by side) and do not rescale it.
FULL = 6.3
HALF = 3.1

_GREEK = {"\u03b1": r"\alpha", "\u03b2": r"\beta", "\u03b3": r"\gamma", "\u03b4": r"\delta", "\u03b5": r"\varepsilon",
          "\u03b8": r"\theta", "\u03ba": r"\kappa", "\u03bb": r"\lambda", "\u03bc": r"\mu", "\u03bd": r"\nu", "\u03c0": r"\pi",
          "\u03c1": r"\rho", "\u03c3": r"\sigma", "\u03c4": r"\tau", "\u03c6": r"\phi", "\u03c7": r"\chi", "\u03c8": r"\psi",
          "\u03c9": r"\omega", "\u0394": r"\Delta", "\u03a9": r"\Omega", "\u03a6": r"\Phi", "\u00b5": r"\mu", "\u2248": r"\approx",
          "\u2264": r"\leq", "\u2265": r"\geq", "\u00b1": r"\pm", "\u2192": r"\rightarrow", "\u221e": r"\infty", "\u00b7": r"\cdot",
          "\u2212": "-", "\u00b2": "^2", "\u00b3": "^3"}


def tex_available():
    """True when figures are typeset by LaTeX: latex and dvipng are on the path and FENICE_NO_TEX is not set."""
    import os
    return not os.environ.get("FENICE_NO_TEX") and bool(shutil.which("latex")) and bool(shutil.which("dvipng"))


def use_style():
    """The figure style of the documentation and the paper: Computer Modern typeset by LaTeX when it is installed (the built-in
    Computer Modern math otherwise), text sizes that print at the paper's font size for a figure built FULL wide, plain titles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {"font.family": "serif", "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
          "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "axes.titleweight": "normal", "figure.titlesize": 10,
          "figure.titleweight": "normal", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
          "legend.handlelength": 2.2, "legend.borderaxespad": 0.4, "legend.framealpha": 0.9, "legend.edgecolor": "#cccccc",
          "lines.linewidth": 1.3, "lines.markersize": 4.5, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
          "ytick.major.width": 0.7, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linestyle": "-", "grid.linewidth": 0.5,
          "axes.axisbelow": True, "figure.dpi": 100, "figure.constrained_layout.use": True, "savefig.pad_inches": 0.03}
    if tex_available():
        pre = [r"\usepackage{amsmath}", r"\usepackage{bm}", r"\usepackage[utf8]{inputenc}", r"\usepackage{textcomp}"]
        pre += [r"\DeclareUnicodeCharacter{%04X}{\ensuremath{%s}}" % (ord(c), m) for c, m in _GREEK.items() if ord(c) > 0xff]
        rc.update({"text.usetex": True, "text.latex.preamble": "\n".join(pre)})
        _escape_tex_specials()
    plt.rcParams.update(rc)
    return plt


def _escape_tex_specials():
    """Labels are plain text: a bare %, & or # in them is meant literally, but LaTeX would read % as a comment (the rest of the
    line vanishes) and & or # as errors. Escape them where matplotlib builds the LaTeX source of a string (once)."""
    import re
    from matplotlib import texmanager
    tm = texmanager.TexManager
    if getattr(tm, "_fenice_escaped", False):
        return
    original = tm._get_tex_source.__func__

    def source(cls, tex, fontsize):
        return original(cls, re.sub(r"(?<!\\)([%&#])", r"\\\1", tex), fontsize)

    tm._get_tex_source = classmethod(source)
    tm._fenice_escaped = True


def save_vector(fig, path):
    """Write `path` (a .png name) as .svg and .pdf next to it, without dates and with fixed ids, so that an unchanged figure
    gives the same bytes. The documentation shows the .svg, the paper includes the .pdf."""
    path = Path(path)
    import matplotlib
    with matplotlib.rc_context({"svg.hashsalt": "fenice"}):
        # dpi only applies to artists marked rasterized (dense fields): text, axes and lines stay vector
        fig.savefig(path.with_suffix(".svg"), dpi=250, bbox_inches="tight", metadata={"Date": None})
        fig.savefig(path.with_suffix(".pdf"), dpi=250, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})


def used_as_thumbnail(name):
    """True when a page of the documentation uses docs/img/<name> as its gallery thumbnail (those stay raster: the gallery
    builds its thumbnails from them)."""
    return any(f"thumb: img/{name}" in p.read_text(encoding="utf-8", errors="ignore")
               for p in (DOCS_IMG.parent / "source").rglob("*.md"))


def save(fig, study, name, docs=False, dpi=250):
    """Save `fig` as results/validation/<study>/<name> (a .png) with its .svg and .pdf; with docs, also docs/img/<stem>.svg (and the
    .png when a page uses it as its gallery thumbnail)."""
    out = study_dir(study) / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    save_vector(fig, out)
    try:   # a figure is drawn at its print width: say so when the tight box made it wider or narrower (text then prints off size)
        from PIL import Image
        built, saved = fig.get_figwidth(), Image.open(out).size[0] / dpi
        if abs(saved / built - 1) > 0.04:
            print(f"[WARN] {name}: saved {saved:.2f} in wide, built {built:.2f} in (text prints at {built / saved:.0%} of its size)")
    except ImportError:
        pass
    print(f"[PLOT] {out}")
    if docs:
        svg = Path(name).with_suffix(".svg").name
        shutil.copyfile(out.with_suffix(".svg"), DOCS_IMG / svg)
        print(f"[DOCS] docs/img/{svg}")
        if used_as_thumbnail(name):
            shutil.copyfile(out, DOCS_IMG / name)
            print(f"[DOCS] docs/img/{name} (gallery thumbnail)")
    return out


def copy_to_docs(path, name=None):
    """Copy an existing file (e.g. an animation) into docs/img/."""
    name = name or Path(path).name
    shutil.copyfile(path, DOCS_IMG / name)
    print(f"[DOCS] docs/img/{name}")


def write_case(study, name, text):
    """Write a case file generated by a study to results/validation/<study>/cases/<name>/case.toml and return the
    folder (run it with run_cached(..., case=folder)). Variants of one initial condition need no folder under cases/."""
    d = study_dir(study) / "cases" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "case.toml").write_text(text)
    return d
