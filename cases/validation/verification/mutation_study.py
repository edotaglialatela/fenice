"""Mutation study: a defect set that is not chosen by us.

The fault-injection study (`fault_injection.py`) has twelve defects that we picked, which says little about the defects nobody
thought of. This script draws single-line mutants of the numerical sources AT RANDOM (fixed seed), builds each one, and runs the same
six checks. A mutant is one change of one line: an arithmetic operator swapped (+ <-> -, * <-> /), a comparison moved across its
boundary (< <-> <=, > <-> >=) or a logical operator swapped (&& <-> ||). Mutants that do not compile are drawn again.

    python cases/validation/verification/mutation_study.py                    # 60 mutants (about 2-3 hours), results/validation/mutation_study/
    python cases/validation/verification/mutation_study.py --n 20 --seed 7
    python cases/validation/verification/mutation_study.py --list             # the drawn mutants, no build
    python cases/validation/verification/mutation_study.py --report           # table and statistics from results.json
    python cases/validation/verification/mutation_study.py --resume           # continue an interrupted run (results.json is kept per mutant)
    python cases/validation/verification/mutation_study.py --newer            # the sources outside FILES, see NEWER; results/validation/mutation_newer/
    python cases/validation/verification/mutation_study.py --newer --shard 1/2   # half of them: one shard per worktree, then --report DIR DIR

THIS SCRIPT EDITS THE SOURCES and rebuilds build/release (see fault_injection.py): run it in a git worktree.

Written before the first run (hypotheses, not predictions per mutant, which cannot be made for random lines):
1. the checks that compare bits between code paths (unit tests, AMR on 1-7 ranks, immersed wall on 1-7 ranks) kill more mutants than the
   ones that compare against a tolerance (regression references, convergence bands);
2. the convergence bands kill the fewest;
3. the survivors are mostly equivalent mutants (a change that cannot alter any result: an unused branch, a symmetric expression,
   a comparison at a value that is never hit) or lines the suite does not reach (a gap); each survivor is classified by hand after the
   run, with the reason, and the two kinds are reported separately.

--newer draws a fixed number of mutants from each group of the sources the first pool does not hold (the cut-cell wall, the mesh files, the
vector kernels, the dynamic closure). It asks only whether a mutant is caught: the quick checks run first, together, and the others only on a
mutant that is still alive, so a survivor has passed every check and "caught by" names the first stage alone. The checks are those CI runs
on every push (the wall and adaptive comparisons on up to 4 ranks) and the MMS study.
Written before its first run: (1) more wall mutants survive than the 13 % of the first pool, because the wall has many fallbacks and tie rules that
a few shapes do not reach; (2) no vector-kernel mutant survives (each kernel has a bitwise twin test); (3) the unit tests kill the most.
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fault_injection as FI   # noqa: E402  (detectors, build, git helpers)

OUT = FI.ROOT / "results" / "validation" / "mutation_study"
FILES = ["cpp/src/Schemes.cpp", "cpp/include/fv/Schemes.hpp", "cpp/src/Physics.cpp", "cpp/src/Boundaries.cpp", "cpp/src/CellFlux.cpp", "cpp/src/CellFluxResidual.cpp",
         "cpp/src/TimeScheme.cpp", "cpp/src/MPIDecomposition.cpp", "cpp/src/CellParallel.cpp", "cpp/src/CellAdvance.cpp",
         "cpp/src/CellRemesh.cpp", "cpp/src/Core.cpp"]
NEWER = {"cut wall": (24, ["cpp/src/CutWall.cpp", "cpp/src/CutWall3.cpp", "cpp/src/CutCell.cpp", "cpp/src/CutCell3D.cpp", "cpp/src/CellCut.cpp",
                          "cpp/src/CellCut3.cpp", "cpp/src/SimulationCut3.cpp"]),
         "mesh files": (8, ["cpp/src/Unstructured.cpp", "cpp/src/UnstructuredMesh.cpp"]),
         "vector kernels": (5, ["cpp/src/SchemesSimd.cpp", "cpp/src/SimdOps.hpp"]),
         "dynamic closure": (3, ["cpp/src/DynamicLES.cpp"])}
OUT_NEWER = OUT.parent / "mutation_newer"
V = "cases/validation/"
STAGES = [[("unit", [str(FI.BUILD / ("fenice_tests" + FI.EXT))], None), ("reg", [FI.PY, "cpp/tests/regression.py"], None),
           ("file", [FI.PY, "cpp/tests/unstructured.py"], None)],
          [("reg4", [FI.PY, "cpp/tests/regression.py", "--mpi", "4"], None), ("mms", [FI.PY, V + "verification/mms.py"], "mms"),
           ("amr", [FI.PY, V + "amr/amr_mpi.py", "--check", "--ranks", "4"], "amr_mpi"),
           ("ibm", [FI.PY, V + "features/ibm_wall.py", "--check", "--per-push"], "ibm_wall"),
           ("pos", [FI.PY, V + "features/positivity_mpi.py", "--check"], None)]]
SKIP = re.compile(r'^\s*(#|//|template|static_assert|assert|throw|return\s*;)|"|std::cout|std::cerr|printf|getenv|FENICE_|\bfor\s*\(|\bwhile\s*\(')
OPS = [(" + ", " - "), (" - ", " + "), (" * ", " / "), (" / ", " * "), (" < ", " <= "), (" <= ", " < "), (" > ", " >= "),
       (" >= ", " > "), (" && ", " || "), (" || ", " && ")]


def read(path):
    raw = (FI.ROOT / path).read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def sites(path):
    """Every (line number, operator, occurrence) of a mutable operator in the code part of a line."""
    text, _ = read(path)
    found = []
    for no, line in enumerate(text.split("\n"), 1):
        code = line.split("//")[0]
        if SKIP.search(code) or not code.strip():
            continue
        for a, b in OPS:
            for m in re.finditer(re.escape(a), code):
                # spaced binary operators only; skip pointer / reference declarations and template brackets
                before = code[:m.start()].rstrip()
                if not before or before[-1] in "(,=<>&|*":
                    continue
                if a.strip() in ("<", ">") and re.search(r"[A-Za-z_]<|>\s*[A-Za-z_:]+\s*[({]", code):
                    continue
                if a == " * " and re.search(r"\b(const|double|int|auto|Field|State|bool|size_t|char)\s*\*", code):
                    continue
                found.append((no, a, b, m.start()))
    return found


def mutate_line(line, a, b, pos):
    return line[:pos] + b + line[pos + len(a):]


def draw(n, seed):
    pool = [(f, s) for f in FILES for s in sites(f)]
    random.Random(seed).shuffle(pool)
    return pool


def apply_mutant(m):
    text, crlf = read(m["file"])
    lines = text.split("\n")
    old = lines[m["line"] - 1]
    assert old == m["old"], (m["id"], "the source changed")
    lines[m["line"] - 1] = m["new"]
    out = "\n".join(lines)
    (FI.ROOT / m["file"]).write_bytes((out.replace("\n", "\r\n") if crlf else out).encode("utf-8"))


def restore(m):
    FI.git("checkout", "--", m["file"])


def kill_strays():
    """A check that times out kills its python child but not the fenice it started, which then locks the executable (every later
    build fails at the link step). Kill the solver processes that run from this checkout's build folder."""
    if os.name != "nt":
        return
    import subprocess
    root = str(FI.BUILD).replace("'", "''")
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith('" + root + "') } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)


def stats(results):
    done = {k: v for k, v in results.items() if "detectors" in v}
    keys = FI.KEYS
    lines = []
    n = len(done)
    killed = {k: sum(v["detectors"][k]["caught"] for v in done.values()) for k in keys}
    any_k = sum(any(d["caught"] for d in v["detectors"].values()) for v in done.values())
    tol = sum(any(v["detectors"][k]["caught"] for k in ("reg", "reg4", "mms")) for v in done.values())
    bit = sum(any(v["detectors"][k]["caught"] for k in ("unit", "amr", "ibm")) for v in done.values())
    only_bit = sum((not any(v["detectors"][k]["caught"] for k in ("reg", "reg4", "mms"))) and any(v["detectors"][k]["caught"] for k in ("unit", "amr", "ibm")) for v in done.values())
    only_tol = sum(any(v["detectors"][k]["caught"] for k in ("reg", "reg4", "mms")) and not any(v["detectors"][k]["caught"] for k in ("unit", "amr", "ibm")) for v in done.values())
    lines.append(f"mutants built and checked: {n}")
    lines.append("killed by each check: " + ", ".join(f"{k} {killed[k]}" for k in keys))
    lines.append(f"killed by any check: {any_k} ({100 * any_k / max(n, 1):.0f} %); by a tolerance check: {tol}; by a bitwise check: {bit}; "
                 f"only by a tolerance check: {only_tol}; only by a bitwise check: {only_bit}")
    lines.append("survivors: " + ", ".join(k for k, v in done.items() if not any(d["caught"] for d in v["detectors"].values())))
    return "\n".join(lines)


def table(results):
    rows = ["| mutant | file:line | change | " + " | ".join(d[1] for d in FI.DETECTORS) + " |", "|---|---|---|" + "---|" * len(FI.DETECTORS)]
    for k, v in results.items():
        if "detectors" not in v:
            continue
        ch = f"`{v['a'].strip()}` -> `{v['b'].strip()}`"
        rows.append(f"| {k} | {v['file'].split('/')[-1]}:{v['line']} | {ch} | " + " | ".join(
            "**caught**" if v["detectors"][d[0]]["caught"] else "passes" for d in FI.DETECTORS) + " |")
    return "\n".join(rows)


def detect_staged(env, log, every=False):
    """The checks of a stage together; the next stage only if nothing caught the mutant (every: all stages, for the clean solver)."""
    res = {}
    for stage in STAGES:
        def one(key, cmd, cache):
            if cache:
                shutil.rmtree(FI.ROOT / "results" / "validation" / cache, ignore_errors=True)
            code, out, sec = FI.run(cmd, env=env)
            failed = re.findall(r"\[\s*FAIL\w*\s*\]\s*(\S+)", out) if key == "unit" else []
            res[key] = dict(caught=code != 0, code=code, seconds=round(sec, 1), failed=failed[:6], tail=out[-1500:] if code else "")
        with ThreadPoolExecutor(3) as pool:   # no more at once: a check slowed down to its time limit would count as a catch
            list(pool.map(lambda c: one(*c), stage))
        print("      " + ", ".join(f"{k} {'CAUGHT' if v['caught'] else 'passes'} ({v['seconds']:.0f} s)" for k, v in res.items()), flush=True)
        log.write(json.dumps(res) + "\n")
        log.flush()
        if not every and any(v["caught"] for v in res.values()):
            break
    return res


def newer_pool(seed):
    """[(id, group, index in the group, quota, site)]: every group's sites in random order."""
    pool = []
    for g, (quota, files) in NEWER.items():
        found = [(f, s) for f in files for s in sites(f)]
        random.Random(f"{seed}-{g}").shuffle(found)
        pool.append((g, quota, found))
    return pool


def run_newer(a):
    if a.report is not None:
        res = {}
        for d in a.report or [OUT_NEWER]:
            res.update(json.loads((Path(d) / "results.json").read_text(encoding="utf-8")))
        done = {k: v for k, v in sorted(res.items()) if "detectors" in v}
        rows = ["| group | mutants | caught | first caught by unit / regression / mesh files / the rest | survivors |", "|---|---:|---:|---|---|"]
        for g in list(NEWER) + ["all"]:
            sel = {k: v for k, v in done.items() if g in (v["group"], "all")}
            hit = {k: [c for c, d in v["detectors"].items() if d["caught"]] for k, v in sel.items()}
            n = [sum(c in h for h in hit.values()) for c in ("unit", "reg", "file")]
            rows.append(f"| {g} | {len(sel)} | {sum(bool(h) for h in hit.values())} | {n[0]} / {n[1]} / {n[2]} / "
                        f"{sum(bool(h) and not set(h) & {'unit', 'reg', 'file'} for h in hit.values())} | {', '.join(k for k, h in hit.items() if not h)} |")
        slow = [k for k, v in done.items() if any(d["caught"] for d in v["detectors"].values()) and
                all(d["code"] == 124 for d in v["detectors"].values() if d["caught"])]
        rows.append(f"\ncaught only by a check's time limit: {', '.join(slow) or 'none'}")
        for k, v in done.items():
            if not any(d["caught"] for d in v["detectors"].values()):
                rows.append(f"\n{k} {v['file']}:{v['line']}\n    - {v['old']}\n    + {v['new']}")
        print("\n".join(rows))
        return 0
    if FI.git("status", "--porcelain", "--", "cpp", "CMakeLists.txt").stdout.strip():
        print("cpp/ has uncommitted changes: use a clean worktree")
        return 2
    OUT_NEWER.mkdir(parents=True, exist_ok=True)
    resf = OUT_NEWER / "results.json"
    results = json.loads(resf.read_text(encoding="utf-8")) if a.resume and resf.exists() else {}
    shard, shards = (int(q) for q in a.shard.split("/"))
    env = dict(os.environ, FENICE_EXE=str(FI.BUILD / ("fenice" + FI.EXT)), PYTHONPATH=str(FI.ROOT / "python"))
    # the unit tests write to a fixed folder of the temporary directory: one directory per checkout, or two shards spoil each other's files
    tmp = Path(tempfile.gettempdir()) / f"mutants_{FI.ROOT.name}"
    tmp.mkdir(exist_ok=True)
    env.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    log = open(OUT_NEWER / "log.txt", "a", encoding="utf-8")
    ok, out = FI.build()
    if not ok or (not results and any(v["caught"] for v in detect_staged(env, log, every=True).values())):
        print(out[-2000:] if not ok else "the unmodified solver fails a check: no study possible")
        return 2
    try:
        for g, quota, found in newer_pool(a.seed):
            # the shard's share of the quota, drawn from its own share of the shuffled sites
            want = sum(1 for q in range(quota) if q % shards == shard - 1)
            for i, (f, (no, x, y, pos)) in enumerate(found):
                if i % shards != shard - 1:
                    continue
                if sum(v["group"] == g and "detectors" in v for v in results.values()) >= want:
                    break
                mid = f"{''.join(q[0] for q in g.split()).upper()}{i + 1:03d}"
                if mid in results:
                    continue
                old = read(f)[0].split("\n")[no - 1]
                m = dict(id=mid, group=g, file=f, line=no, old=old, new=mutate_line(old, x, y, pos), a=x, b=y)
                print(f"{mid} {f}:{no}  {x.strip()} -> {y.strip()}   {old.strip()[:90]}", flush=True)
                apply_mutant(m)
                ok, out = FI.build()
                rec = dict(m, old=old.strip(), new=m["new"].strip())
                results[mid] = dict(rec, detectors=detect_staged(env, log)) if ok else dict(rec, error="does not compile")
                kill_strays()
                restore(m)
                resf.write_text(json.dumps(results, indent=1), encoding="utf-8")
    finally:
        for _, files in NEWER.values():
            for f in files:
                FI.git("checkout", "--", f)
        FI.build()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", nargs="*", default=None, metavar="DIR", help="statistics from results.json (with --newer: of these folders together)")
    ap.add_argument("--newer", action="store_true", help="the sources outside the first pool (NEWER)")
    ap.add_argument("--shard", default="1/1", metavar="I/N", help="with --newer: the I-th of N parts")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.newer:
        return run_newer(a)
    a.report = a.report is not None
    OUT.mkdir(parents=True, exist_ok=True)
    resf = OUT / "results.json"
    results = json.loads(resf.read_text(encoding="utf-8")) if (a.resume or a.report) and resf.exists() else {}
    if a.report:
        print(stats(results))
        (OUT / "table.md").write_text(table(results) + "\n", encoding="utf-8")
        return 0
    pool = draw(a.n, a.seed)
    if a.list:
        for i, (f, (no, x, y, pos)) in enumerate(pool[:a.n * 2]):
            print(f"M{i + 1:03d} {f}:{no} '{x.strip()}' -> '{y.strip()}'   {read(f)[0].split(chr(10))[no - 1].strip()[:90]}")
        print(f"{len(pool)} mutation sites in {len(FILES)} files")
        return 0
    if FI.git("status", "--porcelain", "--", "cpp", "CMakeLists.txt").stdout.strip():
        print("cpp/ has uncommitted changes: use a clean worktree")
        return 2
    env = dict(os.environ, FENICE_EXE=str(FI.BUILD / ("fenice" + FI.EXT)))
    log = open(OUT / "log.txt", "a" if a.resume else "w", encoding="utf-8")
    ok, out = FI.build()
    if not ok:
        print(out[-3000:])
        return 2
    if not a.resume:
        base = FI.detect(env, log)
        if any(v["caught"] for v in base.values()):
            print("the unmodified solver fails a check: no study possible")
            return 2
    taken, compiled, rejected = 0, len([1 for v in results.values() if "detectors" in v]), 0
    try:
        for i, (f, (no, x, y, pos)) in enumerate(pool):
            if compiled >= a.n:
                break
            mid = f"M{i + 1:03d}"
            if mid in results:
                continue
            text, _ = read(f)
            old = text.split("\n")[no - 1]
            m = dict(id=mid, file=f, line=no, old=old, new=mutate_line(old, x, y, pos), a=x, b=y)
            print(f"{mid} {f}:{no}  {x.strip()} -> {y.strip()}   {old.strip()[:80]}", flush=True)
            apply_mutant(m)
            ok, out = FI.build()
            if not ok:
                restore(m)
                results[mid] = dict(error="does not compile", file=f, line=no, a=x, b=y)
                log.write(f"--- {mid} does not compile\n")
                resf.write_text(json.dumps(results, indent=1), encoding="utf-8")
                continue
            res = FI.detect(env, log)
            kill_strays()
            restore(m)
            results[mid] = dict(detectors=res, file=f, line=no, a=x, b=y, old=old.strip(), new=m["new"].strip())
            compiled += 1
            resf.write_text(json.dumps(results, indent=1), encoding="utf-8")
    finally:
        for f in FILES:
            FI.git("checkout", "--", f)
        FI.build()
    print(stats(results))
    (OUT / "table.md").write_text(table(results) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
