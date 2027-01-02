"""Runs with device = gpu against the CPU of the same build.

In double precision the card gives the CPU's final state byte for byte; what its kernels do not cover is refused with a message that names it. Every
configuration of regression.py, random combinations of sides, schemes and gases on uniform and refined meshes, and runs with tabulated sides, snapshots
and a resume go through it. With the fluxes in single precision (gpu_precision = mixed) the state stays close, a resumed run is the uninterrupted one, and
no mass and no energy is lost or gained in a box with solid sides.

    python cpp/tests/device_runs.py            # the card's code on the CPU (FENICE_GPU_ON_CPU=1): any machine, any build
    python cpp/tests/device_runs.py --card     # on the graphics card too (a build with FV_GPU=ON)
    python cpp/tests/device_runs.py --random 300 --seed 3

Only numpy is needed.  Exit code 0 when everything matches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regression

# What a refusal may name: anything else is a gap of the kernels nobody decided on
NOT_COVERED = ("mesh_file", "a moving body", "use_les", "use_channel_wall_model", "sst with a body in 2-D", "flux_quadrature", "positivity_fallback",
               "a mesh with fewer than three cells", "a source that depends on time", "a body cut by the domain")
# mixed against double, of the largest value of the variable (of the momentum for its components)
CLOSE = 1e-4
# the same on a refined mesh, of the means over the cells of the base mesh, averaged over them: at a shock a rounding decides which leaves are refined and
# where a level jump falls back to limited slopes, in double as well
CLOSE_REFINED = 1e-3
# where a stiffened gas is in tension
CLOSE_IN_TENSION = 1e-1
# on the card, where a kernel calls pow (the ghost values of a curved slip wall in 2-D): the last digit is not the CPU's
ROUNDING = 1e-12
ROUNDING_MIXED = 1e-6
# the same with the SST model, whose tanh, exp, log and cbrt are the card's own (k and omega among the variables)
ROUNDING_SST = 1e-8
ROUNDING_SST_MIXED = 1e-3
# mass and energy in a closed box, mixed: of their value, over a run (in double the weights of a time scheme round to 2e-14)
CONSERVED = 5e-14
SIDES = ["wall", "no_slip", "moving_wall", "vel_inlet", "massflow_inlet", "outlet", "transmissive", "nonreflecting"]


def run(case, values, folder, on_cpu=False, memory=None, said=None):
    """(final state and leaves (None: a uniform mesh), or None and the last line the solver printed); all it printed goes to the list `said`"""
    if case.startswith("riemann2d:"):
        case = regression.riemann_case_file(int(case.split(":")[1]), folder)
    dump = os.path.join(folder, "final.npz")
    values = {"save_interval": 1000000000, "boundary_order": 1, **values, "use_mpi": "false", "output_root": folder, "dump_state": dump}
    cmd = [regression.EXE, "--case", case, "--no-logo", "--threads", "2"]
    for k, v in values.items():
        cmd += ["--set", f"{k}={str(v).replace('{REF}', regression.REF)}"]
    env = dict(os.environ, FENICE_NO_PIN="1", **({"FENICE_GPU_ON_CPU": "1"} if on_cpu else {}), **({"FENICE_GPU_MEMORY": str(memory)} if memory else {}))
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    if said is not None:
        said.append(res.stdout)
    if res.returncode != 0 or not os.path.exists(dump):
        return None, ((res.stdout + res.stderr).strip().splitlines() or ["no output"])[-1]
    with np.load(dump) as d:
        U = np.concatenate([d["U"], d["turbulence"]], axis=1) if "turbulence" in d else d["U"].copy()
        return Final(U, d["leaf_meta"].copy() if "leaf_meta" in d else None), ""


class Final:
    """The final state of a run, on the leaves of a refined mesh with their boxes and levels."""
    def __init__(self, U, leaves):
        self.U, self.leaves = U, leaves

    def tobytes(self):
        return self.U.tobytes() + (b"" if self.leaves is None else self.leaves.tobytes())

    def on_base_mesh(self):
        """The means over the cells of the base mesh."""
        m = self.leaves
        dim = (m.shape[1] - 1) // 2
        size, level = m[:, 1:2 * dim:2] - m[:, 0:2 * dim:2], m[:, -1]
        h = (size * 2.0 ** level[:, None])[0]
        at = np.floor((0.5 * (m[:, 0:2 * dim:2] + m[:, 1:2 * dim:2]) - m[:, 0:2 * dim:2].min(axis=0)) / h).astype(int)
        cell = np.ravel_multi_index(at.T, at.max(axis=0) + 1)
        out = np.zeros((cell.max() + 1, self.U.shape[1]))
        np.add.at(out, cell, self.U * 0.5 ** (dim * level[:, None]))
        return out


def close(a, b):
    """(distance of two runs in double and mixed precision, whether that is close)"""
    if a.leaves is None:
        d = distance(a.U, b.U)
        return d, d < CLOSE
    if a.tobytes() == b.tobytes():
        return 0.0, True
    d = distance(a.on_base_mesh(), b.on_base_mesh(), np.mean)
    return d, d < CLOSE_REFINED


def distance(a, b, over=np.max):
    scale = np.abs(a).max(axis=0)
    momentum = [1, 2] + ([4] if a.shape[1] in (5, 7) else [])   # (6, 7: with rho k and rho omega)
    # (a fluid at rest: its momentum is a rounding of the pressure)
    scale[momentum] = max(scale[momentum].max(), 1e-6 * np.sqrt(scale[0] * scale[3]))
    return float((over(np.abs(a - b), axis=0) / np.maximum(scale, 1e-30)).max())


def in_tension(a, values):
    """A stiffened gas somewhere below zero pressure: a flow at the edge of what the schemes hold, where a rounding decides between their switches."""
    U, g = a.U, float(values.get("gamma", 1.4))
    momentum = [1, 2] + ([4] if U.shape[1] > 4 else [])
    return "p_inf" in values and ((g - 1) * (U[:, 3] - 0.5 * (U[:, momentum] ** 2).sum(axis=1) / U[:, 0]) - g * float(values["p_inf"])).min() < 0


def calls_pow(case, values):
    """A 2-D body whose wall the gas slides along."""
    return case == "IBM Supersonic Flow over Cylinder" or "ibm_shape" in values and str(values.get("nz", 1)) == "1" and str(values.get("use_viscous", "true")).lower() == "false"


def is_sst(values):
    return values.get("turbulence_model") == "sst"


def nearly(a, b, limit):
    """The same leaves, and states that differ by a rounding."""
    leaves = [None if x.leaves is None else x.leaves.tobytes() for x in (a, b)]
    return leaves[0] == leaves[1] and a.U.shape == b.U.shape and distance(a.U, b.U) < limit


def outputs(folder):
    """The snapshots and tables of a run."""
    files = [f for f in glob.glob(folder + "/**/*", recursive=True) if f.endswith((".vtr", ".vtu", ".csv"))]
    return {os.path.relpath(f, folder): open(f, "rb").read() for f in files}


def against_cpu(case, values, card):
    """The findings of one configuration: (verdict, what is wrong)."""
    with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tmp:
        def go(name, extra, on_cpu=False):
            folder = os.path.join(tmp, name)
            os.makedirs(folder)
            return run(case, {**values, **extra}, folder, on_cpu)
        ref, why = go("cpu", {})
        if ref is None:
            return "", f"the CPU run failed: {why}"
        if is_sst(values) and ref.U.shape[1] < 6:
            return "", "the final state has no k and omega"
        mixed, rounding = {}, 0.0
        for name, on_cpu in [("path", True)] + ([("card", False)] if card else []):
            U, why = go(name, {"device": "gpu", "gpu_precision": "double"}, on_cpu)
            if U is None:
                if "device = gpu does not cover" in why and any(k in why for k in NOT_COVERED):
                    return "not covered: " + why.split("does not cover ")[1].split(":")[0], ""
                return "", f"{name}: {why}"
            own_functions = calls_pow(case, values) or is_sst(values)
            rounded = name == "card" and own_functions and U.tobytes() != ref.tobytes()
            if U.tobytes() != ref.tobytes() and not (rounded and nearly(ref, U, ROUNDING_SST if is_sst(values) else ROUNDING)):
                return "", f"{name}: differs from the CPU" + (f" by {distance(ref.U, U.U):.1e}" if ref.U.shape == U.U.shape else ": other leaves")
            if rounded:
                rounding = distance(ref.U, U.U)
            if not rounded and outputs(os.path.join(tmp, name)) != outputs(os.path.join(tmp, "cpu")):
                return "", f"{name}: the snapshots or tables differ from the CPU's"
            U, why = go(name + "_mixed", {"device": "gpu", "gpu_precision": "mixed"}, on_cpu)
            if U is None or not (close(ref, U)[1] or (in_tension(ref, values) and close(ref, U)[0] < CLOSE_IN_TENSION)):
                return "", f"{name}, mixed: {why or format(close(ref, U)[0], '.1e') + ' from double'}"
            mixed[name] = U
        if card and mixed["path"].tobytes() != mixed["card"].tobytes() and not (own_functions and nearly(mixed["path"], mixed["card"], ROUNDING_SST_MIXED if is_sst(values) else ROUNDING_MIXED)):
            return "", "mixed: the card and its code on the CPU differ"
        on_card = f" (on the card {rounding:.0e})" if rounding else ""
        return f"same bits{on_card}, mixed {close(ref, mixed['path'])[0]:.0e}", ""


# A stream that carries a spot of gas past a steady source of heat and momentum
SOURCE_CASE = '''[case]
name = "Heated Spot"
[mesh]
Lx = 1.0
Ly = 1.0
nx = 16
ny = 16
[boundaries]
bc_xmin = "periodic"
bc_xmax = "periodic"
bc_ymin = "wall"
bc_ymax = "wall"
[initial]
state = { rho = "1 + 0.8*exp(-((x-0.3)^2+(y-0.5)^2)/0.01)", u = 1.0, v = 0.1, p = 1.0 }
[source]
source_mx = "0.5*sin(6.283185307179586*y)"
source_E = "4*exp(-((x-0.7)^2+(y-0.4)^2)/0.02)"
'''


def random_runs(n, seed):
    r = random.Random(seed)
    for i in range(n):
        three = r.random() < 0.5
        case = r.choice(["Taylor-Green Vortex 3D", "Lid Driven Cavity"] if three else ["Taylor-Green Vortex", "Isentropic Vortex", "Lid Driven Cavity"])
        v = dict(nx=r.randint(3, 14), ny=r.randint(3, 14), max_steps=8, t_end=50, cfl=0.3)
        if three:
            v.update(nz=r.randint(3, 9), Lz=1.0)
        for a in "xyz" if three else "xy":
            v[f"bc_{a}min"], v[f"bc_{a}max"] = ("periodic", "periodic") if r.random() < 0.3 else (r.choice(SIDES), r.choice(SIDES))
        rec = r.choice(["none", "muscl", "muscl", "weno5"])
        schemes = ["Explicit Euler", "SSP Runge-Kutta 2", "SSP Runge-Kutta 3"]
        v.update(reconstruction=rec, boundary_order=1 if rec == "none" else r.choice([1, 2]), time_scheme=schemes[2] if rec == "weno5" else r.choice(schemes),
                 muscl_limiter=r.choice(["Minmod", "Van Leer", "MC", "Koren", "Superbee"]), riemann_solver=r.choice(["HLLC", "HLLC (Low-Mach Thornber)"]),
                 shock_blend=r.choice([0, 0.2]), use_viscous=r.random() < 0.7, mu=r.choice([0.01, 0.05]), nrbc_beta=r.choice([-1, 0.3, 1]),
                 u_in=r.choice([0.1, 0.5]), v_in=r.choice([0, 0.2]), rho_in=r.choice([1, 1.3]), p_out=r.choice([0.9, 1.1]))
        if r.random() < 0.3:
            v.update(eos_type="Stiffened Gas", gamma=2.5, p_inf=1.0)
        if r.random() < 0.3:
            v.update(use_bodyforce=True, gx=0.1, gy=-0.4, gz=0.2 if three else 0)
        yield f"random {i}", case, v


def refined_runs(n, seed):
    """The same with up to three levels of refinement: a box that may touch the sides, and leaves the indicator chooses."""
    r = random.Random(f"refined {seed}")
    for name, case, v in random_runs(n, seed + 1000):
        three = "nz" in v
        if not three and r.random() < 0.4:
            case = "Sod Shock Tube"
        v.update({a: r.randint(3, 8 if three else 14) for a in ("nx", "ny")}, max_steps=6, mu=r.choice([0.001, 0.01]), Lx=1.0, Ly=1.0)
        if three:
            v["nz"] = r.randint(3, 6)
        if case == "Isentropic Vortex":
            v.update(Lx=10.0, Ly=10.0)
        top = r.choice([1, 2, 2] if three else [1, 2, 3])
        threshold = r.choice([0.05, 0.15, 0.4, 5])
        v.update(use_amr="true", amr_max_level=top, amr_init_levels=r.randint(0, top), amr_refine_every=r.choice([1, 2, 3]), amr_diffusion=r.choice([0, 1, 2]),
                 amr_refine_threshold=threshold, amr_derefine_threshold=threshold * r.choice([0.5, 0.9]))
        if r.random() < 0.75:
            box = []
            for a in ("Lx", "Ly", "Lz")[:3 if three else 2]:
                low, width = r.uniform(0, 0.8), r.uniform(0.1, 0.45)
                low = r.choice([0.0, low, 1.0 - width])
                box += [low * v[a], min(low + width, 1.0) * v[a]]
            v["amr_force_box"] = ",".join(f"{x:.6g}" for x in box)
        yield "refined " + name, case, v


def body_runs(n, seed):
    """Bodies at rest: shapes, places, sizes, up to two levels of refinement, schemes, gases, sides. A body the solver refuses there is passed over."""
    r = random.Random(f"body {seed}")
    for i in range(n):
        flat = r.random() < 0.5                # 2-D
        top = r.choice([0, 0, 1, 2, 3] if flat else [0, 0, 1, 2])
        cells = r.randint(24, 72) if flat else r.randint(16, 30)   # of the finest level along y, on a domain 2 x 1 (x 1)
        ny = max(4, cells >> top)
        h = 1.0 / (ny << top)
        shape = r.choice(["Cylinder", "Cylinder", "NACA 0012", "NACA 4415"] if flat else ["Sphere", "Sphere", "Cylinder", "NACA 0012", "Surface"])
        nz = ny if shape in ("Sphere", "Surface") else max(3, ny // r.choice([1, 2]))
        radius = r.uniform(3 * h, 0.3)
        place = lambda size: r.choice([0.5 * size, r.uniform(min(radius + 5 * h, 0.5 * size), max(size - radius - 5 * h, 0.5 * size))])
        v = dict(nx=2 * ny, ny=ny, nz=nz, Lx=2.0, Ly=1.0, Lz=1.0 if nz == ny else nz / ny, max_steps=6, t_end=50, cfl=0.3, use_ibm="true", ibm_shape=shape,
                 ibm_radius=round(radius, 4), ibm_cx=round(place(1.4), 4), ibm_cy=round(place(1.0), 4), ibm_cz=round(place(1.0), 4), ibm_chord=round(max(2 * radius, 0.4), 4))
        if shape.startswith("NACA"):
            v.update(ibm_aoa=r.choice([0, 4, 12]))
        if shape == "Surface":
            v.update(ibm_file="{REF}/brick.stl", ibm_chord=round(r.uniform(0.3, 0.5), 3), ibm_aoa=r.choice([0, 10]))
        v["bc_xmin"], v["bc_xmax"] = r.choice([("vel_inlet", "transmissive"), ("vel_inlet", "nonreflecting"), ("massflow_inlet", "outlet"), ("periodic", "periodic")])
        if flat:
            v.update(nz=1, Lz=1.0)
        viscous = r.random() < 0.6
        walls = ["periodic", "wall", "no_slip"] if viscous else ["periodic", "wall", "transmissive"]
        for a in "y" if flat else "yz":
            v[f"bc_{a}min"], v[f"bc_{a}max"] = ("periodic", "periodic") if r.random() < 0.3 else (r.choice(walls[1:]), r.choice(walls[1:]))
        rec = r.choice(["none", "muscl", "muscl", "weno5"])
        schemes = ["Explicit Euler", "SSP Runge-Kutta 2", "SSP Runge-Kutta 3"]
        v.update(reconstruction=rec, boundary_order=1 if rec == "none" else r.choice([1, 2]), time_scheme=schemes[2] if rec == "weno5" else r.choice(schemes),
                 muscl_limiter=r.choice(["Minmod", "Van Leer", "MC"]), riemann_solver=r.choice(["HLLC", "HLLC (Low-Mach Thornber)"]), shock_blend=r.choice([0, 0.2]),
                 use_viscous="true" if viscous else "false", mu=r.choice([0.002, 0.02]), u_in=r.choice([0.3, 1.0]), rho_in=1, p_out=r.choice([0.95, 1]))
        if r.random() < 0.25:
            v.update(eos_type="Stiffened Gas", gamma=2.5, p_inf=1.0)
        if r.random() < 0.3:
            v.update(use_bodyforce="true", gx=0.2, gy=-0.3, gz=0 if flat else 0.1)
        if r.random() < 0.2:
            v.update(source_mx="0.3*sin(3*x)", source_E="0.2")
        if top:
            v.update(use_amr="true", amr_max_level=top, amr_refine_every=r.choice([1, 2, 3]), amr_refine_threshold=0.1, amr_derefine_threshold=0.06)
        yield f"body {i} ({'2-D' if flat else '3-D'} {shape}, {top} levels)", "IBM Flow over Cylinder", v


def cut_body_runs(n, seed):
    """Bodies at rest cut by a slip y side, a z side or one of each (planes of symmetry)."""
    r = random.Random(f"cut body {seed}")
    for name, case, v in body_runs(6 * n, seed + 500):
        if v["ibm_shape"] not in ("Sphere", "Surface") or v["nz"] == 1:
            continue
        planes = r.choice(["y", "z", "yz"])
        for a in planes:
            end = r.choice(["min", "max"])
            v[f"ibm_c{a}"] = 0.0 if end == "min" else v[f"L{a}"]
            v[f"bc_{a}{end}"] = "wall"
            if v[f"bc_{a}max" if end == "min" else f"bc_{a}min"] == "periodic":
                v[f"bc_{a}max" if end == "min" else f"bc_{a}min"] = "wall"
        for a in "yz".replace(planes, ""):
            v[f"ibm_c{a}"] = 0.5
        v.update({"ibm_cx": 0.8, "ibm_radius": min(v["ibm_radius"], 0.3)}, **({"gy": 0} if "y" in planes else {}), **({"gz": 0} if "z" in planes else {}))
        if "y" in planes and v.get("use_viscous") != "false" and r.random() < 0.5:   # a road that moves along x
            side = "bc_ymin" if v["ibm_cy"] == 0.0 else "bc_ymax"
            v.update({side: "moving_wall", "v_in": 0, "use_bodyforce": "false"})
            name = "moving road, " + name
        yield f"cut by {planes}, {name}", case, v
        n -= 1
        if not n:
            return


def sst_runs(n, seed):
    """The k-omega SST model on the meshes of the generators above, uniform and refined, without and with bodies in 3-D, where the solver takes it."""
    r = random.Random(f"sst {seed}")
    makers = (random_runs, refined_runs, body_runs, cut_body_runs)
    for i in range(n):
        for name, case, v in makers[i % 4](40, seed + 2000 + i):
            if "ibm_shape" in v and v["nz"] == 1 or r.random() < 0.7:
                continue
            for a in "xyz":
                for k in (f"bc_{a}min", f"bc_{a}max"):
                    if v.get(k) == "moving_wall" and a != "y":   # (a road is a y side)
                        v[k] = "wall"
            if "moving_wall" in (v.get("bc_ymin"), v.get("bc_ymax")):
                v["v_in"] = 0
            for k in ("eos_type", "gamma", "p_inf"):
                v.pop(k, None)
            v.update(use_viscous="true", turbulence_model="sst", mu=r.choice([1e-5, 1e-4, 1e-3]), reynolds=0, turbulence_intensity=r.choice([0.01, 0.1]), turbulence_viscosity_ratio=r.choice([1, 20]))
            if v["bc_xmin"] == "vel_inlet" and r.random() < 0.3:
                v["bc_xmin"] = "massflow_inlet"
            yield f"SST {i}, {name}", case, v
            break


def body_against_cpu(case, values, card):
    verdict, wrong = against_cpu(case, values, card)
    return ("the CPU does not run it: " + wrong[-90:], "") if "the CPU run failed" in wrong else (verdict, wrong)


def resumed(case, values, card):
    """A run stopped and resumed is the uninterrupted one."""
    for precision in ("double", "mixed"):
        with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tmp:
            one, two = os.path.join(tmp, "one"), os.path.join(tmp, "two")
            os.makedirs(one)
            os.makedirs(two)
            v = {**values, "device": "gpu", "gpu_precision": precision}
            whole, why = run(case, v, one, not card)
            half, why = run(case, {**v, "max_steps": 13}, two, not card)
            if half is None:
                return "", f"{precision}: {why}"
            os.remove(os.path.join(two, "final.npz"))
            rest, why2 = run(case, {**v, "resume": "true"}, two, not card)
            if whole is None or rest is None or whole.tobytes() != rest.tobytes():
                return "", f"{precision}: the resumed run differs {why}{why2}"
    return "resumed run the same", ""


def outgrown(case, values, card):
    """A mesh that outgrows the card: the run stops with a checkpoint, and resumed on the CPU it is the uninterrupted run (with the SST model on the card to a rounding)."""
    with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tmp:
        one, two = (os.path.join(tmp, n) for n in ("one", "two"))
        for folder in (one, two):
            os.makedirs(folder)
        v = {**values, "device": "gpu", "gpu_precision": "double"}
        whole, why = run(case, {**values, "device": "cpu"}, one)
        if whole is None:
            return "", why
        low, high = 0.05, 200.0
        while True:   # between too little memory to start (MB) and enough for the run to end: what is too little once the mesh has grown
            room = (low * high) ** 0.5
            stopped, why = run(case, v, two, not card, memory=room)
            if "saved in the checkpoint" in why:
                break
            if high < 1.0005 * low:
                return "", f"the mesh never outgrew the memory {why}"
            low, high = (room, high) if stopped is None else (low, room)
        rest, why = run(case, {**values, "device": "cpu", "resume": "true"}, two)
        if rest is None or not (nearly(whole, rest, ROUNDING_SST) if card and is_sst(values) else rest.tobytes() == whole.tobytes()):
            return "", f"resumed on the CPU the run differs {why}"
    return f"stopped at {room:.2f} MB, resumed the same", ""


def lent(case, values, card):
    """A card with just enough memory for the run to end: part of it lies in the computer's memory, and the final state is that of a card with room, in both precisions."""
    notes = []
    for precision in ("double", "mixed"):
        with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tmp:
            v = {**values, "device": "gpu", "gpu_precision": precision}
            whole, why = run(case, v, tmp, not card)
            if whole is None:
                return "", why
            low, high, least, said = 0.05, 200.0, None, []
            while high > 1.02 * low:   # (MB)
                middle = (low * high) ** 0.5
                text = []
                tight, why = run(case, v, tmp, not card, memory=middle, said=text)
                if tight is None and "FENICE_GPU_MEMORY" not in why:
                    return "", why
                if tight is None:
                    low = middle
                else:
                    high, least, said = middle, tight, text
            if least is None or "are kept in the computer's memory" not in said[0]:
                return "", f"{precision}: nothing went to the computer's memory"
            if least.tobytes() != whole.tobytes():
                return "", f"{precision}: the final state is another one with {high:.2f} MB"
            notes.append(f"{high:.2f} MB in {precision}")
    return f"the same with {' and '.join(notes)}", ""


def conserved(case, values, card):
    """Mass and energy of a run in mixed precision in a closed box (a sliding side does work: the mass alone)."""
    names = ("mass",) if "moving_wall" in values.values() else ("mass", "total_energy")
    drift = 0.0
    for on_cpu in ([True, False] if card else [True]):
        with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as folder:
            end, why = run(case, {**values, "device": "gpu", "gpu_precision": "mixed"}, folder, on_cpu)
            if end is None:
                return "", why
            rows = np.genfromtxt(glob.glob(os.path.join(folder, "*", "*_monitor.csv"))[0], delimiter=",", names=True)
            if rows["kinetic_energy"].max() == rows["kinetic_energy"].min():
                return "", "nothing moves"
            for name in names:
                drift = max(drift, np.abs(rows[name] / rows[name][0] - 1.0).max())
    return f"{' and '.join(names)} kept to {drift:.1e}", "" if drift <= CONSERVED else f"{' or '.join(names)} moves by {drift:.1e}"


def slow_flow_warning(case, values, card):
    """A slow flow in mixed precision says so at the start; a faster one, one at rest and double precision do not."""
    base = {**values, "device": "gpu", "nx": 8, "ny": 8, "max_steps": 1, "use_mpi": "false", "save_interval": 1000000000}
    lid = {"use_viscous": "true", "mu": 0.01}
    for extra, expected in (({"u_in": 0.01}, True), ({"u_in": 0.5}, False), ({"u_in": 0}, False), ({"u_in": 0.01, "gpu_precision": "double"}, False)):
        with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tmp:
            cmd = [regression.EXE, "--case", case, "--no-logo", "--threads", "1"]
            for k, v in {**base, **lid, **extra, "output_root": tmp}.items():
                cmd += ["--set", f"{k}={v}"]
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=dict(os.environ, **({} if card else {"FENICE_GPU_ON_CPU": "1"})))
            if res.returncode != 0:
                return "", res.stdout[-300:] + res.stderr[-300:]
            if ("[WARNING] A slow flow" in res.stdout) != expected:
                return "", f"{extra}: the warning is {'missing' if expected else 'there'}"
    return "warned when slow, only then", ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", action="store_true", help="run on the graphics card too")
    ap.add_argument("--only", default="", help="substring filter on the names")
    ap.add_argument("--random", type=int, default=60, help="random combinations, and as many on refined meshes (default 60)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="runs side by side")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="fv_device_", ignore_cleanup_errors=True) as tables:
        table = os.path.join(tables, "u.csv")
        with open(table, "w") as f:
            f.write("t,value\n0,0.1\n0.05,0.9\n0.2,0.4\n")
        flow = dict(nx=24, ny=20, t_end=0.2, reconstruction="muscl", boundary_order=2, use_viscous="true", mu=0.02, save_interval=4, u_in_table=table)
        # (leaves that come and go)
        refined = dict(t_end=0.04, save_interval=15, use_amr="true", amr_max_level=2, amr_refine_every=2, amr_refine_threshold=0.1, amr_derefine_threshold=0.06)
        source = os.path.join(tables, "heated_spot")
        os.makedirs(source)
        with open(os.path.join(source, "case.toml"), "w") as f:
            f.write(SOURCE_CASE)
        whole = {"moving lid, tabulated": ("Lid Driven Cavity", dict(flow, monitor_interval=3)),
                 "inlet, tabulated, to a non-reflecting outlet": ("Lid Driven Cavity", dict(flow, bc_xmin="vel_inlet", bc_xmax="nonreflecting", p_out=1, monitor_interval=5,
                                                                                            time_scheme="SSP Runge-Kutta 3", reconstruction="weno5")),
                 **{"brick on the road, moving, tabulated" + n: ("IBM Flow over Cylinder", dict(
                     Lx=2.0, Ly=1.0, Lz=1.0, nx=32, ny=16, nz=16, ibm_cx=0.8, t_end=0.05, save_interval=5, monitor_interval=4, bc_ymin="moving_wall", bc_ymax="wall", bc_zmin="wall", bc_zmax="wall",
                     ibm_shape="Surface", ibm_file="{REF}/brick.stl", ibm_chord=0.5, ibm_cy=0, ibm_cz=0, v_in=0, mu=0.01, reynolds=0, u_in_table=table, **v))
                    for n, v in (("", {}), (", refined", dict(use_amr="true", amr_max_level=1, amr_refine_every=3)))},
                 "3-D vortex": ("Taylor-Green Vortex 3D", dict(nx=12, ny=10, nz=14, t_end=1.5, save_interval=5, monitor_interval=4)),
                 "moving lid, tabulated, refined": ("Lid Driven Cavity", {**flow, **refined, "monitor_interval": 3}),
                 "inlet, tabulated, to a non-reflecting outlet, refined": ("Lid Driven Cavity", {
                     **flow, **refined, "bc_xmin": "vel_inlet", "bc_xmax": "nonreflecting", "p_out": 1, "time_scheme": "SSP Runge-Kutta 3", "reconstruction": "weno5"}),
                 "mass flow, tabulated, refined": ("Lid Driven Cavity", {**flow, **refined, "bc_xmin": "massflow_inlet", "bc_xmax": "outlet", "p_out": 1}),
                 "steady source, refined": (source, {**refined, "reconstruction": "muscl", "t_end": 0.4}),
                 "refinement without levels": ("Taylor-Green Vortex", dict(nx=20, ny=16, t_end=0.4, use_amr="true", amr_max_level=0, time_scheme="SSP Runge-Kutta 3")),
                 "shock, refined": ("Sod Shock Tube", dict(nx=24, ny=10, Ly=0.4, t_end=0.15, save_interval=5, monitor_interval=4, reconstruction="muscl", boundary_order=2,
                                                           time_scheme="SSP Runge-Kutta 3", use_amr="true", amr_max_level=2)),
                 "3-D vortex, refined": ("Taylor-Green Vortex 3D", dict(nx=8, ny=8, nz=8, t_end=1.5, save_interval=6, monitor_interval=5, use_amr="true", amr_max_level=2,
                                                                        amr_refine_threshold=5, amr_derefine_threshold=3, amr_force_box="0,2,1,3,4,6.28")),
                 # (with the table of the loads)
                 "cylinder": ("IBM Flow over Cylinder", dict(nx=64, ny=32, t_end=0.05, save_interval=6, monitor_interval=3)),
                 "airfoil, refined": ("IBM Airfoil", dict(nx=48, ny=24, t_end=0.25, save_interval=9, monitor_interval=2, use_amr="true", amr_max_level=2, amr_refine_every=2)),
                 "slip cylinder in a fast flow, refined": ("IBM Supersonic Flow over Cylinder", dict(nx=30, ny=30, Lx=4.0, Ly=4.0, ibm_cx=1.0, ibm_cy=2.0, t_end=0.35,
                                                                                                     save_interval=9, monitor_interval=4, use_amr="true", amr_max_level=1)),
                 "sphere, refined": ("IBM Flow over Cylinder", dict(nx=24, ny=12, nz=12, Lz=2.0, ibm_shape="Sphere", ibm_cz=1.0, ibm_radius=0.3, t_end=0.03, save_interval=9,
                                                                    monitor_interval=4, use_amr="true", amr_max_level=1, amr_refine_every=3))}
        # bodies cut by the domain: half a body, one that stands on the road, both (with the table of the loads)
        cut = dict(Lx=2.0, Ly=1.0, Lz=1.0, nx=32, ny=16, nz=16, ibm_cx=0.8, t_end=0.05, save_interval=9, monitor_interval=4, bc_ymin="wall", bc_ymax="wall", bc_zmin="wall", bc_zmax="wall")
        brick = dict(ibm_shape="Surface", ibm_file="{REF}/brick.stl", ibm_chord=0.5)
        tree = dict(use_amr="true", amr_max_level=1, amr_refine_every=3)
        for n, v in (("half a sphere", dict(ibm_shape="Sphere", ibm_radius=0.4, ibm_cy=0.5, ibm_cz=0)), ("brick on the road", dict(brick, ibm_cy=0, ibm_cz=0.5)),
                     ("half a brick on the road", dict(brick, ibm_cy=0, ibm_cz=0)), ("half a sphere on the road", dict(ibm_shape="Sphere", ibm_radius=0.4, ibm_cy=0, ibm_cz=0))):
            whole[n] = ("IBM Flow over Cylinder", {**cut, **v})
            whole[n + ", slip"] = ("IBM Flow over Cylinder", {**cut, **v, "use_viscous": "false"})
            whole[n + ", refined"] = ("IBM Flow over Cylinder", {**cut, **v, **tree, "nx": 20, "ny": 10, "nz": 10})
            if "road" in n:   # the road moves with the stream
                whole[n + ", moving"] = ("IBM Flow over Cylinder", {**cut, **v, "bc_ymin": "moving_wall", "v_in": 0, "mu": 0.01, "reynolds": 0})
                whole[n + ", moving, refined"] = ("IBM Flow over Cylinder", {**cut, **v, **tree, "nx": 20, "ny": 10, "nz": 10, "bc_ymin": "moving_wall", "v_in": 0, "mu": 0.01, "reynolds": 0})
        # the k-omega SST model: without a body in 2-D and 3-D, then with bodies in 3-D
        sst = dict(use_viscous="true", turbulence_model="sst", mu=1e-4, reynolds=0, turbulence_intensity=0.05, turbulence_viscosity_ratio=5, reconstruction="muscl", boundary_order=1)
        eddies = dict(sst, u_in=0.5, rho_in=1, save_interval=7, monitor_interval=4, muscl_limiter="Van Leer")
        for n, c, v in (("vortices", "Taylor-Green Vortex", dict(nx=24, ny=20, t_end=0.6)), ("3-D vortices", "Taylor-Green Vortex 3D", dict(nx=12, ny=10, nz=14, t_end=1.0)),
                        ("shock", "Sod Shock Tube", dict(nx=40, ny=6, t_end=0.1, time_scheme="SSP Runge-Kutta 3")),
                        ("inlet", "Lid Driven Cavity", dict(nx=20, ny=16, t_end=0.4, bc_xmin="vel_inlet", bc_xmax="outlet", bc_ymin="wall", bc_ymax="wall", p_out=1)),
                        ("first order", "Taylor-Green Vortex", dict(nx=16, ny=16, t_end=0.4, reconstruction="none")), ("WENO5-Z", "Taylor-Green Vortex", dict(nx=16, ny=16, t_end=0.4, reconstruction="weno5", time_scheme="SSP Runge-Kutta 3"))):
            if n in ("inlet", "3-D vortices", "WENO5-Z"):   # beside no-slip sides, and over a road
                for name, sides in (("no-slip sides", dict(bc_ymin="no_slip", bc_ymax="no_slip")), ("a road", dict(bc_ymin="moving_wall", bc_ymax="wall", v_in=0))):
                    beside = {**eddies, **v, **sides, "boundary_order": 2, **({"bc_zmin": "no_slip", "bc_zmax": "wall"} if "3-D" in n else {})}
                    whole[f"SST, {n}, {name}"] = (c, beside)
                    whole[f"SST, {n}, {name}, refined"] = (c, {**beside, "nx": max(v["nx"] // 2, 6), "ny": max(v["ny"] // 2, 6), **({"nz": 6} if "3-D" in n else {}), "use_amr": "true",
                                                              "amr_max_level": 1 if "3-D" in n else 2, "amr_refine_every": 2, "amr_refine_threshold": 0.08, "amr_derefine_threshold": 0.05})
            whole["SST, " + n] = (c, {**eddies, **v})
            levels = 1 if "3-D" in n else 2
            whole["SST, " + n + ", refined"] = (c, {**eddies, **v, "nx": max(v["nx"] // 2, 6), "ny": max(v["ny"] // 2, 6), **({"nz": 6} if "3-D" in n else {}), "use_amr": "true", "amr_max_level": levels,
                                                    "amr_refine_every": 2, "amr_refine_threshold": 0.08, "amr_derefine_threshold": 0.05})
        for n, v in (("a sphere", dict(ibm_shape="Sphere", ibm_radius=0.25, ibm_cy=0.5, ibm_cz=0.5)), ("a brick", dict(brick, ibm_chord=0.4, ibm_cy=0.5, ibm_cz=0.5)),
                     ("half a sphere", dict(ibm_shape="Sphere", ibm_radius=0.4, ibm_cy=0.5, ibm_cz=0)), ("half a brick on the road", dict(brick, ibm_cy=0, ibm_cz=0))):
            whole["SST, " + n] = ("IBM Flow over Cylinder", {**cut, **sst, **v})
            whole["SST, " + n + ", refined"] = ("IBM Flow over Cylinder", {**cut, **sst, **v, **tree, "nx": 20, "ny": 10, "nz": 10})
            if n in ("a sphere", "a brick"):   # close to the side, which its band reaches
                for name, side in (("a no-slip side", dict(bc_ymin="no_slip")), ("a road", dict(bc_ymin="moving_wall", v_in=0))):
                    near = {**cut, **sst, **v, **side, "ibm_cy": 0.45, "boundary_order": 2}
                    whole[f"SST, {n} over {name}"] = ("IBM Flow over Cylinder", near)
                    whole[f"SST, {n} over {name}, refined"] = ("IBM Flow over Cylinder", {**near, **tree, "nx": 20, "ny": 10, "nz": 10})
        for n, v in (("a brick", dict(brick, ibm_cy=0, ibm_cz=0.5)), ("half a brick", dict(brick, ibm_cy=0, ibm_cz=0))):   # standing on the road, which moves
            road = {**cut, **sst, **v, "bc_ymin": "moving_wall", "v_in": 0, "boundary_order": 2}
            whole[f"SST, {n} on a moving road"] = ("IBM Flow over Cylinder", road)
            whole[f"SST, {n} on a moving road, refined"] = ("IBM Flow over Cylinder", {**road, **tree, "nx": 20, "ny": 10, "nz": 10})
        whole["SST, a brick on a moving road, WENO5-Z"] = ("IBM Flow over Cylinder", {**cut, **sst, **brick, "ibm_cy": 0, "ibm_cz": 0.5, "bc_ymin": "moving_wall", "v_in": 0, "boundary_order": 2,
                                                                                      "reconstruction": "weno5", "time_scheme": "SSP Runge-Kutta 3"})
        # a start at Mach 3: small cells in the lee that the change of a stage alone would empty exchange their whole states (cylinders: supersonic_ibm)
        fast = {**cut, "u_in": 3.0, "p_out": 1 / 1.4, "cfl": 0.6, "t_end": 0.06, "reconstruction": "muscl"}
        for n, v in (("a sphere", dict(ibm_shape="Sphere", ibm_radius=0.25, ibm_cy=0.5, ibm_cz=0.5)), ("half a sphere", dict(ibm_shape="Sphere", ibm_radius=0.3, ibm_cy=0.5, ibm_cz=0)),
                     ("a brick on the road", dict(brick, ibm_chord=0.4, ibm_cy=0, ibm_cz=0.5))):
            for name, model in (("", {"use_viscous": "false"}), ("SST, ", {**sst, "u_in": 2.0, "cfl": 0.9})):   # (at Mach 3 the wall is hotter than the card's wall law knows)
                whole[name + n + " in a fast flow"] = ("IBM Flow over Cylinder", {**fast, **v, **model})
                whole[name + n + " in a fast flow, refined"] = ("IBM Flow over Cylinder", {**fast, **v, **model, **tree, "nx": 20, "ny": 10, "nz": 10})
        jobs = [(n, against_cpu, c, v) for n, (c, v) in regression.CASES.items()] + [(n, against_cpu, c, v) for make in (random_runs, refined_runs) for n, c, v in make(args.random, args.seed)]
        jobs += [(n, body_against_cpu, c, v) for make in (body_runs, cut_body_runs) for n, c, v in make(args.random, args.seed)]
        jobs += [(n, body_against_cpu, c, v) for n, c, v in sst_runs(max(args.random // 3, 4), args.seed)]
        jobs += [(n, against_cpu, c, v) for n, (c, v) in whole.items()] + [(n + ", resumed", resumed, c, v) for n, (c, v) in whole.items()]
        box = dict({f"bc_{a}{end}": "wall" for a in "xyz" for end in ("min", "max")}, nx=32, ny=32, reconstruction="muscl", boundary_order=2, max_steps=300, t_end=1000, monitor_interval=50)
        no_slip = {k: "no_slip" for k in box if k.startswith("bc_")}
        jobs += [(f"closed box, {n}", conserved, c, {**box, **v}) for n, c, v in (
            ("slip", "Isentropic Vortex", {}), ("no slip, viscous", "Taylor-Green Vortex", no_slip), ("first order", "Isentropic Vortex", {"reconstruction": "none"}),
            ("sliding side", "Lid Driven Cavity", {**no_slip, "bc_ymax": "moving_wall"}), ("refined", "Isentropic Vortex", {"use_amr": "true", "amr_max_level": 1}),
            ("cylinder", "IBM Flow over Cylinder", {"nx": 48, "ny": 24}), ("3-D", "Taylor-Green Vortex 3D", {"nx": 12, "ny": 12, "nz": 12}),
            ("half a brick on the road", "IBM Flow over Cylinder", {**cut, **brick, "ibm_cy": 0, "ibm_cz": 0, "max_steps": 100, "t_end": 1000, "save_interval": 1000000}))]
        jobs += [(n + ", outgrows the card", outgrown, *whole[n]) for n in ("shock, refined", "sphere, refined", "SST, half a brick on a moving road, refined")]
        jobs += [(n + ", on a small card", lent, *whole[n]) for n in ("3-D vortex", "shock, refined", "sphere, refined", "SST, half a brick on a moving road, refined")]
        jobs.append(("warning of a slow flow", slow_flow_warning, "Lid Driven Cavity", {}))
        jobs = [j for j in jobs if args.only in j[0]]
        failures = same = 0
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            for (name, *_), (verdict, wrong) in zip(jobs, pool.map(lambda j: j[1](j[2], j[3], args.card), jobs)):
                failures += bool(wrong)
                same += verdict.startswith("same bits")
                print(f"{name:46s} {'WRONG: ' + wrong if wrong else verdict}", flush=True)
    print(f"\n{'ALL MATCH' if not failures else f'{failures} WRONG'}  ({same} of {len(jobs)} runs covered and equal to the CPU)")
    return 1 if failures or not same else 0


if __name__ == "__main__":
    sys.exit(main())
