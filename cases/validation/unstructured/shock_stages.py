"""Record and verify the shock-face fluxes around cell 6122 on the fine nozzle.

Run cd_nozzle_fluctuations.py with the normal executable first. Configure a
separate release build with -DFV_TRACE_CELL=6122, point FENICE_EXE to it and
run this script with --record. Omit --record to reanalyse the existing trace.
Each row reports one face per residual call. Fluxes are outward per unit area,
and the five components of each vector follow the solver's storage order.
"""
import shutil

import numpy as np
from fenice import run, study
from cd_nozzle_fluctuations import STUDY as FLUCT
from cd_nozzle_convergence import STUDY as MESH_STUDY
from shock_isolation import STUDY


def record():
    source = study.study_dir(FLUCT) / "fine"
    control = study.study_dir(FLUCT) / "fine_control"
    dest = study.study_dir(STUDY) / "stages"
    (dest / "converging-diverging_nozzle").mkdir(parents=True, exist_ok=True)
    ckpt = "converging-diverging_nozzle/converging-diverging_nozzle_restart.npz"
    mesh = study.study_dir(MESH_STUDY) / "mesh_0.5625.msh"
    shutil.copyfile(source / ckpt, dest / ckpt)
    run("cd_nozzle", "reconstruction=muscl", "time_scheme=ssprk2", "resume=true",
        f"mesh_file={mesh.resolve().as_posix()}", "write_interval_time=0.01", "t_end=115",
        threads=1, out_root=dest, dump=dest / "final.npz")
    with np.load(dest / "final.npz") as a, np.load(control / "final.npz") as b:
        assert a["U"].tobytes() == b["U"].tobytes()
    print("Final state matches the uninstrumented run")


def analyze():
    root = study.study_dir(STUDY) / "stages"
    raw = np.loadtxt(root / "converging-diverging_nozzle/stages.csv", skiprows=1, delimiter=",")
    nf = len(np.unique(raw[:, 4]))
    rows = raw.reshape(-1, 2, nf, raw.shape[-1])
    assert np.all(rows[:, :, :, 1] == np.array([1, 2])[None, :, None])
    assert np.all(rows[:, :, :, 4] == rows[0, 0, :, 4])
    dt = (rows[:, 1, 0, 2]-rows[:, 0, 0, 2])[:, None]
    assert np.all(dt > 0)
    state = rows[:, :, 0, 22:27]
    flux = rows[:, :, :, 27:32]
    rhs = rows[:, :, 0, 32:]
    area = rows[:, :, :, 6:7]
    volume = rows[:, :, 0, 7:8]
    balances = -(flux*area).sum(axis=2)/volume
    updates = state[:, 0] + .5*dt*(rhs[:, 0]+rhs[:, 1])
    np.testing.assert_allclose(balances, rhs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(state[:, 0]+dt*rhs[:, 0], state[:, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(updates[:-1], state[1:, 0], atol=1e-12, rtol=0)
    with np.load(root / "final.npz") as final:
        np.testing.assert_allclose(updates[-1, :4], final["U"][int(raw[0, 3])], atol=1e-12, rtol=0)
    print(len(rows), "steps, max balance error", abs(balances-rhs).max())
    jump = abs(raw[:, 10]-raw[:, 11])/np.minimum(raw[:, 10], raw[:, 11])
    for other in np.unique(raw[:, 5]):
        pick = raw[:, 5] == other
        s = jump[pick]
        print(int(other), "sensor range", s.min(), s.max(), "full HLL fraction", np.mean(s >= .2))
    face = rows[:, :, rows[0, 0, :, 5] == 5970, :].squeeze(axis=2)
    flat = face.reshape(-1, face.shape[-1])
    print("Pressure limiter zero, one, stage change", np.mean(flat[:, 15] == 0),
          np.mean(flat[:, 15] == 1), np.mean((face[:, 0, 15] == 0) != (face[:, 1, 15] == 0)))
    print("Pair correlation", np.corrcoef(flat[:, 8:10].T)[0, 1])
    plt = study.use_style()
    fig, axes = plt.subplots(3, 1, figsize=(study.FULL, 4.9), sharex=True)
    for k, colour in enumerate(("#166998", "#b34919")):
        r = face[:, k, :]
        mask = r[:, 2] >= 114
        for ax, col, label in zip(axes, (8, 15, 27), (r"$p$", r"$\phi_p$", r"$F_\rho$")):
            ax.plot(r[mask, 2], r[mask, col], color=colour, lw=1.1,
                    ls="--" if k else "-", label=f"Stage {k+1}")
            ax.set_ylabel(label)
    axes[0].set_title("Downstream cell and shared shock face")
    axes[-1].set(xlabel=r"$t$", xlim=(114, 115))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    study.save(fig, STUDY, "stages.png")
    return face


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="run the instrumented build")
    if parser.parse_args().record:
        record()
    analyze()

