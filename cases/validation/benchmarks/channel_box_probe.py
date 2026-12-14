"""Short channel response test. Tile the t=300 state and perturb only the new wavelengths."""
from pathlib import Path
import numpy as np
import fenice
from fenice import study

CASE = "les_turbulent_channel"
EPS = 1.e-4


def prepare(root):
    source = root / "through300" / CASE / (CASE + "_restart.npz")
    with np.load(source) as restart:
        data = {k: restart[k] for k in restart.files if not k.startswith("collection")}
    if data["t"] != 300:
        raise ValueError("Expected t=300")
    nz, ny, nx = map(int, (data["nz"], data["ny"], data["nx"]))
    state = np.tile(data["U"].reshape(nz, ny, nx, 5), (2, 1, 2, 1))
    # Cross-stream modes are divergence-free and zero at both walls.
    envelope = np.sin(np.pi * (np.arange(ny) + 0.5) / ny)[None, :, None]
    for slot, n, axis in [(1, nz, 0), (4, nx, 2)]:
        shape = [1, 1, 1]
        shape[axis] = 2 * n
        dv = EPS * envelope * np.sin(np.pi * (np.arange(2*n) + 0.5) / n).reshape(shape)
        state[..., 3] += dv * (state[..., slot] + 0.5 * state[..., 0] * dv)
        state[..., slot] += state[..., 0] * dv
    for key in ["nx", "nz", "Lx", "Lz"]:
        data[key] *= 2
    data.update(U=state.reshape(-1, 5), step=np.int64(0))
    folder = root / "box_probe" / CASE
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (CASE + "_restart.npz")
    if target.exists():
        raise FileExistsError(target)
    with target.open("xb") as file:
        np.savez(file, **data)
    return [f"{k}={data[k]}" for k in ("nx", "nz", "Lx", "Lz")]


if __name__ == "__main__":
    root = study.study_dir("les_channel")
    settings = prepare(root)
    fenice.run("LES Turbulent Channel", *settings, "resume=true", "t_end=304", "monitor_interval=20",
               "save_interval=100", out_root=root / "box_probe", threads=8, capture=False)
