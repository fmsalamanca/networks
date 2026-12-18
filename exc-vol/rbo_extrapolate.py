import argparse
from pathlib import Path
import numpy as np
import rbo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)   # the file with all frames
    ap.add_argument("--chain-length", type=int, required=True)
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--windows", type=int, default=5)         # F, F/2, F/4, ...
    args = ap.parse_args()

    checkpoints = sorted({args.frames // 2**k for k in range(args.windows)})
    state = {"n": 0, "sum": None, "means": {}}

    def callback(mcs, coords):
        c = coords.astype(np.float64)
        c -= c.mean(axis=0)                       # per-frame COM centering, as in rbo.py
        if state["sum"] is None:
            state["sum"] = np.zeros_like(c)
        state["sum"] += c
        state["n"] += 1
        if state["n"] in checkpoints:
            state["means"][state["n"]] = state["sum"] / state["n"]

    (_, metadata, bonds, full_mean, _, monomer_count,
     frame_number, n_sections) = rbo.read_bfm_file(args.snapshot, callback)

    if frame_number != args.frames:
        print(f"WARNING: file has {frame_number} frames, not {args.frames}")
    last = max(state["means"])
    print("max |mean(last window) - mean(full)| =",
          np.abs(state["means"][last] - full_mean).max())

    bps = len(bonds) // n_sections
    rows = []
    for z in checkpoints:
        if z not in state["means"]:
            continue
        _, _, r2, c2, nchain, _ = rbo.compute_chain_r_squared(
            state["means"][z], bonds[:bps], metadata, args.chain_length)
        f = rbo.infer_functionality(nchain, monomer_count, args.chain_length)
        res = rbo.compute_gamma(r2, c2, nchain, f, args.chain_length)
        rows.append((z, res["gamma_e2e_over_ideal"], res["gamma_bb_e2e_over_ideal"],
                     res["gamma_over_ideal"], res["gamma_bb_over_ideal"]))

    rows = np.array(rows)
    names = ["e2e Gauss", "e2e BB", "contour Gauss", "contour BB (RBO)"]
    print(f"\n{'frames':>7} " + " ".join(f"{n:>17}" for n in names))
    for r in rows:
        print(f"{int(r[0]):7d} " + " ".join(f"{v:17.4f}" for v in r[1:]))
    print(f"{'1/z->0':>7} ", end="")
    for j in range(1, 5):
        slope, intercept = np.polyfit(1.0 / rows[:, 0], rows[:, j], 1)
        print(f"{intercept:17.4f}", end=" ")
    print("\n(linear fit in 1/frames)")


if __name__ == "__main__":
    main()