"""Windowed gamma, 1/z extrapolation and block-cross-product (unbiased) estimate."""
import argparse
import csv
import glob
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

_stub = types.ModuleType("network_relaxation_gpu")
_stub.COMMON_RELAXATION_B = 2.636
sys.modules.setdefault("network_relaxation_gpu", _stub)
import rbo  # noqa: E402

FRACS = (1.0, 0.75, 0.5, 0.25)


def end_to_end(pos, ends, box, periodic):
    d = pos[ends[:, 1]] - pos[ends[:, 0]]
    for ax in range(3):
        if periodic[ax]:
            d[:, ax] -= box[ax] * np.round(d[:, ax] / box[ax])
    return d


class Ref:
    def __init__(self, f, N, nchain):
        self.r_f2 = (N + 1) * rbo.get_correction_denominator(f, N)
        self.r_max = rbo.relaxation.COMMON_RELAXATION_B * (N + 1)
        self.ideal = (f - 2) / f
        self.nchain = nchain

    def gauss(self, r2):
        return r2.sum() / self.r_f2 / self.nchain / self.ideal

    def bb(self, r2):
        x = np.sqrt(r2) / self.r_max
        integral = rbo.bb_langevin_integral(x).sum()
        return (2.0 / rbo.BB_SLOPE) * self.r_max**2 * integral / self.r_f2 / self.nchain / self.ideal


def analyze(path, gap):
    z = np.load(path)
    sums, counts = z["block_sums"], z["block_counts"]
    ends, box, periodic = z["ends_idx"], z["box"], z["periodic"].astype(bool)
    N, f, nchain = int(z["chain_length"]), int(z["functionality"]), int(z["chain_count"])
    e = ends[np.all(ends >= 0, axis=1)]
    ref = Ref(f, N, nchain)
    B = len(counts)
    if B < 4:
        raise ValueError(f"{path}: need at least 4 blocks.")

    windows = {}
    for frac in FRACS:
        k = max(int(round(B * frac)), 1)
        pos = sums[:k].sum(axis=0) / counts[:k].sum()
        r2 = (end_to_end(pos, e, box, periodic) ** 2).sum(axis=1)
        windows[k] = (int(counts[:k].sum()), ref.gauss(r2), ref.bb(r2))
    w = np.array(sorted(windows.values()))
    ext_g = np.polyfit(1 / w[:, 0], w[:, 1], 1)[1]
    ext_b = np.polyfit(1 / w[:, 0], w[:, 2], 1)[1]
    full = w[-1]

    Rb = np.stack([end_to_end(sums[b] / counts[b], e, box, periodic) for b in range(B)])
    acc, n = np.zeros(len(e)), 0
    for i in range(B):
        for j in range(i + gap + 1, B):
            acc += np.einsum("ci,ci->c", Rb[i], Rb[j])
            n += 1
    if n == 0:
        raise ValueError("gap too large for the number of blocks.")
    r2_unb = acc / n
    unb_g = ref.gauss(r2_unb)                    # unclipped: unbiased on average
    unb_b = ref.bb(np.clip(r2_unb, 0, None))     # clipped: approximate

    return dict(tag=str(z["tag"]), f=f, N=N, frames=int(counts.sum()),
                full_gauss=full[1], full_bb=full[2],
                extrap_gauss=ext_g, extrap_bb=ext_b, unb_gauss=unb_g, unb_bb=unb_b,
                windows=w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help='glob, e.g. "rbo_blocks/**/blocks.npz"')
    ap.add_argument("--out", type=Path, default=Path("rbo_blocks_summary.csv"))
    ap.add_argument("--gap", type=int, default=1, help="skip block pairs closer than gap+1")
    args = ap.parse_args()

    files = sorted(glob.glob(args.inputs, recursive=True))
    if not files:
        sys.exit("no input files")
    results = []
    for p in files:
        r = analyze(p, args.gap)
        results.append(r)
        print(f"\n{r['tag'] or p}  f={r['f']} N={r['N']}")
        print("  frames   e2e Gauss     e2e BB")
        for fr, g, b in r["windows"]:
            print(f"  {int(fr):6d}  {g:10.4f}  {b:10.4f}")
        print(f"  1/z -> 0 {r['extrap_gauss']:10.4f}  {r['extrap_bb']:10.4f}")
        print(f"  unbiased {r['unb_gauss']:10.4f}  {r['unb_bb']:10.4f}   (block cross products)")

    keys = ["tag", "f", "N", "frames", "full_gauss", "full_bb",
            "extrap_gauss", "extrap_bb", "unb_gauss", "unb_bb"]
    with args.out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(results)

    groups = defaultdict(list)
    for r in results:
        groups[(r["f"], r["N"])].append(r)
    print("\nMean over runs (G/G_id):   full BB | 1/z BB | unbiased BB")
    for (f, N), rs in sorted(groups.items()):
        m = lambda k: np.mean([x[k] for x in rs])
        print(f"f={f} N={N:3d} runs={len(rs)}   {m('full_bb'):.4f} | {m('extrap_bb'):.4f} | {m('unb_bb'):.4f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()