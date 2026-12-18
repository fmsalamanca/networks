"""Parse a snapshot file once; save block-summed positions of chain-end crosslinkers."""
import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

# rbo.py only needs COMMON_RELAXATION_B from the GPU module: stub it so numba is not required.
_stub = types.ModuleType("network_relaxation_gpu")
_stub.COMMON_RELAXATION_B = 2.636          # keep equal to network_relaxation_gpu.py
sys.modules.setdefault("network_relaxation_gpu", _stub)
import rbo  # noqa: E402


def endpoint_table(bonds, chain_length):
    """Same logic as rbo.compute_chain_r_squared: crosslinker IDs (1-based) at both chain ends."""
    ordered = np.sort(bonds, axis=1)
    mono, xl = ordered[:, 0], ordered[:, 1]
    n_chain_mono = int(xl.min()) - 1
    if n_chain_mono % chain_length:
        raise ValueError("Chain-monomer range not divisible by chain length.")
    chain_count = n_chain_mono // chain_length
    if chain_count == 0 or mono.max() > n_chain_mono:
        raise ValueError("Bond IDs do not separate chain monomers and crosslinkers.")
    chain_id, offset = np.divmod(mono - 1, chain_length)
    if np.any((offset != 0) & (offset != chain_length - 1)):
        raise ValueError("A bonded monomer is not at a chain endpoint.")
    slot = (offset != 0).astype(np.int64)
    key = chain_id * 2 + slot
    if len(np.unique(key)) != len(key):
        raise ValueError("A chain has multiple bonds at one endpoint.")
    ends = np.full((chain_count, 2), -1, dtype=np.int64)
    ends[chain_id, slot] = xl
    return ends, chain_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--chain-length", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True, help="blocks .npz to write")
    ap.add_argument("--frames", type=int, default=3000, help="expected frame count (sets block size)")
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--tag", default="", help="label stored in the file, e.g. f3/N64/run00001")
    ap.add_argument("--avpos", type=Path, help="optional avpos.dat to cross-check the means")
    args = ap.parse_args()
    t0 = time.time()

    metadata, bonds, monomer_count, n_sections = rbo.read_bfm_topology(args.snapshot)
    bonds = bonds[: len(bonds) // n_sections]
    ends, chain_count = endpoint_table(bonds, args.chain_length)
    xl_ids = np.unique(ends[ends >= 0])                 # 1-based monomer IDs to keep
    xl_index = xl_ids - 1
    functionality = rbo.infer_functionality(chain_count, monomer_count, args.chain_length)
    block_size = max(args.frames // args.blocks, 1)
    print(f"{len(xl_ids):,} end crosslinkers, f={functionality}, block size {block_size} frames",
          flush=True)

    blocks_sum, blocks_cnt = [], []
    state = {"cur": None, "cnt": 0}

    def flush():
        blocks_sum.append(state["cur"])
        blocks_cnt.append(state["cnt"])
        state["cur"], state["cnt"] = None, 0

    def callback(mcs, coords):
        if state["cur"] is None:
            state["cur"] = np.zeros((len(xl_index), 3))
        state["cur"] += coords[xl_index] - coords.mean(axis=0)   # per-frame COM centering as in rbo.py
        state["cnt"] += 1
        if state["cnt"] == block_size:
            flush()

    (_, _, _, full_mean, _, _, n_frames, _) = rbo.read_bfm_file(args.snapshot, callback)

    if state["cnt"]:                                   # leftover partial block
        if state["cnt"] < block_size // 2 and blocks_sum:
            blocks_sum[-1] += state["cur"]
            blocks_cnt[-1] += state["cnt"]
        else:
            flush()
    sums = np.array(blocks_sum)
    counts = np.array(blocks_cnt, dtype=np.int64)
    if counts.sum() != n_frames:
        raise RuntimeError("Block counts do not add up to the frame count.")
    if n_frames != args.frames:
        print(f"NOTE: file has {n_frames} frames (expected {args.frames}).", flush=True)

    # consistency checks
    mean_blocks = sums.sum(axis=0) / counts.sum()
    print("max |block mean - rbo.py full mean| =", np.abs(mean_blocks - full_mean[xl_index]).max())
    if args.avpos:
        ref = rbo.load_avpos_data(args.avpos, monomer_count)[:, 1:4][xl_index]
        print("max |block mean - avpos.dat|      =", np.abs(mean_blocks - ref).max())

    axes = ("x", "y", "z")
    box = np.array([float(metadata[f"box_{a}"]) for a in axes])
    periodic = np.array([int(metadata[f"periodic_{a}"]) for a in axes], dtype=bool)
    ends_idx = np.where(ends >= 0, np.searchsorted(xl_ids, ends), -1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".tmp.npz")
    np.savez_compressed(
        tmp, block_sums=sums, block_counts=counts, ends_idx=ends_idx, box=box,
        periodic=periodic, chain_length=args.chain_length, functionality=functionality,
        chain_count=chain_count, monomer_count=monomer_count, tag=args.tag,
    )
    os.replace(tmp, args.output)                      # never leave a half-written file
    print(f"saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) "
          f"in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()