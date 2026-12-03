# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Eight ranks: FusedGatherAttention against SDPA over the all-gathered K/V.

One row per (grid, sequence, heads, padding). Each row runs back-to-back calls with fresh inputs, given
as strided [H, SL, D] views of [1, SL, H, D] tensors. Odd calls write K into `next_k()` and take
a token-major output. Each output is then checked against SDPA, and the call is timed.

    python op_tests/multigpu_tests/test_fused_gather_attention.py [--seq 75600] [--node-size 8 4 2]
"""

import argparse
import os
from multiprocessing import get_context

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.fused_gather_attention import FusedGatherAttention

HEAD_DIM = 128


def _inputs(gen, seq_local, heads, garbage_from=None):
    q, k, v = (
        torch.randn(
            1,
            seq_local,
            heads,
            HEAD_DIM,
            generator=gen,
            device="cuda",
            dtype=torch.bfloat16,
        )
        for _ in range(3)
    )
    if garbage_from is not None:
        # Any padding that reaches the output shows.
        k[:, garbage_from:] *= 30
        v[:, garbage_from:] += 100
    return q, k, v


def _reference(q, k, v, world, valid):
    gathered = [
        torch.empty((world,) + tuple(t.shape), dtype=t.dtype, device="cuda")
        for t in (k, v)
    ]
    dist.all_gather_into_tensor(gathered[0], k.contiguous())
    dist.all_gather_into_tensor(gathered[1], v.contiguous())
    k_all, v_all = (
        t.transpose(0, 1).reshape(1, -1, *k.shape[2:])[:, :valid] for t in gathered
    )
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_all.transpose(1, 2), v_all.transpose(1, 2)
    )
    return out[0]


def _ms_per_call(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = torch.tensor([start.elapsed_time(end) / iters], device="cuda")
    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
    return ms.item()


def _expect_value_error(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"expected ValueError: {text}")


def worker(rank, world, case, calls, iters, results):
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank)
    )
    try:
        seq, heads, node_size, pad = case
        seq_local = seq // world
        valid = seq - pad if pad else None
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, num_queues=4), "queues"
        )
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, node_size=world - 1),
            "do not split",
        )
        _expect_value_error(
            lambda: FusedGatherAttention(heads, seq_local, node_size=1), "at least 2"
        )
        op = FusedGatherAttention(heads, seq_local, node_size=node_size)
        if valid is not None:
            _expect_value_error(
                lambda: op(*([torch.empty(0)] * 4), valid_kv_len=seq - seq_local),
                "padding",
            )
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        last = rank == world - 1
        sets = [
            _inputs(
                gen,
                seq_local,
                heads,
                valid - seq if valid is not None and last else None,
            )
            for _ in range(calls)
        ]
        outs = [
            torch.empty(heads, seq_local, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
            for _ in range(calls)
        ]

        def call(i, q, k, v, out):
            qh, kh, vh = (t[0].transpose(0, 1) for t in (q, k, v))
            if i % 2 == 0:
                return op(qh, kh, vh, out, valid_kv_len=valid)
            op.next_k()[:, :seq_local].copy_(kh)
            op(
                qh,
                None,
                vh,
                out.view(seq_local, heads, HEAD_DIM),
                valid_kv_len=valid,
                token_major=True,
            )
            return out.view(seq_local, heads, HEAD_DIM).transpose(0, 1)

        torch.cuda.synchronize()
        dist.barrier()
        outs = [call(i, *qkv, out) for i, (qkv, out) in enumerate(zip(sets, outs))]
        torch.cuda.synchronize()
        assert not op.timed_out(), "an arrival wait timed out"

        cos_min, diff_max = 1.0, 0.0
        for (q, k, v), out in zip(sets, outs):
            ref = _reference(q, k, v, world, valid)
            cos_min = min(
                cos_min,
                F.cosine_similarity(
                    out.float().flatten(), ref.float().flatten(), dim=0
                ).item(),
            )
            diff_max = max(diff_max, (out.float() - ref.float()).abs().max().item())
        stats = torch.tensor([cos_min, -diff_max], device="cuda")
        dist.all_reduce(stats, op=dist.ReduceOp.MIN)
        cos_min, diff_max = stats[0].item(), -stats[1].item()
        assert cos_min > 0.9999 and diff_max < 0.02, (cos_min, diff_max)

        q, k, v = (t[0].transpose(0, 1) for t in sets[0])
        ms = _ms_per_call(lambda: op(q, k, v, outs[0], valid_kv_len=valid), iters)
        assert not op.timed_out(), "an arrival wait timed out during timing"
        op.close()
        if rank == 0:
            results.put(
                {
                    "nodes": world // node_size,
                    "node_size": node_size,
                    "seq": seq,
                    "heads": heads,
                    "valid": valid or seq,
                    "cos_min": cos_min,
                    "max_diff": diff_max,
                    "ms": ms,
                }
            )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument("--seq", type=int, default=16384, help="tokens over all ranks")
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument(
        "--odd-heads",
        type=int,
        default=10,
        help="heads for the extra row with a head count that 8 queues do not divide (0: none)",
    )
    parser.add_argument(
        "--node-size",
        type=int,
        nargs="+",
        default=[8, 4, 2],
        help="ranks per node of the 2D grid",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=100,
        help="padding tokens for the extra padded row (0: none)",
    )
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    arch = get_gfx_runtime()
    if arch != "gfx950":
        print(
            f"SKIP FUSED_GATHER_ATTENTION: unsupported architecture {arch}", flush=True
        )
        return
    world = int(os.environ.get("WORLD", "8"))
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    os.environ.setdefault("HSA_ENABLE_IPC_MODE_LEGACY", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    cases = [(args.seq, args.heads, n, 0) for n in args.node_size]
    if args.pad:
        cases.append((args.seq, args.heads, args.node_size[-1], args.pad))
    if args.odd_heads:
        cases.append(
            (args.seq, args.odd_heads, args.node_size[1 % len(args.node_size)], 0)
        )
    results = get_context("spawn").SimpleQueue()
    rows = []
    for index, case in enumerate(cases):
        os.environ["MASTER_PORT"] = str(29761 + index)
        mp.spawn(
            worker,
            args=(world, case, args.calls, args.iters, results),
            nprocs=world,
            join=True,
        )
        rows.append(results.get())
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print("FUSED_GATHER_ATTENTION OK", flush=True)


if __name__ == "__main__":
    main()
