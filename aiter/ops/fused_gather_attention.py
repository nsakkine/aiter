# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sequence-parallel attention with the K/V all-gather fused into MHA v4, on a 2D grid of nodes
(Attention2D).

The ranks of the group form an M x node_size grid. A node is a K/V group: `node_size`
consecutive ranks on one host (default: the ranks of each host) that all-gather K/V. A Q group
is the M ranks with the same index in each node, which exchange Q chunks and partial outputs.
Each rank thus attends M Q chunks to node_size K/V chunks, 1/(M * node_size) of the scores, and
sends (node_size - 1) K/V chunks and 2 (M - 1) Q-sized chunks, so communication shrinks with
the square root of the ranks on a square grid. Within a node, each call writes the local K/V chunk into slot 0 of an SDMA receive
buffer and puts it to every node peer. It attends to the own chunk with the stock MHA v4 kernel
and to the remote chunks with its ARRIVAL_WAIT build, whose workgroups wait for their head's
chunks to land, and merges the partial results by LSE.

With M > 1 nodes, each rank also sends its Q chunk to the other ranks of its Q group, attends
the visiting Q chunks to its own node's K/V and sends each partial O and LSE back, so K/V never
leaves a node. The Q group's puts are SDMA when the group is on one host and RDMA (MORI GDA)
when it spans hosts. The visiting Q's launch waits per head for its Q, and
the final merge waits for the returning partials.

Calls alternate between two K/V receive buffers, which makes a barrier unnecessary: a peer puts
into this rank's buffer b again only at call n+2, after its call n+1 attention, which needed
this rank's call n+1 put, which starts after this rank's call n attention has read buffer b.
The Q group's buffers need one copy: a peer's call n+1 Q lands after its call n merge, which
needed this rank's call n partial, sent after the visiting Q was read; its call n+1 partial
lands after its visiting launches, which needed this rank's call n+1 Q, sent after this rank's
call n merge.
"""

import csv
import ctypes
import math
import os
import socket
import struct

import torch
import torch.distributed as dist

from aiter.jit.core import AITER_ROOT_DIR
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.arrival_comm import RdmaExchange, SdmaExchange, SdmaGather
from aiter.ops.triton.attention.utils import copy_heads, lse_merge

__all__ = ["FusedGatherAttention"]

# Kernarg of the dense MHA v4 rows (16-byte slots, as aiter's populate_dense_kernarg and
# set_lse_kernarg fill them), then the four slots of the ARRIVAL_WAIT builds.
_FIELDS = (
    "ptr_o",
    "ptr_q",
    "ptr_k",
    "ptr_v",
    "ptr_lse",
    "scalar",
    "s_seq_len",
    "s_Seqs",
    "s_Ts",
    "s_Hs",
    "s_Bs",
    "s_gqa",
    "s_k_Seqs",
    "s_k_Hs",
    "s_k_Bs",
    "s_opt",
    "s_lse",
    "s_kv_seq_len",
    "s_qk_head_dim",
    "s_v_head_dim",
    "s_q_head_num",
    "s_v_Seqs",
    "s_v_Hs",
    "s_v_Bs",
    "s_o_Seqs",
    "s_o_Hs",
    "s_o_Bs",
    "ptr_qseq",
    "ptr_kseq",
    "s_lse_Hs",
    "ptr_qseq_padding",
    "ptr_kseq_padding",
    "ptr_q_descale",
    "ptr_k_descale",
    "ptr_v_descale",
    "s_descale_q_Bs",
    "s_descale_q_Hs",
    "s_descale_k_Bs",
    "s_descale_k_Hs",
    "s_descale_v_Bs",
    "s_descale_v_Hs",
    "ptr_wait_addrs",
    "s_wait_base",
    "s_wait_peers",
    "ptr_wait_err",
)
_OFF = {name: 16 * i for i, name in enumerate(_FIELDS)}
_DENSE_KERNARG = 656
_ARRIVAL_KERNARG = 720
# The hd128 MHA v4 rows run 8 waves per workgroup.
_WORKGROUP = 512
_FORMATS = {torch.bfloat16: "2"}

_HIP = None


def _hip():
    """The HIP runtime that torch uses (ctypes): module load and launch."""
    global _HIP
    if _HIP is None:
        torch.cuda.init()
        with open("/proc/self/maps") as maps:
            path = next(line.split()[-1] for line in maps if "libamdhip64" in line)
        lib = ctypes.CDLL(path)
        lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        lib.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _HIP = lib
    return _HIP


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with hipError {rc}")


def _manifest(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _code_objects(dtype, head_dim):
    """((path, symbol, ts_qo) of the dense MHA v4 row, (path, symbol, ts_qo) of its
    ARRIVAL_WAIT build, arrival queues) for this GPU."""
    gfx = get_gfx_runtime()
    asm = os.path.join(
        os.environ.get("AITER_ASM_DIR", os.path.join(AITER_ROOT_DIR, "hsa")), gfx
    )
    fmt = _FORMATS.get(dtype)
    want = {
        "q_format": fmt,
        "k_format": fmt,
        "v_format": fmt,
        "o_format": fmt,
        "hdim_q": str(head_dim),
        "hdim_v": str(head_dim),
    }
    try:
        rows = _manifest(
            os.path.join(asm, "fmha_v4_fwd_arrival", "fmha_v4_fwd_arrival.csv")
        )
    except FileNotFoundError as error:
        raise ValueError(f"no ARRIVAL_WAIT MHA v4 build for {gfx}") from error
    arrival = next((r for r in rows if all(r[k] == v for k, v in want.items())), None)
    if arrival is None:
        raise ValueError(
            f"no ARRIVAL_WAIT MHA v4 row for {dtype} hd{head_dim} on {gfx}"
        )
    geometry = {k: arrival[k] for k in ("ts_qo", "ts_kv")}
    dense = {
        "mode": "0",
        "v_pack": "0",
        "q_scale_mode": "0",
        "k_scale_mode": "0",
        "v_scale_mode": "0",
        "o_scale_mode": "0",
        **want,
        **geometry,
    }
    base = next(
        (
            r
            for r in _manifest(os.path.join(asm, "fmha_v4_fwd", "fmha_v4_fwd.csv"))
            if all(r[k] == v for k, v in dense.items())
        ),
        None,
    )
    if base is None:
        raise ValueError(
            f"no dense MHA v4 row pairs with {arrival['co_name']} on {gfx}"
        )
    return (
        (
            os.path.join(asm, "fmha_v4_fwd", base["co_name"]),
            base["knl_name"],
            int(base["ts_qo"]),
        ),
        (
            os.path.join(asm, "fmha_v4_fwd_arrival", arrival["co_name"]),
            arrival["knl_name"],
            int(arrival["ts_qo"]),
        ),
        int(arrival["arrival_nq"]),
    )


def _bstride(t, dim):
    return t.stride(dim) * t.element_size()


def _bshd(t):
    """[H, S, D] (any strides) -> the [1, S, H, D] view that the kernels address."""
    return t.permute(1, 0, 2).unsqueeze(0)


def _parts(o):
    """[K, H, S, D] partials -> the [K, S, H, D] view that lse_merge takes."""
    return o.permute(0, 2, 1, 3)


class _AsmFmha:
    """Direct launcher for a dense hd128 MHA v4 row, from strided BSHD views, so that a slot
    range of a receive buffer needs no copy. `arrival` selects the ARRIVAL_WAIT kernarg.
    """

    def __init__(self, path, symbol, tile_q, arrival=False):
        hip = _hip()
        self.module = ctypes.c_void_p()
        _check(
            hip.hipModuleLoad(ctypes.byref(self.module), path.encode()),
            f"hipModuleLoad({path})",
        )
        self.fn = ctypes.c_void_p()
        _check(
            hip.hipModuleGetFunction(
                ctypes.byref(self.fn), self.module, symbol.encode()
            ),
            f"hipModuleGetFunction({symbol})",
        )
        self.tile_q, self.arrival = tile_q, arrival
        self.size = _ARRIVAL_KERNARG if arrival else _DENSE_KERNARG
        self._size_c = ctypes.c_size_t(self.size)

    def __call__(
        self,
        q,
        k,
        v,
        out,
        lse,
        softmax_scale=None,
        wait_addrs=None,
        wait_base=0,
        wait_peers=0,
        wait_err=None,
    ):
        """q, k, v, out: [1, S, H, D] views with unit last stride; lse: contiguous FP32
        [1, H, Sq], or None."""
        _, sq, h, d = q.shape
        buf = bytearray(self.size)

        def put(name, fmt, val):
            struct.pack_into(fmt, buf, _OFF[name], val)

        for name, t in (("ptr_o", out), ("ptr_q", q), ("ptr_k", k), ("ptr_v", v)):
            put(name, "<Q", t.data_ptr())
        put(
            "scalar",
            "<f",
            softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(d),
        )
        put("s_seq_len", "<I", sq)
        put("s_Seqs", "<I", _bstride(q, 1))
        put("s_Ts", "<I", self.tile_q * _bstride(q, 1))
        put("s_Hs", "<I", _bstride(q, 2))
        put("s_Bs", "<I", _bstride(q, 0))
        put("s_gqa", "<I", 1)
        put("s_k_Seqs", "<I", _bstride(k, 1))
        put("s_k_Hs", "<I", _bstride(k, 2))
        put("s_k_Bs", "<I", _bstride(k, 0))
        put("s_opt", "<I", 5)
        put("s_kv_seq_len", "<I", k.shape[1])
        put("s_qk_head_dim", "<I", d)
        put("s_v_head_dim", "<I", d)
        put("s_q_head_num", "<I", h)
        put("s_v_Seqs", "<I", _bstride(v, 1))
        put("s_v_Hs", "<I", _bstride(v, 2))
        put("s_v_Bs", "<I", _bstride(v, 0))
        put("s_o_Seqs", "<I", _bstride(out, 1))
        put("s_o_Hs", "<I", _bstride(out, 2))
        put("s_o_Bs", "<I", _bstride(out, 0))
        if lse is not None:
            put("ptr_lse", "<Q", lse.data_ptr())
            put("s_lse", "<I", 1)
            put("s_lse_Hs", "<I", _bstride(lse, 1))
        if self.arrival:
            put("ptr_wait_addrs", "<Q", wait_addrs.data_ptr())
            put("s_wait_base", "<I", wait_base & 0xFFFFFFFF)
            put("s_wait_peers", "<I", wait_peers)
            put("ptr_wait_err", "<Q", wait_err.data_ptr())
        raw = (ctypes.c_char * self.size).from_buffer(buf)
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(raw), 2, ctypes.addressof(self._size_c), 3
        )
        stream = torch.cuda.current_stream().cuda_stream
        _check(
            _hip().hipModuleLaunchKernel(
                self.fn,
                (sq + self.tile_q - 1) // self.tile_q,
                h,
                1,
                _WORKGROUP,
                1,
                1,
                0,
                stream,
                None,
                extra,
            ),
            "hipModuleLaunchKernel",
        )


def _grid_groups(group, node_size):
    """(node group, Q group, node index, index in node) of `group` split into nodes of
    `node_size` consecutive ranks; each rank creates only the two groups it is in."""
    ranks = (
        dist.get_process_group_ranks(group)
        if group is not None
        else list(range(dist.get_world_size()))
    )
    me = dist.get_rank(group)
    node, local = divmod(me, node_size)
    node_g = dist.new_group(
        ranks[node * node_size : (node + 1) * node_size], use_local_synchronization=True
    )
    q_g = dist.new_group(ranks[local::node_size], use_local_synchronization=True)
    return node_g, q_g, node, local


def _hosts(group):
    hosts = [None] * dist.get_world_size(group)
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return hosts


def _ranks_per_host(group):
    """The number of ranks of `group` on each host; they must be equal, consecutive blocks."""
    hosts = _hosts(group)
    size = hosts.count(hosts[0])
    if (
        any(hosts[i] != hosts[i - i % size] for i in range(len(hosts)))
        or len(hosts) % size
    ):
        raise ValueError(
            "the group's ranks do not form equal consecutive blocks per host; pass node_size"
        )
    return size


class FusedGatherAttention:
    """
    Sequence-parallel attention over the ranks of `group`, with the K/V all-gather fused into
    MHA v4. Each rank holds one chunk of `local_seq` tokens of Q, K and V; a call attends its
    Q chunk to the K/V chunks of all ranks. Construction and calls are collective.

    heads, local_seq, head_dim: the per-rank chunk [heads, local_seq, head_dim].
    group: the process group (default: the world).
    num_queues: puts in flight per peer. The ARRIVAL_WAIT build fixes it (8 on gfx950).
    node_size: the K/V group size: ranks per node of the grid, consecutive in the group and on
        one host, at least 2 (default: the group's ranks per host). A smaller node emulates
        more hosts.
    cross_transport: "sdma" or "rdma" for the Q group's puts between nodes. Default:
        AITER_FUSED_GATHER_CROSS, else SDMA when the Q group shares a host and RDMA otherwise.

    Limits: gfx950, bf16, head_dim 128, no causal mask. The SDMA puts need MORI_ENABLE_SDMA=1
    and HSA_ENABLE_IPC_MODE_LEGACY=1; RDMA needs RDMA NICs.
    """

    def __init__(
        self,
        heads,
        local_seq,
        group=None,
        head_dim=128,
        num_queues=8,
        node_size=None,
        cross_transport=None,
        dtype=torch.bfloat16,
    ):
        (base_co, base_sym, base_tile), (wait_co, wait_sym, wait_tile), nq = (
            _code_objects(dtype, head_dim)
        )
        if num_queues != nq:
            raise ValueError(
                f"the ARRIVAL_WAIT build waits on {nq} queues, not {num_queues}"
            )
        world = dist.get_world_size(group)
        node_size = node_size or _ranks_per_host(group)
        if node_size < 2:
            raise ValueError(
                f"node_size {node_size}: a node all-gathers K/V over SDMA and needs at least 2 ranks"
            )
        if world % node_size:
            raise ValueError(f"{world} ranks do not split into nodes of {node_size}")
        self.M = world // node_size
        self.world = world
        kv_group = group
        if self.M > 1:
            kv_group, q_group, self.node, local = _grid_groups(group, node_size)
            if len(set(_hosts(kv_group))) != 1:
                raise ValueError(f"a node of {node_size} ranks spans hosts")
            cross = cross_transport or os.environ.get("AITER_FUSED_GATHER_CROSS")
            if not cross:
                cross = "sdma" if len(set(_hosts(q_group))) == 1 else "rdma"
            if cross not in ("sdma", "rdma"):
                raise ValueError(f"cross_transport must be sdma or rdma, got {cross}")
            self.cross = cross
        # One group at a time: MORI's bootstrap roots, set up at the same time on one host, can
        # pick the same port.
        for b in range(self.M):
            if self.M == 1 or b == self.node:
                fr = self.fr = SdmaGather(
                    heads,
                    local_seq,
                    head_dim=head_dim,
                    num_queues=num_queues,
                    group=kv_group,
                    dtype=dtype,
                    buffers=2,
                )
            if self.M > 1:
                dist.barrier(group=group)
        self.base = _AsmFmha(base_co, base_sym, base_tile)
        self.waitk = _AsmFmha(wait_co, wait_sym, wait_tile, arrival=True)
        self.side = torch.cuda.Stream(priority=-1)
        if self.M == 1:
            self.o_part = torch.empty(
                2, heads, local_seq, head_dim, dtype=dtype, device=fr.dev
            )
            self.lse_part = torch.empty(
                2, heads, local_seq, dtype=torch.float32, device=fr.dev
            )
            self.o4 = [_bshd(self.o_part[j]) for j in range(2)]
            self.l3 = [self.lse_part[j].unsqueeze(0) for j in range(2)]
            return
        Exchange = SdmaExchange if self.cross == "sdma" else RdmaExchange
        for c in range(node_size):
            if c == local:
                self.ex = Exchange(
                    heads,
                    local_seq,
                    head_dim=head_dim,
                    num_queues=num_queues,
                    group=q_group,
                )
            dist.barrier(group=group)
        ex, n_rem = self.ex, self.M - 1
        self.o4 = [_bshd(ex.all_o[j]) for j in range(2)]
        self.l3 = [ex.all_lse[j].unsqueeze(0) for j in range(2)]
        # The visiting Q chunks, attended as one sequence, and its two partials.
        self.qr4 = _bshd(ex.q_recv)
        self.rq_o = torch.empty(
            2, heads, n_rem * local_seq, head_dim, dtype=dtype, device=fr.dev
        )
        self.rq_lse = torch.empty(
            2, heads, n_rem * local_seq, dtype=torch.float32, device=fr.dev
        )
        self.ro4 = [_bshd(self.rq_o[j]) for j in range(2)]
        self.rl3 = [self.rq_lse[j].unsqueeze(0) for j in range(2)]

    def next_k(self):
        """The contiguous [H, R*SL, D] K buffer that the next call uses. Its slot 0 (tokens
        [0, SL) of every head) takes the local K when the caller writes it in place."""
        return self.fr.k_recv

    def _segments(self, valid_kv_len):
        """(own chunk length, remote K/V views). Trailing padding lies in the group's last
        chunk, which is the own segment on the last rank and ends the remote segment on the
        rest of its node, so masking it is shortening that segment."""
        fr, SL = self.fr, self.fr.SL
        pad = 0 if valid_kv_len is None else self.world * SL - valid_kv_len
        if not 0 <= pad < SL:
            raise ValueError(
                f"padding {pad} must lie within the last rank's {SL} tokens"
            )
        if self.M > 1 and self.node != self.M - 1:
            pad = 0
        last = fr.rank == fr.R - 1
        own_end = SL - pad if last else SL
        rem_end = fr.S if last else fr.S - pad
        return own_end, (
            _bshd(fr.k_recv[:, SL:rem_end]),
            _bshd(fr.v_recv[:, SL:rem_end]),
        )

    def __call__(
        self, q, k, v, out, softmax_scale=None, valid_kv_len=None, token_major=False
    ):
        """
        Attend q to the K/V chunks of every rank in the group and write the result to out.

        q, k, v: [heads, local_seq, head_dim] with unit last stride and any other strides.
            k=None when the caller already wrote K into slot 0 of `next_k()`.
        out: contiguous [heads, local_seq, head_dim], or [local_seq, heads, head_dim] with
            token_major.
        valid_kv_len: the number of real tokens over all ranks (default: all). The padding
            after them must lie in the last rank's chunk.
        Returns out.
        """
        fr = self.fr
        own_end, seg = self._segments(valid_kv_len)
        main = torch.cuda.current_stream()
        # Only the puts need Q and K/V head-major in the send buffers: stage and put them on
        # the side stream while the own chunk is attended from the inputs directly.
        self.side.wait_stream(main)
        before = fr.sig_base
        with torch.cuda.stream(self.side):
            if self.M > 1:
                copy_heads(self.ex.q_send, q)
                q.record_stream(self.side)
                q_base = self.ex.put_q()
            if k is not None:
                copy_heads(fr.own_k(), k)
                k.record_stream(self.side)
            copy_heads(fr.own_v(), v)
            v.record_stream(self.side)
            fr.put()
        k_own = _bshd(k if k is not None else fr.own_k())[:, :own_end]
        v_own = _bshd(v)[:, :own_end]
        q4 = _bshd(q)
        wait = {
            "wait_addrs": fr.wait_addrs,
            "wait_base": before,
            "wait_peers": fr.R - 1,
            "wait_err": fr.err,
        }
        self.base(q4, k_own, v_own, self.o4[0], self.l3[0], softmax_scale=softmax_scale)
        # The waiting workgroups of the remote launch must not keep this rank's put from issuing.
        main.wait_stream(self.side)
        if self.M > 1:
            # The visiting Q goes first: its launch on the own chunk needs no remote K/V, which
            # covers that arrival, and the own Q's remote launch then covers the partials' return.
            ex = self.ex
            self.waitk(
                self.qr4,
                k_own,
                v_own,
                self.ro4[0],
                self.rl3[0],
                softmax_scale=softmax_scale,
                wait_addrs=ex.wait_addrs,
                wait_base=q_base,
                wait_peers=self.M - 1,
                wait_err=fr.err,
            )
            self.waitk(
                self.qr4,
                *seg,
                self.ro4[1],
                self.rl3[1],
                softmax_scale=softmax_scale,
                **wait,
            )
            lse_merge(
                _parts(self.rq_o),
                self.rq_lse,
                _bshd(ex.send_o),
                ex.send_lse.unsqueeze(0),
            )
            o_target = ex.put_o()
        self.waitk(
            q4, *seg, self.o4[1], self.l3[1], softmax_scale=softmax_scale, **wait
        )
        out4 = out.unsqueeze(0) if token_major else _bshd(out)
        if self.M > 1:
            lse_merge(
                _parts(ex.all_o),
                ex.all_lse,
                out4,
                wait=(ex.wait_addrs, o_target, fr.err),
            )
        else:
            lse_merge(_parts(self.o_part), self.lse_part, out4)
        fr.flip()
        return out

    def timed_out(self):
        """True if an arrival wait has timed out since construction (the result is then wrong)."""
        return bool(self.fr.err.item())

    def close(self):
        """Collective: free the communicators and buffers."""
        if self.M > 1:
            self.ex.close()
        self.fr.close()
