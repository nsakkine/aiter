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

The quantized recipes quantize Q, K and V per call and move them quantized: each head's parts
(data, and E8M0 scales where they are per token) are one put each, into receive buffers that
the ARRIVAL_WAIT build reads as one sequence. For MXFP6 and MXFP4 every scale is per 32
elements of a token or of a 32-token block within a 128-token tile, so a chunk quantized alone
equals its slice of the whole sequence quantized at once, and no scale needs agreeing between
ranks; the own chunk goes straight into the gather's send buffers (see _MxOperands). FP8,
INT8_FP8 and MXFP8 have per-tensor scales (all three operands, or MXFP8's V), which each call
agrees on with an all-reduce of the amaxes over the group (see _StagedOperands).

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
import triton

from aiter import dtypes
from aiter.jit.core import AITER_ROOT_DIR
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.arrival_comm import (
    RdmaExchange,
    SdmaExchange,
    SdmaGather,
    SdmaPieceGather,
)
from aiter.ops.triton.attention.utils import copy_heads, lse_merge

__all__ = ["FusedGatherAttention"]

# Kernarg of the dense MHA v4 rows (16-byte slots, as aiter's populate_dense_kernarg and
# set_lse_kernarg fill them), then the four slots of the ARRIVAL_WAIT builds and the two that
# the block-scaled ones add for their head-major Q / K scales.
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
    "s_q_scale_row",
    "s_k_scale_row",
)
_OFF = {name: 16 * i for i, name in enumerate(_FIELDS)}
_DENSE_KERNARG = 656
# The hd128 MHA v4 rows run 8 waves per workgroup.
_WORKGROUP = 512

# Recipe -> the manifest columns of its dense row: q/k/v formats, v_pack, q/k/v scale modes.
_ROWS = {
    "bf16": ("2", "2", "2", "0", "0", "0", "0"),
    "fp8": ("3", "3", "3", "0", "1", "1", "1"),
    "i8fp8": ("10", "10", "3", "0", "1", "1", "1"),
    "mxfp8": ("3", "3", "3", "0", "5", "5", "1"),
    "mxfp6": ("7", "7", "7", "1", "5", "5", "5"),
    "mxfp4": ("9", "9", "9", "1", "5", "5", "5"),
}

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


def _code_objects(recipe, head_dim):
    """((path, symbol, ts_qo, kernarg bytes) of the dense MHA v4 row, the same of its
    ARRIVAL_WAIT build, arrival queues, puts per head) for this GPU."""
    gfx = get_gfx_runtime()
    asm = os.path.join(
        os.environ.get("AITER_ASM_DIR", os.path.join(AITER_ROOT_DIR, "hsa")), gfx
    )
    q, k, v, v_pack, q_mode, k_mode, v_mode = _ROWS[recipe]
    want = {
        "q_format": q,
        "k_format": k,
        "v_format": v,
        "o_format": "2",
        "q_scale_mode": q_mode,
        "k_scale_mode": k_mode,
        "v_scale_mode": v_mode,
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
            f"no ARRIVAL_WAIT MHA v4 row for {recipe} hd{head_dim} on {gfx}"
        )
    geometry = {k: arrival[k] for k in ("ts_qo", "ts_kv")}
    dense = {
        "mode": "0",
        "v_pack": v_pack,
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
            _DENSE_KERNARG,
        ),
        (
            os.path.join(asm, "fmha_v4_fwd_arrival", arrival["co_name"]),
            arrival["knl_name"],
            int(arrival["ts_qo"]),
            int(arrival["kernarg_size"]),
        ),
        int(arrival["arrival_nq"]),
        int(arrival["arrival_puts"]),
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
    range of a receive buffer needs no copy. A kernarg longer than the dense one is an
    ARRIVAL_WAIT build's.
    """

    def __init__(self, path, symbol, tile_q, kernarg=_DENSE_KERNARG):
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
        self.tile_q, self.arrival = tile_q, kernarg > _DENSE_KERNARG
        self.size = kernarg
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
        head_dim=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        seqlens_k=None,
    ):
        """q, k, v, out: [1, S, H, D] views with unit last stride (packed bytes for a
        block-scaled row, whose logical head_dim is then passed); lse: contiguous FP32
        [1, H, Sq], or None. q_scale, k_scale: FP32 [1] per-tensor scales, or [1, S, H, 4]
        E8M0 views, which a stock row reads token-major whatever their strides and an
        ARRIVAL_WAIT build at their strides; v_scale: FP32 [1], or the [1, H, tiles * 512]
        image. seqlens_k: int32 [1], the keys to attend of the k.shape[1] that lay out the
        scales."""
        _, sq, h, d = q.shape
        d = head_dim or d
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
        for prefix, scale in (("q", q_scale), ("k", k_scale), ("v", v_scale)):
            if scale is not None:
                put(f"ptr_{prefix}_descale", "<Q", scale.data_ptr())
                if scale.dim() == 1:
                    continue
                put(f"s_descale_{prefix}_Bs", "<I", _bstride(scale, 0))
                put(
                    f"s_descale_{prefix}_Hs",
                    "<I",
                    _bstride(scale, 2 if prefix != "v" else 1),
                )
                if prefix != "v" and self.size > _OFF[f"s_{prefix}_scale_row"]:
                    put(f"s_{prefix}_scale_row", "<I", _bstride(scale, 1))
        if seqlens_k is not None:
            put("ptr_kseq", "<Q", seqlens_k.data_ptr())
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


def _bytes(t):
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


class _Operands:
    """The quantized operands of a recipe as the fused gather moves them: `parts` lists
    (name, bytes per head of the own chunk, slack after the region). Per head, every part is
    one contiguous range of its send region and one put, into slot s of its receive region.
    Subclasses define quantize (main stream), stage (side stream, before the puts), own_kv,
    remote_kv, q_row (Q bytes per token) and scale_travels (whether Q's scales are a part of
    the Q exchange)."""

    def regions(self):
        """{region: bytes} of one gather buffer."""
        out = {}
        for name, per_head, slack in self.parts:
            out[f"{name}_send"] = self.H * per_head + slack
            out[f"{name}_recv"] = self.H * self.n * per_head + slack
        return out

    def pieces(self, off):
        """One put per part and head, into slot s of the part's receive region."""
        return [
            (
                off[f"{name}_send"],
                per_head,
                0,
                off[f"{name}_recv"],
                self.n * per_head,
                per_head,
                per_head,
            )
            for name, per_head, _ in self.parts
        ]


class _MxOperands(_Operands):
    """The operands of a block-scaled recipe (mxfp4, mxfp6) as the fused gather moves them.

    The producers quantize the own K/V chunk straight into send regions of the gather's arena,
    in the layouts the stock row reads: per head, every part (K, its scales for MXFP4, V, V's
    scales) is one contiguous range, which makes it one put. The receive regions hold the same
    parts over the (R - 1) * SL remote tokens, which the ARRIVAL_WAIT build reads as one
    sequence. That needs SL to be a multiple of the 128-token tile, since the V scale images
    are per tile and the build derives their head stride from the key length. MXFP4's K scales
    come out token-major, which the stock row reads; a copy makes them head-major for the puts.
    Q is quantized into scratch with sm_scale * log2(e) folded in, as the rows expect, and
    copied head-major into the Q exchange when the grid has more than one node.
    """

    _TILE = 128
    scale_travels = True

    def __init__(self, recipe, heads, local_seq, ranks, dev):
        from aiter.ops import mha_v4_quant as mq

        if local_seq % self._TILE:
            raise ValueError(
                f"{recipe} needs local_seq to be a multiple of {self._TILE}, not {local_seq}"
            )
        self.recipe, self.mq = recipe, mq
        H, SL, n = heads, local_seq, ranks - 1
        T = SL // self._TILE
        self.H, self.SL, self.n, self.T = H, SL, n, T
        if recipe == "mxfp4":
            self.q_row, self.k_row, self.v_row = (
                64,
                64,
                mq.MHA_V4_MXFP4_V_PACKED_ROW_BYTES,
            )
            k_tile, v_tile = 8192, mq.MHA_V4_MXFP4_TILE_BYTES
            # (part, bytes per head of the own chunk, slack after the region)
            self.parts = [
                ("k", T * k_tile, 2 * k_tile),
                ("ks", SL * 4, 1024),
                ("v", T * v_tile, mq.MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES),
                ("vs", T * 512, mq.MHA_V4_MXFP4_V_SCALE_SLACK_BYTES),
            ]
        else:
            from aiter.ops.triton.quant.mxfp6_fmha_pack import (
                FP6_K_BUFFER_SLACK_BYTES,
                FP6_K_TILE_BYTES,
                fp6_k_raw_buffer_sizes,
            )

            self.q_row = 96
            self.k_row = FP6_K_TILE_BYTES // self._TILE
            self.v_row = mq.MHA_V4_MXFP6_V_PACKED_ROW_BYTES
            self.parts = [
                ("k", T * FP6_K_TILE_BYTES, FP6_K_BUFFER_SLACK_BYTES),
                (
                    "v",
                    T * mq.MHA_V4_MXFP6_V_TILE_BYTES,
                    mq.MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES,
                ),
                ("vs", T * 512, mq.MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES),
            ]
            # The K producer also writes token-major scales, which no MXFP6 row reads.
            self._k_scale_tok = torch.empty(
                fp6_k_raw_buffer_sizes(1, SL, H)[1], dtype=torch.uint8, device=dev
            )
        self.own = {name: per_head for name, per_head, _ in self.parts}
        self.q_data = torch.empty(1, SL, H, self.q_row, dtype=torch.uint8, device=dev)
        self.q_scale = mq.query_block_scale(self.q_data, 1, SL, H, 4)
        if recipe == "mxfp4":
            self.k_scale = mq.block_scale_storage(
                self.q_data,
                1,
                SL,
                H,
                4,
                mq.MHA_V4_KV_TILE_ROWS,
                lookahead_rows=mq.MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
                extra=mq.MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
            )
        self._no_mean = torch.empty(0, dtype=torch.float32, device=dev)

    def quantize(self, q, k, v, softmax_scale, region, valid=None):
        """q, k, v: bf16 [1, SL, H, 128] contiguous -> (Q, Q scales); K/V go to `region`."""
        self.quantize_kv(k, v, region)
        return self.quantize_q(q, softmax_scale)

    def quantize_q(self, q, softmax_scale):
        """q: bf16 [1, SL, H, 128] contiguous -> (Q, Q scales) [1, SL, H, *]."""
        mult = self.mq.mha_v4_q_multiplier(softmax_scale)
        quant = (
            self.mq.rotate_activation_mxfp4_quant
            if self.recipe == "mxfp4"
            else self.mq.rotate_activation_mxfp6_quant
        )
        quant(self.q_data, self.q_scale, q, mult)
        return self.q_data, self.q_scale

    def quantize_kv(self, k, v, region):
        """k, v: bf16 [1, SL, H, 128] contiguous -> the send regions of `region` (a
        name -> uint8 view lookup), except MXFP4's head-major K scales (stage_k_scale).
        """
        mq, H = self.mq, self.H
        k_send, v_send, vs_send = region("k_send"), region("v_send"), region("vs_send")
        if self.recipe == "mxfp4":
            mq.rotate_activation_mxfp4_quant_k(k_send, self.k_scale, k, self._no_mean)
            mq._quantize_v_mxfp4_fp6_p_hip(
                v_send[: H * self.own["v"] + mq.MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES],
                vs_send[: H * self.own["vs"]],
                v,
            )
        else:
            mq.rotate_activation_mxfp6_quant_k(
                k_send, self._k_scale_tok, k, self._no_mean
            )
            mq._quantize_v_mxfp6_fp6_p_hip(v_send, vs_send[: H * self.own["vs"]], v)

    def stage_k_scale(self, region):
        """Copy MXFP4's token-major K scales head-major into the send region."""
        if self.recipe == "mxfp4":
            region("ks_send")[: self.H * self.SL * 4].view(self.H, self.SL, 4).copy_(
                self.k_scale[0].permute(1, 0, 2)
            )

    stage = stage_k_scale

    def _kv(self, region, side, tokens):
        """(K, K scales or None, V, V scales) views of the send or receive regions."""
        H, T = self.H, tokens // self._TILE
        k_head, v_head = T * self.own["k"] // self.T, T * self.own["v"] // self.T
        k = torch.as_strided(
            region(f"k_{side}"),
            (1, tokens, H, self.k_row),
            (H * k_head, self.k_row, k_head, 1),
        )
        v = torch.as_strided(
            region(f"v_{side}"),
            (1, tokens, H, 128),
            (H * v_head, self.v_row, v_head, 1),
        )
        vs = region(f"vs_{side}")[: H * T * 512].view(1, H, T * 512)
        ks = None
        if self.recipe == "mxfp4":
            ks = torch.as_strided(
                region(f"ks_{side}"),
                (1, tokens, H, 4),
                (H * tokens * 4, 4, tokens * 4, 1),
            )
        return k, ks, v, vs

    def own_kv(self, region):
        """The own chunk for the stock row, which reads MXFP4 K scales token-major."""
        k, _, v, vs = self._kv(region, "send", self.SL)
        return k, (self.k_scale if self.recipe == "mxfp4" else None), v, vs

    def remote_kv(self, region):
        return self._kv(region, "recv", self.n * self.SL)


class _StagedOperands(_Operands):
    """The operands of a recipe with plain one-byte K and V (fp8, i8fp8, mxfp8) as the fused
    gather moves them.

    The quantizers write token-major scratch, which the stock row reads for the own chunk, and
    the side stream copies each part head-major into the send regions: K, MXFP8's E8M0 K
    scales and V. A per-tensor scale has to be the same on every rank whose chunks one launch
    reads, so each call all-reduces the local amaxes over the group: of Q, K and V for fp8
    (Hadamard-rotated Q and K, as aiter's FP8 recipe) and i8fp8, of V alone for mxfp8, whose
    Q and K scales are per token and stay local. Every rank then derives the same scales, and
    no per-tensor scale travels.
    """

    _SLACK = 256
    q_row = 128

    def __init__(self, recipe, heads, local_seq, ranks, group):
        from aiter.ops import mha_v4_quant as mq

        self.recipe, self.mq, self.group = recipe, mq, group
        self.H, self.SL, self.n = heads, local_seq, ranks - 1
        self.scale_travels = recipe == "mxfp8"
        self.parts = [("k", local_seq * 128, self._SLACK)]
        if self.scale_travels:
            self.parts.append(("ks", local_seq * 4, self._SLACK))
        self.parts.append(("v", local_seq * 128, self._SLACK))
        self._own = None

    def _amax(self, x, valid=None):
        """The amax of the first `valid` tokens of x (default: all)."""
        mq = self.mq
        x = x[:, :valid]
        blocks = triton.cdiv(x.numel(), mq.MHA_V4_PER_TENSOR_BLOCK_SIZE)
        partial = x.new_empty((blocks,), dtype=torch.float32)
        mq.mha_v4_per_tensor_amax_kernel[(blocks,)](
            x,
            partial,
            x.numel(),
            BLOCK_SIZE=mq.MHA_V4_PER_TENSOR_BLOCK_SIZE,
            num_warps=8,
        )
        return partial.amax()

    def _rotated(self, x, valid):
        """(x Hadamard-rotated per 128-element row, the amax of its first `valid` tokens)."""
        mq = self.mq
        out = torch.empty_like(x)
        if valid < x.shape[1]:
            mq.rotate_activation_hd128(out, x)
            return out, self._amax(out, valid)
        rows = x.numel() // 128
        partial = x.new_empty(
            (triton.cdiv(rows, mq.MHA_V4_ROTATE_ROWS_PER_BLOCK),), dtype=torch.float32
        )
        mq.rotate_activation_hd128(out, x, None, partial)
        return out, partial.amax()

    def quantize(self, q, k, v, softmax_scale, region, valid=None):
        """q, k, v: bf16 [1, SL, H, 128] contiguous -> (Q, Q scale or scales). Collective.
        The amaxes cover the first `valid` tokens (default: all), so padding sets no scale.
        """
        mq, fp8 = self.mq, dtypes.fp8
        fp8_max = torch.finfo(fp8).max
        valid = self.SL if valid is None else valid
        if self.recipe == "mxfp8":
            q8, qs = mq.quantize_mxfp8_q(q, mq.mha_v4_q_multiplier(softmax_scale))
            k8, ks = mq.quantize_mxfp8_k(k)
            amax = self._amax(v, valid).view(1)
        else:
            if self.recipe == "fp8":
                (q, qa), (k, ka) = self._rotated(q, valid), self._rotated(k, valid)
            else:
                qa, ka = self._amax(q, valid), self._amax(k, valid)
            amax = torch.stack((qa, ka, self._amax(v, valid)))
        dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=self.group)
        if self.recipe != "mxfp8":
            dt, top = (fp8, fp8_max) if self.recipe == "fp8" else (torch.int8, 127.0)
            q8, qs = mq._quantize_per_tensor(q, dt, top, 1.0, amax[0:1])
            k8, ks = mq._quantize_per_tensor(k, dt, top, 1.0, amax[1:2])
        v8, vs = mq._quantize_per_tensor(v, fp8, fp8_max, 1.0, amax[-1:])
        self._own = (k8, ks, v8, vs)
        return q8, qs

    def stage(self, region):
        k8, ks, v8, _ = self._own
        side = torch.cuda.current_stream()
        for name, x in (("k", k8), ("ks", ks), ("v", v8)):
            if name == "ks" and not self.scale_travels:
                continue
            row = x.shape[-1]
            copy_heads(
                region(f"{name}_send")[: self.H * self.SL * row].view(
                    self.H, self.SL, row
                ),
                _bytes(x)[0].transpose(0, 1),
            )
            x.record_stream(side)

    def own_kv(self, region):
        return self._own

    def remote_kv(self, region):
        _, ks, _, vs = self._own
        H, tokens = self.H, self.n * self.SL

        def view(name, row):
            return torch.as_strided(
                region(f"{name}_recv"),
                (1, tokens, H, row),
                (H * tokens * row, row, tokens * row, 1),
            )

        return (
            view("k", 128),
            (view("ks", 4) if self.scale_travels else ks),
            view("v", 128),
            vs,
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
    recipe: "bf16", or a recipe of aiter's MHA v4 to quantize Q, K and V per call and move
        them quantized; the inputs stay bf16. "mxfp6" / "mxfp4": Hadamard-rotated Q and K,
        E8M0 scales per 32 elements; local_seq must be a multiple of 128. "mxfp8": the same
        for Q and K, FP8 V with a per-tensor scale. "fp8": rotated Q and K, all FP8 with
        per-tensor scales. "i8fp8": INT8 Q and K, FP8 V, per-tensor scales. The per-tensor
        scales come from an all-reduce of the amaxes over the group in each call.

    Limits: gfx950, head_dim 128, no causal mask. The SDMA puts need MORI_ENABLE_SDMA=1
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
        recipe="bf16",
    ):
        if dtype != torch.bfloat16:
            raise ValueError(f"inputs must be bf16, not {dtype}")
        if recipe not in _ROWS:
            raise ValueError(f"recipe must be one of {sorted(_ROWS)}, not {recipe!r}")
        self.recipe = recipe
        base_row, wait_row, nq, puts = _code_objects(recipe, head_dim)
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
        self.quant = None
        if recipe in ("mxfp6", "mxfp4"):
            self.quant = _MxOperands(
                recipe,
                heads,
                local_seq,
                node_size,
                torch.device("cuda", torch.cuda.current_device()),
            )
        elif recipe != "bf16":
            self.quant = _StagedOperands(recipe, heads, local_seq, node_size, group)
        # One group at a time: MORI's bootstrap roots, set up at the same time on one host, can
        # pick the same port.
        for b in range(self.M):
            if self.M == 1 or b == self.node:
                if self.quant is None:
                    fr = SdmaGather(
                        heads,
                        local_seq,
                        head_dim=head_dim,
                        num_queues=num_queues,
                        group=kv_group,
                        dtype=dtype,
                        buffers=2,
                    )
                else:
                    fr = SdmaPieceGather(
                        heads,
                        self.quant.regions(),
                        self.quant.pieces,
                        num_queues=num_queues,
                        group=kv_group,
                        buffers=2,
                        name=f"{recipe}_h{heads}_s{local_seq}",
                    )
                    fr.SL, fr.S = local_seq, node_size * local_seq
                self.fr = fr
            if self.M > 1:
                dist.barrier(group=group)
        if fr.puts_per_queue != puts * -(-heads // num_queues):
            raise RuntimeError(
                f"the gather puts {fr.puts_per_queue} times per queue but the ARRIVAL_WAIT "
                f"build counts {puts} puts per head"
            )
        self.base = _AsmFmha(*base_row)
        self.waitk = _AsmFmha(*wait_row)
        self.head_dim = head_dim
        self._seqlens = {}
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
        q_parts = None
        if self.quant is not None:
            q_parts = (("q", self.quant.q_row, torch.uint8),)
            if self.quant.scale_travels:
                q_parts += (("qs", 4, torch.uint8),)
        for c in range(node_size):
            if c == local:
                self.ex = Exchange(
                    heads,
                    local_seq,
                    head_dim=head_dim,
                    num_queues=num_queues,
                    group=q_group,
                    q_parts=q_parts,
                    puts=puts,
                )
            dist.barrier(group=group)
        ex, n_rem = self.ex, self.M - 1
        self.o4 = [_bshd(ex.all_o[j]) for j in range(2)]
        self.l3 = [ex.all_lse[j].unsqueeze(0) for j in range(2)]
        # The visiting Q chunks, attended as one sequence, and its two partials.
        self.qr4 = _bshd(ex.q_recv)
        self.qsr4 = None
        if self.quant is not None and self.quant.scale_travels:
            self.qsr4 = _bshd(ex.qs_recv)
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
        if self.quant is not None:
            raise ValueError(f"the {self.recipe} recipe quantizes K itself; pass k")
        return self.fr.k_recv

    def _ends(self, valid_kv_len):
        """(own chunk end, remote segment end). Trailing padding lies in the group's last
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
        return (SL - pad if last else SL), (fr.S - SL if last else fr.S - SL - pad)

    def _segments(self, valid_kv_len):
        """(own chunk length, remote K/V views)."""
        fr, SL = self.fr, self.fr.SL
        own_end, rem_end = self._ends(valid_kv_len)
        return own_end, (
            _bshd(fr.k_recv[:, SL : SL + rem_end]),
            _bshd(fr.v_recv[:, SL : SL + rem_end]),
        )

    def _key_lengths(self, end, full):
        """None for a full segment, else an int32 [1] device tensor holding `end`."""
        if end == full:
            return None
        if end not in self._seqlens:
            self._seqlens[end] = torch.tensor(
                [end], dtype=torch.int32, device=self.fr.dev
            )
        return self._seqlens[end]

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
        if self.quant is not None:
            if k is None:
                raise ValueError(f"the {self.recipe} recipe quantizes K itself; pass k")
            return self._call_quant(
                q, k, v, out, softmax_scale, valid_kv_len, token_major
            )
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

    def _call_quant(self, q, k, v, out, softmax_scale, valid_kv_len, token_major):
        """__call__ for a quantized recipe: quantize, then the same schedule, with padding
        masked by per-launch key lengths, because MX scale images are laid out by the full
        segment length."""
        fr, ops, SL = self.fr, self.quant, self.fr.SL
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(self.head_dim)
        own_end, rem_end = self._ends(valid_kv_len)
        own_len = self._key_lengths(own_end, SL)
        rem_len = self._key_lengths(rem_end, fr.S - SL)
        q4, q_scale = ops.quantize(
            _bshd(q).contiguous(),
            _bshd(k).contiguous(),
            _bshd(v).contiguous(),
            softmax_scale,
            fr.region,
            own_end,
        )
        main = torch.cuda.current_stream()
        self.side.wait_stream(main)
        before = fr.sig_base
        with torch.cuda.stream(self.side):
            if self.M > 1:
                self.ex.q_send.copy_(_bytes(q4)[0].permute(1, 0, 2))
                if ops.scale_travels:
                    self.ex.qs_send.copy_(q_scale[0].permute(1, 0, 2))
                q_base = self.ex.put_q()
            ops.stage(fr.region)
            fr.put()
        k_own, ks_own, v_own, vs_own = ops.own_kv(fr.region)
        k_rem, ks_rem, v_rem, vs_rem = ops.remote_kv(fr.region)
        d = self.head_dim
        own = {
            "head_dim": d,
            "k_scale": ks_own,
            "v_scale": vs_own,
            "seqlens_k": own_len,
        }
        rem = {
            "head_dim": d,
            "k_scale": ks_rem,
            "v_scale": vs_rem,
            "seqlens_k": rem_len,
        }
        wait = {
            "wait_addrs": fr.wait_addrs,
            "wait_base": before,
            "wait_peers": fr.R - 1,
            "wait_err": fr.err,
        }
        self.base(q4, k_own, v_own, self.o4[0], self.l3[0], q_scale=q_scale, **own)
        main.wait_stream(self.side)
        if self.M > 1:
            ex = self.ex
            visiting_scale = self.qsr4 if ops.scale_travels else q_scale
            self.waitk(
                self.qr4,
                k_own,
                v_own,
                self.ro4[0],
                self.rl3[0],
                q_scale=visiting_scale,
                wait_addrs=ex.wait_addrs,
                wait_base=q_base,
                wait_peers=self.M - 1,
                wait_err=fr.err,
                **own,
            )
            self.waitk(
                self.qr4,
                k_rem,
                v_rem,
                self.ro4[1],
                self.rl3[1],
                q_scale=visiting_scale,
                **rem,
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
            q4, k_rem, v_rem, self.o4[1], self.l3[1], q_scale=q_scale, **rem, **wait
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
