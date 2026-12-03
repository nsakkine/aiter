// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Raw-pointer, remote-signalled MORI SDMA put, the RDMA (GDA) put, and their
// signal-slot lookups, compiled to bitcode and linked into the FlyDSL put / setup
// kernels (arrival_put.py).
//
// MORI's own SDMA wrappers only post a *local* signal; the receiver of a put
// needs the remote one: the put's trailing atomic bumps the receiver's
// signalBuf[sender * nQueues + queue].

#include "mori/cco/cco_scale_out.hpp"

using namespace mori::cco;

#define RING_DEV extern "C" __device__ __attribute__((always_inline, visibility("default")))

RING_DEV int ring_sdma_put_rsig(uint64_t dc, int peer, uint64_t dst, uint64_t src, uint64_t bytes,
                                int qid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  ccoSdmaDispatchChunked<ccoCoopThread, false, true, ccoSdmaOptFlagsDefault,
                         ccoSdmaThreadIndependent>(
      c.sdma, peer, c.sdma.sdmaNumQueue, reinterpret_cast<void*>(dst),
      reinterpret_cast<void*>(src), static_cast<size_t>(bytes), qid,
      static_cast<uint32_t>(c.lsaRank), static_cast<uint32_t>(c.lsaSize));
  return 0;
}

RING_DEV uint64_t ring_sdma_signal_slot(uint64_t dc, int sender, int qid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  return reinterpret_cast<uint64_t>(c.sdma.signalBuf + sender * c.sdma.sdmaNumQueue + qid);
}

// RDMA write of win[src_off, +bytes) to the peer's win[dst_off, ...) on QP context ctx,
// followed on the same QP by an atomic +1 on the peer's ibgda signalBuf[sid].
// putImpl aggregates the active lanes of a warp that target one peer into one reservation
// and one (the leader's) signal, so call it from one lane per warp.
RING_DEV int ring_gda_put_inc(uint64_t dc, int ctx, int peer, uint64_t win, uint64_t dst_off,
                              uint64_t src_off, uint64_t bytes, int sid) {
  ccoGda<CCO_GDA_BUILD_PROVIDER> gda{*reinterpret_cast<const ccoDevComm*>(dc), ctx};
  ccoWindow_t w = reinterpret_cast<ccoWindow_t>(win);
  gda.put<CCO_TEAM_WORLD, ccoGdaThreadIndependent>(
      peer, w, dst_off, w, src_off, static_cast<size_t>(bytes),
      ccoGda_SignalInc{static_cast<ccoGdaSignal_t>(sid)}, ccoCoopThread{});
  return 0;
}

RING_DEV uint64_t ring_gda_signal_slot(uint64_t dc, int sid) {
  const ccoDevComm& c = *reinterpret_cast<const ccoDevComm*>(dc);
  return reinterpret_cast<uint64_t>(c.ibgda.signalBuf + sid);
}
