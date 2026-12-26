# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remote memory tier: KV chunks kept in the DRAM of a separate memory server.

The server (`python -m vllm.v1.kv_offload.tiering.memsrv.server`) owns the
memory, its index and its eviction. The engine side
(`RemoteMemoryTierManager`) asks it for slots over a small ZMQ control channel
and moves the bytes itself over a data plane (NIXL, or shared memory in tests).
"""
