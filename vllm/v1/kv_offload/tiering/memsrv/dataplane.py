# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Data planes of the remote memory tier.

The server side allocates the slabs and makes them reachable; the client side
moves bytes between the engine's primary buffer and the slabs. Two kinds:

``nixl``  The slabs are registered with a NIXL agent; the client READs and
          WRITEs them one-sided (LIBFABRIC over EFA in production). The server
          never touches the data path.
``shm``   The slabs are files in a shared-memory directory that the client
          maps; a copy thread does the transfer. For tests on one host, with
          knobs to inject delay, failure and reordering.

A client transfer is a batch of descriptors given as parallel arrays: local
byte offsets into the primary buffer, remote slab ids and byte offsets into
those slabs, and lengths. Every call on a data plane object comes from one
thread at a time.
"""

from __future__ import annotations

import ctypes
import itertools
import mmap
import os
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)

PROC = "PROC"
DONE = "DONE"
ERR = "ERR"

READ = "READ"
WRITE = "WRITE"


def preload_libcuda(path: str | None) -> None:
    """Load a libcuda before NIXL on a host without a GPU driver.

    NIXL's LIBFABRIC plugin dlopen()s libcuda.so.1 to classify pointers even
    for DRAM, so a GPU-less host needs one (the CUDA forward-compat shim
    works). Must run before nixl is imported.
    """
    if path:
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def buffer_address(buf: Any) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(buf))


def _nixl_agent(name: str, backend: str, enable_prog_thread: bool) -> Any:
    from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

    if NixlWrapper is None or nixl_agent_config is None:
        raise RuntimeError("NIXL is not available")
    # An explicit backend list: no silent fallback to another transport.
    cfg = nixl_agent_config(enable_prog_thread=enable_prog_thread, backends=[backend])
    agent = NixlWrapper(name, cfg)
    if backend not in getattr(agent, "backends", {}):
        raise RuntimeError(f"NIXL backend {backend} did not start")
    return agent


# ----------------------------------------------------------------------
# Server side
# ----------------------------------------------------------------------


class ServerMemory(ABC):
    """The slabs of a memory server."""

    kind: str

    def __init__(self, slab_bytes: int, num_slabs: int) -> None:
        self.slab_bytes = slab_bytes
        self.num_slabs = num_slabs

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """What a client needs to reach the slabs (sent in the HELLO reply)."""

    def add_client(self, client_info: dict[str, Any]) -> None:
        return

    def remove_client(self, client_info: dict[str, Any]) -> None:
        return

    @abstractmethod
    def close(self) -> None: ...


class _AnonymousSlabs:
    def __init__(self, slab_bytes: int, num_slabs: int, hugepages: str) -> None:
        self.maps: list[mmap.mmap] = []
        try:
            for _ in range(num_slabs):
                mm = mmap.mmap(-1, slab_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
                if hugepages == "thp" and hasattr(mmap, "MADV_HUGEPAGE"):
                    mm.madvise(mmap.MADV_HUGEPAGE)
                self.maps.append(mm)
        except BaseException:
            self.close()
            raise
        self.addrs = [buffer_address(mm) for mm in self.maps]

    def close(self) -> None:
        for mm in self.maps:
            try:
                mm.close()
            except BufferError:
                logger.warning("slab still exported; leaving it mapped")
        self.maps = []


class NixlServerMemory(ServerMemory):
    kind = "nixl"

    def __init__(
        self,
        slab_bytes: int,
        num_slabs: int,
        *,
        agent_name: str,
        backend: str = "LIBFABRIC",
        hugepages: str = "thp",
    ) -> None:
        super().__init__(slab_bytes, num_slabs)
        self._slabs = _AnonymousSlabs(slab_bytes, num_slabs, hugepages)
        self._agent = None
        self._regs: list[Any] = []
        try:
            self._agent = _nixl_agent(agent_name, backend, enable_prog_thread=True)
            for addr in self._slabs.addrs:
                # One registration per slab: a descriptor never crosses one.
                self._regs.append(
                    self._agent.register_memory([(addr, slab_bytes, 0, "")], "DRAM")
                )
            self._md = self._agent.get_agent_metadata()
        except BaseException:
            self.close()
            raise
        self._clients: dict[bytes, str] = {}
        self._backend = backend

    def info(self) -> dict[str, Any]:
        return {
            "md": self._md,
            "addrs": list(self._slabs.addrs),
            "slab_bytes": self.slab_bytes,
            "backend": self._backend,
        }

    def add_client(self, client_info: dict[str, Any]) -> None:
        md = client_info.get("md")
        if not isinstance(md, bytes) or md in self._clients:
            return
        assert self._agent is not None
        self._clients[md] = self._agent.add_remote_agent(md)

    def remove_client(self, client_info: dict[str, Any]) -> None:
        md = client_info.get("md")
        name = self._clients.pop(md, None) if isinstance(md, bytes) else None
        if name is not None and self._agent is not None:
            try:
                self._agent.remove_remote_agent(name)
            except Exception as exc:
                logger.warning("remove_remote_agent(%s) failed: %s", name, exc)

    def close(self) -> None:
        if self._agent is not None:
            for reg in self._regs:
                try:
                    self._agent.deregister_memory(reg)
                except Exception as exc:
                    logger.warning("deregister_memory failed: %s", exc)
        self._regs = []
        self._agent = None
        self._slabs.close()


class ShmServerMemory(ServerMemory):
    """Slabs as files in a shared-memory directory, for single-host tests."""

    kind = "shm"

    def __init__(self, slab_bytes: int, num_slabs: int, *, shm_dir: str) -> None:
        super().__init__(slab_bytes, num_slabs)
        self._dir = shm_dir
        self.paths: list[str] = []
        self._maps: list[mmap.mmap] = []
        os.makedirs(shm_dir, mode=0o700, exist_ok=True)
        try:
            for i in range(num_slabs):
                path = os.path.join(shm_dir, f"slab-{i}.bin")
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    os.ftruncate(fd, slab_bytes)
                    self._maps.append(mmap.mmap(fd, slab_bytes))
                finally:
                    os.close(fd)
                self.paths.append(path)
        except BaseException:
            self.close()
            raise

    def slab(self, i: int) -> mmap.mmap:
        return self._maps[i]

    def info(self) -> dict[str, Any]:
        return {"paths": list(self.paths), "slab_bytes": self.slab_bytes}

    def close(self) -> None:
        for mm in self._maps:
            mm.close()
        self._maps = []
        for path in self.paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        self.paths = []


# ----------------------------------------------------------------------
# Client side
# ----------------------------------------------------------------------


class ClientDataPlane(ABC):
    """Moves bytes between the primary buffer and the server's slabs."""

    kind: str

    @abstractmethod
    def hello_info(self) -> dict[str, Any]:
        """What the server needs about this client (sent in HELLO)."""

    @abstractmethod
    def connect(self, server_info: dict[str, Any]) -> None:
        """(Re)bind to a server. Called only with no transfer in flight."""

    @abstractmethod
    def post(
        self,
        op: str,
        local_off: np.ndarray,
        slab: np.ndarray,
        remote_off: np.ndarray,
        length: np.ndarray,
    ) -> Any:
        """Start one transfer. Raise only if nothing was started; once any
        part may have started, return a handle (poll() then reports ERR)."""

    @abstractmethod
    def poll(self, handle: Any) -> str:
        """PROC while running, then DONE or ERR."""

    @abstractmethod
    def release(self, handle: Any) -> None:
        """Release a handle whose poll() returned DONE or ERR."""

    @abstractmethod
    def close(self) -> None: ...


class NixlClientDataPlane(ClientDataPlane):
    kind = "nixl"

    def __init__(
        self,
        primary: memoryview,
        *,
        agent_name: str,
        backend: str = "LIBFABRIC",
        registration_bytes: int = 0,
    ) -> None:
        self._agent = _nixl_agent(agent_name, backend, enable_prog_thread=True)
        self._base = buffer_address(primary)
        size = primary.nbytes
        self.segment_bytes = registration_bytes if registration_bytes > 0 else size
        descs = [
            (self._base + start, min(self.segment_bytes, size - start), 0, "")
            for start in range(0, size, self.segment_bytes)
        ]
        logger.info(
            "memsrv client: registering %d bytes as %d segment(s) of up to %d",
            size,
            len(descs),
            self.segment_bytes,
        )
        start = time.monotonic()
        self._reg = self._agent.register_memory(descs, "DRAM")
        logger.info(
            "memsrv client: registered in %.3f s", time.monotonic() - start
        )
        self._remote: str | None = None
        self._addrs: np.ndarray | None = None

    def hello_info(self) -> dict[str, Any]:
        return {"md": self._agent.get_agent_metadata()}

    def connect(self, server_info: dict[str, Any]) -> None:
        if self._remote is not None:
            self._agent.remove_remote_agent(self._remote)
            self._remote = None
        self._remote = self._agent.add_remote_agent(server_info["md"])
        self._addrs = np.asarray(server_info["addrs"], dtype=np.int64)

    def post(self, op, local_off, slab, remote_off, length):
        assert self._remote is not None and self._addrs is not None
        n = len(length)
        local = np.empty((n, 3), dtype=np.int64)
        local[:, 0] = self._base + local_off
        local[:, 1] = length
        local[:, 2] = 0
        remote = np.empty((n, 3), dtype=np.int64)
        remote[:, 0] = self._addrs[slab] + remote_off
        remote[:, 1] = length
        remote[:, 2] = 0
        handle = self._agent.initialize_xfer(
            op,
            self._agent.get_xfer_descs(local, "DRAM"),
            self._agent.get_xfer_descs(remote, "DRAM"),
            self._remote,
        )
        try:
            self._agent.transfer(handle)
        except Exception as exc:
            # Part of it may have been handed to the hardware: keep the handle
            # so the caller polls it to a terminal state before releasing.
            logger.warning("NIXL transfer() raised: %s", exc)
        return handle

    def poll(self, handle) -> str:
        return self._agent.check_xfer_state(handle)

    def release(self, handle) -> None:
        self._agent.release_xfer_handle(handle)

    def close(self) -> None:
        if self._remote is not None:
            try:
                self._agent.remove_remote_agent(self._remote)
            except Exception as exc:
                logger.warning("remove_remote_agent failed: %s", exc)
            self._remote = None
        start = time.monotonic()
        try:
            self._agent.deregister_memory(self._reg)
        except Exception as exc:
            logger.warning("deregister_memory failed: %s", exc)
        self.deregister_s = time.monotonic() - start
        logger.info("memsrv client: deregistered in %.3f s", self.deregister_s)


class ShmClientDataPlane(ClientDataPlane):
    """Copies through mapped slab files on a thread pool.

    Test knobs: ``inject_delay_s`` delays each transfer, ``inject_fail_every``
    fails every n-th transfer (after a partial copy, to model a torn
    transfer), and ``inject_reverse`` completes later transfers first.
    """

    kind = "shm"

    def __init__(
        self,
        primary: memoryview,
        *,
        threads: int = 4,
        inject_delay_s: float = 0.0,
        inject_fail_every: int = 0,
        inject_reverse: bool = False,
    ) -> None:
        self._primary = primary.cast("B") if primary.ndim != 1 or primary.format != "B" else primary
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="memsrv_shm")
        self._maps: list[mmap.mmap] = []
        self._delay = inject_delay_s
        self._fail_every = inject_fail_every
        self._reverse = inject_reverse
        self._count = itertools.count(1)
        self._order = itertools.count()
        self._lock = threading.Lock()

    def hello_info(self) -> dict[str, Any]:
        return {}

    def connect(self, server_info: dict[str, Any]) -> None:
        self._unmap()
        slab_bytes = int(server_info["slab_bytes"])
        for path in server_info["paths"]:
            fd = os.open(path, os.O_RDWR)
            try:
                self._maps.append(mmap.mmap(fd, slab_bytes))
            finally:
                os.close(fd)

    def post(self, op, local_off, slab, remote_off, length):
        n = next(self._count)
        fail = self._fail_every > 0 and n % self._fail_every == 0
        delay = self._delay
        if self._reverse:
            # Later transfers finish sooner.
            delay = max(0.0, delay - 0.001 * next(self._order))
        descs = list(zip(local_off.tolist(), slab.tolist(), remote_off.tolist(), length.tolist()))
        return self._pool.submit(self._copy, op, descs, delay, fail)

    def _copy(self, op: str, descs, delay: float, fail: bool) -> None:
        if delay:
            time.sleep(delay)
        for i, (loff, slab, roff, ln) in enumerate(descs):
            mm = self._maps[slab]
            if fail and i == len(descs) // 2:
                raise OSError("injected transfer failure")
            if op == WRITE:
                mm[roff : roff + ln] = self._primary[loff : loff + ln]
            else:
                self._primary[loff : loff + ln] = mm[roff : roff + ln]

    def poll(self, handle: Future) -> str:
        if not handle.done():
            return PROC
        return ERR if handle.exception() is not None else DONE

    def release(self, handle) -> None:
        return

    def _unmap(self) -> None:
        for mm in self._maps:
            mm.close()
        self._maps = []

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._unmap()
