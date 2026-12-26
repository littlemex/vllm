# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Control-channel messages between the engine tier and the memory server.

Every message is one msgpack-encoded map. Requests carry ``op`` and ``rid``
(a request id echoed back in the reply); requests that touch a session carry
``inc`` (the client incarnation) and ``epoch`` (the server incarnation the
client believes it is talking to). Replies carry ``rid``, ``ok`` and, on
failure, ``err`` (one of the ``ERR_*`` codes) and ``msg``.

Operations:

HELLO    {ns, slot_bytes, dp, info}  -> {epoch, dp, info, max_lease_s,
                                         quarantine_s}
QUERY    {ns, keys}                  -> {present: [bool]}
RESERVE  {ns, keys, lease_s}         -> {res, status: [int], loc: [[slab, off]]}
COMMIT   {res, keys, unsafe}         -> {committed: int}
ACQUIRE  {ns, keys, lease_s}         -> {acq, loc: [[slab, off] | None]}
RELEASE  {acq}                       -> {}
STATS    {}                          -> {stats}

A RESERVE status is one of ``RESERVED`` (write the chunk to ``loc`` and
commit), ``PRESENT`` (already stored, nothing to write), ``PENDING`` (another
writer holds it) or ``FULL`` (no room). COMMIT lists the keys written and,
in ``unsafe``, the keys whose transfer was posted but failed; the server
quarantines those and frees the reserved keys listed in neither.
"""

from __future__ import annotations

from typing import Any

import msgspec

HELLO = "HELLO"
QUERY = "QUERY"
RESERVE = "RESERVE"
COMMIT = "COMMIT"
ACQUIRE = "ACQUIRE"
RELEASE = "RELEASE"
STATS = "STATS"

OPS = frozenset({HELLO, QUERY, RESERVE, COMMIT, ACQUIRE, RELEASE, STATS})
# Operations that need a session created by HELLO.
SESSION_OPS = frozenset({RESERVE, COMMIT, ACQUIRE, RELEASE})

# RESERVE per-key status.
RESERVED = 0
PRESENT = 1
PENDING = 2
FULL = 3

# Error codes.
ERR_BAD_REQUEST = "bad_request"
ERR_EPOCH = "epoch"  # unknown session or stale epoch: HELLO again
ERR_EXPIRED = "expired"  # the reservation's lease ran out before COMMIT
ERR_MISMATCH = "mismatch"  # namespace already bound to another slot size
ERR_QUOTA = "quota"
ERR_INTERNAL = "internal"

# Upper bound on keys in one message; a job larger than this is split.
MAX_KEYS_PER_MESSAGE = 16384
# Upper bound on an encoded message, enforced on the server socket.
MAX_MESSAGE_BYTES = 8 << 20
# Upper bound on one key.
MAX_KEY_BYTES = 256
# Upper bound on the data-plane info a client sends in HELLO.
MAX_CLIENT_INFO_BYTES = 1 << 20

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(dict)


def encode(msg: dict[str, Any]) -> bytes:
    return _encoder.encode(msg)


def decode(data: bytes) -> dict[str, Any]:
    return _decoder.decode(data)
