"""Length-prefixed messages between the Isaac process (Python 3.11) and the ROS 2 bridge (Python 3.10).

A message is a JSON header plus named numpy arrays: 4-byte header length, header JSON, then each array's raw bytes in
the order listed in header["arrays"] (name, dtype, shape).
"""

import json
import struct

import numpy as np


def send(sock, header, arrays=None):
    arrays = arrays or {}
    header = dict(header, arrays=[(name, str(a.dtype), list(a.shape)) for name, a in arrays.items()])
    encoded = json.dumps(header).encode()
    parts = [struct.pack("<I", len(encoded)), encoded]
    parts += [np.ascontiguousarray(a).tobytes() for a in arrays.values()]
    sock.sendall(b"".join(parts))


def _read_exact(sock, size):
    chunks, remaining = [], size
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv(sock):
    (size,) = struct.unpack("<I", _read_exact(sock, 4))
    header = json.loads(_read_exact(sock, size))
    arrays = {}
    for name, dtype, shape in header.pop("arrays"):
        count = int(np.prod(shape)) * np.dtype(dtype).itemsize
        arrays[name] = np.frombuffer(_read_exact(sock, count), dtype=dtype).reshape(shape)
    return header, arrays
