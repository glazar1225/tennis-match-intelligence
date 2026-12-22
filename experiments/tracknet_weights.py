"""Read only the pinned legacy TrackNet state dict, without importing checkpoint code."""

import hashlib
import io
import pickle
import struct
from collections import OrderedDict

import numpy as np

SHA256 = "c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076"


def tensor_spec(storage, offset, shape, strides, *_):
    if offset != 0:
        raise ValueError("Unexpected tensor offset")
    return storage, shape, strides


class _Metadata(pickle.Unpickler):
    # Legacy torch storage uses five metadata records followed by raw buffers.
    # No dynamic imports. Stub out torch constructors with plain descriptions.
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "<f4",
            ("torch", "LongStorage"): "<i8",
            ("torch._utils", "_rebuild_tensor_v2"): tensor_spec,
        }
        if (module, name) not in allowed:
            raise ValueError("Unexpected constructor in TrackNet metadata")
        return allowed[module, name]

    def persistent_load(self, pid):
        kind, dtype, key, _, count, view = pid
        if kind != "storage" or view is not None:
            raise ValueError("Unexpected storage layout")
        return key, np.dtype(dtype), count


def read_weights(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the pinned TrackNet tennis checkpoint")
    source = io.BytesIO(data)
    for _ in range(3):
        _Metadata(source).load()  # magic, protocol version, system info
    specs = _Metadata(source).load()
    keys = _Metadata(source).load()
    buffers = {key: (dtype, n) for (key, dtype, n), _, _ in specs.values()}
    arrays = {}
    for key in keys:
        dtype, count = buffers[key]
        if struct.unpack("<Q", source.read(8))[0] != count:
            raise ValueError("Incorrect storage length")
        arrays[key] = np.frombuffer(source.read(count * dtype.itemsize), dtype, count)
    if source.read(1):
        raise ValueError("Unconsumed checkpoint bytes")
    weights = {}
    for name, ((key, dtype, _), shape, strides) in specs.items():
        array = arrays[key].reshape(shape)
        if array.strides != tuple(i * dtype.itemsize for i in strides):
            raise ValueError(f"Unexpected strides for {name}")
        weights[name] = array.copy()
    return weights
