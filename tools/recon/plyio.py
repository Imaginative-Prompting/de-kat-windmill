"""Read/write the binary PLYs COLMAP fusion writes (x y z nx ny nz red green blue) and its .vis sidecar."""
import struct
from pathlib import Path

import numpy as np

_T = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4", "uint": "u4",
      "int32": "i4", "uint32": "u4", "short": "i2", "ushort": "u2"}


def read_ply(path):
    raw = Path(path).read_bytes()
    i = raw.index(b"end_header")
    end = i + len(b"end_header") + (2 if raw[i + 10:i + 12] == b"\r\n" else 1)  # COLMAP on Windows writes CRLF
    head = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in head:
        raise ValueError(f"{path}: only binary little-endian PLY")
    n, props, lists, in_vertex = 0, [], [], False
    for line in head:
        w = line.split()
        if w[:2] == ["element", "vertex"]:
            n, in_vertex = int(w[2]), True
        elif w[:1] == ["element"]:
            in_vertex = False
        elif w[:2] == ["property", "list"] and in_vertex:
            lists.append((w[4], "<" + _T[w[2]], "<" + _T[w[3]]))
        elif w[:1] == ["property"] and in_vertex:
            if lists:
                raise ValueError("scalar property after a list property")
            props.append((w[2], "<" + _T[w[1]]))
    if not lists:
        arr = np.frombuffer(raw, dtype=np.dtype(props), count=n, offset=end)
        return {k: arr[k] for k, _ in props}
    # OpenMVS: scalars then per-vertex lists (view_indices, view_weights); walk the records
    sdt = np.dtype(props)
    out = {k: np.empty(n, sdt[k]) for k, _ in props}
    lst = {name: [None] * n for name, _, _ in lists}
    off, mv = end, memoryview(raw)
    cnt_dt = [(name, np.dtype(c), np.dtype(v)) for name, c, v in lists]
    for i in range(n):
        rec = np.frombuffer(mv, sdt, 1, off)[0]
        for k, _ in props:
            out[k][i] = rec[k]
        off += sdt.itemsize
        for name, cdt, vdt in cnt_dt:
            c = int(np.frombuffer(mv, cdt, 1, off)[0]); off += cdt.itemsize
            lst[name][i] = np.frombuffer(mv, vdt, c, off); off += c * vdt.itemsize
    out.update(lst)
    return out


def read_vis(path):
    """COLMAP fused.ply.vis: uint64 n, then per point uint32 count + count uint32 image indices."""
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<Q", raw, 0)[0]
    u = np.frombuffer(raw, dtype="<u4", offset=8)
    counts = np.empty(n, np.int32)
    idx, off = [], 0
    for i in range(n):
        c = u[off]; counts[i] = c; idx.append(u[off + 1: off + 1 + c]); off += 1 + c
    return counts, idx


def write_ply(path, cols):
    """cols: ordered dict name -> 1-D array (float32/float64/uint8/int32/uint16)."""
    names = {np.dtype("f4"): "float", np.dtype("f8"): "double", np.dtype("u1"): "uchar", np.dtype("i4"): "int",
             np.dtype("u2"): "ushort", np.dtype("u4"): "uint"}
    n = len(next(iter(cols.values())))
    dt = np.dtype([(k, np.asarray(v).dtype.newbyteorder("<")) for k, v in cols.items()])
    arr = np.empty(n, dt)
    for k, v in cols.items():
        arr[k] = v
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property {names[np.asarray(v).dtype]} {k}" for k, v in cols.items()] + ["end_header", ""]
    Path(path).write_bytes("\n".join(head).encode("ascii") + arr.tobytes())
