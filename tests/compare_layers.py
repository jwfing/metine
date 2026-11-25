import sys

import numpy as np

MAGIC = 0x444C354D


def read_dump(path):
    raw = np.fromfile(path, dtype=np.uint32, count=3)
    if raw[0] != MAGIC:
        raise SystemExit(f"{path}: bad layer dump magic")
    return np.fromfile(path, dtype=np.float32, offset=12).reshape(int(raw[1]), int(raw[2]))


def write_dump(path, rows):
    rows = np.asarray(rows, dtype=np.float32)
    with open(path, "wb") as f:
        np.array([MAGIC, rows.shape[0], rows.shape[1]], dtype=np.uint32).tofile(f)
        rows.tofile(f)


def compare(a, b, tol):
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch {a.shape} vs {b.shape}")
    first_bad = None
    for i in range(a.shape[0]):
        rel = float(np.max(np.abs(a[i] - b[i])) / max(float(np.max(np.abs(b[i]))), 1e-30))
        print(f"row {i:3d} rel_err={rel:.3g}")
        if (not np.isfinite(rel) or rel > tol) and first_bad is None:
            first_bad = i
    print("first row over tolerance:", first_bad)
    return first_bad


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: compare_layers.py <dump_a> <dump_b> <tol>")
    sys.exit(0 if compare(read_dump(sys.argv[1]), read_dump(sys.argv[2]), float(sys.argv[3])) is None else 1)
