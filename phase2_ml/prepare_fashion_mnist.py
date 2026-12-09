"""Download Fashion-MNIST once from GitHub and save fixed stratified splits.

Splits (saved with seed=42 so every baseline, learner, and confirmation run uses
the exact same data):
  - 50,000 stratified training samples (from official 60k train)
  - 10,000 stratified validation samples (used as ytopt objective)
  - 10,000 official test samples (NEVER touched during tuning; confirmation only)
"""

import argparse
import gzip
import os
import struct
import urllib.request
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

BASE_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def download_files(data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    for fname in FILES:
        dest = os.path.join(data_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"Cached: {dest}")
            continue
        url = f"{BASE_URL}/{fname}"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  saved {os.path.getsize(dest)} bytes")


def read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad image magic {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows * cols).astype(np.float32) / 255.0


def read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad label magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description="Prepare fixed Fashion-MNIST splits")
    parser.add_argument(
        "--data-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/data"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    download_files(args.data_dir)

    X_full = read_idx_images(os.path.join(args.data_dir, FILES[0]))
    y_full = read_idx_labels(os.path.join(args.data_dir, FILES[1]))
    X_test = read_idx_images(os.path.join(args.data_dir, FILES[2]))
    y_test = read_idx_labels(os.path.join(args.data_dir, FILES[3]))

    assert X_full.shape == (60000, 784) and y_full.shape == (60000,)
    assert X_test.shape == (10000, 784) and y_test.shape == (10000,)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=10000, random_state=args.seed)
    train_idx, val_idx = next(sss.split(X_full, y_full))

    X_train, y_train = X_full[train_idx], y_full[train_idx]
    X_val, y_val = X_full[val_idx], y_full[val_idx]

    # Standardize using ONLY training split statistics (zero validation/test leakage)
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    out_npz = os.path.join(args.data_dir, "fashion_mnist_splits.npz")
    np.savez(
        out_npz,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_idx=train_idx,
        val_idx=val_idx,
    )
    print(f"Saved {out_npz}:")
    print(f"  X_train={X_train.shape} classes={np.bincount(y_train).tolist()}")
    print(f"  X_val  ={X_val.shape} classes={np.bincount(y_val).tolist()}")
    print(f"  X_test ={X_test.shape} classes={np.bincount(y_test).tolist()}")


if __name__ == "__main__":
    main()
