"""Isolated single-trial MLPClassifier training worker for Fashion-MNIST.

Intended to be invoked as a fresh subprocess with OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, and NUMEXPR_NUM_THREADS already set in
the environment before NumPy/OpenBLAS initializes.
"""

import argparse
import json
import os
import time
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODEL_SIZES = {
    "64": (64,),
    "128": (128,),
    "256": (256,),
    "128_64": (128, 64),
    "256_128": (256, 128),
}


def main():
    parser = argparse.ArgumentParser(description="Train one Fashion-MNIST MLP trial")
    parser.add_argument("--data-npz", required=True)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-size", default="128", choices=list(MODEL_SIZES.keys()))
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--activation", default="relu", choices=["relu", "tanh"])
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-test", action="store_true", help="ONLY set during final confirmation")
    args = parser.parse_args()

    data = np.load(args.data_npz)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    if args.data_fraction < 0.999:
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=args.data_fraction, random_state=args.seed
        )
        sub_idx, _ = next(sss.split(X_train, y_train))
        X_tr, y_tr = X_train[sub_idx], y_train[sub_idx]
    else:
        X_tr, y_tr = X_train, y_train

    clf = MLPClassifier(
        hidden_layer_sizes=MODEL_SIZES[args.model_size],
        activation=args.activation,
        solver="adam",
        alpha=args.alpha,
        batch_size=args.batch_size,
        learning_rate_init=args.lr,
        max_iter=args.max_iter,
        early_stopping=False,
        shuffle=True,
        random_state=args.seed,
        n_iter_no_change=args.max_iter,
    )

    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_time_s = time.perf_counter() - t0

    val_acc = float(clf.score(X_val, y_val))
    val_error = 1.0 - val_acc

    result = {
        "valid": 1,
        "val_error": round(val_error, 6),
        "val_acc": round(val_acc, 6),
        "train_time_s": round(train_time_s, 4),
        "n_iter": int(clf.n_iter_),
        "n_train_samples": int(len(y_tr)),
        "final_loss": round(float(clf.loss_), 6),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
    }

    if args.eval_test:
        X_test = data["X_test"]
        y_test = data["y_test"]
        test_acc = float(clf.score(X_test, y_test))
        result["test_acc"] = round(test_acc, 6)
        result["test_error"] = round(1.0 - test_acc, 6)

    print("RESULT_JSON:" + json.dumps(result))


if __name__ == "__main__":
    main()
