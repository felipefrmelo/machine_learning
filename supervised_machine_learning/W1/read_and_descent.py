import argparse
import numpy as np


def load_csv(path: str):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def compute_cost(x, y, w, b):
    m = len(x)
    predictions = w * x + b
    return np.sum((predictions - y) ** 2) / (2 * m)


def compute_gradient(x, y, w, b):
    m = len(x)
    predictions = w * x + b
    errors = predictions - y
    dj_dw = np.dot(errors, x) / m
    dj_db = np.sum(errors) / m
    return dj_dw, dj_db


def gradient_descent(x, y, alpha=1e-4, max_iter=10_000):
    w, b = 0.0, 0.0

    for i in range(max_iter):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db

        if (i + 1) % 1000 == 0:
            cost = compute_cost(x, y, w, b)
            print(f"iter {i+1:6d}  cost={cost:.4f}  w={w:.6f}  b={b:.6f}")

    return w, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="Path to CSV dataset")
    args = parser.parse_args()

    x, y = load_csv(args.file)
    print(f"Loaded {len(x)} samples from {args.file}")

    w, b = gradient_descent(x, y, alpha=1e-4, max_iter=10_000)

    print(f"\nFinal: w={w:.6f}  b={b:.6f}  cost={compute_cost(x, y, w, b):.4f}")
