#!/usr/bin/env python3
import argparse
import statistics
import time

import numpy as np


def compute_cost(x, y, w, b):

    m = x.shape[0]

    f_wb = w * x + b

    cost = np.sum((f_wb - y) ** 2)

    total_cost = (1.0 / (2.0 * m)) * cost

    return total_cost


def build_benchmark_dataset(size):
    x = (np.arange(size, dtype=np.float64) % 1000) * 0.5
    y = 2.5 * x + 7.0
    return x, y


def run_benchmark(size, iterations, repeats):
    x, y = build_benchmark_dataset(size)
    w = 2.5
    b = 7.0

    compute_cost(x, y, w, b)  # warm-up

    ns_per_op_samples = []
    checksum = 0.0

    for _ in range(repeats):
        start_ns = time.perf_counter_ns()
        for _ in range(iterations):
            checksum += compute_cost(x, y, w, b)
        elapsed_ns = time.perf_counter_ns() - start_ns
        ns_per_op_samples.append(elapsed_ns / iterations)

    return ns_per_op_samples, checksum


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Python compute_cost implementation."
    )
    parser.add_argument("--size", type=int, default=10000, help="Dataset size")
    parser.add_argument(
        "--iterations", type=int, default=2000, help="Iterations per benchmark run"
    )
    parser.add_argument(
        "--repeats", type=int, default=5, help="How many benchmark runs to execute"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.size <= 0 or args.iterations <= 0 or args.repeats <= 0:
        raise ValueError("size, iterations, and repeats must all be positive integers")

    ns_per_op_samples, checksum = run_benchmark(
        args.size, args.iterations, args.repeats
    )

    print("Python benchmark (compute_cost)")
    print(f"dataset_size={args.size}")
    print(f"iterations_per_repeat={args.iterations}")
    print(f"repeats={args.repeats}")
    print(
        "ns_per_op_samples=" + ",".join(f"{sample:.2f}" for sample in ns_per_op_samples)
    )
    print(f"mean_ns_per_op={statistics.mean(ns_per_op_samples):.2f}")
    print(f"median_ns_per_op={statistics.median(ns_per_op_samples):.2f}")
    print(f"checksum={checksum:.6f}")


if __name__ == "__main__":
    main()
