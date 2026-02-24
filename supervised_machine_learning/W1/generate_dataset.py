import numpy as np
import os

W_TRUE = 2.5
B_TRUE = 7.0
SIGMA = 5.0
N = 10_000
OUTPUT = "dataset_10000.csv"

np.random.seed(42)

x = np.linspace(0, 100, N)
noise = np.random.normal(0, SIGMA, N)
y = W_TRUE * x + B_TRUE + noise

out_path = os.path.join(os.path.dirname(__file__), OUTPUT)
header = "x,y"
np.savetxt(out_path, np.column_stack([x, y]), delimiter=",", header=header, comments="")

print(f"w_true = {W_TRUE}, b_true = {B_TRUE}, sigma = {SIGMA}")
print(f"Generated {N} samples -> {out_path}")
