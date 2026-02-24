import numpy as np
import pytest


def compute_cost(x, y, w, b):

    m = x.shape[0]

    cost = np.sum((f_wb(x, w, b) - y) ** 2)

    total_cost = (1.0 / (2.0 * m)) * cost

    return total_cost


x_train = np.array([1.0, 2.0])  # features
y_train = np.array([300.0, 500.0])  # target value


def f_wb(x, w, b):
    return w * x + b


def compute_gradient(x, y, w, b):

    m = x.shape[0]

    dj_dw = (1 / m) * np.sum((f_wb(x, w, b) - y) * x)
    dj_db = (1 / m) * np.sum((f_wb(x, w, b) - y))

    return dj_dw, dj_db


def compute_gradient_descent(x, y):

    cost = 0

    w = 0
    b = 0

    delta = 1e-2

    tol = 1e-6
    for i in range(100000):
        dj_dw, dj_db = compute_gradient(x, y, w, b)

        w = w - delta * dj_dw
        b = b - delta * dj_db

        cost = compute_cost(x, y, w, b)

        if cost <= tol:
            print(f"w = {w} , b = {b}")
            print(f"cost = {cost}")
            break

    return w, b


def test_compute_cost():

    w = 200
    b = 100
    computed_cost = compute_cost(x_train, y_train, w, b)
    assert np.isclose(computed_cost, 0.0), (
        f"Expected cost to be close to 0.0, but got {computed_cost}"
    )


@pytest.mark.parametrize(
    "w, b, expected_cost",
    [
        (200, 100, 0.0),
        (150, 50, 8125.0),
        (250, 150, 8125.0),
        (0, 0, 85000.0),
    ],
)
def test_compute_cost_parametrized(w, b, expected_cost):
    computed_cost = compute_cost(x_train, y_train, w, b)
    assert np.isclose(computed_cost, expected_cost), (
        f"Expected cost to be close to {expected_cost}, but got {computed_cost}"
    )


def test_compute_gradient_descent():

    w, b = compute_gradient_descent(x_train, y_train)

    assert np.isclose(w, 200.0, atol=1e-2), (
        f"Expected w to be close to 200.0, but got {w}"
    )
    assert np.isclose(b, 100.0, atol=1e-2), (
        f"Expected b to be close to 100.0, but got {b}"
    )
