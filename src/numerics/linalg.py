import numpy as np


def cholesky_decompose(A: np.ndarray) -> np.ndarray:
    """
    Вычисляет нижнетреугольную матрицу L разложения Холецкого A = L @ L.T
    для симметричной положительно определённой матрицы A.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Матрица A должна быть квадратной.")

    n = A.shape[0]
    L = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i):
            s = np.dot(L[i, :j], L[j, :j])
            L[i, j] = (A[i, j] - s) / L[j, j]

        diag_val = A[i, i] - np.dot(L[i, :i], L[i, :i])
        if diag_val <= 0.0:
            raise np.linalg.LinAlgError(f"Матрица не является положительно определённой (шаг {i}, diag={diag_val:.2e}).")
        L[i, i] = np.sqrt(diag_val)

    return L


def cholesky_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Решает СЛАУ (L @ L.T) x = b через прямую и обратную подстановки.
    """
    n = L.shape[0]
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(L[i + 1 :, i], x[i + 1 :])) / L[i, i]

    return x