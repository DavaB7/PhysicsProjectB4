import numpy as np


def dft(x: np.ndarray) -> np.ndarray:
    """Собственное прямое дискретное преобразование Фурье (по определению)."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[0]
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    w = np.exp(-2j * np.pi * k * m / n)
    return w @ x


def idft(X: np.ndarray) -> np.ndarray:
    """Собственное обратное дискретное преобразование Фурье (по определению)."""
    X = np.asarray(X, dtype=np.complex128)
    n = X.shape[0]
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    w_inv = np.exp(2j * np.pi * k * m / n) / n
    return w_inv @ X