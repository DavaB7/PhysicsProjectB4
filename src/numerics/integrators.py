from typing import Callable
import numpy as np


def rk4_integrate(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """
    Классический метод Рунге-Кутты 4-го порядка на заданной сетке времени.
    rhs(t, y) возвращает вектор производных dy/dt.
    """
    n_steps = len(t_grid)
    y = np.zeros((n_steps, len(y0)), dtype=np.float64)
    y[0] = y0

    for i in range(n_steps - 1):
        t = t_grid[i]
        h = t_grid[i + 1] - t
        yi = y[i]

        k1 = rhs(t, yi)
        k2 = rhs(t + 0.5 * h, yi + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, yi + 0.5 * h * k2)
        k4 = rhs(t + h, yi + h * k3)

        y[i + 1] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return y


def simpson_integrate(values: np.ndarray, dx: float) -> float:
    """
    Составная квадратурная формула Симпсона 4-го порядка точности.
    Если число интервалов нечётное, последний интервал добирается трапецией.
    """
    n = len(values) - 1
    if n < 2:
        return float(0.5 * dx * (values[0] + values[-1]))

    if n % 2 == 0:
        s = values[0] + values[-1] + 4.0 * np.sum(values[1:-1:2]) + 2.0 * np.sum(values[2:-2:2])
        return float((dx / 3.0) * s)
    else:
        s_even = (
            values[0]
            + values[-2]
            + 4.0 * np.sum(values[1:-2:2])
            + 2.0 * np.sum(values[2:-3:2])
        )
        trap_last = 0.5 * dx * (values[-2] + values[-1])
        return float((dx / 3.0) * s_even + trap_last)