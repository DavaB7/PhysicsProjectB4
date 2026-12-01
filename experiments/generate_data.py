import time
from pathlib import Path
import numpy as np

from src.physics.quarter_car import QuarterCarParams
from src.physics.dataset_generator import verify_fast_simulator, generate_dataset_split

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def print_rejection_stats(stats: dict[str, dict[str, int]]) -> None:
    print("\n--- Статистика отбраковки проездов из-за отрыва колеса N(t) < 0 ---")
    print("По диапазонам скорости:")
    for k, (total, rej) in stats["speed_bins"].items():
        pct = (100.0 * rej / total) if total > 0 else 0.0
        print(f"  {k:8s} км/ч: отбраковано {rej:4d} из {total:4d} ({pct:5.1f}%)")
    print("По глубине ямы:")
    for k, (total, rej) in stats["depth_bins"].items():
        pct = (100.0 * rej / total) if total > 0 else 0.0
        print(f"  {k:10s}:   отбраковано {rej:4d} из {total:4d} ({pct:5.1f}%)")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    params = QuarterCarParams()

    verify_fast_simulator(params, n_checks=30)

    t0 = time.perf_counter()
    print("\nГенерация основного датасета (10 000 проездов по 200 м)...", flush=True)
    train_data, train_stats = generate_dataset_split(
        n_accepted=7000, params=params, speed_kmh_range=(30.0, 60.0), seed=10
    )
    print(f"  [1/3] train (7000) готов ({time.perf_counter() - t0:.2f} с)", flush=True)

    val_data, _ = generate_dataset_split(
        n_accepted=1500, params=params, speed_kmh_range=(30.0, 60.0), seed=20
    )
    print(f"  [2/3] val   (1500) готов ({time.perf_counter() - t0:.2f} с)", flush=True)

    test_data, _ = generate_dataset_split(
        n_accepted=1500, params=params, speed_kmh_range=(30.0, 60.0), seed=30
    )
    gen_time = time.perf_counter() - t0
    print(f"  [3/3] test  (1500) готов. Итого: {gen_time:.2f} с.", flush=True)
    print_rejection_stats(train_stats)

    np.savez(
        DATA_DIR / "main_dataset.npz",
        **{f"train_{k}": v for k, v in train_data.items()},
        **{f"val_{k}": v for k, v in val_data.items()},
        **{f"test_{k}": v for k, v in test_data.items()},
        gen_time_sec=np.array([gen_time]),
    )

    print("\nГенерация наборов для испытаний на обобщение и ошибку модели...", flush=True)
    t_ood = time.perf_counter()
    ood_trap, _ = generate_dataset_split(
        n_accepted=500, params=params, speed_kmh_range=(30.0, 60.0), pothole_kind="pothole_trap", seed=40
    )
    ood_clean, _ = generate_dataset_split(
        n_accepted=500, params=params, speed_kmh_range=(30.0, 60.0), include_potholes=False, seed=50
    )
    ood_fast, _ = generate_dataset_split(
        n_accepted=500, params=params, speed_kmh_range=(75.0, 85.0), seed=60
    )
    other_car = QuarterCarParams(
        m_s=params.m_s, m_u=params.m_u, k_s=params.k_s * 1.2, c_s=params.c_s * 1.2, k_t=params.k_t
    )
    ood_car, _ = generate_dataset_split(
        n_accepted=500, params=other_car, speed_kmh_range=(30.0, 60.0), seed=70
    )
    ood_nonlin, _ = generate_dataset_split(
        n_accepted=300, params=params, speed_kmh_range=(30.0, 60.0), nonlinear_damper=True, seed=80
    )

    np.savez(
        DATA_DIR / "ood_tests.npz",
        **{f"trap_{k}": v for k, v in ood_trap.items()},
        **{f"clean_{k}": v for k, v in ood_clean.items()},
        **{f"fast_{k}": v for k, v in ood_fast.items()},
        **{f"car_{k}": v for k, v in ood_car.items()},
        **{f"nonlin_{k}": v for k, v in ood_nonlin.items()},
    )
    print(f"Все OOD-датасеты сохранены за {time.perf_counter() - t_ood:.2f} с в {DATA_DIR}.")


if __name__ == "__main__":
    main()