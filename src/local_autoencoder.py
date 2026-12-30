"""
Автоэнкодер для локальных аномалий — вторая модель рядом с Isolation Forest.

Идея: небольшая нейросеть учится восстанавливать вектор признаков блока (или сессии) через узкое «горлышко».
Обычные блоки восстанавливаются хорошо, необычные — плохо, поэтому ошибка восстановления служит оценкой аномальности.
Преимущество перед Isolation Forest: по ошибке отдельных признаков видно, что именно в блоке не похоже на обычное.

Реализация на scikit-learn (MLPRegressor с входом = выходом), PyTorch не нужен.

Использование (см. notebooks/08_autoencoder.ipynb):
    z = robust_scale(x) # признаки -> отклонения от медианы в единицах MAD, обрезка +-10
    model = fit_autoencoder(z, hidden=(32, 12, 32))
    err = reconstruction_error(model, z) # оценка аномальности для каждой строки
    ae_top_features(model, z, cols, rows) # признаки с наибольшей ошибкой в выбранных строках
"""

import warnings

import numpy as np

from common import robust_z


def robust_scale(x: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Каждый признак -> (значение - медиана) / MAD, обрезка до +-clip. Без масштабирования ошибка восстановления
    определялась бы признаками с большим числовым диапазоном, а редкие выбросы тянули бы обучение на себя."""
    return np.column_stack([np.clip(robust_z(x[:, j]), -clip, clip) for j in range(x.shape[1])]).astype(np.float32)


def fit_autoencoder(z: np.ndarray, hidden: tuple[int, ...] = (32, 12, 32), max_iter: int = 30,
                    fit_rows: int = 300_000, seed: int = 0, batch_size: int = 4096):
    """Обучает автоэнкодер на случайной подвыборке строк. Возвращает обученную модель (атрибут loss_curve_ — кривая обучения)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(z), size=min(len(z), fit_rows), replace=False)
    model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam", batch_size=batch_size,
                         learning_rate_init=1e-3, max_iter=max_iter, tol=1e-4, n_iter_no_change=5, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(z[idx], z[idx])
    return model


def reconstruction_error(model, z: np.ndarray, batch: int = 200_000) -> np.ndarray:
    """Средний квадрат ошибки восстановления по признакам для каждой строки (больше = аномальнее)."""
    out = np.empty(len(z), dtype=np.float32)
    for i in range(0, len(z), batch):
        zb = z[i:i + batch]
        out[i:i + batch] = ((zb - model.predict(zb)) ** 2).mean(1)
    return out


def ae_top_features(model, z: np.ndarray, cols: list[str], rows: np.ndarray, k: int = 3) -> list[str]:
    """Для выбранных строк: признаки с наибольшей ошибкой восстановления и их доля в общей ошибке строки."""
    res = []
    zr = z[rows]
    se = (zr - model.predict(zr)) ** 2
    for r in range(len(rows)):
        tot = se[r].sum() + 1e-12
        top = np.argsort(-se[r])[:k]
        res.append(", ".join(f"{cols[j]}({se[r, j] / tot:.0%})" for j in top))
    return res
