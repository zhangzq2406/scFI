from __future__ import annotations
import numpy as np


def evaluate_stage2_on_true_dropout(
    X_obs: np.ndarray,
    X_nb: np.ndarray,
    true_dropout_mask: np.ndarray,
    X_imputed: np.ndarray,
) -> dict:
    """
    只在“真正的 dropout 位置”评估 Stage2：
      positions = (true_dropout_mask==1) & (X_obs==0)

    X_obs: 观测矩阵（含dropout后的0）
    X_nb:  dropout前真值（NB采样得到的真表达）
    true_dropout_mask: D (1表示dropout)
    X_imputed: Stage2 输出（只改 mask 位置也行）

    返回 MAE/MSE + n_eval
    """
    X_obs = np.asarray(X_obs)
    X_nb = np.asarray(X_nb)
    D = np.asarray(true_dropout_mask).astype(bool)
    X_imp = np.asarray(X_imputed)

    pos = D & (X_obs == 0)
    n = int(pos.sum())
    if n == 0:
        return {"n_eval": 0, "MAE": float("nan"), "MSE": float("nan")}

    diff = (X_imp[pos].astype(np.float32) - X_nb[pos].astype(np.float32))
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    return {"n_eval": n, "MAE": mae, "MSE": mse}