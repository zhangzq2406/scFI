import numpy as np


def evaluate_stage2_on_holdout(X_input, X_truth, holdout_mask, X_imp):
    """
    X_input: 实际输入给模型的矩阵（holdout 位置已置0）
    X_truth: 原始观测矩阵
    holdout_mask: 人工隐藏的位置
    X_imp: 插补结果
    """
    hold = holdout_mask.astype(bool)
    n_eval = int(hold.sum())
    if n_eval == 0:
        return {'n_eval': 0, 'MAE': np.nan, 'MSE': np.nan}

    diff = X_imp[hold].astype(np.float32) - X_truth[hold].astype(np.float32)
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))

    return {
        'n_eval': n_eval,
        'MAE': mae,
        'MSE': mse,
    }