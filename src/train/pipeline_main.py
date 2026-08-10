from __future__ import annotations
import copy
import json
import os
import numpy as np

from src.train.stage1_train_main import train_stage1
from src.train.stage2_train_main import train_stage2
from src.inference.stage1_infer import infer_stage1_dropout_mask
from src.inference.stage1_infer_celltype import infer_celltype_dropout_mask
from src.inference.stage1_infer_structdet import infer_structural_dropout_mask
from src.inference.stage1_infer_scimpute import infer_scimpute_dropout_mask
from src.inference.stage1_eval_full import eval_mask_full_from_npz
from src.inference.stage1_report import run_stage1_evaluation
from src.inference.stage2_impute_cfm import stage2_impute_cfm
from src.inference.stage2_eval import evaluate_stage2_on_true_dropout
from src.inference.stage2_eval_real import evaluate_stage2_on_holdout

from src.utils.gpu_reserve import (
    maybe_reserve_transition_gpu_memory,
    maybe_release_transition_gpu_memory,
)

from src.inference.stage1_infer_scope import run_scope


METHOD_LABELS = {
    'zinb': 'zinb_posterior',
    'celltype': 'scFI-CTD',
    'structdet': 'structural_consistency_detector',
    'scope': 'scope_lr_detector',   # ⭐ 新增
    'scimpute': 'scFI-MMD',
    'precomputed': 'precomputed_stage1_mask',
}

def _resolve_stage1_artifacts_from_dir(stage1_dir: str, logger=None) -> dict:
    """
    从 stage1 输出目录中自动解析 stage2 所需的文件路径。

    支持的典型文件：
    - dropout_mask_sparse.npz
    - dropout_posterior_dense.npy

    兼容几种常见目录结构：
    1) 直接就是 stage1 方法目录
       e.g. results/experiments/predictions/stage1/methods/zinb
    2) 更上层目录中包含 infer / predictions / artifacts 子目录
    """
    if not stage1_dir:
        raise ValueError("stage1_dir is empty.")
    if not os.path.exists(stage1_dir):
        raise FileNotFoundError(f"stage1_dir not found: {stage1_dir}")
    if not os.path.isdir(stage1_dir):
        raise NotADirectoryError(f"stage1_dir is not a directory: {stage1_dir}")

    search_dirs = [
        stage1_dir,
        os.path.join(stage1_dir, "infer"),
        os.path.join(stage1_dir, "predictions"),
        os.path.join(stage1_dir, "artifacts"),
    ]
    search_dirs = [d for d in search_dirs if os.path.isdir(d)]

    mask_path = None
    dense_posterior_path = None

    # 1) 优先按你当前工程真实文件名找
    preferred_mask_names = [
        "dropout_mask_sparse.npz",
        "dropout_mask_sparse_celltype_rule.npz",
        "stage1_mask.npz",
        "mask_sparse.npz",
    ]
    preferred_dense_names = [
        "dropout_posterior_dense.npy",
        "dropout_posterior_dense_celltype_rule.npy",
        "dense_posterior.npy",
        "posterior.npy",
    ]

    for d in search_dirs:
        for fn in preferred_mask_names:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                mask_path = p
                break
        if mask_path is not None:
            break

    for d in search_dirs:
        for fn in preferred_dense_names:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                dense_posterior_path = p
                break
        if dense_posterior_path is not None:
            break

    # 2) 如果还没找到 mask，兜底扫描 npz
    if mask_path is None:
        npz_candidates = []
        for d in search_dirs:
            for fn in os.listdir(d):
                if fn.endswith(".npz"):
                    npz_candidates.append(os.path.join(d, fn))

        # 优先名字中带 mask / dropout
        ranked = sorted(
            npz_candidates,
            key=lambda p: (
                ("mask" not in os.path.basename(p).lower()),
                ("dropout" not in os.path.basename(p).lower()),
                os.path.basename(p).lower(),
            )
        )

        for p in ranked:
            try:
                arr = np.load(p, allow_pickle=True)
                keys = set(arr.files)
                if {"cell", "gene"}.issubset(keys):
                    mask_path = p
                    break
            except Exception:
                continue

    # 3) 如果还没找到 dense posterior，兜底扫描 npy
    if dense_posterior_path is None:
        npy_candidates = []
        for d in search_dirs:
            for fn in os.listdir(d):
                if fn.endswith(".npy"):
                    npy_candidates.append(os.path.join(d, fn))

        ranked = sorted(
            npy_candidates,
            key=lambda p: (
                ("posterior" not in os.path.basename(p).lower()),
                ("dense" not in os.path.basename(p).lower()),
                os.path.basename(p).lower(),
            )
        )

        for p in ranked:
            try:
                arr = np.load(p, mmap_mode="r")
                if arr.ndim == 2:
                    dense_posterior_path = p
                    break
            except Exception:
                continue

    if mask_path is None:
        raise FileNotFoundError(
            f"Cannot find valid Stage1 sparse mask (.npz) under: {stage1_dir}"
        )

    if logger:
        logger.info(f"[Stage1][ResolveDir] mask_path={mask_path}")
        if dense_posterior_path:
            logger.info(f"[Stage1][ResolveDir] dense_posterior_path={dense_posterior_path}")
        else:
            logger.info("[Stage1][ResolveDir] dense posterior not found, Stage2 will continue without it.")

    return {
        "mask_path": mask_path,
        "dense_posterior_path": dense_posterior_path,
    }




def _set_dataset_dropout_posterior(dataset, posterior: np.ndarray | None):
    if hasattr(dataset, 'set_dropout_posterior'):
        dataset.set_dropout_posterior(posterior)
    else:
        dataset.dropout_posterior = posterior


def _load_stage1_posterior_arrays(stage1_results: dict, dataset, logger=None) -> dict:
    candidates = stage1_results.get('stage1_candidates', {}) or {}
    n = getattr(dataset, 'n_cells', None) or len(dataset)
    g = getattr(dataset, 'n_genes', None)
    arrays = {}
    for name, item in candidates.items():
        res = item.get('results') if item else None
        if not res:
            continue
        dense_path = res.get('dense_posterior_path')
        if not dense_path or (not os.path.exists(dense_path)):
            continue
        arr = np.asarray(np.load(dense_path), dtype=np.float32)
        if g is None:
            g = arr.shape[1]
        if arr.shape != (n, g):
            raise ValueError(f'Stage2 training posterior shape mismatch for {name}: {arr.shape} vs {(n, g)}')
        arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        arrays[name] = arr
    if logger and arrays:
        logger.info(f"[Stage2][TrainPosterior] loaded dense posterior arrays for methods={list(arrays.keys())}")
    return arrays


def _attach_stage2_training_posterior(cfg: dict, dataset, stage1_results: dict, logger=None):
    train_cfg = cfg.get('stage2', {}).get('train', {})
    source = str(train_cfg.get('posterior_target_source', 'max')).lower()
    candidates = stage1_results.get('stage1_candidates', {}) or {}
    selected_method = (stage1_results.get('stage1_compare', {}) or {}).get('selected_method')
    posterior_map = _load_stage1_posterior_arrays(stage1_results, dataset, logger=None)
    arrays = []
    used_names = []
    for name, arr in posterior_map.items():
        if source == 'selected' and name != selected_method:
            continue
        if source in {'zinb', 'celltype', 'structdet', 'scope', 'scimpute'} and name != source:
            continue
        if candidates.get(name, {}).get('results') is None:
            continue
        arrays.append(arr)
        used_names.append(name)
    if not arrays:
        _set_dataset_dropout_posterior(dataset, None)
        if logger:
            logger.info('[Stage2][TrainPosterior] no dense posterior attached; fallback to random nonzero masking.')
        return None

    if source == 'mean':
        merged = np.mean(np.stack(arrays, axis=0), axis=0)
    elif source == 'selected' or source in {'zinb', 'celltype', 'structdet', 'scope', 'scimpute'}:
        merged = arrays[0]
    else:
        merged = np.max(np.stack(arrays, axis=0), axis=0)
    merged = np.clip(np.nan_to_num(merged, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    _set_dataset_dropout_posterior(dataset, merged)
    if logger:
        logger.info(f"[Stage2][TrainPosterior] attached dense posterior source={source} methods={used_names} mean={float(merged.mean()):.6f} p95={float(np.quantile(merged, 0.95)):.6f}")
    return merged


def _export_missing_stage2_candidates(cfg: dict, dataset, stage2_models, stage1_results: dict, existing_outputs: dict, logger=None):
    candidates = stage1_results.get('stage1_candidates', {}) or {}
    multi_outputs = dict(existing_outputs or {})
    for name, item in candidates.items():
        if item.get('results') is None or name in multi_outputs:
            continue
        out = _run_stage2_for_candidate(stage2_models, dataset, cfg['stage2'], name, item['results'], logger=logger)
        multi_outputs[name] = out
    return multi_outputs
def _save_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _metric_lookup(metrics: dict | None, key: str, default: float = -np.inf) -> float:
    if not metrics:
        return float(default)
    alias_map = {
        'dropout_mse': 'MSE',
        'dropout_mae': 'MAE',
        'holdout_mse': 'MSE',
        'holdout_mae': 'MAE',
        'mse': 'MSE',
        'mae': 'MAE',
        'f1': 'F1',
    }
    key_norm = str(key).strip().lower()
    target_key = alias_map.get(key_norm, key)
    if target_key in metrics:
        return float(metrics[target_key])
    if key in metrics:
        return float(metrics[key])
    for k, v in metrics.items():
        lk = str(k).strip().lower()
        if lk == key_norm or lk == str(target_key).strip().lower():
            return float(v)
    return float(default)


def _build_stage1_eval_context(dataset):
    X = np.asarray(dataset.X)
    true_mask = getattr(dataset, 'true_dropout_mask', None)
    if true_mask is not None:
        return {
            'mode': 'synthetic_true_dropout',
            'X_eval': X,
            'true_mask': np.asarray(true_mask),
            'metric_name': 'synthetic_true_dropout',
        }
    holdout_mask = getattr(dataset, 'eval_holdout_mask', None)
    if holdout_mask is not None:
        return {
            'mode': 'real_holdout_proxy',
            'X_eval': X,
            'true_mask': np.asarray(holdout_mask),
            'metric_name': 'real_holdout_proxy',
        }
    return None


def _eval_stage1_candidate(mask_path: str, eval_ctx: dict):
    return eval_mask_full_from_npz(eval_ctx['X_eval'], mask_path, eval_ctx['true_mask'])


def _count_sparse_mask_entries(mask_path: str) -> int:
    arr = np.load(mask_path, allow_pickle=True)
    if 'cell' not in arr or 'gene' not in arr:
        raise ValueError(f"Invalid sparse mask format: {mask_path}")
    return int(len(arr['cell']))


def _unsupervised_stage1_fallback_score(mask_path: str, dataset) -> float:
    """Fallback score when no truth/holdout mask is available.

    We prefer candidate masks with reasonable sparsity instead of degenerate all-zero/all-one outputs.
    The score is the negative absolute gap between predicted positive ratio and observed zero ratio.
    Higher is better.
    """
    X = np.asarray(dataset.X)
    target_zero_ratio = float((X == 0).mean())
    n_entries = _count_sparse_mask_entries(mask_path)
    pred_ratio = n_entries / float(X.shape[0] * X.shape[1])
    return -abs(pred_ratio - target_zero_ratio)


def _build_stage2_eval(dataset):
    X = np.asarray(dataset.X)
    true_mask = getattr(dataset, 'true_dropout_mask', None)
    if true_mask is not None:
        return {
            'mode': 'synthetic_true_dropout',
            'X_input': X,
            'x_nb': getattr(dataset, 'x_nb', None),
            'true_dropout_mask': np.asarray(true_mask),
        }
    holdout_mask = getattr(dataset, 'eval_holdout_mask', None)
    eval_truth = getattr(dataset, 'eval_truth', None)
    if holdout_mask is not None and eval_truth is not None:
        return {
            'mode': 'real_holdout',
            'X_input': X,
            'eval_truth': np.asarray(eval_truth),
            'eval_holdout_mask': np.asarray(holdout_mask),
        }
    return None


def _eval_stage2_candidate(stage2_outputs: dict, eval_ctx: dict):
    X_imp = np.load(stage2_outputs['imputed_path'])
    if eval_ctx['mode'] == 'synthetic_true_dropout':
        return evaluate_stage2_on_true_dropout(
            eval_ctx['X_input'],
            eval_ctx['x_nb'],
            eval_ctx['true_dropout_mask'],
            X_imp,
        )
    if eval_ctx['mode'] == 'real_holdout':
        return evaluate_stage2_on_holdout(
            eval_ctx['X_input'],
            eval_ctx['eval_truth'],
            eval_ctx['eval_holdout_mask'],
            X_imp,
        )
    raise ValueError(f"Unknown stage2 eval mode: {eval_ctx['mode']}")

def _method_stage1_dir(cfg: dict, method_name: str) -> str:
    base_out_dir = cfg['stage1'].get('infer', {}).get('output_dir', 'results/experiments/predictions/stage1')
    return os.path.join(base_out_dir, 'methods', method_name)


def _method_stage2_dir(cfg: dict, method_name: str) -> str:
    base_out_dir = cfg['stage2'].get('output_dir', 'results/experiments/predictions/stage2')
    return os.path.join(base_out_dir, 'methods', method_name)


def _method_stage2_train_dir(cfg: dict, method_name: str) -> str:
    base_out_dir = cfg['stage2'].get('output_dir', 'results/experiments/predictions/stage2')
    return os.path.join(base_out_dir, 'train_models', method_name)


def _resolve_stage2_model(stage2_models, candidate_name: str | None):
    if isinstance(stage2_models, dict):
        if candidate_name in stage2_models:
            return stage2_models[candidate_name], candidate_name
        if 'shared' in stage2_models:
            return stage2_models['shared'], 'shared'
        if stage2_models:
            first_name = next(iter(stage2_models.keys()))
            return stage2_models[first_name], first_name
        raise RuntimeError('No trained Stage2 model is available.')
    return stage2_models, candidate_name or 'shared'


def _comparison_stage1_path(cfg: dict) -> str:
    base_out_dir = cfg['stage1'].get('infer', {}).get('output_dir', 'results/experiments/predictions/stage1')
    return os.path.join(base_out_dir, 'comparison.json')


def _comparison_stage2_path(cfg: dict) -> str:
    base_out_dir = cfg['stage2'].get('output_dir', 'results/experiments/predictions/stage2')
    return os.path.join(base_out_dir, 'comparison.json')


def _run_stage2_for_candidate(stage2_models, dataset, cfg_stage2: dict, candidate_name: str, candidate_res: dict, logger=None):
    stage2_model, trained_with = _resolve_stage2_model(stage2_models, candidate_name)
    cfg_local = copy.deepcopy(cfg_stage2)
    cfg_local['output_dir'] = _method_stage2_dir({'stage2': cfg_stage2}, candidate_name)
    out = stage2_impute_cfm(
        stage2_model,
        dataset,
        candidate_res['mask_path'],
        cfg_local,
        logger=logger,
        dense_posterior_path=candidate_res.get('dense_posterior_path'),
    )
    out['stage2_model_method'] = trained_with
    return out


def _stage1_compare_and_select(cfg: dict, dataset, model, logger=None):
    stage1_cfg = cfg['stage1']
    os.makedirs(stage1_cfg.get('infer', {}).get('output_dir', 'results/experiments/predictions/stage1'), exist_ok=True)

    candidates = {}

    infer_methods = stage1_cfg.get('infer', {}).get('methods', ['celltype', 'scimpute'])
    infer_methods = [str(x).lower() for x in infer_methods]

    if 'zinb' in infer_methods:
        zinb_cfg = copy.deepcopy(stage1_cfg)
        zinb_cfg.setdefault('infer', {})['output_dir'] = _method_stage1_dir(cfg, 'zinb')
        zinb_out = infer_stage1_dropout_mask(model, dataset, zinb_cfg, logger=logger)
        zinb_out['stage1_method'] = 'zinb_posterior'
        candidates['zinb'] = {'name': 'zinb', 'label': METHOD_LABELS['zinb'], 'results': zinb_out, 'available': True}

    cell_type_ids = getattr(dataset, 'cell_type_ids', None)
    if 'celltype' in infer_methods:
        if cell_type_ids is not None:
            cell_cfg = copy.deepcopy(stage1_cfg)
            cell_cfg.setdefault('infer', {})['output_dir'] = _method_stage1_dir(cfg, 'celltype')
            rule_out = infer_celltype_dropout_mask(dataset, cell_cfg, logger=logger)
            candidates['celltype'] = {'name': 'celltype', 'label': METHOD_LABELS['celltype'], 'results': rule_out, 'available': True}
        else:
            candidates['celltype'] = {'name': 'celltype', 'label': METHOD_LABELS['celltype'], 'results': None, 'available': False, 'unavailable_reason': 'missing_cell_type_ids'}

    if 'scimpute' in infer_methods:
        scimpute_cfg = copy.deepcopy(stage1_cfg)
        scimpute_cfg.setdefault('infer', {})['output_dir'] = _method_stage1_dir(cfg, 'scimpute')
        scimpute_out = infer_scimpute_dropout_mask(dataset, scimpute_cfg, logger=logger)
        candidates['scimpute'] = {'name': 'scimpute', 'label': METHOD_LABELS['scimpute'], 'results': scimpute_out, 'available': True}

    if 'structdet' in infer_methods:
        struct_cfg = copy.deepcopy(stage1_cfg)
        struct_cfg.setdefault('infer', {})['output_dir'] = _method_stage1_dir(cfg, 'structdet')
        struct_out = infer_structural_dropout_mask(dataset, struct_cfg, logger=logger)
        candidates['structdet'] = {'name': 'structdet', 'label': METHOD_LABELS['structdet'], 'results': struct_out, 'available': True}

    if 'scope' in infer_methods:
        scope_cfg = copy.deepcopy(stage1_cfg)
        scope_cfg.setdefault('infer', {})['output_dir'] = _method_stage1_dir(cfg, 'scope')

        X = np.asarray(dataset.X)
        truth_mask = getattr(dataset, 'true_dropout_mask', None)

        dense, mask = run_scope(
            X,
            cell_types=getattr(dataset, 'cell_type_ids', None),
            truth_mask=truth_mask,
            config=scope_cfg.get('infer', {}),
        )

        out_dir = scope_cfg['infer']['output_dir']
        os.makedirs(out_dir, exist_ok=True)

        dense_path = os.path.join(out_dir, 'dropout_posterior_dense.npy')
        mask_path = os.path.join(out_dir, 'dropout_mask_sparse.npz')

        np.save(dense_path, dense)

        cell_idx, gene_idx = np.where(mask > 0)
        np.savez(mask_path, cell=cell_idx.astype(np.int64), gene=gene_idx.astype(np.int64), N=np.int64(mask.shape[0]), G=np.int64(mask.shape[1]))

        scope_out = {'mask_path': mask_path, 'dense_posterior_path': dense_path, 'stage1_method': 'scope_lr_detector'}
        candidates['scope'] = {'name': 'scope', 'label': METHOD_LABELS['scope'], 'results': scope_out, 'available': True}

    stage1_eval_ctx = _build_stage1_eval_context(dataset)
    select_metric = str(stage1_cfg.get('infer', {}).get('compare_metric', 'F1'))
    fallback_order = [str(x).lower() for x in stage1_cfg.get('infer', {}).get('fallback_method_order', ['celltype', 'scimpute'])]

    comparison = {
        'metric': select_metric if stage1_eval_ctx is not None else 'unsupervised_fallback_score',
        'selection_mode': 'supervised' if stage1_eval_ctx is not None else 'unsupervised_fallback',
        'candidates': {},
        'selected_method': None,
    }

    best_name = None
    best_score = -np.inf

    for name, item in candidates.items():
        record = {'available': item.get('available', False)}
        if not item.get('available', False):
            if item.get('unavailable_reason') is not None:
                record['unavailable_reason'] = item['unavailable_reason']
            comparison['candidates'][name] = record
            continue

        if item.get('results') is None:
            record['available'] = False
            record['unavailable_reason'] = 'missing_results'
            comparison['candidates'][name] = record
            continue

        try:
            if stage1_eval_ctx is not None:
                metrics = _eval_stage1_candidate(item['results']['mask_path'], stage1_eval_ctx)
                score = metrics.get(select_metric, -np.inf)
                record['metrics'] = metrics
                record['score'] = score
            else:
                score = _unsupervised_stage1_fallback_score(item['results']['mask_path'], dataset)
                record['score'] = score
                record['notes'] = 'No ground-truth/holdout mask available; used sparsity-based fallback score.'
        except Exception as e:
            record['available'] = False
            record['error'] = str(e)
            comparison['candidates'][name] = record
            continue

        if score > best_score:
            best_score = score
            best_name = name

        comparison['candidates'][name] = record

    if best_name is None:
        for name in fallback_order:
            item = candidates.get(name)
            if item and item.get('available', False) and item.get('results') is not None:
                best_name = name
                best_score = comparison['candidates'].get(name, {}).get('score', float('nan'))
                comparison['selection_mode'] = 'fallback_order'
                break

    if best_name is None:
        available = [name for name, item in candidates.items() if item.get('results') is not None]
        raise RuntimeError(f'No valid Stage1 candidate is available for selection. candidates={available}')

    comparison['selected_method'] = best_name

    _save_json(_comparison_stage1_path(cfg), comparison)

    if logger:
        logger.info(f"[Stage1] selected={best_name} score={best_score:.4f} mode={comparison['selection_mode']}")

    out = dict(candidates[best_name]['results'])
    out['stage1_compare'] = comparison
    out['stage1_candidates'] = candidates

    return out


def _run_stage2_for_all_candidates(cfg: dict, dataset, stage2_models, stage1_results: dict, logger=None):
    candidates = stage1_results.get('stage1_candidates', {})
    stage1_comparison = stage1_results.get('stage1_compare', {})
    multi_outputs = {}
    stage2_comparison = {
        'selection_strategy': 'run_all_stage2_without_comparison',
        'compare_allowed': False,
        'available_methods': stage1_comparison.get('available_methods', []),
        'evaluated_methods': [],
        'best_method': None,
        'methods': {},
        'comparison_json': _comparison_stage2_path(cfg),
    }
    for name, item in candidates.items():
        if item.get('results') is None:
            continue
        out = _run_stage2_for_candidate(stage2_models, dataset, cfg['stage2'], name, item['results'], logger=logger)
        multi_outputs[name] = out
        stage1_comparison.setdefault('candidates', {}).setdefault(name, {})['stage2_outputs'] = out
        stage2_comparison['evaluated_methods'].append(name)
        stage2_comparison['methods'][name] = {
            'imputed_path': out.get('imputed_path'),
            'diagnostics_path': out.get('diagnostics_path'),
            'dense_posterior_path': out.get('dense_posterior_path'),
        }
    stage2_comparison['best_method'] = stage1_comparison.get('selected_method')
    _save_json(stage2_comparison['comparison_json'], stage2_comparison)
    if logger:
        logger.info(f"[Stage2] no supervised stage1 mask available; ran stage2 for all candidates: {list(multi_outputs.keys())}")
    return multi_outputs, stage1_comparison, stage2_comparison


def _two_stage_select_and_impute(cfg: dict, dataset, stage2_models, stage1_results: dict, logger=None):
    stage2_cfg = cfg['stage2']
    select_cfg = cfg['stage1'].get('infer', {})
    use_two_stage = bool(select_cfg.get('two_stage_selection', True))
    f1_margin = float(select_cfg.get('two_stage_f1_margin', 0.0))
    stage2_metric = str(select_cfg.get('two_stage_stage2_metric', 'dropout_MSE'))
    stage2_smaller_is_better = bool(select_cfg.get('two_stage_stage2_smaller_is_better', True))

    candidates = stage1_results.get('stage1_candidates', {})
    comparison = stage1_results.get('stage1_compare', {})
    selected_method = comparison.get('selected_method')
    eval_ctx = _build_stage2_eval(dataset)

    stage2_comparison = {
        'selection_strategy': 'use_stage1_selected_directly',
        'compare_allowed': False,
        'metric': stage2_metric,
        'stage2_smaller_is_better': stage2_smaller_is_better,
        'evaluated_methods': [],
        'best_method': selected_method,
        'methods': {},
        'comparison_json': _comparison_stage2_path(cfg),
    }

    if (not use_two_stage) or (eval_ctx is None):
        if logger:
            logger.info('[Stage2][Select] use stage1-selected mask directly.')
        outputs = _run_stage2_for_candidate(stage2_models, dataset, stage2_cfg, selected_method, candidates[selected_method]['results'], logger=logger)
        comparison.setdefault('candidates', {}).setdefault(selected_method, {})['stage2_outputs'] = outputs
        stage2_comparison['evaluated_methods'] = [selected_method]
        stage2_comparison['methods'][selected_method] = {
            'imputed_path': outputs.get('imputed_path'),
            'diagnostics_path': outputs.get('diagnostics_path'),
            'dense_posterior_path': outputs.get('dense_posterior_path'),
        }
        _save_json(stage2_comparison['comparison_json'], stage2_comparison)
        return outputs, comparison, stage2_comparison

    available_names = [n for n, item in candidates.items() if item.get('results') is not None]
    if not available_names:
        raise RuntimeError('No available stage1 candidates for stage2 selection.')

    stage1_scores = {
        n: _metric_lookup(comparison.get('candidates', {}).get(n, {}).get('metrics'), comparison.get('metric', 'F1'), default=-np.inf)
        for n in available_names
    }
    best_f1 = max(stage1_scores.values())
    finalist_names = [n for n, s in stage1_scores.items() if s >= best_f1 - f1_margin]
    if not finalist_names:
        finalist_names = [selected_method]

    comparison['selection_strategy'] = 'stage1_f1_then_stage2_error'
    comparison['two_stage'] = {
        'enabled': True,
        'f1_margin': f1_margin,
        'stage2_metric': stage2_metric,
        'stage2_smaller_is_better': stage2_smaller_is_better,
        'best_stage1_score': best_f1,
        'finalists': finalist_names,
        'candidate_stage2_metrics': {},
    }
    stage2_comparison['selection_strategy'] = 'stage1_f1_then_stage2_error'
    stage2_comparison['compare_allowed'] = True
    stage2_comparison['evaluated_methods'] = list(finalist_names)

    best_name = None
    best_stage2_value = np.inf if stage2_smaller_is_better else -np.inf
    best_outputs = None
    for name in finalist_names:
        cand_res = candidates[name]['results']
        outputs = _run_stage2_for_candidate(stage2_models, dataset, stage2_cfg, name, cand_res, logger=logger)
        s2_metrics = _eval_stage2_candidate(outputs, eval_ctx)
        comparison['candidates'][name]['stage2_outputs'] = outputs
        comparison['candidates'][name]['stage2_metrics'] = s2_metrics
        comparison['two_stage']['candidate_stage2_metrics'][name] = s2_metrics
        stage2_comparison['methods'][name] = {
            'imputed_path': outputs.get('imputed_path'),
            'diagnostics_path': outputs.get('diagnostics_path'),
            'dense_posterior_path': outputs.get('dense_posterior_path'),
            'metrics': s2_metrics,
        }
        val = _metric_lookup(s2_metrics, stage2_metric, default=np.inf if stage2_smaller_is_better else -np.inf)
        if (val < best_stage2_value) if stage2_smaller_is_better else (val > best_stage2_value):
            best_stage2_value = val
            best_name = name
            best_outputs = outputs

    if best_name is None:
        best_name = selected_method
        best_outputs = _run_stage2_for_candidate(stage2_models, dataset, stage2_cfg, best_name, candidates[best_name]['results'], logger=logger)
        stage2_comparison['methods'][best_name] = {
            'imputed_path': best_outputs.get('imputed_path'),
            'diagnostics_path': best_outputs.get('diagnostics_path'),
            'dense_posterior_path': best_outputs.get('dense_posterior_path'),
        }

    final_selected = candidates[best_name]['results']
    comparison['selected_method'] = best_name
    comparison['selected_mask_path'] = final_selected['mask_path']
    comparison['selected_dense_posterior_path'] = final_selected.get('dense_posterior_path')
    comparison['two_stage']['selected_by_stage2'] = best_name
    comparison['two_stage']['selected_stage2_value'] = float(best_stage2_value)

    stage2_comparison['best_method'] = best_name
    stage2_comparison['best_metric_value'] = float(best_stage2_value)

    if logger:
        logger.info(
            f"[Stage2][Select] finalists={finalist_names} metric={stage2_metric} "
            f"selected={best_name} value={best_stage2_value:.6f}"
        )

    _save_json(stage2_comparison['comparison_json'], stage2_comparison)
    return best_outputs, comparison, stage2_comparison


def _train_stage2_models(cfg: dict, dataset, stage1_results: dict, logger=None):
    train_cfg = cfg.get('stage2', {}).get('train', {})
    method_specific = bool(train_cfg.get('method_specific_models', True))
    posterior_map = _load_stage1_posterior_arrays(stage1_results, dataset, logger=logger)
    candidates = stage1_results.get('stage1_candidates', {}) or {}
    original_posterior = getattr(dataset, 'dropout_posterior', None)
    trained = {}
    training_summary = {
        'method_specific_models': method_specific,
        'trained_methods': [],
        'train_dirs': {},
    }

    try:
        if method_specific and posterior_map:
            ordered_names = [name for name, item in candidates.items() if item.get('results') is not None and name in posterior_map]
            for name in ordered_names:
                cfg_local = copy.deepcopy(cfg['stage2'])
                cfg_local['output_dir'] = _method_stage2_train_dir(cfg, name)
                _set_dataset_dropout_posterior(dataset, posterior_map[name])
                if logger:
                    arr = posterior_map[name]
                    logger.info(f"[Stage2][Train] method-specific training for {name}: posterior_mean={float(arr.mean()):.6f} p95={float(np.quantile(arr, 0.95)):.6f}")
                trained[name] = train_stage2(cfg_local, dataset, logger=logger)
                training_summary['trained_methods'].append(name)
                training_summary['train_dirs'][name] = cfg_local['output_dir']
        if not trained:
            cfg_local = copy.deepcopy(cfg['stage2'])
            cfg_local['output_dir'] = _method_stage2_train_dir(cfg, 'shared')
            _attach_stage2_training_posterior(cfg, dataset, stage1_results, logger=logger)
            trained['shared'] = train_stage2(cfg_local, dataset, logger=logger)
            training_summary['trained_methods'].append('shared')
            training_summary['train_dirs']['shared'] = cfg_local['output_dir']
    finally:
        _set_dataset_dropout_posterior(dataset, original_posterior)

    training_summary['fallback_shared'] = ('shared' in trained)
    return trained, training_summary



def _load_precomputed_stage1_results(cfg: dict, dataset, logger=None):
    infer_cfg = cfg.get('stage1', {}).get('infer', {})
    stage2_cfg = cfg.get('stage2', {})

    # 新增：支持直接给 stage1 结果目录
    stage1_result_dir = (
        infer_cfg.get('precomputed_stage1_dir')
        or stage2_cfg.get('precomputed_stage1_dir')
        or stage2_cfg.get('stage1_result_dir')
    )

    # 原有：也继续支持直接给文件路径
    mask_path = (
        infer_cfg.get('precomputed_mask_path')
        or stage2_cfg.get('precomputed_mask_path')
        or stage2_cfg.get('stage1_mask_path')
    )
    dense_posterior_path = (
        infer_cfg.get('precomputed_dense_posterior_path')
        or stage2_cfg.get('precomputed_dense_posterior_path')
        or stage2_cfg.get('stage1_dense_posterior_path')
    )

    # 如果没有显式给 mask_path，但给了 stage1_dir，则自动解析
    if (not mask_path) and stage1_result_dir:
        resolved = _resolve_stage1_artifacts_from_dir(stage1_result_dir, logger=logger)
        mask_path = resolved.get('mask_path')
        if not dense_posterior_path:
            dense_posterior_path = resolved.get('dense_posterior_path')

    if not mask_path:
        raise RuntimeError(
            'pipeline.run_stage1=false 时，必须提供以下其一：\n'
            '1) stage1.infer.precomputed_mask_path\n'
            '2) stage2.stage1_mask_path / stage2.precomputed_mask_path\n'
            '3) stage1.infer.precomputed_stage1_dir / stage2.stage1_result_dir'
        )

    if not os.path.exists(mask_path):
        raise FileNotFoundError(f'Precomputed stage1 mask not found: {mask_path}')
    if dense_posterior_path and (not os.path.exists(dense_posterior_path)):
        raise FileNotFoundError(f'Precomputed dense posterior not found: {dense_posterior_path}')

    stage1_eval_ctx = _build_stage1_eval_context(dataset)
    compare_allowed = bool(stage1_eval_ctx is not None)
    comparison = {
        'metric': str(infer_cfg.get('compare_metric', 'F1')),
        'fallback_method': 'precomputed',
        'compare_allowed': compare_allowed,
        'selection_strategy': 'use_precomputed_stage1',
        'eval_mode': stage1_eval_ctx.get('mode') if stage1_eval_ctx is not None else None,
        'available_methods': ['precomputed'],
        'candidates': {
            'precomputed': {
                'available': True,
                'label': METHOD_LABELS['precomputed'],
                'mask_path': mask_path,
                'dense_posterior_path': dense_posterior_path,
                'stage1_method': 'precomputed_stage1_mask',
                'stage1_result_dir': stage1_result_dir,
            }
        },
        'selected_method': 'precomputed',
        'selected_mask_path': mask_path,
        'selected_dense_posterior_path': dense_posterior_path,
        'comparison_json': _comparison_stage1_path(cfg),
    }

    if compare_allowed:
        metrics = _eval_stage1_candidate(mask_path, stage1_eval_ctx)
        comparison['candidates']['precomputed']['metrics'] = metrics
        comparison['candidates']['precomputed']['selection_score'] = _metric_lookup(
            metrics, comparison['metric'], default=-np.inf
        )

    _save_json(comparison['comparison_json'], comparison)

    if logger:
        logger.info(f'[Stage1] using precomputed mask: {mask_path}')
        if dense_posterior_path:
            logger.info(f'[Stage1] using precomputed dense posterior: {dense_posterior_path}')
        if stage1_result_dir:
            logger.info(f'[Stage1] loaded from precomputed stage1 dir: {stage1_result_dir}')

    candidate_result = {
        'mask_path': mask_path,
        'dense_posterior_path': dense_posterior_path,
        'stage1_method': 'precomputed_stage1_mask',
    }

    return {
        **candidate_result,
        'stage1_compare': comparison,
        'stage1_candidates': {
            'precomputed': {
                'name': 'precomputed',
                'label': METHOD_LABELS['precomputed'],
                'results': candidate_result,
                'available': True,
            }
        },
        'available_methods': ['precomputed'],
    }



def run_pipeline(cfg: dict, dataset, X_numpy: np.ndarray, logger=None):
    del X_numpy  # kept for backward compatibility with older call sites
    results = {}
    transition_gpu_buffers = None

    run_stage1 = bool(cfg.get('pipeline', {}).get('run_stage1', True))
    run_stage2 = bool(cfg.get('pipeline', {}).get('run_stage2', True))
    if (not run_stage1) and (not run_stage2):
        raise RuntimeError('pipeline.run_stage1 和 pipeline.run_stage2 不能同时为 false。')

    if run_stage1:
        infer_methods = [str(x).lower() for x in cfg.get('stage1', {}).get('infer', {}).get('methods', [])]
        need_stage1_model = ('zinb' in infer_methods)
        stage1_model = train_stage1(cfg['stage1'], dataset, logger=logger) if need_stage1_model else None
        infer_out = _stage1_compare_and_select(cfg, dataset, stage1_model, logger=logger)
        results.update(infer_out)
        results['stage1_model'] = stage1_model

        # stage1 训练与推断结束后，立刻上“过渡显存锁”
        if run_stage2:
            transition_gpu_buffers = maybe_reserve_transition_gpu_memory(
                cfg, logger=logger, tag="stage1_to_stage2"
            )

        try:
            results['stage1_evaluation'] = run_stage1_evaluation(
                cfg, dataset, results.get('stage1_compare', {}), logger=logger
            )
        except Exception as e:
            if logger:
                logger.exception(f'[Stage1][Eval] failed: {e}')
            results['stage1_evaluation_error'] = str(e)

    elif run_stage2:
        results.update(_load_precomputed_stage1_results(cfg, dataset, logger=logger))
        if logger:
            logger.info('[Pipeline] skip Stage1 training and continue from precomputed Stage1 artifacts.')

        transition_gpu_buffers = maybe_reserve_transition_gpu_memory(
            cfg, logger=logger, tag="precomputed_stage1_to_stage2"
        )

        try:
            results['stage1_evaluation'] = run_stage1_evaluation(
                cfg, dataset, results.get('stage1_compare', {}), logger=logger
            )
        except Exception as e:
            if logger:
                logger.exception(f'[Stage1][Eval] failed: {e}')
            results['stage1_evaluation_error'] = str(e)

    if not run_stage2:
        if logger:
            logger.info('[Pipeline] run_stage2=false, stop after Stage1.')
        return results

    if 'mask_path' not in results and not results.get('stage1_candidates'):
        raise RuntimeError('Stage2 requires Stage1 output mask_path or stage1_candidates.')

    # stage2 开始前释放“过渡显存锁”
    transition_gpu_buffers = maybe_release_transition_gpu_memory(
        transition_gpu_buffers, cfg, logger=logger, tag="before_stage2"
    )

    stage2_models, stage2_training = _train_stage2_models(cfg, dataset, results, logger=logger)
    results['stage2_models'] = stage2_models
    results['stage2_training'] = stage2_training
    results['stage2_model'] = stage2_models.get(results.get('stage1_compare', {}).get('selected_method')) or stage2_models.get('shared') or (next(iter(stage2_models.values())) if stage2_models else None)

    compare_allowed = bool(results.get('stage1_compare', {}).get('compare_allowed', False))
    export_all_stage2 = bool(cfg.get('stage2', {}).get('infer', {}).get('export_all_stage1_methods', True))
    if compare_allowed:
        infer_out, updated_compare, stage2_compare = _two_stage_select_and_impute(
            cfg, dataset, stage2_models, results, logger=logger
        )
        results.update(infer_out)
        if export_all_stage2:
            existing = {updated_compare.get('selected_method'): infer_out} if updated_compare.get('selected_method') else {}
            multi_outputs = _export_missing_stage2_candidates(cfg, dataset, stage2_models, results, existing, logger=logger)
            results['multi_method_outputs'] = multi_outputs
    else:
        multi_outputs, updated_compare, stage2_compare = _run_stage2_for_all_candidates(
            cfg, dataset, stage2_models, results, logger=logger
        )
        results['multi_method_outputs'] = multi_outputs
        fallback_name = updated_compare.get('selected_method')
        infer_out = multi_outputs.get(fallback_name) if fallback_name in multi_outputs else (
            next(iter(multi_outputs.values())) if multi_outputs else {}
        )
        if infer_out:
            results.update(infer_out)

    _save_json(updated_compare.get('comparison_json', _comparison_stage1_path(cfg)), updated_compare)
    results['stage1_compare'] = updated_compare
    results['stage2_compare'] = stage2_compare
    selected_method = updated_compare.get('selected_method')
    if selected_method and selected_method in results.get('stage1_candidates', {}):
        selected_stage1 = results['stage1_candidates'][selected_method]['results']
        results['mask_path'] = selected_stage1['mask_path']
        results['dense_posterior_path'] = selected_stage1.get('dense_posterior_path')
        results['stage1_method'] = selected_stage1.get('stage1_method')

    return results
