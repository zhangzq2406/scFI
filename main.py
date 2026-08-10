
import argparse
import os
from typing import Dict, Any

import numpy as np
import yaml


from src.dataloader.dataset import load_count_matrix_from_cfg, CountMatrixDataset
from src.inference.stage1_eval_full import eval_mask_full_from_npz, evaluate_stage1_on_synthetic
from src.inference.stage2_eval import evaluate_stage2_on_true_dropout
from src.train.pipeline_main import run_pipeline
from src.utils.experiment import (
    initialize_run_dir,
    prepare_runtime_cfg,
    save_config_snapshot,
    snapshot_code,
    write_run_readme,
    write_run_summary,
)
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def load_cfg(path: str = 'config/default.yaml') -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def evaluate_stage2_on_holdout(X_input, X_truth, holdout_mask, X_imp):
    hold = holdout_mask.astype(bool)
    n_eval = int(hold.sum())
    if n_eval == 0:
        return {'n_eval': 0, 'MAE': np.nan, 'MSE': np.nan}
    diff = X_imp[hold].astype(np.float32) - X_truth[hold].astype(np.float32)
    return {
        'n_eval': n_eval,
        'MAE': float(np.mean(np.abs(diff))),
        'MSE': float(np.mean(diff ** 2)),
    }


def collect_metrics(data_mode, X, results, true_mask=None, x_nb=None, eval_truth=None, eval_holdout_mask=None):
    metrics = {}
    if data_mode == 'simulated':
        if true_mask is not None and results.get('dense_posterior_path'):
            post = np.load(results['dense_posterior_path'])
            metrics['stage1_synthetic'] = evaluate_stage1_on_synthetic(X, post, true_mask)
        if true_mask is not None and results.get('mask_path'):
            metrics['stage1_mask'] = eval_mask_full_from_npz(X, results['mask_path'], true_mask)
        if x_nb is not None and true_mask is not None and results.get('imputed_path'):
            X_imp = np.load(results['imputed_path'])
            metrics['stage2_final'] = evaluate_stage2_on_true_dropout(X, x_nb, true_mask, X_imp)
    elif data_mode == 'real':
        if results.get('imputed_path') and eval_truth is not None and eval_holdout_mask is not None:
            X_imp = np.load(results['imputed_path'])
            metrics['stage2_real_holdout'] = evaluate_stage2_on_holdout(X, eval_truth, eval_holdout_mask, X_imp)
        if results.get('dense_posterior_path'):
            post = np.load(results['dense_posterior_path'])
            metrics['stage1_real_unsupervised'] = {
                'post_mean': float(post.mean()),
                'post_p95': float(np.quantile(post, 0.95)),
                'post_max': float(post.max()),
            }

    multi_outputs = results.get('multi_method_outputs', {})
    if multi_outputs:
        metrics['per_method'] = {}
        for method_name, method_out in multi_outputs.items():
            method_metrics = {}
            dense_post_path = method_out.get('dense_posterior_path')
            if dense_post_path:
                post = np.load(dense_post_path)
                method_metrics['stage1_unsupervised'] = {
                    'post_mean': float(post.mean()),
                    'post_p95': float(np.quantile(post, 0.95)),
                    'post_max': float(post.max()),
                }
            if eval_truth is not None and eval_holdout_mask is not None and method_out.get('imputed_path'):
                X_imp = np.load(method_out['imputed_path'])
                method_metrics['stage2_holdout'] = evaluate_stage2_on_holdout(X, eval_truth, eval_holdout_mask, X_imp)
            metrics['per_method'][method_name] = method_metrics
    return metrics


def build_structured_summary(cfg, meta, X, results, metrics):
    stage1_compare = results.get('stage1_compare', {}) or {}
    stage2_compare = results.get('stage2_compare', {}) or {}
    stage1_candidates = results.get('stage1_candidates', {}) or {}
    multi_outputs = results.get('multi_method_outputs', {}) or {}
    available_methods = stage1_compare.get('available_methods') or [
        name for name, item in stage1_candidates.items() if item.get('results') is not None
    ]

    stage1_methods = {}
    stage1_metrics = {}
    for method_name, item in stage1_candidates.items():
        candidate = stage1_compare.get('candidates', {}).get(method_name, {})
        res = item.get('results')
        stage1_methods[method_name] = {
            'available': bool(item.get('available', False)),
            'label': item.get('label'),
            'mask_path': res.get('mask_path') if res else None,
            'dense_posterior_path': res.get('dense_posterior_path') if res else None,
            'stage1_method': res.get('stage1_method') if res else None,
            'stage1_stats': res.get('stage1_stats') if res else None,
            'reason': item.get('reason'),
        }
        if candidate.get('metrics') is not None:
            stage1_metrics[method_name] = candidate.get('metrics')

    stage2_methods = {}
    stage2_metrics = {}
    if stage2_compare.get('methods'):
        for method_name, info in stage2_compare.get('methods', {}).items():
            stage2_methods[method_name] = {
                'imputed_path': info.get('imputed_path'),
                'diagnostics_path': info.get('diagnostics_path'),
                'dense_posterior_path': info.get('dense_posterior_path'),
            }
            if info.get('metrics') is not None:
                stage2_metrics[method_name] = info.get('metrics')
    if multi_outputs:
        for method_name, method_out in multi_outputs.items():
            stage2_methods.setdefault(method_name, {
                'imputed_path': method_out.get('imputed_path'),
                'diagnostics_path': method_out.get('diagnostics_path'),
                'dense_posterior_path': method_out.get('dense_posterior_path'),
            })
            per_method_metrics = metrics.get('per_method', {}).get(method_name, {})
            if per_method_metrics:
                stage2_metrics.setdefault(method_name, per_method_metrics)

    if results.get('imputed_path') and results.get('stage1_compare', {}).get('selected_method') and not stage2_methods.get(results['stage1_compare']['selected_method']):
        selected_name = results['stage1_compare']['selected_method']
        stage2_methods[selected_name] = {
            'imputed_path': results.get('imputed_path'),
            'diagnostics_path': results.get('diagnostics_path'),
            'dense_posterior_path': results.get('dense_posterior_path'),
        }

    final_method = stage2_compare.get('best_method') or stage1_compare.get('selected_method')
    final_reason = stage2_compare.get('selection_strategy') or stage1_compare.get('selection_strategy')

    summary = {
        'run_name': cfg['experiment']['run_name'],
        'run_dir': cfg['experiment']['run_dir'],
        'data': {
            'kind': meta.get('kind'),
            'data_mode': meta.get('data_mode', 'unknown'),
            'shape': [int(X.shape[0]), int(X.shape[1])],
            'path': meta.get('path', ''),
            'cell_type_key': meta.get('cell_type_key'),
            'cell_type_available': meta.get('cell_type_available', meta.get('cell_type_ids') is not None),
        },
        'available_methods': available_methods,
        'stage1': {
            'has_ground_truth': bool(stage1_compare.get('compare_allowed', False)),
            'metric': stage1_compare.get('metric'),
            'methods': stage1_methods,
            'metrics': stage1_metrics,
            'best_method': stage1_compare.get('selected_method'),
            'comparison_json': stage1_compare.get('comparison_json'),
        },
        'stage2': {
            'compare_allowed': bool(stage2_compare.get('compare_allowed', False)),
            'metric': stage2_compare.get('metric'),
            'evaluated_methods': stage2_compare.get('evaluated_methods', list(stage2_methods.keys())),
            'methods': stage2_methods,
            'metrics': stage2_metrics,
            'best_method': stage2_compare.get('best_method'),
            'comparison_json': stage2_compare.get('comparison_json'),
        },
        'final_selection': {
            'method': final_method,
            'reason': final_reason,
        },
        'artifacts': {
            'stage1_root': cfg['stage1']['infer'].get('output_dir'),
            'stage2_root': cfg['stage2'].get('output_dir'),
            'selected_stage1_mask': results.get('mask_path'),
            'selected_stage1_posterior': results.get('dense_posterior_path'),
            'selected_stage2_imputed': results.get('imputed_path'),
        },
        'metrics_flat': metrics,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description='Run the scFI dropout-aware conditional flow matching pipeline')
    parser.add_argument('config', nargs='?', default='config/default.yaml', help='path to config YAML')
    args = parser.parse_args()

    cfg = prepare_runtime_cfg(load_cfg(args.config))
    initialize_run_dir(cfg)
    config_snapshot_path = save_config_snapshot(cfg)
    set_seed(int(cfg.get('seed', 0)))

    logger = get_logger(cfg['log'].get('name', 'scImpute'), cfg['log'].get('dir', 'results/runs/logs'))
    logger.info(f"Run directory: {cfg['experiment']['run_dir']}")
    logger.info(f'Config snapshot: {config_snapshot_path}')

    X, meta = load_count_matrix_from_cfg(cfg)
    data_mode = meta.get('data_mode', 'unknown')
    true_mask = np.asarray(meta.get('true_dropout_mask')) if meta.get('true_dropout_mask') is not None else None
    x_nb = np.asarray(meta.get('x_nb')) if meta.get('x_nb') is not None else None
    eval_truth = np.asarray(meta.get('eval_truth')) if meta.get('eval_truth') is not None else None
    eval_holdout_mask = np.asarray(meta.get('eval_holdout_mask')) if meta.get('eval_holdout_mask') is not None else None
    cell_type_ids = np.asarray(meta.get('cell_type_ids')) if meta.get('cell_type_ids') is not None else None

    logger.info(f"Loaded data: kind={meta.get('kind')} data_mode={data_mode} shape={X.shape} path={meta.get('path', '')}")

    max_cells = int(cfg['data'].get('max_cells', 0))
    max_genes = int(cfg['data'].get('max_genes', 0))
    if max_cells and X.shape[0] > max_cells:
        X = X[:max_cells]
        if true_mask is not None:
            true_mask = true_mask[:max_cells]
        if x_nb is not None:
            x_nb = x_nb[:max_cells]
        if eval_truth is not None:
            eval_truth = eval_truth[:max_cells]
        if eval_holdout_mask is not None:
            eval_holdout_mask = eval_holdout_mask[:max_cells]
        if cell_type_ids is not None:
            cell_type_ids = cell_type_ids[:max_cells]
    if max_genes and X.shape[1] > max_genes:
        X = X[:, :max_genes]
        if true_mask is not None:
            true_mask = true_mask[:, :max_genes]
        if x_nb is not None:
            x_nb = x_nb[:, :max_genes]
        if eval_truth is not None:
            eval_truth = eval_truth[:, :max_genes]
        if eval_holdout_mask is not None:
            eval_holdout_mask = eval_holdout_mask[:, :max_genes]
    logger.info(f'After truncate (if any): X.shape={X.shape}')

    dataset = CountMatrixDataset(
        X,
        true_dropout_mask=true_mask,
        cell_type_ids=cell_type_ids,
        x_nb=x_nb,
        eval_truth=eval_truth,
        eval_holdout_mask=eval_holdout_mask,
    )
    results = run_pipeline(cfg, dataset, X_numpy=X, logger=logger)
    metrics = collect_metrics(data_mode, X, results, true_mask, x_nb, eval_truth, eval_holdout_mask)

    stage1_compare = results.get('stage1_compare')
    if stage1_compare is not None:
        metrics['stage1_compare'] = stage1_compare
    stage2_compare = results.get('stage2_compare')
    if stage2_compare is not None:
        metrics['stage2_compare'] = stage2_compare

    for name, value in metrics.items():
        logger.info(f'[Metrics] {name} = {value}')

    code_snapshot_path = snapshot_code(os.getcwd(), cfg['experiment']['run_dir'])
    summary = build_structured_summary(cfg, meta, X, results, metrics)
    summary['config_snapshot'] = config_snapshot_path
    summary['code_snapshot'] = code_snapshot_path
    summary_json = write_run_summary(cfg, summary)
    summary_md = write_run_readme(cfg, summary)
    logger.info(f'Summary json: {summary_json}')
    logger.info(f'Summary markdown: {summary_md}')
    logger.info('Pipeline done.')



if __name__ == '__main__':
    main()
