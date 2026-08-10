from __future__ import annotations

import json
import os
import platform
import shutil
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict

import yaml


def _json_default(obj):
    try:
        return float(obj)
    except Exception:
        return str(obj)


def build_run_name(cfg: Dict[str, Any]) -> str:
    data_kind = cfg.get('data', {}).get('kind', 'data')
    stage2_name = cfg.get('stage2', {}).get('name', 'stage2')
    custom = str(cfg.get('experiment', {}).get('run_name', '') or '').strip()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    if custom:
        return f"{ts}_{custom}"
    return f"{ts}_{data_kind}_{stage2_name}"


def _default_if_empty(value: Any, default: str) -> str:
    value = '' if value is None else str(value)
    return value if value.strip() else default


def prepare_runtime_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = deepcopy(cfg)
    exp_cfg = cfg.setdefault('experiment', {})
    root_dir = exp_cfg.get('root_dir', 'results/runs')
    run_name = build_run_name(cfg)
    run_dir = os.path.join(root_dir, run_name)

    exp_cfg['run_name'] = run_name
    exp_cfg['run_dir'] = run_dir
    exp_cfg['started_at'] = datetime.now().isoformat(timespec='seconds')

    stage1_infer = cfg.setdefault('stage1', {}).setdefault('infer', {})
    stage1_infer['output_dir'] = _default_if_empty(stage1_infer.get('output_dir'), os.path.join(run_dir, 'artifacts', 'stage1'))

    stage2_cfg = cfg.setdefault('stage2', {})
    stage2_cfg['output_dir'] = _default_if_empty(stage2_cfg.get('output_dir'), os.path.join(run_dir, 'artifacts', 'stage2'))

    log_cfg = cfg.setdefault('log', {})
    log_cfg['dir'] = _default_if_empty(log_cfg.get('dir'), os.path.join(run_dir, 'logs'))
    log_cfg.setdefault('name', 'scFI')

    cfg['runtime'] = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cwd': os.getcwd(),
    }
    return cfg


def initialize_run_dir(cfg: Dict[str, Any]) -> str:
    run_dir = cfg['experiment']['run_dir']
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'artifacts', 'stage1'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'artifacts', 'stage2'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'reports'), exist_ok=True)
    return run_dir


def save_config_snapshot(cfg: Dict[str, Any]) -> str:
    path = os.path.join(cfg['experiment']['run_dir'], 'config_snapshot.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def write_run_summary(cfg: Dict[str, Any], summary: Dict[str, Any]) -> str:
    path = os.path.join(cfg['experiment']['run_dir'], 'reports', 'summary.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def write_run_readme(cfg: Dict[str, Any], summary: Dict[str, Any]) -> str:
    report_dir = os.path.join(cfg['experiment']['run_dir'], 'reports')
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, 'README.md')
    lines = [
        '# Run Summary',
        '',
        f"- run_name: {cfg['experiment']['run_name']}",
        f"- started_at: {cfg['experiment'].get('started_at', '')}",
        f"- data_path: {cfg.get('data', {}).get('data_path', '')}",
        f"- stage2_name: {cfg.get('stage2', {}).get('name', 'stage2')}",
        '',
        '## Key Outputs',
    ]
    for key, value in summary.get('artifacts', {}).items():
        lines.append(f"- {key}: {value}")
    lines += ['', '## Metrics']
    metrics = summary.get('metrics_flat', summary.get('metrics', {}))
    if metrics:
        for key, value in metrics.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append('- No supervised metrics were generated in this run.')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def snapshot_code(root_dir: str, run_dir: str) -> str:
    dst = os.path.join(run_dir, 'code_snapshot')
    if os.path.exists(dst):
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo', '.git', '.idea', '.pytest_cache', 'results', 'results_*', '*.ipynb')
    shutil.copytree(root_dir, dst, ignore=ignore, dirs_exist_ok=True)
    return dst
