from __future__ import annotations

import os
import torch
from torch.utils.data import DataLoader

from src.model.ZINB import LowRankMechanisticZINB, AmortizedMechanisticZINB
from src.train.stage1_trainer import Trainer


def train_stage1(cfg_stage1: dict, dataset, logger=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n_cells = len(dataset)
    n_genes = dataset.n_genes

    model_cfg = cfg_stage1['model']
    encoder_type = str(model_cfg.get('encoder_type', model_cfg.get('model_type', 'amortized'))).lower()
    distribution = str(model_cfg.get('distribution', 'zinb')).lower()

    common_kwargs = dict(
        n_genes=n_genes,
        latent_dim=int(model_cfg.get('latent_dim', 32)),
        init_theta=float(model_cfg.get('init_theta', 10.0)),
        init_scale_u=float(model_cfg.get('init_scale_u', 0.01)),
        init_c_raw=float(model_cfg.get('init_c_raw', 0.0)),
        init_pi0=float(model_cfg.get('init_pi0', 0.25)),
        eps=float(model_cfg.get('eps', 1e-8)),
        device=device,
        distribution=distribution,
    )

    if encoder_type in {'per_cell', 'embedding', 'lookup'}:
        model = LowRankMechanisticZINB(
            n_cells=n_cells,
            **common_kwargs,
        )
    elif encoder_type in {'amortized', 'mlp'}:
        model = AmortizedMechanisticZINB(
            hidden_dim=int(model_cfg.get('hidden_dim', 256)),
            n_hidden_layers=int(model_cfg.get('n_hidden_layers', 2)),
            dropout=float(model_cfg.get('dropout', 0.1)),
            **common_kwargs,
        )
    else:
        raise ValueError(f'Unknown stage1.model.encoder_type: {encoder_type}')

    train_cfg = cfg_stage1['train']
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg['batch_size']),
        shuffle=True,
        num_workers=int(train_cfg.get('num_workers', 0)),
        pin_memory=True,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg['lr']),
        weight_decay=float(train_cfg.get('weight_decay', 0.0)),
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        cfg={'train': train_cfg, 'reg': cfg_stage1.get('reg', {})},
        logger=logger,
    )

    num_epochs = int(train_cfg['num_epochs'])
    for epoch in range(1, num_epochs + 1):
        trainer.train_one_epoch(loader, epoch)

    out_dir = cfg_stage1.get('infer', {}).get('output_dir', 'results/runs/latest/artifacts/stage1')
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, 'stage1_zinb.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'encoder_type': encoder_type,
        'distribution': distribution,
        'n_genes': n_genes,
    }, ckpt_path)
    if logger:
        logger.info(f'[Stage1] saved checkpoint: {ckpt_path}')
        logger.info(f'[Stage1] encoder_type={encoder_type} distribution={distribution}')

    return model
