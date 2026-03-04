import os
import math
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from collections import OrderedDict
from sklearn.metrics import roc_auc_score

from models.isf import SFModule
from utils.dataset import ISFDataset, collate_fn
from utils.mol_graph_feature import ATOM_FDIM, BOND_FDIM, get_mol_graph_fea, read_pair_len


def to_device_recursive(obj, device):
    """递归地将 nested dict/list/tuple 中的所有 tensor 移动到指定 device"""
    if torch.is_tensor(obj):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: to_device_recursive(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_device_recursive(v, device) for v in obj]
    else:
        return obj


if __name__ == '__main__':
    from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

    parser = ArgumentParser(
        description='Predict script for Protein-Ligand Binding tasks',
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--task', type=str, default='toxcast',
                        help='dataset name, e.g. esol, freesolv, toxcast...')
    parser.add_argument('--config', type=Path, default='configs/config.yaml',
                        help='Path to YAML config file.')
    parser.add_argument('--data', type=Path, default='data/',
                        help='Data directory.')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Trained model checkpoint.')
    parser.add_argument('--device', type=str, default='cuda',
                        help="'cpu', 'cuda', or 'cuda:<n>'")
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--distributed', action='store_true',
                        help='Mark when checkpoint was trained under DDP.')
    parser.add_argument('--pred-path', type=Path, default='predictions',
                        help='Base name or directory for prediction output.')

    args = parser.parse_args()

    # ---------------------------------------------------------------------
    # Load config
    # ---------------------------------------------------------------------
    with args.config.open() as y:
        config = yaml.load(y, Loader=yaml.FullLoader)

    FOLD = args.fold
    TASK = args.task
    DATA_ROOT = Path(args.data)

    # ---------------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------------
    train_Ys = np.load(f"./{DATA_ROOT}/{TASK}/train_data_fold_{FOLD}-Y.npy")
    test_Ys = np.load(f"./{DATA_ROOT}/{TASK}/test_data_fold_{FOLD}-Y.npy")

    if config.get('Regression', False):
        train_mean = np.mean(train_Ys)
        train_std = np.std(train_Ys)
    else:
        train_mean = 0
        train_std = 1

    pocket_len, ligand_len, pair_len = read_pair_len(f"./{DATA_ROOT}/{TASK}/train_data_fold_{FOLD}")
    output_size = train_Ys.shape[-1]
    use_3d = config.get('use_3d_coords', True) and TASK in ['qm7', 'qm8', 'qm9']

    # Dataset
    test_dataset = ISFDataset(
        f"./{DATA_ROOT}/{TASK}/test_data_fold_{FOLD}",
        test_Ys,
        use_3d_coords=use_3d
    )
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # ---------------------------------------------------------------------
    # Model
    # ---------------------------------------------------------------------
    model = SFModule(
        config['msa_blocks_num'],
        config['evo_blocks_num'],
        output_size,
        pocket_len,
        ligand_len,
        config['embed_dims'],
        config['hidden_dims'],
        config['attention_heads'],
        pair_len,
        ATOM_FDIM,
        ATOM_FDIM + BOND_FDIM,
        use_pairmap=config.get('use_pairmap', False),
        pair_dim=config.get('pair_dim', 128),
        num_gta_layers=config.get('num_gta_layers', 2),
        use_3d_coords=use_3d
    )

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state_dict = checkpoint['model']

    if args.distributed:
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict, strict=False)
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    print(f"\nRunning inference on device: {device}")
    print(f"Loaded checkpoint: {args.checkpoint}\n")

    # ---------------------------------------------------------------------
    # Inference
    # ---------------------------------------------------------------------
    preds, trues = [], []

    with torch.no_grad():
        prog_bar = tqdm(test_dataloader, total=len(test_dataloader))
        for batch in prog_bar:
            x, y = batch

            p_l_x = x[0].float().to(device)
            l_l_x = x[1].float().to(device)
            d_ij = x[2].float().to(device)
            coords = x[3]
            index = x[4]

            if coords is not None:
                coords = coords.float().to(device)

            if not config['use_distance']:
                d_ij = None

            mol_fea = get_mol_graph_fea(index, test_dataset.x_path)
            mol_fea = to_device_recursive(mol_fea, device)
            y = y.float().to(device)

            pred_y = model(p_l_x, l_l_x, d_ij, mol_fea, coords=coords)

            if config.get('Regression', False):
                pred_y = pred_y.detach().cpu().numpy().flatten()
                y_true = y.detach().cpu().numpy().flatten()
                pred_y_real = pred_y * train_std + train_mean

                preds.extend(pred_y_real.tolist())
                trues.extend(y_true.tolist())
            else:
                pred_y = pred_y.detach().cpu().numpy().reshape(-1, output_size)
                y_true = y.detach().cpu().numpy().reshape(-1, output_size)
                preds.extend(pred_y.tolist())
                trues.extend(y_true.tolist())

    # ---------------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------------
    if config.get('Regression', False):
        preds_np = np.array(preds).flatten()
        trues_np = np.array(trues).flatten()

        mse = np.mean((preds_np - trues_np) ** 2)
        rmse = math.sqrt(mse)
        r_val = np.corrcoef(trues_np, preds_np)[0, 1]

        print(f"\nTest RMSE: {rmse:.4f}")
        print(f"Test R-Value: {r_val:.4f}")
    else:
        preds_arr = np.array(preds)
        trues_arr = np.array(trues)
        results = []

        for i in range(output_size):
            valid_idx = ~np.isnan(trues_arr[:, i])
            if np.sum(valid_idx) == 0:
                results.append(float('nan'))
                continue
            y_true = trues_arr[valid_idx, i]
            y_pred = preds_arr[valid_idx, i]
            if all(y_true == 0) or all(y_true == 1):
                results.append(float('nan'))
                continue

            auc = roc_auc_score(y_true, y_pred)
            results.append(auc)

        avg_auc = np.nanmean(results)
        print(f"\nTest AUC: {avg_auc:.4f}")

    # ---------------------------------------------------------------------
    # Save predictions with proper name
    # ---------------------------------------------------------------------
    base = Path(args.pred_path)

    if base.is_dir() or str(base).endswith('/'):
        base.mkdir(parents=True, exist_ok=True)
        out_path = base / f"predictions_{TASK}_fold{FOLD}.csv"
    else:
        base_parent = base.parent
        if base_parent != Path(''):
            base_parent.mkdir(parents=True, exist_ok=True)
        stem = base.stem
        out_path = base_parent / f"{stem}_{TASK}_fold{FOLD}.csv"

    df = pd.DataFrame({"preds": preds, "gts": trues})
    df.to_csv(out_path, index=False)

    print(f"\nPredictions saved to: {out_path}\n")