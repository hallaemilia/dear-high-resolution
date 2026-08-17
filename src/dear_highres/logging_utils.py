"""Local stdout, CSV, and JSON logging for training runs.

No external logging service is used: `config.json`/`metadata.json` record
the run's configuration and environment once at startup, and
`training_progress.csv`/`epoch_summary.csv` accumulate per-batch and
per-epoch rows as training proceeds.
"""
import csv
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from .checkpoint import default_adjacency, factor_names_for_labels


def git_value(*args, start_dir):
    """Run a git command rooted at the repository containing `start_dir`, or None if unavailable."""
    try:
        toplevel = subprocess.check_output(
            ['git', '-C', str(start_dir), 'rev-parse', '--show-toplevel'],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return subprocess.check_output(
            ['git', *args], cwd=toplevel, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def write_run_metadata(save_dir, args, *, device):
    """Write config.json (the resolved CLI arguments) and metadata.json (environment/git provenance)."""
    save_dir = Path(save_dir)
    with (save_dir / 'config.json').open('w') as handle:
        json.dump(vars(args), handle, indent=2, sort_keys=True, default=str)

    metadata = {
        'created_at': datetime.now().astimezone().isoformat(),
        'command': ' '.join(sys.argv),
        'cwd': os.getcwd(),
        'save_dir': str(save_dir),
        'git': {
            'commit': git_value('rev-parse', 'HEAD', start_dir=Path(__file__).resolve().parent),
            'branch': git_value('rev-parse', '--abbrev-ref', 'HEAD', start_dir=Path(__file__).resolve().parent),
            'dirty': git_value('status', '--short', start_dir=Path(__file__).resolve().parent) not in (None, ''),
        },
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'device': str(device),
            'deterministic_algorithms_enabled': bool(
                torch.are_deterministic_algorithms_enabled()
            ) if hasattr(torch, 'are_deterministic_algorithms_enabled') else False,
            'cudnn_deterministic': bool(getattr(torch.backends.cudnn, 'deterministic', False)),
            'cudnn_benchmark': bool(getattr(torch.backends.cudnn, 'benchmark', False)),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED'),
        },
    }
    with (save_dir / 'metadata.json').open('w') as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def append_csv_row(path, fieldnames, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction='ignore')
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def gpu_memory_stats(device):
    if device.type != 'cuda':
        return {
            'gpu_memory_allocated_mb': 0.0,
            'gpu_memory_reserved_mb': 0.0,
            'gpu_memory_max_allocated_mb': 0.0,
        }
    scale = 1024.0 ** 2
    return {
        'gpu_memory_allocated_mb': torch.cuda.memory_allocated(device) / scale,
        'gpu_memory_reserved_mb': torch.cuda.memory_reserved(device) / scale,
        'gpu_memory_max_allocated_mb': torch.cuda.max_memory_allocated(device) / scale,
    }


def _write_matrix_csv(path, matrix, names):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_factor', *names])
        for name, row in zip(names, matrix):
            writer.writerow([name, *[float(value) for value in row]])


def _save_matrix_heatmap(path, matrix, names, title):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    vmax = max(1e-6, float(np.max(np.abs(matrix))))
    image = ax.imshow(matrix, cmap='coolwarm', vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_yticklabels(names)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export_learned_matrices(model, save_dir, epoch, labels, num_label, matrix_threshold, reason='checkpoint'):
    """Export the SCM's learned adjacency matrix (and its ground-truth comparison, if any).

    Fails if the destination epoch directory already exists: each epoch's
    export is written exactly once.
    """
    matrix_root = Path(save_dir) / 'matrices' / 'epoch_{:04d}'.format(int(epoch))
    matrix_root.mkdir(parents=True, exist_ok=False)
    names = factor_names_for_labels(labels, num_label)
    metadata = {
        'epoch': int(epoch),
        'reason': reason,
        'threshold': float(matrix_threshold),
        'factor_names': names,
        'created_at': datetime.now().astimezone().isoformat(),
    }
    if not hasattr(model, 'prior') or not hasattr(model.prior, 'A'):
        (matrix_root / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
        return

    learned = model.prior.A.detach().cpu().numpy()
    identity = np.eye(learned.shape[0], dtype=np.float32)
    structural = identity - learned
    try:
        inverse_structural = np.linalg.inv(structural)
    except np.linalg.LinAlgError:
        inverse_structural = np.full_like(structural, np.nan)
    thresholded = np.where(np.abs(learned) >= matrix_threshold, learned, 0.0)
    gt = default_adjacency(labels, num_label)
    gt_np = gt.cpu().numpy() if gt is not None else None

    np.save(matrix_root / 'A_learned.npy', learned)
    np.save(matrix_root / 'I_minus_A.npy', structural)
    np.save(matrix_root / 'I_minus_A_inverse.npy', inverse_structural)
    np.save(matrix_root / 'A_thresholded.npy', thresholded)
    _write_matrix_csv(matrix_root / 'A_learned.csv', learned, names)
    _write_matrix_csv(matrix_root / 'I_minus_A.csv', structural, names)
    _write_matrix_csv(matrix_root / 'I_minus_A_inverse.csv', inverse_structural, names)
    _write_matrix_csv(matrix_root / 'A_thresholded.csv', thresholded, names)
    _save_matrix_heatmap(matrix_root / 'A_learned.svg', learned, names, 'Learned A epoch {}'.format(epoch))
    _save_matrix_heatmap(matrix_root / 'A_thresholded.svg', thresholded, names, 'Thresholded A epoch {}'.format(epoch))
    if gt_np is not None:
        np.save(matrix_root / 'A_ground_truth.npy', gt_np)
        _write_matrix_csv(matrix_root / 'A_ground_truth.csv', gt_np, names)
        _save_matrix_heatmap(matrix_root / 'A_ground_truth.svg', gt_np, names, 'Ground-truth A')
        diff = learned - gt_np
        np.save(matrix_root / 'A_minus_ground_truth.npy', diff)
        _write_matrix_csv(matrix_root / 'A_minus_ground_truth.csv', diff, names)
        _save_matrix_heatmap(matrix_root / 'A_minus_ground_truth.svg', diff, names, 'A - ground truth epoch {}'.format(epoch))
        metadata['ground_truth_l1'] = float(np.abs(diff).sum())
        metadata['ground_truth_l2'] = float(np.sqrt(np.square(diff).sum()))

    metadata.update({
        'learned_l1': float(np.abs(learned).sum()),
        'learned_l2': float(np.sqrt(np.square(learned).sum())),
        'thresholded_nonzero': int(np.count_nonzero(thresholded)),
        'sparsity': float(1.0 - np.count_nonzero(thresholded) / thresholded.size),
    })
    (matrix_root / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
