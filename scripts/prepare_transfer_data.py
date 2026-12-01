#!/usr/bin/env python3
"""Prepare reusable source/target datasets and index views; never train a model."""
from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    commands = [
        ['download_dataset.py', 'task=qm9_3d', 'seed=0'],
        ['download_dataset.py', 'task=zinc_3d', 'seed=0', 'task.dataset.params.num_workers=5'],
        ['transfer_learning.py', 'mode=prepare', 'wandb.enabled=false'],
    ]
    for command in commands:
        subprocess.run([sys.executable, '-u', *command], cwd=ROOT, check=True)
    manifests = sorted((ROOT/'datasets/qm9/subsets').glob('*.json'))
    if len(manifests) != 24:
        raise RuntimeError(f'Expected 24 QM9 subset manifests; found {len(manifests)}')
    # Prove that every view refers to the prepared parent cache, without copying it.
    from src.transfer_learning.data import ProcessedQM9, validate_manifest, canonical_partitions
    store = ProcessedQM9(ROOT/'datasets/qm9')
    identity = store.identity()
    partitions = canonical_partitions(store.root, len(store))
    for path in manifests:
        validate_manifest(json.loads(path.read_text()), identity, partitions)
    for relative in ['datasets/zinc/raw/stats.json', 'datasets/zinc/train/processed/stats.json']:
        if not (ROOT/relative).is_file():
            raise FileNotFoundError(relative)


if __name__ == '__main__':
    main()
