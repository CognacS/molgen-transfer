"""One immutable processed QM9 store and reproducible global-index views."""
from collections import Counter
from pathlib import Path
import json
import random
import warnings
import torch
from torch.utils.data import Dataset
from torch_geometric.data import InMemoryDataset
from src.datatypes.sparse import SparseGraph
from .common import digest_file, digest_object, safe_load, write_json
from .vocabulary import Vocabulary, remap_graph

SPLITS = ('train', 'valid', 'test')
DEFAULT_FRACTIONS = (1., .5, .2, .1, .05, .02, .01)


class ProcessedQM9(InMemoryDataset):
    """Load an existing cache only; never download, preprocess or copy graphs."""
    def __init__(self, root):
        root = Path(root).resolve()
        path = root / 'processed/data.pt'
        if not path.is_file():
            raise FileNotFoundError(f'{path}: run download_dataset.py for QM9 first')
        super().__init__(root=str(root), log=False)
        payload = safe_load(path, extra_classes=[SparseGraph])
        if len(payload) != 3 or not isinstance(payload[0], dict):
            raise ValueError('Expected the current PyG (data_dict, slices, data_class) cache format')
        values, self.slices, data_class = payload
        if data_class is not SparseGraph:
            raise ValueError('Expected a SparseGraph processed cache')
        self.data = SparseGraph.from_dict(values)
        self.vocabulary = Vocabulary.from_metadata(json.loads((root / 'raw/stats.json').read_text()))
        self.smiles = json.loads((root / 'raw/smiles.json').read_text())
        if len(self.smiles) != len(self):
            raise ValueError('Global graph and SMILES counts disagree')

    def identity(self):
        root = Path(self.root)
        if not hasattr(self, '_identity'):
            self._identity = {'graphs': len(self), 'data_sha256': digest_file(root/'processed/data.pt'),
                'smiles_sha256': digest_file(root/'raw/smiles.json'),
                'metadata_sha256': digest_file(root/'raw/stats.json')}
        return dict(self._identity)


def canonical_partitions(root, count):
    """Recover seed-zero cached partitions and verify EVERY ordered SMILES."""
    root = Path(root)
    order = list(range(count))
    random.Random(0).shuffle(order)
    valid = json.loads((root/'valid/raw/smiles.json').read_text())
    test = json.loads((root/'test/raw/smiles.json').read_text())
    n_valid, n_test = len(valid), len(test)
    parts = {'valid': order[:n_valid], 'test': order[n_valid:n_valid+n_test],
             'train': order[n_valid+n_test:]}
    all_smiles = json.loads((root/'raw/smiles.json').read_text())
    for split in SPLITS:
        expected = [all_smiles[i] for i in parts[split]]
        observed = json.loads((root/split/'raw/smiles.json').read_text())
        if expected != observed:
            raise ValueError(f'Cached {split} membership does not match the canonical split; refusing to guess')
    return parts


def validate_manifest(manifest, identity=None, partitions=None):
    if manifest.get('format_version') != 1:
        raise ValueError('Unsupported split-manifest format')
    if identity is not None and manifest['dataset'] != identity:
        raise ValueError('Split manifest belongs to a different processed dataset')
    count = manifest['dataset']['graphs']
    seen = set()
    for split in SPLITS:
        indices = manifest['indices'][split]
        if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
            raise ValueError(f'{split}: empty split or invalid global index')
        if len(indices) != len(set(indices)) or seen.intersection(indices):
            raise ValueError(f'{split}: duplicate or overlapping global indices')
        if manifest['index_hashes'][split] != digest_object(indices):
            raise ValueError(f'{split}: corrupted index list')
        if partitions is not None:
            if not set(indices).issubset(partitions[split]):
                raise ValueError(f'{split}: index moved across canonical partitions')
            if manifest['parent_index_hashes'][split] != digest_object(partitions[split]):
                raise ValueError(f'{split}: canonical partition identity mismatch')
        seen.update(indices)
    # The stored identity binds the semantic contents, not the location on disk.
    body = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    if manifest.get('manifest_sha256') != digest_object(body):
        raise ValueError('Manifest checksum mismatch')
    return manifest


def make_manifest(identity, partitions, seed, *, fraction=None, counts=None, name=None):
    if (fraction is None) == (counts is None):
        raise ValueError('Specify a fraction OR explicit split counts')
    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError('Fraction must be in (0, 1]')
    regime = name or (f'fraction_{fraction:g}' if fraction is not None else 'count_' + '_'.join(str(counts[s]) for s in SPLITS))
    indices = {}
    for split in SPLITS:
        pool = partitions[split]
        size = int(len(pool)*fraction) if counts is None else counts[split]
        if type(size) is not int or not 1 <= size <= len(pool):
            raise ValueError(f'{split}: requested count {size} outside [1, {len(pool)}]')
        # A regime-specific independent RNG avoids accidentally creating nested
        # prefixes, while preserving repeatability for each regime and seed.
        local_seed = int(digest_object([seed, regime, split])[:16], 16)
        indices[split] = list(pool) if size == len(pool) else random.Random(local_seed).sample(pool, size)
    manifest = {'format_version': 1, 'dataset': identity, 'name': regime, 'seed': seed,
                'fraction': fraction, 'indices': indices,
                'parent_index_hashes': {s: digest_object(partitions[s]) for s in SPLITS},
                'index_hashes': {s: digest_object(indices[s]) for s in SPLITS}}
    manifest['manifest_sha256'] = digest_object(manifest)
    return validate_manifest(manifest, partitions=partitions)


def prepare_manifests(store, output, seeds=(0, 1, 2), fractions=DEFAULT_FRACTIONS):
    output = Path(output)
    identity = store.identity()
    partitions = canonical_partitions(store.root, len(store))
    paths = []
    for seed in seeds:
        for fraction in fractions:
            manifest = make_manifest(identity, partitions, seed, fraction=float(fraction))
            add_overlap_audit(manifest, store.smiles)
            path = output / f'{manifest["name"]}_seed{seed}.json'
            save_manifest(path, manifest); paths.append(path)
        manifest = make_manifest(identity, partitions, seed,
                                 counts={'train': 100, 'valid': 50, 'test': 50}, name='total_200')
        add_overlap_audit(manifest, store.smiles)
        path = output/f'total_200_seed{seed}.json'
        save_manifest(path, manifest); paths.append(path)
    return paths


def add_overlap_audit(manifest, smiles):
    sets = {s: {smiles[i] for i in manifest['indices'][s]} for s in SPLITS}
    manifest['cached_canonical_smiles_overlap'] = {f'{a}_{b}': len(sets[a]&sets[b])
        for a,b in [('train','valid'),('train','test'),('valid','test')]}
    manifest['manifest_sha256'] = digest_object({k:v for k,v in manifest.items() if k!='manifest_sha256'})


def save_manifest(path, manifest):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise FileExistsError(f'{path} already contains a different split; nothing overwritten')
    else:
        write_json(path, manifest)
    for split in SPLITS:
        index_path = path.with_name(path.stem + f'.{split}.indices.txt')
        content = ''.join(f'{i}\n' for i in manifest['indices'][split])
        if index_path.exists() and index_path.read_text() != content:
            raise FileExistsError(f'{index_path}: index sidecar differs; nothing overwritten')
        if not index_path.exists():
            index_path.write_text(content)


class IndexedQM9(Dataset):
    def __init__(self, store, manifest, split, vocabulary=None, verify_identity=True):
        self.store = store
        self.manifest = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else manifest
        validate_manifest(self.manifest, store.identity() if verify_identity else None)
        if split not in SPLITS:
            raise ValueError(f'Unknown split {split}')
        self.indices = tuple(self.manifest['indices'][split])
        self.vocabulary = vocabulary or store.vocabulary

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return remap_graph(self.store[self.indices[index]], self.store.vocabulary, self.vocabulary)

    def smiles(self):
        return [self.store.smiles[i] for i in self.indices]

    def training_statistics(self):
        """Use this view only; absent labels retain their vocabulary slots."""
        sizes = Counter()
        counts = {'x': torch.zeros(len(self.vocabulary.atoms), dtype=torch.float64),
                  'edge_attr': torch.zeros(len(self.vocabulary.bonds)+1, dtype=torch.float64),
                  'node_charges': torch.zeros(len(self.vocabulary.charges), dtype=torch.float64)}
        dim_targets = None
        for graph in self:
            n = graph.num_nodes; sizes[n] += 1
            if dim_targets is None:
                dim_targets = int(graph.y.numel()) if getattr(graph, 'y', None) is not None else 0
            counts['x'] += graph.x.double().sum(0)
            counts['node_charges'] += graph.node_charges.double().sum(0)
            counts['edge_attr'][1:] += graph.edge_attr.double().sum(0)
            counts['edge_attr'][0] += n*(n-1)-graph.edge_index.shape[1]
        marginals = {}
        for key, value in counts.items():
            if value.sum() <= 0:
                raise ValueError(f'No observations for {key}')
            marginals[key] = (value/value.sum()).tolist()
        return {'num_graphs': len(self), 'num_nodes_hist': dict(sorted(sizes.items())),
                'num_nodes_min': min(sizes), 'num_nodes_max': max(sizes),
                'num_cls_nodes': len(self.vocabulary.atoms), 'num_cls_edges': len(self.vocabulary.bonds),
                'num_cls_charges': len(self.vocabulary.charges), 'dim_targets': dim_targets,
                'marginals': marginals}
