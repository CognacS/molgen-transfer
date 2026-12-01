"""Reuse the original D4/QM9 metric implementations in the standalone loop."""
from contextlib import contextmanager
import time
import numpy as np
import torch


def reset_denoising(model, split):
    for metric in model.metrics[split].values():
        metric.reset()


def denoising_values(model, split):
    return {name: float(metric.compute()) if metric.update_count else None
            for name, metric in model.metrics[split].items()}


@torch.no_grad()
def evaluate_denoising(config, model, ema, view, split):
    from torch_geometric.loader import DataLoader
    key = 'VALID' if split == 'valid' else 'TEST'
    reset_denoising(model, key)
    was_training = model.training
    # Held-out denoising uses EMA, as in the original evaluation callback.
    try:
        with ema.apply(model):
            model.eval()
            loader = DataLoader(view, batch_size=config['batch_size'], shuffle=False,
                                drop_last=False, num_workers=config['num_workers'])
            for batch in loader:
                true, predicted = model.compute_true_pred_denoising(model.prepare_batch(batch.to(model.device)))
                _, logs = model.train_loss(predicted, true, reduce=False, ret_log=True)
                model.compute_metrics(logs, predicted, true, split=key)
        return denoising_values(model, key)
    finally:
        model.train(was_training)


@contextmanager
def sampling_measurement(device):
    """Original sampling wall time and absolute peak CUDA allocation (bytes)."""
    cuda = str(device).startswith('cuda')
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    result = {}
    started = time.perf_counter()
    yield result
    if cuda:
        torch.cuda.synchronize(device)
    result['sampling_time'] = time.perf_counter()-started
    # CPU memory is not equivalent to the original CUDA metric.
    result['sampling_memory'] = torch.cuda.max_memory_allocated(device) if cuda else None


def sampling_metrics(graphs, vocabulary, training_smiles, reference_graphs):
    from src.data.simple_transforms.molecular import GraphToMoleculeConverter
    from src.evaluation.metrics.sampling import (ValidMoleculeMetric, UniqueMoleculeMetric,
        NovelMoleculeMetric, EdgeTypeDistributionMetric, BondDistanceDistributionMetric)
    converter = GraphToMoleculeConverter(dict(enumerate(vocabulary.atoms)),
        dict(enumerate(vocabulary.bonds)), dict(enumerate(map(float, vocabulary.charges))),
        relaxed=True, include_pos=True, include_charges=True)
    valid = ValidMoleculeMetric()(converter(graphs))
    unique = UniqueMoleculeMetric()(valid.pop('valid_smiles'))
    novel = NovelMoleculeMetric(training_smiles)(unique.pop('unique_smiles'))
    novel.pop('novel_smiles')
    # The original spatial metrics use SINGLE, DOUBLE, TRIPLE, AROMATIC slots.
    if tuple(vocabulary.bonds) != ('SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC')[:len(vocabulary.bonds)]:
        raise ValueError('Original spatial metrics require canonical bond slots')
    spatial = EdgeTypeDistributionMetric()(graphs)
    if any(graph.edge_index.numel() for graph in graphs) and any(graph.edge_index.numel() for graph in reference_graphs):
        spatial.update(BondDistanceDistributionMetric(reference_graphs)(graphs))
    else:
        spatial.update(bond_distance=None, bond_distance_status='no_bonds')
    nodes = [graph.num_nodes for graph in graphs]
    degrees = [torch.bincount(graph.edge_index[1], minlength=graph.num_nodes).numpy() for graph in graphs]
    all_degrees = np.concatenate(degrees)
    degree_bins = np.arange(all_degrees.min()-.5, all_degrees.max()+1.5)
    histograms = {}
    for name, values, bins in [('num_nodes_hist', nodes, np.arange(min(nodes)-.5, max(nodes)+1.5)),
                              ('num_edges_hist_first', degrees[0], degree_bins),
                              ('num_edges_hist', all_degrees, degree_bins)]:
        counts, edges = np.histogram(values, bins=bins, density=True)
        histograms[name] = {'counts': counts.tolist(), 'bins': edges.tolist()}
    return {**valid, **unique, **novel, **spatial, 'histograms': histograms}
