"""Short, isolated transfer diagnostic; no changes to the training/model code.

Run from the repository root with the usual prepared Core dataset/checkpoint inputs.
The same seed is replayed for every sample bank; inference never consumes training RNG.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import csv
import json
import time
from collections import Counter, defaultdict
from contextlib import nullcontext

import networkx as nx
import torch
from rdkit import Chem, RDLogger
from torch_geometric.loader import DataLoader

from src.transfer_learning.common import (atomic_torch_save, digest_file, isolated_rng,
                                           write_json)
from src.transfer_learning.evaluation import largest_smiles, pack_graphs
from src.transfer_learning.runner import (load_config, load_views, initialize,
                                          model_code_identity, save_checkpoint)
from src.transfer_learning.training import TrainingBatches

ATOMS = frozenset(('C', 'N', 'O', 'F'))
OUTPUT = ROOT / 'outputs/uniqueness_audit'
CHECKPOINTS = ROOT / 'checkpoints/uniqueness_audit'


def canonical_full(mol):
    try:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) or None
    except (RuntimeError, ValueError):
        return None


def predicates(nodes, atoms):
    """Evaluate criteria on the complete graph, before any fragment reduction."""
    compatible = set(atoms).issubset(ATOMS)
    return {'unfiltered': True, 'nodes_1_9': 1 <= nodes <= 9,
            'nodes_7_9': 7 <= nodes <= 9, 'atoms_CFNO': compatible,
            'joint_1_9_CFNO': 1 <= nodes <= 9 and compatible,
            'joint_7_9_CFNO': 7 <= nodes <= 9 and compatible}


def molecule_records(smiles):
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            raise ValueError('Invalid cached reference SMILES: ' + text)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        yield mol, atoms, canonical_full(mol), largest_smiles(mol)


def build_references(zinc_smiles, target_smiles):
    references = {name: {'molecules': 0, 'full': set(), 'largest': set(),
                         'node_histogram': Counter()}
                  for name in predicates(1, ['C'])}
    filtered = []
    for index, (mol, atoms, full, largest) in enumerate(molecule_records(zinc_smiles)):
        matches = predicates(len(atoms), atoms)
        for name, keep in matches.items():
            if keep:
                ref = references[name]
                ref['molecules'] += 1
                ref['node_histogram'][len(atoms)] += 1
                if full:
                    ref['full'].add(full)
                if largest:
                    ref['largest'].add(largest)
        if matches['nodes_1_9']:
            filtered.append({'source_index': index, 'full_smiles': full,
                             'largest_smiles': largest, 'nodes': len(atoms), **matches})
    target = {'full': set(), 'largest': set()}
    for _, _, full, largest in molecule_records(target_smiles):
        if full:
            target['full'].add(full)
        if largest:
            target['largest'].add(largest)
    summary = {name: {'molecules': ref['molecules'],
                      'unique_full': len(ref['full']), 'unique_largest': len(ref['largest']),
                      'node_histogram': dict(ref['node_histogram'])}
               for name, ref in references.items()}
    return references, target, summary, filtered


def labels(tensor):
    return (tensor.argmax(-1) if tensor.ndim == 2 else tensor).tolist()


def graph_molecule(graph, vocab):
    atoms = [vocab.atoms[i] for i in labels(graph.x)]
    charges = [vocab.charges[i] for i in labels(graph.node_charges)]
    mol, topology = Chem.RWMol(), nx.Graph()
    for i, (symbol, charge) in enumerate(zip(atoms, charges)):
        atom = Chem.Atom(symbol)
        atom.SetFormalCharge(int(charge))
        mol.AddAtom(atom)
        topology.add_node(i, label=f'{symbol}:{charge}')
    for (a, b), category in zip(graph.edge_index.T.tolist(), labels(graph.edge_attr)):
        if a < b:
            bond = vocab.bonds[category]
            mol.AddBond(a, b, getattr(Chem.BondType, bond))
            topology.add_edge(a, b, label=bond)
    return mol.GetMol(), topology, atoms


class ExactIdentities:
    """Hash for bucketing only; verify every equality by labeled isomorphism."""
    def __init__(self):
        self.buckets = defaultdict(list)
        self.count = 0

    def identify(self, graph):
        key = nx.weisfeiler_lehman_graph_hash(graph, node_attr='label', edge_attr='label')
        for other, identity in self.buckets[key]:
            if nx.is_isomorphic(graph, other,
                                node_match=nx.algorithms.isomorphism.categorical_node_match('label', None),
                                edge_match=nx.algorithms.isomorphism.categorical_edge_match('label', None)):
                return identity
        identity = self.count
        self.count += 1
        self.buckets[key].append((graph.copy(), identity))
        return identity


def audit(graphs, vocabulary, references, target):
    identities = ExactIdentities()
    rows, node_hist, atom_hist = [], Counter(), Counter()
    fragment_hist, largest_node_hist, largest_atoms = Counter(), Counter(), Counter()
    criteria_counts = Counter()
    for i, graph in enumerate(graphs):
        mol, topology, atoms = graph_molecule(graph, vocabulary)
        full, largest = canonical_full(mol), largest_smiles(mol)
        components = list(nx.connected_components(topology))
        largest_nodes = max(components, key=len)
        for node in largest_nodes:
            largest_atoms[atoms[node]] += 1
        largest_node_hist[len(largest_nodes)] += 1
        node_hist[len(atoms)] += 1
        atom_hist.update(atoms)
        fragment_hist[len(components)] += 1
        criteria = predicates(len(atoms), atoms)
        criteria_counts.update(k for k, v in criteria.items() if v)
        row = {'sample': i, 'full_graph_id': identities.identify(topology),
               'nodes': len(atoms), 'atoms': ','.join(sorted(set(atoms))),
               'components': len(components), 'largest_nodes': len(largest_nodes),
               'full_smiles': full, 'largest_smiles': largest,
               'full_valid': full is not None, 'largest_valid': largest is not None,
               'target_full_match': full is not None and full in target['full'],
               'target_largest_match': largest is not None and largest in target['largest'],
               **criteria}
        for name, ref in references.items():
            row[f'zinc_{name}_full_match'] = full is not None and full in ref['full']
            row[f'zinc_{name}_largest_match'] = largest is not None and largest in ref['largest']
        rows.append(row)
    full_valid = [r for r in rows if r['full_valid']]
    valid = [r for r in rows if r['largest_valid']]
    unique = {r['largest_smiles'] for r in valid}
    full_unique = {r['full_smiles'] for r in full_valid}
    duplicates = Counter(r['largest_smiles'] for r in valid)
    collapsed = defaultdict(set)
    for r in valid:
        collapsed[r['largest_smiles']].add(r['full_graph_id'])
    comparison = {}
    for name, ref in {**references, 'target_training': target}.items():
        comparison[name] = {
            'full_matching_samples': sum(r['full_smiles'] in ref['full'] for r in full_valid),
            'full_matching_unique': len(full_unique & ref['full']),
            'largest_matching_samples': sum(r['largest_smiles'] in ref['largest'] for r in valid),
            'largest_matching_unique': len(unique & ref['largest'])}
    return {'samples': len(rows), 'full_graph_unique_all': identities.count,
            'full_graph_uniqueness_all': identities.count / len(rows),
            'full_valid': len(full_valid), 'full_unique_valid': len(full_unique),
            'full_uniqueness_valid': len(full_unique)/len(full_valid) if full_valid else None,
            'largest_valid': len(valid), 'largest_unique_valid': len(unique),
            'largest_validity': len(valid)/len(rows),
            'largest_uniqueness': len(unique)/len(valid) if valid else None,
            'largest_novel_unique_target': len(unique-target['largest']),
            'largest_novelty_target': len(unique-target['largest'])/len(unique) if unique else None,
            'node_histogram': dict(node_hist), 'atom_counts': dict(atom_hist),
            'largest_node_histogram': dict(largest_node_hist),
            'largest_atom_counts': dict(largest_atoms),
            'component_histogram': dict(fragment_hist),
            'compatible_samples': dict(criteria_counts), 'overlap': comparison,
            'top_repeated_largest': [
                {'smiles': smi, 'samples': count, 'distinct_full_graphs': len(collapsed[smi]),
                 'target_training': smi in target['largest'],
                 **{f'zinc_{name}': smi in ref['largest'] for name, ref in references.items()}}
                for smi, count in duplicates.most_common(25)]}, rows


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    CHECKPOINTS.mkdir(parents=True, exist_ok=False)
    RDLogger.DisableLog('rdApp.error')
    config = load_config(config_name='finetune/total_200', overrides=[
        'device=cuda', 'cpu_threads=5', 'batch_size=100', 'drop_last=false',
        'max_steps=1000', 'wandb.enabled=false'])
    torch.set_num_threads(config['cpu_threads'])
    store, manifest, _ = load_views(config)
    model, ema, optimizer, params, vocab, views, provenance = initialize(config, store, manifest)
    model.to('cuda')
    generator = torch.Generator().manual_seed(config['train_seed'])
    loader = DataLoader(views['train'], batch_size=100, shuffle=True, drop_last=False,
                        num_workers=0, generator=generator)
    batches = TrainingBatches(loader, generator)
    identity = {'purpose': 'early_uniqueness_diagnostic',
                'script_sha256': digest_file(Path(__file__)),
                'model_code_sha256': model_code_identity(),
                'split_manifest_sha256': manifest['manifest_sha256'],
                'sampling_seed': config['evaluation']['seed'], 'sampling_batch_size': 1000,
                'snapshot_steps': [0, 10, 100, 1000], 'config': config}
    write_json(OUTPUT/'provenance.json', {'identity': identity, 'initialization': provenance,
               'hardware': torch.cuda.get_device_name(), 'torch': str(torch.__version__)})
    write_json(OUTPUT/'split_manifest.json', manifest)
    target_graphs = [views['train'][i] for i in range(len(views['train']))]
    node_counts, atom_counts = Counter(), Counter()
    for graph in target_graphs:
        node_counts[graph.num_nodes] += 1
        atom_counts.update(vocab.atoms[i] for i in labels(graph.x))
    print('Initializing source comparison populations', flush=True)
    zinc_path = ROOT/config['zinc_root']/'train/raw/smiles.json'
    references, target, ref_summary, filtered = build_references(
        json.loads(zinc_path.read_text()), views['train'].smiles())
    write_csv(OUTPUT/'zinc_size_filtered_reference.csv', filtered)
    result = {'identity': identity, 'target_training': {'molecules': len(target_graphs),
              'nodes': dict(node_counts), 'atoms': dict(atom_counts)},
              'source_populations': ref_summary, 'source_smiles_sha256': digest_file(zinc_path),
              'banks': {}}
    write_json(OUTPUT/'report.json', result)
    history = []

    def snapshot(step):
        save_checkpoint(CHECKPOINTS/f'step_{step:06d}.ckpt', model, ema, optimizer, params,
                        vocab, manifest, identity, batches.target_epochs, generator, history,
                        progress=batches.state_dict())
        for kind in (['ema', 'raw'] if step == 1000 else ['ema']):
            name = f'step_{step:06d}_{kind}'
            print(f'Sampling {name}: 1000 graphs, batch_size=1000', flush=True)
            model.eval()
            before = time.time()
            with isolated_rng(config['evaluation']['seed']):
                with (ema.apply(model) if kind == 'ema' else nullcontext()):
                    with torch.inference_mode():
                        graphs = model.sample(1000, batch_size=1000)
            assert len(graphs) == 1000
            atomic_torch_save(OUTPUT/f'{name}_samples.pt', {
                'graphs': pack_graphs(graphs), 'vocabulary': vocab.to_dict(),
                'identity': identity, 'target_steps': step, 'weight_kind': kind})
            stats, rows = audit(graphs, vocab, references, target)
            stats['sampling_and_audit_seconds'] = time.time()-before
            write_csv(OUTPUT/f'{name}_samples.csv', rows)
            result['banks'][name] = stats
            result['elapsed_seconds'] = time.time()-started
            write_json(OUTPUT/'report.json', result)
            print(json.dumps({'bank': name, **{k: stats[k] for k in [
                'full_graph_unique_all', 'full_valid', 'largest_valid',
                'largest_unique_valid', 'node_histogram', 'atom_counts']}}), flush=True)
        model.train()

    snapshot(0)
    for step in range(1, 1001):
        batch = model.prepare_batch(batches.next().to('cuda'))
        optimizer.zero_grad(set_to_none=True)
        true, predicted = model.compute_true_pred_denoising(batch)
        loss, _ = model.train_loss(predicted, true, ret_log=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.denoising_model.parameters(),
                                      config['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        assert ema.target_steps == step
        if step % 10 == 0:
            history.append({'target_steps': step, 'loss': float(loss.detach())})
        if step % 100 == 0:
            print(f'Training step {step}/1000, loss={float(loss.detach()):.6f}', flush=True)
        if step in (10, 100, 1000):
            snapshot(step)
    write_json(OUTPUT/'training_history.json', history)
    print('Diagnostic complete; all checkpoints and sample banks saved.', flush=True)


if __name__ == '__main__':
    main()
