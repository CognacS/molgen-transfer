"""Largest-fragment chemistry metrics, target-only novelty, and held-out FCD."""
import warnings
import numpy as np
import torch
from rdkit import Chem
from .common import digest_object


def largest_smiles(molecule):
    fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=False)
    if not fragments:
        return None
    largest = max(fragments, key=lambda m: m.GetNumAtoms())
    try:
        Chem.SanitizeMol(largest)
        return Chem.MolToSmiles(largest, canonical=True, isomericSmiles=False) or None
    except (RuntimeError, ValueError):
        return None


def graph_smiles(graph, vocabulary):
    mol = Chem.RWMol()
    def labels(value):
        return (value.argmax(-1) if value.ndim == 2 else value).tolist()
    for atom, charge in zip(labels(graph.x), labels(graph.node_charges)):
        item = Chem.Atom(vocabulary.atoms[atom])
        item.SetFormalCharge(int(vocabulary.charges[charge])); mol.AddAtom(item)
    bond_types = {name: getattr(Chem.BondType, name) for name in vocabulary.bonds}
    for (a, b), label in zip(graph.edge_index.T.tolist(), labels(graph.edge_attr)):
        if a < b:
            mol.AddBond(a, b, bond_types[vocabulary.bonds[label]])
    return largest_smiles(mol.GetMol())


def canonical_reference(smiles):
    result = []
    for text in smiles:
        molecule = Chem.MolFromSmiles(text, sanitize=False)
        value = largest_smiles(molecule) if molecule is not None else None
        if value is None:
            raise ValueError('Invalid molecule in the declared reference cohort')
        result.append(value)
    return result


class FCDCalculator:
    """Real ChemNet FCD; reference activations cached for this evaluator."""
    def __init__(self, device='cpu', batch_size=128):
        self.device, self.batch_size = device, batch_size
        self.metric = None
        self.references = {}

    def __call__(self, generated, reference):
        if self.metric is None:
            from fcd_torch import FCD
            self.metric = FCD(device=self.device, n_jobs=1, batch_size=self.batch_size)
        key = digest_object(reference)
        if key not in self.references:
            self.references[key] = self.metric.precalc(reference)
        result = float(self.metric(gen=generated, pref=self.references[key]))
        if not np.isfinite(result):
            raise ValueError('FCD returned a nonfinite value')
        return result


def chemical_metrics(graphs, vocabulary, training_smiles, reference_smiles, fcd=None):
    train = set(canonical_reference(training_smiles))
    reference = canonical_reference(reference_smiles)
    generated = [graph_smiles(graph, vocabulary) for graph in graphs]
    valid = [value for value in generated if value is not None]
    unique = set(valid)
    novel = unique-train
    result = {'generated': len(graphs), 'valid': len(valid),
              'validity': len(valid)/len(graphs) if graphs else None,
              'unique_valid': len(unique),
              'uniqueness': len(unique)/len(valid) if valid else None,
              'novel_unique': len(novel),
              'novelty': len(novel)/len(unique) if unique else None,
              'novelty_reference': 'fine_tuning_training_cohort_only',
              'reference_molecules': len(reference),
              'reference_sha256': digest_object(reference),
              'training_reference_sha256': digest_object(sorted(train)),
              'training_reference_overlap': len(train.intersection(reference)),
              'small_reference_warning': len(reference) < 1000,
              'fcd': None, 'fcd_status': 'disabled' if fcd is None else 'insufficient_samples',
              'validity_definition': 'largest_fragment_before_sanitization; no connectivity/geometry criterion'}
    if result['small_reference_warning']:
        warnings.warn(f'FCD reference has only {len(reference)} molecules; report alongside the same-regime baseline, not as a sample-size-independent score.', RuntimeWarning)
    if fcd is not None and len(valid) >= 2 and len(reference) >= 2:
        result['fcd'] = fcd(valid, reference)
        result['fcd_status'] = 'computed'
    return result


def pack_graphs(graphs):
    return [{k: v.detach().cpu() for k, v in graph.to_dict().items()
             if isinstance(v, torch.Tensor)} for graph in graphs]


def unpack_graphs(values):
    from src.datatypes.sparse import SparseGraph
    return [SparseGraph(**value) for value in values]
