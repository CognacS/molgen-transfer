"""D4 warm starts: raw weights, independent EMA weights, fresh target priors."""
from contextlib import contextmanager
from copy import deepcopy
import logging
import torch
from omegaconf import OmegaConf
from .common import safe_load
from .vocabulary import Vocabulary


def checkpoint_parameters(checkpoint):
    params = OmegaConf.to_container(OmegaConf.create(checkpoint['hyper_parameters']), resolve=True)
    aux = params.pop('dataset_auxiliary_node_states', None)
    if aux and aux.get('include_in_diffusion', False):
        raise ValueError('Auxiliary-state checkpoints need a separate model adapter')
    params['validation']['do_assignment'] = False
    return params


def checkpoint_info(checkpoint):
    state = checkpoint['state_dict']
    def buffer(suffix):
        values = [v for k, v in state.items() if k.endswith(suffix)]
        if len(values) != 1:
            raise ValueError(f'Expected one buffer {suffix}, found {len(values)}')
        return values[0]
    sizes = buffer('empirical_sampler.property_map').tolist()
    counts = buffer('empirical_sampler.property_histograms').tolist()
    marginals = {field: buffer(f'diffusion_procs_per_data.{name}.marginal').tolist()
                 for field, name in [('x', 'x'), ('edge_attr', 'edge_adjmat'), ('node_charges', 'node_charges')]}
    return {'num_nodes_hist': dict(zip(sizes, counts)), 'num_nodes_min': min(sizes),
            'num_nodes_max': max(sizes), 'num_graphs': int(sum(counts)),
            'num_cls_nodes': len(marginals['x']), 'num_cls_edges': len(marginals['edge_attr'])-1,
            'num_cls_charges': len(marginals['node_charges']), 'dim_targets': 0,
            'marginals': marginals}


def verify_metadata(checkpoint, vocabulary, training_metadata, tolerance=1e-6):
    """Require indexed checkpoint priors to agree with preprocessing metadata.

    This corroborates label ordering; aggregate statistics do not independently
    prove individual molecule membership or identify equal-frequency classes.
    """
    info = checkpoint_info(checkpoint)
    dimensions = (len(vocabulary.atoms), len(vocabulary.bonds), len(vocabulary.charges))
    if dimensions != (info['num_cls_nodes'],info['num_cls_edges'],info['num_cls_charges']):
        raise ValueError('Checkpoint label dimensions disagree with dataset vocabulary')
    errors = {}
    for field in ['x','edge_attr','node_charges']:
        actual = torch.tensor(info['marginals'][field], dtype=torch.float64)
        expected = torch.tensor(training_metadata['marginals'][field], dtype=torch.float64)
        if actual.shape != expected.shape:
            raise ValueError(f'{field}: checkpoint/dataset marginal shape mismatch')
        errors[field] = float((actual-expected).abs().max())
        if not torch.isfinite(actual).all() or errors[field] > tolerance:
            raise ValueError(f'{field}: checkpoint marginals disagree with dataset label ordering')
    expected_hist = {int(k):int(v) for k,v in training_metadata['num_nodes_hist'].items()}
    if info['num_nodes_hist'] != expected_hist:
        raise ValueError('Checkpoint and dataset node-count histograms differ')
    return {'indexed_marginal_max_abs_errors':errors, 'node_histogram_matches':True,
            'tolerance':tolerance}


def build_d4(params, info):
    from src.models.d4.model import DistanceDiscreteDenoisingDiffusionModel
    params = deepcopy(params)
    params['validation']['do_assignment'] = False
    return DistanceDiscreteDenoisingDiffusionModel(
        **OmegaConf.create(params), dataset_info=info,
        console_logger=logging.getLogger('transfer.d4'), test_assignment=None)


def node_input_axis(vocabulary, extra_features):
    return ([('atom', a) for a in vocabulary.atoms] +
            [('feature', i) for i in range(extra_features)] +
            [('charge', c) for c in vocabulary.charges])


def adapt_network(model, source_state, source_vocab, target_vocab):
    """Retain source slots and copy semantic columns if new labels are appended."""
    state = model.state_dict()
    copied, expanded = [], []
    input_key = 'denoising_model.mlp_in_X.0.weight'
    source_extra = source_state[input_key].shape[1]-len(source_vocab.atoms)-len(source_vocab.charges)
    target_extra = state[input_key].shape[1]-len(target_vocab.atoms)-len(target_vocab.charges)
    if source_extra != target_extra:
        raise ValueError('Source and target additional node features differ')
    source_edges, target_edges = ('NO_BOND', *source_vocab.bonds), ('NO_BOND', *target_vocab.bonds)
    axis_rules = {
        'mlp_in_X.0.weight': (1, node_input_axis(source_vocab, source_extra), node_input_axis(target_vocab, target_extra)),
        'mlp_in_E.0.weight': (1, source_edges, target_edges),
    }
    for head, old_labels, new_labels in [('X', source_vocab.atoms, target_vocab.atoms),
                                       ('C', source_vocab.charges, target_vocab.charges),
                                       ('E', source_edges, target_edges),
                                       ('D', source_edges, target_edges)]:
        for suffix in ['weight', 'bias']:
            axis_rules[f'mlp_out_{head}.2.{suffix}'] = (0, old_labels, new_labels)
    for key, target in state.items():
        if not key.startswith('denoising_model.'):
            continue  # retain target empirical sizes, marginals and noise buffers
        if key not in source_state:
            raise ValueError(f'Missing pretrained network tensor {key}')
        source = source_state[key]
        if not torch.isfinite(source).all():
            raise ValueError(f'Nonfinite pretrained weights: {key}')
        short = key[len('denoising_model.'):]
        if source.shape == target.shape:
            state[key] = source.clone(); copied.append(key)
        elif short in axis_rules:
            axis, old_labels, new_labels = axis_rules[short]
            if source.shape[axis] != len(old_labels) or target.shape[axis] != len(new_labels):
                raise ValueError(f'Cannot map head dimensions for {key}')
            other_axes = [i for i in range(source.ndim) if i != axis]
            if any(source.shape[i] != target.shape[i] for i in other_axes):
                raise ValueError(f'Changed hidden architecture for {key}')
            updated = target.clone()
            for i, label in enumerate(old_labels):
                if label not in new_labels:
                    raise ValueError(f'Source label discarded: {label}')
                j = new_labels.index(label)
                updated.select(axis, j).copy_(source.select(axis, i))
            state[key] = updated; expanded.append(key)
        else:
            raise ValueError(f'Unexplained network shape change: {key} {source.shape} -> {target.shape}')
    unexpected = [k for k in source_state if k.startswith('denoising_model.') and k not in state]
    if unexpected:
        raise ValueError(f'Unexpected pretrained network tensors: {unexpected}')
    model.load_state_dict(state, strict=True)
    return {'copied_network_tensors': len(copied), 'expanded_network_tensors': expanded,
            'target_priors_rebuilt': True, 'source_optimizer_loaded': False,
            'source_only_labels_masked': False}


class ContinuedEMA:
    """Named-parameter EMA with source-step offset and target-local buffers.

    Source warmup is already over at step 85400. New optimizer step zero must
    not reset its EMA shadow or repeat the source warmup. Nonlearned priors are
    never averaged with source statistics.
    """
    def __init__(self, model, shadow=None, *, decay=.999, every=10, start_step=3000, source_step=0):
        if not 0 <= decay < 1 or every < 1:
            raise ValueError('Invalid EMA policy')
        self.decay, self.every, self.start_step = decay, every, start_step
        self.source_step, self.target_steps, self.target_updates = int(source_step), 0, 0
        self.shadow = {n: (shadow[n] if shadow is not None else p).detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.target_steps += 1
        step = self.source_step+self.target_steps
        params = dict(model.named_parameters())
        if step < self.start_step:
            self.shadow = {n: params[n].detach().clone() for n in self.shadow}
        elif step % self.every == 0:
            for name, value in self.shadow.items():
                self.shadow[name] = value.to(params[name].device)
                self.shadow[name].lerp_(params[name].detach(), 1-self.decay)
            self.target_updates += 1

    @contextmanager
    def apply(self, model):
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.shadow}
        with torch.no_grad():
            for n, value in self.shadow.items():
                params[n].copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for n, value in backup.items():
                    params[n].copy_(value)

    def state_dict(self):
        return {'decay': self.decay, 'every': self.every, 'start_step': self.start_step,
                'source_step': self.source_step, 'target_steps': self.target_steps,
                'target_updates': self.target_updates,
                'shadow': {n: p.cpu().clone() for n, p in self.shadow.items()}}

    def load_state_dict(self, state):
        if set(state['shadow']) != set(self.shadow):
            raise ValueError('EMA parameter identities differ')
        for key in ['decay', 'every', 'start_step', 'source_step', 'target_steps', 'target_updates']:
            setattr(self, key, state[key])
        self.shadow = {n: p.clone() for n, p in state['shadow'].items()}


def initialize_pair(raw, averaged, source_vocab, persistent_vocab, info, *, scratch=False,
                    ema_decay=.999, ema_every=10, ema_start=3000):
    if raw.get('epoch') != averaged.get('epoch') or raw.get('global_step') != averaged.get('global_step'):
        raise ValueError('Raw and EMA checkpoints are from different training steps')
    if checkpoint_parameters(raw) != checkpoint_parameters(averaged):
        raise ValueError('Raw and EMA architectures/configurations differ')
    params = checkpoint_parameters(raw)
    model = build_d4(params, info)
    if scratch:
        report = {'source_optimizer_loaded': False, 'scratch': True, 'source_only_labels_masked': False}
        ema = ContinuedEMA(model, decay=ema_decay, every=ema_every, start_step=ema_start)
    else:
        report = adapt_network(model, raw['state_dict'], source_vocab, persistent_vocab)
        raw_weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        adapt_network(model, averaged['state_dict'], source_vocab, persistent_vocab)
        shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(raw_weights[n])
        source_step = raw.get('callbacks', {}).get('EMA', {}).get('cur_step')
        if source_step is None:
            source_step = raw['global_step']
        ema = ContinuedEMA(model, shadow, decay=ema_decay, every=ema_every,
                           start_step=ema_start, source_step=source_step)
    return model, ema, params, report


def load_reference(path, vocabulary):
    checkpoint = safe_load(path)
    saved_vocab = checkpoint.get('transfer_vocabulary')
    if saved_vocab is not None:
        vocabulary = Vocabulary.from_metadata(saved_vocab)
    info = checkpoint_info(checkpoint)
    if (len(vocabulary.atoms), len(vocabulary.bonds), len(vocabulary.charges)) != (
            info['num_cls_nodes'], info['num_cls_edges'], info['num_cls_charges']):
        raise ValueError('Reference checkpoint vocabulary does not match its serialized priors')
    model = build_d4(checkpoint_parameters(checkpoint), info)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model, vocabulary, checkpoint
