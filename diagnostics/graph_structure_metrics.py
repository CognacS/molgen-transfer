"""Whole-graph structural audits on all draws, without chemistry/fragment filtering."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import networkx as nx


def labels(value):
    return (value.argmax(-1) if value.ndim == 2 else value).tolist()


class Identities:
    def __init__(self):
        self.buckets = defaultdict(list)
        self.count = 0

    def identify(self, graph):
        # WL is only a search index. An exact label-preserving isomorphism test
        # determines equality, including when hashes collide.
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


def structural_metrics(graphs, vocabulary):
    """Accept tensor dictionaries or SparseGraphs; ignore coordinates/stereochemistry."""
    atoms, bonds, charges = (vocabulary[k] for k in ('atom_types', 'bond_types', 'charges'))
    identities = Identities()
    components_hist, fragment_hist, nodes_hist = Counter(), Counter(), Counter()
    largest_hist, atom_counts, atom_presence, composition_hist = Counter(), Counter(), Counter(), Counter()
    per_atom_hist = {atom: Counter() for atom in atoms}
    topology_counts, largest_fractions, rows = Counter(), [], []
    for index, value in enumerate(graphs):
        data = value if isinstance(value, dict) else value.to_dict()
        symbols = [atoms[i] for i in labels(data['x'])]
        formal_charges = [charges[i] for i in labels(data['node_charges'])]
        if not symbols or len(formal_charges) != len(symbols):
            raise ValueError('Empty graph or atom/charge length mismatch')
        graph = nx.Graph()
        for node, (symbol, charge) in enumerate(zip(symbols, formal_charges)):
            graph.add_node(node, label=f'{symbol}:{int(charge)}')
        for (a, b), category in zip(data['edge_index'].T.tolist(), labels(data['edge_attr'])):
            if a == b or a not in graph or b not in graph:
                raise ValueError('Invalid molecular edge endpoint')
            label = bonds[category]
            if graph.has_edge(a, b) and graph.edges[a, b]['label'] != label:
                raise ValueError('Inconsistent reverse edge labels')
            graph.add_edge(a, b, label=label)
        sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
        assert sum(sizes) == len(symbols)
        identity = identities.identify(graph)
        composition = Counter(symbols)
        composition_key = '|'.join(f'{a}:{n}' for a, n in sorted(composition.items()))
        topology_counts[identity] += 1
        components_hist[len(sizes)] += 1
        fragment_hist.update(sizes)
        nodes_hist[len(symbols)] += 1
        largest_hist[sizes[0]] += 1
        atom_counts.update(composition)
        atom_presence.update(composition.keys())
        composition_hist[composition_key] += 1
        for atom in atoms:
            per_atom_hist[atom][composition[atom]] += 1
        largest_fractions.append(sizes[0]/len(symbols))
        rows.append({'sample': index, 'full_graph_id': identity, 'num_nodes': len(symbols),
                     'num_components': len(sizes), 'fragment_sizes': json.dumps(sizes),
                     'largest_fragment_nodes': sizes[0],
                     'largest_fragment_fraction': sizes[0]/len(symbols),
                     'atom_composition': composition_key})
    count, total_atoms = len(rows), sum(atom_counts.values())
    if not count:
        raise ValueError('No generated samples')
    fragments = sum(fragment_hist.values())
    report = {
        'samples': count, 'full_graph_unique': identities.count,
        'full_graph_uniqueness': identities.count/count,
        'connected_samples': components_hist[1], 'connected_fraction': components_hist[1]/count,
        'disconnected_samples': count-components_hist[1],
        'total_fragments': fragments,
        'mean_num_components': fragments/count,
        'mean_fragment_size': total_atoms/fragments,
        'mean_num_nodes': total_atoms/count,
        'mean_largest_fragment_fraction': sum(largest_fractions)/count,
        'num_components_histogram': dict(sorted(components_hist.items())),
        'fragment_size_histogram': dict(sorted(fragment_hist.items())),
        'fragment_node_fraction': {k:k*v/total_atoms for k,v in sorted(fragment_hist.items())},
        'num_nodes_histogram': dict(sorted(nodes_hist.items())),
        'largest_fragment_size_histogram': dict(sorted(largest_hist.items())),
        'atom_counts': {a:atom_counts[a] for a in atoms},
        'atom_fractions': {a:atom_counts[a]/total_atoms for a in atoms},
        'graphs_with_atom_fraction': {a:atom_presence[a]/count for a in atoms},
        'atom_count_per_graph_histograms': {a:dict(sorted(h.items())) for a,h in per_atom_hist.items()},
        'atom_composition_histogram': dict(composition_hist.most_common()),
        'full_graph_multiplicity_histogram': dict(sorted(Counter(topology_counts.values()).items())),
        'definition': 'all sampled graphs; no sanitization or largest-fragment selection; '
                      'exact atom-type/formal-charge/bond-type labeled isomorphism; '
                      'coordinates, stereochemistry and node order ignored',
        'fragment_distribution_weighting': 'fragment_size_histogram counts each component once; '
                                            'fragment_node_fraction weights by its atom count'}
    return report, rows


def histogram(hist):
    hist = {int(k):v for k,v in hist.items()}
    first, last = min(hist), max(hist)
    return {'_type': 'histogram', 'values': [hist.get(i, 0) for i in range(first, last+1)],
            'bins': [i-.5 for i in range(first, last+2)]}


def summary_metrics(report, prefix):
    result = {f'{prefix}/{k}':v for k,v in report.items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for key in ['num_components_histogram', 'fragment_size_histogram', 'num_nodes_histogram',
                'largest_fragment_size_histogram']:
        result[f'{prefix}/{key}'] = histogram(report[key])
    for key in ['atom_counts', 'atom_fractions', 'graphs_with_atom_fraction']:
        result.update({f'{prefix}/{key}/{a}':v for a,v in report[key].items()})
    for atom, hist in report['atom_count_per_graph_histograms'].items():
        result[f'{prefix}/atom_count_per_graph/{atom}'] = histogram(hist)
    return result


def save_report(directory, report, rows):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (directory/'per_graph.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
