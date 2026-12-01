"""Persistent source label identities and semantic tensor-column remapping."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Vocabulary:
    atoms: tuple
    bonds: tuple
    charges: tuple

    @classmethod
    def from_metadata(cls, metadata):
        return cls(tuple(metadata['atom_types']), tuple(metadata['bond_types']),
                   tuple(int(c) for c in metadata['charges']))

    def to_dict(self):
        return {'atom_types': list(self.atoms), 'bond_types': list(self.bonds),
                'charges': list(self.charges)}

    def union(self, target):
        def extend(source, values):
            return tuple(source) + tuple(x for x in values if x not in source)
        return Vocabulary(extend(self.atoms, target.atoms), extend(self.bonds, target.bonds),
                          extend(self.charges, target.charges))

    def mapping_from(self, other):
        return {'x': [self.atoms.index(x) for x in other.atoms],
                'edge_attr': [self.bonds.index(x) for x in other.bonds],
                'node_charges': [self.charges.index(x) for x in other.charges]}


def remap_categories(value, mapping, width):
    indices = value.argmax(-1) if value.ndim == 2 else value.long()
    mapped = torch.as_tensor(mapping, device=value.device)[indices]
    return F.one_hot(mapped, num_classes=width).to(torch.float32)


def remap_graph(graph, native, persistent):
    result = graph.clone()
    mappings = persistent.mapping_from(native)
    for attr, width in [('x', len(persistent.atoms)), ('edge_attr', len(persistent.bonds)),
                        ('node_charges', len(persistent.charges))]:
        setattr(result, attr, remap_categories(getattr(result, attr), mappings[attr], width))
    return result
