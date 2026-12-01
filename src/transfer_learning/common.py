"""Artifact identity, isolated RNG streams, and restricted checkpoint loading."""
from contextlib import contextmanager
from pathlib import Path
import collections
import os
import tempfile
import hashlib
import json
import random
import typing
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, suffix='.tmp', delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)



def safe_load(path, extra_classes=()):
    """Never fall back to unrestricted unpickling of archived checkpoints."""
    allowed = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode,
               typing.Any, dict, list, int, collections.defaultdict, *extra_classes]
    previous = list(torch.serialization.get_safe_globals())
    torch.serialization.add_safe_globals(allowed)
    try:
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_rng(seed):
    """Evaluation must not advance the training RNG stream."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        seed_all(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
