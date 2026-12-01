"""Replay the deterministic cohort shuffle when resuming within a dataset pass."""
from .common import isolated_rng


class TrainingBatches:
    def __init__(self, loader, generator, *, max_batches=None, progress=None):
        self.loader, self.generator = loader, generator
        self.loader_length = len(loader)
        self.steps_per_epoch = min(self.loader_length, max_batches or self.loader_length)
        if self.steps_per_epoch < 1:
            raise ValueError('Training loader has no batches')
        progress = progress or {}
        if progress.get('steps_per_epoch', self.steps_per_epoch) != self.steps_per_epoch:
            raise ValueError('Resumed training loader length differs')
        self.epochs_completed = progress.get('epochs_completed', 0)
        self.batches_in_epoch = progress.get('batches_in_epoch', 0)
        self.epoch_start_loader_rng = progress.get('epoch_start_loader_rng')
        if not 0 <= self.batches_in_epoch < self.steps_per_epoch:
            raise ValueError('Invalid resumed batch position')
        if self.batches_in_epoch and self.epoch_start_loader_rng is None:
            raise ValueError('Mid-epoch resume requires the epoch shuffle RNG state')
        self.iterator = None

    @property
    def target_epochs(self):
        return self.epochs_completed+self.batches_in_epoch/self.steps_per_epoch

    def state_dict(self):
        return {'epochs_completed': self.epochs_completed, 'batches_in_epoch': self.batches_in_epoch,
                'epoch_start_loader_rng': self.epoch_start_loader_rng,
                'steps_per_epoch': self.steps_per_epoch}

    def next(self):
        if self.iterator is None:
            if self.batches_in_epoch:
                self.generator.set_state(self.epoch_start_loader_rng)
                # Replaying skipped data must not consume the model's training RNG.
                with isolated_rng(0):
                    self.iterator = iter(self.loader)
                    for _ in range(self.batches_in_epoch):
                        next(self.iterator)
            else:
                self.epoch_start_loader_rng = self.generator.get_state().clone()
                self.iterator = iter(self.loader)
        batch = next(self.iterator)
        self.batches_in_epoch += 1
        if self.batches_in_epoch == self.steps_per_epoch:
            if self.steps_per_epoch == self.loader_length:
                # Exhaust RandomSampler too: its final RNG consumption matters.
                try:
                    next(self.iterator)
                except StopIteration:
                    pass
                else:
                    raise RuntimeError('Training loader yielded more batches than its length')
            self.epochs_completed += 1
            self.batches_in_epoch = 0
            self.epoch_start_loader_rng = None
            self.iterator = None
        return batch
