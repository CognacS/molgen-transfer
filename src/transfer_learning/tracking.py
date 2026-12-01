"""Online experiment tracking; checkpoints remain in Core model storage."""
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass


@dataclass
class HistogramData:
    counts: list
    bins: list


class Tracking:
    def __init__(self, run=None):
        self.run = run

    def log(self, values):
        if self.run is not None:
            import wandb
            values = {key: wandb.Histogram(np_histogram=(value.counts, value.bins))
                      if isinstance(value, HistogramData) else value for key, value in values.items()}
            self.run.log(values)

    def metadata(self):
        if self.run is None:
            return None
        return {'id': self.run.id, 'url': self.run.url,
                'entity': self.run.entity, 'project': self.run.project}


@contextmanager
def tracking(config, root):
    settings = config.get('wandb', {})
    if not settings.get('enabled', False):
        yield Tracking()
        return
    import wandb
    directory = Path(settings.get('dir', 'logs'))
    if not directory.is_absolute():
        directory = root/directory
    directory.mkdir(parents=True, exist_ok=True)
    name = settings.get('name') or f'{config["regime"]}-split{config["split_seed"]}-train{config["train_seed"]}-{config["arm"]}'
    kwargs = dict(entity=settings['entity'], project=settings['project'],
                  mode=settings.get('mode', 'online'), dir=str(directory),
                  name=name, config=config, job_type=config['arm'])
    if settings.get('id'):
        kwargs.update(id=settings['id'], resume='allow')
    run = wandb.init(**kwargs)
    if run is None:
        raise RuntimeError('W&B tracking was requested but no run was initialized')
    try:
        run.define_metric('target_epochs')
        run.define_metric('target_steps')
        run.define_metric('train/*', step_metric='target_steps')
        run.define_metric('valid/*', step_metric='target_steps')
        run.define_metric('test/*', step_metric='target_steps')
        for prefix in ['train_denoising', 'valid_denoising', 'test_denoising']:
            run.define_metric(f'{prefix}/*', step_metric='target_steps')
        yield Tracking(run)
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        run.finish(exit_code=0)


def evaluation_metrics(result, prefix, epoch, step=None):
    """Flatten the existing evaluation record without changing metric definitions."""
    values = {'target_epochs': epoch}
    if step is not None:
        values['target_steps'] = step
    def add_metrics(metrics, path):
        for metric, value in metrics.items():
            if isinstance(value, dict):
                add_metrics(value, f'{path}/{metric}')
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                values[f'{path}/{metric}'] = value
    for label, key in [('model', 'model'), ('reference', 'full_data_reference')]:
        add_metrics(result[key], f'{prefix}/{label}')
        for name, histogram in result[key].get('original', {}).get('histograms', {}).items():
            if len(histogram['counts']) <= 512:
                values[f'{prefix}/{label}/original/sampling/{name}'] = HistogramData(**histogram)
    add_metrics(result.get('denoising', {}), f'{prefix}_denoising')
    add_metrics(result.get('evaluation_seconds', {}), f'{prefix}/evaluation_seconds')
    if result.get('fcd_gap_to_reference') is not None:
        values[f'{prefix}/fcd_gap_to_reference'] = result['fcd_gap_to_reference']
    return values
