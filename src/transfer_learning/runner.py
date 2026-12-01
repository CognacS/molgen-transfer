"""Standalone D4 transfer runner using the original denoising loss and AdamW.

No Lightning resume is used for source pretraining: its optimizer/loop state is
never restored. Only explicit --resume restores this runner's own target run.
"""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import json
import math
import platform
import os
from importlib.metadata import version
import random
import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from omegaconf import OmegaConf
from rdkit import rdBase
from .common import digest_file, digest_object, isolated_rng, safe_load, seed_all, write_json, atomic_torch_save
from .data import ProcessedQM9, IndexedQM9, validate_manifest, canonical_partitions
from .vocabulary import Vocabulary
from .model import initialize_pair, load_reference, verify_metadata
from .evaluation import chemical_metrics, FCDCalculator, pack_graphs, unpack_graphs
from .tracking import tracking, evaluation_metrics
from .training import TrainingBatches
from .original_metrics import (reset_denoising, denoising_values, evaluate_denoising,
                               sampling_measurement, sampling_metrics)

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None, overrides=(), *, config_name=None):
    """Compose the same Hydra tree used by the command-line entrypoint."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    config_root = ROOT/'config/transfer'
    if path is not None and config_name is not None:
        raise ValueError('Choose config path or config_name, not both')
    if path is not None:
        path = Path(path).resolve()
        try:
            name = str(path.relative_to(config_root).with_suffix(''))
        except ValueError:
            config_root, name = path.parent, path.stem
    else:
        name = config_name or 'default'
    if GlobalHydra.instance().is_initialized():
        # Native CLI already owns this Hydra context; do not initialize twice.
        config = compose(config_name=name, overrides=list(overrides))
    else:
        with initialize_config_dir(version_base=None, config_dir=str(config_root)):
            config = compose(config_name=name, overrides=list(overrides))
    return OmegaConf.to_container(config, resolve=True)


def local_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT/path


def device_for(config):
    requested = config['device']
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; select device=cpu')
    return requested


def model_code_identity():
    return digest_object({str(p.relative_to(ROOT)): digest_file(p) for p in sorted((ROOT/'src').rglob('*.py'))})


def load_views(config):
    store = ProcessedQM9(local_path(config['qm9_root']))
    path = local_path(config['manifests_dir'])/f'{config["regime"]}_seed{config["split_seed"]}.json'
    manifest = json.loads(path.read_text())
    validate_manifest(manifest, store.identity(), canonical_partitions(store.root,len(store)))
    return store, manifest, path


def initialize(config, store, manifest):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(config['deterministic'], warn_only=config['deterministic_warn_only'])
    seed_all(config['train_seed'])
    raw = safe_load(local_path(config['source_raw']))
    average = safe_load(local_path(config['source_ema']))
    source_meta = json.loads((local_path(config['zinc_root'])/'raw/stats.json').read_text())
    source_vocab = Vocabulary.from_metadata(source_meta)
    source_stats_path = local_path(config['zinc_root'])/'train/processed/stats.json'
    source_stats = json.loads(source_stats_path.read_text())
    source_verification = {name:verify_metadata(checkpoint,source_vocab,source_stats)
                           for name,checkpoint in [('raw',raw),('ema',average)]}
    persistent = source_vocab.union(store.vocabulary)
    views = {split: IndexedQM9(store, manifest, split, persistent, verify_identity=False)
             for split in ['train', 'valid', 'test']}
    info = views['train'].training_statistics()
    model, ema, params, adaptation = initialize_pair(
        raw, average, source_vocab, persistent, info, scratch=config['arm']=='scratch',
        ema_decay=config['ema']['decay'], ema_every=config['ema']['every'],
        ema_start=config['ema']['start_step'])
    if config['arm'] not in ['finetune', 'scratch']:
        raise ValueError('arm must be finetune or scratch')
    optimizer_cfg = deepcopy(params['optimizer'])
    for field in ['learning_rate', 'weight_decay']:
        if config[field] is not None:
            optimizer_cfg['lr' if field=='learning_rate' else field] = config[field]
    # The optimizer is newly constructed even though source checkpoints contain
    # optimizer states. This is target learning, not a source-training resume.
    optimizer = torch.optim.AdamW(model.denoising_model.parameters(), **optimizer_cfg)
    params['optimizer'] = deepcopy(optimizer_cfg)
    provenance = {'source_raw_sha256': digest_file(local_path(config['source_raw'])),
                  'source_ema_sha256': digest_file(local_path(config['source_ema'])),
                  'source_checkpoint_epoch_index': raw['epoch'],
                  'source_optimizer_steps': raw['global_step'], 'adaptation': adaptation,
                  'source_label_verification':source_verification,
                  'source_metadata_sha256':digest_file(local_path(config['zinc_root'])/'raw/stats.json'),
                  'source_training_stats_sha256':digest_file(source_stats_path),
                  'persistent_vocabulary': persistent.to_dict(),
                  'target_native_vocabulary': store.vocabulary.to_dict(),
                  'target_to_persistent_indices': persistent.mapping_from(store.vocabulary),
                  'optimizer': optimizer_cfg, 'target_info': info}
    return model, ema, optimizer, params, persistent, views, provenance


def reference_bank(config, split, *, device, code_identity):
    """Sample the existing full-QM9 reference once; reuse its draws by regime."""
    evaluation = config['evaluation']
    count = evaluation['validation_samples' if split=='valid' else 'test_samples']
    seed = evaluation['seed'] + (100000 if split=='test' else 0)
    path = local_path(config['reference_checkpoint'])
    identity = {'checkpoint_sha256': digest_file(path), 'samples': count, 'seed': seed,
                'batch_size': evaluation['batch_size'], 'device': device,
                'model_code_sha256': code_identity, 'torch':str(torch.__version__),
                'cuda_runtime':torch.version.cuda,'hardware':torch.cuda.get_device_name() if device.startswith('cuda') else platform.machine()}
    key = digest_object(identity)
    output = local_path(config['output_dir'])/'reference_banks'/f'{key}.pt'
    target_vocab = Vocabulary.from_metadata(json.loads((local_path(config['qm9_root'])/'raw/stats.json').read_text()))
    if output.exists():
        payload = safe_load(output)
        if payload['identity'] != identity:
            raise ValueError('Reference sample bank identity mismatch')
        return unpack_graphs(payload['graphs']), Vocabulary.from_metadata(payload['vocabulary']), dict(
            identity, sampling=payload.get('sampling', {}))
    with isolated_rng(seed):
        model, vocabulary, checkpoint = load_reference(path, target_vocab)
        verify_metadata(checkpoint,vocabulary,json.loads(
            (local_path(config['qm9_root'])/'train/processed/stats.json').read_text()))
        model.to(device).eval()
        with torch.inference_mode(), sampling_measurement(device) as performance:
            graphs = model.sample(count, batch_size=evaluation['batch_size'])
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(output, {'identity': identity, 'vocabulary': vocabulary.to_dict(),
                    'graphs': pack_graphs(graphs), 'sampling': performance})
        del model, checkpoint
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    return graphs, vocabulary, dict(identity, sampling=performance)


def evaluate(config, model, ema, vocabulary, views, split, code_identity, calculator=None):
    seed=config['evaluation']['seed']+(100000 if split=='test' else 0)
    with isolated_rng(seed):
        return _evaluate(config,model,ema,vocabulary,views,split,code_identity,calculator)


def _evaluate(config, model, ema, vocabulary, views, split, code_identity, calculator=None):
    evaluation = config['evaluation']
    device = str(model.device)
    count = evaluation['validation_samples' if split=='valid' else 'test_samples']
    seed = evaluation['seed'] + (100000 if split=='test' else 0)
    timings = {}
    started = time.perf_counter()
    reference_graphs, reference_vocab, bank = reference_bank(config, split, device=device, code_identity=code_identity)
    timings['reference_bank'] = time.perf_counter()-started
    started = time.perf_counter()
    train_smiles, reference_smiles = views['train'].smiles(), views[split].smiles()
    baseline = chemical_metrics(reference_graphs, reference_vocab, train_smiles, reference_smiles, calculator)
    timings['reference_chemistry_fcd'] = time.perf_counter()-started
    was_training = model.training
    with isolated_rng(seed), ema.apply(model), torch.inference_mode(), sampling_measurement(device) as performance:
        model.eval()
        graphs = model.sample(count, batch_size=evaluation['batch_size'])
    model.train(was_training)
    timings['target_sampling'] = performance['sampling_time']
    started = time.perf_counter()
    current = chemical_metrics(graphs, vocabulary, train_smiles, reference_smiles, calculator)
    timings['target_chemistry_fcd'] = time.perf_counter()-started
    started = time.perf_counter()
    reference_graph_data = [views[split][i] for i in range(len(views[split]))]
    baseline['original'] = sampling_metrics(reference_graphs, reference_vocab, train_smiles, reference_graph_data)
    baseline['original'].update(bank.get('sampling', {}))
    current['original'] = sampling_metrics(graphs, vocabulary, train_smiles, reference_graph_data)
    current['original'].update(performance)
    timings['original_sampling_metrics'] = time.perf_counter()-started
    # Separate RNG isolation makes held-out denoising independent of sampling.
    started = time.perf_counter()
    with isolated_rng(seed+1):
        denoising = evaluate_denoising(config, model, ema, views[split], split)
    timings['held_out_denoising'] = time.perf_counter()-started
    reference_epoch = int(safe_load(local_path(config['reference_checkpoint']))['epoch'])+1
    return {'split': split, 'evaluation_seed': seed, 'model': current, 'full_data_reference': baseline,
            'denoising': denoising,
            'evaluation_seconds': timings,
            'reference_bank': bank, 'reference_training_epochs': reference_epoch,
            'fcd_gap_to_reference': current['fcd']-baseline['fcd'] if current['fcd'] is not None and baseline['fcd'] is not None else None}, graphs


def rng_state():
    np_state = np.random.get_state()
    return {'torch': torch.get_rng_state(), 'python': random.getstate(),
            'numpy': [np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    torch.set_rng_state(state['torch']); random.setstate(state['python'])
    ns = state['numpy']; np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, model, ema, optimizer, params, vocabulary, manifest, run_identity,
                    completed_epochs, loader_generator, history, progress=None):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {'format': 'molgen-transfer-v2', 'weight_kind': 'raw', 'state_dict': state,
               'hyper_parameters': params, 'transfer_vocabulary': vocabulary.to_dict(),
               'epoch': math.floor(completed_epochs)-1, 'target_epochs_completed': math.floor(completed_epochs),
               'target_epochs': completed_epochs, 'target_steps_completed': ema.target_steps,
               'global_step': ema.target_steps, 'optimizer_state_dict': optimizer.state_dict(),
               'ema': ema.state_dict(), 'split_manifest': manifest,
               'run_identity': run_identity, 'rng': rng_state(),
               'loader_rng': loader_generator.get_state(), 'history': history,
               'training_progress': progress}
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(path, payload)
    payload['weight_kind'] = 'ema'
    with ema.apply(model):
        payload['state_dict'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Raw and EMA files have the same training provenance, different networks.
    average = path.with_name(path.stem+'-EMA.ckpt')
    atomic_torch_save(average, payload)


def early_stopping_status(history, settings):
    """Reconstruct patience from completed validation checks, including on resume."""
    best, bad_checks, checks = None, 0, 0
    for record in history:
        if 'evaluation' not in record or record.get('validation_pending'):
            continue
        checks += 1
        score = record['evaluation']['model']['fcd']
        finite = score is not None and math.isfinite(score)
        if finite and (best is None or score < best-settings['min_delta']):
            best, bad_checks = score, 0
        elif checks > 1 or record.get('target_steps', record.get('target_epochs', 0)) > 0:
            bad_checks += 1
    return {'enabled': settings['enabled'], 'best_fcd': best,
            'bad_checks': bad_checks, 'patience': settings['patience'],
            'min_delta': settings['min_delta'],
            'stopped': settings['enabled'] and bad_checks >= settings['patience']}


def train(config, *, resume=None, max_batches=None):
    settings = config['early_stopping']
    if settings['patience'] < 1 or settings['min_delta'] < 0 or not math.isfinite(settings['min_delta']):
        raise ValueError('Early-stopping patience must be positive and min_delta finite and nonnegative')
    if settings['enabled'] and not config['evaluation']['fcd']:
        raise ValueError('FCD early stopping requires evaluation.fcd=true')
    with tracking(config, ROOT) as tracker:
        return _train(config, resume=resume, max_batches=max_batches, tracker=tracker)


def _train(config, *, resume=None, max_batches=None, tracker):
    if config['batch_size'] < 1 or config['cpu_threads'] < 1 or config['num_workers'] < 0:
        raise ValueError('batch_size/cpu_threads must be positive; num_workers must be nonnegative')
    if max_batches is not None and max_batches < 1:
        raise ValueError('max_batches must be positive')
    if any(config['evaluation'][key] < 1 for key in ['batch_size', 'validation_samples', 'test_samples']):
        raise ValueError('Evaluation batch and sample counts must be positive')
    for key in ['max_steps', 'log_every_steps', 'checkpoint_every_steps']:
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if (not isinstance(config['evaluation']['every_steps'], int)
            or isinstance(config['evaluation']['every_steps'], bool) or config['evaluation']['every_steps'] < 1):
        raise ValueError('evaluation.every_steps must be a positive integer')
    torch.set_num_threads(config['cpu_threads'])
    device = device_for(config)
    store, manifest, manifest_path = load_views(config)
    model, ema, optimizer, params, vocabulary, views, provenance = initialize(config, store, manifest)
    model.to(device)
    generator = torch.Generator().manual_seed(config['train_seed'])
    loader = DataLoader(views['train'], batch_size=min(config['batch_size'], len(views['train'])),
                        shuffle=True, drop_last=config['drop_last'] and len(views['train']) >= config['batch_size'],
                        num_workers=config['num_workers'], generator=generator)
    code_identity = model_code_identity()
    identity = {'budget_unit': 'optimizer_steps',
                'log_every_steps': config['log_every_steps'],
                'checkpoint_every_steps': config['checkpoint_every_steps'],
                'split_manifest_sha256': manifest['manifest_sha256'], 'arm': config['arm'],
                'train_seed': config['train_seed'], 'batch_size': config['batch_size'],
                'source_raw_sha256': provenance['source_raw_sha256'],
                'source_ema_sha256': provenance['source_ema_sha256'],
                'model_code_sha256': code_identity, 'optimizer': provenance['optimizer'],
                'evaluation': config['evaluation'], 'ema': config['ema'],
                'gradient_clip': config['gradient_clip'], 'device': device,
                'num_workers': config['num_workers'], 'cpu_threads': config['cpu_threads'],
                'drop_last': config['drop_last'], 'early_stopping': config['early_stopping'],
                'reference_checkpoint_sha256':digest_file(local_path(config['reference_checkpoint'])),
                'persistent_vocabulary':vocabulary.to_dict(),
                'deterministic':config['deterministic'], 'deterministic_warn_only':config['deterministic_warn_only'],
                'max_batches_debug':max_batches,
                'software':{'torch':str(torch.__version__),'rdkit':rdBase.rdkitVersion,'fcd_torch':version('fcd_torch')}}
    run_suffix = Path(config['regime'])/f'split{config["split_seed"]}_train{config["train_seed"]}'/config['arm']
    run_dir = local_path(config['output_dir'])/run_suffix
    checkpoint_dir = local_path(config['checkpoint_dir'])/run_suffix
    progress, history = None, []
    if resume:
        checkpoint = safe_load(local_path(resume))
        if checkpoint.get('format') != 'molgen-transfer-v2' or checkpoint.get('weight_kind') != 'raw' or checkpoint['run_identity'] != identity:
            raise ValueError('Resume identity differs from this target run; source checkpoints cannot resume target optimization')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        ema.load_state_dict(checkpoint['ema']);progress=checkpoint['training_progress']
        if progress is None:
            raise ValueError('Resume checkpoint has no training batch position')
        generator.set_state(checkpoint['loader_rng']);restore_rng(checkpoint['rng']);history=checkpoint['history']
    elif run_dir.exists() or checkpoint_dir.exists():
        existing = run_dir if run_dir.exists() else checkpoint_dir
        raise FileExistsError(f'{existing}: use --resume or new output_dir and checkpoint_dir; nothing overwritten')
    if ema.target_steps > config['max_steps']:
        raise ValueError('max_steps precedes the resumed target step')
    batches = TrainingBatches(loader, generator, max_batches=max_batches, progress=progress)
    if ema.target_steps != batches.epochs_completed*batches.steps_per_epoch+batches.batches_in_epoch:
        raise ValueError('Checkpoint optimizer steps disagree with its training batch position')
    run_dir.mkdir(parents=True, exist_ok=bool(resume))
    checkpoint_dir.mkdir(parents=True, exist_ok=bool(resume))
    OmegaConf.save(config=OmegaConf.create(config), f=run_dir/'config.yaml', resolve=True)
    write_json(run_dir/'split_manifest.json', manifest)
    write_json(run_dir/'run.json', {'config': config, 'identity': identity, 'provenance': provenance,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'rdkit': rdBase.rdkitVersion, 'device': device},
        'efficiency_unit': 'target_optimizer_steps; source_pretraining_excluded',
        'steps_per_epoch': batches.steps_per_epoch,
        'wandb': tracker.metadata(),
        'warning': 'The existing native-QM9 reference has four atom classes; transferred models retain the source union vocabulary.'})
    calculator = FCDCalculator(config['evaluation']['fcd_device']) if config['evaluation']['fcd'] else None

    def save(name):
        started = time.perf_counter()
        save_checkpoint(checkpoint_dir/name, model, ema, optimizer, params, vocabulary, manifest,
                        identity, batches.target_epochs, generator, history, progress=batches.state_dict())
        return time.perf_counter()-started

    # A pending record makes both startup and mid-pass evaluation recoverable.
    if config['evaluation']['evaluate_initial'] and not history:
        history.append({'target_epochs': 0, 'target_steps': 0, 'validation_pending': True})
        save('last.ckpt')
    if history and history[-1].get('validation_pending'):
        result, graphs = evaluate(config, model, ema, vocabulary, views, 'valid', code_identity, calculator)
        history[-1]['evaluation'] = result
        history[-1].pop('validation_pending')
        score = result['model']['fcd']
        previous = [r['evaluation']['model']['fcd'] for r in history[:-1]
                    if r.get('evaluation', {}).get('model', {}).get('fcd') is not None]
        if score is not None and score < min(previous, default=float('inf')):
            save('best.ckpt')
        save('last.ckpt')
        write_json(run_dir/'history.json', history)
        tracker.log(evaluation_metrics(result, 'valid', batches.target_epochs, ema.target_steps))
    best = min((r['evaluation']['model']['fcd'] for r in history
                if 'evaluation' in r and r['evaluation']['model']['fcd'] is not None), default=float('inf'))
    examples_processed = sum(r.get('examples_seen_since_log', 0) for r in history)
    while ema.target_steps < config['max_steps']:
        if early_stopping_status(history, config['early_stopping'])['stopped']:
            break
        model.train()
        loss_total, examples = 0., 0
        started = time.perf_counter()
        reset_denoising(model, 'TRAIN')
        while ema.target_steps < config['max_steps']:
            batch = model.prepare_batch(batches.next().to(device))
            optimizer.zero_grad(set_to_none=True)
            true, predicted = model.compute_true_pred_denoising(batch)
            loss, loss_logs = model.train_loss(predicted, true, ret_log=True)
            model.compute_metrics(loss_logs, predicted, true, split='TRAIN')
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite target training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.denoising_model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            loss_total += float(loss.detach())*batch.num_graphs
            examples += batch.num_graphs
            step = ema.target_steps
            if (step % config['log_every_steps'] == 0
                    or step % config['checkpoint_every_steps'] == 0
                    or step % config['evaluation']['every_steps'] == 0):
                break
        step = ema.target_steps
        examples_processed += examples
        record = {'target_steps': step, 'target_epochs': batches.target_epochs,
                  'mean_train_loss': loss_total/examples,
                  'denoising': denoising_values(model, 'TRAIN'),
                  'examples_seen_since_log': examples, 'examples_processed': examples_processed,
                  'optimizer_steps': step, 'training_seconds_since_log': time.perf_counter()-started,
                  'partial_epoch_debug': max_batches is not None}
        needs_validation = step % config['evaluation']['every_steps'] == 0 or step == config['max_steps']
        needs_checkpoint = step % config['checkpoint_every_steps'] == 0 or needs_validation
        history.append(record)
        checkpoint_seconds = 0.
        if needs_validation:
            record['validation_pending'] = True
            checkpoint_seconds += save('last.ckpt')
            result, graphs = evaluate(config, model, ema, vocabulary, views, 'valid', code_identity, calculator)
            record['evaluation'] = result
            record.pop('validation_pending')
        score = record.get('evaluation', {}).get('model', {}).get('fcd')
        if score is not None and score < best:
            best = score
            checkpoint_seconds += save('best.ckpt')
        if needs_checkpoint:
            checkpoint_seconds += save('last.ckpt')
        write_json(run_dir/'history.json', history)
        values = {'target_steps': step, 'target_epochs': batches.target_epochs,
                  **{f'train/{key}': record[key] for key in
                     ['mean_train_loss', 'examples_seen_since_log', 'examples_processed',
                      'optimizer_steps', 'training_seconds_since_log']}}
        values.update({f'train_denoising/{key}': value for key, value in record['denoising'].items()
                       if value is not None})
        values['train/learning_rate'] = optimizer.param_groups[0]['lr']
        if needs_checkpoint:
            values['train/checkpoint_seconds'] = checkpoint_seconds
        if 'evaluation' in record:
            values.update(evaluation_metrics(record['evaluation'], 'valid', batches.target_epochs, step))
            status = early_stopping_status(history, config['early_stopping'])
            values['valid/early_stopping_bad_checks'] = status['bad_checks']
            write_json(run_dir/'early_stopping.json', status)
        tracker.log(values)
        print(f'{config["regime"]} {config["arm"]}: target step {step}, dataset passes {batches.target_epochs:.3f}, loss {record["mean_train_loss"]:.5f}', flush=True)
    # Select on validation only. The test set is evaluated once after selection.
    selected = checkpoint_dir/'best.ckpt' if (checkpoint_dir/'best.ckpt').exists() else checkpoint_dir/'last.ckpt'
    checkpoint = safe_load(selected)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    ema.load_state_dict(checkpoint['ema'])
    final, graphs = evaluate(config, model, ema, vocabulary, views, 'test', code_identity, calculator)
    selected_epochs = checkpoint['target_epochs']
    completed_steps = history[-1].get('target_steps', 0) if history else 0
    completed_epochs = batches.target_epochs
    final.update(selected_checkpoint=selected.name, selected_target_epochs=selected_epochs,
                 selected_target_steps=checkpoint['global_step'],
                 selection='minimum_validation_fcd' if selected.name == 'best.ckpt' else 'last_step_no_finite_validation_fcd')
    stopping = early_stopping_status(history, config['early_stopping'])
    final.update(training_epochs_completed=completed_epochs, training_steps_completed=completed_steps,
                 examples_processed=examples_processed, early_stopping=stopping)
    write_json(run_dir/'early_stopping.json', stopping)
    reached = [r for r in history if r.get('evaluation', {}).get('fcd_gap_to_reference') is not None
               and r['evaluation']['fcd_gap_to_reference'] <= 0]
    final['first_target_epoch_reaching_reference_validation_fcd'] = min((r['target_epochs'] for r in reached), default=None)
    final['first_target_step_reaching_reference_validation_fcd'] = min((r['target_steps'] for r in reached), default=None)
    criterion = 'FCD only; validity and novelty reported separately, no composite win asserted'
    if max_batches is not None:
        final['first_target_epoch_reaching_reference_validation_fcd'] = None
        final['first_target_step_reaching_reference_validation_fcd'] = None
        criterion = 'unavailable: truncated debug dataset passes'
    final['epochs_to_reference_criterion'] = criterion
    final['steps_to_reference_criterion'] = criterion
    atomic_torch_save(run_dir/'test_samples.pt', pack_graphs(graphs))
    write_json(run_dir/'test.json', final)
    write_json(run_dir/'experiment_record.json', {'status': 'completed', 'regime': manifest['name'], 'arm': config['arm'],
        'counts': {s: len(manifest['indices'][s]) for s in ['train', 'valid', 'test']},
        'manifest_sha256': manifest['manifest_sha256'], 'training_epochs': completed_epochs,
        'training_steps': completed_steps, 'max_steps': config['max_steps'],
        'examples_processed': examples_processed, 'early_stopping': stopping,
        'hypothesis': 'H-001' if manifest['name'] == 'fraction_1' else 'H-002',
        'evidence': ['run.json', 'split_manifest.json', 'history.json', 'test.json'],
        'conclusion': 'exploratory measurement; inspect paired metrics and small-reference warnings before making a transfer-learning claim'})
    tracker.log(evaluation_metrics(final, 'test', completed_epochs, completed_steps))
    return run_dir


def smoke(config):
    """One real native denoising backward pass, without any optimizer update."""
    torch.set_num_threads(config['cpu_threads'])
    store, manifest, path=load_views(config)
    model,ema,optimizer,params,vocabulary,views,provenance=initialize(config,store,manifest)
    model.cpu().train();batch=next(iter(DataLoader(views['train'],batch_size=min(2,len(views['train'])),drop_last=False)))
    true,predicted=model.compute_true_pred_denoising(model.prepare_batch(batch))
    loss=model.train_loss(predicted,true);loss.backward()
    finite=bool(torch.isfinite(loss)) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if not finite:raise FloatingPointError('CPU smoke failed')
    result={'device':'cpu','regime':manifest['name'],'split_counts':{s:len(views[s]) for s in views},
            'loss':float(loss.detach()),'finite_loss_and_gradients':finite,
            'optimizer_steps_performed':0,'ema_source_step':ema.source_step,
            'ema_target_steps':ema.target_steps,'optimizer_state_is_fresh':len(optimizer.state)==0,
            'persistent_vocabulary':vocabulary.to_dict(),'adaptation':provenance['adaptation']}
    output=local_path(config['output_dir'])/'smoke'/f'{manifest["name"]}_seed{config["split_seed"]}.json'
    write_json(output,result);print(json.dumps(result,indent=2))
    return output
