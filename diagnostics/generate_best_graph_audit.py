"""Inference-only Core job: saved best EMA -> retained graphs -> structural metrics."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json
import os
import time
import torch
import wandb
from rdkit import rdBase

from diagnostics.graph_structure_metrics import structural_metrics, summary_metrics, save_report
from src.transfer_learning.common import (safe_load, digest_file, isolated_rng,
                                          atomic_torch_save, write_json)
from src.transfer_learning.evaluation import pack_graphs
from src.transfer_learning.model import load_reference
from src.transfer_learning.vocabulary import Vocabulary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    torch.set_num_threads(5)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    for item in spec['models']:
        label = item['arm']+'_'+item['regime']
        out = ROOT/'outputs/best_graph_audit'/label
        out.mkdir(parents=True, exist_ok=False)
        checkpoint_path = ROOT/item['checkpoint_path']
        checkpoint = safe_load(checkpoint_path)
        if checkpoint.get('weight_kind', 'ema') != 'ema':
            raise ValueError('Diagnostic requires selected EMA weights')
        # New transfer checkpoints carry the vocabulary; legacy best checkpoints
        # use the verified persistent vocabulary from their experiment metadata.
        vocabulary = Vocabulary.from_metadata(checkpoint.get('transfer_vocabulary', item['vocabulary']))
        step = checkpoint.get('target_steps_completed', checkpoint['global_step'])
        provenance = {**item, 'selected_target_steps': step,
            'checkpoint_sha256': digest_file(checkpoint_path),
            'sampling_seed': spec['seed'], 'samples': 1000, 'batch_size': 1000,
            'hardware': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
            'rdkit': rdBase.rdkitVersion, 'script_sha256': digest_file(Path(__file__)),
            'metrics_script_sha256': digest_file(Path(__file__).with_name('graph_structure_metrics.py'))}
        del checkpoint
        write_json(out/'provenance.json', provenance)
        run = wandb.init(entity='d4-mol-generation', project='molgen-transfer',
            job_type='generation_audit', group='best-model-graph-audit',
            name='fresh1000-'+label, config=provenance, dir=str(ROOT/'logs'), reinit=True)
        if run is None:
            raise RuntimeError('W&B run did not initialize')
        try:
            write_json(out/'wandb.json', {'id':run.id, 'url':run.url})
            print(f'Generating {label}: best EMA step {step}, 1000 graphs, batch 1000', flush=True)
            started = time.time()
            with isolated_rng(spec['seed']):
                model, vocabulary, loaded = load_reference(checkpoint_path, vocabulary)
                del loaded
                model.to('cuda').eval()
                with torch.inference_mode():
                    graphs = model.sample(1000, batch_size=1000)
            assert len(graphs) == 1000
            atomic_torch_save(out/'samples.pt', {'graphs': pack_graphs(graphs),
                'vocabulary':vocabulary.to_dict(), 'provenance':provenance})
            del model
            torch.cuda.empty_cache()
            report, rows = structural_metrics(graphs, vocabulary.to_dict())
            report['provenance'] = provenance
            report['generation_and_audit_seconds'] = time.time()-started
            save_report(out, report, rows)
            values = summary_metrics(report, 'audit/fresh_1000')
            # Histogram dicts are suitable for the public API summary; SDK history
            # expects Histogram objects to construct visible histogram panels.
            logged = {k:wandb.Histogram(np_histogram=(v['values'], v['bins']))
                      if isinstance(v, dict) and v.get('_type') == 'histogram' else v
                      for k,v in values.items()}
            run.log(logged)
            source_run = item.get('wandb_id')
            run.summary['source_training_run'] = source_run
            values.update({'audit/fresh_1000/audit_run_url':run.url,
                           'audit/fresh_1000/checkpoint_sha256':provenance['checkpoint_sha256'],
                           'audit/fresh_1000/selected_target_steps':step,
                           'audit/fresh_1000/sampling_seed':spec['seed'],
                           'audit/fresh_1000/provisional_best':item.get('provisional_best', False)})
            # Do not race an active trainer's summary writes. Its audit has its
            # own W&B run; completed parent runs receive the searchable summary.
            summary_run = item.get('comparison_wandb_id') or source_run
            updated = False
            if summary_run:
                parent = wandb.Api(timeout=60).run('d4-mol-generation/molgen-transfer/'+summary_run)
                if parent.state == 'finished':
                    if item.get('comparison_wandb_id'):
                        # The native full-data reference has no training run in
                        # this project. Keep its summary distinct from finetuning.
                        values = {k.replace('audit/fresh_1000', 'audit/reference_fresh_1000', 1):v
                                  for k,v in values.items()}
                    parent.summary.update(values)
                    updated = True
            write_json(out/'logged.json', {'parent_run':source_run, 'audit_run':run.id,
                                         'comparison_run':item.get('comparison_wandb_id'),
                                         'prefix':'audit/fresh_1000',
                                         'parent_summary_updated':updated})
            run.finish(exit_code=0)
            print(json.dumps({'model':label, 'connected_fraction':report['connected_fraction'],
                              'full_graph_uniqueness':report['full_graph_uniqueness']}), flush=True)
        except BaseException:
            run.finish(exit_code=1)
            raise


if __name__ == '__main__':
    main()
