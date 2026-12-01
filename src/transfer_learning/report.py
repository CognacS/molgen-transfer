"""Export per-run results and seed summaries without selecting on test data."""
import csv
import json
from pathlib import Path
import statistics
from .common import write_json


def summarize(output_dir):
    output_dir = Path(output_dir)
    rows = []
    curves = []
    for path in sorted(output_dir.glob('*/split*_train*/*/test.json')):
        result = json.loads(path.read_text())
        run = json.loads((path.parent/'run.json').read_text())
        cfg = run['config']
        for entry in json.loads((path.parent/'history.json').read_text()):
            if 'evaluation' not in entry:
                continue
            point={k:cfg[k] for k in ['regime','split_seed','train_seed','arm']}
            point['target_epochs']=entry['target_epochs']
            point['target_steps']=entry.get('target_steps')
            for label,key in [('model','model'),('reference','full_data_reference')]:
                for metric in ['fcd','validity','novelty','uniqueness']:
                    point[f'{label}_{metric}']=entry['evaluation'][key][metric]
            point['debug_run']=run['identity'].get('max_batches_debug') is not None
            curves.append(point)
        row = {'regime':cfg['regime'], 'split_seed':cfg['split_seed'],
               'train_seed':cfg['train_seed'], 'arm':cfg['arm'],
               'selected_target_epochs':result['selected_target_epochs'],
               'selected_target_steps':result.get('selected_target_steps'),
               'training_steps_completed':result.get('training_steps_completed'),
               'examples_processed':result.get('examples_processed'),
               'budget_unit':run['identity'].get('budget_unit','epochs'),
               'max_steps':cfg.get('max_steps'),
               'first_target_epoch_reaching_reference_validation_fcd':result['first_target_epoch_reaching_reference_validation_fcd'],
               'first_target_step_reaching_reference_validation_fcd':result.get('first_target_step_reaching_reference_validation_fcd'),
               'selection':result['selection'],
               'debug_run':run['identity'].get('max_batches_debug') is not None}
        for arm, key in [('model','model'),('reference','full_data_reference')]:
            for metric in ['fcd','validity','novelty','uniqueness','reference_molecules']:
                row[f'{arm}_{metric}'] = result[key][metric]
        if row['model_fcd'] is not None and row['reference_fcd'] is not None:
            row['test_fcd_gap_to_reference'] = row['model_fcd']-row['reference_fcd']
        else:
            row['test_fcd_gap_to_reference'] = None
        row['run_directory'] = str(path.parent)
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir/'summary.csv'
    fields = list(rows[0]) if rows else ['regime','split_seed','train_seed','arm']
    with csv_path.open('w', newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with (output_dir/'learning_curves.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(curves[0]) if curves else ['regime','target_epochs'])
        writer.writeheader();writer.writerows(curves)
    groups=[]
    for regime, arm, unit, budget in sorted({(r['regime'],r['arm'],r['budget_unit'],r['max_steps']) for r in rows if not r['debug_run']}):
        group=[r for r in rows if (r['regime'],r['arm'],r['budget_unit'],r['max_steps']) == (regime,arm,unit,budget) and not r['debug_run']]
        item={'regime':regime,'arm':arm,'budget_unit':unit,'max_steps':budget,'completed_runs':len(group)}
        for key in ['model_fcd','reference_fcd','test_fcd_gap_to_reference','model_validity','model_novelty','model_uniqueness','selected_target_epochs','selected_target_steps']:
            values=[r[key] for r in group if r[key] is not None]
            item[key]={'n':len(values),'mean':statistics.mean(values) if values else None,
                       'sample_std':statistics.stdev(values) if len(values)>1 else None}
        groups.append(item)
    write_json(output_dir/'summary.json', {'runs':rows,'groups':groups,
        'interpretation':'Descriptive summaries across seeds; no significance or composite quality claim. Debug runs excluded from groups.'})
    return csv_path
