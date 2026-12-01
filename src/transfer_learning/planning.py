"""Build named Hydra experiment commands without launching training."""
from copy import deepcopy
import json
import shlex
from .runner import load_config, local_path
from .common import write_json


def leaves(config, prefix=''):
    for key,value in config.items():
        name=f'{prefix}.{key}' if prefix else key
        if isinstance(value,dict):
            yield from leaves(value,name)
        else:
            yield name,value


def make_plan(config):
    rows=[]
    for seed in config['sweep']['split_seeds']:
        for regime in config['sweep']['regimes']:
            path=local_path(config['manifests_dir'])/f'{regime}_seed{seed}.json'
            if not path.exists():
                raise FileNotFoundError(f'{path}: run mode=prepare first')
            manifest=json.loads(path.read_text())
            for arm in (['finetune','scratch'] if config['include_scratch'] else ['finetune']):
                name=f'{arm}/{regime}'
                defaults=load_config(config_name=name,overrides=[f'seed={seed}'])
                desired=deepcopy(config)
                desired.update(mode='train',arm=arm,regime=regime,seed=seed,
                               split_seed=seed,train_seed=seed,resume=None)
                train_count = len(manifest['indices']['train'])
                if train_count < 1:
                    raise ValueError(f'{path}: training cohort is empty')
                desired['batch_size'] = min(desired['batch_size'], train_count)
                if train_count % desired['batch_size'] == 0:
                    desired['drop_last'] = False
                default_values=dict(leaves(defaults))
                cmd=['python','transfer_learning.py','--config-name',name,f'seed={seed}']
                for key,value in leaves(desired):
                    if key=='seed' or default_values.get(key)==value:
                        continue
                    # Hydra requires strings containing '=' (checkpoint names)
                    # to be quoted within the override, before shell quoting.
                    cmd.append(f'{key}={json.dumps(value,separators=(",", ":"))}')
                rows.append({'config_name':name,'regime':regime,'seed':seed,'arm':arm,
                             'max_steps':desired['max_steps'],
                             'batch_size':desired['batch_size'],'drop_last':desired['drop_last'],
                             'counts':{s:len(manifest['indices'][s]) for s in ['train','valid','test']},
                             'command':shlex.join(cmd)})
    write_json(local_path(config['output_dir'])/'plan.json',rows)
    return rows
