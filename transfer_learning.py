#!/usr/bin/env python3
"""Hydra-configured, reproducible D4 ZINC-to-QM9 experiments.

Example: python transfer_learning.py --config-name finetune/total_200 seed=1
Legacy subcommands and --set overrides remain supported.
"""
import argparse
import json
from pathlib import Path
import sys
import hydra
from omegaconf import DictConfig, OmegaConf
from src.transfer_learning.runner import (load_config, local_path, load_views,
    initialize, model_code_identity, device_for, reference_bank, train, smoke)
from src.transfer_learning.data import ProcessedQM9, prepare_manifests
from src.transfer_learning.evaluation import chemical_metrics, FCDCalculator
from src.transfer_learning.common import write_json
from src.transfer_learning.planning import make_plan

COMMANDS=('prepare','plan','inspect','smoke','train','reference','summarize')


def execute(config):
    command=config['mode']
    if command not in COMMANDS:
        raise ValueError(f'Unknown transfer mode {command!r}; choose from {COMMANDS}')
    if command=='prepare':
        store=ProcessedQM9(local_path(config['qm9_root']))
        paths=prepare_manifests(store,local_path(config['manifests_dir']),seeds=config['sweep']['split_seeds'])
        print(f'Created/verified {len(paths)} manifests and train/valid/test index files; shared {store.root}/processed/data.pt unchanged.')
    elif command=='plan':
        rows=make_plan(config)
        for row in rows:
            print(row['command'])
        print(f'{len(rows)} planned runs; none launched. Existing full-QM9 checkpoint is the default reference.')
    elif command=='summarize':
        from src.transfer_learning.report import summarize
        print('Summary saved in',summarize(local_path(config['output_dir'])))
    elif command=='inspect':
        store,manifest,path=load_views(config)
        model,ema,optimizer,params,vocabulary,views,provenance=initialize(config,store,manifest)
        print(json.dumps({'manifest':str(path),'counts':{s:len(v) for s,v in views.items()},
            'provenance':provenance,'ema_source_step':ema.source_step,
            'ema_target_steps':ema.target_steps,'optimizer_state_entries':len(optimizer.state)},indent=2))
    elif command=='smoke':
        smoke(config)
    elif command=='train':
        print('Target run saved in',train(config,resume=config['resume'],max_batches=config['max_batches']))
    elif command=='reference':
        store,manifest,path=load_views(config)
        from src.transfer_learning.data import IndexedQM9
        split=config['reference_split']
        if split not in ['valid','test']:
            raise ValueError('reference_split must be valid or test')
        views={s:IndexedQM9(store,manifest,s,verify_identity=False) for s in ['train','valid','test']}
        graphs,vocabulary,bank=reference_bank(config,split,device=device_for(config),code_identity=model_code_identity())
        fcd=FCDCalculator(config['evaluation']['fcd_device']) if config['evaluation']['fcd'] else None
        result=chemical_metrics(graphs,vocabulary,views['train'].smiles(),views[split].smiles(),fcd)
        result.update(reference_bank=bank,regime=manifest['name'],split=split)
        output=local_path(config['output_dir'])/'reference_scores'/f'{manifest["name"]}_seed{config["split_seed"]}_{split}.json'
        write_json(output,result);print(json.dumps(result,indent=2))


@hydra.main(version_base=None, config_path='config/transfer', config_name='default')
def hydra_main(config: DictConfig):
    execute(OmegaConf.to_container(config,resolve=True))


def legacy_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=COMMANDS)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--set',action='append',default=[],metavar='KEY=VALUE')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--split',choices=['valid','test'],default='test')
    parser.add_argument('--include-scratch',action='store_true')
    parser.add_argument('--max-batches',type=int)
    args=parser.parse_args()
    config=load_config(args.config,args.set)
    config['mode']=args.command
    if args.resume is not None:
        config['resume']=str(args.resume)
    if args.max_batches is not None:
        config['max_batches']=args.max_batches
    if args.include_scratch:
        config['include_scratch']=True
    config['reference_split']=args.split
    execute(config)


def main():
    if len(sys.argv)>1 and sys.argv[1] in COMMANDS:
        legacy_main()
    else:
        hydra_main()


if __name__=='__main__':
    main()
