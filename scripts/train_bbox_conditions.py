"""Run all predeclared conditions; checkpoint at exposure boundaries and evaluate reloads."""
import argparse
from pathlib import Path
import json
import subprocess

from bbox_development import predict
from check_bbox_runs import choose_representatives
from run_bbox_blind import sha


def train(cache,report):
    if not (report/'diagnostics-lock.json').is_file():
        raise ValueError('pretraining development diagnostics are missing')
    subprocess.run(['python3','scripts/check_bbox_experiment.py','diagnostics'],check=True)
    initialized=Path('target/wcd87/initial.safetensors')
    plan=json.loads((report/'plan.json').read_bytes())
    settings=plan['primary_training_settings']
    runs=[]
    binary=Path('target/release/sicu').resolve()
    for seed in plan['training_seeds']:
        for condition in 'ABCDE':
            dataset=cache/'training'/f'{"D" if condition=="E" else condition}.json'
            segments=[]
            previous=None
            run_dir=cache/'runs'/f'{condition}-{seed}'
            run_dir.mkdir(exist_ok=True)
            for exposure in range(2000,10001,2000):
                dest=run_dir/str(exposure)
                if not dest.is_dir():
                    cmd=[str(binary),'--threads','4','screen_bbox','experiment-train','--dataset',str(dataset),
                         '--device','cpu','--seed',str(seed),'--schedule-exposures','10000','--warmup',str(settings['warmup']),
                         '--memory-mib',str(settings['memory_mib']),'--learning-rate',str(settings['learning_rate']),
                         '--exposures',str(exposure),'--output',str(dest)]
                    if condition!='E':
                        cmd+=['--anchor-checkpoint',str(initialized)]
                    if previous:
                        cmd+=['--resume',str(previous)]
                    with (run_dir/'attempts.log').open('a') as log:
                        result=subprocess.run(cmd,stdout=log,stderr=log)
                        log.write(f'exposures={exposure} exit={result.returncode}\n')
                        result.check_returncode()
                state=json.loads((dest/'state.json').read_bytes())
                if state['exposures']!=exposure or state['config']['dataset']!=sha(dataset) or state['weights']!=sha(dest/'model.safetensors'):
                    raise ValueError('incompatible existing segment')
                previous=dest
                # Measure every checkpoint after reloading. Only the terminal checkpoint
                # can enter the primary selection, regardless of intermediate scores.
                evaluation=run_dir/f'dev-{exposure}'
                metrics=predict(cache,report,'bbox',dest/'model.safetensors',evaluation)
                segments.append(dict(path=str(dest.relative_to(cache)),state_sha256=sha(dest/'state.json'),
                    log_sha256=sha(dest/'training.jsonl'),development_sha256=sha(evaluation/'predictions.jsonl'),
                    development_hits=metrics['hits'],development_p95_ms=metrics['p95_ms']))
            recorded=report/'development'
            recorded.mkdir(exist_ok=True)
            out=recorded/f'{condition}-{seed}.jsonl'
            out.write_bytes((evaluation/'predictions.jsonl').read_bytes())
            runs.append(dict(condition=condition,seed=seed,config=state['config'],dataset_path=str(dataset.relative_to(cache)),
                segments=segments,development_path=str(out.relative_to(report)),development_sha256=sha(out),
                hits=metrics['hits'],p95_ms=metrics['p95_ms']))
    reps,winner=choose_representatives(runs)
    (report/'training.json').write_text(json.dumps(dict(archive=str(cache),binary_sha256=sha(binary),runs=runs,
        representatives=reps,winner=winner),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    train(args.cache,args.report)
