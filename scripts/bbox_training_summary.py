"""Summarize actual optimizer exposure logs without treating a skipped screen as an update."""
from collections import Counter
import json
import statistics


def summarize(archive, run):
    dataset=json.loads((archive/run['dataset_path']).read_bytes())['images']
    seen=set()
    skipped=Counter()
    positives=background=updates=0
    elapsed=peak=0
    allocated=[]
    losses=[]
    center=regression=0.
    for segment in run['segments']:
        with (archive/segment['path']/'training.jsonl').open() as log:
            for line in log:
                row=json.loads(line)
                seen.add(row['index'])
                elapsed+=row['elapsed_ms']
                peak=max(peak,row['peak_rss_bytes'])
                if row['device_allocated_bytes'] is not None:
                    allocated.append(row['device_allocated_bytes'])
                positives+=row['positives']
                background+=row['background']
                updates+=row['gradient_norm'] is not None
                if row['loss'] is None:
                    skipped[row['skip_reason']]+=1
                else:
                    losses.append(row['loss'])
                    center+=row['classification']
                    regression+=row['regression']
    n=len(losses)+sum(skipped.values())
    if not losses:
        raise ValueError('no supervised exposures')
    return dict(unique_screens=len(seen),manifest_positive_boxes=sum(len(r['boxes']) for r in dataset),
                reviewed_background_regions=sum(len(r['review']['background']) for r in dataset),
                ignore_regions=sum(len(r['review']['ignore']) for r in dataset),
                exposures=n,supervised_exposures=len(losses),updates=updates,
                positive_anchors_or_cells=positives,background_anchors_or_cells=background,
                skipped=dict(skipped),mean_classification_loss=center/len(losses),
                mean_regression_loss=regression/len(losses),mean_training_loss=statistics.mean(losses),
                training_loop_seconds=elapsed/1000,screens_per_training_loop_second=1000*n/elapsed,
                peak_rss_bytes=peak,peak_device_allocated_bytes=max(allocated,default=None))


def development(runs):
    result={}
    for arm in 'ABCDE':
        items=[r for r in runs if r['condition']==arm]
        rates=[r['hits']/300 for r in items]
        result[arm]=dict(seeds={str(r['seed']):r['hits'] for r in items},mean_hit_rate=statistics.mean(rates),
                         sample_sd=statistics.stdev(rates))
    return result
