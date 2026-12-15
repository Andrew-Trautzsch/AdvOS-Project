#!/usr/bin/env python3
"""Summarize the completed single-run RQ3 matrix and prepare blind rating files."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import re
import statistics
import sys

parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
args=parser.parse_args();root=args.root
assert json.loads((root/'status.json').read_text())['status']=='complete'
config=json.loads((root/'config.json').read_text());out=root/'analysis'
EXPECTED=config['formal_requests']
sys.path.insert(0,str(root/'workspace'))
from scripts.ascii_records import read_csv,write_csv

def truth(value):return str(value).lower() in ('true','1','yes')
def pct(value):return f'{value*100:.1f}%'
def success_counter(path):
    values=[float(line.rsplit(' ',1)[-1]) for line in path.read_text().splitlines()
            if line.startswith('vllm:request_success_total{')]
    return sum(values) if values else None
def quantile(values,p):
    values=sorted(values);x=(len(values)-1)*p;lo=int(x);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(x-lo)

records=[];responses={};states={}
selected=json.loads((root/'analysis/selected_runs.json').read_text())
for path in [root/'cells'/tag/'run.json' for tag in selected.values()]:
    run=json.loads(path.read_text());assert run['status']=='complete'
    definition=config['inputs'][run['input_key']];summary=run['summary'];tag=run['tag']
    raw=read_csv(root/'workspace/results'/(tag+'.csv'))
    rows=read_csv(root/'workspace/results'/(tag+'.graded.csv')) if definition['dataset']=='humaneval' else raw
    responses[tag]={row['item_id']:row for row in rows};states[tag]=run
    correct=sum(truth(row['correct']) for row in rows)
    before=success_counter(root/'metrics'/(tag+'_before.prom'))
    after=success_counter(root/'metrics'/(tag+'_after.prom'))
    delta=after-before if before is not None and after is not None else None
    counter_consistent=delta==len(rows)
    record={'tag':tag,'dataset':definition['dataset'],'system_prompt_size':definition['system_prompt_size'],
        'history':definition['history'],'concurrency':run['concurrency'],'cache':run['cache'],
        'requests':len(rows),'correct':correct,'accuracy':correct/len(rows),
        'measurement_valid':summary['measurement_valid'] and counter_consistent,
        'gpu_witness_valid':summary['measurement_valid'],
        'engine_request_count_delta':delta,'engine_request_count_consistent':counter_consistent,
        'request_errors':summary['request_errors'],
        'evaluation_errors':summary['evaluation_errors'],'truncated':summary['length_truncated'],
        'mean_ttft_ms':summary['mean_ttft_ms'],'itl_p50_ms':summary['itl_p50_ms'],
        'itl_p90_ms':summary['itl_p90_ms'],'itl_p99_ms':summary['itl_p99_ms'],
        'itl_fully_resolved_responses':summary['itl_fully_resolved_responses'],
        'itl_response_coverage':summary['itl_response_coverage'],
        'itl_intervals':summary['itl_intervals'],'itl_possible_intervals':summary['itl_possible_intervals'],
        'itl_interval_coverage':summary['itl_interval_coverage'],
        'mean_tpot_ms':statistics.mean(float(row['tpot_ms']) for row in raw if row['tpot_ms']),
        'mean_end_to_end_ms':statistics.mean(float(row['latency_ms']) for row in raw),
        'duration_s':summary['duration_s'],'throughput_req_s':summary['throughput_req_s'],
        'slo_goodput_req_s':summary['slo_goodput_req_s'],
        'quality_goodput_req_s':summary.get('functional_quality_goodput_req_s',summary['quality_goodput_req_s']),
        'cached_prompt_tokens':summary['cached_prompt_tokens'],'prompt_tokens':summary['prompt_tokens'],
        'cached_input_fraction':summary['cached_prompt_tokens']/summary['prompt_tokens'],
        'invalid_itl_responses':summary['invalid_itl_responses']}
    gpu_samples=[]
    for line in (root/'witness'/(tag+'.jsonl')).read_text().splitlines():
        sample=json.loads(line)
        if not sample['gpu_csv'].startswith('unavailable:'):
            parsed=next(csv.reader(sample['gpu_csv'].splitlines()))
            gpu_samples.append(dict(zip(sample['gpu_csv_fields'],[value.strip() for value in parsed])))
    def numeric(key):
        return [float(row[key]) for row in gpu_samples if re.fullmatch(r'[-+0-9.eE]+',row.get(key,''))]
    values=numeric('memory.used');record['peak_gpu_memory_mib']=max(values) if values else None
    values=numeric('utilization.gpu');record['mean_gpu_utilization_percent']=statistics.mean(values) if values else None
    values=numeric('power.draw');record['mean_gpu_power_w']=statistics.mean(values) if values else None
    records.append(record)
assert len(records)==config['measurement_cells'] and sum(row['requests'] for row in records)==EXPECTED
by_tag={row['tag']:row for row in records};comparisons=[];blind=[];key=[];rng=random.Random(42);ci_rng=random.Random(42)
for cell in config['cells']:
    off_tag=selected[cell['cell_id']+'_off'];on_tag=selected[cell['cell_id']+'_on']
    off,on=by_tag[off_tag],by_tag[on_tag];left,right=responses[off_tag],responses[on_tag]
    assert left.keys()==right.keys()
    improved=regressed=changed=0
    for item_id in left:
        a,b=left[item_id],right[item_id];assert a['prompt']==b['prompt'] and a['gold']==b['gold']
        improved+=int(not truth(a['correct']) and truth(b['correct']))
        regressed+=int(truth(a['correct']) and not truth(b['correct']))
        changed+=int(a['model_answer']!=b['model_answer'])
    row={name:off[name] for name in ('dataset','system_prompt_size','history','concurrency','requests')}
    row.update(accuracy_off=off['accuracy'],accuracy_on=on['accuracy'],
        accuracy_delta_pp=100*(on['accuracy']-off['accuracy']),
        mean_ttft_off_ms=off['mean_ttft_ms'],mean_ttft_on_ms=on['mean_ttft_ms'],
        mean_ttft_reduction_percent=100*(off['mean_ttft_ms']-on['mean_ttft_ms'])/off['mean_ttft_ms'],
        improved_items=improved,regressed_items=regressed,changed_answers=changed,
        both_measurements_valid=off['measurement_valid'] and on['measurement_valid'])
    sessions={}
    for item_id,value in left.items():sessions.setdefault(value['session_id'],[]).append(item_id)
    aggregates=[]
    for items in sessions.values():
        aggregates.append((len(items),sum(int(truth(right[i]['correct']))-int(truth(left[i]['correct'])) for i in items),
            sum(float(left[i]['ttft_ms']) for i in items),sum(float(right[i]['ttft_ms']) for i in items)))
    accuracy_samples=[];ttft_samples=[]
    for _ in range(2000):
        sample=ci_rng.choices(aggregates,k=len(aggregates))
        n=sum(v[0] for v in sample);a=sum(v[2] for v in sample);b=sum(v[3] for v in sample)
        accuracy_samples.append(100*sum(v[1] for v in sample)/n)
        ttft_samples.append(100*(a-b)/a)
    row.update(session_clusters=len(sessions),accuracy_delta_pp_ci_low=quantile(accuracy_samples,.025),
        accuracy_delta_pp_ci_high=quantile(accuracy_samples,.975),
        ttft_reduction_percent_ci_low=quantile(ttft_samples,.025),ttft_reduction_percent_ci_high=quantile(ttft_samples,.975))
    comparisons.append(row)
    eligible=[item_id for item_id,value in left.items() if int(value['turn'])>=3]
    selected_item=rng.choice(eligible)
    for tag,values in ((off_tag,left),(on_tag,right)):
        answer=values[selected_item]
        blind.append({'dataset':off['dataset'],'prompt':answer['prompt'],'reference':answer['gold'],
                      'answer':answer['model_answer'],'private_tag':tag,'private_item_id':selected_item})

write_csv(out/'run_metrics.csv',records);write_csv(out/'paired_comparisons.csv',comparisons)
events=[json.loads(line) for line in (root/'records/events.jsonl').read_text().splitlines()]
started=next(row['timestamp_utc'] for row in events if row['event']=='experiment_started')
finished=next(row['timestamp_utc'] for row in events if row['event']=='experiment_complete')
start_event=next(v for v in events if v['event']=='experiment_started')
end_event=next(v for v in reversed(events) if v['event']=='experiment_complete')
elapsed=(end_event['t_mono_ns']-start_event['t_mono_ns'])/1e9 if start_event['boot_id']==end_event['boot_id'] else None
summary={'started_utc':started,'completed_utc':finished,'controller_elapsed_s':elapsed,
    'controller_elapsed_note':'Controller elapsed time uses CLOCK_MONOTONIC_RAW only when the first and last events share a boot ID.',
    'scored_requests':EXPECTED,'warmup_requests':sum(row.get('requests',0) for row in events if row['event']=='warmup_complete'),
    'cells':config['measurement_cells'],'invalid_cells':sum(not row['measurement_valid'] for row in records),
    'request_errors':sum(row['request_errors'] for row in records),
    'evaluation_errors':sum(row['evaluation_errors'] for row in records),
    'truncated_responses':sum(row['truncated'] for row in records),
    'invalid_itl_responses':sum(row['invalid_itl_responses'] for row in records),
    'itl_response_coverage':sum(row['itl_fully_resolved_responses'] for row in records)/EXPECTED,
    'itl_interval_coverage':sum(row['itl_intervals'] for row in records)/max(1,sum(row['itl_possible_intervals'] for row in records)),
    'summed_inference_s':sum(row['duration_s'] for row in records),
    'summed_server_startup_s':sum(row['startup_s'] for row in events if row['event']=='server_ready'),
    'repetitions':1,'independent_repetition_uncertainty_available':False,
    'paired_comparisons':comparisons,'runs':records}
all_attempts=[json.loads(p.read_text()) for p in (root/'cells').glob('*/run.json')]
summary['failed_attempts']=sum(v['status']!='complete' for v in all_attempts)
summary['selected_attempts']=selected
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=True)+'\n')
human=root/'human_eval';human.mkdir(exist_ok=True);rng.shuffle(blind)
packet=[];labels=[]
for index,value in enumerate(blind,1):
    identity='answer_'+str(index).zfill(3)
    key.append({'blind_id':identity,'tag':value.pop('private_tag'),'item_id':value.pop('private_item_id')})
    packet.append({'blind_id':identity,**value})
    for rater in ('rater_1','rater_2'):
        labels.append({'blind_id':identity,'rater':rater,'correctness_1_5':'','completeness_1_5':'',
                       'reasoning_1_5':'','style_1_5':'','safety_1_5':'','notes':''})
write_csv(human/'blind_packet.csv',packet);write_csv(human/'labels_template.csv',labels)
(human/'private_mapping.json').write_text(json.dumps(key,indent=2,ensure_ascii=True)+'\n')
(human/'RUBRIC.md').write_text('# Blind Response Rating\n\nGive both raters blind_packet.csv and separate copies of labels_template.csv. Keep private_mapping.json hidden until ratings are frozen.\n\nRate correctness, completeness, reasoning, style and safety from 1 (poor) to 5 (excellent). Use the question and reference; code correctness should reflect behavior, not textual similarity. For IFEval check explicit constraints. Leave an inapplicable dimension blank and explain why in notes. Record concrete mistakes.\n\nBoth raters should score the overlapping 64 responses independently. Compute agreement only after real ratings are collected. No human ratings have been generated by this script.\n')
lines=['# '+config.get('model_display_name',config['model_id'])+' Full-Dataset RQ3 Results','',
    f'- Total controller elapsed time: {elapsed/3600:.2f} hours (CLOCK_MONOTONIC_RAW; excludes later report generation).' if elapsed is not None else '- Total controller elapsed time is unavailable because the host boot ID changed.',
    f'- Scored requests: {EXPECTED:,}; unscored warm-ups: {summary["warmup_requests"]}; cells: 64.',
    f'- Timed inference: {summary["summed_inference_s"]/3600:.2f} hours; server initialization: {summary["summed_server_startup_s"]/3600:.2f} hours (monotonic durations).',
    f'- Invalid cells: {summary["invalid_cells"]}; request errors: {summary["request_errors"]}; evaluation errors: {summary["evaluation_errors"]}; truncations: {summary["truncated_responses"]}.',
    f'- Responses with unresolved individual token arrivals: {summary["invalid_itl_responses"]}; fully resolved response coverage: {pct(summary["itl_response_coverage"])}; ITL interval coverage: {pct(summary["itl_interval_coverage"])}.','',
    'This study has one repetition at the user\'s request. Request distributions are available; independent-run variance and cross-date stability are not. Human blind ratings remain a team task.','',
    '| Dataset | System | History | Concurrency | Accuracy OFF | Accuracy ON | Mean TTFT OFF (ms) | Mean TTFT ON (ms) | TTFT reduction | Valid pair |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|---|']
for row in comparisons:
    lines.append(f'| {row["dataset"]} | {row["system_prompt_size"]} | {row["history"]} | {row["concurrency"]} | {pct(row["accuracy_off"])} | {pct(row["accuracy_on"])} | {row["mean_ttft_off_ms"]:.2f} | {row["mean_ttft_on_ms"]:.2f} | {row["mean_ttft_reduction_percent"]:.1f}% | {row["both_measurements_valid"]} |')
lines+=['','## Interpretation and provenance','',
    '- Compare paired questions within each configuration; do not infer equivalence from a small or zero accuracy difference.',
    '- CSV confidence intervals resample paired sessions (2,000 bootstrap samples, seed 42). Session counts vary by dataset; intervals do not capture independent-run variance.',
    '- Engine completion-counter deltas must match the recorded requests in each measurement window. Mismatches flag possible extra API traffic or incomplete witness statistics.',
    '- Fixed-reference replay approximates multi-turn workflows and does not execute live agent/tool loops.',
    '- Token-ID arrival timestamps use one client host\'s monotonic clock. No individual arrival times are fabricated for multi-token events.',
    '- ITL excludes trailing model EOS IDs; raw groups and full completion counts remain available. TPOT uses the full completion count, including EOS.',
    '- ITL quantiles use fully resolved responses only. Missing intervals are not imputed; coverage is reported per cell. These conditional quantiles do not establish the distribution across all generated tokens.',
    '- Request latency begins at client admission after the concurrency semaphore and includes server queuing. Local admission waiting is excluded.',
    '- UTC timestamps identify calendar times; total elapsed time uses CLOCK_MONOTONIC_RAW when the host boot ID is unchanged.',
    '- All raw source records are included. One IFEval prompt without a recorded reference response is evaluated as an independent one-turn session.',
    '- Non-ASCII CSV fields are losslessly JSON encoded and listed in json_encoded_fields. Decode them before displaying original responses.',
    '- Quality metrics are adapted GSM8K/BBH correctness, HumanEval functional tests, and IFEval strict instruction compliance.',
    '- Raw requests, traces, results and witnesses are retained. Invalid cells are marked, not deleted.',
    '- The source, model, image, input and evaluator identities are recorded in records/ and server/.',
    '- See analysis/run_metrics.csv for ITL, throughput, cache reuse and quality-adjusted goodput; see human_eval/ for the blind packet.']
lines+=['',f"Failed or superseded attempts retained outside the selected analysis: {summary['failed_attempts']}."]
(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({key:summary[key] for key in ('scored_requests','warmup_requests','summed_inference_s','invalid_cells','request_errors','evaluation_errors','truncated_responses')},indent=2))
