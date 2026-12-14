#!/usr/bin/env python3
"""Streaming measurements and ordered fixed-history sessions for the RQ3 study."""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

import aiohttp

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
from scripts import run_bench
from scripts.ascii_records import write_csv


def utc():return datetime.now(timezone.utc).isoformat()


def mono_ns():return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def percentile(values, q):
    values = sorted(values)
    if not values:return None
    x = (len(values)-1)*q;lo = int(x);hi = min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


def trace_metrics(groups, start, end, usage, terminal_token_ids=()):
    token_count = sum(len(group['token_ids']) for group in groups)
    # vLLM can deliver the final text token and EOS in one SSE event.
    # Exclude only terminal IDs at the end of the stream from ITL. Keep the
    # original groups and full usage counts; never invent an EOS arrival time.
    itl_groups=[{**group,'token_ids':list(group['token_ids'])} for group in groups]
    excluded=0
    while itl_groups and itl_groups[-1]['token_ids'][-1] in terminal_token_ids:
        itl_groups[-1]['token_ids'].pop();excluded+=1
        if not itl_groups[-1]['token_ids']:itl_groups.pop()
    exact = bool(itl_groups) and all(len(group['token_ids'])==1 for group in itl_groups)
    consistent = usage is not None and token_count==usage
    intervals = [(b['t_mono_ns']-a['t_mono_ns'])/1e6 for a,b in zip(itl_groups,itl_groups[1:])] if exact and consistent else []
    first = groups[0]['t_mono_ns'] if groups else None
    last = groups[-1]['t_mono_ns'] if groups else None
    return {'latency_ms':(end-start)/1e6,'ttft_ms':(first-start)/1e6 if first is not None else '',
            'tpot_ms':(last-first)/1e6/(usage-1) if first is not None and usage is not None and usage>1 else '',
            'observed_output_tokens':token_count,'token_count_matches_usage':consistent,
            'itl_output_tokens':token_count-excluded,'terminal_tokens_excluded_from_itl':excluded,
            'itl_measurement_valid':exact and consistent,'itl_ms':intervals,
            'itl_p50_ms':percentile(intervals,.5),'itl_p90_ms':percentile(intervals,.9),
            'itl_p99_ms':percentile(intervals,.99)}


async def receive(session, url, payload, on_start=None, terminal_token_ids=()):
    result = {'t_mono_ns':mono_ns(),'t_wall_iso':utc(), 'http_status':'',
              'model_answer':'','reasoning_answer':'','finish_reason':'',
              'prompt_tokens':'','output_tokens':'','cached_prompt_tokens':'','error':''}
    groups = [];content = [];reasoning = []
    if on_start:on_start(result)
    try:
        async with session.post(url,json=payload) as response:
            result['http_status'] = response.status
            if response.status!=200:raise RuntimeError('HTTP '+str(response.status)+': '+(await response.text())[:1000])
            done = False
            while True:
                raw = await response.content.readline()
                if not raw:break
                if not raw.startswith(b'data:'):continue
                received = mono_ns();wall = utc()
                data = raw[5:].strip()
                if data==b'[DONE]':done=True;break
                if not data:continue
                event = json.loads(data)
                if event.get('error'):raise RuntimeError(str(event['error'])[:1000])
                usage = event.get('usage')
                if usage:
                    result['prompt_tokens']=usage.get('prompt_tokens',result['prompt_tokens'])
                    result['output_tokens']=usage.get('completion_tokens',result['output_tokens'])
                    cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
                    if cached is not None:result['cached_prompt_tokens']=cached
                choices = event.get('choices') or []
                if not choices:continue
                choice = choices[0];delta = choice.get('delta') or {}
                if choice.get('finish_reason') is not None:result['finish_reason']=choice['finish_reason']
                ids = choice.get('token_ids',delta.get('token_ids'))
                if ids:
                    if not isinstance(ids,list) or not all(isinstance(value,int) for value in ids):
                        raise ValueError('Invalid streamed token IDs')
                    groups.append({'t_mono_ns':received,'t_wall_iso':wall,'token_ids':ids})
                if delta.get('content'):content.append(delta['content'])
                reason = delta.get('reasoning',delta.get('reasoning_content'))
                if reason:reasoning.append(reason)
            if not done:raise ValueError('Stream ended without DONE')
            if not isinstance(result['output_tokens'],int):raise ValueError('Missing completion token usage')
            if not groups:raise ValueError('No streamed output token IDs received')
    except Exception as error:
        result['error']=type(error).__name__+': '+str(error)
    end = mono_ns()
    result.update(t_end_mono_ns=end,t_end_wall_iso=utc(),model_answer=''.join(content),reasoning_answer=''.join(reasoning))
    usage = result['output_tokens'] if isinstance(result['output_tokens'],int) else None
    result.update(trace_metrics(groups,result['t_mono_ns'],end,usage,terminal_token_ids))
    return result,groups


async def ordered_sessions(items, concurrency, execute):
    """Allow one in-flight request per session while bounding total concurrency."""
    queues = {}
    for index,item in enumerate(items):queues.setdefault(item['session_id'],[]).append((index,item))
    sem = asyncio.Semaphore(concurrency);results = [None]*len(items)
    async def worker(queue):
        for index,item in queue:
            async with sem:results[index]=await execute(index,item)
    await asyncio.gather(*(worker(queue) for queue in queues.values()))
    return results


def payload(config, messages, max_tokens, salt):
    return {'model':config['served_model'],'messages':messages,'max_tokens':max_tokens,
            'temperature':config['temperature'],'top_p':config['top_p'],'top_k':config['top_k'],
            'min_p':config['min_p'],'seed':42,'stream':True,
            'stream_options':{'include_usage':True},'return_token_ids':True,
            'chat_template_kwargs':{'enable_thinking':False},'cache_salt':salt}


def meets_slo(row, config):
    if row['error'] or row['finish_reason']=='length' or row['ttft_ms']=='':return False
    return (float(row['ttft_ms'])<=config['slo']['ttft_ms']
            and (row['tpot_ms']=='' or float(row['tpot_ms'])<=config['slo']['tpot_ms'])
            and float(row['latency_ms'])<=config['slo']['end_to_end_ms'])


async def warmup(root, config, run):
    messages=[{'role':'system','content':'Unscored runtime initialization. Reply in English.'},
              {'role':'user','content':'Independent warm-up material. '*160+'Reply only with Ready.'}]
    records=[]
    timeout=aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for index,key in enumerate(('A','A','B','B','C'),1):
            request=payload(config,messages,16,run['cache_salt']+':warm:'+key)
            response,groups=await receive(session,run['url'],request,terminal_token_ids=config['terminal_token_ids'])
            records.append({'index':index,'cache_salt':request['cache_salt'],'response':response,'token_groups':groups})
            (root/'cells'/run['tag']/'warmup.json').write_text(json.dumps(records,indent=2,ensure_ascii=True)+'\n')
            if response['error']:raise RuntimeError('Warm-up failed: '+response['error'])
            if response['cached_prompt_tokens']=='' and run['cache']=='off':
                response['cached_prompt_tokens']=0
                response['cached_prompt_tokens_basis']='verified_disabled_configuration'
            if response['cached_prompt_tokens']=='':raise RuntimeError('Per-request cached-token usage is unavailable')
            expected_hit=run['cache']=='on' and index in (2,4)
            if (response['cached_prompt_tokens']>0)!=expected_hit:
                raise RuntimeError('Cache-salt isolation/reuse check failed at warm-up '+str(index))
            if not response['token_count_matches_usage']:raise RuntimeError('Warm-up token IDs do not match completion usage')
            if response['reasoning_answer'] or '<think>' in response['model_answer']:
                raise RuntimeError('Unexpected reasoning in non-thinking mode')
    (root/'cells'/run['tag']/'warmup.json').write_text(json.dumps(records,indent=2,ensure_ascii=True)+'\n')
    print(json.dumps({'warmup_requests':len(records),'cache_salt_isolation_valid':True,
        'token_usage_accounting_valid':True,
        'per_token_stream_valid':all(row['response']['itl_measurement_valid'] for row in records)}))


async def benchmark(root,config,run):
    definition=config['inputs'][run['input_key']]
    items=[json.loads(line) for line in (root/definition['relative_input']).read_text().splitlines()]
    evaluator=run_bench.load_evaluator(WORKSPACE/'evaluators'/(definition['dataset']+'.py'))
    hook=getattr(evaluator,'validate_environment',None)
    if hook:hook()
    paths=root/'workspace/results';paths.mkdir(exist_ok=True)
    out=paths/(run['tag']+'.csv')
    if out.exists():raise RuntimeError('Refusing to overwrite results')
    trace_path=root/'traces'/(run['tag']+'.tokens.jsonl')
    request_path=root/'traces'/(run['tag']+'.requests.jsonl')
    if request_path.exists():raise RuntimeError('Requests already started; no automatic repeats')
    interval_pool=[]
    started=mono_ns();started_wall=utc()
    with trace_path.open('x') as traces,request_path.open('x') as requests, (paths/(run['tag']+'.partial.jsonl')).open('x') as partial:
        persist_lock=asyncio.Lock()
        timeout=aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async def execute(index,item):
                def on_start(value):
                    requests.write(json.dumps({'item_id':item['item_id'],'session_id':item['session_id'],
                        'turn':item['turn'],'t_mono_ns':value['t_mono_ns'],'t_wall_iso':value['t_wall_iso']})+'\n');requests.flush()
                response,groups=await receive(session,run['url'],payload(config,evaluator.build_messages(item),definition['max_tokens'],run['cache_salt']),on_start,config['terminal_token_ids'])
                response['cached_prompt_tokens_basis']='reported_usage'
                if response['cached_prompt_tokens']=='' and run['cache']=='off':
                    response['cached_prompt_tokens']=0
                    response['cached_prompt_tokens_basis']='verified_disabled_configuration'
                intervals=response.pop('itl_ms');interval_pool.extend(intervals)
                trace={'item_id':item['item_id'],'session_id':item['session_id'],'turn':item['turn'],
                    'start_mono_ns':response['t_mono_ns'],'end_mono_ns':response['t_end_mono_ns'],
                    'token_groups':groups,'error':response['error']}
                row={'run_id':run['tag'],'timestamp_utc':response['t_wall_iso'],
                    'item_id':item['item_id'],'session_id':item['session_id'],'turn':item['turn'],
                    'dataset':definition['dataset'],'cache':run['cache'],'concurrency':run['concurrency'],
                    'system_prompt_size':definition['system_prompt_size'],'history':definition['history'],
                    'seed':42,'max_tokens':definition['max_tokens'],
                    'prompt':json.dumps(item['messages'],ensure_ascii=True),
                    'gold':'' if evaluator.get_gold(item) is None else str(evaluator.get_gold(item)),
                    'extracted_answer':'','correct':'','evaluation_error':'','evaluation_details':'',**response}
                def persist():
                    traces.write(json.dumps(trace,ensure_ascii=True)+'\n');traces.flush()
                    partial.write(json.dumps(row,ensure_ascii=True)+'\n');partial.flush()
                async with persist_lock:await asyncio.to_thread(persist)
                if response['error']:raise RuntimeError('Transport failure; stop admitting new requests and preserve this attempt: '+response['error'])
                return row,item
            row_items=await ordered_sessions(items,run['concurrency'],execute)
    ended=mono_ns();ended_wall=utc()
    duration=(ended-started)/1e9
    evaluation_s=run_bench.evaluate_rows(evaluator,row_items)
    rows=[value[0] for value in row_items]
    for row in rows:row['slo_met']=meets_slo(row,config)
    for sid in {row['session_id'] for row in rows}:
        ordered=sorted((row for row in rows if row['session_id']==sid),key=lambda row:int(row['turn']))
        assert all(a['t_end_mono_ns']<=b['t_mono_ns'] for a,b in zip(ordered,ordered[1:]))
    write_csv(out,rows)
    scored=[row for row in rows if str(row['correct']).strip()!='']
    correct=sum(run_bench.truthy_correct(row['correct']) for row in scored)
    valid=[row for row in rows if not row['error']]
    summary={'run_id':run['tag'],'requests':len(rows),'successful_requests':len(valid),
        'request_errors':sum(bool(row['error']) for row in rows),
        'evaluation_errors':sum(bool(row['evaluation_error']) for row in rows),
        'length_truncated':sum(row['finish_reason']=='length' for row in rows),
        'scored_requests':len(scored),'correct':correct,'accuracy':correct/len(scored) if scored else None,
        'duration_s':duration,'evaluation_duration_s':evaluation_s,'start_utc':started_wall,'end_utc':ended_wall,
        'throughput_req_s':len(valid)/duration,'slo_goodput_req_s':sum(row['slo_met'] for row in rows)/duration,
        'quality_goodput_req_s':sum(row['slo_met'] and run_bench.truthy_correct(row['correct']) for row in scored)/duration if scored else None,
        'mean_ttft_ms':statistics.mean(float(row['ttft_ms']) for row in valid) if valid else None,
        'itl_p50_ms':percentile(interval_pool,.5),'itl_p90_ms':percentile(interval_pool,.9),'itl_p99_ms':percentile(interval_pool,.99),
        'itl_intervals':len(interval_pool),'invalid_itl_responses':sum(not row['itl_measurement_valid'] for row in rows),
        'itl_fully_resolved_responses':sum(row['itl_measurement_valid'] for row in rows),
        'itl_response_coverage':sum(row['itl_measurement_valid'] for row in rows)/len(rows),
        'itl_possible_intervals':sum(max(row['itl_output_tokens']-1,0) for row in rows),
        'itl_interval_coverage':len(interval_pool)/max(1,sum(max(row['itl_output_tokens']-1,0) for row in rows)),
        'observed_output_tokens':sum(row['observed_output_tokens'] for row in rows),
        'cached_prompt_tokens':sum(int(row['cached_prompt_tokens']) for row in valid if row['cached_prompt_tokens']!=''),
        'prompt_tokens':sum(int(row['prompt_tokens']) for row in valid),
        'unexpected_reasoning_responses':sum(bool(row['reasoning_answer']) or '<think>' in row['model_answer'] for row in rows),
        'session_order_verified':True,'arrival_clock':'CLOCK_MONOTONIC_RAW on the single client host',
        'itl_definition':'Client nonterminal token-ID receipt intervals; trailing EOS IDs excluded from ITL only; no interpolation for multi-token events.',
        'tpot_definition':'Last minus first received output-token group time divided by full completion usage minus one, including terminal IDs.'}
    hook=getattr(evaluator,'summarize_evaluations',None)
    if hook:summary['evaluation_metrics']=hook(rows)
    (paths/(run['tag']+'.summary.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=True)+'\n')
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--mode',choices=('warmup','benchmark'),required=True)
    args=parser.parse_args()
    config=json.loads((args.root/'config.json').read_text())
    run=json.loads((args.root/'cells'/args.run/'run.json').read_text())
    asyncio.run((warmup if args.mode=='warmup' else benchmark)(args.root,config,run))


if __name__=='__main__':main()
