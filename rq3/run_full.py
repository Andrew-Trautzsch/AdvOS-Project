#!/usr/bin/env python3
"""Run the frozen single-repetition RQ3 matrix under the shared GPU lock."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parent))
from formal_witness import Witness,gpu_processes

parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
parser.add_argument('--resume',action='store_true',help='Continue after an explicitly validated recovery; completed scored cells are never repeated.')
args=parser.parse_args();ROOT=args.root.resolve();CONFIG=json.loads((ROOT/'config.json').read_text())
EXPECTED=CONFIG['formal_requests']
TOTAL_CELLS=CONFIG['measurement_cells']
GENERATION=len(list((ROOT/'records').glob('controller-generation-*.json')))+1
SERVER=ROOT/'server'/('generation_'+str(GENERATION))
SERVER.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'workspace'))
from scripts.ascii_records import read_csv
URL='http://127.0.0.1:'+str(CONFIG['port'])

def utc():return datetime.now(timezone.utc).isoformat()
def save(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=True)+'\n');tmp.replace(path)
def event(kind,**values):
    value={'timestamp_utc':utc(),'t_mono_ns':time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'event':kind,**values}
    with (ROOT/'records/events.jsonl').open('a') as target:target.write(json.dumps(value,ensure_ascii=True)+'\n')
    print(json.dumps(value,ensure_ascii=True),flush=True)
def output(args):return subprocess.check_output(args,text=True,timeout=30).strip()
def http(path,payload=None):
    req=urllib.request.Request(URL+path,data=None if payload is None else json.dumps(payload).encode(),
                               headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=20) as response:return response.read().decode()
def metrics(path):path.write_text(http('/metrics'))
def owned(container):return {int(line.strip()) for line in output(['podman','top',container,'hpid']).splitlines()[1:] if line.strip()}
def no_foreign(container=None):
    allowed=owned(container) if container else set()
    foreign=[row for row in gpu_processes() if row['pid'] not in allowed]
    if foreign:raise RuntimeError('Foreign GPU processes prevent starting another cell: '+str(foreign))
def run_client(run,mode):
    command=['podman','run','--rm','--pull=never','--network=host','--userns=keep-id',
             '--label','aos.experiment='+ROOT.name,'--label','aos.role=client',
             '-e','PYTHONDONTWRITEBYTECODE=1','-v',str(ROOT)+':/experiment',
             '--workdir','/experiment/workspace','--entrypoint','python3',CONFIG['benchmark_image'],
             '-B','/experiment/workspace/scripts/formal_client.py','--root','/experiment',
             '--run',run['tag'],'--mode',mode]
    with (ROOT/'cells'/run['tag']/(mode+'.log')).open('x') as target:
        completed=subprocess.run(command,stdout=target,stderr=subprocess.STDOUT)
    if completed.returncode:raise RuntimeError(mode+' client failed; inspect '+run['tag']+'/'+mode+'.log')

def validate_server(container,cache):
    # Waiting allows engine counters from previous work to settle before snapshots.
    time.sleep(11)
    text=http('/metrics');(SERVER/(cache+'-initial.prom')).write_text(text)
    line=next(line for line in text.splitlines() if line.startswith('vllm:cache_config_info{'))
    labels=dict(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"\\]*(?:\\.[^"\\]*)*)"',line))
    assert labels['enable_prefix_caching']==str(cache=='on')
    report=json.loads((ROOT/'analysis/context_report.json').read_text())
    assert int(labels['kv_cache_size_tokens'])>=report['max_required_context_tokens']
    checks=[]
    counts=read_csv(ROOT/'analysis/context_lengths.csv')
    for key,definition in CONFIG['inputs'].items():
        items=[json.loads(line) for line in (ROOT/definition['relative_input']).read_text().splitlines()]
        expected={row['item_id']:int(row['input_tokens']) for row in counts if row['input_key']==key}
        longest=max(items,key=lambda item:expected[item['item_id']])
        body=json.loads(http('/tokenize',{'model':CONFIG['served_model'],'messages':longest['messages'],
                 'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}}))
        assert body['count']==expected[longest['item_id']]
        checks.append({'input_key':key,'item_id':longest['item_id'],'offline_tokens':expected[longest['item_id']],
                       'server_tokens':body['count']})
    inspected=json.loads(output(['podman','inspect',container]))[0]
    save(SERVER/(cache+'-validation.json'),{'validated_utc':utc(),'cache_configuration':labels,
        'tokenizer_checks':checks,'container':{key:inspected.get(key) for key in ('Id','Image','ImageDigest','ImageName','Path','Args')}})
    event('server_validated',cache=cache,kv_cache_size_tokens=int(labels['kv_cache_size_tokens']))

def execute_attempt(cell,cache,container,attempt):
    tag='full_'+cell['cell_id']+'_'+cache+'_a'+str(attempt).zfill(2)
    path=ROOT/'cells'/tag
    if (path/'run.json').exists():
        previous=json.loads((path/'run.json').read_text())
        if previous['status']=='complete':event('skip_complete_cell',tag=tag);return
        raise RuntimeError('A previous cell attempt exists; no automatic repetition: '+tag)
    path.mkdir();definition=CONFIG['inputs'][cell['input_key']]
    assert hashlib.sha256((ROOT/definition['relative_input']).read_bytes()).hexdigest()==definition['sha256']
    no_foreign(container)
    run={**cell,'tag':tag,'cache':cache,'url':URL+'/v1/chat/completions',
         'cache_salt':ROOT.name+':'+tag,'status':'warming_up','started_utc':utc(),
         'formal_requests_started':False,'container':container,'attempt':attempt,'logical_id':cell['cell_id']+'_'+cache}
    save(path/'run.json',run);event('cell_started',tag=tag,requests=cell['requests'])
    save(ROOT/'status.json',{**progress(),'status':'warming_up','pid':os.getpid(),'current_tag':tag,'updated_utc':utc()})
    run_client(run,'warmup')
    warmups=json.loads((path/'warmup.json').read_text());assert len(warmups)==5
    event('warmup_complete',tag=tag,requests=5)
    time.sleep(11);metrics(ROOT/'metrics'/(tag+'_before.prom'))
    witness=Witness(ROOT/'witness'/(tag+'.jsonl'),owned(container));witness.start()
    run['status']='measuring';run['formal_requests_started']=True;save(path/'run.json',run)
    save(ROOT/'status.json',{**progress(),'status':'running','pid':os.getpid(),'current_tag':tag,'updated_utc':utc()})
    event('measurement_started',tag=tag,requests=cell['requests'])
    begin=time.monotonic()
    try:run_client(run,'benchmark')
    finally:
        run['witness']=witness.stop();run['inference_client_s']=time.monotonic()-begin
        save(path/'run.json',run)
    time.sleep(11);metrics(ROOT/'metrics'/(tag+'_after.prom'))
    summary_path=ROOT/'workspace/results'/(tag+'.summary.json')
    summary=json.loads(summary_path.read_text());rows=read_csv(ROOT/'workspace/results'/(tag+'.csv'))
    assert len(rows)==summary['requests']==cell['requests']
    expected={row['item_id']:int(row['input_tokens']) for row in read_csv(ROOT/'analysis/context_lengths.csv') if row['input_key']==cell['input_key']}
    assert all(row['error'] or int(row['prompt_tokens'])==expected[row['item_id']] for row in rows)
    if summary['request_errors'] or summary['evaluation_errors'] or summary['unexpected_reasoning_responses']:
        raise RuntimeError('Measurement/quality pipeline errors recorded; remaining cells were not started')
    if cache=='off':assert not summary['cached_prompt_tokens']
    if definition['dataset']=='humaneval':
        save(ROOT/'status.json',{**progress(),'status':'grading','pid':os.getpid(),'current_tag':tag,'updated_utc':utc()})
        command=['python3','-B',str(ROOT/'workspace/scripts/grade_humaneval.py'),
            '--input',str(ROOT/definition['relative_input']),'--results',str(ROOT/'workspace/results'/(tag+'.csv')),
            '--runtime','podman','--image',CONFIG['benchmark_image']]
        with (path/'grading.log').open('x') as target:
            result=subprocess.run(command,stdout=target,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('HumanEval grading failed; inference records retained')
        quality=json.loads((ROOT/'workspace/results'/(tag+'.graded.summary.json')).read_text())
        graded=read_csv(ROOT/'workspace/results'/(tag+'.graded.csv'))
        summary['functional_accuracy']=quality['accuracy']
        summary['functional_quality_goodput_req_s']=sum(row['correct'].lower()=='true' and row['slo_met'].lower()=='true' for row in graded)/summary['duration_s']
    summary['measurement_valid']=run['witness']['measurement_valid']
    save(path/'validated_summary.json',summary)
    run['status']='complete';run['finished_utc']=utc();run['summary']=summary;save(path/'run.json',run)
    event('cell_complete',tag=tag,requests=cell['requests'],duration_s=summary['duration_s'],
          accuracy=summary.get('functional_accuracy',summary['accuracy']),measurement_valid=summary['measurement_valid'])
    save(ROOT/'status.json',{**progress(),'status':'running','pid':os.getpid(),'updated_utc':utc()})

def selected():
    result={}
    for path in (ROOT/'cells').glob('*/run.json'):
        state=json.loads(path.read_text())
        if state['status']=='complete':
            assert state['logical_id'] not in result,'Multiple valid attempts for one logical cell'
            result[state['logical_id']]=state
    return result

def progress():
    states=selected()
    save(ROOT/'analysis/selected_runs.json',{logical:run['tag'] for logical,run in states.items()})
    return {'completed_cells':len(states),'completed_scored_requests':sum(v['requests'] for v in states.values()),
            'planned_scored_requests':EXPECTED,'planned_warmups':CONFIG['planned_unscored_warmup_requests']}

def execute_cell(cell,cache,container):
    logical=cell['cell_id']+'_'+cache
    if logical in selected():
        event('skip_complete_cell',logical_id=logical);return
    prior=[json.loads(p.read_text()) for p in (ROOT/'cells').glob('*/run.json')
           if json.loads(p.read_text()).get('logical_id')==logical]
    attempt=max((v['attempt'] for v in prior),default=0)+1
    if prior:assert args.resume and all(v['status']=='failed' for v in prior),'Unvalidated incomplete attempt'
    assert attempt<=CONFIG['max_attempts_per_cell'],'Maximum attempts exceeded'
    try:execute_attempt(cell,cache,container,attempt)
    except BaseException as error:
        path=ROOT/'cells'/('full_'+logical+'_a'+str(attempt).zfill(2))/'run.json'
        if path.exists():
            state=json.loads(path.read_text());state.update(status='failed',failed_utc=utc(),failure=type(error).__name__+': '+str(error))
            save(path,state)
        raise

def server_group(cache):
    if all(cell['cell_id']+'_'+cache in selected() for cell in CONFIG['schedule_cells']):
        event('skip_complete_cache_group',cache=cache);return
    no_foreign()
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',CONFIG['port']))==0:raise RuntimeError('API port is occupied')
    name='aos-rq3-'+re.sub('[^a-z0-9_.-]','-',ROOT.name.lower())[-40:]+'-'+cache+'-g'+str(GENERATION)
    command=['podman','run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
        '--label','aos.experiment='+ROOT.name,'--label','aos.role=server',
        '--device','nvidia.com/gpu='+str(CONFIG['gpu']),'--memory',CONFIG['host_memory_limit'],
        '--cpus',str(CONFIG['host_cpu_limit']),'--pids-limit','4096',
        '-e','VLLM_USE_FLASHINFER_SAMPLER=0','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1',
        '-v',CONFIG['hf_cache_path']+':/root/.cache/huggingface:ro',
        '-v',CONFIG['vllm_cache_path']+':/root/.cache/vllm','--entrypoint','vllm',CONFIG['vllm_image'],'serve',
        '--model',CONFIG['container_model_path'],'--served-model-name',CONFIG['served_model'],
        '--host','127.0.0.1','--port',str(CONFIG['port']),'--dtype',CONFIG['dtype'],
        '--max-model-len',str(CONFIG['max_model_len']),'--gpu-memory-utilization',str(CONFIG['gpu_memory_utilization']),
        '--generation-config','vllm','--seed','42','--enable-prompt-tokens-details']
    command.append('--enable-prefix-caching' if cache=='on' else '--no-enable-prefix-caching')
    command.extend(CONFIG.get('server_extra_args',[]))
    save(SERVER/(cache+'-command.json'),command)
    save(ROOT/'status.json',{**progress(),'status':'starting','pid':os.getpid(),'current_tag':None,'updated_utc':utc()})
    event('server_starting',cache=cache,container=name)
    started=time.monotonic()
    with (SERVER/(cache+'.log')).open('ab') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            ready=False
            for _ in range(900):
                if process.poll() is not None:raise RuntimeError('Inference server exited before readiness')
                try:
                    models=json.loads(http('/v1/models'))
                    if any(row['id']==CONFIG['served_model'] for row in models.get('data',[])):ready=True;break
                except (OSError,ValueError):pass
                time.sleep(2)
            if not ready:raise TimeoutError('Model startup exceeded 30 minutes')
            event('server_ready',cache=cache,startup_s=time.monotonic()-started)
            checks=json.loads((ROOT/'records/harness-checks.json').read_text());assert checks['passed']
            validate_server(name,cache)
            for cell in CONFIG['schedule_cells']:execute_cell(cell,cache,name)
        finally:
            subprocess.run(['podman','stop','--time','20',name],capture_output=True,timeout=45)
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=15)
            event('server_stopped',cache=cache,container=name)

def main():
    assert CONFIG['schema_version']==1 and CONFIG['repetitions']==1 and EXPECTED==sum(v['source_records'] for v in CONFIG['samples'].values())*16
    assert CONFIG['offline_context_check_passed'] and CONFIG['max_model_len']<=CONFIG['model_context_capacity']
    assert json.loads((ROOT/'records/launch-gates.json').read_text())['passed']
    assert json.loads((ROOT/'records/current-model-verification.json').read_text())['passed']
    assert (ROOT/'records/model-sha256.json').is_file()
    for name,wanted in json.loads((ROOT/'records/execution-source-sha256.json').read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==wanted,name
    if args.resume:
        approval=json.loads((ROOT/'records/recovery-approval.json').read_text())
        assert approval['allowed'] and approval['generation']==GENERATION
        assert GENERATION<=CONFIG['max_controller_generations']
    else:
        assert GENERATION==1,'Use the validated recovery procedure after an interrupted run'
    save(ROOT/'records'/('controller-generation-'+str(GENERATION)+'.json'),
         {'started_utc':utc(),'pid':os.getpid(),'generation':GENERATION,'resume':args.resume})
    save(ROOT/'records/current-controller.json',{'pid':os.getpid(),'generation':GENERATION})
    save(ROOT/'status.json',{**progress(),'status':'starting','pid':os.getpid(),'generation':GENERATION,'updated_utc':utc()})
    refused=subprocess.run(['bash',str(ROOT/'workspace/scripts/gpu_lock.sh'),'true'],capture_output=True,text=True)
    save(ROOT/'records/lock-refusal-proof.json',{'exit_code':refused.returncode,'stdout':refused.stdout,'stderr':refused.stderr})
    assert refused.returncode==75,'Second measurement was not refused under the shared lock'
    event('experiment_resumed' if args.resume else 'experiment_started',requests=EXPECTED,warmups=CONFIG['planned_unscored_warmup_requests'],cache_order=CONFIG['cache_order'],generation=GENERATION)
    try:
        for cache in CONFIG['cache_order']:server_group(cache)
        states=list(selected().values())
        assert len(states)==TOTAL_CELLS and sum(v['requests'] for v in states)==EXPECTED
        save(ROOT/'status.json',{**progress(),'status':'complete','completed_utc':utc(),
            'completed_warmups_in_selected_attempts':TOTAL_CELLS*5})
        event('experiment_complete',requests=EXPECTED,warmups_in_selected_attempts=TOTAL_CELLS*5)
    except BaseException as error:
        save(ROOT/'status.json',{**progress(),'status':'failed','failed_utc':utc(),'error':type(error).__name__+': '+str(error),'pid':os.getpid()})
        event('experiment_failed',error=type(error).__name__+': '+str(error));raise


if __name__=='__main__':
    def interrupted(signum,frame):raise KeyboardInterrupt('Controller interrupted by signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    main()
