#!/usr/bin/env python3
"""Read-only health snapshot; never submits an inference request."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

root=Path(sys.argv[1]).resolve();status=json.loads((root/'status.json').read_text());issues=[]
def command(args):return subprocess.check_output(args,text=True,timeout=20).strip()
def alive(pid):
    try:return str(root) in Path('/proc/'+str(pid)+'/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:return False
current=root/'records/current-controller.json'
controller=json.loads(current.read_text()) if current.exists() else {}
pid=controller.get('pid');is_alive=alive(pid) if pid else False
phase=status['status'];complete=phase=='complete'
if (root/'records/preflight-error.json').exists():issues.append('offline_preflight_failed')
if phase in ('preparing','preparing_preflight'):
    driver_file=root/'records/preflight-driver.json'
    if driver_file.exists() and not (root/'records/initial-launch.json').exists():
        driver_pid=json.loads(driver_file.read_text())['pid']
        if not Path('/proc/'+str(driver_pid)).exists():issues.append('offline_preflight_driver_exited_without_launch')
    initial=root/'records/initial-launch.json'
    if initial.exists() and not current.exists():
        initial_pid=json.loads(initial.read_text())['pid']
        if not Path('/proc/'+str(initial_pid)).exists():issues.append('initial_launcher_exited_without_controller')
    preflight=root/'records/preflight-processes.json'
    if preflight.exists():
        workers=json.loads(preflight.read_text())
        context_done=json.loads((root/'config.json').read_text()).get('offline_context_check_passed',False)
        if not context_done and not Path('/proc/'+str(workers['context'])).exists():issues.append('offline_context_worker_exited_without_success')
        if not (root/'records/current-model-verification.json').exists() and not Path('/proc/'+str(workers['model_verification'])).exists():issues.append('model_verification_worker_exited_without_success')
if phase in ('failed','needs_attention','preflight_failed'):issues.append('experiment_'+phase)
elif phase not in ('preparing','preparing_preflight','waiting_for_gpu','complete','preparing_recovery','queued') and not is_alive:
    issues.append('controller_not_running')
tag=status.get('current_tag');current_completed=0;submitted=0;paths=[root/'status.json']
if tag:
    for suffix,kind in (('.partial.jsonl','responses'),):
        p=root/'workspace/results'/(tag+suffix)
        if p.exists():
            with p.open() as source:current_completed=sum(1 for _ in source)
            paths.append(p)
    p=root/'traces'/(tag+'.requests.jsonl')
    if p.exists():
        with p.open() as source:submitted=sum(1 for _ in source)
        paths.append(p)
    paths.extend((root/'cells'/tag).glob('*.log'))
paths.extend((root/'server').glob('generation_*/*.log'))
age=max(0,time.time()-max(p.stat().st_mtime for p in paths if p.exists()))
limit=7200 if phase=='grading' else 2700 if phase=='starting' else 1800
if is_alive and not complete and age>limit:issues.append('no_progress_beyond_phase_limit')
free=shutil.disk_usage(root).free
if free<20*1024**3 and not complete:issues.append('less_than_20_GiB_free')
gpu_csv=command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'])
containers=command(['podman','ps','--filter','label=aos.experiment='+root.name,'--filter','label=aos.role=server','--format','{{.ID}}']).splitlines()
owned=set()
for container in containers:
    owned.update(int(v.strip()) for v in command(['podman','top',container,'hpid']).splitlines()[1:] if v.strip())
gpu_pids={int(line.split(',')[0]) for line in gpu_csv.splitlines() if line.strip()}
foreign=sorted(gpu_pids-owned)
if foreign and not complete and phase not in ('waiting_for_gpu','queued'):issues.append('foreign_gpu_processes')
api=None
if phase in ('running','warming_up','grading') and is_alive:
    try:
        with urllib.request.urlopen('http://127.0.0.1:31000/v1/models',timeout=10) as response:
            api=response.status==200
        if not api:issues.append('model_api_unhealthy')
    except OSError:api=False;issues.append('model_api_unreachable')
post_path=root/'records/postprocessing-status.json'
post=json.loads(post_path.read_text()) if post_path.exists() else {}
if complete and post.get('status')=='failed':issues.append('postprocessing_failed')
report={'checked_utc':datetime.now(timezone.utc).isoformat(),'root':str(root),'status':phase,'controller_pid':pid,
    'controller_alive':is_alive,'completed_cells':status.get('completed_cells',0),
    'completed_scored_requests':status.get('completed_scored_requests',0),'current_tag':tag,
    'current_attempt_completed_responses':current_completed,'current_attempt_submitted_requests':submitted,
    'activity_age_s':age,'stall_threshold_s':limit,'free_disk_gib':free/1024**3,'gpu_processes_csv':gpu_csv,
    'foreign_gpu_pids':foreign,'model_api_healthy':api,'issues':issues,'healthy':not issues,
    'postprocessing_status':post.get('status'),'report_exists':(root/'REPORT.md').exists() and post.get('status')=='complete','waiting_gpu_now_free':phase=='waiting_for_gpu' and not gpu_pids}
print(json.dumps(report,ensure_ascii=True),flush=True)
