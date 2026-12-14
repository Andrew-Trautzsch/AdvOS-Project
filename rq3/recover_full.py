#!/usr/bin/env python3
"""Bounded restart of this experiment; preserve completed cells and attempts."""
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(sys.argv[1]).resolve();stop_stalled='--stop-stalled' in sys.argv[2:]
assert json.loads((root/'config.json').read_text()).get('schema_version')==1
assert json.loads((root/'config.json').read_text())['root']==str(root)
lock=(root/'records/recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
config=json.loads((root/'config.json').read_text());status=json.loads((root/'status.json').read_text())
def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=True)+'\n');temp.replace(path)
def command(args):return subprocess.check_output(args,text=True,timeout=30).strip()
if status['status']=='complete':
    print('Inference complete; recovery must not submit more requests.');sys.exit(0)
generation=len(list((root/'records').glob('controller-generation-*.json')))+1
assert generation<=config['max_controller_generations'],'Controller recovery limit reached'
for name,wanted in json.loads((root/'records/execution-source-sha256.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==wanted,name
current=root/'records/current-controller.json'
pid=json.loads(current.read_text())['pid'] if current.exists() else None
proc=Path('/proc/'+str(pid)+'/cmdline')
if pid and proc.exists() and str(root) in proc.read_bytes().replace(b'\0',b' ').decode():
    assert stop_stalled,'Controller is still running; inspect its progress before interrupting it'
    health=json.loads(command(['python3','-B',str(root/'scripts/health_probe.py'),str(root)]))
    assert health['issues'],'Healthy controller must not be interrupted'
    os.kill(pid,signal.SIGTERM)
    for _ in range(50):
        if not proc.exists():break
        time.sleep(1)
    else:raise RuntimeError('Controller did not stop; no force kill or duplicate launch was performed')
# Stop only containers explicitly labelled for this exact experiment.
containers=command(['podman','ps','--filter','label=aos.experiment='+root.name,'--format','{{.ID}}']).splitlines()
for container in containers:subprocess.run(['podman','stop','--time','20',container],check=True,timeout=45,capture_output=True)
gpu=command(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'])
if gpu:
    save(root/'status.json',{**status,'status':'waiting_for_gpu','reason':'Foreign GPU processes are present; none were stopped.'})
    print('Waiting for the GPU to become free; no foreign process was stopped.');sys.exit(0)
archive=root/'records'/('recovery_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));archive.mkdir()
for path in (root/'cells').glob('*/run.json'):
    run=json.loads(path.read_text())
    if run['status']=='complete':continue
    assert run['attempt']<config['max_attempts_per_cell'],'Cell attempt limit reached'
    (archive/(path.parent.name+'.json')).write_bytes(path.read_bytes())
    run.update(status='failed',interrupted_attempt_retained=True,recovery_record=str(archive.relative_to(root)))
    save(path,run)
save(root/'records/recovery-approval.json',{'allowed':True,'generation':generation,
    'authorization':'Operator explicitly invoked rq3/recover_full.py; no unattended agent is installed.',
    'scientific_config_changed':False,'completed_cells_repeated':False,'failed_attempts_retained':True})
save(root/'status.json',{**status,'status':'preparing_recovery','updated_utc':datetime.now(timezone.utc).isoformat()})
logpath=root/'records'/('controller-recovery-'+str(generation)+'.log')
with logpath.open('x') as log:
    process=subprocess.Popen(['bash',str(root/'workspace/scripts/gpu_lock.sh'),'python3','-B',str(root/'scripts/run_full.py'),str(root),'--resume'],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
save(root/'records/recovery-launch.json',{'pid':process.pid,'generation':generation,'log':str(logpath)})
print(json.dumps({'recovery_submitted':True,'generation':generation,'launcher_pid':process.pid,'log':str(logpath)}))
