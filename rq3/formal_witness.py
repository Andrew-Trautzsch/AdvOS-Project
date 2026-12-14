"""Continuous host-side measurement witnesses; does not change GPU state."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import threading
import time


def command(args):
    value=subprocess.run(args,text=True,capture_output=True,timeout=10)
    return value.stdout.strip() if value.returncode==0 else 'unavailable: '+value.stderr.strip()[:400]


def gpu_processes():
    data=command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'])
    if data.startswith('unavailable:'):raise RuntimeError(data)
    return [{'pid':int(row[0].strip()),'process':row[1].strip(),'memory_mib':row[2].strip()}
            for row in csv.reader(data.splitlines()) if row]


def read(path):
    try:return Path(path).read_text().strip()
    except OSError:return 'unavailable'


class Witness:
    def __init__(self,path,owned_pids):
        self.path=Path(path);self.owned=set(owned_pids);self.stop_event=threading.Event()
        self.foreign=set();self.errors=[];self.samples=0
        self.thread=threading.Thread(target=self.loop,daemon=True)

    def sample(self):
        processes=gpu_processes();foreign=[row['pid'] for row in processes if row['pid'] not in self.owned]
        self.foreign.update(foreign)
        gpu=command(['nvidia-smi','--query-gpu=index,uuid,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks_event_reasons.active','--format=csv,noheader,nounits'])
        return {'t_mono_ns':time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),'t_wall_iso':datetime.now(timezone.utc).isoformat(),
                'gpu_processes':processes,'foreign_gpu_pids':foreign,'gpu_csv':gpu,
                'gpu_csv_fields':['index','uuid','driver_version','utilization.gpu','utilization.memory','memory.used','memory.total','power.draw','temperature.gpu','clocks_event_reasons.active'],
                'loadavg':read('/proc/loadavg'),'pressure':{kind:read('/proc/pressure/'+kind) for kind in ('cpu','memory','io')},
                'meminfo':read('/proc/meminfo'),'cpu_stat':read('/proc/stat').splitlines()[:11],
                'net_dev':read('/proc/net/dev'),'diskstats':read('/proc/diskstats')}

    def loop(self):
        with self.path.open('x') as target:
            while True:
                try:
                    target.write(json.dumps(self.sample(),ensure_ascii=True)+'\n');target.flush();self.samples+=1
                except Exception as error:self.errors.append(type(error).__name__+': '+str(error))
                if self.stop_event.wait(1):break

    def start(self):self.thread.start()

    def stop(self):
        self.stop_event.set();self.thread.join(timeout=25)
        if self.thread.is_alive():self.errors.append('Witness thread failed to stop')
        return {'measurement_valid':not self.foreign and not self.errors and self.samples>0,
                'foreign_gpu_pids':sorted(self.foreign),'witness_errors':self.errors,'samples':self.samples}
