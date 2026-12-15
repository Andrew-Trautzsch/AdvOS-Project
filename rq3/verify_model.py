#!/usr/bin/env python3
"""Recheck the current model bytes against the previously verified revision."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

root=Path(sys.argv[1]);config=json.loads((root/'config.json').read_text());started=time.monotonic()
expected=json.loads((root/'records/model-sha256.json').read_text());actual={}
try:
    for name,wanted in expected['files'].items():
        with (Path(config['host_model_path'])/name).open('rb') as source:
            actual[name]=hashlib.file_digest(source,'sha256').hexdigest()
        assert actual[name]==wanted,name
        print('Verified',name,flush=True)
    report={'passed':True,'verified_utc':datetime.now(timezone.utc).isoformat(),'revision':config['model_revision'],
            'files':actual,'elapsed_s':time.monotonic()-started}
    target=root/'records/current-model-verification.json';temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(target)
except BaseException as error:
    (root/'records/preflight-error.json').write_text(json.dumps({'stage':'model_verification','error':str(error)},indent=2)+'\n')
    raise
