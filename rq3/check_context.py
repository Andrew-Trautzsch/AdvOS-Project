#!/usr/bin/env python3
"""Count every proposed prompt offline; never load model weights or generate."""
import time
started = time.monotonic()
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping
import transformers
from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root',type=Path)
args = parser.parse_args();root = args.root
config = json.loads((root/'config.json').read_text())
tokenizer = AutoTokenizer.from_pretrained(config['container_model_path'],local_files_only=True,trust_remote_code=False)
records = [];summaries = {};cache = {}
for key,item in config['inputs'].items():
    path = root/item['relative_input']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    lengths = []
    for row in rows:
        signature = json.dumps(row['messages'],sort_keys=True)
        if signature not in cache:
            encoded = tokenizer.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
            ids = encoded['input_ids'] if isinstance(encoded,Mapping) else encoded
            if hasattr(ids,'tolist'):ids = ids.tolist()
            if ids and isinstance(ids[0],(tuple,list)):
                assert len(ids)==1;ids = ids[0]
            assert len(ids)>10 and all(isinstance(value,int) for value in ids)
            cache[signature] = len(ids)
        count = cache[signature];lengths.append(count)
        records.append({'input_key':key,'item_id':row['item_id'],'turn':row['turn'],
                        'input_tokens':count,'output_budget':item['max_tokens'],
                        'required_context_tokens':count+item['max_tokens']})
    print(json.dumps({'input_key':key,'checked_rows':len(rows),'max_input_tokens':max(lengths)}),flush=True)
    summaries[key] = {'requests':len(rows),'min_input_tokens':min(lengths),'max_input_tokens':max(lengths),
                     'output_budget':item['max_tokens'],'max_required_context_tokens':max(lengths)+item['max_tokens']}
required = max(row['required_context_tokens'] for row in records)
selected = next((value for value in (4096,8192,16384,32768,40960) if required+64<=value),None)
if selected is not None and selected>config['model_context_capacity']:selected=None
if selected is None:raise ValueError('Proposed inputs exceed the pinned model context capacity')
if selected != 8192:raise ValueError('Native model token lengths require a context-limit decision; the previous studies used 8192')
for row in records:row['headroom_tokens'] = selected-row['required_context_tokens']
with (root/'analysis/context_lengths.csv').open('w',newline='') as target:
    writer=csv.DictWriter(target,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
report = {'checked_inputs':len(records),'distinct_serialized_conversations':len(cache),
          'tokenizer_revision':config['model_revision'],'transformers_version':transformers.__version__,
          'enable_thinking':False,'max_input_tokens':max(row['input_tokens'] for row in records),
          'max_required_context_tokens':required,'selected_max_model_len':selected,
          'minimum_headroom_tokens':selected-required,'all_inputs_fit_selected_limit':True,
          'inputs_exceeding_4096':sum(row['required_context_tokens']>4096 for row in records),
          'elapsed_s_including_python_imports':time.monotonic()-started,'inputs':summaries,
          'inference_requests_sent':0,'model_weights_loaded':False}
(root/'analysis/context_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=True)+'\n')
config['max_model_len']=selected;config['offline_context_check_passed']=True
temporary=root/'config.json.tmp'
temporary.write_text(json.dumps(config,indent=2,ensure_ascii=True)+'\n');temporary.replace(root/'config.json')
print(json.dumps(report,indent=2))
