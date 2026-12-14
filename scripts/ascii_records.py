"""Lossless ASCII CSV storage for original multilingual benchmark content."""
import csv
import json

MARKER='json_encoded_fields'

def encode_csv_row(row):
    result=dict(row);encoded=[]
    for key,value in row.items():
        if key!=MARKER and isinstance(value,str) and not value.isascii():
            result[key]=json.dumps(value,ensure_ascii=True);encoded.append(key)
    result[MARKER]=json.dumps(encoded,ensure_ascii=True)
    return result

def decode_csv_row(row):
    result=dict(row)
    for key in json.loads(result.pop(MARKER,'[]') or '[]'):result[key]=json.loads(result[key])
    return result

def read_csv(path):
    with path.open(newline='',encoding='ascii') as source:return [decode_csv_row(row) for row in csv.DictReader(source)]

def write_csv(path,rows):
    with path.open('x',newline='',encoding='ascii') as target:
        fields=[key for key in rows[0] if key!=MARKER]+[MARKER]
        writer=csv.DictWriter(target,fieldnames=fields);writer.writeheader()
        writer.writerows(encode_csv_row(row) for row in rows)
