from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FROZEN = ROOT / 'plan/performance_gate_v1'
BASE = ROOT / 'reports/expansion_feasibility_2026-11-20'
CKPT = BASE / 'cache/esm2_t30_150M_UR50D.pt'
DIAMOND = BASE / 'inputs/diamond_local/usr/bin/diamond'
GROUP = {'train':'supervised_train','validation':'supervised_validation',
         'core':'core_sdua_test','seen':'seen_reference_test'}
CHECKPOINT_SHA = '881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62'
SIZE = {'train':17839,'validation':3123,'core':406,'seen':466}

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8 << 20),b''):
            digest.update(block)
    return digest.hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def atomic_json(path, item):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.json.part')
    temp.write_text(json.dumps(item,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def group_path(stage):
    return FROZEN / (GROUP[stage] + '_units.csv')

def rows(stage):
    with group_path(stage).open() as f:
        data = list(csv.DictReader(f))
    if len(data) != SIZE[stage] or len({r['accession'] for r in data}) != SIZE[stage]:
        raise RuntimeError('Manifest row count or uniqueness mismatch: '+stage)
    return data

def check_protocol():
    lock_path = OUT/'execution_lock_v1.json'
    lock = json.loads(lock_path.read_text())
    for rel,digest in lock['input_hashes'].items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError('Locked input mismatch: '+rel)
    return sha(lock_path)

def log(path, data):
    with path.open('a') as f:
        f.write(json.dumps({'time_utc':stamp(), **data},allow_nan=False)+'\n')
