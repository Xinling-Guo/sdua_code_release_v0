import sys
import json
import time
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
V1=ROOT/'reports/expansion_execution_2026-11-20'
GPU=ROOT/'.venv-esm-gpu/bin/python'
sys.path.insert(0,str(V1))
import runtime_common as old

FROZEN=old.FROZEN
CHECKPOINT=OUT/'cache/prott5.bin'
CONFIG=V1/'cache/prott5'
TEST_LOCK=OUT/'test_lock.json'
rows, sha, stamp, atomic_json, log, group_path = old.rows, old.sha, old.stamp, old.atomic_json, old.log, old.group_path

def lock():
    path=OUT/'execution_lock_v2.json'
    data=json.loads(path.read_text())
    for path_name,expected in data['sha256'].items():
        if sha(ROOT/path_name)!=expected:
            raise RuntimeError('Locked input changed: '+path_name)
    return sha(path)

def starts(length):
    return sorted(set(range(0,length-1022+1,512)) | {max(0,length-1022)})

def atomic_npz(path, **content):
    import numpy as np
    tmp=path.with_suffix('.npz.partial')
    with tmp.open('wb') as f:
        np.savez(f,**content)
    tmp.replace(path)
