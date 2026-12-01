"""Frozen-window ESM2-150M, with atomic per-protein completion and restart."""
import argparse
import csv
import gc
import gzip
import hashlib
import json
from pathlib import Path
import time
import torch
import esm
import numpy as np

from runtime_common import OUT, ROOT, GROUP, CKPT, CHECKPOINT_SHA, rows, sha, check_protocol, group_path, log

def starts(length):
    return sorted(set(range(0,length-1022+1,512)) | {max(0,length-1022)})

def atomic_npz(path, **items):
    temporary = path.with_suffix('.npz.part')
    with temporary.open('wb') as f:
        np.savez(f,**items)
    temporary.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=GROUP)
    stage = parser.parse_args().stage
    started = time.perf_counter()
    protocol = check_protocol()
    if stage in ('core','seen'):
        tlock = json.loads((OUT/'150m_test_lock.json').read_text())
        assert tlock['protocol_lock_sha256']==protocol
        assert sha(OUT/'150m/head.joblib')==tlock['head_sha256']
        assert sha(OUT/'150m/validation.npz')==tlock['validation_score_sha256']
    manifest = rows(stage)
    path = OUT/'150m'/stage
    units = path/'units'
    units.mkdir(parents=True,exist_ok=True)
    matrix = path/'features.npz'
    stage_log = path/'extraction.jsonl'
    sid = sha(group_path(stage))
    acc = [r['accession'] for r in manifest]
    seq_hashes = [r['sequence_sha256'] for r in manifest]
    if matrix.exists():
        with np.load(matrix,allow_pickle=False) as z:
            assert z['accessions'].tolist()==acc and z['sequence_sha256'].tolist()==seq_hashes
            assert z['lock'].item()==protocol and z['manifest_sha256'].item()==sid
            assert z['embedding'].shape==(len(manifest),640) and z['embedding'].dtype==np.float32 and np.isfinite(z['embedding']).all()
        log(stage_log,dict(event='already_complete',matrix_sha256=sha(matrix)))
        return
    def read(row):
        with np.load(units / (row['accession']+'.npz'),allow_pickle=False) as z:
            assert z['sequence_sha256'].item()==row['sequence_sha256'] and z['lock'].item()==protocol and z['manifest_sha256'].item()==sid
            vector = z['embedding']
            assert vector.shape==(640,) and vector.dtype==np.float32 and np.isfinite(vector).all()
            return vector
    pending = []
    for r in sorted(manifest,key=lambda x:(int(x['length']),x['accession'])):
        if (units / (r['accession']+'.npz')).exists():
            read(r)
        else:
            pending.append(r)
    if pending:
        wanted = {r['accession']:r for r in pending}
        sequences = {}
        with gzip.open(ROOT/'data/interim/full_scale/proteins.tsv.gz','rt') as f:
            for raw in csv.DictReader(f,delimiter='\t'):
                a=raw['accession']
                if a in wanted:
                    seq=raw['sequence']
                    row=wanted[a]
                    assert a not in sequences and len(seq)==int(row['length'])
                    assert hashlib.sha256(seq.encode('ascii')).hexdigest()==row['sequence_sha256']
                    sequences[a]=seq
                    if len(sequences)==len(wanted):
                        break
        assert len(sequences)==len(wanted)
        torch.set_num_threads(2)
        torch.manual_seed(1729)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        assert torch.cuda.is_available() and CKPT.stat().st_size==592774773 and sha(CKPT)==CHECKPOINT_SHA
        torch.cuda.set_per_process_memory_fraction(0.62, device=0)
        checkpoint = torch.load(CKPT,map_location='cpu',weights_only=False)
        model,alphabet=esm.pretrained.load_model_and_alphabet_core('esm2_t30_150M_UR50D',checkpoint,None)
        del checkpoint
        model.eval().to('cuda')
        convert=alphabet.get_batch_converter()
        batch=8
        log(stage_log,dict(event='start',previously_complete=len(manifest)-len(pending),n_pending=len(pending),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__))
        for begin in range(0,len(pending),64):
            block=pending[begin:begin+64]
            work=[(r['accession'], s, sequences[r['accession']][s:s+1022])
                  for r in block for s in starts(int(r['length']))]
            sums={r['accession']:np.zeros((int(r['length']),640),np.float32) for r in block}
            counts={r['accession']:np.zeros(int(r['length']),np.uint8) for r in block}
            cursor=0
            while cursor<len(work):
                chunk=work[cursor:cursor+batch]
                tokens=None
                step=time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                try:
                    tokens=convert([(a,s) for a,_,s in chunk])[2].cuda()
                    with torch.inference_mode():
                        feats=model(tokens,repr_layers=[30],return_contacts=False)['representations'][30].cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    log(stage_log,dict(event='oom',chunk_first=chunk[0][0],batch=len(chunk)))
                    if len(chunk)==1:
                        raise
                    tokens=None
                    gc.collect()
                    torch.cuda.empty_cache()
                    batch=max(b for b in (1,2,4) if b<len(chunk))
                    continue
                assert feats.shape==(len(chunk),tokens.shape[1],640) and feats.dtype==np.float32 and np.isfinite(feats).all()
                for i,(a,start,fragment) in enumerate(chunk):
                    n=len(fragment)
                    sums[a][start:start+n]+=feats[i,1:n+1]
                    counts[a][start:start+n]+=1
                cursor+=len(chunk)
                log(stage_log,dict(event='windows',n=len(chunk),seconds=time.perf_counter()-step,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
                del tokens,feats
            for r in block:
                a=r['accession']
                assert counts[a].min()>=1
                vector=(sums[a]/counts[a][:,None]).mean(axis=0).astype(np.float32)
                assert vector.shape==(640,) and np.isfinite(vector).all()
                atomic_npz(units/(a+'.npz'),embedding=vector,sequence_sha256=r['sequence_sha256'],lock=protocol,manifest_sha256=sid)
            log(stage_log,dict(event='committed',units=len(block),pending_done=begin+len(block)))
            # Drop inactive CUDA segments after committing each block.
            torch.cuda.empty_cache()
    embedding=np.stack([read(r) for r in manifest])
    atomic_npz(matrix,embedding=embedding,accessions=acc,sequence_sha256=seq_hashes,
               lock=protocol,manifest_sha256=sid,checkpoint_sha256=CHECKPOINT_SHA)
    log(stage_log,dict(event='complete',seconds=time.perf_counter()-started,units=len(manifest),
                       windows=sum(len(starts(int(r['length']))) for r in manifest),matrix_sha256=sha(matrix)))

if __name__=='__main__':
    main()
