"""Pinned full-residue ProtT5, one split, sharded per-unit checkpoint."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import resource
import time
import numpy as np
import torch
from transformers import T5EncoderModel, T5Config, T5Tokenizer
from common import OUT, ROOT, CHECKPOINT, CONFIG, TEST_LOCK, rows, sha, lock, starts, atomic_npz, log, group_path

DIM=1024

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['train','validation','core','seen'])
    stage=p.parse_args().stage
    start=time.perf_counter()
    version=lock()
    if stage in ('core','seen'):
        t=json.loads(TEST_LOCK.read_text())
        assert t['protocol']==version
        for rel,digest in t['sha256'].items():
            assert sha(OUT/rel)==digest,rel
    dest=OUT/'features'/stage
    dest.mkdir(parents=True,exist_ok=True)
    members=rows(stage)
    manifest=sha(group_path(stage))
    ids=[r['accession'] for r in members]
    hashes=[r['sequence_sha256'] for r in members]
    log_path=dest/'execution.jsonl'
    matrix_path=dest/'features.npz'
    if matrix_path.exists():
        with np.load(matrix_path,allow_pickle=False) as z:
            assert z['lock'].item()==version and z['manifest'].item()==manifest
            assert z['accessions'].tolist()==ids and z['sequence_sha256'].tolist()==hashes
            assert z['embedding'].shape==(len(members),DIM) and z['embedding'].dtype==np.float32 and np.isfinite(z['embedding']).all()
        return

    def unitpath(i):
        return dest/f'shard_{i//64:03d}'/f'{ids[i]}.npz'

    def read(i):
        path=unitpath(i)
        with np.load(path,allow_pickle=False) as z:
            v=z['embedding']
            assert (z['sequence_sha256'].item()==hashes[i] and z['lock'].item()==version and
                    z['manifest'].item()==manifest and v.shape==(DIM,) and v.dtype==np.float32 and np.isfinite(v).all())
            assert int(z['windows'])==len(starts(int(members[i]['length'])))
            assert z['vector_sha256'].item()==hashlib.sha256(v.tobytes()).hexdigest()
            return v
    pending=[]
    for i in range(len(ids)):
        if unitpath(i).exists():
            read(i)
        else:
            pending.append(i)
    log(log_path,dict(event='start',stage=stage,previously_verified=len(ids)-len(pending),pending=len(pending)))
    if pending:
        expected={ids[i]:i for i in pending}
        seqs={}
        with gzip.open(ROOT/'data/interim/full_scale/proteins.tsv.gz','rt') as f:
            for row in csv.DictReader(f,delimiter='\t'):
                a=row['accession']
                if a not in expected:
                    continue
                seq=row['sequence']
                i=expected[a]
                assert a not in seqs and int(members[i]['length'])==len(seq) and hashes[i]==hashlib.sha256(seq.encode()).hexdigest()
                seqs[a]=seq
                if len(seqs)==len(expected):
                    break
        assert len(seqs)==len(expected)
        torch.set_num_threads(2)
        torch.manual_seed(1729)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        cfg=T5Config.from_pretrained(str(CONFIG),local_files_only=True)
        tok=T5Tokenizer.from_pretrained(str(CONFIG),local_files_only=True,legacy=True)
        state=torch.load(CHECKPOINT,weights_only=True,map_location='cpu',mmap=True)
        with torch.device('meta'):
            model=T5EncoderModel(cfg)
        keys=model.load_state_dict(state,strict=False,assign=True)
        assert not (set(keys.missing_keys)-{'encoder.embed_tokens.weight','shared.weight'}) and not keys.unexpected_keys
        if 'shared.weight' in keys.missing_keys:
            model.shared=model.encoder.embed_tokens
        model.tie_weights()
        assert not any(p.is_meta or p.dtype!=torch.float16 for p in model.parameters())
        free,total=torch.cuda.mem_get_info()
        assert free>=sum(p.numel() for p in model.parameters())*2+400*2**20
        model=model.eval().to(device='cuda',dtype=torch.float16)
        del state
        log(log_path,dict(event='loaded',torch=torch.__version__,gpu=torch.cuda.get_device_name(),free_bytes_before_transfer=free,total_bytes=total,seconds=time.perf_counter()-start))
        accum_seconds=0.
        peak_alloc=0
        for done,i in enumerate(pending,1):
            path=unitpath(i)
            path.parent.mkdir(exist_ok=True)
            a=ids[i]
            seq=seqs[a]
            window_starts=starts(len(seq))
            try:
                sums=np.zeros((len(seq),DIM),np.float32)
                count=np.zeros(len(seq),np.uint8)
                then=time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                for j in window_starts:
                    fragment=seq[j:j+1022]
                    residues=re.sub(r'[UZOB]','X',fragment)
                    assert not (set(residues)-set('ACDEFGHIKLMNPQRSTVWYX'))
                    features=tok(' '.join(residues),return_tensors='pt',add_special_tokens=True,truncation=False)
                    n=len(fragment)
                    assert features.input_ids.shape==(1,n+1) and int(features.input_ids[0,-1])==tok.eos_token_id
                    assert not (features.input_ids==tok.unk_token_id).any()
                    features={k:v.cuda() for k,v in features.items()}
                    with torch.inference_mode():
                        output=model(**features).last_hidden_state
                        assert output.dtype==torch.float16
                        r=output[0,:n].float().cpu().numpy()
                    assert r.shape==(n,DIM) and np.isfinite(r).all()
                    sums[j:j+n]+=r
                    count[j:j+n]+=1
                    del features,output,r
                assert count.min()>=1
                mean=(sums/count[:,None]).mean(axis=0,dtype=np.float32)
                assert mean.shape==(DIM,) and np.isfinite(mean).all()
                allocated=torch.cuda.max_memory_allocated()
                peak_alloc=max(peak_alloc,allocated)
                elapsed=time.perf_counter()-then
                accum_seconds+=elapsed
                atomic_npz(path,embedding=mean,sequence_sha256=hashes[i],lock=version,manifest=manifest,
                           vector_sha256=hashlib.sha256(mean.tobytes()).hexdigest(),windows=len(window_starts),
                           n_transformed=len(re.findall(r'[UZOB]',seq)),compute_seconds=elapsed,
                           peak_allocated_bytes=allocated)
                if done%64==0:
                    torch.cuda.empty_cache()
                    log(log_path,dict(event='progress',units=len(ids)-len(pending)+done,pending=len(pending)-done,compute_seconds=accum_seconds,allocator_peak_allocated_bytes=peak_alloc))
            except (RuntimeError,AssertionError) as exc:
                log(log_path,dict(event='hold',accession=a,length=len(seq),sequence_sha256=hashes[i],
                                  window_starts=window_starts,error=type(exc).__name__+': '+str(exc),
                                  allocator_allocated_bytes=torch.cuda.memory_allocated(),
                                  cuda_free_bytes=torch.cuda.mem_get_info()[0]))
                raise
    vectors=np.stack([read(i) for i in range(len(ids))])
    assert vectors.shape==(len(ids),DIM)
    atomic_npz(matrix_path,embedding=vectors,accessions=ids,sequence_sha256=hashes,lock=version,manifest=manifest)
    log(log_path,dict(event='complete',units=len(ids),windows=sum(len(starts(int(r['length']))) for r in members),
                      seconds=time.perf_counter()-start,sha256=sha(matrix_path),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    main()
