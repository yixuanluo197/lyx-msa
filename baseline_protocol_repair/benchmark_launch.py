"""Measure unchanged full-gradient steps with one versus two local workers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .provenance import sha256, verify_source


def measure(snapshot, source, private, uuid, workers):
    processes=[]; begin=time.monotonic()
    for i in range(workers):
        tag=f'concurrency_{workers}_{i}'
        log=(private/'logs'/f'{tag}.log').open('x')
        command=[sys.executable,'-u','-B','-m','baseline_protocol_repair.runner',
                 '--phase','benchmark','--source-root',str(source),'--private',str(private),
                 '--dataset','MELD','--objective','legacy','--model','cmerc',
                 '--gpu-uuid',uuid,'--tag',tag]
        env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
             'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(snapshot),
             'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        processes.append((subprocess.Popen(command,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT),log,tag))
    rows=[]
    for process,log,tag in processes:
        status=process.wait();log.close()
        if status:raise RuntimeError(f'Concurrency probe failed: {tag}; see its preserved log')
        path=private/'benchmark'/tag/'benchmark_receipt.json'
        row=json.loads(path.read_bytes());row['receipt_sha256']=sha256(path);rows.append(row)
    return {'workers':workers,'wall_seconds':time.monotonic()-begin,'receipts':rows,
            'steady_steps_per_second':sum(r['measured_steps'] for r in rows)/max(sum(r['step_seconds']) for r in rows),
            'max_worker_peak_gpu_bytes':max(r['peak_gpu_bytes'] for r in rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('snapshot','source-root','private'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--gpu-uuid',required=True);a=p.parse_args()
    lock=verify_source(a.snapshot)
    target=a.private/'CONCURRENCY_BENCHMARK.json'
    if target.exists():raise FileExistsError('Do not overwrite a completed resource measurement')
    one=measure(a.snapshot,a.source_root,a.private,a.gpu_uuid,1)
    two=measure(a.snapshot,a.source_root,a.private,a.gpu_uuid,2)
    ratio=two['steady_steps_per_second']/one['steady_steps_per_second']
    result={'source_lock_sha256':sha256(a.snapshot/'SOURCE_LOCK.json'),'source_commit':lock['git_commit'],
            'gpu_uuid':a.gpu_uuid,'one_worker':one,'two_workers':two,'steady_throughput_ratio':ratio,
            'selected_workers_per_gpu':2 if ratio>=1.05 else 1,'selection':'two only if measured steady throughput improves at least 5%',
            'test_accessed':False,'probe_model':'MELD legacy CMERC','batch_size':16,'precision':'FP32',
            'scope':'resource probe, not a performance result; six full-gradient steps per worker'}
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
