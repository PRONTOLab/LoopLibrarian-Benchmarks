#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import time

import gpu_target
from common import ROOT, OUT as HERE, setting
import local_execution as executor

def stats(xs):
    q = statistics.quantiles(xs, n=4, method='inclusive')
    # The paper reports the arithmetic mean of the five timed iterations;
    # minimum and median are retained for reference.
    return dict(samples_ms=xs, mean_ms=statistics.fmean(xs), min_ms=min(xs),
                median_ms=statistics.median(xs), max_ms=max(xs), iqr_ms=q[2]-q[0])

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trace', action='store_true', help='separate vendor execution audit, not primary timing')
    p.add_argument('kernel')
    p.add_argument('variant')
    args = p.parse_args()
    executor.require_gpu_target()
    d = HERE / args.kernel
    exe = d / args.variant
    if args.variant == 'raised':
        build = json.loads((d/'build.json').read_text())
        if (build.get('source_build_rc') != 0 or build.get('gpu_build_rc') != 0 or
                build.get('raised_sha256') != hashlib.sha256(exe.read_bytes()).hexdigest()):
            raise SystemExit('Refusing stale or failed raised build')
    if args.trace:
        assert args.variant == 'raised'
        args.variant = 'raised-trace'
    staging = '/tmp/looplibrarian-artifact-gpu-' + hashlib.sha256(str(HERE).encode()).hexdigest()[:12]
    target = staging + '/' + args.kernel + '-' + args.variant
    probe = (ROOT/'scripts/correctness/fig3_board_preflight.py').read_text()
    rc, out = executor.run("python3 - <<'PY'\n"+probe+"\nPY",timeout=40)
    (d/(args.variant+'-preflight.json')).write_text(out)
    if rc:
        raise SystemExit('Board preflight rejected; no executable started')
    rc, out = executor.run('mkdir -p '+staging,timeout=30)
    if rc or executor.stage(exe,target):
        raise SystemExit('Local staging failed')
    monitor = target+'.thermal'
    monitor_command = ('tegrastats --interval 100' if gpu_target.name() == 'jetson' else
                       'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -lms 100')
    sample_pattern = '@[0-9]+([.][0-9]+)?C' if gpu_target.name() == 'jetson' else '^[0-9]+$'
    command = ('ulimit -c 0; chmod +x '+target+'; '
               'export LD_LIBRARY_PATH='+shlex.quote(gpu_target.library_path())+'; '
               +monitor_command+' > '+monitor+' 2>&1 & monitor=$!; '
               # Short reference programs can finish before tegrastats starts.
               # Await a real sample before entering the executable's timers.
               'sample_wait=0; while ! grep -Eq '+shlex.quote(sample_pattern)+' '+monitor+'; do '
               'sample_wait=$((sample_wait+1)); '
               'if [ "$sample_wait" -ge 200 ] || ! kill -0 "$monitor" 2>/dev/null; then '
               'kill "$monitor" 2>/dev/null; wait "$monitor" 2>/dev/null; exit 125; fi; '
               'sleep 0.01; done; '
               'taskset -c '+str(int(setting('cpu',0)))+' env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
               'POLYGEIST_CUDA_GRAPH=0 POLYGEIST_V2_TRACE='+str(int(args.trace))+' timeout 900 '+target+'; '
               'rc=$?; kill "$monitor" 2>/dev/null; wait "$monitor" 2>/dev/null; exit "$rc"')
    start=time.time()
    executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest()
    host_uptime=subprocess.check_output(['uptime'],text=True).strip()
    rc,out=executor.run(command,timeout=940)
    (d/(args.variant+'.log')).write_text(out)
    tr,thermal=executor.run('cat '+monitor,timeout=30)
    (d/(args.variant+'-thermal.log')).write_text(thermal)
    row=dict(kernel=args.kernel,variant=args.variant,rc=rc,elapsed_s=time.time()-start,
             sha256=executable_sha256,cuda_graph=False,started_at_unix=start,
             host_uptime=host_uptime)
    row['command'] = command
    row['vendor_trace'] = re.findall(r'POLYGEIST_V2_STATS[^\n]+',out)
    records=re.findall(r'POLYGEIST_GPU_REGION_TIMING[^\n]+',out)
    if records:
        for key in ('compute_device_ms','compute_wall_ms','memory_device_ms','e2e_host_ms',
                    'h2d_device_ms','d2h_device_ms','d2d_device_ms','alloc_device_ms','free_device_ms'):
            xs=[float(re.search(r'\b'+key+r'=([0-9.]+)',line)[1]) for line in records]
            row[key]={'all_iterations':xs}
            if len(xs)==10:row[key].update(stats(xs[5:]))
    xs=[float(x) for x in re.findall(r'POLYBENCH_NATIVE_GPU_TIMING device_ms=([0-9.]+)',out)]
    if xs:
        row['compute_device_ms']={'all_iterations':xs}
        if len(xs)==10:row['compute_device_ms'].update(stats(xs[5:]))
    xs=[float(x) for x in re.findall(r'POLYBENCH_NATIVE_GPU_WALL_MS ([0-9.]+)',out)]
    if xs:
        row['compute_wall_ms']={'all_iterations':xs}
        if len(xs)==10:row['compute_wall_ms'].update(stats(xs[5:]))
    row['warmups']=out.count('phase=warmup')
    row['host_timing_scope'] = ('compute_wall_ms is asynchronous submission time; '
        'e2e_host_ms is synchronized and includes allocation/transfers' if args.variant.startswith('raised')
        else 'compute_wall_ms synchronizes the CUDA stop event')
    row['measured']=out.count('phase=sample')
    row['dump_count']=out.count('==BEGIN DUMP_ARRAYS==')
    temperatures=[float(x) for x in re.findall(r'@([0-9.]+)C' if gpu_target.name() == 'jetson' else r'(?m)^([0-9.]+)$',thermal)]
    row['max_temperature_c']=max(temperatures or [0])
    row['thermal_ok']=tr==0 and bool(temperatures) and row['max_temperature_c']<85
    (d/(args.variant+'-run.json')).write_text(json.dumps(row,indent=2)+'\n')
    print(args.kernel,args.variant,'rc',rc,'samples',row['measured'],'dumps',row['dump_count'],
          'mean_device_ms',row.get('compute_device_ms',{}).get('mean_ms'),flush=True)
    raise SystemExit(rc)

if __name__=='__main__':main()
