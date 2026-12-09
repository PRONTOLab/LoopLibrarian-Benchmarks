"""Llama: 19-operation coverage and the complete FP32 layer versus real ggml."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys
import gpu_target
from common import ROOT, OUT, command, environment, save, setting, sha
from coverage import campaign
import local_execution

INPUT=ROOT/'llama/inputs'
BINARIES=['llama_native','llama_resident','llama_ggml']
# Paper Section 4.2.2: 15 of 19 operations matched; Table "Llama inference
# runtime" reports the arithmetic mean of five timed iterations.
PAPER_RECOGNIZED=15
PAPER_MEAN_MS={'llama_native':274.45,'llama_ggml':9.62,'llama_resident':11.48}

def build():
    rows=[dict(r, source=str(INPUT/'llama_forward_ops.c'), flags=[])
          for r in json.loads((INPUT/'operations.json').read_text())]
    coverage=campaign(rows,OUT/'coverage')
    save(OUT/'coverage.json',coverage)
    env=environment(POLYGEIST_LLAMA_BENCH=INPUT,
        POLYGEIST_LLAMA_SOURCE=INPUT/'llama2_extended_forward_bench.c')
    command([ROOT/'scripts/correctness/build_llama_reproduction.sh', OUT],OUT/'build.log',env,timeout=10800)
    save(OUT/'build.json',dict(binaries={n:sha(OUT/n) for n in BINARIES},
         inputs={p.name:sha(p) for p in INPUT.glob('*.c')},
         expert_source_sha256=sha(ROOT/'scripts/correctness/llama_extended_ggml_bench.cpp')))

def run():
    local_execution.require_gpu_target()
    cuda_graph = int(setting('cuda_graph', 1))
    if cuda_graph not in (0, 1):
        raise ValueError('cuda_graph must be 0 or 1')
    build=json.loads((OUT/'build.json').read_text())
    target='/tmp/looplibrarian-artifact-llama-'+sha(OUT/'build.json')[:12]
    ggml=Path(os.environ['POLYGEIST_GGML_BUILD'])
    deps={}
    for lib in (ggml/'ggml/src').rglob('libggml*.so.0'):
        if local_execution.stage(lib.resolve(),target+'/'+lib.name):raise RuntimeError('ggml library staging failed')
        deps[lib.name]=sha(lib)
    if len(deps)<4:raise RuntimeError('Expected ggml, ggml-base, ggml-cpu and ggml-cuda libraries')
    save(OUT/'ggml-libraries.json',deps)
    probe=(ROOT/'scripts/correctness/fig3_board_preflight.py').read_text()
    rows=[]
    for name in BINARIES:
        rc,log=local_execution.run("python3 - <<'PY'\n"+probe+"\nPY",40)
        (OUT/(name+'-preflight.json')).write_text(log)
        if rc:raise RuntimeError('Board preflight failed')
        if sha(OUT/name)!=build['binaries'][name]:raise RuntimeError('Executable changed since build')
        exe=target+'/'+name
        if local_execution.stage(OUT/name,exe):raise RuntimeError('Llama executable staging failed')
        libs=target+':'+gpu_target.library_path()
        cmd=('chmod +x '+shlex.quote(exe)+'; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
             'POLYGEIST_CUDA_GRAPH='+str(cuda_graph)+' LD_LIBRARY_PATH='+shlex.quote(libs)+' timeout 900 taskset -c '+
             str(int(setting('cpu',0)))+' '+shlex.quote(exe))
        if name=='llama_ggml':cmd+=' --warmup 5 --iters 5 --dump-all'
        rc,log=local_execution.run(cmd,940);(OUT/(name+'.log')).write_text(log)
        samples=[float(line.split(',')[-1]) for line in log.splitlines()
                 if line.startswith(('RESIDENT_SAMPLE,','TIMING_SAMPLE,'))]
        row=dict(name=name,returncode=rc,command=cmd,sha256=sha(OUT/name),samples_ms=samples,
                 cuda_graph_replay=bool(cuda_graph),
                 timing_scope='device interval' if name=='llama_resident' else 'wall time')
        if name=='llama_resident':
            row['wall_samples_ms']=[float(line.split(',')[-2]) for line in log.splitlines()
                                    if line.startswith('RESIDENT_SAMPLE,')]
        rows.append(row);save(OUT/'runs.json',rows)
        if rc or len(samples)!=5 or not all(math.isfinite(v) and v>0 for v in samples):
            raise RuntimeError(f'{name}: run or timing sample validation failed')

def summarize():
    sys.path.insert(0,str(ROOT/'scripts/correctness'))
    from compare_llama_outputs import read_logits,compare
    outputs={n:read_logits(OUT/(n+'.log'),32000) for n in BINARIES}
    checks={a+'_vs_'+b:compare(outputs[a],outputs[b]) for a,b in
            [('llama_resident','llama_ggml'),('llama_resident','llama_native'),('llama_ggml','llama_native')]}
    covered=json.loads((OUT/'coverage.json').read_text())
    rows=json.loads((OUT/'runs.json').read_text())
    if sorted(r['name'] for r in rows)!=sorted(BINARIES):
        raise RuntimeError('Expected one timing run each for native CPU, LoopLibrarian and ggml')
    for r in rows:
        if (r['returncode'] or len(r['samples_ms'])!=5 or
            not all(math.isfinite(v) and v>0 for v in r['samples_ms'])):
            raise RuntimeError('Invalid saved run')
        # The paper reports the mean; minimum and median are kept for reference.
        r.update(mean_ms=statistics.fmean(r['samples_ms']), minimum_ms=min(r['samples_ms']),
                 median_ms=statistics.median(r['samples_ms']), paper_mean_ms=PAPER_MEAN_MS[r['name']])
        if 'wall_samples_ms' in r:
            wall=r['wall_samples_ms']
            if len(wall)!=5 or not all(math.isfinite(v) and v>0 for v in wall):
                raise RuntimeError('Invalid saved wall-time samples')
            r.update(wall_mean_ms=statistics.fmean(wall), wall_minimum_ms=min(wall),
                     wall_median_ms=statistics.median(wall))
    recognized=sum(r['recognized'] for r in covered)
    passed=checks['llama_resident_vs_llama_ggml']['strict_failures']==0
    result=dict(operations=len(covered),recognized=recognized,abi_lowered=sum(r['abi_ok'] for r in covered),
                coverage_matches_paper=recognized==PAPER_RECOGNIZED and len(covered)==19, expert_comparison_passed=passed,
                coverage_count_meets_paper=recognized>=PAPER_RECOGNIZED and len(covered)==19,
                paper_recognized=PAPER_RECOGNIZED,comparisons=checks,timings=rows,
                paper_looplibrarian_ms=PAPER_MEAN_MS['llama_resident'],
                protocol='FP32, one token/layer; five warmups and five samples, arithmetic mean of the five samples '
                         '(device interval for LL, wall time for native CPU and ggml); minimum and median retained; '
                         'native CPU strict comparison disclosed separately.')
    save(OUT/'summary.json',result)
    print('Llama',recognized,'/',len(covered),'expert comparison',passed)
    for r in rows:
        print(f"{r['name']}: mean {r['mean_ms']:.3f} ms (paper {r['paper_mean_ms']:.2f} ms), "
              f"minimum {r['minimum_ms']:.3f} ms, median {r['median_ms']:.3f} ms")
        if 'wall_mean_ms' in r:
            print(f"  wall time: mean {r['wall_mean_ms']:.3f} ms, minimum {r['wall_minimum_ms']:.3f} ms, "
                  f"median {r['wall_median_ms']:.3f} ms")
    if not passed or not result['coverage_count_meets_paper']:raise RuntimeError('Llama result differs; see summary.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['build','run','summarize','all'],default='all');a=p.parse_args()
    if a.stage in ('build','all'):build()
    if a.stage in ('run','all'):run()
    if a.stage in ('run','summarize','all'):summarize()
