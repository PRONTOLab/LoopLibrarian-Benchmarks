#!/usr/bin/env python3
"""Report only fresh current-v3 evidence and the exact paper baselines."""
import csv,json,statistics
from pathlib import Path
from common import OUT as D
rows=json.loads((D/'audit.json').read_text());summary=[]
def stat(timing,key='mean_ms'):
 # The paper reports the arithmetic mean of the five timed samples; minimum and
 # median are kept for reference. Older saved runs lack mean_ms, so recompute it.
 if key in timing:return timing[key]
 xs=timing.get('samples_ms')
 return (statistics.fmean(xs) if key=='mean_ms' else None) if xs else None
lines=['Current-v3 PolyBench GPU Figure4 verification — run-eojmdionnj','',
'FP64 LARGE; canonical C initialization and complete output arrays.',
'Five warmups, five samples, arithmetic mean of the CUDA-event compute device intervals (minimum and median retained in results.csv).',
'Allocation and initial/final transfers are excluded from device compute; asynchronous submission wall time, transfers and synchronized end-to-end host time are retained separately.',
'Fresh source-imported v3 specifications, shared Linalg/region matching, typed ABI lowering, and generic GPU residual-loop lowering.',
'Explicit ABI harnesses; isolated-kernel reproduction, not untouched whole-program compilation.','',
'Times are means in ms; "paper ms" is the raised mean the paper plots.','',
'kernel       paper ms     raised ms    native ms    speedup   paper speedup  status']
for row in rows:
 name=row['kernel'];base=row.get('paper_comparison_baseline','native');v=row.get('variants',{});r=v.get('raised',{});b=v.get(base,{})
 run=r.get('run',{});brun=b.get('run',{});ms=stat(run.get('compute_device_ms',{}));native=stat(brun.get('compute_device_ms',{}))
 valid=r.get('accepted',False) and b.get('accepted',False) and row.get('vendor_valid',False)
 proof_path=D/name/'export/match.json';proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
 x=dict(kernel=name,correctness_passed=r.get('correctness',{}).get('passed',False),validated=valid,
        baseline=base,raised_device_mean_ms=ms,baseline_device_mean_ms=native,paper_raised_ms=r.get('paper_ms'),
        paper_baseline_ms=b.get('paper_ms'),
        raised_device_min_ms=stat(run.get('compute_device_ms',{}),'min_ms'),
        raised_device_median_ms=stat(run.get('compute_device_ms',{}),'median_ms'),
        baseline_device_min_ms=stat(brun.get('compute_device_ms',{}),'min_ms'),
        baseline_device_median_ms=stat(brun.get('compute_device_ms',{}),'median_ms'),
        device_speedup=row.get('device_speedup'),paper_device_speedup=row.get('paper_speedup'),
        raised_submission_wall_ms=stat(run.get('compute_wall_ms',{})),
        raised_memory_device_ms=stat(run.get('memory_device_ms',{})),
        raised_end_to_end_ms=stat(run.get('e2e_host_ms',{})),
        specifications=','.join(proof.get('emitted',[])))
 summary.append(x)
 if None in (ms,native,x['device_speedup'],x['paper_device_speedup'],x['paper_raised_ms']):
  lines.append(f'{name:12} INCOMPLETE — see audit.json');continue
 lines.append(f"{name:12} {x['paper_raised_ms']:10.4f} {ms:12.4f} {native:12.4f} {x['device_speedup']:8.3f}x {x['paper_device_speedup']:8.3f}x  {'PASS' if valid else 'FAIL'}")
lines += ['','Correctness: every canonical output element must satisfy abs(actual-reference)<=1e-8+1e-8*abs(reference). Missing/wrong-size/nonfinite output arrays are rejected.',
'Vendor execution is checked in a separate run of the exact timed binary. Its timing is not used for the headline comparison. Runtime traces must show zero staged host/device bytes.',
'Correlation/covariance baselines are the paper’s locally authored CUDA adaptations; other computational CUDA bodies come from pinned PolyBenchGPU 5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c.',
'No historical lowered kernels or executable timings are used for current-v3 results.',
'Board clocks/power/load/temperatures and raw samples are retained per run. Fan remains automatic; fixed-fan publication protocol is therefore not fully satisfied.',
'Generic integration: CUDA ABI declarations carry polygeist.gpu_runtime; GPU residency/timing consume that promise. This does not authorize graph capture.',
'Shared implementation checks: six GPU compiler regression files plus the shared Python pipeline/ABI/import suite; exact final counts are in retained logs.',
'Artifact run: see provenance.json for source revision.']
(D/'report.txt').write_text('\n'.join(lines)+'\n')
(D/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
if summary:
 with (D/'results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print('Validated',sum(x['validated'] for x in summary),'of',len(summary))
