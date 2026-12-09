#!/usr/bin/env python3
"""Run one paper evaluation, recording commands and provenance in a fresh directory."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent / 'scripts/artifact'), str(Path(__file__).resolve().parent / 'scripts/correctness')]
import argparse
import uuid
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ARTIFACT, ROOT, environment, provenance, save, setting
import outcome

SUITES = ['polybench_cpu', 'polybench_gpu', 'llama', 'mfem', 'eqsat', 'eqsat_extra',
          'graph_sizes', 'ginsbach', 'kernelfarer', 'aten_table5', 'aten_figure5',
          'aten', 'pva', 'compilation_cost']

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', choices=SUITES)
    p.add_argument('--stage', choices=['plan', 'match', 'build', 'run', 'report', 'summarize', 'plot', 'all'], default='all')
    p.add_argument('--output', type=Path)
    p.add_argument('--cases', nargs='+', help='Explicit subset; omit for the full paper cohort')
    p.add_argument('--gpu-target', choices=['x86_64', 'jetson'], help='GPU execution platform (default: x86_64)')
    p.add_argument('--gpu-arch', help='CUDA architecture, e.g. sm_80 or sm_87')
    p.add_argument('--cohort', choices=['paper', 'all'], help='ATen selection')
    p.add_argument('--resume', action='store_true',
                   help='ATen match: continue an interrupted output with the same command, '
                        'keeping finished cases and redoing unfinished ones')
    a, extra = p.parse_known_args(argv)
    experiment = a.suite
    if experiment in ('aten_table5', 'aten_figure5'):
        cohort = 'all' if experiment == 'aten_table5' else 'paper'
        if a.cohort is not None and a.cohort != cohort:
            p.error(experiment+' fixes the ATen cohort to '+cohort)
        a.cohort = cohort
        # Keep the existing result format and execution-bundle suite name.
        a.suite = 'aten'
        if experiment == 'aten_table5':
            if a.stage not in ('plan', 'match', 'report', 'summarize', 'all'):
                p.error('Table 5 supports matching and coverage reports, not GPU execution or plotting')
            if a.stage == 'all':
                a.stage = 'match'
    if a.cohort:
        if a.suite != 'aten':
            p.error('--cohort applies to ATen only')
        extra += ['--cohort', a.cohort]
    matching_only = a.suite == 'aten' and (a.stage == 'match' or a.cohort == 'all')
    if a.gpu_target:
        os.environ['LL_GPU_TARGET'] = a.gpu_target
    elif a.suite == 'pva':
        os.environ['LL_GPU_TARGET'] = 'jetson'
    if a.gpu_arch:
        os.environ['LL_GPU_ARCH'] = a.gpu_arch
    if a.stage in ('match', 'report', 'plot') and not (
            a.suite == 'aten' or (a.suite == 'mfem' and a.stage != 'plot')):
        p.error('match/report stages require ATen or MFEM; plot requires ATen')
    if a.resume and not (a.suite == 'aten' and a.stage in ('match', 'all') and a.output):
        p.error('--resume continues an interrupted ATen match stage; give --stage match and its --output')
    if a.stage in ('run', 'report', 'summarize', 'plot') and a.output is None:
        p.error('--output is required when resuming a built experiment')
    stamp = uuid.uuid4().hex[:12]
    out = (a.output or ROOT/'results/runs'/f'{experiment}-{stamp}').resolve()
    directories = {'polybench_cpu': 'polybench/cpu', 'polybench_gpu': 'polybench/gpu', 'llama': 'llama', 'mfem': 'mfem', 'eqsat': 'eqsat', 'graph_sizes': 'graph_sizes', 'ginsbach': 'ginsbach', 'kernelfarer': 'kernelfarer', 'aten': 'aten'}
    directories.update(pva='pva',compilation_cost='compilation_cost')
    directories['eqsat_extra']='eqsat'
    script = ROOT/directories[a.suite]/'reproduce.py'
    if a.suite == 'eqsat_extra':script=ROOT/'eqsat/execute.py'
    stage = ('match' if experiment == 'aten_table5' else 'all') if a.stage == 'plan' else a.stage
    cmd = [sys.executable, str(script), '--stage', stage]
    if a.suite == 'aten':
        cmd += ['--output', str(out)]
        if a.resume:
            cmd += ['--resume']
    if a.suite == 'polybench_cpu':
        if stage == 'summarize':
            p.error('PolyBench CPU writes RESULTS.csv during --stage run')
        cmd += ['--output', str(out),
                '--cpu', str(setting('cpu', 0))]
        if setting('openblas_root'):
            cmd += ['--openblas-root', str(setting('openblas_root'))]
        if a.cases:
            cmd += ['--kernels', ','.join(a.cases)]
    elif a.cases:
        cmd += ['--cases', *a.cases]
    cmd += extra
    if a.stage == 'plan':
        print(' '.join(cmd))
        print('Output:', out)
        return 0
    fresh = stage in ('all', 'match') or (stage == 'build' and a.suite != 'aten')
    if fresh and not a.resume and out.exists() and any(out.iterdir()):
        p.error('Use a fresh output for match/all, or add --resume to continue an interrupted '
                'ATen match; resume other stages with build/run/report/plot')
    out.mkdir(parents=True, exist_ok=True)
    import gpu_target
    gpu_suites = ('polybench_gpu', 'llama', 'mfem', 'aten', 'eqsat_extra')
    target_record = out/'gpu-target.json'
    if a.suite in gpu_suites:
        import json
        if target_record.exists():
            recorded = json.loads(target_record.read_text())
            if a.gpu_target and a.gpu_target != recorded['target']:
                p.error('The selected GPU target differs from the existing build')
            if a.gpu_arch and a.gpu_arch != recorded['architecture']:
                p.error('The selected CUDA architecture differs from the existing build')
            os.environ['LL_GPU_TARGET'] = recorded['target']
            os.environ['LL_GPU_ARCH'] = recorded['architecture']
        elif stage not in ('run', 'report', 'summarize', 'plot'):
            save(target_record, dict(target=gpu_target.name(), architecture=gpu_target.architecture()))
        if stage in ('run', 'all') and not matching_only:
            gpu_target.require_execution()
    env = environment(LL_ARTIFACT_OUTPUT=out, LL_ARTIFACT_SUITE=a.suite)
    env.setdefault('NETLIB_REF', str(Path(env['POLYGEIST_DEPENDENCY_ROOT']) / 'lapack'))
    os.environ.update(env)
    if a.suite in gpu_suites and stage in ('build', 'all') and not matching_only:
        gpu_target.validate_toolkit()
    if a.resume and (out/'provenance.json').exists():
        # Keep the original records; describe this continuation separately.
        record = out/('resume-'+stamp)
        provenance(record)
        save(record/('command-'+stage+'.json'), cmd)
    else:
        provenance(out if stage in ('match', 'all') or (stage == 'build' and not (out/'provenance.json').exists())
                   else out/('stage-'+stage))
        save(out/('command-'+stage+'.json'), cmd)
    # Keep timing campaigns serial. The drivers may parallelize compilation only.
    started = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    checked = a.suite if a.suite != 'aten' else experiment if experiment != 'aten' else (
        'aten_table5' if a.cohort == 'all' else 'aten_figure5')
    return check_outcome(checked, out, stage, rc, started)


# Drivers that exit with 1 after saving results in which a case failed or a
# count differs from the paper. Other non-zero codes are crashes.
FINAL_RESULTS = {'polybench_cpu': 'state.json', 'eqsat_extra': 'summary.json', 'pva': 'summary.json',
                 'llama': 'summary.json', 'ginsbach': 'summary.json', 'graph_sizes': 'summary.json'}


def check_outcome(suite, out, stage, rc, started):
    """Print the case count after a result-producing stage.

    Returns outcome.FAILED_CASES when the driver finished but a case failed.
    A driver crash keeps its own exit code."""
    if not outcome.checks_stage(suite, stage):
        return rc
    if rc:
        result = out/FINAL_RESULTS.get(suite, '')
        if not (rc == 1 and suite in FINAL_RESULTS and result.is_file() and
                result.stat().st_mtime >= started):
            return rc
        if suite == 'polybench_cpu' and (outcome.load(result) or {}).get('state') != 'finished':
            return rc
    try:
        code = outcome.summarize(suite, out, stage)
    except Exception as error:  # Unreadable results: report, keep the driver code.
        print(f'{suite}: could not count failed cases ({error!r}); inspect {out}', flush=True)
        return rc or outcome.FAILED_CASES
    return code or rc

if __name__ == '__main__':
    sys.exit(main())
