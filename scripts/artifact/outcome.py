#!/usr/bin/env python3
"""Count failed cases in a finished experiment output.

reproduce.py calls this after a suite driver finishes and exits with
FAILED_CASES when a case failed. A failed case is a crash or build error, a
failed correctness check, a timeout or error status, or a requested case with
no result. Results that differ from the paper's numbers are printed as
warnings and are not failures. Results that the paper reports as failures (for
example, IDL's replacements failing the output comparison) are not failures.

    python3 scripts/artifact/outcome.py SUITE OUTPUT_DIR [--stage STAGE]
"""
import argparse
import json
from pathlib import Path
import sys

FAILED_CASES = 3

# Driver stages, after reproduce.py's mapping, that write per-case results.
RESULT_STAGES = {
    'polybench_cpu': {'run', 'all'},
    'mfem': {'match', 'report', 'run', 'summarize', 'all'},
    'aten_table5': {'match', 'report', 'summarize', 'all'},
    'aten_figure5': {'match', 'run', 'report', 'summarize', 'plot', 'all'},
    # Equality saturation and graph capture run during build.
    'eqsat': {'build', 'run', 'summarize', 'all'},
    'graph_sizes': {'build', 'run', 'summarize', 'all'},
    'compilation_cost': {'build', 'run', 'summarize', 'all'},
}
DEFAULT_STAGES = {'run', 'summarize', 'all'}
SUITES = ['polybench_cpu', 'polybench_gpu', 'llama', 'mfem', 'aten_table5', 'aten_figure5',
          'eqsat', 'eqsat_extra', 'graph_sizes', 'ginsbach', 'kernelfarer', 'pva',
          'compilation_cost']
# Final statuses of aten_paper115_campaign.py. no_proven_match is a result.
ATEN_FAILED = {'error', 'timeout', 'frontend_or_raising_failure'}
ATEN_FINAL = ATEN_FAILED | {'recognized', 'no_proven_match'}
PAPER_FIGURE5_MATCHES = 113


class Outcome:
    def __init__(self):
        self.cases = []
        self.failed = []
        self.warnings = []
        self.absent = []

    def case(self, name, failure=None):
        self.cases.append(name)
        if failure:
            self.failed.append((name, failure))

    def missing(self, what):
        """A result file that should exist does not; its cases have no result."""
        self.absent.append(what)


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def aten_suite(suite, out):
    if suite != 'aten':
        return suite
    selection = load(out / 'selection.json') or {}
    return 'aten_table5' if selection.get('cohort') == 'all' else 'aten_figure5'


def checks_stage(suite, stage):
    return stage in RESULT_STAGES.get(suite, DEFAULT_STAGES)


def polybench_cpu(out, stage, o):
    manifest = load(out / 'manifest.json')
    rows = {r['kernel']: r for r in load(out / 'results.json') or []}
    if (load(out / 'state.json') or {}).get('state') != 'finished':
        o.warnings.append('state.json does not record a finished run')
    names = [k['kernel'] for k in manifest['kernels']] if manifest else list(rows)
    if not names:
        o.missing('results.json')
    for name in names:
        row = rows.get(name)
        status = row['correctness'] if row else 'no result'
        o.case(name, None if status == 'PASS' else status)


def polybench_gpu(out, stage, o):
    names = load(out / 'cases.json') or []
    rows = load(out / 'results.json')
    if rows is None:
        o.missing('results.json')
        rows = []
    rows = {r['kernel']: r for r in rows}
    for name in names or list(rows):
        row = rows.get(name)
        o.case(name, 'no result' if row is None else None if row['validated'] else
               'correctness failed' if not row['correctness_passed'] else 'not validated')


def llama(out, stage, o):
    coverage = load(out / 'coverage.json')
    if coverage is None:
        o.missing('coverage.json')
    for row in coverage or []:
        o.case(row['name'], 'error' if row.get('error') else None)
    runs = {r['name']: r for r in load(out / 'runs.json') or []}
    for name in ['llama_native', 'llama_resident', 'llama_ggml']:
        run = runs.get(name)
        samples = (run or {}).get('samples_ms', [])
        o.case(name, 'no result' if run is None else
               'exit code %s' % run['returncode'] if run['returncode'] else
               None if len(samples) == 5 and all(v > 0 for v in samples) else 'invalid timing samples')
    summary = load(out / 'summary.json')
    if summary is None:
        o.case('llama_resident_vs_llama_ggml', 'no result')
        return
    failures = summary['comparisons']['llama_resident_vs_llama_ggml'].get('strict_failures')
    o.case('llama_resident_vs_llama_ggml', None if summary['expert_comparison_passed']
           else '%s logits outside tolerance' % failures)
    if not summary.get('coverage_matches_paper'):
        o.warnings.append('%s of %s operations recognized; the paper reports %s of 19'
                          % (summary['recognized'], summary['operations'],
                             summary.get('paper_recognized', 14)))


def mfem(out, stage, o):
    if stage in ('match', 'report'):
        report = load(out / 'matching-summary.json')
        if report is None:
            o.missing('matching-summary.json')
            return
        # Unrecognized inputs, such as the two elasticity cases, are results.
        for row in report['results']:
            o.case(row['case'], 'error' if row.get('error') else None)
        if report['current_contraction_regions'] != report['paper_contraction_sites']:
            o.warnings.append('%s contraction regions emitted; the paper counts %s source sites'
                              % (report['current_contraction_regions'], report['paper_contraction_sites']))
        return
    summary = load(out / 'summary.json')
    results = {r['case']: r for r in (summary or {}).get('results', [])}
    if summary is None:
        o.missing('summary.json')
    names = sorted(p.parent.name for p in out.glob('*/build.json'))
    for name in names or sorted(results):
        result = results.get(name) or load(out / name / 'result.json')
        o.case(name, 'no result' if result is None else None if result['correctness'] else
               'exit code %s' % result['run_rc'] if result['run_rc'] else 'correctness failed')


def aten_matching(out, o):
    """Matching statuses of the selected ATen cases; no_proven_match is a result."""
    selection = load(out / 'selection.json')
    if selection is None:
        o.missing('selection.json')
        return {}
    results = {}
    for name in selection['cases']:
        result = load(out / 'matching' / name / 'result.json')
        status = (result or {}).get('status')
        results[name] = result
        o.case(name, 'no result' if result is None else
               'incomplete result' if status not in ATEN_FINAL else
               status if status in ATEN_FAILED else None)
    return results


def aten_table5(out, stage, o):
    aten_matching(out, o)


def aten_figure5(out, stage, o):
    if stage == 'match':
        aten_matching(out, o)
        return
    report = load(out / 'gpu/report.json')
    if report is None:
        o.missing('gpu/report.json')
        aten_matching(out, o)
        return
    for row in report['cases']:
        name = row['kernel']
        status = (load(out / 'matching' / name / 'result.json') or {}).get('status')
        build = row.get('build') or {}
        runtime = row.get('runtime') or {}
        if status in ATEN_FAILED or status not in ATEN_FINAL:
            failure = 'matching ' + (status or 'result missing')
        elif not (row['complete_match'] and row.get('native_adapter', True)):
            failure = None  # Incomplete matches are reported, not timed.
        elif not build:
            failure = 'not built'
        elif build.get('rc') != 0:
            failure = 'build failed'
        elif not runtime:
            failure = 'not run'
        elif not runtime.get('fully_validated'):
            failure = 'correctness failed'
        elif not runtime.get('timing', {}).get('passed'):
            failure = 'timing failed'
        else:
            failure = None
        o.case(name, failure)
    matches = report['summary']['complete_matches']
    if report['summary']['cases'] == 115 and matches != PAPER_FIGURE5_MATCHES:
        o.warnings.append('%s complete matches; the paper evaluates %s'
                          % (matches, PAPER_FIGURE5_MATCHES))


def eqsat(out, stage, o):
    summary = load(out / 'summary.json')
    rows = load(out / 'cases.json') or []
    if summary is None:
        o.missing('summary.json')
        results = {}
    else:
        results = {(r['name'], r['ablation']): r for r in summary['results']}
    keys = [(r['name'], arm) for r in rows for arm in ('full', 'none')] or list(results)
    # Unrecognized programs are results; errors (including raising failures) are not.
    for key in keys:
        result = results.get(key)
        o.case(key[0] + '/' + key[1], 'no result' if result is None else
               'error' if result.get('error') else None)
    if summary and not summary.get('submitted_counts_reproduced'):
        totals = summary['totals']
        paper = summary['published_counts']
        o.warnings.append('recognized %s (full) and %s (none) of %s, SpEQ linearized GEMM %s; '
                          'the paper reports %s and %s of %s, and %s'
                          % (totals['full']['recognized'], totals['none']['recognized'],
                             summary['selected_inputs'], totals['speq']['linearized_gemm_matches'],
                             paper['full'], paper['none'], paper['inputs'], paper['speq_linearized_gemm']))


def eqsat_extra(out, stage, o):
    names = load(out / 'cases.json') or []
    summary = load(out / 'summary.json')
    if summary is None:
        o.missing('summary.json')
    results = {r['case']: r for r in (summary or {}).get('results', [])}
    for name in names or list(results):
        row = results.get(name)
        o.case(name, 'no result' if row is None else None if row['passed'] else
               row.get('error') or 'correctness failed')


def graph_sizes(out, stage, o):
    result = load(out / 'll/gemm_ref_paired/result.json')
    summary = load(out / 'summary.json')
    o.case('gemm_ref_paired', 'no result' if result is None else 'error' if result.get('error')
           else 'no summary' if summary is None else None)
    if summary and not summary['matches_reported']:
        o.warnings.append('%s LoopLibrarian and %s SpEQ nodes; the paper reports 21 and 370'
                          % (summary['looplibrarian']['nodes'], summary['speq_nodes']))


def ginsbach(out, stage, o):
    sweep = load(out / 'sweep/summary.json')
    if sweep is None:
        o.missing('sweep/summary.json')
        return
    checks = {r['kernel']: r for r in load(out / 'correctness.json') or []}
    for row in sweep:
        name = row['kernel']
        failure = None
        if row['returncode'] != 0:
            failure = 'IDL exit code %s' % row['returncode']
        elif row['detection_count']:
            check = checks.get(name)
            # The paper reports that IDL's replacements fail the comparison:
            # compare_rc == 1 is the expected result.
            if check is None:
                failure = 'not run'
            elif check['compare_rc'] == 0:
                o.warnings.append(name + ': IDL output passed the comparison; the paper reports a failure')
            elif check['compare_rc'] != 1:
                failure = 'comparison exit code %s' % check['compare_rc']
        o.case(name, failure)
    detections = {r['kernel']: r['detection_count'] for r in sweep if r['detection_count']}
    if detections != dict(correlation=1, covariance=2, trmm=1):
        o.warnings.append('detections %s; the paper reports correlation 1, covariance 2, trmm 1'
                          % detections)


def kernelfarer(out, stage, o):
    builds = load(out / 'builds.json')
    timing = load(out / 'timing.json')
    if timing is None:
        o.missing('timing.json')
        timing = []
    names = [b['kernel'] for b in builds] if builds else list(dict.fromkeys(r['kernel'] for r in timing))
    for name in names:
        rows = {r['variant']: r for r in timing if r['kernel'] == name}
        bad = [v + (' exit code %s' % rows[v]['run_rc'] if rows[v]['run_rc'] else
                    ' comparison failed' if rows[v]['compare_rc'] else ' invalid samples')
               for v in rows if not rows[v]['valid']]
        absent = [v for v in ('native', 'kernelfarer', 'looplibrarian') if v not in rows]
        o.case(name, ', '.join(bad + [v + ' not run' for v in absent]) or None)


def pva(out, stage, o):
    summary = load(out / 'summary.json')
    if summary is None:
        o.missing('summary.json')
    results = {r['case']: r for r in (summary or {}).get('results', [])}
    names = sorted(p.parent.name for p in out.glob('*/build.json'))
    for name in names or sorted(results):
        result = results.get(name) or load(out / name / 'result.json')
        o.case(name, 'no result' if result is None else None if result['correctness'] else
               'exit code %s' % result['returncode'] if result['returncode'] else 'correctness failed')


def compilation_cost(out, stage, o):
    summary = load(out / 'summary.json')
    if summary is None:
        o.missing('summary.json')
        return
    many_modes = len({r['mode'] for r in summary['inputs']}) > 1
    for row in summary['inputs']:
        name = row['suite'] + '/' + row['kernel'] + ('/' + row['mode'] if many_modes else '')
        failures = sorted({f['status'] for f in row['failures']})
        o.case(name, None if row['status'] == 'complete' else
               '%s of %s repetitions' % (row['successful'], row['requested']) +
               (' (' + ', '.join(failures) + ')' if failures else ''))


def check(suite, out, stage='all'):
    out = Path(out)
    suite = aten_suite(suite, out)
    o = Outcome()
    globals()[suite](out, stage, o)
    return suite, o


def summarize(suite, out, stage='all', stream=sys.stdout, limit=10):
    """Print the case count line; return FAILED_CASES if a case failed, else 0."""
    suite, o = check(suite, out, stage)
    if o.absent and not o.cases:
        o.failed.append(('no results', 'missing ' + ', '.join(o.absent)))
    print('%s: %d cases, %d failed' % (suite, len(o.cases), len(o.failed)), file=stream)
    if o.failed:
        shown = ', '.join(name + ' (' + reason + ')' for name, reason in o.failed[:limit])
        more = len(o.failed) - limit
        print('  failed: ' + shown + (' and %d more' % more if more > 0 else ''), file=stream)
    if o.absent:
        print('  missing result files: ' + ', '.join(o.absent), file=stream)
    for warning in o.warnings:
        print('  warning (not a failure): ' + warning, file=stream)
    if o.failed:
        print('  Per-case results are in ' + str(out), file=stream)
    stream.flush()
    return FAILED_CASES if o.failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('suite', choices=SUITES + ['aten'])
    p.add_argument('output', type=Path)
    p.add_argument('--stage', default='all',
                   help='Driver stage that produced the output (default: all)')
    a = p.parse_args(argv)
    if not a.output.is_dir():
        p.error('no output directory: ' + str(a.output))
    suite = aten_suite(a.suite, a.output)
    if not checks_stage(suite, a.stage):
        print('%s: stage %s produces no case results to check' % (suite, a.stage))
        return 0
    return summarize(a.suite, a.output, a.stage)


if __name__ == '__main__':
    sys.exit(main())
