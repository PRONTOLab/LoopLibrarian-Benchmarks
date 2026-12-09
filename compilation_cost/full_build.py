"""Table 8: end-to-end compilation time from C source to a linked AArch64 executable.

Protocol (paper Table 8):
  * One-time preparation first (docker/prepare_matching.py): ABI tables for the
    numeric models unset/strict/relaxed, region catalogs, the Linalg library
    with every view normalization the inputs use, and the runtime objects for
    --target=jetson with and without cuTensorNet. Timed and reported separately.
  * Every input is then built N times (default 3), one build at a time,
    repetition-major, with `polygeist_build.sh --target=jetson` and a minimal
    link harness: C -> raise -> verified EqSat matching (EQSAT_ABLATION=full,
    10 s proof deadline) -> ABI lowering -> LLVM -> objects -> linked AArch64
    executable. A build succeeds when it exits 0 and yields an AArch64 ELF.
  * Builds read the prepared parts; every per-user cache (ABI, library,
    region, runtime) starts empty per build and ccache is disabled, so the
    runtime shim, wrapper, kernel and link are rebuilt and no application
    result is reused.
  * MFEM uses the artifact's MFEM settings (mfem/reproduce.py): dependencies
    kept, max-parallel-dims=2, max-operand-rank=2, cuBLAS GEMM/GEMV disabled
    (contractions to cuTensorNet), -DMFEM_BENCH_NE=1024 (2 for the ex9p PCG
    application). PolyBench, Llama and MFEM link the cuTensorNet runtime; ATen
    does not.
  * Per suite: built/total, and mean/median/min/max over the per-input medians
    of inputs whose N builds all succeeded. Failed inputs stay listed.
"""
import collections
import csv
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts/artifact'), str(ROOT/'scripts/correctness'), str(ROOT/'docker')]
from common import COMPILER, CONFIG, environment, input_path, provenance, save, setting, sha  # noqa: E402
from prepare_matching import case_environment  # noqa: E402

BOUNDARY = 'source_to_linked_aarch64_executable'
SUITES = ('polybench', 'llama', 'aten', 'mfem')
TIMER = Path(__file__).with_name('python_timer.sh')
PREPARE = ROOT/'docker/prepare_matching.py'
AARCH64 = 183
STAGE_LABELS = {'1': 'frontend', '2': 'raise', '3': 'match_and_verify', '4-5': 'abi_lowering',
                '6': 'llvm_codegen', '7': 'abi_bridge', '8': 'object_and_runtime_compile', '9': 'link'}
# Paper Table 8 (CGO '27), per-input medians of three builds, in seconds.
PAPER = dict(preparation_seconds=564,
             polybench=dict(built=30, total=30, mean=27.501, median=19.607, min=7.994, max=139.997),
             llama=dict(built=23, total=23, mean=25.582, median=17.073, min=11.036, max=170.666),
             aten=dict(built=115, total=115, mean=17.111, median=16.251, min=12.609, max=35.550),
             mfem=dict(built=30, total=31, mean=43.536, median=32.555, min=9.840, max=110.884))
# Paths inside the container used by compilation_cost/docker_run.sh.
DEFAULT_CUDNN = ('/sdk/cudnn/include', '/sdk/cudnn/lib')
DEFAULT_CUTENSORNET = '/sdk/cuquantum'


class SetupError(RuntimeError):
    pass


def elf_machine(path):
    try:
        with open(path, 'rb') as stream:
            header = stream.read(20)
    except OSError:
        return None
    return int.from_bytes(header[18:20], 'little') if header[:4] == b'\x7fELF' else None


def library(directory, name):
    for sub in ('lib', 'lib64', ''):
        path = Path(directory)/sub/name if sub else Path(directory)/name
        if path.exists():
            return path
    return Path(directory)/name


def sdk_settings(cases):
    """Locate the AArch64 cross-compilation SDKs; raise SetupError naming what to set."""
    jetson_config = CONFIG.get('gpu_target') == 'jetson'
    config_env = CONFIG.get('environment', {})
    nvcc = Path(str(setting('nvcc', '/usr/local/cuda/bin/nvcc')))
    nvcc_target = nvcc.resolve().parents[1]/'targets/sbsa-linux' if nvcc.exists() else None
    cuda = setting('jetson_cuda_target') or (setting('cuda_target') if jetson_config else None) or nvcc_target
    cudnn_include = setting('jetson_cudnn_include') or \
        (config_env.get('POLYGEIST_CUDNN_INCLUDE') if jetson_config else None) or DEFAULT_CUDNN[0]
    cudnn_lib = setting('jetson_cudnn_lib') or \
        (config_env.get('POLYGEIST_CUDNN_LIBDIR') if jetson_config else None) or DEFAULT_CUDNN[1]
    needs_cutensornet = any(c['suite'] != 'aten' for c in cases)
    cutensornet = setting('jetson_cutensornet_root') or \
        (setting('cutensornet_root') if jetson_config else None) or DEFAULT_CUTENSORNET
    cc = os.environ.get('AARCH64_CC', 'aarch64-linux-gnu-gcc')
    errors = []
    if not shutil.which(cc):
        errors.append(f'AArch64 cross compiler {cc} not found on PATH (set AARCH64_CC).')
    if not nvcc.is_file():
        errors.append(f'nvcc {nvcc} not found (config key "nvcc" or LL_NVCC).')
    elif not (nvcc_target/'include/cuda_runtime.h').is_file():
        errors.append(f'{nvcc} compiles runtime objects with -target-dir sbsa-linux and needs the CUDA 12.6 '
                      f'SBSA target at {nvcc_target} (compilation_cost/docker_run.sh mounts '
                      'LL_DOCKER_SBSA_CUDA_TARGET there), or set "nvcc" to an SDK containing targets/sbsa-linux.')
    if not cuda or not (Path(cuda)/'include/cuda_runtime.h').is_file() or \
            elf_machine(library(cuda, 'libcudart.so')) != AARCH64:
        errors.append(f'AArch64 (SBSA) CUDA target not found at {cuda}: needs include/cuda_runtime.h and an '
                      'AArch64 lib/libcudart.so (config key "jetson_cuda_target" or LL_JETSON_CUDA_TARGET).')
    if not (Path(cudnn_include)/'cudnn.h').is_file() or elf_machine(library(cudnn_lib, 'libcudnn.so')) != AARCH64:
        errors.append(f'AArch64 cuDNN not found: needs {cudnn_include}/cudnn.h and an AArch64 '
                      f'{cudnn_lib}/libcudnn.so (config keys "jetson_cudnn_include"/"jetson_cudnn_lib" or '
                      'LL_JETSON_CUDNN_INCLUDE/LL_JETSON_CUDNN_LIB; docker_run.sh: LL_DOCKER_CUDNN_INCLUDE/'
                      'LL_DOCKER_CUDNN_LIB).')
    if needs_cutensornet and (not (Path(cutensornet)/'include/cutensornet.h').is_file() or
                              elf_machine(library(cutensornet, 'libcutensornet.so')) != AARCH64 or
                              elf_machine(library(cutensornet, 'libcutensor.so')) != AARCH64):
        errors.append(f'AArch64 cuTensorNet (PolyBench, Llama and MFEM builds link it) not found at '
                      f'{cutensornet}: needs include/cutensornet.h and AArch64 lib/libcutensornet.so, '
                      'libcutensor.so (config key "jetson_cutensornet_root" or LL_JETSON_CUTENSORNET_ROOT; '
                      'docker_run.sh: LL_DOCKER_CUTENSORNET_ROOT).')
    if errors:
        raise SetupError('Table 8 builds cross-compile for AArch64; missing SDKs:\n  - ' + '\n  - '.join(errors))
    return dict(nvcc=str(nvcc), cuda_target=str(cuda), cudnn_include=str(cudnn_include),
                cudnn_lib=str(cudnn_lib), cutensornet_root=str(cutensornet) if needs_cutensornet else None,
                aarch64_cc=shutil.which(cc), gpu_arch=os.environ.get('LL_GPU_ARCH') or 'sm_87')


def base_environment(sdk):
    """Environment shared by preparation and builds: the Jetson target with the located SDKs."""
    os.environ['LL_GPU_TARGET'] = 'jetson'
    os.environ['LL_GPU_ARCH'] = sdk['gpu_arch']
    env = environment(POLYGEIST_GPU_TARGET='jetson', POLYGEIST_GPU_ARCH=sdk['gpu_arch'],
                      CUDA=sdk['cuda_target'], POLYGEIST_CUDA_CROSS_ROOT=sdk['cuda_target'],
                      POLYGEIST_NVCC=sdk['nvcc'], POLYGEIST_REAL_NVCC=sdk['nvcc'],
                      POLYGEIST_CUDNN_INCLUDE=sdk['cudnn_include'], POLYGEIST_CUDNN_LIBDIR=sdk['cudnn_lib'],
                      POLYGEIST_ABI_BACKEND='cuda', EQSAT_ABLATION='full', CCACHE_DISABLE='1')
    # Host (x86) execution settings of the image configuration do not apply to
    # AArch64 builds: its cuTENSOR would be linked into ATen runtimes, and its
    # library path only serves x86 GPU runs.
    env.pop('POLYGEIST_CUTENSOR_ROOT', None)
    env.pop('LD_LIBRARY_PATH', None)
    if os.environ.get('LD_LIBRARY_PATH'):
        env['LD_LIBRARY_PATH'] = os.environ['LD_LIBRARY_PATH']
    for name in ('POLYGEIST_CUTENSORNET_ROOT', 'POLYGEIST_MATCH_PROOF', 'POLYGEIST_SEMANTIC_MLIR',
                 'POLYGEIST_MATCHER_COLLECT_SIZES', 'POLYGEIST_SATURATION_TIMEOUT'):
        env.pop(name, None)
    return env


def prepared_complete(directory):
    report = Path(directory)/'prepare.json'
    if not report.is_file():
        return None
    try:
        records = json.loads(report.read_text())
    except ValueError:
        return None
    return records if any(r.get('kind') == 'preparation_total' for r in records) else None


def prepare(args, env):
    """Run the one-time preparation into OUTPUT/prepare unless it already finished."""
    directory = args.output/'prepare'
    if prepared_complete(directory):
        return directory
    if directory.exists():
        shutil.rmtree(directory)   # interrupted preparation: start again
    directory.mkdir(parents=True)
    command = [sys.executable, str(PREPARE), '--output', str(directory), '--backends', 'cuda',
               '--runtime-target', 'jetson', '--skip-validation',
               '--manifest', str(args.output/'inputs.json')]
    if args.sdk['cutensornet_root']:
        command += ['--cutensornet-root', args.sdk['cutensornet_root']]
    save(directory/'request.json', dict(command=command, uptime_before=uptime(), load_before=os.getloadavg()))
    print('Preparing (one time, reported separately) ...', flush=True)
    started = time.monotonic()
    with (directory/'prepare.log').open('w') as log:
        rc = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    save(directory/'wall.json', dict(wall_seconds=time.monotonic() - started, returncode=rc,
                                     uptime_after=uptime(), load_after=os.getloadavg()))
    if rc or not prepared_complete(directory):
        raise SetupError(f'Preparation failed ({rc}); see {directory/"prepare.log"}')
    print(f'Prepared in {time.monotonic() - started:.1f} s', flush=True)
    return directory


def uptime():
    return subprocess.check_output(['uptime'], text=True).strip()


def python_stage(joined):
    if 'recipe.py' in joined and '--stage raise' in joined: return 'raise_py'
    if 'recipe.py' in joined and '--stage debufferize' in joined: return 'debufferize_py'
    if 'recipe.py' in joined: return 'recipe_other_py'
    if 'spec_match.py' in joined and '--verify-report' in joined: return 'verify_py'
    if 'spec_match.py' in joined: return 'match_py'
    if 'lower_v2.py' in joined: return 'abi_lower_py'
    if 'gen_wrapper.py' in joined: return 'wrapper_py'
    return 'other_py'


FAILURE = re.compile(r'(^|\W)(error|ERROR|Error|undefined reference|Traceback|Exception)\b')


def failure_cause(dest):
    """Last error-looking line of the build log or the work directory's logs."""
    candidates = []
    for path in [dest/'build.log', *sorted((dest/'work').glob('*.log')), *sorted((dest/'work').glob('*.err'))]:
        try:
            lines = path.read_text(errors='replace').splitlines()
        except OSError:
            continue
        hits = [l.strip() for l in lines if FAILURE.search(l) and 'warning' not in l
                and 'Traceback' not in l and not l.strip().startswith('File ')]
        if hits:
            candidates.append(hits[-1])
    for line in candidates:
        if 'ld returned' not in line and 'collect2' not in line:
            return line[:300]
    if candidates:
        return candidates[0][:300]
    lines = (dest/'build.log').read_text(errors='replace').splitlines() if (dest/'build.log').exists() else []
    return (lines[-1].strip() if lines else '')[:300]


def build(case, repetition, args):
    if any((p.stat().st_size, p.stat().st_mtime_ns) != state for p, state in args.compiler_state.items()):
        raise RuntimeError('Compiler inputs changed during measurement; start a fresh campaign')
    dest = args.output/case['suite']/case['kernel']/('build-'+str(repetition))
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    if dest.exists():
        shutil.rmtree(dest)   # interrupted build: discard and rebuild
    dest.mkdir(parents=True)
    source = input_path(case['source'], ROOT); function = case['function']; original = source
    if case['suite'] == 'aten':
        from aten_paper_shapes import load_shapes, materialize
        source = dest/original.name
        materialize(original, source, load_shapes(ROOT/'aten/paper_shapes.json')[case['kernel']])
    harness = dest/'link_harness.c'
    harness.write_text('extern void '+function+'(void);\nstatic void (*volatile keep)(void)=' +
                       function+';\nint main(void){return keep==0;}\n')
    executable = dest/'program'; timefile = dest/'time.txt'; work = dest/'work'; cache = dest/'cache'
    cmdline = [str(COMPILER/'scripts/correctness/polygeist_build.sh'), '--target=jetson',
               '--function='+function, '--harness='+str(harness), '-o', str(executable), str(source)]
    cmdline += [flag.replace('{root}', str(ROOT)) for flag in case['cflags']]
    if case['suite'] == 'mfem':
        cmdline.append('-DMFEM_BENCH_NE='+('2' if function == 'mfem_app_ex9p_mass_convection_2d' else '1024'))
    if case.get('match_options', {}).get('matching_stage') == 'linalg':
        cmdline.append('--no-debuf')
    command = ['/usr/bin/timeout', '--kill-after=10', str(args.timeout), '/usr/bin/time', '-f',
               'wall_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S\npeak_rss_kib=%M',
               '-o', str(timefile), *cmdline]
    prepared = args.prepared
    env = dict(args.base_env)
    env.update(PYTHON=str(TIMER), LL_TIMED_PYTHON=sys.executable, LL_TIMED_PYTHON_LOG=str(dest/'python-calls.tsv'),
               POLYGEIST_BUILD_WORK_DIR=str(work), POLYGEIST_KEEP_WORK='1',
               POLYGEIST_SATURATION_TIMEOUT='10', POLYGEIST_MATCHER_TELEMETRY_JSONL=str(dest/'matcher.jsonl'),
               POLYGEIST_RUNTIME_NO_CACHE='0', POLYGEIST_RUNTIME_CACHE_LOG=str(dest/'runtime-events.jsonl'),
               HOME=str(cache/'home'), XDG_CACHE_HOME=str(cache), POLYGEIST_ABI_CACHE_DIR=str(cache/'abi'),
               POLYGEIST_LIBRARY_CACHE_DIR=str(cache/'library'), REGION_MATCH_CACHE_DIR=str(cache/'region'),
               POLYGEIST_RUNTIME_CACHE_DIR=str(cache/'runtime'),
               POLYGEIST_ABI_CACHE_LOG=str(dest/'abi-events.jsonl'),
               POLYGEIST_LIBRARY_CACHE_LOG=str(dest/'library-events.jsonl'),
               POLYGEIST_ABI_PREPARED_DIR=str(prepared/'prepared-abi'),
               POLYGEIST_LIBRARY_PREPARED_DIR=str(prepared/'prepared-library'),
               REGION_MATCH_PREPARED_DIR=str(prepared/'prepared-region'),
               POLYGEIST_RUNTIME_PREPARED_DIR=str(prepared/'prepared-runtime'))
    for key, value in case_environment(case).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    if case['suite'] != 'aten':
        env['POLYGEIST_CUTENSORNET_ROOT'] = args.sdk['cutensornet_root']
    (cache/'home').mkdir(parents=True)
    save(dest/'request.json', dict(case=case, repetition=repetition, command=command,
         source_sha256=sha(source), original_source_sha256=sha(original), harness_sha256=sha(harness),
         env={k: v for k, v in env.items() if k.startswith(('POLYGEIST_', 'REGION_', 'EQSAT', 'CCACHE', 'CUDA', 'XDG'))},
         load_before=os.getloadavg(), uptime_before=uptime()))
    events = []
    started = time.monotonic()
    with (dest/'build.log').open('w') as log:
        process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            log.write(line); log.flush()
            match = re.search(r'\[([\d-]+)/9\]', line)
            if match:
                events.append(dict(seconds=time.monotonic()-started, label=line.strip(), step=match[1]))
        process.stdout.close()
        rc = process.wait()
    elapsed = time.monotonic()-started
    for index, event in enumerate(events):
        event['duration_seconds'] = (events[index+1]['seconds'] if index+1 < len(events) else elapsed)-event['seconds']
    stages = {}
    for event in events:
        key = STAGE_LABELS.get(event['step'], 'step_'+event['step'])
        stages[key] = stages.get(key, 0)+event['duration_seconds']
    if events:
        stages['driver_setup'] = events[0]['seconds']
    python_calls = {}
    if (dest/'python-calls.tsv').exists():
        for row in (dest/'python-calls.tsv').read_text().splitlines():
            parts = row.split('\t', 3)
            if len(parts) == 4:
                key = python_stage(parts[3])
                python_calls[key] = python_calls.get(key, 0)+float(parts[1])-float(parts[0])
    timing = {}
    if timefile.exists():
        for line in timefile.read_text().splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                try: timing[key] = float(value)
                except ValueError: pass
    proof = json.loads((work/'match.json').read_text()) if (work/'match.json').exists() else {}
    machine = elf_machine(executable) if executable.is_file() else None
    status = ('ok' if rc == 0 and machine == AARCH64 else 'timeout' if rc in (124, 137)
              else 'error' if rc else 'not_aarch64')
    cache_events = {}
    for name in ('abi-events.jsonl', 'library-events.jsonl', 'matcher.jsonl', 'runtime-events.jsonl'):
        path = dest/name
        if path.exists():
            for line in path.read_text().splitlines():
                try: record = json.loads(line)
                except ValueError: continue
                if name == 'matcher.jsonl' and record.get('phase') != 'region_catalog_cache':
                    continue
                key = name.split('-')[0].split('.')[0]+':'+str(record.get('status'))
                cache_events[key] = cache_events.get(key, 0)+1
    row = dict(suite=case['suite'], kernel=case['kernel'], repetition=repetition, measurement_boundary=BOUNDARY,
               status=status, failure_cause=failure_cause(dest) if status != 'ok' else None, returncode=rc,
               wall_seconds=elapsed, process_timing=timing, stages=stages, python_calls=python_calls,
               stage_events=events, cache_events=cache_events, executable_elf_machine=machine,
               executable_sha256=sha(executable) if executable.is_file() else None,
               emitted=proof.get('emitted', []), matching_ms=proof.get('elapsed_ms'),
               load_after=os.getloadavg(), uptime_after=uptime())
    save(dest/'result.json', row)
    shutil.rmtree(cache, ignore_errors=True)   # per-build empty caches; nothing reused
    print(case['suite'], case['kernel'], repetition, status, round(elapsed, 2),
          json.dumps({k: round(v, 2) for k, v in stages.items()}), row['failure_cause'] or '', flush=True)
    return row


def parts(row):
    """Stage split of one build (seconds): matching, verification, ABI, objects/runtime, rest."""
    py, stages = row.get('python_calls', {}), row.get('stages', {})
    match, verify = py.get('match_py', 0), py.get('verify_py', 0)
    abi, objects = stages.get('abi_lowering', 0), stages.get('object_and_runtime_compile', 0)
    return dict(wall=row['wall_seconds'], match=match, verify=verify, abi=abi, objects_runtime=objects,
                rest=row['wall_seconds']-match-verify-abi-objects)


def summarize(output, cases, repetitions):
    output = Path(output)
    rows, per_input = [], []
    for case in cases:
        results = []
        for n in range(1, repetitions+1):
            path = output/case['suite']/case['kernel']/('build-'+str(n))/'result.json'
            if path.exists():
                results.append(json.loads(path.read_text()))
        if any(r.get('measurement_boundary') != BOUNDARY for r in results):
            raise ValueError('Cannot combine different compilation measurement boundaries')
        for r in results:
            rows.append(dict(suite=case['suite'], kernel=case['kernel'], repetition=r['repetition'],
                             status=r['status'], returncode=r['returncode'], wall_seconds=round(r['wall_seconds'], 3),
                             failure_cause=r.get('failure_cause') or '', load_after=r['load_after'][0],
                             cache_events=json.dumps(r.get('cache_events', {}), sort_keys=True),
                             **{k: round(v, 3) for k, v in parts(r).items() if k != 'wall'}))
        good = [r for r in results if r['status'] == 'ok']
        built = len(good) == repetitions
        median = {k: statistics.median(parts(r)[k] for r in good) for k in parts(good[0])} if built else None
        failed = [r for r in results if r['status'] != 'ok']
        per_input.append(dict(suite=case['suite'], kernel=case['kernel'], attempted=len(results),
                              successful=len(good), requested=repetitions, built=built,
                              median_seconds=median['wall'] if built else None, median_stages=median,
                              builds_seconds=[round(r['wall_seconds'], 3) for r in results],
                              statuses=[r['status'] for r in results],
                              failure_cause=('timeout' if failed[0]['status'] == 'timeout'
                                             else failed[0].get('failure_cause')) if failed else None,
                              cache_misses=sorted({k for r in results for k in r.get('cache_events', {})
                                                   if 'miss' in k})))
    tables = []
    for suite in [s for s in SUITES if any(c['suite'] == s for c in cases)]:
        selected = [x for x in per_input if x['suite'] == suite]
        built = [x for x in selected if x['built']]
        values = [x['median_seconds'] for x in built]
        tables.append(dict(
            suite=suite, built=len(built), total=len(selected),
            attempted=sum(x['attempted'] > 0 for x in selected),
            mean=statistics.mean(values) if values else None, median=statistics.median(values) if values else None,
            min=min(values) if values else None, max=max(values) if values else None,
            not_built=[x['kernel'] for x in selected if not x['built']],
            stage_means={k: statistics.mean(x['median_stages'][k] for x in built)
                         for k in ('match', 'verify', 'abi', 'objects_runtime', 'rest')} if built else None))
    causes = collections.defaultdict(list)
    for x in per_input:
        if not x['built'] and x['attempted']:
            causes[(x['failure_cause'] or 'incomplete: '+','.join(x['statuses']))[:300]].append(
                x['suite']+'/'+x['kernel'])
    preparation = None
    measurement = json.loads((output/'measurement.json').read_text()) if (output/'measurement.json').exists() else {}
    prepared = Path(measurement.get('prepared_directory') or output/'prepare')
    records = prepared_complete(prepared)
    if records:
        wall = prepared/'wall.json'
        preparation = dict(directory=str(prepared), parts=records,
                           total_seconds=next(r['seconds'] for r in records if r['kind'] == 'preparation_total'),
                           wall_seconds=json.loads(wall.read_text())['wall_seconds'] if wall.exists() else None,
                           measured_in_this_output=prepared == output/'prepare')
    summary = dict(measurement_boundary=BOUNDARY,
                   scope='End-to-end compilation from C source to a linked AArch64 executable '
                         '(polygeist_build.sh --target=jetson, minimal link harness), built on this host.',
                   protocol=f'{repetitions} sequential builds per input after a one-time preparation '
                            '(reported separately); per-suite statistics over per-input medians of inputs '
                            'whose builds all succeeded; failed inputs are listed.',
                   preparation=preparation, tables=tables,
                   failures_by_cause=dict(sorted(causes.items(), key=lambda kv: -len(kv[1]))),
                   inputs=per_input, paper_table8=PAPER)
    save(output/'summary.json', summary)
    with (output/'compilation-table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['suite', 'built', 'total', 'mean', 'median', 'min', 'max',
                                                    'not_built'])
        writer.writeheader()
        for t in tables:
            writer.writerow({**{k: t[k] for k in ('suite', 'built', 'total')},
                             **{k: None if t[k] is None else round(t[k], 3) for k in ('mean', 'median', 'min', 'max')},
                             'not_built': ' '.join(t['not_built'])})
    with (output/'builds.csv').open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report(summary)
    return tables


def report(summary):
    fmt = lambda x: '   n/a' if x is None else f'{x:7.3f}'   # noqa: E731
    if summary['preparation']:
        print(f"One-time preparation: {summary['preparation']['total_seconds']:.1f} s "
              f"(paper: {PAPER['preparation_seconds']} s), excluded below", flush=True)
    print('suite      built     mean   median      min      max   | paper built/mean/median/min/max', flush=True)
    for t in summary['tables']:
        p = PAPER.get(t['suite'], {})
        print(f"{t['suite']:9} {t['built']:3}/{t['total']:<3} {fmt(t['mean'])}  {fmt(t['median'])}  "
              f"{fmt(t['min'])}  {fmt(t['max'])}   | {p.get('built')}/{p.get('total')} {p.get('mean')} "
              f"{p.get('median')} {p.get('min')} {p.get('max')}", flush=True)
    for cause, names in summary['failures_by_cause'].items():
        print(f'not built ({len(names)}): {cause}: {" ".join(names[:8])}', flush=True)


def compiler_inputs():
    files = [COMPILER/'build/bin/cgeist', COMPILER/'build/bin/polygeist-opt',
             COMPILER/'generic_solver/kernel_library_v3.mlir', COMPILER/'generic_solver/lib_v3/import_manifest.json']
    files += sorted(p for folder in ['scripts/correctness', 'runtime'] for p in (COMPILER/folder).rglob('*')
                    if p.is_file() and p.suffix in ['.py', '.sh', '.c', '.cu', '.h', '.inc']
                    and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts)
    return files


def run(args, parser, cases, manifest):
    """Measure (or resume) the full-build experiment and write its summary."""
    try:
        args.sdk = sdk_settings(cases)
    except SetupError as error:
        parser.error(str(error))
    args.base_env = base_environment(args.sdk)
    os.environ.update(args.base_env)
    sys.path.insert(0, str(COMPILER/'scripts/correctness/lib_v2'))
    import spec_provenance
    errors, common_error = spec_provenance.validate(COMPILER/'generic_solver/lib_v3/import_manifest.json')
    stale = {k: v for k, v in errors.items() if not v.startswith('reference import has no ')}
    if common_error or stale:
        parser.error('Invalid specification imports; prepare dependencies and rebuild the catalog: ' +
                     str(common_error or list(stale.items())[:3]))
    if args.prepared and not prepared_complete(args.prepared):
        parser.error(f'--prepared {args.prepared} has no completed prepare.json')
    files = compiler_inputs()
    args.compiler_state = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    config = dict(cases=cases, repetitions=args.repetitions, timeout=args.timeout, measurement_boundary=BOUNDARY,
                  compiler=str(COMPILER), manifest_sha256=sha(manifest),
                  compiler_input_hashes={str(p.relative_to(COMPILER)): sha(p) for p in files},
                  driver_sha256=sha(Path(__file__)), preparation_sha256=sha(PREPARE),
                  source_hashes={c['source']: sha(input_path(c['source'], ROOT)) for c in cases},
                  paper_shapes_sha256=sha(ROOT/'aten/paper_shapes.json'), sdk=args.sdk,
                  prepared_directory=str(args.prepared) if args.prepared else None,
                  sequential=True, eqsat_ablation='full', saturation_timeout_seconds=10,
                  numeric_model='ATen per-input policy; relaxed for other suites',
                  caches='prepared installation caches read-only; per-user caches empty per build; ccache disabled')
    metadata = args.output/'measurement.json'
    if metadata.exists():
        if not args.resume or json.loads(metadata.read_text()) != config:
            parser.error('use fresh output or --resume with exactly the same experiment')
    else:
        save(metadata, config); provenance(args.output)
        (args.output/'measurement_driver.py').write_bytes(Path(__file__).read_bytes())
        (args.output/'inputs.json').write_bytes(manifest.read_bytes())
        (args.output/'aten-paper-shapes.json').write_bytes((ROOT/'aten/paper_shapes.json').read_bytes())
    if not (args.output/'inputs.json').exists():
        (args.output/'inputs.json').write_bytes(manifest.read_bytes())
    try:
        args.prepared = args.prepared or prepare(args, args.base_env)
    except SetupError as error:
        parser.error(str(error))
    started = time.monotonic(); done = 0; total = len(cases)*args.repetitions
    for repetition in range(1, args.repetitions+1):
        for case in cases:
            row = build(case, repetition, args); done += 1
            save(args.output/'progress.json', dict(completed=done, requested=total, last=case['suite']+'/'+case['kernel'],
                 repetition=repetition, status=row['status'], elapsed_this_session=time.monotonic()-started,
                 uptime=uptime()))
    return summarize(args.output, cases, args.repetitions)
