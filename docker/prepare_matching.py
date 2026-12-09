#!/usr/bin/env python3
"""Prepare, once per installation, everything a LoopLibrarian build reuses.

Each part is timed and recorded in OUTPUT/prepare.json:
  1. ABI tables (library calling rules) for the numeric models unset, strict
     and relaxed                                        -> OUTPUT/prepared-abi
  2. Region catalogs (validated equation systems and their candidate indexes)
     per backend and numeric model, plus every allowed-specification set the
     inputs of --manifest select (MFEM's disabled GEMM/GEMV, explicit
     specification filters)                             -> OUTPUT/prepared-region
  3. The Linalg specification library, unnormalized and with every view
     normalization the inputs of --manifest use         -> OUTPUT/prepared-library
  4. Optional (--runtime-target): the input-independent runtime objects of
     `polygeist_build.sh --target=T`, without and (with --cutensornet-root)
     with cuTensorNet                                   -> OUTPUT/prepared-runtime
Builds read them through POLYGEIST_ABI_PREPARED_DIR, REGION_MATCH_PREPARED_DIR,
POLYGEIST_LIBRARY_PREPARED_DIR and POLYGEIST_RUNTIME_PREPARED_DIR. Entries are
keyed by the content of their inputs; a changed input is a miss and is derived
again during the build, never a stale hit.

Runtime objects depend on the cross-compilation SDKs (CUDA target, cuDNN,
cuTensorNet, nvcc), which are not part of the image; the compilation-cost
experiment prepares them at run time with the same environment as its builds.
The calling environment must provide POLYGEIST_ROOT (set in the image).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ARTIFACT = Path(__file__).resolve().parents[1]
MANIFEST = ARTIFACT / 'compilation_cost/inputs.json'
POLICIES = (None, 'strict', 'relaxed')
# The artifact's MFEM settings (mfem/reproduce.py): contractions go to
# cuTensorNet, so the cuBLAS GEMM/GEMV specifications are disabled.
MFEM_DISABLED = 'cublasDgemm cublasDgemv'


def case_environment(case):
    """Matcher settings of one compilation_cost input; None means unset.

    The compilation-cost builds use exactly these values, and the preparation
    derives its region catalogs and library normalizations from them."""
    options = case.get('match_options', {})
    rank = options.get('ranks', [0])[0]
    env = dict(POLYGEIST_NUMERIC_MODEL=options.get('numeric_model', 'relaxed'),
               POLYGEIST_MATCH_MAX_OPERAND_RANK=str(rank),
               POLYGEIST_MATCH_FUSE_INITIALIZERS=str(int(rank > 0)),
               POLYGEIST_MATCH_REGION=str(int(options.get('region', True))),
               POLYGEIST_MATCH_REGION_BUDGET=str(options.get('region_budget', 60)),
               POLYGEIST_MATCH_SPLIT_REDUCTION_INPUTS=str(int(bool(options.get('split_reduction_inputs')))),
               POLYGEIST_MATCH_SPLIT_POINTWISE_INPUTS=str(int(bool(options.get('split_pointwise_inputs')))),
               POLYGEIST_MATCH_ONLY_KERNELS=' '.join(options.get('specifications') or []),
               POLYGEIST_MATCH_DISABLED_KERNELS=None, POLYGEIST_MATCH_MAX_PARALLEL_DIMS=None,
               POLYGEIST_KEEP_DEPENDENCIES=None)
    if case['suite'] == 'mfem':
        env.update(POLYGEIST_KEEP_DEPENDENCIES='1', POLYGEIST_MATCH_MAX_PARALLEL_DIMS='2',
                   POLYGEIST_MATCH_MAX_OPERAND_RANK='2', POLYGEIST_MATCH_FUSE_INITIALIZERS='0',
                   POLYGEIST_MATCH_DISABLED_KERNELS=MFEM_DISABLED,
                   POLYGEIST_MATCH_REGION_BUDGET=None)   # the MFEM build keeps the matcher default
    return env


def catalog_configurations(cases):
    """(numeric model, disabled, only) for every allowed-specification set the inputs use."""
    found = []
    for case in cases:
        env = case_environment(case)
        entry = (env['POLYGEIST_NUMERIC_MODEL'], tuple((env['POLYGEIST_MATCH_DISABLED_KERNELS'] or '').split()),
                 tuple(env['POLYGEIST_MATCH_ONLY_KERNELS'].split()))
        if entry not in found:
            found.append(entry)
    return found


def normalizations(cases, normalization_option):
    """Every --normalize-linalg-matching-views option spec_match derives for the inputs."""
    found = []
    for case in cases:
        env = case_environment(case)
        number = lambda key: int(env.get(key) or 0)   # noqa: E731
        settings = (number('POLYGEIST_MATCH_MAX_PARALLEL_DIMS'), number('POLYGEIST_MATCH_MAX_OPERAND_RANK'),
                    bool(number('POLYGEIST_MATCH_FUSE_INITIALIZERS')),
                    bool(number('POLYGEIST_MATCH_SPLIT_REDUCTION_INPUTS')),
                    bool(number('POLYGEIST_MATCH_SPLIT_POINTWISE_INPUTS')))
        if any(settings):   # spec_match normalizes only with one of these settings
            option = normalization_option(*settings)
            if option not in found:
                found.append(option)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True, type=Path,
                        help='Directory receiving prepared-abi, prepared-region, prepared-library, '
                             'prepared-runtime and prepare.json')
    parser.add_argument('--manifest', type=Path, default=MANIFEST,
                        help='Inputs whose catalogs and normalizations are prepared (default: %(default)s)')
    parser.add_argument('--backends', nargs='+', choices=['cpu', 'cuda'], default=['cpu', 'cuda'],
                        help='Backends of the unfiltered region catalogs (manifest-specific catalogs use cuda)')
    parser.add_argument('--runtime-target', choices=['cuda', 'jetson'],
                        help='Also prepare runtime objects for polygeist_build.sh --target=T '
                             '(requires that target\'s SDKs in the environment)')
    parser.add_argument('--cutensornet-root',
                        help='With --runtime-target: also prepare the runtime with this cuTensorNet installation')
    parser.add_argument('--skip-validation', action='store_true',
                        help='Do not reload ABI tables and catalogs with derivation disabled after preparing them')
    args = parser.parse_args(argv)
    if args.cutensornet_root and not args.runtime_target:
        parser.error('--cutensornet-root requires --runtime-target')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.manifest.read_text())['cases'] if args.manifest else []

    compiler = Path(os.environ['POLYGEIST_ROOT'])
    scripts = compiler / 'scripts/correctness'
    original = dict(os.environ)
    scratch = Path(tempfile.mkdtemp(prefix='looplibrarian-prepare-'))
    # Prepare from scratch: nothing read from earlier prepared or user caches.
    for key in ('POLYGEIST_SATURATION_TIMEOUT', 'POLYGEIST_ABI_PREPARED_DIR', 'REGION_MATCH_PREPARED_DIR',
                'REGION_MATCH_CACHE_DIR', 'POLYGEIST_LIBRARY_PREPARED_DIR', 'POLYGEIST_RUNTIME_PREPARED_DIR',
                'POLYGEIST_NUMERIC_MODEL', 'POLYGEIST_CUTENSORNET_ROOT'):
        os.environ.pop(key, None)
    os.environ.update(XDG_CACHE_HOME=str(scratch), CCACHE_DISABLE='1',
                      POLYGEIST_ABI_CACHE_DIR=str(scratch / 'abi'),
                      EQSAT_ABLATION=os.environ.get('EQSAT_ABLATION', 'full'),
                      POLYGEIST_SPEC_SUITE=os.environ.get('POLYGEIST_SPEC_SUITE', 'lib_v3'))
    sys.path[:0] = [str(scripts / 'lib_v2'), str(scripts)]
    import abi_cache
    import abi_prepared
    import abi_v2
    import spec_match
    from region_match import matcher
    from region_match.search import scoped

    records = []

    def log(**record):
        records.append(record)
        print(json.dumps(record), flush=True)
        (out / 'prepare.json').write_text(json.dumps(records, indent=2) + '\n')

    def policy(value):
        if value is None:
            os.environ.pop('POLYGEIST_NUMERIC_MODEL', None)
        else:
            os.environ['POLYGEIST_NUMERIC_MODEL'] = value

    total = time.monotonic()
    os.environ['POLYGEIST_ABI_PREPARED_DIR'] = str(out / 'prepared-abi')
    for model in POLICIES:
        policy(model)
        started = time.monotonic()
        report = abi_prepared.prepare(abi_v2, out / 'prepared-abi')
        record = dict(kind='abi', numeric_model=model, seconds=time.monotonic() - started, key=report['key'])
        if not args.skip_validation:
            started = time.monotonic()
            # The entry must be reusable without deriving prototypes or calls again.
            with patch.object(abi_v2, 'spec_c_prototype', side_effect=AssertionError('prepared ABI miss')), \
                 patch.object(abi_v2, 'bind_spec', side_effect=AssertionError('prepared ABI miss')):
                table = abi_v2.build_table()
            if not table[0] or not table[1]:
                raise RuntimeError('prepared ABI table is empty')
            if abi_prepared.digest(abi_cache.serialized(abi_cache.encode(table)).encode()) != report['table_sha256']:
                raise RuntimeError('prepared ABI table differs from fresh derivation')
            record['validation_seconds'] = time.monotonic() - started
        log(**record)

    catalogs = [(backend, model, (), ()) for backend in args.backends for model in POLICIES]
    catalogs += [('cuda', *entry) for entry in catalog_configurations(cases)
                 if ('cuda', *entry) not in catalogs]
    os.environ['REGION_MATCH_CACHE_DIR'] = str(out / 'prepared-region')
    for backend, model, disabled, only in catalogs:
        policy(model)
        started = time.monotonic()
        rows = spec_match.registry()
        table = abi_v2.build_table()
        allowed, _ = spec_match.capabilities(rows, backend, disabled, list(only) or None, table=table)
        catalog = scoped(lambda: matcher.load_specs(str(spec_match.MATCH.SPEC_DIR), allowed_specs=allowed))()
        if not catalog and not only:   # an explicit filter may select no region specification
            raise RuntimeError(f'empty region catalog for {backend} {model} {disabled}')
        matcher._SPEC_CACHE.clear()
        record = dict(kind='region_catalog', backend=backend, numeric_model=model, disabled=list(disabled),
                      only=list(only), specifications=len(catalog), seconds=time.monotonic() - started)
        if not args.skip_validation:
            started = time.monotonic()
            with patch.object(matcher, '_load_specs_uncached', side_effect=AssertionError('prepared region miss')):
                restored = matcher.load_specs(str(spec_match.MATCH.SPEC_DIR), allowed_specs=allowed)
            matcher._SPEC_CACHE.clear()
            if [s.name for s in catalog] != [s.name for s in restored]:
                raise RuntimeError('prepared region catalog changed after serialization')
            record['validation_seconds'] = time.monotonic() - started
        log(**record)
    os.environ.pop('REGION_MATCH_CACHE_DIR')

    policy('relaxed')
    options = normalizations(cases, spec_match.normalization_option)
    command = [sys.executable, str(scripts / 'lib_v2/library_prepared.py'), '--output', str(out / 'prepared-library')]
    for option in options:
        command += ['--normalization', option]
    started = time.monotonic()
    subprocess.run(command, check=True, env=dict(os.environ))
    log(kind='library', normalizations=options, seconds=time.monotonic() - started)

    if args.runtime_target:
        build = str(scripts / 'polygeist_build.sh')
        variants = [('without_cutensornet', None)]
        if args.cutensornet_root:
            variants.insert(0, ('with_cutensornet', args.cutensornet_root))
        for label, root in variants:
            env = dict(original, POLYGEIST_ABI_BACKEND=original.get('POLYGEIST_ABI_BACKEND', 'cuda'),
                       CCACHE_DISABLE='1', XDG_CACHE_HOME=str(scratch))
            env.pop('POLYGEIST_CUTENSORNET_ROOT', None)
            env.pop('POLYGEIST_RUNTIME_PREPARED_DIR', None)
            if root:
                env['POLYGEIST_CUTENSORNET_ROOT'] = str(root)
            started = time.monotonic()
            subprocess.run([build, '--target=' + args.runtime_target,
                            '--prepare-runtime=' + str(out / 'prepared-runtime')],
                           env=env, check=True, cwd=ARTIFACT)
            log(kind='runtime_' + label, target=args.runtime_target, cutensornet_root=root,
                seconds=time.monotonic() - started)
    shutil.rmtree(scratch, ignore_errors=True)
    log(kind='preparation_total', seconds=time.monotonic() - total)
    # Published read-only for arbitrary container users.
    for directory in out.glob('prepared-*'):
        for path in [directory, *directory.rglob('*')]:
            path.chmod(path.stat().st_mode | (0o555 if path.is_dir() else 0o444))


if __name__ == '__main__':
    main()
