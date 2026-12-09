"""Shared paths, checked commands and provenance for the paper evaluations."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ARTIFACT = Path(__file__).resolve().parents[2]
ROOT = ARTIFACT
COMPILER = Path(os.environ.get('POLYGEIST_ROOT', ROOT/'third_party/Polygeist')).resolve()
CONFIG = json.loads(Path(os.environ.get("LL_ARTIFACT_CONFIG", ROOT / "config.json")).read_text()) if Path(os.environ.get("LL_ARTIFACT_CONFIG", ROOT / "config.json")).exists() else {}
OUT = Path(os.environ.get("LL_ARTIFACT_OUTPUT", ARTIFACT / "results")).resolve()
INPUTS = ARTIFACT / "inputs"
PYTHON = sys.executable

def setting(name, default=None):
    return os.environ.get("LL_" + name.upper(), CONFIG.get(name, default))

def required(name):
    value = setting(name)
    if not value:
        raise RuntimeError(f"Set {name} in config.json or LL_{name.upper()}; see README.md")
    return value

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def revision(path):
    """The commit of a checkout, or of an archive made from one.

    Archives have no .git directory, so fall back to the REVISION file that
    `git archive` fills in (see .gitattributes), then to "unknown". The
    directory may belong to another user inside the container."""
    path = Path(path)
    result = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(path), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout.strip()
    recorded = path / 'REVISION'
    if recorded.is_file():
        text = recorded.read_text().strip()
        if text and not text.startswith('$Format'):
            return text
    return 'unknown'

def worktree_diff(path):
    """Uncommitted changes of a checkout; empty for an archive."""
    result = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(path), 'diff',
                             '--ignore-submodules=all'], capture_output=True)
    return result.stdout if result.returncode == 0 else b''

def input_path(name, root=ROOT):
    """A benchmark input. Inputs under third_party/ come from the dependency
    root, which in the Docker image is the image's own copy, not the checkout."""
    name = Path(name)
    if name.parts[0] == 'third_party':
        return Path(os.environ.get('POLYGEIST_DEPENDENCY_ROOT', root/'third_party')).joinpath(*name.parts[1:])
    return root/name

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")

def environment(**extra):
    env = dict(os.environ, POLYGEIST_ROOT=str(COMPILER), POLYGEIST_DEPENDENCY_ROOT=str(Path(os.environ.get('POLYGEIST_DEPENDENCY_ROOT', ROOT/'third_party'))), POLYGEIST_SPEC_SUITE="lib_v3",
               POLYGEIST_NUMERIC_MODEL="relaxed", PYTHONDONTWRITEBYTECODE="1",
               PYTHON=PYTHON, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    env["PATH"] = str(COMPILER / "build/bin") + ":" + str(COMPILER / "llvm-project/build/bin") + ":" + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT / "scripts/artifact") + ":" + str(COMPILER / "scripts/correctness") + ":" + str(ROOT / "scripts/correctness") + ":" + str(COMPILER / "scripts/correctness/lib_v2") + ":" + env.get("PYTHONPATH", "")
    import gpu_target
    for key, value in gpu_target.environment().items():
        if key == 'POLYGEIST_GGML_BUILD':
            env.setdefault(key, value)
        else:
            env[key] = value
    # The cross-linker and CUDA compiler wrappers use separate environment
    # variables for the same configured toolkit installation.
    if setting("cuda_target"):
        env["CUDA"] = str(setting("cuda_target"))
        env["POLYGEIST_CUDA_CROSS_ROOT"] = str(setting("cuda_target"))
    if setting("nvcc"):
        env["POLYGEIST_NVCC"] = str(setting("nvcc"))
        env["POLYGEIST_REAL_NVCC"] = str(setting("nvcc"))
    for key, value in CONFIG.get("environment", {}).items():
        env[key] = str(value)
    env.update({key: str(value) for key, value in extra.items()})
    return env

def command(args, log, env=None, timeout=7200, cwd=ROOT, check=True):
    args = list(map(str, args)); log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("a") as stream:
        stream.write("COMMAND " + shlex.join(args) + "\n"); stream.flush()
        try:
            rc = subprocess.run(args, cwd=cwd, env=env or environment(), stdout=stream,
                                stderr=stream, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    save(log.with_suffix(log.suffix + ".command.json"), dict(command=args, returncode=rc,
         seconds=time.monotonic()-start, cwd=str(cwd)))
    if check and rc:
        raise RuntimeError(f"Command failed ({rc}); see {log}")
    return rc

def provenance(out):
    bundle_path = os.environ.get('LL_EXECUTION_BUNDLE')
    if bundle_path:
        bundle = json.loads(Path(bundle_path).read_text())
        suite = os.environ['LL_ARTIFACT_SUITE']
        # Build records remain unchanged; this is evidence of a new target run.
        save(Path(out) / 'provenance.json', dict(
            build_provenance=bundle['suites'][suite]['build_provenance'],
            execution_sources=bundle['runtime_sources'],
            bundle_sha256=sha(bundle_path),
            uptime=subprocess.check_output(['uptime'], text=True).strip(),
            machine=subprocess.check_output(['uname', '-srm'], text=True).strip(),
            suite=suite, specification_suite='lib_v3'))
        return
    save(Path(out) / "provenance.json", dict(
        compiler_commit=revision(COMPILER),
        git_head=revision(ROOT),
        uptime=subprocess.check_output(["uptime"], text=True).strip(),
        machine=subprocess.check_output(["uname", "-srm"], text=True).strip(),
        tools={str(p.relative_to(COMPILER)): sha(p) for p in
               [COMPILER / "build/bin/cgeist", COMPILER / "build/bin/polygeist-opt"] if p.exists()},
        gpu_target=setting("gpu_target", "x86_64"),
        gpu_arch=os.environ.get("POLYGEIST_GPU_ARCH"),
        suite=os.environ.get("LL_ARTIFACT_SUITE"), specification_suite="lib_v3"))

def polybench():
    base = ROOT / "polybench/sources"
    return {p.stem: p for p in base.rglob("*.c") if p.stem != "polybench"}
