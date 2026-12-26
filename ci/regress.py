"""Validate a reviewed tree, then build and test only in disposable directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
INDEX = "PUBLIC_FILES.json"


def digest(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def verify(root):
    index = json.loads((root / INDEX).read_text(encoding="utf8"))
    if (root / ".git").exists():
        raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        paths = {os.fsdecode(p) for p in raw.split(b"\0") if p}
    else:
        paths = {p.relative_to(root).as_posix() for p in root.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
    mismatch = paths ^ (set(index) | {INDEX})
    if mismatch:
        raise ValueError(f"Unexpected or missing files: {sorted(mismatch)}")
    for name, expected in index.items():
        path = root / name
        if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                or digest(path.read_bytes()) != expected):
            raise ValueError(f"File differs from review: {name}")
    print("Reviewed files:", len(index), flush=True)
    return index


def verify_wheel(wheel, files):
    # Every installed package byte must come from an inventoried source.
    required = {p for p in files if p.endswith(".py") and
                ("/" not in p or p.count("/") == 1 and
                 p.split("/")[0] in ("compositional", "core", "fracstudio", "pvtstudio"))}
    required.update(p for p in files if p.startswith("skills/minisim/"))
    required.add("cases/MSHF_Parallel_3W/constraints.json")
    with ZipFile(wheel) as z:
        metadata = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if len(metadata) != 1 or b"License-Expression: Apache-2.0" not in z.read(metadata[0]).splitlines():
            raise ValueError("Missing Apache-2.0 metadata")
        license_path = metadata[0].rsplit("/", 1)[0] + "/licenses/LICENSE"
        if digest(z.read(license_path)) != files["LICENSE"]:
            raise ValueError("Incorrect project license")
        for info in z.infolist():
            if info.filename == license_path:
                continue
            path = info.filename
            if path.startswith("minisim/"):
                name = path[len("minisim/"):]
                if files.get(name) != digest(z.read(info)):
                    raise ValueError(f"Unreviewed wheel member: {path}")
                required.discard(name)
            elif not (path.split("/")[0].endswith(".dist-info") and
                      path.split("/")[1:] in [[n] for n in
                      ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "top_level.txt")]):
                raise ValueError(f"Unexpected wheel metadata: {path}")
    if required:
        raise ValueError(f"Missing package modules: {required}")


def run(mode):
    files = verify(ROOT)
    native = mode == "native"
    if native and sys.platform != "win32":
        raise RuntimeError("Native builds require Windows x64 and MSVC")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MINISIM_EXPECT=mode,
               MINISIM_PORTABLE="0" if native else "1", MINISIM_COMP_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    with TemporaryDirectory(prefix="miniSim test ") as tmp:
        root = Path(tmp) / "source"
        for name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, root / name)

        def python(*args, cwd=root):
            print("Run", *args, flush=True)
            subprocess.run([sys.executable, *args], cwd=cwd, env=env, check=True)

        python("-m", "benchmarks.check_freeze")
        python("-m", "unittest", "benchmarks.test_freeze")
        if native:
            for script in ("core/build_fast.cmd", "core/build_variable.cmd", "pvtstudio/build_batch.cmd"):
                subprocess.run([str(root / script)], cwd=root, env=env, check=True)
        python("-c", "import sys,numpy,scipy,pyamg; print(sys.version, numpy.__version__, scipy.__version__, pyamg.__version__)")
        for suite in ("tests", "compositional/tests", "pvtstudio/tests"):
            python("-m", "unittest", "discover", "-v", "-s", suite)
        python("-m", "tests.test_black_oil")
        if native:
            # Compiled DLLs are local build products. Only ship a portable wheel.
            python("run_cli.py", "cases/COMP_CO2/COMP_CO2.dat", "--out", "native_run", "--solver", "lag")
            return

        wheels = Path(tmp) / "wheels"
        python("-m", "pip", "wheel", ".", "--no-deps", "--no-index", "--no-build-isolation", "-w", wheels)
        wheel, = wheels.glob("*.whl")
        verify_wheel(wheel, files)
        outside = Path(tmp) / "consumer"
        outside.mkdir()
        python("-m", "pip", "install", "--force-reinstall", "--no-index", "--no-deps", wheel, cwd=outside)
        python("-m", "pip", "check", cwd=outside)
        # No override for consumers: verify automatic fallback without any DLL.
        env.pop("MINISIM_PORTABLE")
        python("-I", "-c", "from minisim.core import accelerated,variable_cpr; from minisim.pvtstudio import batch; assert not any(m.lib for m in (accelerated,variable_cpr,batch))", cwd=outside)
        python("-I", "-u", root / "benchmarks/installed_smoke.py", cwd=outside)
        python("-I", "-m", "minisim.fracstudio", "build", root / "cases/ridge.json",
               "--out", "ridge", cwd=outside)
        for name, days in (("delta", 540), ("restart", 90), ("ridge", 30)):
            deck = (outside / "ridge" if name == "ridge" else root / "cases") / (name + ".dat")
            output = outside / (name + "-run")
            python("-I", "-m", "minisim", deck, "--out", output, cwd=outside)
            python("-I", root / "skills/minisim/scripts/check_run.py", output / "results.npz",
                   "--days", str(days), "--balance", "1e-7", cwd=outside)
        python("-I", "-m", "minisim.pvtstudio", "flash", root / "pvtstudio/cases/binary.dat",
               "--pa", "5000000", "--kelvin", "350", cwd=outside)
        python("-I", "-m", "minisim.fracstudio", "build", root / "cases/fracture.json",
               "--out", "fracture", cwd=outside)
        python("-I", "-m", "minisim", "fracture/fracture.dat", "--out", "fracture_result", cwd=outside)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "portable"), default="portable", nargs="?")
    run(parser.parse_args().mode)
    print("Public regression passed")

