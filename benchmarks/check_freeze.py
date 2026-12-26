"""Read-only Compositional release checks. No simulation dependencies required."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT, *, strict_native=False):
    root = Path(root)
    base = root / "benchmarks"
    physics = json.loads((base / "compositional_freeze.json").read_text(encoding="utf8"))
    linear = json.loads((base / "linear_solver_freeze.json").read_text(encoding="utf8"))
    sources = physics["source_sha256_lf"] | linear["source_sha256_lf"]
    binaries = linear["windows_x64_sha256"]
    missing = []
    for name, expected in {**sources, **binaries}.items():
        path = root / name
        if name in binaries and not strict_native and not path.exists():
            missing.append(name)
            continue
        data = path.read_bytes()
        if name in sources:
            data = data.replace(b"\r\n", b"\n")
            # Preserve the original Newton fence before optional reporting.
            if name == "core/simulator.py":
                data = (
                    data.split(b"    result = physics.report(")[0]
                    .split(b"    # An opt-in reporter")[0]
                    .rstrip()
                )
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Frozen policy changed: {name}")
    if missing:
        print("Native files absent, NOT verified:", ", ".join(missing))
    print(f"Freeze matched: {len(sources)} sources, "
          f"{len(binaries) - len(missing)}/{len(binaries)} Windows binaries")
    return missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict-native", action="store_true", help="Require both reference DLLs")
    check(strict_native=ap.parse_args().strict_native)
