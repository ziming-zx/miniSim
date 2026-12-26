"""Bounded, isolated compositional CLI. Publish an archive only after success."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from . import parser
from .input import DeckError
from .stability import SimulationFailure


def write_status(folder, record):
    tmp = folder / "status.tmp"
    tmp.write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )
    tmp.replace(folder / "status.json")


def worker(deck, folder, solver):
    from .report import run_compositional

    stage = "input"
    day = 0.0

    def progress(step, t, dt, it, err, elapsed):
        nonlocal day
        day = t
        print(
            json.dumps(dict(day=t, dt=dt, step=step, iterations=it, residual=err)),
            flush=True,
        )

    try:
        c = parser.read_case(deck)
        if c["MODEL"] != "COMPOSITIONAL":
            raise ValueError("Expected a COMPOSITIONAL deck")
        stage = "solve"
        d = run_compositional(c, folder, progress, mode=solver)
        result = dict(
            status="ok",
            day=day,
            steps=int(d["steps"]),
            cuts=int(d["rejected"]),
            peak=d["balance_peak"].tolist(),
            newton=int(d["solves"]),
        )
    except DeckError as exc:
        result = dict(status="failed", category="input", day=day, detail=str(exc), **exc.location)
    except SimulationFailure as exc:
        result = {"status": "failed", "day": day, **exc.details}
    except Exception as exc:
        if isinstance(exc, MemoryError):
            reason = "memory"
        elif stage == "input":
            reason = "input"
        elif isinstance(exc, ArithmeticError):
            reason = "physics"
        elif isinstance(exc, ValueError) and not day:
            reason = "setup"
        elif isinstance(exc, OSError):
            reason = "io"
        else:
            reason = "internal"
        result = dict(
            status="failed",
            category=reason,
            day=day,
            detail=f"{type(exc).__name__}: {exc}",
        )
    write_status(folder, result)
    return result


def supervise(deck, folder, solver="default", timeout=1800):
    if not 0 < timeout < float("inf"):
        raise ValueError("Timeout must be finite and positive")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "results.npz").exists() or (folder / "status.json").exists():
        raise FileExistsError("Choose a fresh run directory")
    write_status(folder, dict(status="running"))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        # A script invoked by absolute path can import its sibling packages.
        # Its python -m child only sees the working directory by default.
        source_tree = __package__ == "compositional"
        command = [
            sys.executable,
            "-u",
            "-m",
            __package__ + ".safe",
            str(Path(deck).absolute() if source_tree else deck),
            "--out",
            str(stage.absolute() if source_tree else stage),
            "--solver",
            solver,
            "--worker",
        ]
        with (folder / "progress.log").open("wb") as log:
            try:
                proc = subprocess.run(
                    command, timeout=timeout, stdout=log, stderr=subprocess.STDOUT,
                    cwd=Path(__file__).resolve().parents[1] if source_tree else None,
                )
                if proc.returncode or not (stage / "status.json").exists():
                    result = dict(
                        status="failed",
                        category="worker_exit",
                        exit_code=proc.returncode,
                    )
                else:
                    result = json.loads(
                        (stage / "status.json").read_text(encoding="utf8")
                    )
                    if result["status"] == "ok":
                        (stage / "results.npz").replace(folder / "results.npz")
            except subprocess.TimeoutExpired:
                result = dict(status="failed", category="timeout", timeout_s=timeout)
            except OSError as exc:
                result = dict(status="failed", category="io", detail=str(exc))
    if "day" not in result:
        for line in reversed(
            (folder / "progress.log").read_text(errors="replace").splitlines()
        ):
            try:
                result["day"] = json.loads(line)["day"]
                break
            except (ValueError, KeyError, TypeError):
                continue
    write_status(folder, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("deck", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--solver", choices=["default", "lag", "direct", "cpr-amg"], default="default"
    )
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        worker(args.deck, args.out, args.solver)
    else:
        status = supervise(args.deck, args.out, args.solver, args.timeout)
        print(json.dumps(status))
        sys.exit(0 if status["status"] == "ok" else 1)
