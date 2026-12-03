"""Explicit bounded orchestration. Never opens sealed data; no automatic retries."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True

from protocol import MAX_SECONDS, canonical, check_temp_binding, external_path, frozen_plan, require, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New absolute directory outside source/OneDrive/C:")
    parser.add_argument("--device", required=True, help="cpu or explicit cuda:0; no fallback")
    parser.add_argument("--profile", choices=("formal", "smoke"), required=True)
    args = parser.parse_args()
    check_temp_binding()
    plan = frozen_plan(args.profile, args.device)
    output = external_path(args.output)
    require(output.parent.is_dir(), "OUTPUT_PARENT_MISSING")
    output.mkdir()  # Existing/failed/UNKNOWN output cannot be replayed.
    started = time.monotonic()
    write_json(output / "run-plan.json", plan)
    write_json(output / "attempt.json", {"state": "CONSUMED", "pid": os.getpid(), "sealed": "NOT_STARTED"})
    environment = os.environ.copy()
    environment.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    try:
        # Every subprocess is a direct child; timeout kills and waits for that
        # owned process. No nested workers, background launch, or GPU retry.
        commands = [
            ("training", [sys.executable, "-B", str(Path(__file__).with_name("train_worker.py")), "--run-dir", str(output)]),
            ("reload", [sys.executable, "-B", str(Path(__file__).with_name("evaluate.py")), "--run-dir", str(output), "--phase", "reload"]),
        ]
        for label, command in commands:
            remaining = MAX_SECONDS - (time.monotonic() - started)
            require(remaining > 0, "RUN_TIME_BUDGET")
            with (output / f"{label}.stdout.log").open("xb") as stdout, (output / f"{label}.stderr.log").open("xb") as stderr:
                process = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                         timeout=remaining, check=False)
            require(process.returncode == 0, f"{label.upper()}_FAILED")
        result = {"state": "TRAIN_EXPORT_RELOAD_COMPLETED", "elapsedSeconds": time.monotonic() - started,
                  "sealed": "NOT_RUN", "typescriptParity": "NOT_RUN", "sourceReview": "NOT_RUN",
                  "scope": plan["scope"], "quality": "NOT_EVALUATED"}
        write_json(output / "stage-result.json", result)
        print(canonical(result).decode("ascii"))
    except BaseException as error:
        # No continuation from a partial directory; old bytes and consumption stay.
        write_json(output / "failure.json", {"state": "FAILED_OR_UNKNOWN", "exception": type(error).__name__,
                                             "code": str(error)[:512], "elapsedSeconds": time.monotonic() - started,
                                             "retry": "FORBIDDEN", "sealed": "NOT_RUN"})
        raise


if __name__ == "__main__":
    main()
