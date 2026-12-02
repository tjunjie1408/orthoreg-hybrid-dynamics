"""Modal entrypoints for one timing fit and the paired pendulum suite."""

import io
import json
import math
import os
import re
import signal
import subprocess
import time
from pathlib import Path, PurePosixPath

import modal


app = modal.App("neurips26-orthoreg")
volume = modal.Volume.from_name("neurips26-orthoreg-runs", create_if_missing=True)
root = Path(__file__).resolve().parent
workspace = PurePosixPath("/workspace")
mount = PurePosixPath("/runs")
entrypoint = "claims/pendulum_table1/run.sh"
base_image = "python@sha256:019e31cc1f52e4139d338bca44f27b71339a9da261738fd80fab9cf4595152fc"
image = (
    modal.Image.from_registry(base_image)
    .apt_install("git")
    .pip_install_from_requirements(str(root / "env/requirements.txt"))
    .add_local_file(root / "data/fetch.sh", str(workspace / "data/fetch.sh"), copy=True)
    .run_commands(f"bash {workspace}/data/fetch.sh")
    .add_local_file(root / entrypoint, str(workspace / entrypoint))
    .add_local_file(
        root / "claims/pendulum_table1/src/audit_orthoreg.py",
        str(workspace / "claims/pendulum_table1/src/audit_orthoreg.py"),
    )
)

JOBS = [
    (arm, seed) for seed in range(5) for arm in ("orthoreg", "l2", "symbolic")
]
FIT_TIMEOUT_S = 90 * 60
SUITE_TIMEOUT_S = 12 * 3600
COMMIT_RESERVE_S = 30
DEFAULT_HOURLY_RATE = 1.15
CAP_USD = 40.0
OVERHEAD_RESERVE_USD = 5.0
RUN_ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


def check_budget(rate, pilot_seconds=None):
    if not math.isfinite(rate) or rate < DEFAULT_HOURLY_RATE:
        raise ValueError(f"Use an hourly rate of at least ${DEFAULT_HOURLY_RATE:.2f}")
    worst_case = rate * len(JOBS) * FIT_TIMEOUT_S / 3600 + OVERHEAD_RESERVE_USD
    if worst_case > CAP_USD:
        raise ValueError(f"Fit timeouts plus overhead reserve would cost ${worst_case:.2f}")
    if pilot_seconds is not None:
        if not 0 < pilot_seconds * 1.25 <= FIT_TIMEOUT_S:
            raise ValueError("The pilot plus 25% timing margin exceeds the per-fit timeout")
        planning_seconds = pilot_seconds * (1 + 1.25 * (len(JOBS) - 1))
        projected = rate * planning_seconds / 3600 + OVERHEAD_RESERVE_USD
        if projected > CAP_USD:
            raise ValueError(f"The pilot-based projection would cost ${projected:.2f}")
        print(f"Projected total with reserve: ${projected:.2f}", flush=True)


def validate_run_id(run_id):
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("run_id must be 1–64 letters, digits, hyphens or underscores")


def reserve_launch(run_id, phase, rate):
    marker = io.BytesIO(json.dumps({"hourly_rate": rate}).encode("utf-8"))
    with volume.batch_upload(force=False) as batch:
        batch.put_file(marker, f"/{run_id}/{phase}-launch.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit_directory(run_id, arm, seed):
    return Path(mount / run_id / arm / str(seed))


def invoke(run_id, *arguments, checkpoint=None, deadline=None):
    command = ["bash", entrypoint, *arguments]
    env = {**os.environ, "RUN_DIR": str(mount / run_id)}
    if checkpoint is None:
        subprocess.run(command, cwd=workspace, env=env, check=True)
        return

    checkpoint_mtime = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
    process = subprocess.Popen(command, cwd=workspace, env=env, start_new_session=True)
    try:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("The fit exhausted its shared attempt budget")
            try:
                exit_code = process.wait(timeout=min(remaining, 5))
            except subprocess.TimeoutExpired:
                if checkpoint.is_file() and (mtime := checkpoint.stat().st_mtime_ns) != checkpoint_mtime:
                    volume.commit()
                    checkpoint_mtime = mtime
                continue
            if exit_code:
                raise subprocess.CalledProcessError(exit_code, command)
            return
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def write_pilot_receipt(run_id, audit, fit_start):
    receipt = {
        "seconds": audit["finished_at_unix"] - fit_start["started_at_unix"],
        "gpu": fit_start["gpu"],
        **audit["resources"],
    }
    write_json(Path(mount / run_id / "pilot.json"), receipt)
    print(receipt, flush=True)


@app.function(
    image=image,
    gpu="L4",
    cpu=(2.0, 2.0),
    memory=(32768, 32768),
    timeout=FIT_TIMEOUT_S,
    retries=modal.Retries(max_retries=1),
    max_containers=2,
    scaledown_window=2,
    block_network=True,
    volumes={str(mount): volume},
)
def run_fit(run_id, arm, seed):
    started_at = time.time()
    volume.reload()
    validate_run_id(run_id)
    if (arm, seed) not in JOBS:
        raise ValueError(f"Unknown fit {(arm, seed)}")
    fit_dir = fit_directory(run_id, arm, seed)
    audit_path = fit_dir / "audit.json"
    if audit_path.is_file():
        return

    fit_dir.mkdir(parents=True, exist_ok=True)
    start_path = fit_dir / "fit-start.json"
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The L4 CUDA device is unavailable")
        fit_start = (
            read_json(start_path) if start_path.is_file()
            else {"started_at_unix": started_at, "gpu": torch.cuda.get_device_name()}
        )
        write_json(start_path, fit_start)
        call_id = modal.current_function_call_id()
        input_id = modal.current_input_id()
        attempt_path = fit_dir / f"attempt-{time.time_ns()}.json"
        attempt = {"function_call_id": call_id, "input_id": input_id, "started_at_unix": started_at}
        write_json(attempt_path, attempt)
        volume.commit()

        # Leave time for cleanup, and keep retries inside the original fit's allowance.
        deadline = fit_start["started_at_unix"] + FIT_TIMEOUT_S - COMMIT_RESERVE_S
        try:
            if time.time() >= deadline:
                raise TimeoutError("No fit time remains after the previous attempt")
            invoke(run_id, "--fit", arm, str(seed),
                   checkpoint=fit_dir / "checkpoints/last.ckpt", deadline=deadline)
            audit = read_json(audit_path)
            if (arm, seed) == JOBS[0]:
                write_pilot_receipt(run_id, audit, fit_start)
        finally:
            write_json(attempt_path, {**attempt, "finished_at_unix": time.time()})
    finally:
        volume.commit()


@app.function(image=image, cpu=2, memory=2048, timeout=180, block_network=True,
              volumes={str(mount): volume})
def collect(run_id):
    volume.reload()
    try:
        invoke(run_id, "--aggregate")
    finally:
        volume.commit()


# The orchestrator needs Modal's input-plane endpoint to dispatch the isolated workers.
@app.function(
    image=image, cpu=0.5, memory=1024, timeout=SUITE_TIMEOUT_S,
    volumes={str(mount): volume},
)
def orchestrate_suite(run_id: str, rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    started_at = time.time()
    volume.reload()
    validate_run_id(run_id)
    check_budget(rate_usd_per_hour)
    output = Path(mount / run_id)
    complete = output / "suite-complete.json"
    if complete.is_file():
        return read_json(output / "summary.json")
    output.mkdir(parents=True, exist_ok=True)
    suite_start = output / "suite-start.json"
    if suite_start.is_file():
        first_attempt = read_json(suite_start)
    else:
        first_attempt = {
            "function_call_id": modal.current_function_call_id(),
            "input_id": modal.current_input_id(),
            "started_at_unix": started_at,
        }
        write_json(suite_start, first_attempt)
        volume.commit()

    pilot_dir = fit_directory(run_id, *JOBS[0])
    pilot_audit = pilot_dir / "audit.json"
    if not pilot_audit.is_file():
        run_fit.remote(run_id, *JOBS[0])
        volume.reload()
    audit = read_json(pilot_audit)
    if not (output / "pilot.json").is_file():
        # Recover if the audit reached the Volume before the worker wrote its receipt.
        write_pilot_receipt(run_id, audit, read_json(pilot_dir / "fit-start.json"))
        volume.commit()
    receipt = read_json(output / "pilot.json")
    resources = audit["resources"]
    if (
        not math.isfinite(receipt["seconds"])
        or not 0 < resources["peak_rss_mib"] < 28_000
        or not math.isfinite(resources["peak_cuda_mib"])
        or any(receipt[key] != resources[key] for key in ("peak_rss_mib", "peak_cuda_mib"))
    ):
        raise ValueError(f"G-P2 failed: {receipt}")
    check_budget(rate_usd_per_hour, receipt["seconds"])

    pending = [(run_id, arm, seed) for arm, seed in JOBS[1:]
               if not (fit_directory(run_id, arm, seed) / "audit.json").is_file()]
    print(f"G-P2 passed. Starting {len(pending)} missing fits.", flush=True)
    if pending:
        for _ in run_fit.starmap(pending, order_outputs=False):
            pass
    collect.remote(run_id)
    volume.reload()
    if not (output / "per_seed.csv").is_file():
        raise FileNotFoundError(output / "per_seed.csv")
    summary = read_json(output / "summary.json")
    finished_at = time.time()
    write_json(complete, {
        "run_id": run_id,
        "function_call_id": modal.current_function_call_id(),
        "input_id": modal.current_input_id(),
        "first_attempt": first_attempt,
        "finished_at_unix": finished_at,
        "seconds": finished_at - started_at,
        "end_to_end_seconds": finished_at - first_attempt["started_at_unix"],
        "started_at_unix": started_at,
        "fit_count": len(JOBS),
        "dispatched_after_pilot": len(pending),
        "rate_usd_per_hour": rate_usd_per_hour,
        "pilot": receipt,
    })
    volume.commit()
    return summary


@app.local_entrypoint()
def pilot(run_id: str, rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    validate_run_id(run_id)
    check_budget(rate_usd_per_hour)
    reserve_launch(run_id, "pilot", rate_usd_per_hour)
    run_fit.remote(run_id, *JOBS[0])


@app.local_entrypoint()
def run_suite(run_id: str, rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    orchestrate_suite.remote(run_id, rate_usd_per_hour)


ABLATION_CAP_USD = 10.0
ablation_image = image.add_local_file(
    root / "orthoreg_ablation.py", str(workspace / "orthoreg_ablation.py")
)


def run_ablation_command(command, checkpoint, deadline):
    checkpoint_mtime = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
    process = subprocess.Popen(command, cwd=workspace, start_new_session=True)
    try:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("The ablation fit exhausted its attempt budget")
            try:
                exit_code = process.wait(timeout=min(remaining, 5))
            except subprocess.TimeoutExpired:
                if checkpoint.is_file() and (mtime := checkpoint.stat().st_mtime_ns) != checkpoint_mtime:
                    volume.commit()
                    checkpoint_mtime = mtime
                continue
            if exit_code:
                raise subprocess.CalledProcessError(exit_code, command)
            return
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@app.function(
    image=ablation_image,
    gpu="L4",
    cpu=(2.0, 2.0),
    memory=(32768, 32768),
    timeout=FIT_TIMEOUT_S,
    retries=modal.Retries(max_retries=1),
    max_containers=4,
    scaledown_window=2,
    block_network=True,
    volumes={str(mount): volume},
)
def run_ablation_fit(run_id: str, condition: str, arm: str, seed: int):
    started_at = time.time()
    volume.reload()
    validate_run_id(run_id)
    fit_dir = Path(mount / run_id / condition / arm / str(seed))
    audit_path = fit_dir / "audit.json"
    if audit_path.is_file():
        return read_json(audit_path)

    fit_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The L4 CUDA device is unavailable")
        upstream = workspace / "data/upstream/OrthoReg"
        revision = subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], encoding="utf-8"
        ).strip()
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["TQDM_DISABLE"] = "1"
        deadline = started_at + FIT_TIMEOUT_S - COMMIT_RESERVE_S
        checkpoint = fit_dir / "checkpoints/last.ckpt"
        command = [
            "python", "-u", str(workspace / "orthoreg_ablation.py"), "fit",
            str(fit_dir), condition, arm, str(seed), str(upstream), revision,
        ]
        run_ablation_command(command, checkpoint, deadline)
        return read_json(audit_path)
    finally:
        volume.commit()


@app.function(
    image=ablation_image,
    cpu=0.5,
    memory=1024,
    timeout=SUITE_TIMEOUT_S,
    block_network=False,
    volumes={str(mount): volume},
)
def orchestrate_ablation(run_id: str = "pendulum-ablation-v1", rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    import sys

    started_at = time.time()
    volume.reload()
    validate_run_id(run_id)
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))
    from orthoreg_ablation import aggregate_ablation, expected_ablation_jobs

    jobs = expected_ablation_jobs()
    output = Path(mount / run_id)
    complete = output / "ablation-complete.json"
    pending_jobs = [
        (condition, arm, seed)
        for condition, arm, seed in jobs
        if not (output / condition / arm / str(seed) / "audit.json").is_file()
    ]
    if complete.is_file():
        previous = read_json(complete)
        if previous.get("fits") == len(jobs) and not pending_jobs:
            return previous
    output.mkdir(parents=True, exist_ok=True)

    pilot_job = jobs[0]
    pilot_audit_path = output / pilot_job[0] / pilot_job[1] / str(pilot_job[2]) / "audit.json"
    if pilot_audit_path.is_file():
        pilot_audit = read_json(pilot_audit_path)
    else:
        pilot_audit = run_ablation_fit.remote(run_id, *pilot_job)
        volume.reload()
        pending_jobs.remove(pilot_job)

    pilot_seconds = pilot_audit["seconds"]
    resources = pilot_audit["resources"]
    projected_cost = rate_usd_per_hour * (len(jobs) * pilot_seconds * 1.25) / 3600 + 2.0
    pilot_gate = {
        "pilot_job": list(pilot_job),
        "pilot_seconds": pilot_seconds,
        "peak_rss_mib": resources.get("peak_rss_mib"),
        "peak_cuda_mib": resources.get("peak_cuda_mib"),
        "projected_cost_usd": projected_cost,
        "passed": (
            math.isfinite(pilot_seconds)
            and pilot_seconds * 1.25 <= FIT_TIMEOUT_S
            and 0 < resources.get("peak_rss_mib", 0) < 28_000
            and projected_cost <= ABLATION_CAP_USD
        ),
    }
    write_json(output / "ablation-pilot-gate.json", pilot_gate)
    volume.commit()
    print(f"Ablation pilot gate: {pilot_gate}", flush=True)
    if not pilot_gate["passed"]:
        raise RuntimeError(f"Ablation pilot gate failed: {pilot_gate}")

    pending = [
        (run_id, condition, arm, seed)
        for condition, arm, seed in pending_jobs
    ]
    print(f"Dispatching {len(pending)} remaining ablation fits", flush=True)
    if pending:
        for _ in run_ablation_fit.starmap(pending, order_outputs=False):
            pass

    volume.reload()
    aggregate_ablation(output)
    finished_at = time.time()
    completion = {
        "run_id": run_id,
        "function_call_id": modal.current_function_call_id(),
        "input_id": modal.current_input_id(),
        "fits": len(jobs),
        "dispatched_after_pilot": len(pending),
        "wall_seconds": finished_at - started_at,
        "pilot_gate": pilot_gate,
    }
    write_json(complete, completion)
    volume.commit()
    return completion
