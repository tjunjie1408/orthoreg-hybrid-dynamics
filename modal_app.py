"""Modal entrypoints for one timing fit and the paired pendulum suite."""

import io
import json
import math
import os
import re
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
DEFAULT_HOURLY_RATE = 1.41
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
        print(f"Projected total with reserve: ${rate * planning_seconds / 3600 + OVERHEAD_RESERVE_USD:.2f}")


def validate_run_id(run_id):
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("run_id must be 1–64 letters, digits, hyphens or underscores")


def reserve_launch(run_id, phase, rate):
    marker = io.BytesIO(json.dumps({"hourly_rate": rate}).encode("utf-8"))
    with volume.batch_upload(force=False) as batch:
        batch.put_file(marker, f"/{run_id}/{phase}-launch.json")


def invoke(run_id, *arguments):
    subprocess.run(
        ["bash", entrypoint, *arguments],
        cwd=workspace,
        env={**os.environ, "RUN_DIR": str(mount / run_id)},
        check=True,
    )


@app.function(
    image=image,
    gpu="L4",
    cpu=(2.0, 2.0),
    memory=(65536, 65536),
    timeout=FIT_TIMEOUT_S,
    max_containers=2,
    scaledown_window=2,
    block_network=True,
    volumes={str(mount): volume},
)
def run_fit(run_id, arm, seed):
    start = time.monotonic()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The L4 CUDA device is unavailable")
    volume.reload()
    invoke(run_id, "--fit", arm, str(seed))
    if (arm, seed) == JOBS[0]:
        receipt = {"seconds": time.monotonic() - start, "gpu": torch.cuda.get_device_name()}
        Path(mount / run_id / "pilot.json").write_text(json.dumps(receipt), encoding="utf-8")
        print(receipt)
    volume.commit()


@app.function(image=image, timeout=120, block_network=True, volumes={str(mount): volume})
def collect(run_id):
    volume.reload()
    invoke(run_id, "--aggregate")
    volume.commit()


@app.local_entrypoint()
def pilot(run_id: str, rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    validate_run_id(run_id)
    check_budget(rate_usd_per_hour)
    reserve_launch(run_id, "pilot", rate_usd_per_hour)
    run_fit.remote(run_id, *JOBS[0])


@app.local_entrypoint()
def run_suite(run_id: str, rate_usd_per_hour: float = DEFAULT_HOURLY_RATE):
    validate_run_id(run_id)
    receipt = json.loads(b"".join(volume.read_file(f"{run_id}/pilot.json")))
    check_budget(rate_usd_per_hour, receipt["seconds"])
    reserve_launch(run_id, "suite", rate_usd_per_hour)
    for _ in run_fit.starmap((run_id, arm, seed) for arm, seed in JOBS[1:]):
        pass
    collect.remote(run_id)
