"""Fresh i.i.d. SBC ranks for the Franke--Westerhoff experiment (Figs. 8 and B2).

For each of the 100 formal target observations and each method, the saved final-round network
(no new training, no new simulations) draws 999 posterior samples by rejection within the
unit-cube prior; the rank of the generating parameter among them is recorded.

    python figures/fw/resample_sbc_ranks.py                      # all six methods
    python figures/fw/resample_sbc_ranks.py --methods full lora  # a subset

Results go to outputs/fw-sbc-resampled/<method>/case_XXX/{result.json,samples.npy}; finished
cases are skipped on a rerun.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
METHODS = ["source_only", "scratch", "full", "lora", "grad_fpa", "grad_pea"]
SEED_OFFSET = {m: 1000 * i for i, m in enumerate(METHODS)}
SEED_BASE = 202610130


def job(task):
    method, case, raw, out = task
    import numpy as np
    import torch
    from gradspace_v2 import MatrixBasis
    from lf_experiments.metrics import sample_metrics
    from lf_experiments.models import activate_project
    from lf_experiments.run import PROJECT, atomic_json, file_hash
    from lf_experiments.sampling import SamplingConfig, draw_posterior
    from lf_experiments.training import make_builder, seed_all

    torch.set_num_threads(1)
    activate_project(PROJECT)
    dest = out / method / f"case_{case:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    result_path = dest / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if method == "source_only":
        checkpoint = raw / "fw/source/source.pt"
    else:
        checkpoint = raw / f"fw/formal/case_{case:03d}/seed_123/{method}/round_4.pt"
    seed = SEED_BASE + case + SEED_OFFSET[method]
    record = {"method": method, "case": case, "seed": seed, "rank_sample_count": 999,
              "checkpoint": str(checkpoint), "evaluation_beta": 1.0,
              "source_training_beta": 0.8 if method == "source_only" else 1.0, "new_training": False}
    if not checkpoint.exists():
        record.update(status="unavailable", reason="No final-round checkpoint: sequential training did not complete.")
        atomic_json(result_path, record)
        return record
    started = time.perf_counter()
    try:
        observations = raw / f"fw/observations/formal/case_{case:03d}"
        with np.load(observations / "observation.npz") as data:
            truth = data["theta"].copy()
            y = torch.as_tensor(data["y"][None], dtype=torch.float32)
        with np.load(observations / "first_round.npz") as data:
            theta = torch.from_numpy(data["theta"].copy())
            x = torch.from_numpy(data["x"].copy())
        seed_all(seed)
        net = make_builder("fw")(theta, x)
        with torch.serialization.safe_globals([MatrixBasis]):
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(payload.get("effective_state", payload.get("state")), strict=True)
        net.eval()
        seed_all(seed)
        samples, sampling = draw_posterior(net, y, 999, SamplingConfig(method="rejection", rejection_max_draws=20_000_000))
        assert samples.shape == (999, 3) and np.isfinite(samples).all() and np.all((samples >= 0) & (samples <= 1))
        assert sampling["iid"]
        metrics = sample_metrics(samples, truth, np.random.default_rng(seed + 10000))
        assert np.all(np.count_nonzero(samples == truth, axis=0) == 0)
        assert metrics["ranks"][:3] == np.count_nonzero(samples < truth, axis=0).tolist()
        np.save(dest / "samples.npy", samples)
        record.update(status="completed", sampling=sampling, metrics=metrics, truth=truth.tolist(),
                      checkpoint_sha256=file_hash(checkpoint),
                      observation_sha256=file_hash(observations / "observation.npz"))
    except Exception as exc:  # recorded, counted as excluded
        record.update(status="failed", error=str(exc), sampling=getattr(exc, "diagnostics", None),
                      traceback=traceback.format_exc())
    record["seconds"] = time.perf_counter() - started
    atomic_json(result_path, record)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--fw-root", type=Path, default=ROOT / "outputs" / "fw-paper-target-v2",
                        help="output root of `python -m lf_experiments.run --models fw --stage paper`")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "fw-sbc-resampled")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    tasks = [(m, case, args.fw_root, args.out) for case in range(100) for m in args.methods]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            print(f"{i}/{len(tasks)} {r['method']} case={r['case']:03d} {r['status']} {r.get('seconds', 0):.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
