"""S7 Part 1: guided-sampling speed benchmark and equivalence check (decision 31). No training.

  python scripts/s7_sampling_bench.py -c config/amendment1.yaml -o generator.deterministic=false bench
  python scripts/s7_sampling_bench.py -c config/amendment1.yaml -o generator.deterministic=false verify --batch-size B --mode M

bench: 256 images (pool seed generator.sample.seed, balanced over classes), DDIM --steps, for every sampling batch
size in --batch-sizes: w = 1.0, and w = --guidance as one concatenated batch (2B) and as two separate passes (B, B).
Records seconds, images/s, peak allocated / reserved GPU memory (torch) and nvidia-smi memory.used (max over the
run, sampled every --smi-interval s) against the dedicated total. Writes logs/s7_sampling_bench.{md,jsonl}.

verify: 32 images (classes 0-8 round-robin, indices 0-3), w = --guidance. Compares the chosen setting with the S6
setting (batch 64, concat) and every image sampled alone (batch 1) with the same image inside the chosen batch:
max / mean absolute uint8 pixel difference and fraction of identical pixels. Writes logs/s7_sampling_verify.{md,json}.

The generator is final.pt (EMA) of --experiment-id, loaded and ledger-verified through generator.load_generator.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff.config import add_cli, load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import load_generator  # noqa: E402
from crcdiff.sampling import pool_plan, sample_items  # noqa: E402
from crcdiff.telemetry import gpu_sample  # noqa: E402


def smi_memory() -> tuple[float | None, float | None]:
    """(memory.used, memory.total) in MiB from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        used, total = (float(v) for v in out.split(","))
        return used, total
    except Exception:
        return None, None


class SmiMax:
    """Background max of nvidia-smi memory.used and GPU temperature during a timed run."""

    def __init__(self, interval: float):
        self.interval, self.max_used, self.max_temp, self._stop = interval, 0.0, None, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            s = gpu_sample()
            if isinstance(s.get("mem_used_mib"), float):
                self.max_used = max(self.max_used, s["mem_used_mib"])
            if isinstance(s.get("temp_c"), float):
                self.max_temp = s["temp_c"] if self.max_temp is None else max(self.max_temp, s["temp_c"])
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def run_once(model, g, items, steps, guidance, pool_seed, res, bs, mode):
    out = []
    sample_items(model, items, g, steps, guidance, pool_seed, res, bs, eta=g["sample"]["eta"], amp_dtype=g["amp_dtype"],
                 on_batch=lambda _c, imgs: out.append(imgs), guided_mode=mode)
    return torch.cat(out)


def compare(a, b) -> dict:
    d = (a.int() - b.int()).abs()
    return {"max_abs": int(d.max()), "mean_abs": round(float(d.float().mean()), 4),
            "frac_identical": round(float((d == 0).float().mean()), 4), "frac_gt16": round(float((d > 16).float().mean()), 6),
            "within_tolerance": bool(float(d.float().mean()) < 2.0 and float((d > 16).float().mean()) < 0.01)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["bench", "verify"])
    ap.add_argument("--epochs", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experiment-id", default="s5_ddpm_128px_e100_seed0")
    ap.add_argument("--n-images", type=int, default=256)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--batch-sizes", default="8,16,32,64")
    ap.add_argument("--batch-size", type=int, default=None, help="verify: chosen sampling batch size")
    ap.add_argument("--mode", default=None, help="verify: chosen guided-pass mode (concat | separate)")
    ap.add_argument("--smi-interval", type=float, default=2.0)
    ap.add_argument("--logs", default="logs")
    add_cli(ap)
    a = ap.parse_args()
    cfg = load_config(a.config, a.override)
    cfg["generator"]["epochs"], cfg["seed"] = a.epochs, a.seed
    g, res, k = cfg["generator"], cfg["image"]["resolution"], len(cfg["starc9"]["classes"])
    pool_seed = g["sample"]["seed"]
    dev = require_cuda()
    torch.set_num_threads(2)
    logs = ROOT / a.logs
    logs.mkdir(parents=True, exist_ok=True)
    model, gen_sha, _ = load_generator(cfg, a.experiment_id, ROOT, "ema")
    _, total_mib = smi_memory()

    if a.what == "bench":
        per_class = {c: a.n_images // k + (1 if c < a.n_images % k else 0) for c in range(k)}
        items = pool_plan(per_class)
        run_once(model, g, items[:8], 2, a.guidance, pool_seed, res, 8, "concat")  # warm-up (kernels, allocator)
        rows, jl = [], logs / "s7_sampling_bench.jsonl"
        for bs in [int(b) for b in a.batch_sizes.split(",")]:
            for w, mode in ((1.0, "single"), (a.guidance, "concat"), (a.guidance, "separate")):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize()
                with SmiMax(a.smi_interval) as smi:
                    t0 = time.time()
                    run_once(model, g, items, a.steps, w, pool_seed, res, bs, "concat" if mode == "single" else mode)
                    torch.cuda.synchronize()
                    sec = time.time() - t0
                row = {"batch_size": bs, "guidance": w, "mode": mode, "n": len(items), "steps": a.steps,
                       "seconds": round(sec, 1), "images_per_s": round(len(items) / sec, 2),
                       "s_per_image": round(sec / len(items), 4),
                       "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                       "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2),
                       "smi_used_max_mib": smi.max_used, "smi_total_mib": total_mib, "max_temp_c": smi.max_temp,
                       "shared_memory_suspected": bool(total_mib and (smi.max_used >= 0.97 * total_mib or
                                                       torch.cuda.max_memory_reserved(dev) / 2 ** 20 > total_mib)),
                       "generator_checkpoint_sha256": gen_sha}
                rows.append(row)
                with jl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        lines = [f"# S7 guided-sampling benchmark ({len(items)} images, DDIM {a.steps} steps, generator {gen_sha[:16]})", "",
                 "|batch|w|mode|seconds|img/s|s/img|peak alloc GiB|peak reserved GiB|smi used max / total MiB|shared?|max C|",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"|{r['batch_size']}|{r['guidance']:g}|{r['mode']}|{r['seconds']}|{r['images_per_s']}|"
                         f"{r['s_per_image']}|{r['peak_alloc_gib']}|{r['peak_reserved_gib']}|"
                         f"{r['smi_used_max_mib']:.0f} / {r['smi_total_mib']:.0f}|{'yes' if r['shared_memory_suspected'] else 'no'}|"
                         f"{r['max_temp_c']}|")
        (logs / "s7_sampling_bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    if a.batch_size is None or a.mode not in ("concat", "separate"):
        sys.exit("verify needs --batch-size and --mode concat|separate")
    items = [(i % k, i // k) for i in range(32)]
    s6 = run_once(model, g, items, a.steps, a.guidance, pool_seed, res, 64, "concat")
    chosen = run_once(model, g, items, a.steps, a.guidance, pool_seed, res, a.batch_size, a.mode)
    alone = torch.cat([run_once(model, g, [it], a.steps, a.guidance, pool_seed, res, 1, a.mode) for it in items])
    per_image = [compare(alone[i], chosen[i]) for i in range(len(items))]
    res_ = {"n": len(items), "steps": a.steps, "guidance": a.guidance, "pool_seed": pool_seed,
            "chosen": {"batch_size": a.batch_size, "mode": a.mode}, "s6_setting": {"batch_size": 64, "mode": "concat"},
            "chosen_vs_s6": compare(chosen, s6), "alone_vs_in_batch": compare(alone, chosen),
            "alone_vs_in_batch_worst_image_max_abs": max(p["max_abs"] for p in per_image),
            "alone_vs_in_batch_worst_image_mean_abs": max(p["mean_abs"] for p in per_image),
            "s6_alone_vs_in_batch": compare(alone, s6) if a.mode == "concat" else None,
            "generator_checkpoint_sha256": gen_sha}
    (logs / "s7_sampling_verify.json").write_text(json.dumps(res_, indent=1), encoding="utf-8")
    print(json.dumps(res_), flush=True)


if __name__ == "__main__":
    main()
