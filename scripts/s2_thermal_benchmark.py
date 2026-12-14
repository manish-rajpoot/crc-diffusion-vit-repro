"""S2 sustained thermal benchmark on synthetic tensors (GPU only, no data, nothing is saved as a model).

Phases run back to back so heat carries over. Each phase is KIND:RES:BS:MINUTES with KIND in
  unet_train   - training steps of the class-conditional UNet (forward+backward+AdamW)
  vit_train    - training steps of the randomly initialised ViT
  ddim_sample  - full DDIM sampling loops; reports COMPLETE images/s (all denoising steps)
                 and unet_fwd_img_per_s (= what S1 called unet_sample: one denoising forward).
Every --interval seconds one JSON line is appended: throughput in that window plus nvidia-smi
temperature, power, clocks and throttle flags. A summary JSON is written at the end.

Usage: python scripts/s2_thermal_benchmark.py --phases unet_train:128:16:12,vit_train:128:32:8,ddim_sample:128:64:5
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from crcdiff.config import load_config  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.models import build_unet, build_vit  # noqa: E402

SMI_FIELDS = [
    "temperature.gpu", "power.draw", "enforced.power.limit", "clocks.gr", "clocks.mem", "utilization.gpu",
    "memory.used", "clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.sw_power_cap", "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
]
SMI_KEYS = ["temp_c", "power_w", "power_limit_w", "clock_gr_mhz", "clock_mem_mhz", "util_pct", "mem_used_mib",
            "hw_thermal_slowdown", "sw_thermal_slowdown", "sw_power_cap", "hw_slowdown", "hw_power_brake"]


def smi():
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except Exception as e:  # sensors are best effort; the benchmark itself must not die
        return {"smi_error": str(e)[:80]}
    rec = {}
    for k, v in zip(SMI_KEYS, [x.strip() for x in out.split(",")]):
        try:
            rec[k] = float(v)
        except ValueError:
            rec[k] = v
    return rec


def power_plan():
    try:
        return subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"unknown ({e})"


def make_phase(kind, res, bs, cfg, ddim_steps, num_classes, dev):
    """Return step() -> number of UNet/ViT forward batches done by that call."""
    amp = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg["train"]["amp_dtype"]]
    x = torch.randn(bs, 3, res, res, device=dev)
    y = torch.randint(0, num_classes, (bs,), device=dev)
    if kind == "vit_train":
        m = build_vit(cfg["model"]["vit"], num_classes, res, seed=0).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

        def step():
            with torch.autocast("cuda", dtype=amp):
                loss = F.cross_entropy(m(x), y)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            return 1
        return step
    m = build_unet(cfg["model"]["unet"], num_classes, res, seed=0).to(dev)
    if kind == "unet_train":
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["train"]["lr"])

        def step():
            t = torch.randint(0, 1000, (bs,), device=dev)
            with torch.autocast("cuda", dtype=amp):
                loss = F.mse_loss(m(x, t, class_labels=y).sample.float(), x)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            return 1
        return step
    if kind == "ddim_sample":
        from diffusers import DDIMScheduler
        sched = DDIMScheduler(num_train_timesteps=1000)
        sched.set_timesteps(ddim_steps)
        m.eval()

        def step():  # one complete batch of images: ddim_steps denoising forwards
            img = torch.randn(bs, 3, res, res, device=dev)
            with torch.no_grad():
                for t in sched.timesteps:
                    with torch.autocast("cuda", dtype=amp):
                        eps = m(img, t, class_labels=y).sample
                    img = sched.step(eps.float(), t, img).prev_sample
            return ddim_steps
        return step
    raise SystemExit(f"unknown phase kind '{kind}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="unet_train:128:16:12,vit_train:128:32:8,ddim_sample:128:64:5")
    ap.add_argument("--ddim-steps", type=int, default=25)
    ap.add_argument("--num-classes", type=int, default=9)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--out", default="docs/s2_thermal.jsonl")
    ap.add_argument("--summary", default="docs/s2_thermal_summary.json")
    a = ap.parse_args()

    dev = require_cuda()
    cfg = load_config()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"event": "start", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "power_plan": power_plan(),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "phases": a.phases,
            "ddim_steps": a.ddim_steps, "data": "synthetic tensors (no data loading / CPU load)", "idle": smi()}
    f = out.open("w", encoding="utf-8")
    f.write(json.dumps(meta) + "\n"); f.flush()
    t_run = time.time()
    summary = {"meta": meta, "phases": []}

    for spec in a.phases.split(","):
        kind, res, bs, minutes = spec.split(":")
        res, bs, dur = int(res), int(bs), float(minutes) * 60
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        step = make_phase(kind, res, bs, cfg, a.ddim_steps, a.num_classes, dev)
        step(); torch.cuda.synchronize()  # warm-up (cudnn autotune, allocator)
        rows, t0 = [], time.time()
        tw, nw = t0, 0
        while time.time() - t0 < dur:
            nw += step()
            if time.time() - tw >= a.interval:
                torch.cuda.synchronize()
                now = time.time()
                fwd = nw * bs / (now - tw)
                row = {"event": "tick", "phase": kind, "res": res, "bs": bs, "t_run_s": round(now - t_run, 1),
                       "t_phase_s": round(now - t0, 1), "unet_fwd_img_per_s" if kind == "ddim_sample" else "img_per_s": round(fwd, 2)}
                if kind == "ddim_sample":
                    row["img_per_s"] = round(fwd / a.ddim_steps, 3)  # complete images
                row.update(smi())
                rows.append(row)
                f.write(json.dumps(row) + "\n"); f.flush()
                tw, nw = time.time(), 0
        torch.cuda.synchronize()
        if rows:
            n = max(1, min(6, len(rows) // 3))
            ips = [r["img_per_s"] for r in rows]
            first, last = sum(ips[:n]) / n, sum(ips[-n:]) / n
            temps = [r["temp_c"] for r in rows if isinstance(r.get("temp_c"), float)]
            pw = [r["power_w"] for r in rows if isinstance(r.get("power_w"), float)]
            clk = [r["clock_gr_mhz"] for r in rows if isinstance(r.get("clock_gr_mhz"), float)]
            flags = {k: sum(1 for r in rows if r.get(k) == "Active") for k in SMI_KEYS[7:]}
            s = {"phase": kind, "res": res, "bs": bs, "minutes": float(minutes), "ticks": len(rows),
                 "img_per_s_first": round(first, 2), "img_per_s_last": round(last, 2),
                 "img_per_s_min": min(ips), "img_per_s_mean": round(sum(ips) / len(ips), 2),
                 "drop_pct_first_to_last": round(100 * (first - last) / first, 1),
                 "temp_c_max": max(temps, default=None), "temp_c_last": temps[-1] if temps else None,
                 "power_w_mean": round(sum(pw) / len(pw), 1) if pw else None,
                 "clock_gr_mhz_min": min(clk, default=None), "clock_gr_mhz_max": max(clk, default=None),
                 "throttle_flag_active_ticks": flags,
                 "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if kind == "ddim_sample":
                s["ddim_steps"] = a.ddim_steps
                s["unet_fwd_img_per_s_mean"] = round(sum(r["unet_fwd_img_per_s"] for r in rows) / len(rows), 2)
            summary["phases"].append(s)
            f.write(json.dumps({"event": "phase_done", **s}) + "\n"); f.flush()
        del step
    summary["total_minutes"] = round((time.time() - t_run) / 60, 1)
    (ROOT / a.summary).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    f.write(json.dumps({"event": "done", "total_minutes": summary["total_minutes"]}) + "\n"); f.close()
    print("done", summary["total_minutes"], "min")


if __name__ == "__main__":
    main()
