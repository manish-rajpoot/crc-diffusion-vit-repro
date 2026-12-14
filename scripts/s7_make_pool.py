"""S7 Part 2: generate the nested synthetic pool in rounds (decisions 30-33). No training.

  python scripts/s7_make_pool.py -c config/amendment1.yaml -o generator.deterministic=false

Generator: final.pt (EMA) of --experiment-id, loaded and ledger-verified through generator.load_generator with the
generator's own config (-c/-o). The sampler settings (generator.sample.*) and the pool size (pool.*) come from
--pool-config (default config/s7_pool.yaml), applied on top of that config for sampling only, so the generator's
config hash is unchanged. Round r (1-based in all reports) holds per-class indices [1000 (r-1), 1000 r).

Storage (never committed): <pool.dir>/<pool_id>/roundRR/<c>_<CLASS>.npy (uint8 N x 3 x H x W) and manifest.json
(settings + per-shard path, SHA-256, class, index range). Resumable per shard: finished shards are verified by hash
and skipped. One GPU job (lock file).

Ledger: one ``benchmark`` row per finished round, an ``evaluation`` row after round 1 and after the last round
(label fidelity with confusion, FID vs real train and vs Stanford-small with same-n real-vs-real floors, and the
nearest-neighbour memorisation check; FID Inception through evaluation_tools only, flagged external), and a final
``benchmark`` pool row with the manifest hash. The sealed test role (TCGA) is never read.

Gates: after round 1 stop if label fidelity < --min-fidelity, any non-finite value, or thermal slowdown active in more
than --max-thermal-frac of a round (any round). Stop at once if the GPU stays above --max-temp for --hot-seconds.
Writes logs/s7_pool.md after every round and overwrites docs/handoff_S7.md when finished, stopped or failed.
"""
import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from crcdiff import checkpoint, ledger, pool  # noqa: E402
from crcdiff import evaluation_tools as et  # noqa: E402
from crcdiff.acquire import manifest_path  # noqa: E402
from crcdiff.config import add_cli, config_hash, load_config  # noqa: E402
from crcdiff.data import TEST_ROLE, load_tiles, rows_for_role  # noqa: E402
from crcdiff.device import require_cuda  # noqa: E402
from crcdiff.generator import completed_generator, load_generator  # noqa: E402
from crcdiff.manifest import read_manifest, sha256_file  # noqa: E402
from crcdiff.metrics import label_fidelity_report  # noqa: E402
from crcdiff.models import build_vit  # noqa: E402
from crcdiff.sampling import sample_items  # noqa: E402
from crcdiff.telemetry import Sampler  # noqa: E402
from crcdiff.train import _normaliser, experiment_paths, predict  # noqa: E402

FINISHED, STOPPED, FAILED = "FINISHED", "STOPPED", "FAILED"


class Stop(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason


def without(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c.pop("pool", None)
    c["generator"].pop("sample", None)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=100.0, help="configured total epochs of the generator run")
    ap.add_argument("--seed", type=int, default=0, help="generator training seed")
    ap.add_argument("--experiment-id", default="s5_ddpm_128px_e100_seed0", help="generator experiment ID")
    ap.add_argument("--pool-config", default="config/s7_pool.yaml")
    ap.add_argument("--rounds", type=int, default=None, help="override pool.rounds (smoke runs)")
    ap.add_argument("--per-round", type=int, default=None, help="override pool.per_class_per_round (smoke runs)")
    ap.add_argument("--classifier-id", default="s3_vit_b16_128px_classical_lr0.0001_seed0")
    ap.add_argument("--classifier-config", action="append", default=None)
    ap.add_argument("--fid-batch-size", type=int, default=200)
    ap.add_argument("--min-fidelity", type=float, default=0.55, help="round-1 gate (decision 32)")
    ap.add_argument("--max-thermal-frac", type=float, default=0.10)
    ap.add_argument("--max-temp", type=float, default=86.0)
    ap.add_argument("--hot-seconds", type=float, default=300.0)
    ap.add_argument("--telemetry-interval", type=float, default=15.0)
    ap.add_argument("--status", default="Fully executed")
    ap.add_argument("--tag", default="", help="suffix of the pool ID (smoke runs)")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--handoff", default="docs/handoff_S7.md")
    add_cli(ap)
    a = ap.parse_args()

    gcfg = load_config(a.config, a.override)  # the generator's training config (its hash finds the run)
    gcfg["generator"]["epochs"], gcfg["seed"] = a.epochs, a.seed
    pcfg = load_config(a.config + [str(ROOT / a.pool_config)], a.override)
    pcfg["generator"]["epochs"], pcfg["seed"] = a.epochs, a.seed
    if without(pcfg) != without(gcfg):
        sys.exit("the pool config may change only generator.sample.* and pool.*")
    s, pc = pcfg["generator"]["sample"], pcfg["pool"]
    rounds = a.rounds or pc["rounds"]
    per_round = a.per_round or pc["per_class_per_round"]
    classes, res = pcfg["starc9"]["classes"], pcfg["image"]["resolution"]
    k, gen_id = len(classes), a.experiment_id
    gen_chash, pool_chash = config_hash(gcfg), config_hash(pcfg)
    run = completed_generator(gcfg, gen_id, ROOT)
    if run is None:
        sys.exit(f"{gen_id}: no completed generator run with config hash {gen_chash} in the ledger")
    gen_sha = run["final_checkpoint_sha256"]
    pool_id = f"s7_pool_{gen_id}_ddim{s['steps']}_w{s['guidance_scale']:g}_seed{s['seed']}" + (f"_{a.tag}" if a.tag else "")
    pool_rel = f"{pc['dir']}/{pool_id}"
    mfile = ROOT / pool_rel / pool.MANIFEST_NAME
    out_ledger = Path(a.ledger) if a.ledger else experiment_paths(gcfg, gen_id, ROOT)["ledger"]
    logs = ROOT / a.logs
    logs.mkdir(parents=True, exist_ok=True)
    log_path, md_path = logs / f"s7_pool{'_' + a.tag if a.tag else ''}.log", logs / f"s7_pool{'_' + a.tag if a.tag else ''}.md"
    settings = {"pool_id": pool_id, "generator_experiment_id": gen_id, "generator_checkpoint": "final.pt (EMA)",
                "generator_checkpoint_sha256": gen_sha, "generator_config_hash": gen_chash, "pool_config_hash": pool_chash,
                "sampler": s["sampler"], "steps": s["steps"], "guidance": s["guidance_scale"], "eta": s["eta"],
                "pool_seed": s["seed"], "sample_batch_size": s["batch_size"], "guided_mode": s["guided_mode"],
                "amp_dtype": pcfg["generator"]["amp_dtype"], "resolution": res, "classes": classes,
                "rounds": rounds, "per_class_per_round": per_round,
                "image_seed": "sampling.image_seed(pool_seed, class, index) = first 7 bytes of SHA-256('crcdiff-pool:{pool_seed}:{class}:{index}')",
                "storage": "uint8 .npy N x 3 x H x W, allow_pickle=False"}
    cfg_args = " ".join([f"-c {c}" for c in a.config] + [f"-o {o}" for o in a.override])
    resume_cmd = f".venv/Scripts/python.exe scripts/s7_make_pool.py {cfg_args}" + (
        f" --pool-config {a.pool_config}" if a.pool_config != "config/s7_pool.yaml" else "") + (
        f" --rounds {a.rounds}" if a.rounds else "") + (f" --per-round {a.per_round}" if a.per_round else "") + (
        f" --tag {a.tag}" if a.tag else "") + (f" --ledger {a.ledger}" if a.ledger else "") + (
        f" --status {a.status!r}" if a.status != "Fully executed" else "")
    started, t_start = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()

    def note(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def rows(kind, eid):
        return [r for r in ledger.read(out_ledger, kind=kind) if r.get("experiment_id") == eid
                and r.get("generator_checkpoint_sha256") == gen_sha and r.get("pool_settings") == settings]

    def round_id(r):
        return f"{pool_id}_round{r + 1:02d}"

    def eval_id(r):
        return f"{pool_id}_eval_rounds01-{r + 1:02d}"

    state = {"round_rows": {}, "evals": {}, "final": None}

    def refresh():
        for r in range(rounds):
            rr = rows("benchmark", round_id(r))
            if rr:
                state["round_rows"][r] = rr[-1]
            ev = rows("evaluation", eval_id(r))
            if ev:
                state["evals"][r] = ev[-1]
        fr = rows("benchmark", pool_id)
        state["final"] = fr[-1] if fr else None

    # ---- reports ----------------------------------------------------------------------------------------------------
    def round_table():
        out = ["|round|images|seconds|s/img|max GPU C|thermal frac|thermal flag|", "|---|---|---|---|---|---|---|"]
        for r in sorted(state["round_rows"]):
            m = state["round_rows"][r]["metrics"]
            tf = m["telemetry"]["thermal_slowdown_frac"]
            flag = "-" if tf is None else ("yes" if tf > a.max_thermal_frac else "no")
            spi = "-" if m["s_per_image"] is None else f"{m['s_per_image']:.3f}"
            resumed = f" ({m['shards_resumed']} shards resumed)" if m.get("shards_resumed") else ""
            out.append(f"|{r + 1}|{m['images']}{resumed}|{m['sampling_seconds']:.0f}|{spi}|"
                       f"{m['telemetry']['max_temp_c']}|{tf}|{flag}|")
        return out

    def eval_table(r):
        m = state["evals"][r]["metrics"]
        lf, f, mem = m["label_fidelity"], m["fid_summary"], m["memorisation"]
        out = [f"Rounds 1-{r + 1}: n = {m['n']}; label fidelity {lf['accuracy']:.3f} (real-trained classifier).",
               "", "|class|" + "|".join(classes) + "|", "|---|" + "---|" * k,
               "|fidelity|" + "|".join(f"{lf['per_class_accuracy'][c]:.2f}" for c in classes) + "|", "",
               "|FID|value|n syn / n real|", "|---|---|---|"]
        for key, v in f.items():
            out.append(f"|{key}|{v['fid']:.2f}|{v['n_a']} / {v['n_b']}|")
        out += ["", f"Memorisation (n = {mem['n_synthetic']} vs {mem['n_real_heldout']} held-out real): median NN "
                    f"syn/real {mem['median_nn_dist_synthetic_to_train']:.2f}/{mem['median_nn_dist_real_heldout_to_train']:.2f}, "
                    f"<p1 {mem['frac_synthetic_below_real_p01']:.4f} (expected 0.01). All finite: {m['all_finite']}."]
        return out

    def write_md():
        lines = [f"# S7 pool `{pool_id}`", "", f"Generator `{gen_id}` final.pt EMA {gen_sha[:16]}; DDIM {s['steps']} steps, "
                 f"w {s['guidance_scale']:g}, eta {s['eta']:g}, pool seed {s['seed']}, sample batch {s['batch_size']} "
                 f"({s['guided_mode']}); {rounds} rounds x {per_round} per class. Updated {time.strftime('%Y-%m-%d %H:%M:%S')}.",
                 "", *round_table(), ""]
        for r in sorted(state["evals"]):
            lines += [f"## Evaluation after round {r + 1}", "", *eval_table(r), ""]
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_handoff(status, reason):
        try:
            v = ledger.verify_chain(out_ledger)
            chain = f"verify_chain PASS, {v['rows']} rows, head `{v['head_hash']}`"
        except Exception as e:
            chain = f"verify_chain FAILED: {e}"
        total = sum(state["round_rows"][r]["metrics"]["seconds"] for r in state["round_rows"]) + sum(
            state["evals"][r]["metrics"]["seconds"] for r in state["evals"])
        mh = state["final"]["manifest_hashes"]["synthetic_pool"] if state["final"] else None
        lines = ["# Handoff S7 (final; written by scripts/s7_make_pool.py)", "",
                 f"**STATUS: {status}**" + (f" - {reason}" if reason else ""), "",
                 f"Pool `{pool_id}`: {len(state['round_rows'])}/{rounds} rounds, started {started}, ended "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}. Generator final.pt EMA `{gen_sha[:16]}`, DDIM {s['steps']}, "
                 f"w {s['guidance_scale']:g}, batch {s['batch_size']} ({s['guided_mode']}).", "", *round_table(), ""]
        for r in sorted(state["evals"]):
            lines += [f"**Evaluation after round {r + 1}**", "", *eval_table(r), ""]
        lines += [f"**Pool manifest hash:** `{mh}`" if mh else "**Pool manifest hash:** - (pool not finished)",
                  f"**Total time** (rounds + evaluations, summed over runs): {total / 3600:.2f} h. **Ledger:** {chain}.", "",
                  f"**Resume:** `{resume_cmd}`", "", "**Open questions**",
                  "1. Review the final pool (per-class fidelity, FID, memorisation) before the classifier arms.",
                  "2. Per-round and per-class details: `logs/s7_pool.md` and the ledger rows."]
        p = ROOT / a.handoff
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- GPU work ---------------------------------------------------------------------------------------------------
    ctx = {}

    def generator():
        if "model" not in ctx:
            model, sha, _ = load_generator(gcfg, gen_id, ROOT, "ema")
            assert sha == gen_sha
            ctx["model"] = model
        return ctx["model"]

    def thermal_guard(tel):
        n_hot = max(1, int(a.hot_seconds / a.telemetry_interval))

        def check():
            temps = [x.get("temp_c") for x in list(tel.samples)[-n_hot:]]
            if len(temps) == n_hot and all(isinstance(t, float) and t > a.max_temp for t in temps):
                raise Stop(STOPPED, f"thermal: GPU above {a.max_temp:g} C for {a.hot_seconds:g} s (last {temps[-1]:g} C)")
        return check

    def make_round(r, done, manifest_shards):
        dev = require_cuda()
        model = generator()
        torch.cuda.reset_peak_memory_stats(dev)
        t0, fresh, sample_s = time.time(), 0, 0.0
        with Sampler(interval=a.telemetry_interval) as tel:
            check = thermal_guard(tel)
            for c in range(k):
                if (r, c) in done:
                    continue
                items = pool.round_items(r, per_round, c)
                outs = []

                def on_batch(_chunk, imgs):
                    outs.append(imgs)
                    check()

                ts = time.time()
                sample_items(model, items, pcfg["generator"], s["steps"], s["guidance_scale"], s["seed"], res,
                             s["batch_size"], eta=s["eta"], amp_dtype=pcfg["generator"]["amp_dtype"], on_batch=on_batch,
                             guided_mode=s["guided_mode"])
                imgs = torch.cat(outs)
                torch.cuda.synchronize()
                sample_s += time.time() - ts
                rel = pool.shard_relpath(pool_rel, r, c, classes[c])
                sha = pool.save_shard(ROOT, rel, imgs.cpu().numpy())  # host copy for storage only
                entry = {"path": rel, "sha256": sha, "round": r + 1, "class": c, "class_name": classes[c],
                         "index_start": items[0][1], "index_end": items[-1][1] + 1, "n": len(items)}
                manifest_shards[(r, c)] = {**entry, "round": r}
                pool.write_manifest(mfile, settings, [{**e, "round": e["round"] + 1} for e in manifest_shards.values()])
                done[(r, c)] = manifest_shards[(r, c)]
                fresh += 1
                note(f"round {r + 1} class {classes[c]}: {len(items)} images in {time.time() - ts:.0f} s, shard {sha[:16]}")
            smp = list(tel.samples)
        n_img = fresh * per_round
        tsum = pool.telemetry_summary(smp)
        metrics = {"round": r + 1, "images": k * per_round, "images_this_run": n_img, "shards_resumed": k - fresh,
                   "sampling_seconds": round(sample_s, 1), "seconds": round(time.time() - t0, 1),
                   "s_per_image": round(sample_s / n_img, 4) if n_img else None,
                   "telemetry": tsum, "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                   "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2),
                   "shards": {classes[c]: done[(r, c)]["sha256"] for c in range(k)}}
        ledger.append(out_ledger, {
            "experiment_id": round_id(r), "status": a.status, "config_hash": pool_chash,
            "generator_config_hash": gen_chash, "manifest_hashes": {"starc9": sha256_file(manifest_path(pcfg, ["train", "val", "test"], ROOT)),
                                                                    "synthetic_pool_partial": sha256_file(mfile)},
            "metrics": metrics, "generator_experiment_id": gen_id, "generator_checkpoint_sha256": gen_sha,
            "pool_settings": settings, "pool_manifest": (Path(pool_rel) / pool.MANIFEST_NAME).as_posix(),
            "test_evaluated": False, **ledger.git_state(ROOT)}, kind="benchmark")
        refresh()
        note(f"round {r + 1} done: {json.dumps({k_: metrics[k_] for k_ in ('sampling_seconds', 's_per_image', 'peak_reserved_gib')})} "
             f"telemetry {json.dumps(tsum)}")
        tf = tsum["thermal_slowdown_frac"]
        if fresh and tf is not None and tf > a.max_thermal_frac:
            raise Stop(STOPPED, f"thermal slowdown active in {tf:.0%} of round {r + 1} (limit {a.max_thermal_frac:.0%})")

    def evaluate(r, done):
        dev = require_cuda()
        ctx.pop("model", None)
        torch.cuda.empty_cache()
        t0 = time.time()
        eval_role = pcfg["train"]["eval_role"]
        assert eval_role != TEST_ROLE and pcfg["starc9"]["roles"][eval_role] == "stanford_small"
        mpath = manifest_path(pcfg, ["train", "val", "test"], ROOT)
        mrows = read_manifest(mpath)
        train_rows, val_rows = rows_for_role(mrows, "train"), rows_for_role(mrows, eval_role)
        assert {x["role"] for x in train_rows} == {"train"} and {x["role"] for x in val_rows} == {eval_role}
        ccfg = load_config(a.classifier_config or [ROOT / "config" / "amendment1.yaml", ROOT / "config" / "baselines_s3.yaml"])
        cpaths = experiment_paths(ccfg, a.classifier_id, ROOT)
        cruns = [x for x in ledger.read(cpaths["ledger"], kind="run") if x["experiment_id"] == a.classifier_id]
        if not cruns:
            raise Stop(FAILED, f"{a.classifier_id}: no run row in the ledger")
        crun = cruns[-1]
        cck = checkpoint.load_checkpoint(cpaths["best"], experiment_id=a.classifier_id, config_hash=crun["config_hash"],
                                         ledger_path=cpaths["ledger"])
        if cck["sha256"] != crun["checkpoint_sha256"]:
            raise Stop(FAILED, "best.pt is not the checkpoint recorded by the classifier's run row")
        clf = build_vit(ccfg["model"]["vit"], k, ccfg["image"]["resolution"], ccfg["seed"])
        checkpoint.restore(clf, cck["state"]["model"])
        clf.to(dev).eval()
        norm = _normaliser(cck["state"]["mean"], cck["state"]["std"], dev)
        inc, fid_net = et.inception()
        f_train = et.features(inc, load_tiles(train_rows, ROOT)[0], a.fid_batch_size)
        f_val = et.features(inc, load_tiles(val_rows, ROOT)[0], a.fid_batch_size)
        ref = pcfg["starc9"]["roles"][eval_role]
        ys, preds, feats = [], [], []
        for rr in range(r + 1):
            for c in range(k):
                x = torch.from_numpy(pool.load_shard(ROOT, done[(rr, c)])).to(dev)
                preds.append(predict(clf, x, norm, ccfg["train"]["eval_batch_size"], ccfg["train"]["amp_dtype"]).argmax(1))
                feats.append(et.features(inc, x, a.fid_batch_size))
                ys += [c] * len(x)
                del x
        pred, f_syn = torch.cat(preds), torch.cat(feats)
        lf = {**label_fidelity_report(ys, pred.tolist(), classes), "classifier_experiment_id": a.classifier_id,
              "classifier_checkpoint_sha256": cck["sha256"], "classifier_best_step": crun["metrics"]["best_step"]}
        n = len(f_syn)
        fid = {"synthetic_vs_real_train": et.fid_from_features(f_syn, f_train),
               f"synthetic_vs_real_{ref}": et.fid_from_features(f_syn, f_val),
               f"reference_real_train_vs_real_{ref}": et.fid_from_features(f_train, f_val)}
        n_same = min(n, len(f_val), len(f_train))
        if n_same < n:  # the synthetic set is larger than the real sets: also report a seeded synthetic subsample
            sub = et.same_n_subsample(n, n_same, 0, f_syn.device)
            f_syn_same = f_syn[sub]
            fid[f"synthetic_subsample_{n_same}_vs_real_train"] = {**et.fid_from_features(f_syn_same, f_train), "subsample_seed": 0}
            fid[f"synthetic_subsample_{n_same}_vs_real_{ref}"] = {**et.fid_from_features(f_syn_same, f_val), "subsample_seed": 0}
        else:
            f_syn_same = f_syn
        iv = et.same_n_subsample(len(f_val), n_same, 0, f_val.device)
        it = et.same_n_subsample(len(f_train), n_same, 0, f_train.device)
        fid[f"reference_real_{ref}_same_n_vs_real_train"] = {**et.fid_from_features(f_val[iv], f_train), "subsample_seed": 0}
        fid[f"reference_real_train_same_n_vs_real_{ref}"] = {**et.fid_from_features(f_train[it], f_val), "subsample_seed": 0}
        mem = et.memorisation_check(f_syn_same, f_val[iv], f_train)
        finite = pool.all_finite([v["fid"] for v in fid.values()] + [lf["accuracy"]] + [
            v for v in mem.values() if isinstance(v, float)])
        metrics = {"n": n, "rounds": list(range(1, r + 2)), "label_fidelity": lf, "fid_summary": fid, "memorisation": mem,
                   "all_finite": finite, "seconds": round(time.time() - t0, 1)}
        ledger.append(out_ledger, {
            "experiment_id": eval_id(r), "status": a.status, "config_hash": pool_chash, "generator_config_hash": gen_chash,
            "manifest_hashes": {"starc9": sha256_file(mpath), "synthetic_pool_partial": sha256_file(mfile)},
            "metrics": metrics, "generator_experiment_id": gen_id, "generator_checkpoint_sha256": gen_sha,
            "pool_settings": settings, "reference_set": ref, "evaluation_network": fid_net,
            "external_evaluation_tool": True, "test_evaluated": False, **ledger.git_state(ROOT)}, kind="evaluation")
        del clf, inc, f_train, f_val, f_syn, cck
        torch.cuda.empty_cache()
        refresh()
        note(f"evaluation rounds 1-{r + 1}: label fidelity {lf['accuracy']:.3f}, FID train "
             f"{fid['synthetic_vs_real_train']['fid']:.2f}, FID {ref} {fid[f'synthetic_vs_real_{ref}']['fid']:.2f}, "
             f"<p1 {mem['frac_synthetic_below_real_p01']:.4f}, finite {finite}, {metrics['seconds']:.0f} s")
        if not finite:
            raise Stop(STOPPED, f"non-finite value in the evaluation after round {r + 1}")
        if r == 0 and lf["accuracy"] < a.min_fidelity:
            raise Stop(STOPPED, f"round-1 gate: label fidelity {lf['accuracy']:.3f} < {a.min_fidelity}")

    status, reason = FINISHED, ""
    try:
        with ledger._locked(logs / f"s7_pool{'_' + a.tag if a.tag else ''}", timeout=2):
            note(f"start {pool_id}: {rounds} rounds x {per_round} per class, pool config {pool_chash}, generator config {gen_chash}")
            refresh()
            shards = pool.verified_shards(pool.read_manifest(mfile), ROOT, settings)
            done = {(e["round"] - 1, e["class"]): {**e, "round": e["round"] - 1} for e in shards.values()}
            for r in range(rounds):
                if r not in state["round_rows"]:
                    make_round(r, done, dict(done))
                if (r == 0 or r == rounds - 1) and r not in state["evals"]:
                    evaluate(r, done)
                elif r in state["evals"]:
                    ev = state["evals"][r]["metrics"]
                    if r == 0 and (ev["label_fidelity"]["accuracy"] < a.min_fidelity or not ev["all_finite"]):
                        raise Stop(STOPPED, "round-1 gate failed (ledger row); not continuing")
                write_md()
            if state["final"] is None:
                msha = sha256_file(mfile)
                ledger.append(out_ledger, {
                    "experiment_id": pool_id, "status": a.status, "config_hash": pool_chash, "generator_config_hash": gen_chash,
                    "manifest_hashes": {"starc9": sha256_file(manifest_path(pcfg, ["train", "val", "test"], ROOT)),
                                        "synthetic_pool": msha},
                    "metrics": {"images": rounds * per_round * k, "per_class": rounds * per_round, "rounds": rounds,
                                "sampling_seconds": round(sum(state["round_rows"][r]["metrics"]["sampling_seconds"]
                                                              for r in range(rounds)), 1)},
                    "generator_experiment_id": gen_id, "generator_checkpoint_sha256": gen_sha, "pool_settings": settings,
                    "pool_manifest": (Path(pool_rel) / pool.MANIFEST_NAME).as_posix(), "test_evaluated": False,
                    **ledger.git_state(ROOT)}, kind="benchmark")
                refresh()
            note(f"pool finished, manifest {state['final']['manifest_hashes']['synthetic_pool']}")
    except TimeoutError:
        print("another s7_make_pool.py is already running (lock); not started")
        sys.exit(2)
    except Stop as e:
        status, reason = e.status, e.reason
    except Exception as e:
        status, reason = FAILED, f"{type(e).__name__}: {e}"
        note(traceback.format_exc())
    try:
        write_md()
    except Exception as e:
        note(f"could not write {md_path.name}: {e}")
    write_handoff(status, reason)
    note(f"end: {status} {reason} (total {time.time() - t_start:.0f} s this run). Resume: {resume_cmd}")
    sys.exit(0 if status == FINISHED else 1)


if __name__ == "__main__":
    main()
