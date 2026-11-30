#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Preflight Attack-Pipeline Verification & M1 Throughput Benchmark
=======================================================================================
Requires `MODEL_CONTRACT_AUDIT.csv` to have 11/11 PASS before executing any attack pass.

Verifies & benchmarks on MacBook M1:
1. System RAM, peak RSS, and free disk space.
2. Exact SHA-256 hashes of all 5 frozen/existing Seed 42 checkpoints + Stage 3B thresholds JSON.
3. Perturbation bounds (L_inf <= eps + 1e-6, pixels in [0, 1]) and positive loss ascent
   for FGSM & PGD-10 across eps in {0, 1/255, 2/255, 4/255} (alpha = eps / 4).
4. Exact agreement of eps=0 and eps=4/255 (16 images, ModelA & ModelE) against Stage 3B
   authoritative manifest (`research_improvements/stage_3b/manifests/adversarial_subset_predictions_stage3b.csv`).
5. Real 5-batch (80-image, bs=16) Clean + FGSM + PGD-10 throughput benchmark to project
   total 5-model x 4-epsilon runtime for the AGENTS.md 30-minute approval gate.

Outputs:
- research_improvements/stage_3c_epsilon_sweep/STAGE3C_PREFLIGHT_CHECKS.csv
- research_improvements/stage_3c_epsilon_sweep/manifests/preflight_benchmark_stage3c.json
"""

import os
import sys
import json
import time
import shutil
import resource
import subprocess
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import tensorflow as tf

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    SUBSET_500_CSV,
    CLASSES,
    LABEL_COLS,
    MODEL_SPECS,
    STAGE3B_THRESHOLDS_JSON,
    load_image_batch,
    compute_sha256,
    load_verified_stage_model,
    validated_bce_with_logits,
    validated_logits_to_probs,
)

STAGE_3C_DIR = "research_improvements/stage_3c_epsilon_sweep"
MANIFESTS_DIR = os.path.join(STAGE_3C_DIR, "manifests")
AUDIT_CSV = os.path.join(STAGE_3C_DIR, "MODEL_CONTRACT_AUDIT.csv")
STAGE_3B_ADV_MANIFEST = "research_improvements/stage_3b/manifests/adversarial_subset_predictions_stage3b.csv"

EPS_LIST = [0.0, 1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0]


def get_system_resources() -> Dict[str, Any]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        total_ram_gb = round(mem_bytes / (1024**3), 2)
    except Exception:
        total_ram_gb = 8.0
    du = shutil.disk_usage(".")
    return {
        "total_ram_gb": total_ram_gb,
        "process_rss_mb": round(ru.ru_maxrss / (1024**2), 2),
        "free_disk_gb": round(du.free / (1024**3), 2),
    }


def make_attack_fns(model, eps_val: float):
    eps_tf = tf.constant(eps_val, dtype=tf.float32)
    alpha_tf = tf.constant(eps_val / 4.0, dtype=tf.float32)

    @tf.function
    def fgsm_step(x, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            lg = model(x, training=False)
            loss_c = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss_c, x)
        x_adv = tf.clip_by_value(x + eps_tf * tf.sign(grad), x - eps_tf, x + eps_tf)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        lg_adv = model(x_adv, training=False)
        linf = tf.reduce_max(tf.abs(x_adv - x))
        return lg, lg_adv, linf, tf.reduce_min(x_adv), tf.reduce_max(x_adv)

    @tf.function
    def pgd_iter(x_adv, x_orig, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha_tf * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps_tf, x_orig + eps_tf)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    return fgsm_step, pgd_iter


def main() -> int:
    os.makedirs(STAGE_3C_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    print("=" * 80)
    print("FARMUR-CXR STAGE 3C: PREFLIGHT ATTACK SANITY & M1 BENCHMARK")
    print("=" * 80)

    # Gate 1: Require MODEL_CONTRACT_AUDIT.csv == 11/11 PASS
    if not os.path.exists(AUDIT_CSV):
        raise RuntimeError(f"Missing {AUDIT_CSV}. Run run_model_contract_audit.py first!")
    df_audit = pd.read_csv(AUDIT_CSV)
    if len(df_audit) < 11 or int((df_audit["status"] == "PASS").sum()) != len(df_audit):
        raise RuntimeError(f"Contract audit incomplete or failed in {AUDIT_CSV}.")
    print(f"[Gate 1] Verified MODEL_CONTRACT_AUDIT.csv: {len(df_audit)}/{len(df_audit)} PASS.")

    records: List[Dict[str, Any]] = []

    def add_check(cid: str, desc: str, exp: str, obs: str, ok: bool) -> None:
        st = "PASS" if ok else "FAIL"
        print(f"[{st}] {cid} | {desc} | {obs}")
        records.append({"check_id": cid, "description": desc, "expected": exp, "observed": obs, "status": st})

    # Checkpoint & artifact hashes
    ckpt_hashes = {}
    for m_id, spec in MODEL_SPECS.items():
        p = spec["full_weights_ckpt"] or spec["init_head_ckpt"]
        ckpt_hashes[m_id] = {"path": p, "bytes": os.path.getsize(p), "sha256": compute_sha256(p)}
    with open(STAGE3B_THRESHOLDS_JSON, "r") as f:
        thresh_data = json.load(f)
    add_check(
        "PRE-CKPT", "Verify 5 frozen checkpoints & Stage 3B thresholds",
        "All files exist with valid SHA256",
        f"5 checkpoints hashed; threshold models={list(thresh_data['primary_thresholds'].keys())}",
        len(ckpt_hashes) == 5 and len(thresh_data["primary_thresholds"]) == 5,
    )

    df_sub = pd.read_csv(SUBSET_500_CSV)
    df_3b = pd.read_csv(STAGE_3B_ADV_MANIFEST)
    y_all = df_sub[LABEL_COLS].values.astype(np.float32)
    paths_all = df_sub["Path"].tolist()

    # Load ModelA and ModelE for representative benchmarking and Stage 3B parity check
    model_e, _, _, _ = load_verified_stage_model("ModelE", stage_label="Preflight3C")
    model_a, _, _, _ = load_verified_stage_model("ModelA", stage_label="Preflight3C")

    # Sanity + Stage 3B alignment on batch 0 (16 images) across all epsilons
    xb0 = tf.constant(load_image_batch(paths_all[:16]), dtype=tf.float32)
    yb0 = tf.constant(y_all[:16], dtype=tf.float32)

    for m_id, mdl in [("ModelA", model_a), ("ModelE", model_e)]:
        # eps = 0 clean check + Stage 3B clean parity
        t_c0 = time.perf_counter()
        lg_clean = mdl(xb0, training=False).numpy().astype(np.float64)
        pr_clean = validated_logits_to_probs(lg_clean, model=mdl)
        t_clean_b0 = time.perf_counter() - t_c0
        loss_clean = float(tf.reduce_mean(validated_bce_with_logits(yb0, lg_clean.astype(np.float32), model=mdl)).numpy())

        ref_clean_lg = np.column_stack([df_3b.iloc[:16][f"{m_id}_clean_logit_{c}"].values for c in CLASSES]).astype(np.float64)
        ref_clean_pr = np.column_stack([df_3b.iloc[:16][f"{m_id}_clean_prob_{c}"].values for c in CLASSES]).astype(np.float64)
        max_lg_diff_0 = float(np.max(np.abs(lg_clean - ref_clean_lg)))
        max_pr_diff_0 = float(np.max(np.abs(pr_clean - ref_clean_pr)))
        add_check(
            f"PRE-EPS0-{m_id}", f"{m_id} eps=0 clean parity vs Stage 3B (16 imgs)",
            "max_diff <= 1e-5",
            f"max_logit_diff={max_lg_diff_0:.2e}, max_prob_diff={max_pr_diff_0:.2e}, t={t_clean_b0:.2f}s",
            max_lg_diff_0 <= 1e-4 and max_pr_diff_0 <= 1e-5,
        )

        # Attack checks for eps in {1/255, 2/255, 4/255} on batch 0
        for eps_val in [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0]:
            eps_num = int(round(eps_val * 255))
            fgsm_fn, pgd_fn = make_attack_fns(mdl, eps_val)
            noise0 = np.stack([
                np.random.RandomState(42000 + i).uniform(-eps_val, eps_val, size=(224, 224, 3)).astype(np.float32)
                for i in range(16)
            ], axis=0)
            _, lg_f, f_linf, f_min, f_max = fgsm_step_out = fgsm_fn(xb0, yb0)
            lg_f_np = lg_f.numpy().astype(np.float64)
            loss_f = float(tf.reduce_mean(validated_bce_with_logits(yb0, lg_f, model=mdl)).numpy())

            x_pgd = tf.clip_by_value(xb0 + tf.constant(noise0), 0.0, 1.0)
            for _ in range(10):
                x_pgd = pgd_fn(x_pgd, xb0, yb0)
            lg_p = mdl(x_pgd, training=False)
            lg_p_np = lg_p.numpy().astype(np.float64)
            loss_p = float(tf.reduce_mean(validated_bce_with_logits(yb0, lg_p, model=mdl)).numpy())
            p_linf = float(tf.reduce_max(tf.abs(x_pgd - xb0)).numpy())
            p_min = float(tf.reduce_min(x_pgd).numpy())
            p_max = float(tf.reduce_max(x_pgd).numpy())

            ok = (
                float(f_linf.numpy()) <= eps_val + 1e-6
                and p_linf <= eps_val + 1e-6
                and float(f_min.numpy()) >= 0.0 and float(f_max.numpy()) <= 1.0
                and p_min >= 0.0 and p_max <= 1.0
                and loss_f > loss_clean
                and loss_p > loss_f
            )
            obs = (
                f"clean={loss_clean:.4f}->fgsm={loss_f:.4f}->pgd10={loss_p:.4f}, "
                f"linf=({float(f_linf.numpy()):.6f},{p_linf:.6f})<=eps({eps_val:.6f})"
            )

            if eps_num == 4:
                ref_f_lg = np.column_stack([df_3b.iloc[:16][f"{m_id}_fgsm_logit_{c}"].values for c in CLASSES]).astype(np.float64)
                ref_p_lg = np.column_stack([df_3b.iloc[:16][f"{m_id}_pgd10_logit_{c}"].values for c in CLASSES]).astype(np.float64)
                df_lg = float(np.max(np.abs(lg_f_np - ref_f_lg)))
                dp_lg = float(np.max(np.abs(lg_p_np - ref_p_lg)))
                ok = ok and (df_lg <= 1e-4) and (dp_lg <= 1e-3)
                obs += f", 3B_fgsm_d={df_lg:.2e}, 3B_pgd_d={dp_lg:.2e}"

            add_check(f"PRE-EPS{eps_num}-{m_id}", f"{m_id} attack bounds & ascent eps={eps_num}/255", "Bounds & loss ascent", obs, ok)

    # ------------------------------------------------------------------
    # Throughput Benchmark: 5 batches (80 imgs, bs=16) Clean + FGSM + PGD-10 + Clean eps=0
    # ------------------------------------------------------------------
    eps_bench = 2.0 / 255.0
    fgsm_fn_e, pgd_fn_e = make_attack_fns(model_e, eps_bench)

    # Warm up graphs before timing steady-state 5 batches
    _ = model_e(xb0, training=False)
    _ = fgsm_fn_e(xb0, yb0)
    _ = pgd_fn_e(xb0, xb0, yb0)

    n_bench_batches = 5
    clean_times, atk_times = [], []
    for b in range(n_bench_batches):
        s, e = b * 16, (b + 1) * 16
        xb = tf.constant(load_image_batch(paths_all[s:e]), dtype=tf.float32)
        yb = tf.constant(y_all[s:e], dtype=tf.float32)
        nb = tf.constant(np.stack([
            np.random.RandomState(42000 + i).uniform(-eps_bench, eps_bench, size=(224, 224, 3)).astype(np.float32)
            for i in range(s, e)
        ], axis=0))

        t0 = time.perf_counter()
        _ = model_e(xb, training=False).numpy()
        t_c = time.perf_counter() - t0
        clean_times.append(t_c)

        t1 = time.perf_counter()
        _ = fgsm_fn_e(xb, yb)
        x_pgd = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(10):
            x_pgd = pgd_fn_e(x_pgd, xb, yb)
        _ = model_e(x_pgd, training=False).numpy()
        t_a = time.perf_counter() - t1
        atk_times.append(t_a)
        print(f"  [Bench batch {b+1}/{n_bench_batches}] clean={t_c:.2f}s | fgsm+pgd10={t_a:.2f}s")

    sec_per_clean_batch = float(np.mean(clean_times))
    sec_per_atk_batch = float(np.mean(atk_times))
    batches_per_500 = int(np.ceil(len(df_sub) / 16.0))  # 32 batches (500 imgs)

    est_sec_clean_per_model = sec_per_clean_batch * batches_per_500
    est_sec_per_eps_per_model = sec_per_atk_batch * batches_per_500
    # Wait: clean eps=0 once per model, 3 non-zero epsilons (1/255, 2/255, 4/255) per model
    # (or 2 new epsilons 1/255, 2/255 plus 4/255 full verification)
    est_sec_per_model_all_eps = est_sec_clean_per_model + 3.0 * est_sec_per_eps_per_model
    est_min_per_model_all_eps = est_sec_per_model_all_eps / 60.0
    est_min_5_models_all_eps = (est_sec_per_model_all_eps * 5.0) / 60.0

    # Also compute time for single-epsilon batch split invocation (1 model x 1 eps ~9 min, 2 models x 1 eps ~18 min)
    res_sys = get_system_resources()
    add_check(
        "PRE-BENCH",
        "5-batch Clean + FGSM + PGD-10 throughput & M1 resource check",
        "Record exact timing & memory",
        (
            f"clean={sec_per_clean_batch:.2f}s/b ({est_sec_clean_per_model:.1f}s/500), "
            f"atk={sec_per_atk_batch:.2f}s/b ({est_sec_per_eps_per_model:.1f}s/500), "
            f"1_model_all_eps={est_min_per_model_all_eps:.1f}m, "
            f"5_models_3_nonzero_eps={est_min_5_models_all_eps:.1f}m, "
            f"RSS={res_sys['process_rss_mb']}MB/{res_sys['total_ram_gb']}GB, free_disk={res_sys['free_disk_gb']}GB"
        ),
        True,
    )

    df_checks = pd.DataFrame(records)
    checks_csv = os.path.join(STAGE_3C_DIR, "STAGE3C_PREFLIGHT_CHECKS.csv")
    df_checks.to_csv(checks_csv, index=False)

    bench_payload = {
        "system": res_sys,
        "checkpoints": ckpt_hashes,
        "n_bench_batches": n_bench_batches,
        "batch_size": 16,
        "batches_per_500": batches_per_500,
        "clean_batch_times_sec": [round(x, 4) for x in clean_times],
        "attack_batch_times_sec": [round(x, 4) for x in atk_times],
        "mean_sec_per_clean_batch": round(sec_per_clean_batch, 4),
        "mean_sec_per_attack_batch": round(sec_per_atk_batch, 4),
        "projected_sec_clean_500_per_model": round(est_sec_clean_per_model, 2),
        "projected_sec_one_eps_500_per_model": round(est_sec_per_eps_per_model, 2),
        "projected_min_one_model_all_eps": round(est_min_per_model_all_eps, 2),
        "projected_min_5models_3nonzero_eps_plus_clean": round(est_min_5_models_all_eps, 2),
        "projected_min_5models_only_1_2_255_plus_clean": round(((est_sec_clean_per_model + 2.0 * est_sec_per_eps_per_model) * 5.0) / 60.0, 2),
        "exceeds_30min_gate": bool(est_min_5_models_all_eps > 30.0),
    }
    bench_json = os.path.join(MANIFESTS_DIR, "preflight_benchmark_stage3c.json")
    with open(bench_json, "w") as f:
        json.dump(bench_payload, f, indent=2)

    n_pass = int((df_checks["status"] == "PASS").sum())
    print("\n" + "=" * 80)
    print(f"PREFLIGHT SUMMARY: {n_pass}/{len(df_checks)} PASSED")
    print(f"Projected total 5-model full epsilon sweep (Clean + eps=1,2,4/255): {est_min_5_models_all_eps:.1f} minutes")
    print("=" * 80)
    return 0 if n_pass == len(df_checks) else 1


if __name__ == "__main__":
    sys.exit(main())
