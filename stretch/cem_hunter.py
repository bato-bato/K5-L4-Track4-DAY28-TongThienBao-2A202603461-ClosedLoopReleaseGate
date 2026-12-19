"""ST2 · Săn kịch bản thất bại hiếm của PercMLP_plus bằng Cross-Entropy Method (CEM) vs Monte Carlo."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib import sim  # noqa: E402
from starter.scenarios import min_ttc  # noqa: E402


def eval_point(v_init: float, gap_cut: float, extra_delay_s: float) -> dict:
    sc = {
        "v_init": float(v_init),
        "t_cut": 2.0,
        "gap_cut": float(gap_cut),
        "v_lead": 0.05,
        "gap_rear": 2.7,
    }
    ep = sim.run_episode("PercMLP_plus", sc, follower_mode="reactive", extra_delay_s=float(extra_delay_s))
    ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
    collided = bool(ep["collided"])
    is_failure = collided or (ttc < 0.4)
    # Hàm mục tiêu liên tục (càng nhỏ càng nguy hiểm) để CEM hội tụ mượt về vùng thất bại
    if collided:
        v_imp = float(ep["ego_speeds"][-1] - ep["lead_speeds"][-1]) if len(ep["ego_speeds"]) else float(v_init)
        severity = -1.0 - max(0.0, v_imp)
    else:
        severity = min(float(ttc), 10.0)
    return {
        "v_init": round(float(v_init), 4),
        "gap_cut": round(float(gap_cut), 4),
        "extra_delay_s": round(float(extra_delay_s), 4),
        "collided": collided,
        "min_ttc_s": 0.0 if collided else (999.0 if math.isinf(ttc) else round(float(ttc), 4)),
        "is_failure": is_failure,
        "severity": float(severity),
    }


def run_monte_carlo(bounds: np.ndarray, budget: int = 120, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    low, high = bounds[:, 0], bounds[:, 1]
    samples = rng.uniform(low, high, size=(budget, 3))
    records = [eval_point(*row) for row in samples]
    return summarize_run("Uniform Monte Carlo", records)


def run_cem(
    bounds: np.ndarray,
    budget: int = 120,
    n_iters: int = 6,
    elite_frac: float = 0.25,
    smooth_alpha: float = 0.7,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    low, high = bounds[:, 0], bounds[:, 1]
    pop_size = budget // n_iters
    n_elite = max(3, int(round(pop_size * elite_frac)))

    mean = 0.5 * (low + high)
    std = 0.35 * (high - low)
    min_std = 0.04 * (high - low)

    all_records = []
    iter_trace = []
    for it in range(n_iters):
        # Vòng đầu lấy mẫu rộng đều để khám phá toàn không gian, các vòng sau dùng phân phối chuẩn cắt gọn
        if it == 0:
            pop = rng.uniform(low, high, size=(pop_size, 3))
        else:
            pop = rng.normal(loc=mean, scale=std, size=(pop_size, 3))
            pop = np.clip(pop, low, high)

        batch = [eval_point(*row) for row in pop]
        all_records.extend(batch)

        severities = np.array([r["severity"] for r in batch])
        elite_idx = np.argsort(severities)[:n_elite]
        elites = pop[elite_idx]

        new_mean = np.mean(elites, axis=0)
        new_std = np.maximum(np.std(elites, axis=0), min_std)
        mean = smooth_alpha * new_mean + (1.0 - smooth_alpha) * mean
        std = smooth_alpha * new_std + (1.0 - smooth_alpha) * std

        iter_trace.append({
            "iter": it + 1,
            "failures_in_batch": sum(1 for r in batch if r["is_failure"]),
            "crashes_in_batch": sum(1 for r in batch if r["collided"]),
            "mean": [round(float(x), 4) for x in mean],
            "std": [round(float(x), 4) for x in std],
        })

    summary = summarize_run("Cross-Entropy Method (CEM)", all_records)
    summary["iter_trace"] = iter_trace
    summary["final_mean"] = [round(float(x), 4) for x in mean]
    return summary


def summarize_run(method: str, records: list[dict]) -> dict:
    failures = [r for r in records if r["is_failure"]]
    crashes = [r for r in records if r["collided"]]
    first_fail_eval = next((i + 1 for i, r in enumerate(records) if r["is_failure"]), None)
    first_crash_eval = next((i + 1 for i, r in enumerate(records) if r["collided"]), None)
    worst = min(records, key=lambda r: r["severity"])
    return {
        "method": method,
        "budget": len(records),
        "n_failures": len(failures),
        "failure_rate": round(len(failures) / len(records), 4),
        "n_crashes": len(crashes),
        "crash_rate": round(len(crashes) / len(records), 4),
        "first_failure_eval": first_fail_eval,
        "first_crash_eval": first_crash_eval,
        "worst_case": {
            "v_init": worst["v_init"],
            "gap_cut": worst["gap_cut"],
            "extra_delay_s": worst["extra_delay_s"],
            "collided": worst["collided"],
            "min_ttc_s": worst["min_ttc_s"],
        },
    }


def run_benchmark(domain_name: str, bounds: np.ndarray, n_seeds: int = 5, budget: int = 120) -> dict:
    mc_runs = [run_monte_carlo(bounds, budget=budget, seed=100 + s) for s in range(n_seeds)]
    cem_runs = [run_cem(bounds, budget=budget, seed=100 + s) for s in range(n_seeds)]

    mc_fail_mean = float(np.mean([r["n_failures"] for r in mc_runs]))
    cem_fail_mean = float(np.mean([r["n_failures"] for r in cem_runs]))
    mc_crash_mean = float(np.mean([r["n_crashes"] for r in mc_runs]))
    cem_crash_mean = float(np.mean([r["n_crashes"] for r in cem_runs]))

    # Kiểm tra trực tiếp mức nhạy của trục extra_delay_s tại tổ hợp nguy hiểm nhất
    worst_cem = min(cem_runs, key=lambda r: (not r["worst_case"]["collided"], r["worst_case"]["min_ttc_s"]))["worst_case"]
    delay_probe_vals = np.linspace(bounds[2, 0], bounds[2, 1], 5)
    delay_probe = [
        eval_point(worst_cem["v_init"], max(1.15, worst_cem["gap_cut"] + 0.25), float(d))
        for d in delay_probe_vals
    ]

    return {
        "domain": domain_name,
        "bounds": {
            "v_init": bounds[0].tolist(),
            "gap_cut": bounds[1].tolist(),
            "extra_delay_s": bounds[2].tolist(),
        },
        "budget": budget,
        "n_seeds": n_seeds,
        "mc_mean_failures": round(mc_fail_mean, 2),
        "cem_mean_failures": round(cem_fail_mean, 2),
        "failure_discovery_speedup": round(cem_fail_mean / mc_fail_mean, 2) if mc_fail_mean > 0 else None,
        "mc_mean_crashes": round(mc_crash_mean, 2),
        "cem_mean_crashes": round(cem_crash_mean, 2),
        "crash_discovery_speedup": round(cem_crash_mean / mc_crash_mean, 2) if mc_crash_mean > 0 else None,
        "example_seed0_mc": mc_runs[0],
        "example_seed0_cem": cem_runs[0],
        "delay_sensitivity_probe": [
            {"extra_delay_s": p["extra_delay_s"], "collided": p["collided"], "min_ttc_s": p["min_ttc_s"]}
            for p in delay_probe
        ],
    }


def main() -> None:
    # Miền 1: dải độ trễ chuẩn của bài lab (<= 0.20 s)
    bounds_std = np.array([
        [1.20, 2.20],   # v_init (m/s)
        [0.80, 3.20],   # gap_cut (m)
        [0.00, 0.20],   # extra_delay_s (s)
    ])
    # Miền 2: mở rộng dải độ trễ lên 0.80 s để khảo sát điểm gãy thật sự do trễ
    bounds_ext = np.array([
        [1.20, 2.20],   # v_init (m/s)
        [0.80, 3.20],   # gap_cut (m)
        [0.00, 0.80],   # extra_delay_s (s)
    ])

    res_std = run_benchmark("standard_delay_0_to_0.2s", bounds_std, n_seeds=5, budget=120)
    res_ext = run_benchmark("extended_delay_0_to_0.8s", bounds_ext, n_seeds=5, budget=120)

    payload = {"standard_domain": res_std, "extended_domain": res_ext}
    out_path = Path(__file__).resolve().parent / "st2_cem_hunter.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for tag, res in (("Miền chuẩn (delay 0–0.2 s)", res_std), ("Miền mở rộng (delay 0–0.8 s)", res_ext)):
        print(f"=== ST2 · {tag} (ngân sách 120 lượt, TB 5 seeds) ===")
        print(
            f"  Failures (crash hoặc min_ttc<0.4s): MC = {res['mc_mean_failures']:.2f}/120 "
            f"vs CEM = {res['cem_mean_failures']:.2f}/120 (gấp {res['failure_discovery_speedup']}x)"
        )
        print(
            f"  Crashes                           : MC = {res['mc_mean_crashes']:.2f}/120 "
            f"vs CEM = {res['cem_mean_crashes']:.2f}/120 (gấp {res['crash_discovery_speedup']}x)"
        )
        print(f"  CEM seed=100 final mean (v, gap, delay): {res['example_seed0_cem']['final_mean']}")
        print(f"  Worst case CEM seed=100: {res['example_seed0_cem']['worst_case']}")
        print(f"  Delay sensitivity probe: {res['delay_sensitivity_probe']}\n")


if __name__ == "__main__":
    main()
