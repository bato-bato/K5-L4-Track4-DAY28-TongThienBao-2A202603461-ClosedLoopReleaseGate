"""ST1 · So sánh khoảng tin cậy 95% giữa Wilson, Episode Bootstrap và Scene-Cluster Bootstrap."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib import sim  # noqa: E402
from lib.io import load_pack  # noqa: E402
from starter.diagnosis import scene_cluster_bootstrap_ci, wilson_interval  # noqa: E402


def episode_bootstrap_ci(
    ep_success: np.ndarray,
    n_boot: int = 2000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap độc lập theo từng lượt chạy (bỏ qua cấu trúc cụm cảnh)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    n = len(ep)
    idx = rng.integers(0, n, size=(n_boot, n))
    rates = np.mean(ep[idx], axis=1)
    lo, hi = np.percentile(rates, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return (float(lo), float(hi))


def intra_cluster_corr(values: np.ndarray, cluster_ids: np.ndarray) -> float:
    """Ước lượng hệ số tương quan nội cụm ICC(1) theo ANOVA một nhân tố."""
    y = np.asarray(values, dtype=float).ravel()
    cids = np.asarray(cluster_ids).ravel()
    uniq = np.unique(cids)
    k = len(uniq)
    n = len(y)
    if k <= 1 or n <= k:
        return 0.0
    grand_mean = float(np.mean(y))
    ss_between = 0.0
    ss_within = 0.0
    sizes = []
    for u in uniq:
        grp = y[cids == u]
        sizes.append(len(grp))
        m_u = float(np.mean(grp))
        ss_between += len(grp) * (m_u - grand_mean) ** 2
        ss_within += float(np.sum((grp - m_u) ** 2))
    msb = ss_between / (k - 1)
    msw = ss_within / (n - k)
    n0 = (n - sum(s * s for s in sizes) / n) / (k - 1)
    denom = msb + (n0 - 1.0) * msw
    return float((msb - msw) / denom) if denom > 1e-12 else 0.0


def evaluate_groupings(label: str, ep_success: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 2000, seed: int = 13) -> dict:
    k_succ = int(np.sum(ep_success))
    n_tot = len(ep_success)
    w_lo, w_hi = wilson_interval(k_succ, n_tot, z=1.96)
    e_lo, e_hi = episode_bootstrap_ci(ep_success, n_boot=n_boot, seed=seed)
    c_lo, c_hi = scene_cluster_bootstrap_ci(ep_success, cluster_ids, n_boot=n_boot, seed=seed)
    icc = intra_cluster_corr(ep_success, cluster_ids)
    w_width = w_hi - w_lo
    e_width = e_hi - e_lo
    c_width = c_hi - c_lo
    return {
        "label": label,
        "success_rate": round(float(k_succ / n_tot), 4),
        "n_episodes": n_tot,
        "n_clusters": int(len(np.unique(cluster_ids))),
        "icc": round(icc, 4),
        "wilson_95": [round(w_lo, 4), round(w_hi, 4)],
        "wilson_width": round(w_width, 4),
        "episode_boot_95": [round(e_lo, 4), round(e_hi, 4)],
        "episode_boot_width": round(e_width, 4),
        "cluster_boot_95": [round(c_lo, 4), round(c_hi, 4)],
        "cluster_boot_width": round(c_width, 4),
        "width_ratio_cluster_vs_episode": round(c_width / e_width, 3) if e_width > 1e-9 else None,
    }


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    S = pack.scenarios
    n = len(S["v_init"])
    sc_list = [
        {
            "v_init": float(S["v_init"][i]),
            "t_cut": float(S["t_cut"][i]),
            "gap_cut": float(S["gap_cut"][i]),
            "v_lead": float(S["v_lead"][i]),
            "gap_rear": float(S["gap_rear"][i]),
        }
        for i in range(n)
    ]

    configs = {
        "v1_SafeRule": ("SafeRule", S["v1_delay"], S["v1_missed"]),
        "v2_monolith": ("PercMLP", S["v2_delay"], S["v2_missed"]),
        "v2_dagger_only": ("PercMLP_plus", S["v2_delay"], S["v2_missed"]),
        "v2_staged_patch": ("PercMLP_plus", S["v2_patched_delay"], S["v2_patched_missed"]),
    }

    # 1. Dùng đúng cluster_id sẵn có trong scenarios.npz (15 cụm x 4 kịch bản, lát cắt trộn ngẫu nhiên)
    raw_clusters = S["cluster_id"]

    # 2. Nhóm 60 kịch bản thành 15 cụm theo cùng điều kiện cảnh (slice_id) — phản ánh đoạn phố 10 giây
    #    có cùng thời tiết / góc che khuất nên 4 cửa sổ liên tiếp tương quan mạnh
    slice_order = np.argsort(S["slice_id"], kind="mergesort")
    scene_grouped_clusters = np.empty(n, dtype=np.int64)
    for rank, orig_idx in enumerate(slice_order):
        scene_grouped_clusters[orig_idx] = rank // 4

    report = {"mshv": pack.meta.get("mshv"), "n_boot": 2000, "raw_clusters": [], "scene_correlated_clusters": []}
    for name, (planner, delays, missed) in configs.items():
        passes = np.array([
            sim.run_episode(planner, sc_list[i], det_detect_delay_s=float(delays[i]), det_missed=bool(missed[i]))["success"]
            for i in range(n)
        ], dtype=float)
        report["raw_clusters"].append(evaluate_groupings(name, passes, raw_clusters))
        report["scene_correlated_clusters"].append(evaluate_groupings(name, passes, scene_grouped_clusters))

    # 3. Kiểm chứng tỷ lệ bao phủ thực nghiệm (empirical coverage) trên mô phỏng 500 tập có 15 cụm tương quan
    rng = np.random.default_rng(2026)
    p_true = 0.75
    cov_wilson = cov_ep = cov_cl = 0
    n_trials = 300
    c_ids_sim = np.repeat(np.arange(15), 4)
    for trial in range(n_trials):
        # Mỗi cụm cảnh có xác suất thành công riêng vẽ từ Beta(1.5, 0.5) (trung bình = 0.75, tương quan nội cụm cao)
        cluster_ps = rng.beta(1.5, 0.5, size=15)
        ep_y = np.concatenate([rng.binomial(1, p_c, size=4) for p_c in cluster_ps]).astype(float)
        w_lo, w_hi = wilson_interval(int(np.sum(ep_y)), len(ep_y))
        e_lo, e_hi = episode_bootstrap_ci(ep_y, n_boot=400, seed=trial)
        c_lo, c_hi = scene_cluster_bootstrap_ci(ep_y, c_ids_sim, n_boot=400, seed=trial)
        cov_wilson += int(w_lo <= p_true <= w_hi)
        cov_ep += int(e_lo <= p_true <= e_hi)
        cov_cl += int(c_lo <= p_true <= c_hi)

    report["empirical_coverage_simulation"] = {
        "n_trials": n_trials,
        "nominal_confidence": 0.95,
        "true_mean": p_true,
        "cluster_dist": "Beta(1.5, 0.5), 15 clusters x 4 episodes",
        "wilson_coverage": round(cov_wilson / n_trials, 4),
        "episode_bootstrap_coverage": round(cov_ep / n_trials, 4),
        "scene_cluster_bootstrap_coverage": round(cov_cl / n_trials, 4),
    }

    out_path = Path(__file__).resolve().parent / "st1_cluster_bootstrap.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== ST1: 15 cụm nguyên bản (scenarios.npz, lát cắt trộn ngẫu nhiên) ===")
    for r in report["raw_clusters"]:
        print(
            f"{r['label']:16s} rate={r['success_rate']:.3f} ICC={r['icc']:+.3f} "
            f"Wilson={r['wilson_95']} (w={r['wilson_width']:.3f}) | "
            f"EpBoot={r['episode_boot_95']} (w={r['episode_boot_width']:.3f}) | "
            f"ClBoot={r['cluster_boot_95']} (w={r['cluster_boot_width']:.3f}) "
            f"ratio={r['width_ratio_cluster_vs_episode']}"
        )

    print("\n=== ST1: 15 cụm theo điều kiện cảnh tương quan (nhóm theo slice_id) ===")
    for r in report["scene_correlated_clusters"]:
        print(
            f"{r['label']:16s} rate={r['success_rate']:.3f} ICC={r['icc']:+.3f} "
            f"Wilson={r['wilson_95']} (w={r['wilson_width']:.3f}) | "
            f"EpBoot={r['episode_boot_95']} (w={r['episode_boot_width']:.3f}) | "
            f"ClBoot={r['cluster_boot_95']} (w={r['cluster_boot_width']:.3f}) "
            f"ratio={r['width_ratio_cluster_vs_episode']}"
        )

    cov = report["empirical_coverage_simulation"]
    print(
        f"\n=== Kiểm chứng độ phủ thực nghiệm 95% ({cov['n_trials']} lần lặp) ===\n"
        f"Wilson: {cov['wilson_coverage']*100:.1f}% | "
        f"Episode Bootstrap: {cov['episode_bootstrap_coverage']*100:.1f}% | "
        f"Scene-Cluster Bootstrap: {cov['scene_cluster_bootstrap_coverage']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
