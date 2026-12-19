"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import math
import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    eps = 1e-12
    rules = {
        "R1_replay_reproducible": bool(evidence["manifest_valid"]) and bool(evidence["replay_within_tol"]),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]) + eps,
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]) - eps,
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]) - eps,
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]) + eps,
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]) - eps,
    }
    failed_rules = [name for name, ok in rules.items() if not ok]
    passed_all = len(failed_rules) == 0

    is_rollback = (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"]) - eps
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"]) + eps
    )
    if is_rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"

    return {
        "passed_all": passed_all,
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    promoted = [
        name for name, rep in candidate_reports.items()
        if rep["gate"]["decision"] == "PROMOTE"
    ]
    blocked = [
        name for name, rep in candidate_reports.items()
        if rep["gate"]["decision"] != "PROMOTE"
    ]
    if promoted:
        max_w = max(float(candidate_reports[c]["closed_loop_wilson_low"]) for c in promoted)
        selected = min(
            c for c in promoted
            if abs(float(candidate_reports[c]["closed_loop_wilson_low"]) - max_w) <= 1e-12
        )
        action = "PROMOTE"
    else:
        selected = "keep_v1"
        action = "HOLD_ALL"

    return {
        "selected_candidate": selected,
        "action": action,
        "promoted_candidates": promoted,
        "blocked_candidates": blocked,
    }


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    ttc_grid = (0.8, 1.1, 1.4, 1.8, 2.4)
    brake_grid = (1.6, 2.0, 2.3)

    best: dict | None = None
    for ttc in ttc_grid:
        for brk in brake_grid:
            crashes = 0
            scores = []
            for sc in tuning_scenarios:
                ep = run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=float(ttc),
                    shield_brake=float(brk),
                )
                if bool(ep.get("collided", False)):
                    crashes += 1
                    scores.append(0.0)
                else:
                    prog = float(np.clip(ep.get("progress", 0.0), 0.0, 1.0))
                    stop_v = int(ep.get("stop_line_violations", 0))
                    near_m = int(ep.get("near_misses", 0))
                    hard_b = int(ep.get("hard_brakes", 0))
                    scores.append(prog * (0.7 ** stop_v) * (0.8 ** near_m) * (0.9 ** hard_b))

            n = len(tuning_scenarios)
            cr = float(crashes / n) if n else 0.0
            ms = float(np.mean(scores)) if scores else 0.0

            if best is None:
                is_better = True
            elif cr < best["tuning_collision_rate"] - 1e-9:
                is_better = True
            elif abs(cr - best["tuning_collision_rate"]) <= 1e-9 and ms > best["tuning_mean_score"] + 1e-9:
                is_better = True
            else:
                is_better = False

            if is_better:
                best = {
                    "shield_ttc_s": float(ttc),
                    "shield_brake": float(brk),
                    "tuning_collision_rate": cr,
                    "tuning_mean_score": ms,
                }

    assert best is not None
    return best


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    v_ego = float(obs["v_ego"])
    v_cruise = float(obs["v_cruise"])
    obs_gap = obs.get("obs_gap")
    obs_v_lead = obs.get("obs_v_lead")
    obs_age_s = max(0.0, float(obs.get("obs_age_s", 0.0)))
    est_delay_s = max(0.0, float(obs.get("est_delay_s", 0.10)))
    road_wet = bool(obs.get("road_wet", False))

    # Đường trống: bám nhanh tốc độ hành trình v_cruise (tránh phanh gắt nếu v_init > v_cruise)
    if obs_gap is None:
        a_free = 2.5 * (v_cruise - v_ego)
        return float(np.clip(a_free, -1.2, 1.0))

    gap_meas = float(obs_gap)
    v_lead = 0.0 if obs_v_lead is None else max(0.0, float(obs_v_lead))

    dt = 0.05
    tau = est_delay_s + dt
    brake_scale_soft = 0.65 if road_wet else 1.0
    brake_scale_emerg = 0.50 if road_wet else 1.0
    soft_cmd_limit = 2.20 if road_wet else 1.92

    # Bù tuổi khung cảm biến khi bị rớt khung (dự phòng vật cản có thể giảm tốc trong lúc mất khung)
    v_lead_age = 0.4 * v_lead if obs_age_s > 0.0 else v_lead
    gap_now = gap_meas - max(0.0, v_ego - v_lead_age) * obs_age_s
    v_close = max(0.0, v_ego - v_lead)
    gap_after_delay = gap_now - v_close * tau

    # Công thức động học kín: gia tốc phanh tối thiểu để đồng thời giữ gap > 0 và TTC >= t_safe
    def _req_decel(avail_gap: float, vc: float, t_safe: float) -> float:
        if vc <= 1e-4:
            return 0.0
        if avail_gap <= t_safe * vc:
            d_stop = (vc * vc) / (2.0 * max(avail_gap, 0.04))
            return max(d_stop, vc / max(t_safe, 0.2))
        disc = max(0.0, avail_gap * avail_gap - (t_safe * vc) ** 2)
        return (vc * vc) / (avail_gap + math.sqrt(disc))

    # 1. Phanh êm dưới ngưỡng hard_brake (-1.95 m/s²) nhưng vẫn giữ TTC > 0.70 s
    g_min_soft = 0.30 + 0.10 * v_lead + (0.14 if road_wet else 0.0) + 0.15 * obs_age_s
    t_safe_soft = 0.80 + (0.10 if road_wet else 0.0) + 0.15 * obs_age_s
    d_soft = _req_decel(gap_after_delay - g_min_soft, v_close, t_safe_soft)

    # Dự phòng người đi bộ đang di chuyển bỗng dừng đột ngột ở cự ly gần
    if v_lead > 0.05 and gap_now < 2.2:
        gap_sudden = gap_now - v_ego * tau - 0.12
        d_sudden_soft = _req_decel(gap_sudden, v_ego, 0.72)
        w = 0.85 if gap_now < 1.35 else 0.55
        d_soft = max(d_soft, w * d_sudden_soft)

    # 2. Phanh khẩn (vượt giới hạn êm tới -2.4) chỉ khi cần tránh va chạm hoặc suýt va (TTC < 0.70 s)
    gap_emerg_crash = gap_now - v_close * est_delay_s - (0.14 if road_wet else 0.08)
    d_crash = (v_close * v_close) / (2.0 * max(gap_emerg_crash, 0.04)) if v_close > 1e-4 else 0.0

    tau_nm = 0.45 * est_delay_s + dt
    gap_emerg_nm = gap_now - v_close * tau_nm - (0.10 if road_wet else 0.04)
    d_nm = _req_decel(gap_emerg_nm, v_close, 0.705 + (0.04 if road_wet else 0.0))

    d_emerg = max(d_crash, d_nm)
    if d_emerg / brake_scale_emerg > soft_cmd_limit:
        a_brake = -min(d_emerg / brake_scale_emerg, 2.4)
    else:
        a_brake = -min(d_soft / brake_scale_soft, soft_cmd_limit)

    # 3. Bám đuôi êm và điều khiển tốc độ hành trình (luôn bị chặn trong ngưỡng êm)
    desired_gap = 0.50 + (0.48 + 0.65 * tau) * v_ego + (0.20 if road_wet else 0.0)
    a_follow = float(np.clip(0.85 * (gap_now - desired_gap) - 0.90 * (v_ego - v_lead), -soft_cmd_limit, 1.0))
    a_free = float(np.clip(2.5 * (v_cruise - v_ego), -1.2, 1.0))

    a_cmd = min(a_free, a_follow, a_brake)

    if gap_now < 0.30 and v_ego > 0.05:
        a_cmd = -2.4

    return float(np.clip(a_cmd, -2.4, 1.0))
