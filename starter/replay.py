"""CP1 · Phát lại nhật ký (Log Replay): thẻ kê khai, so khớp có dung sai, trễ thời gian thực và kiểm toán lát cắt."""
from __future__ import annotations

import numpy as np

REQUIRED_MANIFEST_KEYS = ("run_id", "log_sha256", "code_commit", "model_sha256", "calib_id", "seed")


def realtime_drop_rate(latencies_ms: np.ndarray, budget_ms: float = 33.3) -> float:
    """Tính tỷ lệ khung hình bị rớt (vượt ngân sách chu kỳ thời gian thực, mặc định 33.3 ms ở 30 Hz).

    Lưu ý: độ trễ trung bình 27 ms có thể vẫn dưới 33.3 ms, nhưng các khung đông người
    vọt lên 42 ms vẫn bị rớt khung khi phát theo thời gian thực!
    Ví dụ: latencies_ms = [20.0, 25.0, 40.0, 22.0] -> 1/4 khung vượt 33.3 ms -> trả về 0.25.
    """
    lat = np.asarray(latencies_ms, dtype=float).ravel()
    if len(lat) == 0:
        return 0.0
    return float(np.mean(lat > float(budget_ms)))


def validate_manifest(manifest: dict) -> dict:
    """Kiểm tra thẻ kê khai lần chạy (run manifest) có đủ 6 trường bắt buộc trong REQUIRED_MANIFEST_KEYS.

    Một trường được coi là thiếu nếu không có trong `manifest`, có giá trị `None`, hoặc là chuỗi rỗng sau `.strip()`.
    Trả về `{"valid": bool, "missing": list[str]}` (danh sách `missing` giữ đúng thứ tự trong REQUIRED_MANIFEST_KEYS).
    """
    missing = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            missing.append(key)
            continue
        val = manifest[key]
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(key)
    return {"valid": len(missing) == 0, "missing": missing}


def compare_replay_outputs(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    atol: float = 1e-4,
) -> dict:
    """So khớp hai lần phát lại cùng nhật ký có dung sai số thực `atol`.

    Trả về dict:
        - "within_tol"     : bool (True nếu mọi phần tử đều có |new - ref| <= atol).
        - "max_abs_diff"   : float (sai khác tuyệt đối lớn nhất; 0.0 nếu mảng rỗng).
        - "mismatch_ratio" : float (tỷ lệ phần tử có |new - ref| > atol).
    Nếu hai mảng khác kích thước thì ném `ValueError`.
    """
    ref = np.asarray(ref_scores, dtype=float)
    new = np.asarray(new_scores, dtype=float)
    if ref.shape != new.shape:
        raise ValueError(f"Hai mảng khác kích thước: {ref.shape} vs {new.shape}")
    if ref.size == 0:
        return {"within_tol": True, "max_abs_diff": 0.0, "mismatch_ratio": 0.0}
    diffs = np.abs(new - ref)
    exceeded = ~(diffs <= float(atol))
    return {
        "within_tol": bool(not np.any(exceeded)),
        "max_abs_diff": float(np.max(diffs)),
        "mismatch_ratio": float(np.mean(exceeded)),
    }


def perception_slice_diff(
    v1_recalls: dict[str, float],
    v2_recalls: dict[str, float],
    max_regression: float = 0.02,
) -> dict:
    """So sánh Recall từng lát cắt khi chỉ đổi khối nhận thức trên kho log phát lại.

    Trả về dict:
        - "deltas"           : dict {slice_name: float(v2 - v1)} trên các khoá chung.
        - "min_delta"        : giá trị delta nhỏ nhất (tệ nhất) qua các lát cắt.
        - "regressed_slices" : danh sách tên lát cắt (sắp xếp chữ cái) bị tụt quá ngưỡng (`delta < -max_regression`).
        - "mean_delta"       : trung bình cộng các delta.
    """
    common = [k for k in v1_recalls if k in v2_recalls]
    deltas = {k: float(v2_recalls[k]) - float(v1_recalls[k]) for k in common}
    if not deltas:
        return {
            "deltas": {},
            "min_delta": 0.0,
            "regressed_slices": [],
            "mean_delta": 0.0,
        }
    vals = list(deltas.values())
    regressed = sorted(k for k, d in deltas.items() if d < -float(max_regression) - 1e-12)
    return {
        "deltas": deltas,
        "min_delta": float(min(vals)),
        "regressed_slices": regressed,
        "mean_delta": float(np.mean(vals)),
    }
