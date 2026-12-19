# Báo cáo phần mở rộng (Stretch · ST1 & ST2) · Lab Day 28 (`t4d28`)

- **MSHV:** 2A202603461
- **Họ và tên:** Tống Thiện Bảo
- **Lớp:** L4

---

## ST1 (+5 điểm) · Khoảng tin cậy Scene-Cluster Bootstrap so với Episode Bootstrap & Wilson

### Thiết kế thực nghiệm (`stretch/cluster_bootstrap.py`)

Trên 60 kịch bản trong `data/my_data/scenarios.npz` (4 cấu hình: `v1_SafeRule`, `v2_monolith`, `v2_dagger_only`, `v2_staged_patch`), mình so sánh độ rộng khoảng tin cậy 95 % (`n_boot = 2000`, `seed = 13`) theo 3 phương pháp:
1. **Wilson CI 95 %** (giả định 60 lượt chạy độc lập nhị thức).
2. **Episode Bootstrap 95 %** (lấy mẫu lại độc lập từng lượt chạy).
3. **Scene-Cluster Bootstrap 95 %** (tái sử dụng `scene_cluster_bootstrap_ci` ở CP4, lấy mẫu lại cả 15 cụm cảnh có hoàn lại).

Để thấy rõ vai trò của tương quan nội cụm (*Intra-Cluster Correlation*, `ICC`), mình chạy song song hai cách phân cụm 60 kịch bản thành 15 cụm (4 lượt/cụm):
- **Phân cụm nguyên bản (`cluster_id` trong `scenarios.npz`):** các lát cắt `day_clear / day_occluded / night_rain` đã bị trộn ngẫu nhiên nên `ICC` chỉ ở mức thấp (`0,20–0,28`).
- **Phân cụm theo điều kiện cảnh tương quan (nhóm theo `slice_id`):** mô phỏng thực tế 4 cửa sổ liên tiếp trích từ cùng một đoạn phố 10 giây có chung điều kiện ánh sáng/che khuất (`ICC = 0,54–1,00`).

### Kết quả đo (`stretch/st1_cluster_bootstrap.json`)

**1. Trên 15 cụm nguyên bản (`cluster_id`, lát cắt trộn ngẫu nhiên):**

| Cấu hình | Tỷ lệ đạt | ICC | Wilson 95 % (độ rộng) | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ số rộng (Cluster / Episode) |
|---|---:|---:|---|---|---|---:|
| `v1_SafeRule` | 86,7 % | +0,253 | `[0,7583, 0,9309]` (`0,173`) | `[0,7667, 0,9500]` (`0,183`) | `[0,7500, 0,9667]` (`0,217`) | **1,18×** |
| `v2_monolith` | 51,7 % | +0,199 | `[0,3931, 0,6383]` (`0,245`) | `[0,3833, 0,6337]` (`0,250`) | `[0,3500, 0,6667]` (`0,317`) | **1,27×** |
| `v2_dagger_only` | 60,0 % | +0,282 | `[0,4737, 0,7143]` (`0,241`) | `[0,4667, 0,7167]` (`0,250`) | `[0,4333, 0,7500]` (`0,317`) | **1,27×** |
| `v2_staged_patch` | 98,3 % | 0,000 | `[0,9114, 0,9971]` (`0,086`) | `[0,9500, 1,0000]` (`0,050`) | `[0,9500, 1,0000]` (`0,050`) | **1,00×** |

**2. Trên 15 cụm có tương quan cảnh (nhóm theo `slice_id`):**

| Cấu hình | Tỷ lệ đạt | ICC | Wilson 95 % (độ rộng) | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ số rộng (Cluster / Episode) |
|---|---:|---:|---|---|---|---:|
| `v1_SafeRule` | 86,7 % | +0,540 | `[0,7583, 0,9309]` (`0,173`) | `[0,7667, 0,9500]` (`0,183`) | `[0,7167, 1,0000]` (`0,283`) | **1,55×** |
| `v2_monolith` | 51,7 % | +0,683 | `[0,3931, 0,6383]` (`0,245`) | `[0,3833, 0,6337]` (`0,250`) | `[0,3000, 0,7333]` (`0,433`) | **1,73×** |
| `v2_dagger_only` | 60,0 % | +1,000 | `[0,4737, 0,7143]` (`0,241`) | `[0,4667, 0,7167]` (`0,250`) | `[0,3333, 0,8667]` (`0,533`) | **2,13×** |
| `v2_staged_patch` | 98,3 % | 0,000 | `[0,9114, 0,9971]` (`0,086`) | `[0,9500, 1,0000]` (`0,050`) | `[0,9500, 1,0000]` (`0,050`) | **1,00×** |

**3. Kiểm chứng độ phủ thực nghiệm 95 % (300 lần mô phỏng, 15 cụm × 4 lượt với $p_c \sim \text{Beta}(1{,}5,\ 0{,}5)$, kỳ vọng thật $p = 0{,}75$):**
- **Wilson 95 %:** chỉ bao phủ đúng giá trị thật **81,7 %** số lần (quá tự tin nặng!).
- **Episode Bootstrap 95 %:** chỉ bao phủ **82,7 %** số lần.
- **Scene-Cluster Bootstrap 95 %:** đạt **89,3 %** (tiến sát mức danh nghĩa 95 % hơn hẳn; phần hụt nhỏ còn lại là sai số mẫu nhỏ đặc trưng khi số cụm $C = 15$ còn ít).

### Nhận xét rút ra

- Khi nhiều cửa sổ liên tiếp đến từ cùng một cảnh đường phố, cỡ mẫu hiệu dụng giảm theo hệ số thiết kế $D_{\text{eff}} = 1 + (m - 1)\rho$. Với $m = 4$ và $\rho \approx 0{,}68\text{–}1{,}00$, sai số chuẩn thực tế tăng tới $\sqrt{3} \approx 1{,}73\text{–}2{,}0\times$ — khớp sát tỷ số độ rộng `1,73×` (`v2_monolith`) và `2,13×` (`v2_dagger_only`).
- Riêng `v2_staged_patch` đạt `59/60` lượt (chỉ trượt đúng 1 lượt ở toàn tập), nên phương sai giữa các cụm gần bằng 0 và khoảng phân vị bootstrap (`[0,95, 1,00]`) thậm chí hẹp hơn Wilson (`[0,911, 0,997]`) do bootstrap phân vị bị hiệu ứng biên khi tỷ lệ sát 100 % — lúc này nên dùng Wilson hoặc thêm kịch bản biên mới cho cận dưới tin cậy.

---

## ST2 (+5 điểm) · Săn kịch bản thất bại hiếm của `PercMLP_plus` bằng Cross-Entropy Method (CEM)

### Thiết kế thực nghiệm (`stretch/cem_hunter.py`)

Mình viết bộ săn kịch bản lỗi cho `PercMLP_plus` trên không gian 3 chiều `(v_init, gap_cut, extra_delay_s)` với đúng ngân sách **120 lượt gọi `lib.sim.run_episode`** (`6` vòng CEM × `20` mẫu/vòng, giữ `25 %` elite tốt nhất theo hàm mất mát liên tục: `min_ttc` nếu không va chạm, và `-1 - v_impact` nếu va chạm), đối chiếu trực tiếp với lấy mẫu **Uniform Monte Carlo** (120 mẫu đều), lấy trung bình trên **5 seed độc lập**.

Mục tiêu phát hiện lỗi (*failure*): xảy ra va chạm (`collided == True`) **hoặc** `min_ttc < 0,4 s`. Mình khảo sát trên 2 miền:
1. **Miền chuẩn:** `v_init ∈ [1,2; 2,2] m/s`, `gap_cut ∈ [0,8; 3,2] m`, `extra_delay_s ∈ [0,0; 0,20] s`.
2. **Miền mở rộng độ trễ:** `v_init ∈ [1,2; 2,2] m/s`, `gap_cut ∈ [0,8; 3,2] m`, `extra_delay_s ∈ [0,0; 0,80] s`.

### Kết quả đo (`stretch/st2_cem_hunter.json`)

| Miền tìm kiếm | Chỉ số (ngân sách 120 lượt, TB 5 seed) | Uniform Monte Carlo | CEM | Hệ số tăng tốc (CEM / MC) |
|---|---|---:|---:|---:|
| **Miền chuẩn** (`delay ∈ [0; 0,2 s]`) | Số ca thất bại (`crash` hoặc `min_ttc < 0,4 s`) | `12,80 / 120` (10,7 %) | **`73,60 / 120`** (61,3 %) | **5,75×** |
| **Miền chuẩn** (`delay ∈ [0; 0,2 s]`) | Số ca va chạm (`collided`) | `3,80 / 120` (3,2 %) | **`44,80 / 120`** (37,3 %) | **11,79×** |
| **Miền mở rộng** (`delay ∈ [0; 0,8 s]`) | Số ca thất bại (`crash` hoặc `min_ttc < 0,4 s`) | `46,00 / 120` (38,3 %) | **`101,60 / 120`** (84,7 %) | **2,21×** |
| **Miền mở rộng** (`delay ∈ [0; 0,8 s]`) | Số ca va chạm (`collided`) | `29,60 / 120` (24,7 %) | **`94,20 / 120`** (78,5 %) | **3,18×** |

### Phân tích trung thực về vai trò của `extra_delay_s` và biên va chạm

1. **Hội tụ nhanh của CEM (ví dụ seed 100, miền chuẩn):** Từ vòng 1 chỉ có `3/20` lỗi (`2` va chạm), CEM thu hẹp nhanh phân phối mẫu về vùng biên nguy hiểm `(v_init ≈ 1,88 m/s, gap_cut ≈ 0,81 m, extra_delay_s ≈ 0,187 s)`; đến vòng 5–6, toàn bộ `20/20` mẫu đều gây va chạm (tổng cộng `87/120` lỗi và `72/120` va chạm so với chỉ `11/120` lỗi và `5/120` va chạm của Monte Carlo).
2. **Ảnh hưởng của `extra_delay_s` trong dải `≤ 0,20 s` so với `0,40–0,80 s`:**
   - Trên lưới CP3 (`gap_cut ≥ 1,4 m`), đúng như lưu ý ở `BENCHMARK.md`, `extra_delay_s ≤ 0,20 s` nằm trọn trong biên an toàn nên `PercMLP_plus` có `0 %` va chạm.
   - Tuy nhiên khi đẩy `gap_cut` xuống cực sát (`1,15 m`), dò riêng trục độ trễ (`delay_sensitivity_probe`) cho thấy `extra_delay_s` tăng từ `0,0 → 0,20 s` làm `min_ttc` giảm rõ rệt từ `0,508 s → 0,120 s`, và khi `gap_cut ≈ 0,80–1,05 m` thì phát sinh va chạm ngay ở dải `0,17–0,20 s`.
   - Khi mở rộng sang miền `0,0–0,80 s`, dò độ nhạy tại `gap_cut ≈ 1,69 m` cho thấy bước gãy rất rõ: `0,0 s → min_ttc = 0,936 s`, `0,2 s → 0,701 s`, `0,4 s → 0,416 s`, và từ **`0,6 s` trở lên thì va chạm trực tiếp (`min_ttc = 0,0 s`)**. Điều này xác nhận bằng số rằng độ trễ truyền lệnh chỉ thực sự phá vỡ biên an toàn ở hành lang này khi vượt ngưỡng `~0,4–0,6 s` (hoặc kết hợp cắt ngang cực sát `< 1,1 m`).
3. **Quan sát vật lý về trục `v_init`:** Do `t_cut = 2,0 s`, trong 2 giây đầu đường trống `PercMLP_plus` đã điều chỉnh vận tốc dần về `v_cruise = 1,65 m/s` (`a = 0,75 * (1,65 - v_ego)`). Vì vậy biên thất bại trong hành lang này phụ thuộc mạnh nhất vào **`gap_cut`** và **`extra_delay_s`**, còn `v_init` chỉ ảnh hưởng nhẹ qua vận tốc dư còn lại lúc `t = 2,0 s`.
