# DASS-RC: chọn ảnh sinh theo margin mục tiêu và độ phủ ảnh thật

Thiết kế theo thuyết minh đề tài ngày 13/11/2026. Code: [selection/rc.py](../src/dass/selection/rc.py),
[pipeline/stages/rc.py](../src/dass/pipeline/stages/rc.py). Config: [configs/_base_/rc.yaml](../configs/_base_/rc.yaml),
[configs/server/isic2016_rc.yaml](../configs/server/isic2016_rc.yaml).

## 0. Mục tiêu chọn ảnh

Mục tiêu KHÔNG phải chọn các ảnh sinh khác nhau nhất, mà chọn ảnh **khác biệt có ích**: ảnh mang thêm thông tin, đại
diện cho dữ liệu thật, đồng thời đúng nhãn và phù hợp về mặt bệnh học. Ba tiêu chí và thành phần đang đảm nhận:

| Tiêu chí | Thành phần hiện tại | Mức đáp ứng (audit §5.2) |
|---|---|---|
| Đúng nhãn, phù hợp bệnh học | NC (loại bản sao) + gate E_d (m_c ≥ 0) | Một phần: "đúng" theo E_d, mà E_d có đường tắt (viền tròn đen của ống soi da, ISIC); chưa có xác minh độc lập hay của bác sĩ |
| Đại diện cho dữ liệu thật | RDC, mốc là ảnh thật train | Một phần: phủ tốt hơn max-margin nhưng chỉ ngang chọn ngẫu nhiên (đo trên Inception-v3) |
| Có thêm thông tin | TMU (gián tiếp); A7 (§5.3) | Gián tiếp, chưa đo trực tiếp: TMU loại ảnh quá dễ, nhưng tâm μ là margin "điển hình" của ảnh thật chứ không phải chỗ classifier còn yếu; RDC coi mọi ảnh thật như nhau. A6 bỏ gần hết vùng margin thấp. A7 thêm tín hiệu độ khó |

## 1. Phương pháp so sánh (8 cấu hình)

| Mã | Cấu hình | Bảng |
|---|---|---|
| `B0_imbalanced` | Chỉ ảnh thật, giữ mất cân bằng, xáo trộn thường, không class weight | chính |
| `B2_ros` | Lặp ảnh thật lớp thiểu số đến 1 : 1 | chính |
| `A0_random` | Ngẫu nhiên trong ℰ_c (qua NC + gate) | chính, ablation |
| `A1_tmu` | Top-K theo TMU | ablation (RQ1) |
| `A2_rdc` | Greedy chỉ RDC (α = 0) | ablation |
| `A3_tmu_poolcov` | TMU + coverage với mốc là chính ℰ_c (ảnh sinh) | ablation (RQ2) |
| `A4_maxmargin_rdc` | Rank margin + RDC | ablation (RQ3) |
| `A6_dass_rc` | TMU + RDC (DASS-RC) | chính, ablation |

## 2. Quy trình cho mỗi lớp c

K_c = N_c (số ảnh thật train), pool ⌈3·K_c⌉ ảnh sinh cho MỌI lớp, latent seed `gen_seed + 7919·chỉ số lớp`.

1. **NC** (Inception-v3 của StyleGAN2-ADA, độc lập với bộ chọn): d_i = khoảng cách từ ảnh thật train i tới ảnh train
   gần nhất (bỏ chính nó), τ = Q_0.01({d_i}). Ảnh sinh trùng pixel với train -> loại. Ảnh sinh có khoảng cách tới
   train (cả hai lớp) < τ -> nghi vấn, xuất cặp ảnh vào `results_<run>/rc_nc_review/`, chỉ loại khi người dùng ghi
   vào `rc_nc_confirmed.json`. Trùng trong pool (< τ hoặc trùng pixel): giữ ID nhỏ hơn. τ = 1 % là lựa chọn vận
   hành, không phải tỷ lệ loại nhầm.
   Trùng trong pool dùng CÙNG τ và bị loại tự động (không qua xác minh): bản lặp của chính kho sinh chỉ thêm ảnh
   dư thừa; ISIC: các cặp bị loại gần như giống hệt nhau khi xem bằng mắt (368 / 1.854 benign, 18 / 444 malignant).
   Xem lại nếu bước này làm thiếu ứng viên. Chưa làm: perceptual hash, đối sánh có lật / resize / nén (§6.2).
2. **Gate**: margin E_d m_c ≥ 0 (sigmoid: m_1 = z, m_0 = −z; z = logit từ đặc trưng E_d chưa chuẩn hoá).
3. **TMU**: m̄ = (m − a_c) / max(b_c, ε), a_c, b_c theo ảnh thật train lớp c; T = exp(−(m̄ − μ)² / 2σ²), μ = phân vị
   của m̄ trên ảnh thật có m > 0.
4. **RDC**: embedding E_d chuẩn hoá L2; κ = exp(−d² / 2h²), h = η · median khoảng cách (≤ 10.000 cặp ảnh thật cùng
   lớp, seed cố định);
   **C(U) = (1/N_c) Σ_x [max_{q∈U} κ(x, q) + λ · log(1 + Σ_{q∈U} κ(x, q))]**, λ = 0,01 cố định (người dùng chọn
   13/11/2026). Facility location (phủ đều) quyết định phần đầu; khi nó bão hoà (K = N_c: sau ~60 % ngân sách ISIC
   lợi ích = 0, tập chọn không đổi theo η) thì phần log định hướng phần còn lại. Tổng hai hàm submodular đơn điệu nên
   vẫn có bảo đảm (1 − 1/e). So sánh trên ISIC (RDC-only, η = 1, coverage k = 5 của ảnh thật lớp benign): facility
   0,731 | độ phủ log 0,639 | kết hợp λ = 0,01: 0,731 | ngẫu nhiên 0,587. Độ phủ xác suất Σ [1 − Π(1 − κ)] bị bỏ vì
   lợi ích ≈ 0 sau 13–29 ảnh. Hệ quả cần nêu: η gần như không đổi phần facility (ảnh gần nhất không phụ thuộc h).
5. **Greedy**: F(U) = (α/K)·Σ u(q) + (1 − α)·C(U), lazy greedy chính xác (bằng greedy đầy đủ, có test), hoà -> chỉ số
   nhỏ hơn; log phần tăng utility / coverage mỗi lượt.
6. **Thiếu ứng viên** (|ℰ_c| < K_c): sinh thêm tới `max_pool_mult` = 5K_c; vẫn thiếu thì không nới gate / NC, mọi
   cách chọn dùng chung ngân sách khả thi, ghi số thiếu trong `meta` của file lựa chọn.

## 3. Dò siêu tham số (`rc-search`, chỉ VAL)

Tuần tự, khoá từng giai đoạn, ConvNeXt-Tiny + seed 2026, tiêu chí AP trên val (hoà -> giá trị đứng trước trong lưới):
η ∈ {0,5; 1; 2} bằng RDC-only -> μ ∈ {P25, P50, P75} bằng TMU-only -> (σ ∈ {0,5; 1; 2}) × (α ∈ {0,25; 0,5; 0,75})
bằng DASS-RC (σ không đổi thứ tự của TMU-only nên chỉ dò được khi ghép với RDC). Không dự đoán test; kết quả ở `results_<run>/rc_search_predictions/`, tham số khoá ở
`checkpoints_<run>/data/rc_params.json`. Đây là tìm kiếm tiết kiệm, không bảo đảm tổ hợp tối ưu; cấu hình được chọn
trên đúng backbone + seed của kết quả đầu tiên nên kết quả đó có thể hơi lạc quan.

## 4. Huấn luyện và đánh giá

- `classifier.fixed_steps: true`: mọi cấu hình cùng số update, epoch = ⌈ảnh thật train / batch⌉ bước, dữ liệu lặp.
- Sampler lớp × nguồn (6 cấu hình có GAN): batch 16 = 4 thật âm + 4 GAN âm + 4 thật dương + 4 GAN dương; mỗi nhóm
  xáo lại sau mỗi lượt, lặp khi cạn. BCE, không class weight, không augmentation.
- Chọn epoch theo `val_pr_auc`. Chỉ số chính: AP (sklearn `average_precision_score`). Ngưỡng: tối đa MCC trên val của
  từng lần chạy (hoà -> sensitivity cao hơn -> ngưỡng lớn hơn), khoá trước test.
- Paired bootstrap ΔAP (2.000 lần, phân tầng theo lớp, lấy mẫu theo ẢNH — chưa theo bệnh nhân / WSI), Holm riêng cho
  RQ1–RQ3.

## 5. Kết quả giai đoạn 1 và audit (ConvNeXt-T, seed 2026)

### 5.1 Test AP

| | B0 | B2 | A0 | A1 | A2 | A3 | A4 | A6 |
|---|---|---|---|---|---|---|---|---|
| ISIC (148 ảnh dương train) | 0,542 | 0,543 | 0,516 | 0,520 | 0,469 | 0,551 | 0,486 | **0,553** |
| RSNA (1.059) | 0,414 | 0,403 | 0,411 | 0,415 | **0,425** | 0,423 | 0,418 | 0,416 |
| PCam (3.002) | **0,882** | 0,881 | 0,868 | 0,873 | 0,879 | 0,875 | **0,882** | 0,880 |

ΔAP của A6 (p sau Holm cho RQ1–RQ3): ISIC vs A4 +0,067 (p = 0,003), vs A1 +0,033 (0,076); PCam vs A0 +0,012 (khám
phá, 0,020); còn lại không có ý nghĩa. Tham số khoá: ISIC η 2, μ P50, σ 2, α 0,25; RSNA η 0,5, μ P50, σ 1, α 0,5;
PCam η 0,5, μ P75, σ 1, α 0,5. Lợi ích của ảnh sinh giảm khi lớp thiểu số có nhiều ảnh thật hơn.

### 5.2 Audit tập chọn (lớp dương, A0 / A4 / A6 trên cùng ℰ_c; làm SAU khi xem kết quả test)

- **Phân bố margin** (ba vùng chia đều theo phân vị margin của ℰ_c): A4 gần như không lấy vùng thấp (ISIC 2 %,
  RSNA 0,5 %); A6 dồn vào vùng giữa (RSNA 75 %, vùng thấp 4 %), trong khi 54 % (ISIC) và 41 % (RSNA) ảnh dương thật
  nằm ở vùng thấp. Gate còn loại mọi ảnh sinh có m < 0, trong khi khoảng 20–30 % ảnh dương thật có m < 0.
- **Đường tắt viền tròn đen (ISIC)**: ảnh thật malignant 8 %, benign 3 %; ứng viên GAN vùng margin cao 27 % (vùng
  thấp, giữa 6 %); A4 chọn 16 %, A6 9 %, A0 11 %. E_d gán margin cao cho viền đen; max-margin khuếch đại tín hiệu này.
- **Độ phủ ảnh thật k = 5, đo độc lập trên Inception-v3** (mốc: 200 lần chọn ngẫu nhiên K ảnh từ ℰ_c, khoảng
  2,5–97,5 %): ISIC ngẫu nhiên 0,860 [0,797; 0,912], A4 0,777, A6 0,872; RSNA ngẫu nhiên 0,801 [0,779; 0,820],
  A4 0,755, A6 0,780. Thứ tự giống trên E_d, nên không có thiên vị lớn do đo trên chính E_d.
- **Chất lượng ảnh sinh lớp dương**: probe thật-vs-GAN trên E_d AUC 0,96–0,99; margin trung vị thật / GAN: ISIC
  0,40 / −0,01, RSNA 1,64 / 1,27, PCam 5,00 / 1,99. GAN ISIC kém nhất nhưng là bộ duy nhất ảnh sinh có lợi.

Script: [scripts/audit_inception_coverage.py](../scripts/audit_inception_coverage.py); số liệu ở
`/data/honghanh/results/rc_audit/`.

### 5.3 A7: DASS-RC + trọng số độ khó (khai báo 09/12/2026, TRƯỚC khi chạy A7)

A7 được đặt ra SAU khi xem kết quả test của A0–A6 và audit §5.2, để nhắm trực tiếp tiêu chí "có thêm thông tin".

- **Khác A6 đúng một chỗ**: trọng số ảnh thật trong RDC, w(x) = (1 − ρ)/N_c + ρ · d̃(x) / Σ d̃ (tính riêng từng lớp),
  d̃ = min(d, P95(d)). Giữ nguyên NC, gate, TMU, η, μ, σ, α, λ đã khoá của A6. ρ = 0 cho đúng tập chọn của A6 (có test).
  Ký hiệu ρ (không dùng β, vì β = 1 − α).
- **Độ khó** d(x) = −log p(đúng lớp) của B0 (ConvNeXt-T, seed 2026, cùng giao thức B0) dự đoán chéo 5-fold phân tầng
  CHỈ trên ảnh thật train; val chỉ để chọn epoch của từng fold, không dự đoán test. Các mô hình fold là mô hình phụ,
  không phải B0 trong bảng kết quả.
- **Dò ρ** ∈ {0,25; 0,5; 0,75} trên VAL (ConvNeXt-T, seed 2026); hoà -> ρ nhỏ hơn. Khoá ở `data/rc_hard.json`.
- **Chỉ A7 dùng độ khó để chọn ảnh**; A0–A6 không đổi, không chạy lại (độ khó chỉ dùng để audit chúng).
- **Giả thuyết**: A7 có AP cao hơn A6; theo Sorscher và cộng sự (2022), hiệu ứng rõ hơn khi dữ liệu thật nhiều
  (RSNA, PCam) so với ISIC.
- **Kiểm định**: ΔAP A7 vs A6, bootstrap ghép cặp; khám phá, KHÔNG thuộc họ Holm RQ1–RQ3.
- **Không chỉnh A7 sau khi xem test** (ρ, cách đo độ khó, ngưỡng cắt P95).
- **Thứ tự chạy** (người dùng chốt): ISIC, ConvNeXt-T, seed 2026 trước; quyết định chạy RSNA / PCam được đưa ra SAU
  khi xem kết quả ISIC và phải nêu điều này khi báo cáo.
- Chi phí thêm so với A6: 5 lần train B0 theo fold + 3 lần dò ρ.

Lệnh: `dass -c configs/server/isic2016_rc.yaml rc-hard --model ConvNeXtTiny --seeds 2026`, rồi `evaluate`.

### 5.4 A00: ngẫu nhiên từ pool thô (khai báo 09/12/2026, SAU kết quả thiết kế 1, TRƯỚC khi chạy A00)

- `A00_random_raw`: mỗi lớp lấy ngẫu nhiên K_c = N_c ảnh từ TOÀN BỘ pool ⌈3·K_c⌉ của thiết kế 1, KHÔNG lọc (không
  NC, không gate) và KHÔNG chọn; cùng ngân sách, sampler lớp × nguồn, giao thức train như A0–A6. Seed (cfg.seed, chỉ
  số lớp). Không đổi tập chọn của A0–A6.
- So sánh: A0 vs A00 (tác dụng của LỌC), A6 vs A00 (lọc + chọn so với pool thô). Mọi so sánh có A00 ở họ Holm riêng
  `post_hoc` -> p_holm đã báo cáo không đổi.
- Chạy cho mọi (backbone, seed, bộ dữ liệu) của lưới thiết kế 1, kể cả chạy bù ConvNeXt-T và Swin-T seed 2026.

### 5.4b ResNet50: dò ft_lr (khai báo 10/12/2026, SAU khi xem kết quả ISIC 2 seed, TRƯỚC khi chạy)

- Lý do (từ log train, không từ test): với ft_lr = 1e-5 dùng chung, ResNet50 đạt val AP cao nhất ở epoch fine-tune
  1–2 trong 17/18 lần chạy ISIC (train loss giảm < 0,15 sau 5 epoch, val AP giảm liên tục) -> overfit ngay khi mở
  backbone; ConvNeXt-T / Swin-T học 3–24 epoch. BatchNorm (backbone luôn `training=False`) và đường tắt ảnh GAN
  (shortcut probe thiết kế 1: không có) đã được loại trừ.
- Quy trình: chỉ ResNet50, mỗi bộ dữ liệu (ISIC, RSNA) dò ft_lr ∈ {1e-5 (gốc), 3e-6, 1e-6} bằng B0, seed 2026, chọn
  theo **val AP** (hoà -> lr lớn hơn). Không nhìn test khi chọn. Nếu lr khác 1e-5 thắng: train lại cả 9 phương pháp ×
  seed 2026, 2027, 2028 với lr đó, thư mục riêng (`--tag rlr3e6` / `rlr1e6`, `--set classifier.ft_lr=…`). Mọi tham
  số khác giữ nguyên.
- ResNet50 với lr gốc KHÔNG chạy tiếp (người dùng chốt 10/12): ISIC giữ seed 2026, 2027 đã có; RSNA chỉ chạy B0
  seed 2026 với 1e-5 để dò. Lưới ResNet50 (2026–2028) dùng lr đã chọn. Kết quả lr gốc ISIC giữ nguyên và báo cáo. Đây là thay đổi sau khi xem kết
  quả, phải nêu trong bài. PCam: chưa áp dụng.

### 5.4c ResNet50: BatchNorm khi fine-tune (khai báo 10/12/2026, SAU kết quả ISIC, TRƯỚC khi chạy)

- Kiểm tra code (Keras 3.15): `base(inputs, training=False)` KHÔNG giữ BatchNorm ở chế độ inference khi `model.fit`;
  mọi kết quả ResNet50 đã chạy đều fine-tune với BatchNorm CẬP NHẬT thống kê theo batch (batch 16; thiết kế 1: nửa
  batch là ảnh sinh). ConvNeXt-T / Swin-T dùng LayerNorm, không bị ảnh hưởng.
- Thử: `classifier.bn_freeze: true` (BatchNorm cố định, thống kê ImageNet), ResNet50, B0, seed 2026, chọn epoch theo
  val AP như cũ; so đường val AP theo epoch với cấu hình gốc. Chỉ để chẩn đoán; kết quả chính không đổi.
- Kết quả thử (ISIC, 9 phương pháp × seed 2026, 2027): BatchNorm cố định cho val AP cao hơn ở 8/9 phương pháp;
  epoch tốt nhất 2–16 (thay vì 1–2). (Test, xem SAU khi chọn theo val: các nhánh ảnh sinh +0,05–0,07 AP, B0 không đổi.)
- **Chốt (người dùng, 10/12/2026, SAU khi xem test ISIC):** cấu hình ResNet50 chính = `bn_freeze: true`, ft_lr 1e-5,
  mọi thứ khác giữ nguyên, thư mục `--tag bnfz`. Chạy: RSNA seed 2026, 2027 -> seed 2028 (ISIC, RSNA) -> PCam.
  ResNet50 BatchNorm cập nhật (ISIC seed 2026, 2027) giữ làm đối chứng; dò ft_lr (5.4b) dừng, báo cáo là không giúp.
  Phải nêu trong bài là thay đổi sau khi xem kết quả.
- Người dùng chốt (10/12/2026): mọi bảng / so sánh ResNet50 CHỈ dùng BatchNorm cố định (`results_<run>_bnfz`); ResNet50
  BatchNorm cập nhật không đưa vào so sánh (artefact giữ nguyên, chỉ nhắc trong phần phương pháp như lý do đổi).

### 5.5 Còn để ngỏ

- Xác minh "phù hợp bệnh học" bằng một bộ kiểm tra độc lập với E_d và một mẫu ảnh chọn cho bác sĩ xem.
- Gate vẫn loại mọi ảnh sinh có m < 0, nên A7 chỉ phủ được vùng SÁT ca khó nhất.

## 6. Thiết kế 2: cân bằng bằng ảnh sinh lớp thiểu số (khai báo 09/12/2026, TRƯỚC khi chạy)

Đặt ra SAU khi xem kết quả thiết kế 1 (§1–§5), vì thiết kế 1 không dùng ảnh sinh để cân bằng tập dữ liệu (tỉ lệ giữ
4–7 : 1, cân bằng nhờ sampler) và không vượt baseline. A7 tạm dừng. Thiết kế 1 giữ nguyên, báo cáo là phân tích bổ sung.

- **Ngân sách**: chỉ lớp thiểu số nhận ảnh sinh, g = N_đa số − N_thiểu số -> tập train 1 : 1 theo số ảnh. Lớp đa số
  không có ảnh sinh.
- **Pool**: ⌈3g⌉ ảnh thô (cùng quy tắc k = 3 của thiết kế 1), GAN và latent seed như thiết kế 1, thư mục riêng
  `pool_<lớp>_bal`. Ứng viên hợp lệ < g -> sinh lại với ⌈5g⌉; vẫn thiếu -> chọn hết ứng viên, phần thiếu bù bằng ROS
  (nhân bản ảnh thật lớp thiểu số), ghi số lượng.
- **NC** (Inception-v3, τ = Q_0.01 như thiết kế 1): trùng pixel với train và trùng trong pool -> loại. Ảnh nghi vấn
  (< τ) -> loại TỰ ĐỘNG nếu SSIM (ảnh xám, luminance PIL) với ảnh train gần nhất > P99 SSIM của các cặp ảnh thật
  train với láng giềng gần nhất của nó (Inception-v3); còn lại giữ. Không chờ xác minh; danh sách + hình cặp ảnh xuất
  ra `results_<run>/rc_bal_nc_review/` để xem lại và báo cáo, không thay đổi lần chạy đã khoá.
- **Gate** m ≥ 0 (E_d như thiết kế 1).
- **Chọn g ảnh**, dùng lại η, μ, σ, α, λ đã khoá ở thiết kế 1 (không dò lại). Từ cùng tập ứng viên sau NC + gate:
  `C1_tmu_bal` (top-g TMU), `C4_maxmargin_rdc_bal` (max-margin + RDC), `C6_dass_rc_bal` (TMU + RDC, mốc ảnh thật lớp
  thiểu số). Từ POOL THÔ: `C00_random_raw_bal` (ngẫu nhiên, chỉ loại ảnh trùng pixel với train; không NC trong
  pool, không SSIM, không gate). Cùng tập ứng viên sau lọc còn `C0_random_bal` (ngẫu nhiên). Người dùng chốt
  09/12/2026, TRƯỚC khi xem kết quả thiết kế 2: thêm C00; C0 bị bỏ rồi đưa lại (vẫn trước khi xem kết quả) để tách tác
  dụng của LỌC (E3: C0 vs C00) và của CHỌN (E4: C6 vs C0). Đã thử độ phủ "nhiều lần" Σ_x min(Σ_q κ, r) để C6 khác C1
  (chỉ đo tập chọn, không xem kết quả): không cải thiện (C6 ∩ C1 = 98–100 % với η ∈ {0,5; 1; 2}) vì trong không gian E_d
  của ISIC kernel hoặc bão hoà (η lớn) hoặc triệt tiêu (η nhỏ) -> KHÔNG áp dụng; giữ RDC như thiết kế 1. Khi g lớn hơn nhiều N_thiểu số, facility location bão hoà
  sớm nên C6 gần C1: đặc điểm của thiết kế, phải nêu.
- **Train**: xáo trộn thường (không sampler), `fixed_steps`, BCE, không class weight, không augmentation, chọn epoch
  theo val AP. B0, B2 dùng lại kết quả thiết kế 1 (cùng giao thức).
- **Giả thuyết (Holm riêng họ `design2_primary`)**: H1 C6 vs B2, H2 C6 vs C00 (lọc + chọn so với GAN thô), H3 C6
  vs B0. Ablation C6 vs C1, C6 vs C4
  (họ `design2_exploratory`). Mọi so sánh có phương pháp thiết kế 2 nằm trong họ riêng -> p_holm thiết kế 1 không đổi.
- **Đường tắt (bắt buộc)**: classifier đã train chấm ảnh SINH lớp đa số (pool lớp đa số của thiết kế 1, không nhánh
  nào của thiết kế 2 train trên nó) và ảnh thật lớp đa số của VAL; đường tắt -> p(lớp thiểu số) của ảnh sinh đa số
  cao hơn hẳn ảnh thật đa số, so với B0, B2. Kèm sensitivity trên ảnh dương thật của test và audit margin / độ phủ.
- **Không làm** thí nghiệm theo kích thước dữ liệu (GAN đã train trên toàn bộ ảnh thật -> giảm ảnh thật sẽ rò rỉ).
- **Thứ tự** (người dùng chốt): ISIC, ConvNeXt-T, seed 2026 trước; phân tích rồi mới quyết định RSNA, PCam (phải
  nêu khi báo cáo). Không chỉnh thiết kế 2 sau khi xem test.

Lệnh: `dass -c configs/server/isic2016_rc.yaml rc-bal --model ConvNeXtTiny --seeds 2026` (pool, NC, gate, chọn,
train), `rc-bal-probe --model ConvNeXtTiny`, rồi `evaluate --skip-generative`.

## 7. Lệnh

```bash
dass -c configs/server/isic2016_rc.yaml rc-prepare      # GPU: pool, NC, E_d -> rc_cache.npz
# xác minh rc_nc_review/ -> ghi rc_nc_confirmed.json (nếu có ảnh nghi vấn)
dass -c configs/server/isic2016_rc.yaml rc-search       # GPU: 15 lần train ConvNeXt-T trên val
dass -c configs/server/isic2016_rc.yaml rc-train --model ConvNeXtTiny --seeds 2026
dass -c configs/server/isic2016_rc.yaml evaluate --skip-generative
```
