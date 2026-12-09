# Changelog

## 2.5.0 — DASS-RC thiết kế 2: cân bằng 1 : 1 bằng ảnh sinh lớp thiểu số (khai báo 09/12/2026, trước khi chạy)
Người dùng chốt sau kết quả thiết kế 1 (thiết kế 1 không dùng ảnh sinh để cân bằng dữ liệu, không vượt baseline).
Thiết kế 1 và A7 không đổi (bảng kiểm định ISIC tính lại trùng file đã báo cáo).
- `pipeline/stages/rc_bal.py` + lệnh `rc-bal`, `rc-bal-probe`: g = N_đa số − N_thiểu số; pool ⌈3g⌉ lớp thiểu số
  (`pool_<lớp>_bal`, ⌈5g⌉ nếu thiếu, vẫn thiếu -> bù ROS); NC Inception-v3 với ảnh nghi vấn loại tự động khi SSIM >
  P99 cặp ảnh thật gần nhất (`rc_bal_nc_review/` để xem lại); gate; chọn C0 / C1 / C4 / C6 bằng tham số đã khoá của
  thiết kế 1; train xáo trộn thường, fixed_steps; probe đường tắt trên ảnh sinh lớp đa số.
- `selection/rc.py`: `gray_ssim`, `ssim_screen`.
- Đánh giá: `evaluation.family_groups` -> họ Holm `design2_primary` (H1 C6 vs B2, H2 C6 vs C0, H3 C6 vs B0) và
  `design2_exploratory`, tách khỏi họ của thiết kế 1; bảng `design2`.
- `docs/METHOD_RC.md` §6.

## 2.4.0 — DASS-RC A7: RDC có trọng số theo độ khó ảnh thật (khai báo 09/12/2026, SAU kết quả A0–A6)
Người dùng chốt: thêm A7, chạy trước ISIC + ConvNeXt-T + seed 2026. A0–A6 không đổi (kiểm chứng trên ISIC: tập chọn
trùng `final.json`; bảng kiểm định tính lại trùng file đã báo cáo).
- `selection/rc.py`: `difficulty_weights` (w = (1 − ρ)/N + ρ·d̃/Σd̃, d̃ chặn ở P95), phương pháp `A7_dass_rc_hard`
  (tách khỏi `RC_SELECTION_METHODS`), `RCParams.rho` (mặc định 0 = A6).
- `pipeline/stages/rc.py` + lệnh `rc-hard`: độ khó = −log p(đúng lớp) của B0 dự đoán chéo 5-fold chỉ trên ảnh thật
  train (`data/rc_difficulty.npz`, mô hình fold ở `rc_difficulty_predictions/`), dò ρ ∈ {0,25; 0,5; 0,75} trên VAL
  (hoà -> ρ nhỏ), khoá `data/rc_hard.json`, train A7.
- Đánh giá: `evaluation.post_hoc_methods` -> so sánh có phương pháp đặt ra sau khi xem kết quả vào họ Holm riêng
  `post_hoc`, không làm đổi p_holm đã báo cáo; cặp mới A7 vs A6.
- Script audit `scripts/audit_inception_coverage.py`; `docs/METHOD_RC.md` §0 (mục tiêu chọn ảnh), §5 (kết quả, audit,
  khai báo A7).

## 2.3.0 — DASS-RC: chọn ảnh sinh theo margin mục tiêu (TMU) + độ phủ ảnh thật (RDC)
Theo thuyết minh 13/11/2026 (người dùng xác nhận). Code DASS cũ (M1–M6) giữ nguyên, mọi tuỳ chọn mới mặc định tắt.
- `selection/rc.py`: NC (τ = Q_0.01 khoảng cách láng giềng gần nhất Inception-v3, nghi vấn chỉ loại sau xác minh),
  gate m_c ≥ 0, TMU, RDC (facility location, mốc ảnh thật cùng lớp), lazy greedy chính xác; 6 cách chọn A0–A4, A6.
- `pipeline/stages/rc.py` + lệnh `rc-prepare`, `rc-select`, `rc-search`, `rc-train`; config `configs/_base_/rc.yaml`,
  `configs/server/isic2016_rc.yaml` (run_tag `isic_rc1`, ConvNeXt-Tiny, seed 2026).
- Ghép tập train có ảnh sinh cho MỌI lớp (`VariantSpec.synth_by_class`); sampler lớp × nguồn (`class_source`,
  quota chính xác mỗi batch); `classifier.fixed_steps` (mọi phương pháp cùng số update).
- Đánh giá: `evaluation.threshold_rule: val_max_mcc`, `evaluation.primary_metric: pr_auc` (bootstrap ΔAP);
  `.npz` ghi thêm `sampler`, `fixed_steps`. E_d trả thêm logit (`Encoder.logits`).
- Không còn so sánh với FAGT (CosSIF) và nhóm SC (người dùng quyết định).
- Tài liệu: `docs/METHOD_RC.md`.

## 2.2.0 — cùng một luật chọn snapshot GAN cho ba bộ dữ liệu; RSNA train lại GAN; `dass gan --extend`
Người dùng quyết định (2026-10-20 → 2026-10-22), trước mọi kết quả classifier của thiết kế 2.0.0.
- **RSNA: train lại GAN** `rsna_v6` (GAN cũ `checkpoints_rsna/` giữ nguyên, không dùng) với luật của ISIC: `kid_ed`,
  mọi lớp, `max`, EMA 0,5, giữ mọi snapshot; split `rsna_v2`. E_d `rsna_v5_srv` train trong lần chạy (val AUC 0,860).
  Chạm trần 3.000 kimg với best đúng ở trần -> `max_kimg: 4500`; dừng sớm ở 3.800 kimg, best 3.300 kimg.
- **`dass gan --extend`** (`trainer.reopen_for_extension`): mở lại GAN dừng vì chạm `max_kimg` để train tới
  `max_kimg` mới với cùng luật; từ chối GAN đã dừng sớm; ghi `gan_state.json["extensions"]`.
- **PCam: `select_metric: fid_ed` -> `kid_ed`** (cùng thước đo với ISIC / RSNA): FID lớp âm dao động mạnh giữa các
  snapshot gần như giống nhau. Chấm lại 13 snapshot bằng `scripts/rescore_gan_snapshots.py` (state cũ:
  `gan_state_before_rescore_20261022_144436.json`); snapshot chọn không đổi (800 kimg). KID-E_d lớp âm cũng tăng vọt
  ở 1.000 kimg (12,1 so với 1,5), tức đó không phải nhiễu của FID.
- GAN đang dùng: ISIC `isic_v6` (2.600 kimg), RSNA `rsna_v6` (3.300 kimg), PCam `pcam6` (800 kimg).
- Test: sửa các test còn kỳ vọng `gan_tag: rsna` / `select_aggregate: mean` cho RSNA; thêm test cho `--extend`.
- Tài liệu: METHOD.md mục 3, GUIDE.md mục 3, README, CLAUDE.md cập nhật theo luật mới.

## 2.1.0 — PCam 6 : 1, GAN train lại từ đầu, luật chọn snapshot `max` hai lớp
Người dùng quyết định (2026-10-18). Toàn bộ lần chạy PCam 12 : 1 (GAN `pcam`, E_d `pcam_v1_srv`, `pcam_v2_srv`: pool,
lựa chọn, 5 / 10 dự đoán ConvNeXt-Tiny) đã bị XOÁ theo yêu cầu; file `pcam_imb12.h5` vẫn giữ.
- Dữ liệu: `pcam_imb6.h5` = tập con của `pcam_imb12.h5` (`preprocess_pcam.py --subset-from --ratio 6`): giữ mọi ảnh
  dương, ảnh âm lấy mẫu theo WSI; train 18.012 / 3.002, val và test 3.864 / 644; mỗi ảnh ở đúng phần cũ.
- `generator.select_aggregate: mean | max` (mặc định mean, ISIC / RSNA không đổi). PCam (khai báo TRƯỚC khi train GAN
  này): `select_classes: all`, `select_aggregate: max` — lớp kém nhất quyết định, dùng để dừng sớm và cho thiết kế
  ảnh sinh ở cả hai lớp; thiết kế chỉ thêm ảnh sinh vào lớp dương dùng luật FID lớp dương, phát lại trên
  `history[].per_class` (mọi snapshot được giữ). Cùng E_d, EMA 0,5, cùng luật dừng sớm.
- Config PCam: `data.name: pcam6`, `gan_tag: pcam6`, `run_tag: pcam6_v1` (server `_srv`), E_d train trong lần chạy.
- **ISIC: train lại GAN** (người dùng quyết định) với gan_tag `isic_v6` (GAN cũ `checkpoints_v5/` giữ nguyên, không
  dùng), cùng luật với PCam (chấm cả hai lớp trên CHÍNH E_d của lần chạy `v14`, gộp max, EMA 0,5, cùng luật dừng sớm,
  giữ mọi snapshot) nhưng `select_metric: kid_ed` (KID trên đặc trưng E_d, người dùng chọn) vì lớp ác tính chỉ có 148
  ảnh train: FID 1.024 chiều chệch mạnh với ít mẫu, KID không chệch.

## 2.0.0 — thiết kế thí nghiệm mới: B0–B3 + Balanced GAN M1–M6 (thiết kế cũ bị xoá khỏi code)
Người dùng quyết định (2026-10-18). Kết quả cũ (ISIC `v13_srv`, RSNA `rsna_v2/v3`) giữ nguyên trên ổ đĩa; tái lập bằng
commit trước 2.0.0.
- **Nhóm 1 (bảng `comparison`):** B0 Imbalanced, B1 class-weighted loss, B2 ROS 1 : 1, B3 augmentation trên dữ liệu mất
  cân bằng, B4 = M1, B5 = M6. **Nhóm 2 (bảng `ablation`):** M1 Random, M2 M_v, M3 M_d, M4 Diversity/Coverage,
  M5 M_v + M_d, M6 DASS. Mã nội bộ đổi theo bảng (`B0_imbalanced`, …, `M4_diversity`, `M5_visual_disease`).
- **Balanced GAN (phương án A):** ảnh thật + g = n_đa số − n_thiểu số ảnh sinh **chỉ ở lớp thiểu số** (cân bằng 1 : 1),
  chọn từ CÙNG pool ⌈k·g⌉ ảnh, **k = 2**. Không còn ROS bên trong M1–M6, không ảnh sinh lớp đa số. Ảnh sinh chỉ ở một lớp
  -> rủi ro đường tắt: `scripts/shortcut_probe.py` chấm mọi phương pháp (`shortcut_probe_<model>.csv`), bắt buộc.
- Họ giả thuyết chính (khai báo trước): **H1** M6 vs M1, **H2** M6 vs B2, **H3** M6 vs B0.
- Augmentation chỉ ở B3, class weight chỉ ở B1 (`Variant.augment` / `Variant.class_weight`, ghi vào .npz; kiểm tra
  giao thức theo từng phương pháp). Bỏ `classifier.augment`, `classifier.baseline_class_weight`.
- Classifier: ResNet50, ConvNeXt-Tiny, Swin-T. Swin-T: backbone + bộ chuyển ảnh của preset KerasHub, gắn CÙNG head
  (GAP + dropout 0,3 + Dense sigmoid) với hai CNN (trước: head mặc định của KerasHub).
- Xoá: `selection.design`, `filter_majority`, `balanced_synth_ratio`, `oversample_variant`, `both_classes_variant`,
  `synth_fraction`, `encoder.e_d_crossfit_folds`; M0b / M0c / M7 / M8 / M8r; `configs/experiments/design_a.yaml`,
  `configs/server/*_designB.yaml`, `scripts/ablation_dass_val.py`, `scripts/train_variant_val.py`.
- `report`: thêm `table_comparison`, `table_ablation` (+ `_auc_by_split`) theo `evaluation.result_tables`.
- `train --methods`: chỉ train các phương pháp chỉ định.
- Classifier train tiếp được theo epoch khi bị ngắt (`fit_two_stage(resume_dir=...)`, như E_d 1.23.0): một lần train
  PCam có thể dài hơn giới hạn 2 giờ GPU. Chạy liền một mạch cho kết quả giống hệt bản không resume (đã kiểm tra, kể cả
  với PR-AUC); sau khi train tiếp, thứ tự xáo trộn dữ liệu khác bản chạy liền.
- Lần chạy: ISIC `v14`, RSNA `rsna_v5`, PCam `pcam_v2` (server `_srv`). ISIC / RSNA train lại E_d (E_d của
  `v12_srv`, `rsna_v3_srv` đã bị xoá khỏi ổ đĩa); PCam dùng lại E_d của `pcam_v1_srv` (E_d đã chọn snapshot GAN).
- Tài liệu (CLAUDE.md, README, METHOD, GUIDE, WORKFLOW, RESULTS_FORMAT, notebook) chỉ mô tả thiết kế mới.

## 1.23.1 — PCam: chọn snapshot GAN theo FID lớp dương; lưu FID từng lớp; chấm lại snapshot khi đổi luật
- Người dùng quyết định (2026-10-18, GAN ở ~1.400 kimg): chọn snapshot theo FID-E_d **lớp dương** làm mượt
  (`select_classes: minority`) thay cho trung bình hai lớp. Lý do: FID dương tăng từ 57,6 (1.000 kimg) lên ~72–77
  trong khi FID âm giảm (59,7 -> ~47–52), trung bình hai lớp che mất điều đó; lớp dương là nguồn biến thể mới duy nhất
  của lớp thiểu số trong thiết kế B. Quyết định dựa trên FID trên TRAIN, trước mọi kết quả classifier / test. Luật cũ
  (trung bình hai lớp, gần bài HistoGAN hơn) phải được báo cáo kèm.
- `fid_ed` luôn chấm MỌI lớp, lưu `history[].per_class`; điểm chọn = trung bình các lớp trong `select_classes`.
- `trainer.check_selection_rule`: lịch sử phải cùng luật (thước đo, lớp được chấm, α) với config, khác -> dừng.
- `scripts/rescore_gan_snapshots.py`: chấm lại mọi snapshot đã lưu theo luật hiện tại, phát lại làm mượt + dừng
  sớm, cập nhật `best.pkl` và `gan_state.json` (giữ bản cũ `gan_state_before_rescore_*.json`); `latest.pkl` giữ nguyên.

## 1.23.0 — PCam (nguồn HDF5) và chọn snapshot GAN theo FID-E_d làm mượt
- `scripts/preprocess_pcam.py`: PCam v1 -> một file `pcam_imb12.h5` + `pcam_imb12_split.csv`. Gộp train / valid /
  test gốc, bỏ ảnh trùng hệt (PCam lấy mẫu lặp lớp dương: 41.955 ảnh thừa ở train gốc; 34 ảnh train trùng test), bỏ
  ảnh > 50 % nền trắng (30 % ảnh âm, 5 % ảnh dương -> đường tắt), chia 399 WSI 70 / 15 / 15, âm : dương = 12 (người
  dùng quyết định): train 36.024 / 3.002, val 7.728 / 644, test 7.728 / 644; không WSI / ảnh nào ở hai phần.
- Nguồn `data.source.type: hdf5` (`data/sources/hdf5_source.py`): ghi PNG không mất dữ liệu `<src_split>_<idx>.png`,
  ổ tạm ghi md5 của file .h5 (tạo lại file khác -> dừng). `configs/datasets/pcam.yaml`, `experiments/pcam_dass.yaml`,
  `server/pcam.yaml` (run_tag `pcam_v1_srv`, gan_tag `pcam`, ảnh 128). Tham số DASS / classifier giống ISIC, RSNA.
- Chọn snapshot GAN (`generator.select_metric`, `select_classes`, `select_ema_alpha`, `keep_snapshots`; mặc định giữ
  nguyên hành vi cũ: KID-Inception lớp thiểu số, không làm mượt). PCam: `fid_ed` = FID trên đặc trưng backbone của
  CHÍNH E_d (người dùng chọn), cả hai lớp, 3.000 ảnh sinh mỗi lớp so với toàn bộ ảnh train của lớp, EMA α = 0,5
  (Xue et al. 2021, HistoGAN, MedIA 67:101816); dừng sớm cùng luật ISIC / RSNA (min 400 kimg, patience 5, giảm ≥ 2 %,
  tối đa 3.000 kimg), giữ mọi snapshot. E_d train trong stage `gan` nếu chưa có (`load_disease_encoder`, dùng chung
  với `select`). Lịch sử trong `gan_state.json` giữ khoá cũ (`kid` = điểm thô) + `smoothed`, `metric`; đổi thước đo
  giữa chừng -> dừng. Giới hạn: cùng E_d chọn snapshot và tính M_d (nêu trong bài; báo cáo độ phân tán M_d của pool).
- `fit_two_stage(resume_dir=...)` (E_d dùng): lưu trạng thái mỗi epoch (`BackupAndRestore` + `ResumableBest` = cùng
  luật EarlyStopping / ModelCheckpoint) -> bị ngắt (giới hạn 2 giờ GPU) thì train tiếp. Chạy liền một mạch cho kết quả
  giống hệt bản cũ (đã kiểm tra); sau khi train tiếp, thứ tự xáo trộn dữ liệu khác bản chạy liền. Classifier không đổi.
  Lý do: E_d PCam khoảng 2,2 giờ (fine-tune 344 s / epoch). GAN PCam 128: khoảng 13 s / kimg, chấm FID-E_d ~1 phút.

## 1.22.2 — Swin-T dùng tên preset KerasHub chính thức
- `classifier.swin_preset`: `hf://keras/swin_tiny_patch4_window7_224` (không xác nhận được có trên Hugging Face)
  -> `swin_tiny_patch4_window7_224`, preset chính thức của KerasHub (Kaggle, ImageNet-1k, 224 px; tài liệu
  `keras_hub.models.SwinTransformerImageClassifier`). Chưa có lần chạy SwinT nào, nên không ảnh hưởng kết quả cũ.
- Notebook mục 7b: DenseNet121 / ViT-B16 / SwinT chạy được với `configs/colab/*` (dự đoán cùng thư mục, `evaluate`
  đưa vào bảng); thêm lệnh kiểm tra nhanh preset. Backbone thêm sau khi có kết quả -> phân tích khám phá.

## 1.22.1 — sửa phân tích nhóm con (tư thế AP / PA) của RSNA
- Lỗi: mã ảnh RSNA là DICOM UID có dấu chấm (`1.2.276.0.7230010…`); `evaluation/subgroups.load_attribute` dùng
  `Path(uid).stem` nên cắt mất phần sau dấu chấm cuối -> không ảnh test / train nào khớp `dicom_metadata.csv`. Ở
  `rsna_v4` (Colab, 2026-10-14): mốc "chỉ dùng thuộc tính" rỗng, cảnh báo sai "ViewPosition không phải nhị phân", và
  không có bảng `classification_by_subgroup`, `significance_by_subgroup`, `subgroup_reference`, `subgroup_share`.
- Sửa: `image_key` chỉ bỏ đuôi ảnh (.png, .jpg…), dùng cho mọi phép tra metadata. Có test với mã dạng UID.
- Không đổi cách chọn ảnh / train / dự đoán: chỉ cần chạy lại `evaluate` + `report` của `rsna_v4` (và các lần chạy
  RSNA cũ nếu muốn có bảng nhóm con).

## 1.22.0 — chỉ số của tập ảnh được chọn: disease margin, đa dạng, coverage
- `evaluation/selection_quality.py` (numpy thuần, có test): `coverage_density` (Naeem et al., ICML 2020),
  `pairwise_diversity`, `nn_within`, `selection_quality` (theo tập: M_d / M_v trung bình, trung vị, tỉ lệ M_d > 0; đa
  dạng E_v; coverage / density so với ảnh bệnh thật của train trong E_d và E_v).
- `evaluate`: thêm `metrics/selection_quality` (từ `embeddings.npz` + `selections.json`, không cần GPU, chạy cả khi
  `--skip-generative`); `generation_quality` có thêm `coverage`, `density` (Inception-v3, so với ảnh thật cùng lớp).
- `report`: bảng `tables/selection_quality`; bảng `generation_quality` có cột Coverage / Density (file cũ -> "–").
- Config: `evaluation.coverage_k` (mặc định 5).
- Không đổi cách chọn ảnh / train: lần chạy đã có (ISIC `v13_srv`, RSNA `rsna_v4`) chỉ cần chạy lại `evaluate` +
  `report`. Đã kiểm tra trên dự đoán thật của `v13_srv`: các bảng phân loại / kiểm định không đổi.

## 1.21.4 — Colab chạy tự động
- `configs/colab/*`: E_d **tự train trong lần chạy** (cùng công thức, lưu lên Drive) thay vì dùng lại E_d của server
  (file đó không có trên Drive). Khác config server ở `encoder.e_d_from_run`; test cập nhật.
- `dass preflight --fix`: file bắt buộc bị thiếu nhưng có đúng một bản trong thư mục trùng tên do Drive tạo
  ("checkpoints_rsna_v2 (1)") hoặc ở thư mục cha (bố cục cũ) -> chép về đúng chỗ; nhiều bản -> không đoán. Split của
  lần chạy khác không bao giờ được dùng làm split tham chiếu. Thiếu split tham chiếu -> nói rõ không tạo lại được. Có test.
- Notebook chạy được bằng *Run all*: hàm `ok()` sau mỗi lệnh `!dass` (mã thoát `_exit_code` của Colab) -> lệnh lỗi
  dừng notebook tại ô đó; ô `preflight --fix` đặt sau ô tiện ích; `label-stats`, `fingerprint` không chặn; ô train của
  DenseNet121 / ViT-B16 / SwinT để dạng comment (không chạy khi Run all).

## 1.21.3 — preflight chịu được Drive mất kết nối
- `dass preflight`: đường dẫn không đọc được (Google Drive FUSE ngắt, Errno 103) -> báo "LỖI ĐỌC" kèm cách mount lại,
  thay vì dừng bằng traceback (lần chạy RSNA trên Colab 2026-10-11). Có test.
- Thông báo thiếu split tham chiếu (`data.split.expected`) nói rõ cần chép file nào, từ đâu.

## 1.21.2 — chạy cấu hình server trên Colab
- `configs/colab/{rsna_pneumonia,isic2016}.yaml`: đúng cấu hình server (3 CNN EfficientNetV2B0 / ResNet50 /
  ConvNeXtTiny, 3 seed, thiết kế B, E_d dùng lại `rsna_v3_srv` / `v12_srv`) với đường dẫn Google Drive; run_tag
  `rsna_v4` / `v13`. Test: khác config server chỉ ở `paths` và `data.source`.
- `dass preflight`: kiểm tra trước khi chạy (không cần GPU) — dữ liệu gốc, GAN, split tham chiếu, E_d dùng lại; số dự
  đoán đã có; file M0b / M0c thừa trong thư mục dự đoán. Thoát mã 1 nếu thiếu mục bắt buộc. Có test.
- Notebook: mặc định `configs/colab/rsna_pneumonia.yaml`; ô `preflight`; ô train theo từng (model, seed) cho 3 CNN
  (chạy lần lượt, Colab ngắt chỉ chạy lại ô đang dở); DenseNet121 / ViT-B16 / SwinT tách sang mục tuỳ chọn; thêm bảng
  `auc_by_split`.

## 1.21.1 — rà soát code theo thiết kế B (không đổi cách chọn ảnh / cách train)
- `evaluate`: chất lượng ảnh sinh tính **theo từng lớp** (cột `class`). Thiết kế B có ảnh sinh ở cả hai lớp nhưng trước
  đây chỉ lớp thiểu số được đánh giá; nay thêm khối lớp đa số (KID / FID / đa dạng / SSIM / chỉ số học thuộc so với ảnh
  thật lớp đa số; AUC thật-vs-sinh để trống, xem `scripts/shortcut_probe.py`). Bảng `generation_quality` có cột
  `Class`, tô đậm trong từng lớp.
- `evaluate`: hàng `pool / all candidates` là **đúng phần pool đã dùng để chọn** (thiết kế B: ⌈k·s⌉ ảnh đầu — ISIC 464,
  RSNA 5.642), không phải cả file pool (705 / 9.695). Hàm chung `data.variants.selection_budget` cho `select` và
  `evaluate` (refactor, lựa chọn không đổi; có test).
- `check_single_protocol` chặn thêm việc trộn `filter_majority` trong một thư mục dự đoán (CHANGELOG 1.19.0 đã ghi
  nhưng trước đây chỉ kiểm tra lúc train).
- `.npz` lưu thêm `hist_<metric>`: metric từng epoch của giai đoạn fine-tune và head (`hist_head_…`) — để đọc đường val
  AUC / loss (ví dụ ResNet50 ISIC chọn epoch 1). Chỉ thêm thông tin, không thuộc giao thức train.
- `prepare` (thiết kế B): in s, pool mỗi lớp, kích thước tập train M1–M6; cảnh báo sớm nếu mất cân bằng < 1 / (1 − q).
- Sửa chú thích sai của `OVERSAMPLE_MATCHED` (mô tả nhầm M8r).
- Không đổi (đổi là đổi giao thức -> cần run_tag mới, khai báo trước): epoch 0 (chỉ head) không được chọn; val AUC lúc
  train dùng `tf.keras.metrics.AUC` 200 ngưỡng; 3 seed; thiết kế B không có M0b. Ghi trong GUIDE mục 6–7.
- Lần chạy đã có (`v13_srv`, `rsna_v4_srv`): chỉ cần chạy lại `evaluate` + `report` để có khối lớp đa số và hàng pool
  đúng; không train lại.

## 1.21.0 — thiết kế B là thiết kế chính (người dùng quyết định)
- `configs/_base_/` + schema: `selection.design: source_balanced`, `balanced_synth_ratio: 0.5`, `filter_majority:
  true`, `oversample_variant: false`; `evaluation`: họ chính H1 M6 vs M1, H2 M6 vs M0, tên hiển thị "ROS + Balanced
  GAN: …", nhóm "Real Data Baseline" / "ROS + Class-balanced GAN (StyleGAN2-ADA)". Không đổi thuật toán nào.
- `run_tag`: ISIC `v12` -> **`v13`**, RSNA `rsna_v3` -> **`rsna_v4`** (cùng GAN, cùng split). Colab tự train E_d;
  `configs/server/{isic2016,rsna_pneumonia}.yaml` dùng lại E_d của `v12_srv` / `rsna_v3_srv`.
- `configs/server/*_designB.yaml` chỉ còn là tên cũ của config server thường. Đã đối chiếu: cấu hình resolve của
  `v13_srv` / `rsna_v4_srv` **trùng từng byte** với 1.20.1 (kết quả đang chạy trên server không bị ảnh hưởng).
- Thiết kế A giữ làm profile **`configs/experiments/design_a.yaml`** (design minority_only, M0b, họ chính và tên hiển
  thị cũ, E_d tự train). Ghép với `--set paths.run_tag=<v12 | rsna_v3 | …>` cho ra cấu hình **trùng từng byte** với
  các lần chạy A trước 1.21.0 (Colab và server).
- Test: thiết kế B là mặc định của cả hai thực nghiệm; profile A khôi phục đúng công thức gốc và chỉ khác ở
  `selection` / `evaluation`; config server và tên `*_designB` resolve giống hệt.
- Tài liệu (README, GUIDE, CLAUDE.md, WORKFLOW, ARCHITECTURE, RESULTS_FORMAT, markdown notebook) viết lại theo thiết
  kế B; thiết kế A mô tả như thiết kế trước, báo cáo riêng. Caption bảng significance: Holm trong từng model × họ.

## 1.20.0 — thiết kế B bỏ M0b / M0c (người dùng quyết định)
- `configs/server/{isic2016,rsna_pneumonia}_designB.yaml`: `selection.oversample_variant: false` -> không train M0b
  (ROS) và M0c (ROS cùng kích thước). ROS vẫn nằm TRONG M1–M6 (lớp thiểu số = ảnh thật + ROS + s ảnh sinh).
- Kiểm tra config: `design: source_balanced` không còn bắt buộc `oversample_variant = true`.
- Họ giả thuyết chính mới (khai báo trước khi train ResNet50 / ConvNeXtTiny ISIC): H1 DASS vs Random, H2 DASS vs
  Imbalanced (M0). H1–H3 của 1.18.0 không còn dùng.
- ISIC `v13_srv`: dự đoán M0b / M0c của EfficientNetV2B0 chuyển sang `results_v13_srv/predictions_archived_M0b_M0c/`
  (không xoá). Ablation trọng số M6 (chỉ val, EfficientNetV2B0, 3 seed): W0 (0,4; 0,4; 0,2) 0,8256, W1 (0,3; 0,3; 0,4)
  0,8244, W2 (0,25; 0,25; 0,5) 0,8204, W3 (0,2; 0,3; 0,5) 0,8272 -> hơn W0 < 0,01 (ngưỡng khai báo trước) -> giữ W0.
- Đã sửa (1.20.1): `compare_pairs` bỏ cặp có đối chứng = baseline; trước đó bảng significance liệt kê trùng "DASS vs M0" (vừa trong `comparisons` vừa so tự động với
  baseline) -> Holm tính 3 phép thử thay vì 2; (2) ResNet50 ISIC dừng ở epoch fine-tune 1 (lr 1e-5) ở hầu hết lần chạy.

## 1.19.0 — thiết kế B lọc CẢ HAI lớp (`selection.filter_majority`)
- Người dùng chọn lọc đối xứng: `selection.filter_majority: true` (chỉ dùng với `design: source_balanced`; mặc định
  false). Pool ảnh sinh lớp đa số ⌈k·s⌉ ảnh (seed gen_seed + 1); mỗi biến thể chọn s ảnh bằng CÙNG tiêu chí với lớp
  thiểu số, margin ĐẢO CHIỀU (S⁺ = giống lớp đa số, S⁻ = giống lớp thiểu số, trong E_v / E_d); M1 ngẫu nhiên (seed
  + 1), M5 đa dạng trong lớp đa số, M6 S_DASS. Lưu `checkpoints_<run>/data/selections_majority.json`. Phần ROS và
  ảnh nhân bản của M0c giữ nguyên, dùng chung. `.npz` ghi `filter_majority`; trộn hai kiểu -> báo lỗi.
- Bật trong `configs/server/{rsna_pneumonia,isic2016}_designB.yaml`. CHƯA kiểm chứng trên val trước lần chạy chính
  (val 1.17 dùng lớp đa số không lọc) -> lần chạy RSNA `rsna_v4` là lần đầu đánh giá kiểu lọc này; nêu trong bài.
- Giữ nguyên giả thuyết H1–H3 của 1.18.0.
- Đối chiếu khi chạy (1.18.0): M1 thiết kế B trùng tuyệt đối M8r; M6 trùng M8 99,5 % (9 / 3.761 ảnh khác) do tính
  lại embedding trên GPU không tất định (chênh tối đa E_v 1,7e-3, E_d 2,4e-2) -> điều kiện kiểm tra: M1 trùng tuyệt
  đối, M6 trùng ≥ 99 %.

## 1.18.0 — thiết kế B (`selection.design: source_balanced`), AUC train / val / test
- `selection.design` (mặc định `minority_only` = công thức gốc, kết quả cũ không đổi). `source_balanced` (thiết kế B):
  MỌI biến thể M1–M6 = ảnh thật cân bằng bằng ROS (đúng tập nhân bản của M0b) + s = q × (ảnh thật lớp đa số) ảnh sinh
  MỖI lớp (q = `balanced_synth_ratio`); ảnh sinh lớp thiểu số chọn theo tiêu chí của từng biến thể trong ⌈k·s⌉ ảnh đầu
  pool (k = 1,5); ảnh sinh lớp đa số dùng chung, KHÔNG lọc (seed gen_seed + 1); thêm M0c (cùng kích thước, toàn ảnh
  thật nhân bản). M6 / M1 của thiết kế B = M8 / M8r của 1.17 (không tạo M8 / M8r khi bật thiết kế B).
- `configs/server/rsna_pneumonia_designB.yaml` (`rsna_v4`), `configs/server/isic2016_designB.yaml` (`v13`): q = 0,5,
  E_d dùng lại của `rsna_v3_srv` / `v12_srv`.
- **Giả thuyết khai báo trước khi chạy test** (họ chính, Holm riêng): H1 M6 vs M1 (DASS vs ngẫu nhiên), H2 M6 vs M0c
  (ảnh sinh vs ảnh thật lặp lại, cùng kích thước), H3 M6 vs M0b (ROS gốc; đọc như không kém hơn: cận dưới 95% CI
  của ΔAUC > −0,01). Trên val (1.17): H1 +0,0036, H2 +0,0027, H3 +0,0007 — hiệu ứng nhỏ so với CI test (RSNA khoảng
  ±0,011), có thể không đạt ý nghĩa. RSNA chạy trước; ISIC là phép thử độc lập (thiết kế B được phát triển trên RSNA).
- `.npz` ghi thêm `y_train` / `p_train` (dự đoán trên ảnh THẬT của tập train, không gồm ảnh nhân bản / ảnh sinh) và
  `design`; `classification_runs` có `train_roc_auc`; bảng mới `tables/auc_by_split` (Train / Val / Test AUC +
  Train − Test). Trộn hai thiết kế trong một thư mục dự đoán -> báo lỗi.
- Tên hiển thị M0c: "ROS (size-matched)". `scripts/shortcut_probe.py` chấm thêm M0c.

## 1.17.3 — dọn code
- Bỏ `selection.div_normalization` và `selection.diversity_start` (1.14.0): chưa từng bật ở lần chạy nào (chỉ chạy thử
  một lần với tag tạm đã xoá). `greedy_dass_select`, `diversity_only_select`, `select_all_methods` trở về đúng bản
  1.13 — đã kiểm tra tái tạo y hệt `selections.json` của ISIC `v12` và RSNA `rsna_v3` (M0–M6).
- `pipeline.pool.resolve_pool`, `pipeline.stages.select.crossfit_md_scores`: đổi từ tên nội bộ (`_…`) sang công khai
  vì các script dùng trực tiếp.
- `configs/_base_/selection.yaml`: ghi chú M0b đặt lại cạnh `oversample_variant`; ghi chú M8 nêu M8r / M0c.
- CLAUDE.md: liệt kê các tuỳ chọn khám phá (synth_fraction, balanced_synth_ratio -> M8 / M8r / M0c, cross-fitting).

## 1.17.2 — đối chứng cùng kích thước M0c
- M8 / M8r có nhiều ảnh train hơn M0b (RSNA q = 0,5: 22.566 so với 15.044) -> so M8 với M0b lẫn "nội dung ảnh sinh"
  với "train nhiều hơn". Thêm **M0c_real_oversample_matched** (khi `balanced_synth_ratio` > 0): cùng kích thước với
  M8 nhưng toàn ảnh THẬT nhân bản (lớp thiểu số n_select + s bản sao, lớp đa số s bản sao). M8 vs M0c chỉ khác "s ảnh
  mỗi lớp là ảnh sinh hay ảnh thật nhân bản". `assemble_variant(majority_extra_real=...)`: bản sao lớp đa số (`dup_`).
- Quy tắc quyết định (ghi TRƯỚC khi xem val 3 seed của M8): khoá cấu hình và chạy test chỉ khi trung bình val AUC
  3 seed của M8 hơn CẢ M0b lẫn M0c ít nhất 0,003.

## 1.17.1 — đối chứng M8r
- Khi `selection.balanced_synth_ratio` > 0, thêm **M8r_ros_balanced_random**: như M8 (ROS + cùng số ảnh sinh mỗi lớp,
  cùng ảnh nhân bản, cùng ảnh sinh lớp đa số) nhưng ảnh sinh lớp thiểu số chọn NGẪU NHIÊN (seed như M1) trong cùng
  ⌈k·s⌉ ảnh đầu của pool -> M8 vs M8r đo riêng đóng góp của DASS khi đã không còn đường tắt.

## 1.17.0 — M8: ROS + ảnh sinh cân bằng hai lớp
- `selection.balanced_synth_ratio` q (mặc định 0 = tắt, kết quả cũ không đổi). q > 0 thêm biến thể
  **M8_ros_balanced_synth**: ảnh thật lớp thiểu số cân bằng bằng ROS (đúng tập nhân bản của M0b), rồi thêm CÙNG số ảnh
  sinh s = q × (ảnh thật lớp đa số) vào MỖI lớp — lớp thiểu số: chọn bằng công thức M6 trong ⌈k·s⌉ ảnh đầu của pool;
  lớp đa số: không lọc, seed gen_seed + 1. Đây là cách DUY NHẤT vừa cân bằng lớp vừa làm nguồn ảnh (thật / sinh) độc
  lập với nhãn (giải hai điều kiện: R₁ + d = R₀ và s₁ = s₀). So trực tiếp với M0b: khác biệt chỉ là ảnh sinh thêm.
- `pipeline.pool._resolve_pool(label=...)`: pool cùng lớp có thư mục / zip riêng (không ghi đè nhau); tên mặc định giữ
  nguyên. `scripts/shortcut_probe.py`: ảnh sinh lớp đa số để chấm dùng pool riêng `_probe`, seed gen_seed + 2 (khác
  seed + 1 mà M7 / M8 train), chấm thêm M8.
- Bảng: M8 xếp cuối, nhóm "Class-balanced Synthetic (no source shortcut)". Có test.

## 1.16.0 — tỉ lệ ảnh sinh (`selection.synth_fraction`)
- `selection.synth_fraction` f ∈ (0, 1], mặc định 1 (công thức gốc, kết quả cũ không đổi). f < 1: M1–M6 chọn
  round(f × n) ảnh sinh từ ⌈k × f × n⌉ ảnh ĐẦU của pool (giữ đúng k = 1,5; pool sinh tuần tự cùng seed nên không
  sinh lại); phần còn lại của lớp thiểu số bù bằng ảnh thật nhân bản (`data.variants.ros_fill`, cùng seed -> mọi biến
  thể cùng tập ảnh nhân bản). Mọi biến thể vẫn cùng tổng số ảnh, cân bằng 1 : 1. M0, M0b không đổi. Chưa hỗ trợ M7.
- `.npz` ghi `synth_fraction`; trộn hai tỉ lệ trong một thư mục dự đoán -> báo lỗi.
- `pipeline.stages.train.variant_inputs`: ghép đầu vào mọi biến thể, dùng chung cho `train` và
  `scripts/train_variant_val.py`. Có test.

## 1.15.0 — bỏ train 2 giai đoạn
- Người dùng quyết định: gỡ hẳn tuỳ chọn train 2 giai đoạn của 1.13.0 (`classifier.finetune_real_epochs`,
  `classifier.finetune_real_lr`, kết quả `<phương pháp>+FT`). Lý do ghi nhận: chỉ giúp nhẹ ở ISIC (≈ +0,01 AUC, giai
  đoạn B được nhận 8/21 lần), không tác dụng ở RSNA (2/21), không làm ảnh sinh vượt ROS.
- `engine/trainer.py`, `pipeline/stages/train.py` trở về đúng một luồng train của 1.12.0 (head -> fine-tune, chọn epoch
  theo `monitor`, ghi `monitor` vào `.npz`). Bỏ `FINETUNE_SUFFIX`, tên / nhóm / thứ tự "+FT" trong bảng, test liên quan.
- Kết quả `+FT` đã chạy (ISIC `v12`, RSNA `rsna_v3`, EfficientNetV2B0) KHÔNG xoá: chuyển sang
  `results_<run>/predictions_two_stage_removed/`; `evaluate` / `report` chạy lại chỉ còn M0–M6 + M0b.
- Giữ nguyên mọi thay đổi khác (Holm theo họ, tuỳ chọn chọn ảnh, cross-fitting E_d của 1.14.0).

## 1.14.0 — rà soát công thức: họ kiểm định, chuẩn hoá đa dạng, cross-fitting E_d
Rà lại mọi công thức (margin, DASS, KID, bootstrap, Holm, class weight, ngân sách, học thuộc): không có lỗi tính
toán. Sửa / bổ sung:
- **Holm theo họ** (có hiệu lực ngay): `evaluation.primary_comparisons` (mặc định M6 vs M0b, M6 vs M1, M6 vs M0) là
  họ chính khai báo trước; còn lại là họ khám phá. `significance_vs_baseline` có cột `family`; `p_holm` hiệu chỉnh
  riêng trong mỗi họ của từng backbone (trước: một họ chung ~22 phép, gồm cả cặp `+FT` trùng hệt bản gốc -> quá bảo
  thủ). Bảng thêm cột "Family", họ chính xếp trước. Chạy lại `evaluate` (không cần train lại). Kết luận ISIC `v12` /
  RSNA `rsna_v3` không đổi (không so sánh nào có ý nghĩa sau Holm, kể cả trong họ chính).
- `MacroRecall`: p = 0,5 tính là dương (như `binary_metrics`); trước khác ở đúng biên. Không còn dùng để chọn epoch.
- Tuỳ chọn mới, MẶC ĐỊNH GIỮ CÔNG THỨC GỐC (bật -> run_tag mới, chọn trên val):
  - `selection.div_normalization: per_round | fixed` — `fixed`: min / max của S_div lấy ở vòng đầu rồi giữ cố định
    (trọng số thật của đa dạng không đổi theo vòng).
  - `selection.diversity_start: first | medoid` — ảnh đầu tiên của M5.
  - `encoder.e_d_crossfit_folds: K` (K >= 2) — M_d cross-fitted: K E_d, mỗi cái bỏ ra 1/K ảnh train, margin so với
    đúng phần ảnh nó không học, lấy trung bình qua K. Tốn K lần train E_d. Đã chạy thử trên GPU (ISIC, K = 2).
- Tài liệu: trọng số thật của đa dạng (≈ 1/5 biên độ với γ = 0,5), bootstrap chỉ đo dao động do test, `kid_std`
  đánh giá thấp với ISIC, các hạn chế thiết kế ở trên.

## 1.13.1 — train từng seed một
- `dass run`: stage `train` gọi MỘT tiến trình cho mỗi (model, seed), lần lượt (trước: một tiến trình cho mọi seed của
  một model). Lần chạy ngắn hơn (vừa giới hạn giờ GPU), RAM / VRAM giải phóng giữa các seed, bị ngắt chỉ mất seed đang
  chạy. `dass train --model X --seeds S` vẫn chạy được từng seed bằng tay. Kết quả không đổi (mỗi seed độc lập).

## 1.13.0 — tuỳ chọn train 2 giai đoạn (fine-tune chỉ trên ảnh thật) — ĐÃ BỎ ở 1.15.0
- `classifier.finetune_real_epochs` (mặc định 0 = tắt), `classifier.finetune_real_lr` (5e-6): sau khi train một biến
  thể (giai đoạn A, không đổi), train tiếp từ CHÍNH model A, chỉ trên ảnh thật cân bằng bằng ROS (tập train của M0b,
  giống nhau cho mọi biến thể), lr nhỏ; chọn epoch theo `monitor` và chỉ nhận epoch tốt hơn model A trên val (không có
  -> giữ A). Lưu thêm `<phương pháp>+FT` (`.npz` ghi `finetune_real_epochs`, `finetune_real_lr`). M0 không có giai
  đoạn B; `M0b+FT` (ROS -> ROS, cùng số epoch) là đối chứng. A đã có (`.npz` + trọng số) -> chỉ chạy giai đoạn B.
- Mục đích: làm yếu shortcut "dấu vết GAN = lớp thiểu số" (AUC thật-vs-sinh ≈ 0,99) mà vẫn giữ phần có ích của ảnh
  sinh. Thêm sau khi đã xem test ISIC `v11` -> nêu trong bài; tham số (5 epoch, 5e-6) đặt trước, không dò trên test.
- Bảng: `+FT` có tên "<tên gốc> + real fine-tune", nhóm "Two-stage: + real fine-tune", xếp sau các phương pháp gốc.

## 1.12.0 — chọn epoch theo `val_auc`; ISIC `v12`, RSNA `rsna_v3`
- Người dùng quyết định: `classifier.monitor` `val_macro_recall` -> **`val_auc`** (classifier và E_d). Lý do: khớp chỉ
  số chính (ROC-AUC), không phụ thuộc ngưỡng 0,5 (không thiên vị giữa M0 mất cân bằng và biến thể cân bằng), ít nhiễu
  với val nhỏ. Ở ISIC `v11` (server): 65 % lần chạy chọn epoch ≤ 3, tương quan val AUC – test AUC = −0,12. Quyết định
  sau khi đã xem test của `v11` -> nêu trong bài; `v11` / `rsna_v2` giữ nguyên, báo cáo như phân tích độ nhạy.
- `run_tag`: ISIC `v11` -> `v12`, RSNA `rsna_v2` -> `rsna_v3` (cùng GAN, cùng split: `split.expected` vẫn trỏ tới
  `checkpoints_rsna_v2/data/real_val_split.json`). E_d đổi theo tiêu chí mới -> `select` chạy lại.
- `.npz` ghi thêm `monitor`; `protocol_mismatch` / `check_single_protocol` chặn trộn hai tiêu chí. Thư mục
  `*_superseded/` bỏ trường chưa ghi (`.npz` cũ giữ nhãn cũ). Có test.

## Chưa phát hành — chạy trên dsserver (bị ngắt theo giờ GPU)
- `utils.copy_atomic`: chép ra file tạm rồi `os.replace`. Dùng cho `best.pkl` / `latest.pkl` của GAN và trọng số E_d:
  bị ngắt giữa lúc chép (Ctrl+C khi hết giới hạn 2 giờ của server) không còn để lại checkpoint ghi dở, làm resume GAN
  hoặc `sample` / `select` lỗi. Có test.
- `probe_auc`: nhãn dòng val đổi từ "val (khách quan)" thành "val (E_d chỉ dùng để chọn epoch)" — E_d dùng val để
  early stopping nên số này vẫn hơi lạc quan.
- Chỉ số học thuộc trong `generation_quality` (`evaluation.generative.memorization_stats`): `nn_dist_median`,
  `nn_dist_ratio`, `near_copy_rate` — khoảng cách tới ảnh train gần nhất của ảnh sinh so với ảnh val thật. Bảng báo cáo
  thêm cột "NN ratio", "Near-copy" (file cũ không có cột -> "–"). Có test.

## 1.11.0 — classifier không can thiệp dữ liệu cho mọi bộ dữ liệu; ISIC `v11`
- Người dùng quyết định: cả hai bộ dữ liệu train classifier **không augmentation** và **M0 không class weight** (M0 =
  baseline mất cân bằng thật; ROS là baseline cân bằng bằng ảnh thật). Trước đây chỉ RSNA như vậy (1.8.2, 1.9.1),
  ISIC `v10` có cả hai.
- `configs/_base_/classifier.yaml` + `ClassifierConfig`: `augment: false`, `baseline_class_weight: false` là mặc định.
  Bỏ phần ghi đè `classifier:` trong `configs/datasets/rsna_pneumonia.yaml` (nay trùng mặc định); cấu hình của RSNA
  không đổi, `rsna_v2` chạy tiếp.
- ISIC: `run_tag` `v10` -> **`v11`** (cùng GAN `v5`, cùng split, k = 1,5). `v10` giữ nguyên trên Drive, báo cáo riêng
  (phân tích độ nhạy theo giao thức classifier).
- Test: classifier của ISIC và RSNA giống hệt; hai experiment chỉ khác ở `paths`, `data`, `generator`, `evaluation`.
- Tài liệu (README, GUIDE, CLAUDE.md, WORKFLOW, notebook) cập nhật theo giao thức chung.

## 1.10.2 — README viết lại, thêm requirements
- `README.md` viết lại theo cấu trúc chuẩn của repo nghiên cứu (tiếng Anh, cho reviewer): tổng quan + sơ đồ pipeline
  (mermaid), phương pháp, các phương pháp so sánh, bộ dữ liệu (ISIC 2016, RSNA Pneumonia), giao thức đánh giá, cài đặt,
  chuẩn bị dữ liệu, cách chạy, kết quả đầu ra, cấu trúc repo, tái lập, phát triển, trích dẫn, tài liệu tham khảo.
- `requirements.txt` (chạy pipeline trên Colab; không có torch / tensorflow vì Colab cài sẵn đúng bản CUDA) và
  `requirements-dev.txt` (máy cục bộ, test). `pyproject.toml` ghi phiên bản tối thiểu cho các thư viện lõi.
  `tests/regression/test_requirements.py` giữ ba file khớp nhau.

## 1.10.1 — thêm bộ dữ liệu mới không "dính" bộ cũ
Rà soát việc thêm bộ dữ liệu: code không có nhánh riêng cho bộ dữ liệu nào, nhưng có ba chỗ dễ dính dữ liệu cũ khi copy
config rồi quên đổi tên. Thêm cơ chế chặn, không đổi kết quả của ISIC / RSNA:
- **Ổ tạm cục bộ:** `<local_root>/<data.name>/.owner.json` ghi nguồn (kiểu, thư mục ảnh). Cấu hình khác nguồn mà trùng
  `data.name` -> `Context` dừng (trước đây nguồn `folders` / `csv` sẽ trộn ảnh hai bộ dữ liệu vào cùng thư mục, split
  mới tạo ra không báo lỗi). Cùng nguồn, khác run / `--tag` / smoke vẫn dùng chung.
- **GAN:** `gan_state.json` của GAN train mới ghi `data_name` và `split_sha1`; `gan` và mọi stage lấy pool (`sample`,
  `select`, `train`, `evaluate`) kiểm tra khớp, khác -> dừng. GAN đã có (ISIC `v5`, RSNA `rsna`) chưa ghi -> bỏ qua
  (vẫn được giữ bằng `split.expected` / test regression).
- **Chỉ số lớp:** cảnh báo khi lớp thiểu số không phải lớp 1 (metric như sensitivity, PR-AUC tính cho lớp 1).
- WORKFLOW mục 5: bảng khoá bắt buộc đổi khi copy config, việc nên kiểm tra, giới hạn hiện tại (định dạng nguồn,
  mapping bệnh nhân của DICOM chỉ cho dữ liệu NIH, nhóm con cần metadata). `_template.yaml` ghi chú tương ứng.

## 1.10.0 — loại Brain Tumor khỏi dự án
- Người dùng quyết định: bỏ Brain Tumor khỏi dự án và bài báo (AUC chạm trần khoảng 0,99, không phân biệt được các
  phương pháp). Dự án còn hai bộ dữ liệu: **ISIC 2016** và **RSNA Pneumonia**.
- Xoá: `configs/datasets/brain_tumor.yaml`, `configs/experiments/brain_tumor_dass.yaml`,
  `notebooks/archive/brain_tumor_stylegan2ada_dass_pipeline_v1.ipynb`, các test chỉ dành cho Brain (đường dẫn
  artefact, GAN 3 kênh `checkpoints_bt`).
- Giữ nguyên các tính năng chung (không có nhánh `if dataset == …` nào cho Brain): nguồn `folders`, `force_grayscale`,
  gộp kênh cho GAN 3 kênh, `split.group_regex`. Test của chúng đổi sang dữ liệu giả lập không mang tên Brain. Test khoá
  thuật toán `stratified` được giữ (đổi tên): GAN `rsna` gắn với split `rsna_v2` dựa vào thuật toán này.
- Ví dụ lệnh, notebook (`EXPERIMENT` mặc định = RSNA), README, GUIDE, CLAUDE.md, WORKFLOW chuyển sang ISIC + RSNA.
  Các mục CHANGELOG cũ giữ nguyên (lịch sử).
- **Không đụng Drive:** kết quả Brain (`…/BrainTumor_GAN/`: `checkpoints_bt*`, `results_bt*`) vẫn còn nguyên.

## 1.9.1 — RSNA: M0 không class weight
- `configs/datasets/rsna_pneumonia.yaml`: `classifier.baseline_class_weight: false` (người dùng quyết định: RSNA không
  can thiệp dữ liệu ở classifier của bất kỳ phương pháp nào — không augmentation, không class weight cho M0, như
  `v9` / `bt_v4`). Ở 1.8.2 chỉ tắt augmentation, class weight của M0 bị giữ do hiểu sai yêu cầu.
- Chỉ ảnh hưởng M0 của RSNA. ResNet50 M0 (3 seed) đã train có class weight: chạy `train --model ResNet50
  --archive-mismatched` -> 3 file đó chuyển sang `predictions_superseded/augment-False__class_weight-True/`, train lại
  M0 (khoảng 30 phút trên L4); các biến thể khác khớp giao thức nên giữ nguyên. Tên trong bảng tự thành "Imbalanced
  Baseline" (không hậu tố "(class-weighted)"). ISIC / Brain Tumor không đổi.

## 1.9.0 — đóng các điểm còn mở sau khi rà soát toàn bộ code
Không đổi cách train, cách chọn ảnh hay bất kỳ kết quả nào đã có; chỉ thêm phép đo, truy vết và sửa lỗi nhỏ.

**Thống kê (`evaluate`)**
- `significance_vs_baseline`: thêm `delta_auc_seed_mean` / `delta_auc_seed_std` (ΔAUC ghép cặp theo seed, khớp bảng
  mean ± std; bootstrap trên ensemble chỉ đo dao động do mẫu test) và `p_holm` (Holm–Bonferroni trong mỗi model × k).
  Bảng `significance` thêm cột `p (Holm)`, `ΔAUC per seed`.
- `summary_stats`: chỉ 1 seed -> std = NaN, bảng in mean (trước đây "± 0.000" dễ hiểu nhầm). `summary_stats(by=…)`.

**Phân tích nhóm con (RSNA, đăng ký trước kết quả test)**
- Tuỳ chọn `evaluation.subgroup_columns` (mặc định rỗng; RSNA: `[ViewPosition]` từ `dicom_metadata.csv`). Module
  `evaluation/subgroups.py` (numpy / sklearn): AUC / PR-AUC trong từng nhóm AP / PA, ΔAUC trong nhóm (Holm trong mỗi
  model × nhóm), mốc AUC chỉ dùng tư thế, tỉ lệ "trông giống AP" trong ảnh dương thật / pool / ảnh mỗi phương pháp
  chọn (probe logistic trên E_v từ `embeddings.npz`). Metrics `classification_by_subgroup[_runs]`,
  `significance_by_subgroup`, `subgroup_reference`, `subgroup_share` + bảng cùng tên. Chạy trong `evaluate`, không GPU.
- `train` lưu `test_files` (tên ảnh test `lớp/tệp` đúng thứ tự dự đoán) trong `.npz`; `build_dataset` giữ
  `file_paths`. `.npz` cũ: dựng lại thứ tự từ split (lớp theo cấu hình, tên tăng dần), chỉ khi nhãn khớp.

**Truy vết** (nguyên nhân sự cố EfficientNetV2B0 train bằng code cũ)
- `utils.code_version()` (commit git, `-dirty` nếu sửa chưa commit). Đầu mỗi `train` in một dòng: commit, phiên bản,
  augment, profile, phương pháp có class weight, seeds. `.npz` lưu `code_version`, `dass_version`.
- `run_manifest.json`: `stages.<stage>` lưu riêng commit, phiên bản và config của từng stage (trước đây config cấp
  trên cùng bị ghi đè bởi stage gần nhất).

**Lỗi nhỏ**
- DICOM MONOCHROME1: đảo theo 2^BitsStored − 1 thay vì giá trị lớn nhất của từng ảnh (RSNA là MONOCHROME2, không ảnh
  hưởng).
- KID dừng sớm của GAN dùng `generator.trunc_psi` như lúc sinh pool (đang là 1,0 nên không đổi kết quả).
- `load_all_runs` đóng file `.npz`; giá trị trong `probs` thêm phần tử thứ ba (tên ảnh test | None).
- Chú thích bảng `.tex` bằng tiếng Anh (cùng ngôn ngữ với tên phương pháp).

**Tài liệu**: GUIDE (phiên bản, ba bộ dữ liệu, RQ6, mục 5.2 Holm + ΔAUC theo seed, mục 5.5 nhóm con, mối đe doạ:
shortcut tư thế, tắt augmentation không trung lập với ROS, M7 / phân tích độ nhạy kèm lệnh chạy riêng), CLAUDE.md,
README, RESULTS_FORMAT, notebook (ô evaluate in thêm các bảng nhóm con).

## 1.8.4 — RSNA: GAN gắn với split đã train
- `configs/datasets/rsna_pneumonia.yaml`: `data.split.expected: checkpoints_rsna_v2/data/real_val_split.json` (như
  Brain Tumor). GAN `rsna` train trên phần train của split `rsna_v2`; mọi lần chạy dùng GAN này (run_tag mới như
  `rsna_v3`, hoặc `--tag`) phải có đúng split đó, nếu không `Context` dừng với lỗi "GAN dùng lại có thể đã thấy ảnh
  val/test" -> chặn rò rỉ val / test qua GAN. Với chính `rsna_v2`: split so với chính nó, không đổi gì.

## 1.8.3 — `train --archive-mismatched`
- Dự đoán `.npz` đã có nhưng train theo giao thức khác cấu hình hiện tại (augmentation / class weight) vẫn bị chặn như
  trước; thêm cờ `--archive-mismatched` để **chuyển** (không xoá) `.npz` sang
  `results_<run>/predictions_superseded/<giao thức>/` và trọng số trên Drive sang
  `checkpoints_<run>/classifiers_superseded/<giao thức>/`, rồi train lại. Trùng tên thì thêm hậu tố, không ghi đè.
  Thư mục `predictions/` vì thế chỉ chứa một giao thức; `evaluate` không đọc thư mục superseded.
- Lý do: RSNA `rsna_v2` có một phần EfficientNetV2B0 đã train CÓ augmentation (trước khi Colab lấy bản 1.8.2); các
  kết quả đó được giữ lại trong thư mục superseded.

## 1.8.2 — RSNA: classifier không augmentation
- `configs/datasets/rsna_pneumonia.yaml`: `classifier.augment: false` (người dùng quyết định, trước khi train
  classifier RSNA). Mọi biến thể của RSNA cùng không augmentation nên vẫn so sánh công bằng; khác `v10` / `bt_v5` (có
  augmentation) -> nêu trong bài báo. Class weight cho M0 giữ nguyên (bật); E_d vẫn train có augmentation; ADA của
  GAN không đổi. ISIC / Brain Tumor không đổi. Test: classifier RSNA chỉ khác ISIC ở `augment`.

## 1.8.1 — RSNA: GAN không học bản lật ngang
- `configs/datasets/rsna_pneumonia.yaml`: `generator.mirror: false`. X-quang ngực không đối xứng trái / phải; với
  `mirror: true`, khoảng một nửa ảnh sinh sẽ có tim bên phải và chữ L / R bị ngược. Mọi tham số GAN khác giống ISIC /
  Brain Tumor (có test). Chốt trước khi train GAN RSNA lần đầu; ISIC / Brain Tumor không đổi. Classifier vẫn lật ngang
  ngẫu nhiên khi train (profile `upright`), như nhau cho mọi phương pháp.
- Notebook (`scripts/build_colab_notebook.py`): `show()` / `table()` đọc lại thư mục kết quả từ cấu hình mỗi lần gọi;
  trước đây `RESULTS` chỉ tính một lần nên sau khi đổi run_tag vẫn hiện hình của run cũ.

## 1.8.0 — RSNA `rsna_v2`: loại ảnh "Exclude", dùng toàn bộ dữ liệu
- Tuỳ chọn mới `data.source.exclude_labels` (mặc định rỗng; chỉ cho `dicom_csv` + nhãn MD.ai): ảnh có chú thích mang
  tên này bị loại TRƯỚC bước 1 ảnh / bệnh nhân. Không được trùng `positive_labels`.
- RSNA: `exclude_labels: [Exclude]` (106 ảnh: chụp nghiêng, ổ bụng, ảnh hỏng; 75 ảnh không có nhãn lâm sàng nào và
  trước đây bị xếp vào lớp âm), `subset_size: 0` (toàn bộ khoảng 12,2 nghìn ảnh thay vì 6.000), `run_tag: rsna_v2`.
  `rsna_v1` chỉ chạy đến `prepare`, giữ nguyên trên Drive.
- Ảnh cục bộ được đồng bộ khi thiết lập nguồn đổi trong cùng runtime: nguồn DICOM chuyển ảnh thiếu và xoá ảnh thừa
  (trước đây báo lỗi); `preprocess_tree` xoá ảnh đã xử lý không còn ảnh gốc. Tránh việc split mới lẫn ảnh của thiết lập
  cũ. Chỉ đụng bản cục bộ (/content); kết quả của run_tag cũ vẫn được bảo vệ bởi split lưu trên Drive.
- `label-stats`: cột "bị loại" khi có `exclude_labels`; bớt khoảng trắng phía trên hình ảnh mẫu.

## 1.7.2 — `label-stats` vẽ ảnh mẫu mỗi nhãn
- `label-stats --samples N` (mặc định 4; 0 = không vẽ): mỗi tên nhãn MD.ai một hàng gồm N ảnh ngẫu nhiên (seed), khung
  đỏ = khung của chính nhãn đó, dưới ảnh ghi lớp cuối cùng và tư thế chụp -> `results_<run_tag>/label_samples.png`
  (`Layout.label_samples_png`). Notebook có thêm ô gọi lệnh này sau `prepare`.

## 1.7.1 — lệnh `label-stats` (thống kê nhãn MD.ai theo ảnh)
- `dass -c <cấu hình> label-stats [--focus Exclude …]`: với nhãn JSON MD.ai, in theo từng tên nhãn số chú thích, số
  ảnh (nhiều khung / nhiều bác sĩ trên một ảnh chỉ tính một lần), % trên tổng số ảnh, số ảnh theo lớp cuối cùng và số
  bệnh nhân NIH; kèm các nhãn đi cùng của nhãn trong `--focus`. Chỉ đọc JSON, không chuyển ảnh, không ghi gì.
  Không đổi cách gán nhãn.

## 1.7.0 — RSNA: đọc bản phát hành MD.ai của trang RSNA, 1 ảnh / bệnh nhân
- Nguồn DICOM đọc được bản tải từ trang RSNA (xuất từ MD.ai): ảnh `Study/Series/SOP.dcm`, nhãn JSON
  `pneumonia-challenge-annotations-adjudicated-kaggle_2018.json` (dương = có chú thích trong `positive_labels`, ví dụ
  "Lung Opacity"; âm = các nhãn còn lại). Mã ảnh = StudyInstanceUID (gộp chú thích cấp ảnh và cấp ca chụp). Vẫn đọc
  được CSV kiểu Kaggle như trước.
- Mapping NIH (`pneumonia-challenge-dataset-mappings_2018.json`, tên ảnh `<mã bệnh nhân>_<số>.png`): lấy mã bệnh nhân
  NIH; `source.one_per_patient: true` giữ đúng 1 ảnh / bệnh nhân (seed) -> không rò rỉ bệnh nhân giữa train / val /
  test. Mã bệnh nhân ghi vào `dicom_metadata.csv`.
- Sửa thống kê đuôi file trong thông báo lỗi (tên file SOP UID có nhiều dấu chấm).

## 1.6.3 — RSNA: tách dữ liệu gốc và kết quả
- `configs/datasets/rsna_pneumonia.yaml`: kết quả ghi vào `RSNA Pneumonia/Result_Pneumonia` (`drive_root`), dữ liệu gốc
  đọc từ `RSNA Pneumonia` (`train_images`, đường dẫn tuyệt đối) — như Brain Tumor.
- Nguồn DICOM bỏ qua thư mục kết quả (`checkpoints_*`, `results_*`) ở MỌI cấp (thư mục kết quả có thể nằm bên trong
  thư mục dữ liệu).

## 1.6.2 — RSNA: thư mục trùng tên do Google Drive tạo
- Nguồn DICOM: thư mục cấu hình không có dữ liệu nguồn mà có đúng một bản `<tên> (N)` chứa dữ liệu -> đọc dữ liệu từ bản
  đó (cảnh báo trong log); kết quả vẫn ghi vào thư mục cấu hình. Nếu không, lỗi in nội dung các bản trùng tên.
- Khi tìm dữ liệu nguồn (.dcm / .csv / file nén) bỏ qua thư mục kết quả của pipeline (`checkpoints_*`, `results_*`):
  không nhặt nhầm CSV số liệu hay file pool .zip.

## 1.6.1 — RSNA: tìm nhãn cả trong file nén
- Nguồn DICOM: chưa thấy CSV nhãn thì giải nén các file .zip / .tar rồi tìm lại (trước đây chỉ giải nén khi thiếu ảnh).
- Không tìm thấy nhãn / ảnh -> lỗi in số file theo đuôi và tên các file không phải .dcm (chẩn đoán cấu trúc dữ liệu đã
  tải, ví dụ nhãn ở dạng JSON).

## 1.6.0 — bộ dữ liệu RSNA Pneumonia (DICOM)
- Nguồn mới `data.source.type: dicom_csv` (`data/sources/dicom_source.py`): tự tìm file `.dcm` (đệ quy; tự giải nén
  .zip / .tar ra ổ cục bộ nếu chưa giải nén) và CSV nhãn (cột `id_column` + `label_column`; nhiều dòng cùng mã -> nhãn
  lớn nhất). Ảnh không có nhãn (test của cuộc thi) bị bỏ qua. Chuyển sang PNG xám 1 kênh (đảo MONOCHROME1, co giãn ảnh
  > 8 bit). Tập con phân tầng `subset_size` (seed toàn cục). Ghi `checkpoints_<run>/data/dicom_metadata.csv` (tư thế
  chụp AP / PA, giới tính, tuổi) và in tỉ lệ AP / PA theo lớp để kiểm tra shortcut. Lần sau đọc đánh dấu
  `.ingest.json`, không quét lại Drive; đổi thiết lập nguồn mà giữ thư mục cũ -> báo lỗi.
- `configs/datasets/rsna_pneumonia.yaml` + `configs/experiments/rsna_pneumonia_dass.yaml`: 1 kênh, GAN mới
  (`gan_tag: rsna`), `run_tag: rsna_v1`, positive = `Target = 1` (đám mờ phổi), negative = còn lại, tập con 6.000 ảnh,
  chia stratified 70 / 15 / 15.
- `data.augment_profile`: `rotation_invariant` (mặc định, như cũ: lật ngang + dọc, xoay ±180°) hoặc `upright` (lật
  ngang, xoay ±10° — ảnh có hướng giải phẫu như X-quang ngực). Áp dụng cho classifier và E_d; RSNA dùng `upright`.
- Phụ thuộc mới: `pydicom`.

## 1.5.1 — sửa lỗi logic (review toàn bộ code)
- **Augmentation:** 5 lớp ngẫu nhiên (lật, xoay, zoom, độ sáng, tương phản) dùng CHUNG một seed. Keras 3 rút số bằng RNG
  không trạng thái theo bộ đếm, nên cả 5 phép biến đổi của một ảnh bị khoá vào cùng một số ngẫu nhiên (ảnh bị lật thì
  luôn tối hơn, giảm tương phản, xoay về một phía). Nay mỗi lớp một seed (`seed`, `seed + 1`, …). Lỗi này có từ notebook
  gốc: **mọi lần chạy cũ có augmentation (ISIC `v7`, Brain `bt_v3`) và mọi E_d** đã dùng augmentation tương quan. Phép
  map augmentation chạy tuần tự (trạng thái seed dùng chung, chạy song song không xác định).
- **Dự đoán `.npz` ghi nguyên tử** (file tạm + đổi tên): Colab ngắt giữa chừng không còn để lại file hỏng bị coi là
  "đã có".
- **Không dùng lại kết quả của giao thức khác:** nếu `.npz` đã có nhưng `augment` / `class_weight` lưu trong file khác
  cấu hình hiện tại -> báo lỗi (trước đây lặng lẽ bỏ qua). `evaluate` báo lỗi nếu một thư mục dự đoán trộn lần chạy có
  và không có augmentation.
- **Tên M0 khớp với cách đã train:** tên gốc là "Imbalanced Baseline"; `report` tự thêm " (class-weighted)" khi mọi lần
  chạy của phương pháp đó có class weight (đọc từ `.npz`). Bảng của `v9` / `bt_v4` không còn bị ghi sai.
- Class weight của baseline xác định bằng hằng `BASELINE`, không phụ thuộc `evaluation.baseline_method` (cài đặt báo cáo).
- `selection.pool_mult` (k) < 1 bị từ chối ngay khi nạp cấu hình.
- `pipeline/pool.py`: đóng file ảnh sau khi đọc kích thước (chỉ khi bật `match_resize_chain`).
- Sửa CLAUDE.md (mục bất biến bị dính chữ ở lần sửa 1.5.0) và checklist trong GUIDE (còn giá trị của 1.4.0).

## 1.5.0 — huấn luyện như ISIC v7, k = 1,5
- **Quay lại thiết lập huấn luyện của ISIC v7** (theo yêu cầu người dùng): `classifier.augment: true` (cùng
  augmentation cho mọi biến thể) và `classifier.baseline_class_weight: true` (M0 có class weight). Tên hiển thị của M0:
  "Imbalanced Baseline (class-weighted)".
- **k = 1,5** (trước: 2). Pool: ISIC 705, Brain Tumor 1.680; mốc Jaccard ngẫu nhiên 0,5.
- Giữ từ các bản sau v7: ROS (M0b), 3 seed, các cặp kiểm định bổ sung, tên hiển thị / nhóm.
- Run tag mới: ISIC **`v10`**, Brain Tumor **`bt_v5`**. Giữ nguyên `v9` / `bt_v4` (1.4.0: k = 2, không augmentation,
  M0 không class weight) để báo cáo riêng.
- Ghi chú sửa lại: mục 1.1.0 ghi "k chọn theo CosSIF ≈ 3,6" — không chính xác; CosSIF (FAGT) chỉ loại 15–25 % ảnh sinh
  (k ≈ 1,2–1,3).

## 1.4.0 — classifier không can thiệp dữ liệu, k = 2, tên phương pháp cho bài báo
- **Không augmentation khi train classifier** (`classifier.augment: false`) cho mọi biến thể. E_d (thành phần của DASS)
  vẫn train có augmentation; ADA của GAN giữ nguyên.
- **Imbalanced Baseline (M0) không class weight** (`classifier.baseline_class_weight: false`): train thẳng trên dữ liệu
  mất cân bằng. Khác biệt giữa các biến thể chỉ còn đến từ dữ liệu train.
- **k = 2** (trước: 3). Lý do: với k = 3, tập DASS lệch xa phân phối ảnh thật (Brain `bt_v3`: KID 0,100 so với pool
  0,029; đa dạng 0,168 so với 0,241). Mốc Jaccard ngẫu nhiên: 1/3.
- **Tên hiển thị trong bảng** (`evaluation.method_labels`, `evaluation.method_groups`): Real Data Baselines (Imbalanced
  Baseline, Random Oversampling (ROS)) và Generative Augmentation (StyleGAN2-ADA) (Unfiltered GAN (Random Selection),
  Visual-only / Disease-only / Diversity-only Filter, Dual-Margin Filter, DASS (Ours)). Bảng có cột `Group`, hàng theo
  thứ tự trên; `$...$` giữ làm công thức trong `.tex`, bỏ LaTeX trong `.csv`. **Mã nội bộ không đổi** (`.npz`,
  `selections.json`) — đổi tên chỉ cần chạy lại `report`.
- `.npz` dự đoán ghi thêm `augment`, `class_weight` (truy vết thiết lập train).
- Run tag mới: ISIC **`v9`**, Brain Tumor **`bt_v4`**. Giữ nguyên `bt_v3` (k = 3, có augmentation, M0 có class weight);
  ISIC `v8` (k = 3) chưa từng chạy.

## 1.3.0 — baseline oversampling M0b và kiểm định bổ sung
- Biến thể mới **`M0b_real_oversample`**: nhân bản ảnh THẬT lớp thiểu số lên 1 : 1 (random oversampling, Buda et al.
  2018), không class weight, cùng augmentation. Cùng số ảnh, cùng số bước train, cùng cách cân bằng với M1–M6, nên
  **M6 vs M0b** đo đúng đóng góp của nội dung ảnh sinh. Ảnh được nhân bản đều nhất có thể
  (`data.variants.oversample_indices`, seed toàn cục): số lần xuất hiện của các ảnh chênh nhau tối đa 1.
- M0b không chọn từ pool nên **không nằm trong `selections.json`**: tập train được ghép ở bước `train`
  (`selection.oversample_variant`, mặc định bật). Không cần chạy lại `select`; các dự đoán `.npz` đã có được giữ nguyên,
  chạy lại ô `train` chỉ train thêm M0b (3 seed mỗi backbone).
- `evaluation.comparisons` (mặc định `[[M6_dass, M0b_real_oversample], [M6_dass, M1_random]]`): paired bootstrap ΔAUC
  bổ sung, ghi chung vào `metrics/significance_vs_baseline` và bảng `tables/significance` (cột `vs` = đối chứng).
- Ma trận thực nghiệm: 8 biến thể × 6 backbone × 3 seed = 144 lần train mỗi bộ dữ liệu.

## Tài liệu (sau 1.2.0)
- `docs/GUIDE.md` viết lại theo cấu trúc bài báo: phát biểu hình thức, câu hỏi nghiên cứu / giả thuyết, thiết kế
  thực nghiệm, phân tích thống kê, các mối đe doạ đến tính hợp lệ, checklist kiểm tra, quy tắc báo cáo. Sửa ba điểm
  sai so với code: E_d có dùng val để chọn epoch; M1–M6 train không có class weight (chỉ M0); `results_bt` là kết quả
  công thức cũ của notebook v1 (không phải k = 4).

## 1.2.0 — k = 3 cho cả hai bộ dữ liệu
- `selection.pool_mult` (k) = **3** (trước: 4), chung cho ISIC và Brain Tumor; DASS giữ 1/3 pool
  (ISIC 1.410, Brain Tumor 3.360 ứng viên).
- ISIC chuyển sang `run_tag: v8` để không lẫn với kết quả k = 4 cũ của notebook v5 (`checkpoints_v7`, `results_v7`
  giữ nguyên). Brain Tumor giữ `bt_v3` (chưa có lần chạy thật nào).
- Bỏ các profile ablation theo k (`configs/experiments/ablation/`) — không chạy ablation. `encoder.e_d_from_run`
  vẫn giữ cho các ablation sau này.

## 1.1.0 — k thống nhất giữa hai bộ dữ liệu, dùng chung E_d cho ablation
- k (`pool_mult`) = 4 cho cả ISIC và Brain Tumor (chọn trước, theo CosSIF ≈ 3.6); test chặn việc ghi đè tham số
  chọn ảnh trong `configs/datasets/`.
- `configs/experiments/ablation/k{2,3,8}.yaml`: độ nhạy theo k, CÙNG file cho cả hai bộ dữ liệu
  (1 backbone × 3 seed, bắt buộc `--tag`).
- `encoder.e_d_from_run`: dùng lại E_d đã train (`base` = lần chạy chính) thay vì train mới; thiếu file -> báo lỗi.
  `paths.base_run_tag` tự điền khi dùng `--tag`. Đường dẫn E_d tập trung ở `Layout.e_d_ckpt`.
- Pillow 13: bỏ tham số `mode` của `Image.fromarray`.

## 1.0.2 — loại manh mối màu giả ở Brain Tumor
- Đo trên dữ liệu thật: 129 / 2000 ảnh **negative** có nhiễu màu JPEG (lệch kênh ≤ 3.1 mức xám), **0 / 400 positive**
  -> "có chút màu" gắn với nhãn negative (và ảnh sinh positive có kênh bằng nhau) = shortcut tiềm ẩn.
- `data.force_grayscale` (Brain Tumor: `true`): chuyển về luminance rồi lưu 3 kênh BẰNG NHAU cho cả ảnh thật
  (tiền xử lý) lẫn ảnh sinh (`_sample_worker`). 2271 / 2400 ảnh không đổi giá trị. Pool có hậu tố `_gray`.
- `preprocess` tự xử lý lại ảnh cũ còn lệch kênh. Ngưỡng nhận diện ảnh xám (`auto`) nới lên 5 mức xám (nhiễu JPEG).

## 1.0.1
- Brain Tumor: `data.channels: 3` (như notebook v1 và GAN `checkpoints_bt` đã train trên ảnh 3 kênh); ảnh xám gốc
  được lưu thành 3 kênh bằng nhau. Chế độ 1 kênh vẫn có cho bộ dữ liệu khác (`channels: 1` / `auto`).
- `.gitignore`: chỉ chặn `/data/` ở gốc (trước đó chặn nhầm `src/dass/data/`); thêm test kiểm tra.

## 1.0.0 — kiến trúc chuẩn bài báo, package `dass`

### Cấu trúc
- Package `isic_dass` → **`dass`**, lệnh CLI `isic-dass` → **`dass`**.
- Tách thành các tầng: `data/` (sources, transforms, splits, image_io, loaders), `models/` (generator, encoders, classifiers), `selection/`, `evaluation/`, `analysis/`, `engine/`, `pipeline/` (context, pool, stages/), `config/`.
- Cấu hình chia ba lớp: `configs/_base_/` (dùng chung), `configs/datasets/` (chỉ phần phụ thuộc dữ liệu), `configs/experiments/` (kế thừa qua `_base_`). `-c` dùng được nhiều lần; thêm `--tag` cho ablation.
- `data.source` (`csv` | `folders`), `data.preprocess`, `data.split` (`holdout_val` | `stratified` | `file`) thay cho các cờ phẳng của 0.7.
- Stage mới: `evaluate` (số thô → `metrics/`), `report` (bảng → `tables/*.csv|json|tex`), `run --from/--to` (chạy cả chuỗi, mỗi stage một tiến trình). Đổi tên: `gan-train` → `gan` (kèm báo cáo), `generate` → `sample`, `frequency` → `fingerprint`, `aggregate`/`quality` → `evaluate` + `report`.
- `run_manifest.json` (config đã hợp nhất, phiên bản thư viện, từng stage) và `dataset_card.json` (số kênh, số ảnh, SHA-1 của split).
- `select` không ghi đè `selections.json` đã có, trừ khi dùng `--force`.

### Loại bỏ Spectral Mitigation (Dong et al., CVPR 2022)
- Xoá module mitigation (SDN / PDC, tải mã nguồn của tác giả), power-profile detector, các khoá config `apply_spectral_mitigation` / `mitigation_mode`, và cell tương ứng trong notebook archive (ISIC cell 28–29, Brain Tumor cell 26–29).
- Xoá bước chuẩn hoá kênh màu của ảnh sinh (`harmonize`): không còn cần vì số kênh được giữ đúng từ gốc. Chuỗi resize được giữ thành `generator.match_resize_chain`.
- Khoá cũ trong `--set` giờ báo `Lỗi cấu hình: Khoá cấu hình không hợp lệ` thay vì lỗi tên biến.

### Giữ nguyên số kênh (sửa lỗi "ảnh xám bị thành ảnh màu")
- `data/image_io.py` là nơi duy nhất đọc / ghi ảnh. `data.channels: auto` tự nhận diện ảnh xám / màu.
- Ảnh xám lưu PNG "L" ở mọi bước: tiền xử lý, dataset GAN, ảnh sinh, tập train của classifier.
- Mạng pretrain ImageNet / Inception-v3 nhận ảnh 3 kênh bằng cách nhân bản trên bộ nhớ, ngay trước mạng.
- Dùng lại GAN Brain Tumor 3 kênh: ảnh sinh chỉ được gộp về 1 kênh khi 3 kênh giống hệt nhau (`generator.channel_tolerance = 0`); khác nhau thì dừng với `ChannelMismatchError`. Pool 1 kênh có hậu tố `_c1`.
- `preprocess` tự xử lý lại ảnh cũ bị sai số kênh. Kết quả Brain Tumor ghi vào `run_tag: bt_v3`.

### Đánh giá
- KID / FID của tập ảnh được chọn chuyển sang **Inception-v3** (trước đây tính trên đặc trưng E_v). KID báo cáo mean ± std, FID chỉ để tham khảo; thêm hàng tham chiếu "real val vs real train" và "all candidates".
- SSIM tính trên đúng số kênh gốc.
- Sửa lỗi: số ảnh nguồn CSV đếm cả ảnh có trong CSV nhưng không có trên đĩa.

### Công thức
Thống nhất theo ISIC v5 cho mọi bộ dữ liệu: M0–M6. M7 vẫn có nhưng tắt mặc định (kể cả Brain Tumor).

## 0.7.0 — Brain Tumor chuẩn hoá theo pipeline ISIC v5

Notebook `brain_tumor_stylegan2ada_dass_pipeline_v1.ipynb` (đã chuyển vào `notebooks/archive/`) được thay bằng
`configs/brain_tumor.yaml` chạy trên cùng package, **cùng công thức với ISIC v5**:

| | Brain Tumor v1 (cũ) | Chuẩn hoá (mới) |
|---|---|---|
| Điểm chọn | CDS = max S_same − 0.5·max S_other, chỉ E_v | M = S⁺ − λS⁻ (top-K), E_v + E_d, min-max |
| DASS | CDS + 0.5·D | α·M̃_v + β·M̃_d + γ·S̃_div |
| Biến thể | M1 unfiltered, M3 S_same, M4 CDS | M1 random, M2 visual, M3 disease, M4 visual+disease |
| Pool | k = 1.5 (pool lồng nhau 1–3) | pool_mult = 4 |
| Chọn epoch | val_auc | val_macro_recall |
| M0 | không class weight | class weight |
| Metric | — | thêm g_mean |

Giữ lại từ Brain Tumor (thành tuỳ chọn chung):
- `data.test_images: ""` + `data.test_fraction`: tự tách test từ cùng nguồn (phân tầng, cùng thuật toán v1 → split trùng khớp).
- `data.group_regex`: chia theo mã bệnh nhân. `data.resize_mode: pad_square`: đệm vuông giữ tỉ lệ giải phẫu.
- `data.class_folders`: tên thư mục khác tên lớp (`Positive` → `positive`).
- `selection.both_classes_variant`: biến thể **M7** — ảnh sinh ở cả hai lớp + class weight (chống shortcut).
- Sao lưu log + ảnh mẫu GAN lên Drive (`stylegan2ada/logs_and_samples/`), mọi bộ dữ liệu.
- Thống kê tỉ lệ vùng nội dung ở stage `prepare` (gợi ý có nên crop).

An toàn khi dùng lại GAN đã train (`gan_tag: bt`): `data.expected_split` so split mới với `checkpoints_bt/data/real_split.json`;
khác nhau → dừng (GAN có thể đã thấy val/test).

Sửa lỗi: spectral mitigation chạy từng kênh làm ảnh xám (MRI) có màu trở lại (chênh lệch kênh 0 → 0,17 ở v1, thành
shortcut mới). Khi ảnh thật là ảnh xám, ảnh sau mitigation được đưa về xám (`*_mitigated_<mode>_gray_*.zip`).

## 0.6.0 — dữ liệu và cách chia cấu hình được

- `data.*` mới: `name`, `train_images`, `train_labels`, `test_images`, `test_labels`, `labels_header`, `image_ext`,
  `crop_dark_border`, `split_method` (`random` | `file`), `split_file`. Mặc định giữ nguyên ISIC 2016.
- Nguồn dữ liệu dạng thư mục theo lớp (`*_labels: ""`) hoặc CSV nhãn; nhãn nhận theo `class_to_idx` (tên lớp hoặc chỉ số).
- `split_method: file`: đọc cách chia từ CSV `image_id,split`.
- Split đã lưu được so với cấu hình hiện tại: đổi cách chia / `seed` / `val_fraction` mà giữ `run_tag` -> báo lỗi.
- Kiểm tra cấu hình: đúng 2 lớp (chỉ số 0, 1), `split_method` hợp lệ.
- Dữ liệu cục bộ chuyển sang `/content/local_data/<data.name>/` (lần chạy đầu sẽ copy lại từ Drive).
- Tài liệu `docs/WORKFLOW.md`; mẫu `configs/example_custom_data.yaml`.

## 0.5.0 — tách notebook thành package

Mã nguồn chuyển từ `isic2016_stylegan2ada_dass_pipeline_v5.ipynb` (70 cell, dùng biến global) sang package
`isic_dass` với CLI theo stage. Thuật toán, siêu tham số và tên artefact trên Drive giữ nguyên.

### Sửa lỗi của notebook
- `evaluate_snapshot_kid` dùng `CFG.MALIGNANT_IDX` (không tồn tại) → dùng chỉ số lớp thiểu số tính từ dữ liệu.
- `CFG.K_RUN` (không tồn tại) ở các cell train ResNet50 / DenseNet121 / ConvNeXt / Swin → dùng `selection.pool_mult` thống nhất.
- `CFG.MITIGATION_MODE` chưa định nghĩa → `frequency.mitigation_mode` (mặc định `sdn+pdc`).
- Cell chất lượng ảnh sinh dùng tên cũ (`filtering_results_k`, `real_malignant_emb`, `n_train_malignant_real`, `info["emb"]`) → stage `quality` đọc `embeddings.npz` + `selections.json`.
- Hàm gộp kết quả bị định nghĩa hai lần (cell 67/68) → giữ bản có cột `lam`, vẫn đọc được file `.npz` cũ.
- Cell 5b (E_d) gọi hàm được định nghĩa ở cell sau → phụ thuộc giờ là import tường minh.
- `StyleGanTrainer` báo lỗi thay vì lặp vô hạn nếu `train.py` kết thúc mà không có snapshot mới.

### Loại bỏ
- Bước 7d (pool ảnh biến đổi kiểu CosSIF): tham chiếu `CLASS_BUDGET`, `LOCAL_TRANSFORMED`, `plot_image_grid` không tồn tại và kết quả không được dùng ở bước ghép tập.
- Các cell debug (xoá cache torch_extensions → `gan-setup --clear-ext-cache`; cell kiểm tra biến global "OK/THIẾU").

### Thay đổi hành vi (nhỏ)
- Split train/val được **đọc lại** từ `real_val_split.json` nếu đã có (trước đây tạo lại mỗi lần — cùng seed nên cùng kết quả) và được kiểm tra khớp với ảnh trên đĩa.
- Thư mục biến thể chỉ ghép lại khi đầu vào đổi (file `.complete.json`).
- SSIM nội bộ tính bằng `skimage` (cửa sổ Gauss σ = 1.5) thay cho `tf.image.ssim` — cùng định nghĩa, sai khác số học nhỏ.
- Khi hai ứng viên có điểm bằng nhau tuyệt đối, thứ tự chọn có thể khác notebook (sắp xếp ổn định).
- Hình được lưu ra file thay vì `plt.show()`; notebook Colab hiển thị lại từ Drive.
- Dữ liệu cục bộ ở `/content/local_data/candidates_<run_tag>`; zip dataset GAN đổi tên thành `isic2016_train_cond_256.zip` (chỉ cục bộ).
