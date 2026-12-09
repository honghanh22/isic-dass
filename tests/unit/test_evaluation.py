import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dass.evaluation import reporting
from dass.evaluation.aggregate import (
    archive_superseded_run,
    check_single_protocol,
    compare_pairs,
    compare_to_baseline,
    load_all_runs,
    protocol_mismatch,
    summary_stats,
)
from dass.evaluation.classification import binary_metrics
from dass.evaluation.generative import compute_diversity, compute_fid, compute_ssim, kid_from_features, kid_with_std
from dass.evaluation.statistics import paired_bootstrap_auc
from dass.utils import save_npz_atomic


def test_binary_metrics_known_values():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.1, 0.6]))
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5
    assert m["g_mean"] == pytest.approx(0.5) and m["roc_auc"] == pytest.approx(0.75)


def test_paired_bootstrap(rng):
    y = np.r_[np.ones(40), np.zeros(60)].astype(int)
    p = rng.random(100)
    assert paired_bootstrap_auc(y, p, p, 50, 0) == (0.0, 0.0, 0.0, 1.0)
    obs, lo, _, pv = paired_bootstrap_auc(y, y + rng.normal(0, 0.3, 100), p, 200, 0)
    assert obs > 0.3 and lo > 0 and pv < 0.05


def _naive_kid(real, fake, m):
    n = real.shape[1]
    k = lambda a, b: (a @ b.T / n + 1) ** 3  # noqa: E731
    kxx, kyy, kxy = k(fake, fake), k(real, real), k(fake, real)
    return ((kxx.sum() - np.trace(kxx)) + (kyy.sum() - np.trace(kyy))) / (m * (m - 1)) - 2 * kxy.mean()


def test_kid_matches_unbiased_mmd(rng):
    real, fake = rng.normal(size=(30, 8)), rng.normal(1, 1, size=(30, 8))
    assert kid_from_features(real, fake, 3, 30, 0) == pytest.approx(_naive_kid(real, fake, 30))
    mean, std = kid_with_std(real, fake, 3, 30, 0)
    assert mean == pytest.approx(_naive_kid(real, fake, 30)) and std == pytest.approx(0, abs=1e-12)


def test_kid_orders_distributions(rng):
    real = rng.normal(size=(200, 16))
    near, far = rng.normal(size=(200, 16)), rng.normal(0.5, 1, size=(200, 16))
    assert kid_from_features(real, near, 10, 100, 0) < kid_from_features(real, far, 10, 100, 0)


def test_fid_and_diversity(rng):
    a = rng.normal(size=(100, 4))
    assert compute_fid(a, a) == pytest.approx(0, abs=1e-6)
    assert compute_diversity(np.tile([[1.0, 0.0]], (5, 1))) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("channels,mode", [(1, "L"), (3, "RGB")])
def test_ssim_on_native_channels(tmp_path, rng, channels, mode):
    paths = []
    for i in range(4):
        shape = (16, 16) if channels == 1 else (16, 16, 3)
        Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    assert -1 <= compute_ssim(paths, channels, n_pairs=5) <= 1


def _save_run(path, model, method, seed, y, p, lam=None):
    extra = {} if lam is None else {"lam": lam}
    np.savez(path, y_val=y, p_val=p, y_test=y, p_test=p, model=model, method=method, k=4.0, seed=seed,
             best_epoch=3, **extra)


@pytest.fixture
def runs_dir(tmp_path, rng):
    y = np.r_[np.ones(20), np.zeros(30)].astype(int)
    for seed in [1, 2]:
        _save_run(tmp_path / f"R__M0__s{seed}.npz", "ResNet50", "M0_real_only", seed, y, rng.random(50))
        _save_run(tmp_path / f"R__M6__s{seed}.npz", "ResNet50", "M6_dass", seed, y, y + rng.normal(0, 0.3, 50),
                  lam="v1_d1")
    return tmp_path


def test_aggregate_roundtrip(runs_dir):
    runs, probs = load_all_runs(runs_dir)
    assert len(runs) == 4 and set(runs["lam"]) == {"-", "v1_d1"}     # .npz cũ không có lam vẫn đọc được
    summary = summary_stats(runs)
    assert set(summary["n_seeds"]) == {2} and {"roc_auc_mean", "roc_auc_std", "f1_mean"} <= set(summary.columns)
    cmp = compare_to_baseline(probs, "M0_real_only", n_boot=100, seed=0)
    assert list(cmp["method"]) == ["M6_dass"] and cmp["delta_auc"].iloc[0] > 0


def test_save_npz_atomic_and_protocol_check(tmp_path):
    out = tmp_path / "R__M0__s1.npz"
    save_npz_atomic(out, y=np.arange(3), augment=True, class_weight=False)
    assert out.exists() and not list(tmp_path.glob("*.tmp"))          # không còn file tạm, đúng tên (không ".npz.npz")
    assert list(np.load(out)["y"]) == [0, 1, 2]
    assert protocol_mismatch(out, {"augment": True, "class_weight": False}) is None
    assert "augment" in protocol_mismatch(out, {"augment": False, "class_weight": False})
    old = tmp_path / "old.npz"
    np.savez(old, y=np.arange(3))                                      # .npz cũ không ghi thiết lập -> không chặn
    assert protocol_mismatch(old, {"augment": False, "class_weight": True}) is None


def test_archive_superseded_run_moves_never_deletes(tmp_path):
    pred, weights = tmp_path / "predictions", tmp_path / "classifiers"
    pred.mkdir()
    weights.mkdir()
    npz, w = pred / "E__M0_real_only_p1.5__s2026.npz", weights / "E__M0_real_only_p1.5__s2026.weights.h5"
    save_npz_atomic(npz, y=np.arange(3), augment=True, class_weight=True)
    w.write_bytes(b"w")
    moved = archive_superseded_run(npz, w, tmp_path / "predictions_superseded", tmp_path / "classifiers_superseded")
    label = "augment-True__class_weight-True"
    assert moved == tmp_path / "predictions_superseded" / label / npz.name and not npz.exists() and not w.exists()
    assert (tmp_path / "classifiers_superseded" / label / w.name).read_bytes() == b"w"
    assert list(np.load(moved)["y"]) == [0, 1, 2]
    assert load_all_runs(pred)[0].empty                                # thư mục dự đoán chính không còn giao thức cũ
    save_npz_atomic(npz, y=np.arange(2), augment=True, class_weight=True)   # lần thứ hai cùng tên: không ghi đè
    again = archive_superseded_run(npz, w, tmp_path / "predictions_superseded", tmp_path / "classifiers_superseded")
    assert again != moved and moved.exists() and list(np.load(moved)["y"]) == [0, 1, 2]


def test_mixed_protocols_rejected():
    """Mỗi phương pháp một thiết lập augmentation / class weight ở mọi lần chạy; khác giữa các phương pháp là hợp lệ
    (B3 có augmentation, B1 có class weight); tiêu chí chọn epoch phải chung."""
    runs = pd.DataFrame({"method": ["B3_augment"] * 2 + ["M6_dass"] * 2, "augment": [True, True, False, None],
                         "class_weight": [False, False, False, None], "monitor": ["val_auc"] * 4})
    check_single_protocol(runs)                                        # None (thiếu trường) không tính là khác
    with pytest.raises(ValueError, match="augment"):
        check_single_protocol(runs.assign(augment=[True, False, False, False]))
    with pytest.raises(ValueError, match="chọn epoch"):
        check_single_protocol(runs.assign(monitor=["val_auc", "val_auc", "val_loss", "val_auc"]))


def test_compare_pairs_extra_references(runs_dir, rng):
    y = np.r_[np.ones(20), np.zeros(30)].astype(int)
    for seed in [1, 2]:                                   # M0b: chỉ là nhiễu -> M6 phải hơn
        _save_run(runs_dir / f"R__M0b__s{seed}.npz", "ResNet50", "M0b_real_oversample", seed, y, rng.random(50),
                  lam="v1_d1")
    _, probs = load_all_runs(runs_dir)
    cmp = compare_pairs(probs, [["M6_dass", "M0b_real_oversample"], ["M6_dass", "M1_random"]], n_boot=100, seed=0)
    assert list(cmp["vs"]) == ["M0b_real_oversample"]   # chưa có M1 -> cặp đó bị bỏ qua, không lỗi
    assert cmp["method"].iloc[0] == "M6_dass" and cmp["delta_auc"].iloc[0] > 0 and cmp["n_seeds"].iloc[0] == 2
    both = pd.concat([compare_to_baseline(probs, "M0_real_only", 100, 0), cmp], ignore_index=True)
    table = reporting.significance_table(both)
    assert list(table["vs"]) == ["M0_real_only", "M0_real_only", "M0b_real_oversample"]
    # cặp có đối chứng = baseline đã nằm trong compare_to_baseline -> bỏ qua, không thành dòng trùng (Holm đếm thừa)
    dup = compare_pairs(probs, [["M6_dass", "M0_real_only"], ["M6_dass", "M0b_real_oversample"]], 100, 0,
                        baseline="M0_real_only")
    assert list(dup["vs"]) == ["M0b_real_oversample"]


def test_reporting_writes_csv_json_tex(runs_dir, tmp_path):
    summary = summary_stats(load_all_runs(runs_dir)[0])
    table, bold = reporting.classification_table(summary)
    paths = reporting.write_table(tmp_path / "tables", "classification", table, summary, "Kết quả", latex=True,
                                  bold=bold)
    assert [p.suffix for p in paths] == [".csv", ".json", ".tex"]
    assert "±" in pd.read_csv(paths[0])["AUC"].iloc[0]
    records = json.loads(paths[1].read_text(encoding="utf-8"))
    assert isinstance(records[0]["roc_auc_mean"], float)                     # json = số thô
    tex = paths[2].read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\textbf{" in tex and r"M6\_dass" in tex  # in đậm giá trị tốt nhất, escape "_"


LABELS = {"M0_real_only": "Imbalanced Baseline", "M5_diversity": r"Diversity-only Filter ($S_{\text{div}}$)",
          "M6_dass": "DASS (Ours)"}
GROUPS = {"Real Data Baselines": ["M0_real_only"], "Generative Augmentation (StyleGAN2-ADA)": ["M5_diversity", "M6_dass"]}


def test_latex_keeps_math_and_csv_is_plain():
    assert reporting._latex_escape(r"Filter ($S_{\text{div}}$) & M6_dass") == \
        r"Filter ($S_{\text{div}}$) \& M6\_dass"
    assert reporting._latex_escape("cost $5") == r"cost \$5"             # một dấu $ lẻ: không phải công thức
    assert reporting.plain_label(r"Diversity-only Filter ($S_{\text{div}}$)") == "Diversity-only Filter (S_div)"
    assert reporting.plain_label("Dual-Margin Filter ($M_v + M_d$)") == "Dual-Margin Filter (M_v + M_d)"
    assert reporting.plain_label(0.5) == 0.5


def test_tables_use_display_names_order_and_groups(runs_dir, tmp_path, rng):
    y = np.r_[np.ones(20), np.zeros(30)].astype(int)
    for seed in [1, 2]:
        _save_run(runs_dir / f"R__M5__s{seed}.npz", "ResNet50", "M5_diversity", seed, y, rng.random(50), lam="v1_d1")
    runs, probs = load_all_runs(runs_dir)
    table, bold = reporting.classification_table(summary_stats(runs), labels=LABELS, groups=GROUPS)
    assert list(table["Method"]) == ["Imbalanced Baseline", r"Diversity-only Filter ($S_{\text{div}}$)",
                                     "DASS (Ours)"]                       # thứ tự theo labels, không theo mã
    assert list(table["Group"]) == ["Real Data Baselines"] + ["Generative Augmentation (StyleGAN2-ADA)"] * 2
    paths = reporting.write_table(tmp_path, "classification", table, summary_stats(runs), "cap", True, bold)
    assert "Diversity-only Filter (S_div)" in paths[0].read_text(encoding="utf-8")
    tex = paths[2].read_text(encoding="utf-8")
    assert r"($S_{\text{div}}$)" in tex and r"\begin{tabular}{lllc" in tex
    sig = reporting.significance_table(compare_to_baseline(probs, "M0_real_only", 50, 0), LABELS)
    assert set(sig["vs"]) == {"Imbalanced Baseline"} and list(sig["Method"])[-1] == "DASS (Ours)"


def test_generation_table_bolds_lower_kid():
    q = pd.DataFrame([
        {"set": "selected", "method": "M1_random", "n": 10, "kid": 0.02, "kid_std": 0.001, "fid": 30.0,
         "diversity": 0.3, "ssim": 0.2, "auc_real_vs_synth": 0.9},
        {"set": "selected", "method": "M6_dass", "n": 10, "kid": 0.01, "kid_std": 0.001, "fid": 25.0,
         "diversity": 0.35, "ssim": 0.18, "auc_real_vs_synth": 0.8}])
    table, bold = reporting.generation_table(q)
    assert table["KID×1e3"].iloc[1].startswith("10.00") and bold[(1, "KID×1e3")] and bold[(1, "Diversity")]


def test_generation_table_per_class_blocks():
    """Thiết kế B: ảnh sinh ở cả hai lớp -> cột Class; tô đậm KID tốt nhất trong TỪNG lớp, không so chéo lớp."""
    rows = [("malignant", "M1_random", 0.020), ("malignant", "M6_dass", 0.018),
            ("benign", "M1_random", 0.010), ("benign", "M6_dass", 0.012)]
    q = pd.DataFrame([{"class": c, "set": "selected", "method": m, "n": 10, "kid": k, "kid_std": 0.001, "fid": 30.0,
                       "diversity": 0.3, "ssim": 0.2, "auc_real_vs_synth": np.nan} for c, m, k in rows])
    table, bold = reporting.generation_table(q)
    assert list(table.columns[:2]) == ["Class", "Set"] and list(table["Class"]) == ["malignant"] * 2 + ["benign"] * 2
    assert bold.get((1, "KID×1e3")) and bold.get((2, "KID×1e3")) and not bold.get((0, "KID×1e3"))


def test_dataset_table():
    card = {"classes": {"neg": 0, "pos": 1},
            "counts": {"train": {"neg": 7, "pos": 2}, "val": {"neg": 1, "pos": 1}, "test": {"neg": 2, "pos": 1}}}
    t = reporting.dataset_table(card)
    assert list(t["Total"]) == [9, 2, 3]


def test_memorization_stats_flags_copies():
    from dass.evaluation.generative import memorization_stats

    rng = np.random.default_rng(0)
    train, holdout = rng.normal(size=(200, 16)), rng.normal(size=(60, 16))
    fresh = memorization_stats(rng.normal(size=(100, 16)), train, holdout)
    copies = memorization_stats(train[:100] + 1e-3 * rng.normal(size=(100, 16)), train, holdout)
    assert 0.8 < fresh["nn_dist_ratio"] < 1.2 and fresh["near_copy_rate"] < 0.2
    assert copies["nn_dist_ratio"] < 0.05 and copies["near_copy_rate"] == 1.0


def test_generation_table_memorization_columns_optional():
    q = pd.DataFrame([{"set": "pool", "method": "all candidates", "n": 10, "kid": 0.02, "kid_std": 0.001, "fid": 30.0,
                       "diversity": 0.3, "ssim": 0.2, "auc_real_vs_synth": np.nan}])
    assert reporting.generation_table(q)[0]["NN ratio"].iloc[0] == "–"
    q["nn_dist_ratio"], q["near_copy_rate"] = 0.95, 0.04
    t = reporting.generation_table(q)[0]
    assert t["NN ratio"].iloc[0] == "0.950" and t["Near-copy"].iloc[0] == "0.040"


def test_protocol_records_monitor(tmp_path):
    out = tmp_path / "m.npz"
    save_npz_atomic(out, y=np.arange(3), augment=False, class_weight=False, monitor="val_auc")
    assert protocol_mismatch(out, {"augment": False, "class_weight": False, "monitor": "val_auc"}) is None
    assert "monitor" in protocol_mismatch(out, {"augment": False, "class_weight": False, "monitor": "val_macro_recall"})
    runs = pd.DataFrame({"augment": [False, False], "monitor": ["val_auc", "val_macro_recall"]})
    with pytest.raises(ValueError, match="chọn epoch"):
        check_single_protocol(runs)



def test_holm_is_computed_separately_for_primary_and_exploratory():
    from dass.evaluation.aggregate import add_holm, mark_family

    cmp = pd.DataFrame({"model": "E", "k": 1.5, "method": ["M6_dass", "M6_dass", "M2_visual", "M3_disease"],
                        "vs": ["M0b_real_oversample", "M1_random", "M0_real_only", "M0_real_only"],
                        "p_value": [0.02, 0.04, 0.01, 0.5], "n_seeds": 3, "delta_auc": 0.01, "ci95_low": -0.01,
                        "ci95_high": 0.03})
    out = add_holm(mark_family(cmp, [["M6_dass", "M0b_real_oversample"], ["M6_dass", "M1_random"]]))
    assert list(out["family"]) == ["primary", "primary", "exploratory", "exploratory"]
    assert out["p_holm"].round(3).tolist() == [0.04, 0.04, 0.02, 0.5]     # m = 2 trong mỗi họ, không phải 4
    table = reporting.significance_table(out)
    assert list(table["Family"])[:2] == ["Primary", "Primary"]


def test_split_auc_table_side_by_side():
    runs = pd.DataFrame({"model": "E", "method": ["M0_real_only"] * 2 + ["M6_dass"] * 2, "seed": [1, 2, 1, 2],
                         "train_roc_auc": [0.95, 0.97, 0.99, 0.99], "val_roc_auc": [0.80, 0.82, 0.83, 0.83],
                         "roc_auc": [0.78, 0.80, 0.81, 0.83]})
    t = reporting.split_auc_table(runs, {"M0_real_only": "Base", "M6_dass": "DASS"})
    assert list(t["Method"]) == ["Base", "DASS"]
    assert t["Train AUC"].iloc[0].startswith("0.960") and t["Test AUC"].iloc[1].startswith("0.820")
    assert t["Train − Test"].iloc[0] == "+0.170"
    old = runs.assign(train_roc_auc=float("nan"))                       # .npz cũ không có p_train
    assert reporting.split_auc_table(old)["Train − Test"].iloc[0] == "–"


def test_post_hoc_family_does_not_change_reported_p_holm():
    import pandas as pd

    from dass.evaluation.aggregate import add_holm, mark_family

    base = pd.DataFrame({"model": "m", "k": 3.0, "method": ["A6", "A6", "A1"], "vs": ["A1", "A0", "B0"],
                         "p_value": [0.04, 0.03, 0.02]})
    late = pd.DataFrame({"model": "m", "k": 3.0, "method": ["A7", "A7"], "vs": ["A6", "B0"], "p_value": [0.01, 0.5]})
    before = add_holm(mark_family(base, [["A6", "A1"]], ["A7"]))
    after = add_holm(mark_family(pd.concat([base, late], ignore_index=True), [["A6", "A1"]], ["A7"]))
    assert after.loc[after.method == "A7", "family"].eq("post_hoc").all()
    pd.testing.assert_series_equal(before["p_holm"], after["p_holm"].iloc[:3], check_names=False)


def test_family_groups_keep_other_families_unchanged():
    import pandas as pd

    from dass.evaluation.aggregate import add_holm, mark_family

    base = pd.DataFrame({"model": "m", "k": 3.0, "method": ["A6", "A6", "A1"], "vs": ["A1", "A0", "B0"],
                         "p_value": [0.04, 0.03, 0.02]})
    d2 = pd.DataFrame({"model": "m", "k": 3.0, "method": ["C6", "C6", "C6", "C0"], "vs": ["B2", "C1", "B0", "B0"],
                       "p_value": [0.01, 0.2, 0.03, 0.5]})
    groups = {"design2": {"methods": ["C0", "C6"], "primary": [["C6", "B2"], ["C6", "B0"]]}}
    before = add_holm(mark_family(base, [["A6", "A1"]]))
    after = add_holm(mark_family(pd.concat([base, d2], ignore_index=True), [["A6", "A1"]], (), groups))
    pd.testing.assert_series_equal(before["p_holm"], after["p_holm"].iloc[:3], check_names=False)
    fam = dict(zip(zip(after.method, after.vs), after.family))
    assert fam[("C6", "B2")] == "design2_primary" and fam[("C6", "B0")] == "design2_primary"
    assert fam[("C6", "C1")] == "design2_exploratory" and fam[("C0", "B0")] == "design2_exploratory"
