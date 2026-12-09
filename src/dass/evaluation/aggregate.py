"""Gộp mọi file dự đoán .npz: metric từng lần chạy, thống kê mean / std qua seed, paired bootstrap so với baseline.

Đọc được cả .npz của notebook cũ (không có trường `lam`).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .classification import KEY_METRICS, binary_metrics, max_mcc_threshold
from .statistics import SCORE_FUNCS, holm_adjust, paired_bootstrap_auc

GROUP_COLS = ["model", "method", "lam", "k"]
RunKey = tuple[str, str, str, float, int]   # (model, method, lam, k, seed)
# thiết lập train ghi trong .npz (None nếu .npz cũ không có)
PROTOCOL_FIELDS = ("augment", "class_weight", "monitor", "sampler", "fixed_steps")
_PROTOCOL_TYPES = {"monitor": str, "sampler": str}


def read_protocol(d) -> dict[str, bool | str | float | None]:
    """Các trường `PROTOCOL_FIELDS` của một .npz đã nạp; None nếu .npz cũ không ghi trường đó."""
    return {f: (_PROTOCOL_TYPES.get(f, bool)(d[f]) if f in d.files else None) for f in PROTOCOL_FIELDS}


def protocol_mismatch(npz_path: str | Path, expected: dict[str, bool | str | float]) -> str | None:
    """Mô tả chỗ lệch giữa thiết lập train lưu trong `npz_path` và `expected`; None nếu khớp (hoặc .npz cũ không ghi)."""
    with np.load(npz_path, allow_pickle=True) as d:
        stored = read_protocol(d)
    diff = [f"{f}: đã lưu {stored[f]}, cấu hình hiện tại {v}" for f, v in expected.items()
            if stored.get(f) is not None and stored[f] != v]
    return "; ".join(diff) or None


def archive_superseded_run(npz_path: str | Path, weights_path: str | Path, pred_root: str | Path,
                           weights_root: str | Path) -> Path:
    """Chuyển (KHÔNG xoá) .npz và trọng số của một lần chạy theo giao thức cũ sang
    `pred_root/<giao thức>/` và `weights_root/<giao thức>/` (ví dụ `augment-True__class_weight-False`), để train lại theo
    cấu hình hiện tại mà không trộn hai giao thức trong thư mục dự đoán. Trùng tên thì thêm hậu tố, không ghi đè."""
    npz_path, weights_path = Path(npz_path), Path(weights_path)
    with np.load(npz_path, allow_pickle=True) as d:
        label = "__".join(f"{k}-{v}" for k, v in read_protocol(d).items() if v is not None)

    def move(src: Path, root: str | Path) -> Path:
        dst = Path(root) / label / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        n = 1
        while dst.exists():
            dst = dst.with_name(f"{src.name}.{n}")
            n += 1
        shutil.move(str(src), str(dst))
        return dst

    if weights_path.exists():
        move(weights_path, weights_root)
    return move(npz_path, pred_root)


def check_single_protocol(runs: pd.DataFrame) -> None:
    """Một thư mục dự đoán chỉ được chứa MỘT giao thức train: cùng tiêu chí chọn epoch cho mọi lần chạy, và mỗi phương
    pháp cùng một thiết lập augmentation / class weight ở mọi lần chạy (B3 có augmentation, B1 có class weight là
    thiết kế) — trộn thì mean ± std và bootstrap sai."""
    if "monitor" in runs and len(set(runs["monitor"].dropna())) > 1:
        raise ValueError("Thư mục dự đoán trộn lần chạy chọn epoch theo tiêu chí khác nhau -> tách bằng run_tag mới")
    if "fixed_steps" in runs and len(set(runs["fixed_steps"].dropna())) > 1:
        raise ValueError("Thư mục dự đoán trộn lần chạy có và không có fixed_steps -> tách bằng run_tag mới")
    for col in ("augment", "class_weight"):
        if col in runs:
            mixed = sorted(m for m, v in runs.groupby("method")[col] if len(set(v.dropna())) > 1)
            if mixed:
                raise ValueError(f"{mixed}: trộn lần chạy có và không có {col} -> tách bằng run_tag mới")


def load_all_runs(pred_dir: str | Path, threshold: float = 0.5,
                  threshold_rule: str = "fixed") -> tuple[pd.DataFrame, dict[RunKey, tuple]]:
    """(bảng metric từng lần chạy, {RunKey: (y_test, p_test, tên ảnh test | None)}). Tên ảnh test (`lớp/tệp`) có
    trong .npz từ 1.9.0; .npz cũ -> None (dựng lại từ split khi cần, xem `evaluation.subgroups`).

    `threshold_rule`: "fixed" -> ngưỡng `threshold` cho mọi lần chạy; "val_max_mcc" -> mỗi lần chạy dùng ngưỡng tối đa
    MCC trên val của chính nó (cột `threshold`)."""
    if threshold_rule not in ("fixed", "val_max_mcc"):
        raise ValueError(f"threshold_rule không hợp lệ: {threshold_rule}")
    rows, probs = [], {}
    for path in sorted(Path(pred_dir).glob("*.npz")):
        with np.load(path, allow_pickle=True) as d:
            model, method, k, seed = str(d["model"]), str(d["method"]), float(d["k"]), int(d["seed"])
            lam = str(d["lam"]) if "lam" in d.files else "-"
            y_val, p_val, y_test, p_test = d["y_val"], d["p_val"], d["y_test"], d["p_test"]
            test_files = [str(f) for f in d["test_files"]] if "test_files" in d.files else None
            row = {"model": model, "method": method, "lam": lam, "k": k, "seed": seed,
                   "best_epoch": int(d["best_epoch"]), "n_test": len(y_test),
                   "val_roc_auc": float(roc_auc_score(y_val, p_val)),
                   "train_roc_auc": (float(roc_auc_score(d["y_train"], d["p_train"])) if "p_train" in d.files
                                     else float("nan")), **read_protocol(d)}
        thr = max_mcc_threshold(y_val, p_val) if threshold_rule == "val_max_mcc" else threshold
        row["threshold"] = float(thr)
        row.update(binary_metrics(y_test, p_test, thr))
        rows.append(row)
        probs[(model, method, lam, k, seed)] = (y_test, p_test, test_files)
    return pd.DataFrame(rows), probs


def summary_stats(runs: pd.DataFrame, metrics: list[str] = KEY_METRICS,
                  by: list[str] | tuple[str, ...] = tuple(GROUP_COLS)) -> pd.DataFrame:
    """Một dòng mỗi nhóm `by` (mặc định model, method, lam, k): <metric>_mean, <metric>_std, n_seeds (số liệu thô).
    Chỉ 1 seed -> std = NaN (bảng chỉ in mean), không ghi 0 gây hiểu nhầm là không dao động."""
    g = runs.groupby(list(by))
    mean, std = g[metrics].mean(), g[metrics].std(ddof=1)
    out = pd.concat([mean.add_suffix("_mean"), std.add_suffix("_std")], axis=1)
    out["n_seeds"] = g.size()
    ordered = [c for m in metrics for c in (f"{m}_mean", f"{m}_std")] + ["n_seeds"]
    return out[ordered].reset_index()


def _runs_of(probs: dict[RunKey, tuple], model: str, k: float, method: str,
             lam: str | None = None) -> dict[int, tuple]:
    return {s: v for (m, me, lm, kk, s), v in probs.items()
            if m == model and me == method and kk == k and (lam is None or lm == lam)}


def _compare(model: str, k: float, method: str, lam: str, cur: dict[int, tuple], ref_name: str,
             ref: dict[int, tuple], n_boot: int, seed: int, metric: str = "roc_auc") -> dict | None:
    """ΔAUC = AUC(method) − AUC(ref), hai cách:

    - `delta_auc`, CI, `p_value`: paired bootstrap trên xác suất TRUNG BÌNH qua các seed chung (ensemble) — đo dao
      động do mẫu test, không đo dao động giữa các lần train;
    - `delta_auc_seed_mean` ± `delta_auc_seed_std`: ΔAUC của từng seed (ghép cặp theo seed) — đo dao động giữa các
      lần train; khớp với chênh lệch của bảng mean ± std.
    """
    common = sorted(set(ref) & set(cur))
    if not common:
        return None
    y = ref[common[0]][0]
    if not all(np.array_equal(y, cur[s][0]) and np.array_equal(y, ref[s][0]) for s in common):
        raise ValueError(f"Thứ tự nhãn test không khớp: {model}/{method} vs {ref_name}")
    p_ref = np.mean([ref[s][1] for s in common], axis=0)
    p_cur = np.mean([cur[s][1] for s in common], axis=0)
    obs, lo, hi, pv = paired_bootstrap_auc(y, p_cur, p_ref, n_boot, seed, metric)
    score = SCORE_FUNCS[metric]
    per_seed = [score(y, cur[s][1]) - score(y, ref[s][1]) for s in common]
    # các cột giữ tên delta_auc* (tương thích bảng cũ); cột `metric` cho biết Δ của chỉ số nào
    return {"model": model, "k": k, "method": method, "lam": lam, "vs": ref_name, "n_seeds": len(common),
            "metric": metric,
            "delta_auc": obs, "ci95_low": lo, "ci95_high": hi, "p_value": pv,
            "delta_auc_seed_mean": float(np.mean(per_seed)),
            "delta_auc_seed_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")}


def mark_family(cmp: pd.DataFrame, primary: list[list[str]] | None,
                post_hoc: list[str] | tuple[str, ...] = (), groups: dict[str, dict] | None = None) -> pd.DataFrame:
    """Cột `family`: "primary" nếu (method, vs) là giả thuyết chính khai báo trước; "post_hoc" nếu một vế là phương
    pháp đặt ra SAU khi xem kết quả (`post_hoc`) -> họ Holm riêng, không làm đổi p_holm của các so sánh đã báo cáo;
    còn lại "exploratory".
    `groups` ({tên: {"methods": [...], "primary": [[m, vs], ...]}}, vd thiết kế 2): so sánh có một vế thuộc
    `methods` -> họ "<tên>_primary" / "<tên>_exploratory", tách khỏi mọi họ khác (xét TRƯỚC các quy tắc trên)."""
    if cmp.empty:
        return cmp
    keys = {tuple(p) for p in (primary or [])}
    late = set(post_hoc)
    grp = [(name, set(g.get("methods", [])), {tuple(p) for p in g.get("primary", [])})
           for name, g in (groups or {}).items()]

    def fam(m: str, v: str) -> str:
        for name, members, prim in grp:
            if m in members or v in members:
                return f"{name}_primary" if (m, v) in prim else f"{name}_exploratory"
        if (m, v) in keys:
            return "primary"
        return "post_hoc" if m in late or v in late else "exploratory"

    return cmp.assign(family=[fam(m, v) for m, v in zip(cmp["method"], cmp["vs"])])


def add_holm(cmp: pd.DataFrame, family: list[str] | tuple[str, ...] = ("model", "k")) -> pd.DataFrame:
    """Cột `p_holm`: p hiệu chỉnh Holm trong mỗi họ kiểm định (mặc định mỗi model × k). Có cột `family`
    (`mark_family`) -> họ chính và họ khám phá được hiệu chỉnh RIÊNG."""
    if cmp.empty:
        return cmp
    family = [*family, "family"] if "family" in cmp and "family" not in family else list(family)
    out = cmp.copy()
    out["p_holm"] = np.nan
    for _, idx in out.groupby(list(family)).groups.items():
        out.loc[idx, "p_holm"] = holm_adjust(out.loc[idx, "p_value"].to_numpy())
    return out


def compare_to_baseline(probs: dict[RunKey, tuple], baseline: str, n_boot: int, seed: int,
                        metric: str = "roc_auc") -> pd.DataFrame:
    """ΔAUC của từng (phương pháp, lambda) so với baseline, dùng xác suất trung bình qua các seed chung."""
    rows = []
    for model, k in sorted({(m, kk) for m, _, _, kk, _ in probs}):
        base = _runs_of(probs, model, k, baseline)
        if not base:
            continue
        combos = sorted({(me, lm) for m, me, lm, kk, _ in probs if m == model and kk == k and me != baseline})
        for method, lam in combos:
            row = _compare(model, k, method, lam, _runs_of(probs, model, k, method, lam), baseline, base, n_boot,
                           seed, metric)
            if row:
                rows.append(row)
    return pd.DataFrame(rows)


def compare_pairs(probs: dict[RunKey, tuple], pairs: list[list[str]], n_boot: int, seed: int,
                  baseline: str | None = None, metric: str = "roc_auc") -> pd.DataFrame:
    """ΔAUC cho từng cặp [phương pháp, đối chứng] (ví dụ M6 vs B2, M6 vs M1), trong mỗi (model, k).

    Cặp nào thiếu dự đoán của một trong hai phía (chưa train) thì bỏ qua. Cặp có đối chứng = `baseline` cũng bỏ qua:
    `compare_to_baseline` đã tính nó, tính lại sẽ thành dòng trùng và Holm đếm thừa một phép thử.
    """
    pairs = [p for p in pairs if baseline is None or p[1] != baseline]
    rows = []
    for model, k in sorted({(m, kk) for m, _, _, kk, _ in probs}):
        for method, ref_name in pairs:
            ref = _runs_of(probs, model, k, ref_name)
            for lam in sorted({lm for m, me, lm, kk, _ in probs if m == model and kk == k and me == method}):
                row = _compare(model, k, method, lam, _runs_of(probs, model, k, method, lam), ref_name, ref,
                               n_boot, seed, metric)
                if row:
                    rows.append(row)
    return pd.DataFrame(rows)
