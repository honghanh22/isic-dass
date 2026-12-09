"""Stage DASS-RC thiết kế 2 (khai báo 09/12/2026, sau kết quả thiết kế 1): cân bằng 1 : 1 bằng ảnh sinh lớp thiểu số.

    rc-bal        (GPU) pool ⌈3g⌉ lớp thiểu số (⌈5g⌉ nếu thiếu ứng viên), NC (Inception-v3, nghi vấn loại tự động
                  theo SSIM), E_d, gate, chọn C0 / C1 / C4 / C6 (sau lọc) + C00 (ngẫu nhiên từ pool thô), train (xáo
                  trộn thường, cùng số bước với B0, B2)
    rc-bal-probe  (GPU) classifier đã train chấm ảnh SINH lớp đa số (không nhánh nào train trên nó): kiểm tra đường
                  tắt "ảnh GAN -> lớp thiểu số"

g = N_đa số − N_thiểu số; lớp đa số không có ảnh sinh. Tham số chọn (η, μ, σ, α, λ) dùng lại giá trị đã khoá ở
thiết kế 1. Xem docs/METHOD_RC.md §6.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import Config
from ...data.variants import VariantSpec, oversample_indices
from ...selection import IMBALANCED, OVERSAMPLE
from ...selection.rc import (
    RC_DASS,
    RC_MAXMARGIN_RDC,
    RC_RANDOM,
    RC_TMU,
    class_margin,
    gate,
    gray_ssim,
    nc_check,
    nc_threshold,
    nearest,
    select_class,
    ssim_screen,
)
from ...utils import read_json, write_json_atomic
from ..context import Context
from . import init_tensorflow, save_metrics
from .rc import _inception, _train, locked_params, pool_size

log = logging.getLogger(__name__)

# mã phương pháp thiết kế 2 -> cách chọn dùng chung với thiết kế 1 (trên ứng viên sau NC + gate)
BAL_METHODS = {"C0_random_bal": RC_RANDOM, "C1_tmu_bal": RC_TMU, "C4_maxmargin_rdc_bal": RC_MAXMARGIN_RDC, "C6_dass_rc_bal": RC_DASS}
# C00: ngẫu nhiên từ POOL THÔ (chỉ loại ảnh trùng pixel với train), không NC trong pool, không SSIM, không gate.
# Người dùng chốt 09/12/2026 (trước khi xem kết quả thiết kế 2): thêm C00; C0 (ngẫu nhiên SAU lọc) bỏ rồi đưa lại
# (cũng trước khi xem kết quả) để tách tác dụng của LỌC (C0 vs C00) và của CHỌN (C6 vs C0).
RAW_RANDOM = "C00_random_raw_bal"
ALL_BAL_METHODS = (RAW_RANDOM, *BAL_METHODS)
BAL_SELECTION = "bal_final"


def deficit(ctx: Context) -> tuple[str, str, int]:
    """(lớp đa số, lớp thiểu số, g = N_đa số − N_thiểu số)."""
    b = ctx.budget
    return b.majority, b.minority, int(b.n_real[b.majority] - b.n_real[b.minority])


def _pool_seed(cfg: Config, ctx: Context, cls: str) -> int:
    return cfg.generator.gen_seed + 7919 * ctx.class_idx(cls)


def _ssim_pairs(a: list[str], b: list[str], channels: int) -> np.ndarray:
    from ...data.image_io import read_image

    return np.array([gray_ssim(read_image(x, channels), read_image(y, channels)) for x, y in zip(a, b)])


# ------------------------------------------------------------------------------------------- pool + NC + E_d + gate
def prepare(cfg: Config, ctx: Context) -> Path:
    """Ghi data/rc_bal_cache.npz (bỏ qua nếu đã có). Gọi init_tensorflow SAU Inception-v3 (torch)."""
    from ...models.generator.patches import ensure_stylegan_repo
    from ..pool import resolve_pool
    from .select import load_disease_encoder

    layout, rc, classes = ctx.layout, cfg.rc, cfg.data.class_names
    if layout.rc_bal_cache_npz.exists():
        return layout.rc_bal_cache_npz
    _, mino, g = deficit(ctx)
    if g <= 0:
        raise RuntimeError("Không có lớp thiểu số (g ≤ 0)")
    cls_idx = ctx.class_idx(mino)
    ensure_stylegan_repo(layout.sg2_repo)
    train = ctx.train_paths
    train_all = [p for c in classes for p in train[c]]
    f_train, h_train = _inception(train_all, ctx.channels)
    tau, _ = nc_threshold(f_train, rc.nc_quantile)
    # mốc SSIM: mỗi ảnh thật train với láng giềng gần nhất của nó (Inception-v3)
    _, nn_real = nearest(f_train, f_train, exclude_self=True)
    ssim_real = _ssim_pairs(train_all, [train_all[j] for j in nn_real], ctx.channels)
    ssim_thr = float(np.percentile(ssim_real, 99))
    log.info("Thiết kế 2: lớp %s thiếu g = %d | τ = %.4f | ngưỡng SSIM (P99 cặp ảnh thật) = %.4f", mino, g, tau,
             ssim_thr)

    init_tensorflow(cfg)
    ed, _ = load_disease_encoder(cfg, ctx)
    f_real = ed.embed(train[mino], normalize=False)
    for mult in (rc.pool_mult, rc.max_pool_mult):
        n = math.ceil(mult * g)
        pool = resolve_pool(ctx, mino, n, _pool_seed(cfg, ctx, mino), True, label="_bal").final
        f_pool, h_pool = _inception(pool, ctx.channels)
        r = nc_check(f_pool, f_train, tau, h_pool, h_train)
        ssim_pool = np.full(len(pool), np.nan)
        sus = np.flatnonzero(r.suspect)
        ssim_pool[sus] = _ssim_pairs([pool[i] for i in sus], [train_all[r.nn_index[i]] for i in sus], ctx.channels)
        removed = ssim_screen(r.suspect, ssim_pool, ssim_thr)
        keep = ~(r.pixel_duplicate | removed | (r.pool_duplicate_of >= 0))
        e_pool = ed.embed(pool, normalize=False)
        logit = ed.logits(e_pool)
        eligible = keep & gate(class_margin(logit, cls_idx), rc.delta)
        log.info("Pool %d ảnh (%.0f·g): trùng pixel %d | trùng trong pool %d | nghi vấn %d (SSIM loại %d) | sau NC %d "
                 "| qua gate %d (cần %d)", n, mult, int(r.pixel_duplicate.sum()), int((r.pool_duplicate_of >= 0).sum()),
                 int(r.suspect.sum()), int(removed.sum()), int(keep.sum()), int(eligible.sum()), g)
        if eligible.sum() >= g:
            break
    np.savez(layout.rc_bal_cache_npz, g=np.array(g), pool_n=np.array(n), pool_mult=np.array(mult), tau=np.array(tau),
             ssim_threshold=np.array(ssim_thr), ssim_real=ssim_real,
             pool_names=np.array([Path(p).name for p in pool]), pool_feat=e_pool, pool_logit=logit,
             real_feat=f_real, real_logit=ed.logits(f_real), nc_keep=keep, nc_pixel=r.pixel_duplicate,
             nc_suspect=r.suspect, nc_dup_of=r.pool_duplicate_of, nc_dist=r.nn_dist, nc_index=r.nn_index,
             ssim_pool=ssim_pool, ssim_removed=removed)
    _write_review(ctx, pool, train_all, r, ssim_pool, removed, ssim_thr)
    return layout.rc_bal_cache_npz


def _write_review(ctx: Context, pool: list[str], train_all: list[str], r, ssim_pool: np.ndarray,
                  removed: np.ndarray, ssim_thr: float) -> None:
    """Danh sách + hình cặp (ảnh sinh | ảnh train gần nhất) của ảnh nghi vấn: để xem lại và báo cáo, không đổi lần
    chạy đã khoá."""
    from PIL import Image

    out = ctx.layout.rc_bal_nc_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in np.flatnonzero(r.suspect | r.pixel_duplicate):
        status = ("pixel_duplicate (loại)" if r.pixel_duplicate[i] else
                  "SSIM > ngưỡng (loại)" if removed[i] else "giữ")
        rows.append({"pool_image": Path(pool[i]).name, "nearest_train": train_all[r.nn_index[i]],
                     "distance": float(r.nn_dist[i]), "tau": r.tau, "ssim": float(ssim_pool[i]),
                     "ssim_threshold": ssim_thr, "status": status})
        if not r.pixel_duplicate[i]:
            a = Image.open(pool[i]).convert("RGB")
            b = Image.open(train_all[r.nn_index[i]]).convert("RGB").resize(a.size)
            pair = Image.new("RGB", (a.width * 2 + 4, a.height), "white")
            pair.paste(a, (0, 0))
            pair.paste(b, (a.width + 4, 0))
            tag = "removed" if removed[i] else "kept"
            pair.save(out / f"{tag}__{Path(pool[i]).stem}__vs__{Path(train_all[r.nn_index[i]]).stem}.png")
    pd.DataFrame(rows, columns=["pool_image", "nearest_train", "distance", "tau", "ssim", "ssim_threshold",
                                "status"]).to_csv(out / "nc_suspects.csv", index=False)


# --------------------------------------------------------------------------------------------------------- chọn ảnh
def select(cfg: Config, ctx: Context) -> Path:
    """Chọn g ảnh lớp thiểu số cho C00 / C0 / C1 / C4 / C6 -> rc_selections/bal_final.json."""
    layout = ctx.layout
    _, mino, g = deficit(ctx)
    with np.load(layout.rc_bal_cache_npz, allow_pickle=False) as c:
        if int(c["g"]) != g:
            raise RuntimeError(f"rc_bal_cache.npz ứng với g = {int(c['g'])}, split hiện tại g = {g}")
        names = [str(n) for n in c["pool_names"]]
        raw_ok = np.flatnonzero(~c["nc_pixel"].astype(bool))
        if len(raw_ok) < g:
            raise RuntimeError(f"Pool thô chỉ có {len(raw_ok)} ảnh không trùng pixel < g = {g}")
        raw_pick = np.sort(np.random.default_rng(cfg.seed).choice(raw_ok, size=g, replace=False))
        res = select_class(pool_emb=c["pool_feat"], pool_logit=c["pool_logit"], real_emb=c["real_feat"],
                           real_logit=c["real_logit"], cls=ctx.class_idx(mino), nc_keep=c["nc_keep"], k_target=g,
                           params=locked_params(cfg, layout), seed=cfg.seed,
                           methods=tuple(BAL_METHODS.values()))
        meta = {"class": mino, "g": g, "pool": len(names), "pool_mult": float(c["pool_mult"]),
                "after_nc": int(c["nc_keep"].sum()), "ssim_removed": int(c["ssim_removed"].sum()),
                "eligible": len(res.eligible), "budget": res.budget, "shortfall_ros": res.shortfall,
                "tau": float(c["tau"]), "ssim_threshold": float(c["ssim_threshold"]), "h": res.h, "mu": res.mu,
                "params": locked_params(cfg, layout).__dict__}
    if res.shortfall:
        log.warning("Thiếu %d ứng viên sau ⌈5g⌉ -> bù bằng ROS (nhân bản ảnh thật lớp %s)", res.shortfall, mino)
    sel = {RAW_RANDOM: [names[i] for i in raw_pick],
           **{m: [names[i] for i in res.selections[rm]] for m, rm in BAL_METHODS.items()}}
    raw_meta = {"raw_random_pool": len(raw_ok), "raw_random_passes_gate": int(np.isin(raw_pick, res.eligible).sum())}
    meta.update(raw_meta)
    out = layout.rc_selections_dir / f"{BAL_SELECTION}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, {"selections": sel, "meta": meta})
    log.info("Thiết kế 2: %s", {k: v for k, v in meta.items() if k != "params"})
    return out


def _specs(cfg: Config, ctx: Context, selection_file: Path, methods: list[str]) -> dict[str, VariantSpec]:
    from ..pool import resolve_pool

    _, mino, _ = deficit(ctx)
    saved = read_json(selection_file)
    meta = saved["meta"]
    pool = {Path(p).name: p for p in resolve_pool(ctx, mino, meta["pool"], _pool_seed(cfg, ctx, mino), False,
                                                   label="_bal").final}
    real_min = ctx.train_paths[mino]
    fill = [real_min[i] for i in oversample_indices(len(real_min), meta["shortfall_ros"], cfg.seed)]
    # C00 lấy từ pool thô nên luôn đủ g ảnh -> không bù ROS
    return {m: VariantSpec(synth_by_class={mino: [pool[n] for n in saved["selections"][m]]},
                           extra_real=[] if m == RAW_RANDOM else fill, sampler="none")
            for m in methods}


def train(cfg: Config, model: str, seeds: list[int] | None = None, methods: list[str] | None = None) -> None:
    ctx = Context.create(cfg, f"rc-bal:{model}")
    if not ctx.layout.rc_params_json.exists():
        raise RuntimeError(f"Thiết kế 2 dùng lại tham số đã khoá ở thiết kế 1: thiếu {ctx.layout.rc_params_json}")
    if not cfg.classifier.fixed_steps:
        raise ValueError("Thiết kế 2 cần classifier.fixed_steps: true (cùng số update với B0, B2)")
    if ctx.layout.rc_bal_cache_npz.exists():
        init_tensorflow(cfg)
    else:
        prepare(cfg, ctx)          # tự gọi init_tensorflow (sau Inception-v3); gọi lần hai -> TF báo lỗi
    sel = select(cfg, ctx)
    methods = list(methods or ALL_BAL_METHODS)
    unknown = set(methods) - set(ALL_BAL_METHODS)
    if unknown:
        raise ValueError(f"Phương pháp không thuộc thiết kế 2: {sorted(unknown)}")
    _train(cfg, ctx, model, seeds or cfg.classifier.seeds, _specs(cfg, ctx, sel, methods))


# ----------------------------------------------------------------------------------------------- kiểm tra đường tắt
def probe(cfg: Config, model: str, n_majority: int = 1000) -> pd.DataFrame:
    """Classifier đã train (B0, B2, C00, C0, C1, C4, C6; mọi seed có trọng số, trung bình xác suất) chấm: ảnh THẬT lớp đa số / thiểu
    số của VAL và ảnh SINH lớp đa số (pool lớp đa số của thiết kế 1, ≤ n_majority ảnh; thiết kế 2 không train trên
    ảnh sinh lớp đa số). Đường tắt "ảnh GAN -> lớp thiểu số": p(sinh đa số) cao hơn hẳn p(thật đa số), rõ hơn B0, B2."""
    from sklearn.metrics import roc_auc_score

    from ...data.loaders import paths_dataset
    from ...models.classifiers import build_model, resolve_model_name
    from ..pool import resolve_pool

    model = resolve_model_name(model)
    ctx = Context.create(cfg, f"rc-bal-probe:{model}")
    init_tensorflow(cfg)
    layout = ctx.layout
    maj, mino, _ = deficit(ctx)
    synth_maj = resolve_pool(ctx, maj, pool_size(ctx, cfg.rc.pool_mult)[maj], _pool_seed(cfg, ctx, maj), False,
                             label="_rc").final[:n_majority]
    sets = {"real_majority": ctx.val_paths[maj], "synth_majority": synth_maj, "real_minority": ctx.val_paths[mino]}
    log.info("Số ảnh: %s", {k: len(v) for k, v in sets.items()})
    rows = []
    for method in [IMBALANCED, OVERSAMPLE, *ALL_BAL_METHODS]:
        weights = sorted(layout.clf_dir.glob(f"{model}__{method}_k*__s*.weights.h5"))
        if not weights:
            log.warning("Không có trọng số %s -> bỏ qua", method)
            continue
        probs = {k: [] for k in sets}
        for w in weights:
            net, _, preprocess = build_model(model, cfg.classifier)
            net.load_weights(str(w))
            net.compile(jit_compile=getattr(net, "_dass_jit_compile", "auto"))  # Swin/ViT: không XLA
            for k, paths in sets.items():
                ds = paths_dataset(paths, cfg.classifier.size, ctx.channels, preprocess, cfg.classifier.batch_size)
                probs[k].append(net.predict(ds, verbose=0).ravel())
        p = {k: np.mean(v, axis=0) for k, v in probs.items()}
        y = np.r_[np.ones(len(p["synth_majority"])), np.zeros(len(p["real_majority"]))]
        row = {"method": method, "n_seeds": len(weights)}
        for k, v in p.items():
            row[f"p_{k}"] = float(v.mean())
            row[f"pos_{k}"] = float((v >= 0.5).mean())
        row["shift"] = row["p_synth_majority"] - row["p_real_majority"]
        row["auc_synth_vs_real_majority"] = float(roc_auc_score(y, np.r_[p["synth_majority"], p["real_majority"]]))
        rows.append(row)
        log.info("%s: p(thật đa số) %.3f | p(sinh đa số) %.3f | shift %+.3f | AUC %.3f", method,
                 row["p_real_majority"], row["p_synth_majority"], row["shift"], row["auc_synth_vs_real_majority"])
    df = pd.DataFrame(rows).assign(model=model)
    save_metrics(layout, f"shortcut_probe_bal_{model}", df)
    return df
