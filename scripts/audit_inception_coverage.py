"""Audit độ phủ bằng Inception-v3 (độc lập với E_d): đặc trưng ảnh thật lớp dương + ứng viên GAN hợp lệ.

Chỉ đọc, không đổi artefact: ghi `<out>/inception_<ds>.npz` (GPU, chạy qua run_gpu.sh).

    python scripts/audit_inception_coverage.py <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

R, L = Path("/data/honghanh/results"), Path("/data/honghanh/local_data")
CASES = {
    "ISIC": (R / "ISIC2016/checkpoints_isic_rc1/data", L / "real_only_v14_srv/train",
             L / "candidates_isic_rc1/pool_malignant_rc", "malignant", 3),
    "RSNA": (R / "RSNA/checkpoints_rsna_rc1/data", L / "real_only_rsna_v5_srv/train",
             L / "candidates_rsna_rc1/pool_positive_rc", "positive", 1),
}


def main(out: Path) -> None:
    from dass.data.image_io import load_images
    from dass.models.generator.inception import inception_features
    from dass.models.generator.patches import ensure_stylegan_repo

    ensure_stylegan_repo(Path("/data/honghanh/external/stylegan2-ada-pytorch"))
    out.mkdir(parents=True, exist_ok=True)
    for ds, (data, real_root, pool_dir, cls, ch) in CASES.items():
        d = np.load(data / "rc_cache.npz", allow_pickle=True)
        names = np.array(d[f"{cls}__pool_names"])
        confirmed = set(json.load(open(data / "rc_nc_confirmed.json")).get(cls, []))
        keep = (~d[f"{cls}__nc_pixel"].astype(bool)) & (d[f"{cls}__nc_dup_of"] < 0) & ~np.isin(names, list(confirmed))
        elig = np.where(keep & (d[f"{cls}__pool_logit"] >= 0))[0]
        real = [str(real_root / n) for n in d["train_names"] if n.startswith(cls + "/")]
        missing = [p for p in real if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"{ds}: thiếu {len(missing)} ảnh thật, ví dụ {missing[0]}")
        f_real = np.concatenate([inception_features(load_images(real[s:s + 1000], ch)) for s in range(0, len(real), 1000)])
        pool = [str(pool_dir / names[i]) for i in elig]
        f_pool = np.concatenate([inception_features(load_images(pool[s:s + 1000], ch)) for s in range(0, len(pool), 1000)])
        np.savez(out / f"inception_{ds}.npz", real=f_real, pool=f_pool, pool_idx=elig, pool_names=names[elig])
        print(ds, "real", f_real.shape, "pool", f_pool.shape, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
