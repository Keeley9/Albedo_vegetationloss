# -*- coding: utf-8 -*-
"""
代码功能说明（中文）：
本脚本读取 022stepTsMK 已保存的 Theil-Sen slope 和 FDR 校正 p 值 CSV，
针对 India 和 China，计算 FDR 显著格点（q<0.05）的面积加权统计量：
  - 显著格点占比（sig_ratio）
  - 显著格点中正值/负值的占比（sig_pos_ratio / sig_neg_ratio）
  - 显著格点整体加权均值（sig_mean）
  - 显著正值加权均值（sig_pos_mean）
  - 显著负值加权均值（sig_neg_mean）
统计对象：clear-sky/all-sky ACE、ALB、LGHAP AOD
输出结果保留两位有效数字。
"""

import os
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool

warnings.filterwarnings("ignore")


# ============================================================
# 配置
# ============================================================
INPUT_DIR = "/work/home/keyue/albedo/aaaa_code/02Output/022TsMK/02_yearly_trend"
OUTPUT_DIR = "/work/home/keyue/albedo/aaaa_code/02Output/022TsMK"
COUNTRY_MASK_PATH = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "022bstepStat_sig_stats.csv"
)

COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2
SIG_LEVEL = 0.05
N_WORKERS = 36

# (sky_condition, variable, slope_file, pvalue_fdr_file)
TARGET_FILES = [
    ("clearsky", "ACE",
     "025_ace_clr_trend_slope.csv",
     "025_ace_clr_trend_pvalue_fdr.csv"),
    ("clearsky", "ALB",
     "027_adjsfcalb_trend_slope.csv",
     "027_adjsfcalb_trend_pvalue_fdr.csv"),
    ("clearsky", "LGHAP_AOD",
     "028_aod_LGHAP_trend_slope.csv",
     "028_aod_LGHAP_trend_pvalue_fdr.csv"),
    ("allsky", "ACE",
     "026_ace_all_trend_slope.csv",
     "026_ace_all_trend_pvalue_fdr.csv"),
    ("allsky", "ALB",
     "027_adjsfcalb_trend_slope.csv",
     "027_adjsfcalb_trend_pvalue_fdr.csv"),
    ("allsky", "LGHAP_AOD",
     "028_aod_LGHAP_trend_slope.csv",
     "028_aod_LGHAP_trend_pvalue_fdr.csv"),
]


# ============================================================
# 工具
# ============================================================
def sig_figs(x, n=2):
    """将浮点数保留 n 位有效数字，返回 float。"""
    if not np.isfinite(x) or x == 0:
        return x
    from math import floor, log10
    magnitude = floor(log10(abs(x)))
    factor = 10 ** (n - 1 - magnitude)
    return round(x * factor) / factor


def clean_name(x):
    return str(x).lower().replace("_", "").replace(":", "").replace(" ", "").replace("　", "")


def read_grid_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少输入 CSV: {path}")
    df = pd.read_csv(path, index_col=0)
    lat = np.array([float(x) for x in df.index], dtype=np.float64)
    lon = np.array([float(x) for x in df.columns], dtype=np.float64)
    data = df.values.astype(np.float32)

    if lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[::-1, :]
    if lon.size > 1 and lon[0] > lon[-1]:
        lon = lon[::-1]
        data = data[:, ::-1]

    return data, lat, lon


def get_field_from_npz(npz, wanted):
    field_map = {clean_name(k): k for k in npz.files}
    for name in wanted:
        key = clean_name(name)
        if key in field_map:
            return npz[field_map[key]]
    raise KeyError(f"country mask 缺少字段，期望之一: {wanted}，实际: {list(npz.files)}")


def nearest_index(source, target, tol=0.76, label="axis"):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    idx, max_diff = [], 0.0
    for v in target:
        diff = np.abs(source - v)
        k = int(np.argmin(diff))
        d = float(diff[k])
        if d > tol:
            raise ValueError(f"{label} 匹配失败: target={v}, nearest={source[k]}, diff={d}")
        idx.append(k)
        max_diff = max(max_diff, d)
    return np.array(idx, dtype=np.int32), max_diff


def load_country_mask(target_lat, target_lon):
    npz = np.load(COUNTRY_MASK_PATH, allow_pickle=True)
    raw_mask = np.asarray(
        get_field_from_npz(npz, ["countrymask", "country_mask", "mask", "data", "arr_0"]),
        dtype=np.int8)
    raw_lat = np.asarray(
        get_field_from_npz(npz, ["lat", "latitude", "lats"]), dtype=np.float64)
    raw_lon = np.asarray(
        get_field_from_npz(npz, ["lon", "longitude", "lons"]), dtype=np.float64)

    if raw_lat.size > 1 and raw_lat[0] > raw_lat[-1]:
        raw_lat = raw_lat[::-1]
        raw_mask = raw_mask[::-1, :]

    raw_lon_n = np.where(raw_lon < 0, raw_lon + 360.0, raw_lon)
    tgt_lon_n = np.where(target_lon < 0, target_lon + 360.0, target_lon)

    ilat, mld = nearest_index(raw_lat, target_lat, label="lat")
    ilon, mld2 = nearest_index(raw_lon_n, tgt_lon_n, label="lon")

    cmask = raw_mask[ilat, :][:, ilon].astype(np.int8)
    print(f"[country mask] India={np.sum(cmask==COUNTRYIDINDIA)} "
          f"China={np.sum(cmask==COUNTRYIDCHINA)} "
          f"maxLatDiff={mld:.4f} maxLonDiff={mld2:.4f}")
    return cmask


# ============================================================
# 面积加权统计（仅显著格点）
# ============================================================
def weighted_mean(vals, w):
    wsum = np.sum(w)
    if wsum <= 0 or len(vals) == 0:
        return np.nan
    return float(np.sum(vals * w) / wsum)


def compute_sig_stats(slope, pvalue_fdr, lat, cmask, country_id):
    """
    返回：
      sig_ratio        显著格点 / 国家内有效格点 总占比
      sig_mean         显著格点面积加权均值
      sig_pos_ratio    显著格点中正值占比（按格点数）
      sig_neg_ratio    显著格点中负值占比（按格点数）
      sig_pos_mean     显著正值格点面积加权均值
      sig_neg_mean     显著负值格点面积加权均值
    """
    country_m = cmask == country_id

    cos_lat = np.cos(np.deg2rad(lat)).astype(np.float64)
    w2d = cos_lat[:, None] * np.ones((1, slope.shape[1]), dtype=np.float64)

    # 国家内有效格点（slope有值）
    valid_country = country_m & np.isfinite(slope)
    n_valid = int(np.sum(valid_country))

    if n_valid == 0:
        return dict(n_valid=0, n_sig=0,
                    sig_ratio=np.nan, sig_mean=np.nan,
                    sig_pos_ratio=np.nan, sig_neg_ratio=np.nan,
                    sig_pos_mean=np.nan, sig_neg_mean=np.nan)

    # 显著格点
    sig_mask = valid_country & (pvalue_fdr < SIG_LEVEL)
    n_sig = int(np.sum(sig_mask))

    sig_ratio = n_sig / n_valid if n_valid > 0 else np.nan

    if n_sig == 0:
        return dict(n_valid=n_valid, n_sig=0,
                    sig_ratio=sig_ratio, sig_mean=np.nan,
                    sig_pos_ratio=np.nan, sig_neg_ratio=np.nan,
                    sig_pos_mean=np.nan, sig_neg_mean=np.nan)

    sig_vals = slope[sig_mask].astype(np.float64)
    sig_w    = w2d[sig_mask]

    sig_mean = weighted_mean(sig_vals, sig_w)

    pos_mask_sig = sig_mask & (slope > 0)
    neg_mask_sig = sig_mask & (slope < 0)
    n_pos = int(np.sum(pos_mask_sig))
    n_neg = int(np.sum(neg_mask_sig))

    sig_pos_ratio = n_pos / n_sig
    sig_neg_ratio = n_neg / n_sig

    sig_pos_mean = weighted_mean(
        slope[pos_mask_sig].astype(np.float64),
        w2d[pos_mask_sig]) if n_pos > 0 else np.nan

    sig_neg_mean = weighted_mean(
        slope[neg_mask_sig].astype(np.float64),
        w2d[neg_mask_sig]) if n_neg > 0 else np.nan

    return dict(
        n_valid=n_valid, n_sig=n_sig,
        sig_ratio=sig_ratio,
        sig_mean=sig_mean,
        sig_pos_ratio=sig_pos_ratio,
        sig_neg_ratio=sig_neg_ratio,
        sig_pos_mean=sig_pos_mean,
        sig_neg_mean=sig_neg_mean,
    )


# ============================================================
# 单任务处理
# ============================================================
def process_one(task):
    sky_condition, variable, slope_file, fdr_file, cmask, ref_lat = task

    slope_path = os.path.join(INPUT_DIR, slope_file)
    fdr_path   = os.path.join(INPUT_DIR, fdr_file)

    slope, lat, _ = read_grid_csv(slope_path)
    pvalue_fdr, lat_fdr, _ = read_grid_csv(fdr_path)

    if not np.allclose(lat, ref_lat, atol=1e-6):
        raise ValueError(f"{slope_file} lat 与参考 lat 不一致")
    if not np.allclose(lat_fdr, ref_lat, atol=1e-6):
        raise ValueError(f"{fdr_file} lat 与参考 lat 不一致")

    rows = []
    for country_name, country_id in [("India", COUNTRYIDINDIA),
                                      ("China", COUNTRYIDCHINA)]:
        s = compute_sig_stats(slope, pvalue_fdr, lat, cmask, country_id)

        # 保留两位有效数字
        def f(x):
            return sig_figs(x, 2) if np.isfinite(x) else np.nan

        rows.append({
            "country":        country_name,
            "sky_condition":  sky_condition,
            "variable":       variable,
            "n_valid_grids":  s["n_valid"],
            "n_sig_grids":    s["n_sig"],
            "sig_ratio":      f(s["sig_ratio"]),
            "sig_mean":       f(s["sig_mean"]),
            "sig_pos_ratio":  f(s["sig_pos_ratio"]),
            "sig_neg_ratio":  f(s["sig_neg_ratio"]),
            "sig_pos_mean":   f(s["sig_pos_mean"]),
            "sig_neg_mean":   f(s["sig_neg_mean"]),
        })

    return rows


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 80)
    print("022bstepStat.py  — 显著格点统计版")
    print(f"显著性阈值: FDR q < {SIG_LEVEL}")
    print("统计量: sig_ratio | sig_mean | sig_pos/neg_ratio | sig_pos/neg_mean")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 参考 lat 用第一个文件确定
    first_slope = os.path.join(INPUT_DIR, TARGET_FILES[0][2])
    _, ref_lat, _ = read_grid_csv(first_slope)
    first_fdr   = os.path.join(INPUT_DIR, TARGET_FILES[0][3])
    _, ref_lat_fdr, _ = read_grid_csv(first_fdr)
    if not np.allclose(ref_lat, ref_lat_fdr, atol=1e-6):
        raise ValueError("slope 与 pvalue_fdr 的 lat 不一致")

    cmask = load_country_mask(ref_lat, _)

    tasks = [
        (sky, var, sf, ff, cmask, ref_lat)
        for sky, var, sf, ff in TARGET_FILES
    ]

    n_workers = min(N_WORKERS, len(tasks))
    with Pool(n_workers) as pool:
        nested = pool.map(process_one, tasks)

    rows = [r for group in nested for r in group]
    out = pd.DataFrame(rows, columns=[
        "country", "sky_condition", "variable",
        "n_valid_grids", "n_sig_grids",
        "sig_ratio",
        "sig_mean",
        "sig_pos_ratio", "sig_neg_ratio",
        "sig_pos_mean",  "sig_neg_mean",
    ])

    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ 完成: {OUTPUT_CSV}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

