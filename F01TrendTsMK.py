
# -*- coding: utf-8 -*-
"""
代码功能说明（中文）：
本脚本计算气溶胶直接辐射效应（ADRE）及其分量（AWE、ACE）、albedo 和 AOD，
使用 Theil-Sen 斜率 + Mann-Kendall 检验进行趋势分析。

v6 改动（基于 v5）：
1. 所有图均同时保存 PNG 300dpi + SVG 400dpi
2. 趋势地图只显示 MK sig & FDR q<0.05 的实心菱形，移除空心菱形（raw only）
3. 每个格点独立打点，不再隔格跳跃
4. India/China 内有效性不足格点显示灰色方块
5. 新增 ALB 年均值趋势线图（China 红方/India 蓝圆 + TS 拟合），保存画图数据到 CSV
6. load_country_mask 同时返回整型掩膜（区分 India=1/China=2）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats
from multiprocessing import Pool
from tqdm import tqdm
import os, pickle, shutil, sys, warnings
warnings.filterwarnings('ignore')
import cmaps
import pymannkendall as mk


# ── 允许的步长集合 & colorbar 工具函数 ──────────────────────────────────────
ALLOWED_STEPS = [0.001, 0.002, 0.005,
                 0.01,  0.02,  0.05,
                 0.1,   0.2,   0.5,
                 1,     2,     5,     10,  20,  50,
                 100,   200,   500]

def choose_step(vmax, n_target=6):
    ideal = vmax / n_target
    return min(ALLOWED_STEPS, key=lambda x: abs(x - ideal))

def symmetric_ticks(vmax, n_target=6):
    step     = choose_step(vmax, n_target)
    adj_vmax = np.ceil(vmax / step) * step
    ticks    = np.arange(-adj_vmax, adj_vmax + step * 0.5, step)
    ticks    = np.round(ticks / step) * step
    return ticks, step, adj_vmax

def tick_formatter(step):
    if step < 0.01:
        return lambda t: f"{t:.3f}"
    elif step < 0.1:
        return lambda t: f"{t:.2f}"
    elif step < 1:
        return lambda t: f"{t:.1f}"
    else:
        return lambda t: f"{int(t)}"


# ── 配置 ──────────────────────────────────────────────────────────────────────
DATA_DIR        = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
OUTPUT_DIR      = "/work/home/keyue/albedo/aaaa_code/02Output/022TsMK"
CACHE_DIR       = "/work/home/keyue/albedo/aaaa_code/02Output/022cachev6"
SHAPEFILE_PATH  = "/work/home/keyue/albedo/data/世界国家.shp"
COUNTRY_MASK_PATH = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"

AODSOURCES = {
    "Merra2": "/work/home/keyue/albedo/data/AODMerra2/MERRA2_AOD_total.npz",
    "LGHAP":  "/work/home/keyue/albedo/data/AODMerra2/LGHAP_AOD_total_1deg.npz",
}
MERRAFILL = 1.0e15

LON_MIN, LON_MAX   = 65, 135
LAT_MIN, LAT_MAX   = 5, 55
DATE_START, DATE_END = 200503, 202202

SEASONS = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11],
}

AUTOCORR_THRESHOLD = 0.428
GRID_VALID_MIN     = 9
VALIDITY_FRAC      = 0.8
SIG_LEVEL          = 0.05

CBAR_SHRINK = 0.64
GRAY_INSUF  = "#b0b0b0"

COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2

plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['font.size']   = 16

CACHE_TAG = "v6_metyear80_nanfix"
# ── 保存工具：PNG + SVG ──────────────────────────────────────────────────────
def savefig_both(fig, path_png, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig.savefig(path_png, dpi=dpi_png, bbox_inches='tight')
    path_svg = os.path.splitext(path_png)[0] + ".svg"
    fig.savefig(path_svg, dpi=dpi_svg, bbox_inches='tight', format='svg')
    plt.close(fig)
    print(f"  \u2713 保存: {os.path.basename(path_png)}  +  .svg")


# ============================================================
# country mask 加载（★ v6：返回整型掩膜 + 布尔掩膜）
# ============================================================
def load_country_mask_on_grid(target_lat, target_lon):
    """
    返回：
      cmask_int:  int8, 1=India, 2=China, 0=其他
      cmask_bool: bool, True=India 或 China
    """
    npz = np.load(COUNTRY_MASK_PATH, allow_pickle=True)
    fields = {
        k.lower().replace("_", "").replace(":", "").replace(" ", ""): k
        for k in npz.files
    }

    def _get(wantkeys):
        for w in wantkeys:
            ww = w.lower().replace("_", "").replace(":", "").replace(" ", "")
            if ww in fields:
                return npz[fields[ww]]
        raise KeyError(
            f"country_mask.npz 缺少字段，期望之一: {wantkeys}，实际: {list(npz.files)}"
        )

    raw_mask = np.asarray(
        _get(["countrymask", "country_mask", "mask", "data", "arr_0"]),
        dtype=np.int8,
    )
    raw_lat = np.asarray(_get(["lat", "latitude", "lats"]), dtype=np.float64)
    raw_lon = np.asarray(_get(["lon", "longitude", "lons"]), dtype=np.float64)

    if raw_lat.size > 1 and raw_lat[0] > raw_lat[-1]:
        raw_lat = raw_lat[::-1]
        raw_mask = raw_mask[::-1, :]

    raw_lon_norm = np.where(raw_lon < 0, raw_lon + 360.0, raw_lon)
    target_lon_norm = np.where(np.asarray(target_lon) < 0,
                               np.asarray(target_lon) + 360.0,
                               np.asarray(target_lon))

    def nn_index(source, target, tol=0.76):
        source = np.asarray(source, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        idx = []
        for v in target:
            k = int(np.argmin(np.abs(source - v)))
            if abs(source[k] - v) > tol:
                raise ValueError(
                    f"country mask 最近邻匹配失败: target={v}, "
                    f"nearest={source[k]}, diff={abs(source[k]-v)}"
                )
            idx.append(k)
        return np.array(idx, dtype=np.int32)

    ilat = nn_index(raw_lat, target_lat)
    ilon = nn_index(raw_lon_norm, target_lon_norm)

    mapped = raw_mask[ilat, :][:, ilon].astype(np.int8)
    india_china_bool = np.isin(mapped, [COUNTRYIDINDIA, COUNTRYIDCHINA])

    n_india = int(np.sum(mapped == COUNTRYIDINDIA))
    n_china = int(np.sum(mapped == COUNTRYIDCHINA))
    total = int(india_china_bool.size)

    print(
        f"  [country mask] India={n_india}  China={n_china}  "
        f"total={n_india+n_china}/{total}"
    )

    return mapped, india_china_bool


# ============================================================
# AOD 清洗
# ============================================================
def clean_aod_3d(data):
    arr   = np.asarray(data, dtype=np.float32)
    arr[arr >= MERRAFILL * 0.9] = np.nan
    valid = np.isfinite(arr) & (arr >= 0.0)
    return np.where(valid, arr, np.nan).astype(np.float32)


# ============================================================
# 灵活对齐工具
# ============================================================
def get_axis_step(axis):
    axis = np.asarray(axis, dtype=np.float64)
    if axis.size < 2:
        return np.nan
    diff = np.abs(np.diff(np.sort(axis)))
    diff = diff[np.isfinite(diff) & (diff > 0)]
    return float(np.nanmedian(diff)) if diff.size > 0 else np.nan

def get_auto_tol(sourceaxis, targetaxis, frac=0.51):
    sstep = get_axis_step(sourceaxis)
    tstep = get_axis_step(targetaxis)
    steps = [v for v in [sstep, tstep] if np.isfinite(v) and v > 0]
    if len(steps) == 0:
        return 0.51
    return float(max(steps) * frac + 1e-6)

def find_coord_index_nearest(source, target, tol):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    index, diffs = [], []
    for value in target:
        delta = np.abs(source - value)
        k     = int(np.argmin(delta))
        if delta[k] > tol:
            raise ValueError(
                f"最近邻重映射失败，目标值={value:.6f}，"
                f"最近差值={float(delta[k]):.6f}，容差={tol:.6f}")
        index.append(k)
        diffs.append(float(delta[k]))
    return (np.array(index, dtype=np.int32),
            float(np.max(diffs)) if diffs else 0.0,
            float(np.mean(diffs)) if diffs else 0.0)

def align_3d_to_target_exact(data, srclat, srclon, targetlat, targetlon, atol=0.01):
    srclat    = np.asarray(srclat,    dtype=np.float64)
    srclon    = np.asarray(srclon,    dtype=np.float64)
    targetlat = np.asarray(targetlat, dtype=np.float64)
    targetlon = np.asarray(targetlon, dtype=np.float64)
    ilat, ilon = [], []
    for tl in targetlat:
        delta = np.abs(srclat - tl); k = int(np.argmin(delta))
        if delta[k] > atol:
            raise ValueError(f"精确匹配失败 lat={tl:.6f} diff={delta[k]:.6f}")
        ilat.append(k)
    for tl in targetlon:
        delta = np.abs(srclon - tl); k = int(np.argmin(delta))
        if delta[k] > atol:
            raise ValueError(f"精确匹配失败 lon={tl:.6f} diff={delta[k]:.6f}")
        ilon.append(k)
    ilat = np.array(ilat, dtype=np.int32)
    ilon = np.array(ilon, dtype=np.int32)
    out  = np.asarray(data, dtype=np.float32)[:, ilat, :][:, :, ilon]
    report = {
        "matchedlatcount": len(ilat), "matchedloncount": len(ilon),
        "maxlatdiff": float(max(abs(srclat[ilat[k]]-targetlat[k]) for k in range(len(ilat)))),
        "maxlondiff": float(max(abs(srclon[ilon[k]]-targetlon[k]) for k in range(len(ilon)))),
        "matchmode": "exact",
    }
    return out, report

def align_3d_to_target_flexible(data, srclat, srclon, targetlat, targetlon,
                                 exactatol=0.01, allownearest=False,
                                 lattol=None, lontol=None):
    try:
        out, report = align_3d_to_target_exact(
            data, srclat, srclon, targetlat, targetlon, atol=exactatol)
        report["matchmode"]   = "exact"
        report["exactfailed"] = ""
        return out.astype(np.float32), report
    except Exception as e:
        if not allownearest:
            raise
        if lattol is None:
            lattol = get_auto_tol(srclat, targetlat)
        if lontol is None:
            lontol = get_auto_tol(srclon, targetlon)
        ilat, maxlatdiff, meanlatdiff = find_coord_index_nearest(srclat, targetlat, lattol)
        ilon, maxlondiff, meanlondiff = find_coord_index_nearest(srclon, targetlon, lontol)
        out = np.asarray(data, dtype=np.float32)[:, ilat, :][:, :, ilon]
        report = {
            "matchedlatcount": len(ilat), "matchedloncount": len(ilon),
            "maxlatdiff": float(maxlatdiff), "meanlatdiff": float(meanlatdiff),
            "maxlondiff": float(maxlondiff), "meanlondiff": float(meanlondiff),
            "matchmode": "nearestregrid",
            "lattolused": float(lattol), "lontolused": float(lontol),
            "exactfailed": str(e),
        }
        return out.astype(np.float32), report


# ============================================================
# AOD 加载与对齐
# ============================================================
def _fix_lghap_latflip(data, lat, lon):
    lat = np.asarray(lat, dtype=np.float64)
    if lat[0] > lat[-1]:
        lat  = lat[::-1].copy()
        data = data[:, ::-1, :].copy()
    return data, lat, np.asarray(lon, dtype=np.float64)

def load_aod_source(tag, path, targetlat, targetlon, target_dates):
    print(f"\n  [AOD 加载: {tag}]  {path}")
    npz      = np.load(path, allow_pickle=True)
    raw_data = npz['data']
    raw_lat  = npz['lat'].astype(np.float64)
    raw_lon  = npz['lon'].astype(np.float64)
    raw_dates = np.array([str(d) for d in npz['dates']])
    raw_data = clean_aod_3d(raw_data)
    if tag == "LGHAP":
        raw_data, raw_lat, raw_lon = _fix_lghap_latflip(raw_data, raw_lat, raw_lon)
        print(f"    LGHAP lat 翻转修正: [{raw_lat[0]:.2f} → {raw_lat[-1]:.2f}]")
    print(f"    原始维度: T={raw_data.shape[0]}, "
          f"lat=[{raw_lat[0]:.2f},{raw_lat[-1]:.2f}]({len(raw_lat)}), "
          f"lon=[{raw_lon[0]:.2f},{raw_lon[-1]:.2f}]({len(raw_lon)})")
    dates_int  = np.array([int(d) for d in raw_dates])
    time_mask  = (dates_int >= DATE_START) & (dates_int <= DATE_END)
    raw_data   = raw_data[time_mask]; raw_dates = raw_dates[time_mask]
    print(f"    时间过滤后: T={raw_data.shape[0]}  ({raw_dates[0]}–{raw_dates[-1]})")
    common_dates = np.intersect1d(raw_dates, target_dates)
    if len(common_dates) == 0:
        raise ValueError(f"{tag} AOD 与目标数据无共同日期！")
    mask_aod = np.isin(raw_dates, common_dates)
    raw_data  = raw_data[mask_aod]; raw_dates = raw_dates[mask_aod]
    print(f"    时间交集: {len(common_dates)} 月  ({common_dates[0]}–{common_dates[-1]})")
    lat_mask = (raw_lat >= LAT_MIN - 2.0) & (raw_lat <= LAT_MAX + 2.0)
    lon_mask = (raw_lon >= LON_MIN - 2.0) & (raw_lon <= LON_MAX + 2.0)
    raw_data = raw_data[:, lat_mask, :][:, :, lon_mask]
    raw_lat  = raw_lat[lat_mask]; raw_lon = raw_lon[lon_mask]
    allow_nn = (tag == "Merra2")
    aligned, report = align_3d_to_target_flexible(
        raw_data, raw_lat, raw_lon, targetlat, targetlon,
        exactatol=0.01, allownearest=allow_nn)
    print(f"    空间对齐: {report['matchmode']}  "
          f"maxLatDiff={report.get('maxlatdiff',0):.4f}  "
          f"maxLonDiff={report.get('maxlondiff',0):.4f}")
    print(f"    对齐后维度: {aligned.shape}  "
          f"有效值: {np.sum(np.isfinite(aligned))/aligned.size*100:.1f}%")
    return aligned, common_dates


# ── 缓存 ──────────────────────────────────────────────────────────────────────
def save_cache(data, name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, f"{name}.pkl"), 'wb') as f:
        pickle.dump(data, f)
    print(f"  \u2713 缓存保存: {name}")

def load_cache(name):
    p = os.path.join(CACHE_DIR, f"{name}.pkl")
    if os.path.exists(p):
        with open(p, 'rb') as f:
            print(f"  \u2713 使用缓存: {name}")
            return pickle.load(f)
    return None

def clear_cache():
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)

# ----date and time
def to_yyyymm_array(dates):
    """统一日期为 U6 字符串数组。"""
    out = []
    for d in np.asarray(dates).ravel():
        if isinstance(d, bytes):
            s = d.decode()
        else:
            s = str(d)
        out.append(s[:6])
    return np.array(out, dtype="U6")


def get_metyear(d):
    """
    气象年定义：
      Year(y)=Mar(y)+Apr(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)
    """
    s = str(d)[:6]
    y = int(s[:4])
    m = int(s[4:6])
    return y - 1 if m in [1, 2] else y


def subset_by_dates_exact(data, dates, target_dates, label="data"):
    """
    按 target_dates 的顺序严格抽取 data。
    防止不同 NPZ 日期顺序不同或缺月导致隐性错位。
    """
    dates = to_yyyymm_array(dates)
    target_dates = to_yyyymm_array(target_dates)

    if len(np.unique(dates)) != len(dates):
        dup = pd.Series(dates).value_counts()
        dup = dup[dup > 1].index.tolist()
        raise ValueError(f"{label} 存在重复日期: {dup[:10]}")

    date_to_idx = {d: i for i, d in enumerate(dates)}
    missing = [d for d in target_dates if d not in date_to_idx]
    if missing:
        raise ValueError(f"{label} 缺少目标日期: {missing[:10]}")

    idx = np.array([date_to_idx[d] for d in target_dates], dtype=np.int64)
    return np.asarray(data)[idx]


def assert_ceres_inputs_consistent(rad_dict):
    """
    显式检查 CERES 各变量 date/lat/lon 是否一致。
    防止直接共用 dates_mask 造成隐性错位。
    """
    required = [
        "adjclrswup",
        "adjpristineswup",
        "adjallnoaeroswup",
        "adjallswup",
        "adjsfcalb",
    ]

    ref = rad_dict["adjclrswup"]
    ref_dates = to_yyyymm_array(ref["dates"])
    ref_lat = np.asarray(ref["lat"], dtype=np.float64)
    ref_lon = np.asarray(ref["lon"], dtype=np.float64)

    for key in required:
        if key not in rad_dict:
            raise KeyError(f"rad_dict 缺少变量: {key}")

        cur = rad_dict[key]
        cur_dates = to_yyyymm_array(cur["dates"])
        cur_lat = np.asarray(cur["lat"], dtype=np.float64)
        cur_lon = np.asarray(cur["lon"], dtype=np.float64)

        if not np.array_equal(cur_dates, ref_dates):
            raise ValueError(f"CERES 日期不一致: {key} vs adjclrswup")

        if not np.allclose(cur_lat, ref_lat, atol=1e-6):
            raise ValueError(f"CERES lat 不一致: {key} vs adjclrswup")

        if not np.allclose(cur_lon, ref_lon, atol=1e-6):
            raise ValueError(f"CERES lon 不一致: {key} vs adjclrswup")

# ── 辐射数据加载 ──────────────────────────────────────────────────────────────
def load_npz_file(fp):
    f = np.load(fp)
    return {'data': f['data'], 'dates': f['dates'],
            'lat': f['lat'], 'lon': f['lon']}

def load_radiation_data():
    cached = load_cache('raw_radiation_data')
    if cached:
        return cached
    files = {
        'adjclrswup':       os.path.join(DATA_DIR, 'adjclrswup_monthly.npz'),
        'adjpristineswup':  os.path.join(DATA_DIR, 'adjpristineswup_monthly.npz'),
        'adjallnoaeroswup': os.path.join(DATA_DIR, 'adjallnoaeroswup_monthly.npz'),
        'adjallswup':       os.path.join(DATA_DIR, 'adjallswup_monthly.npz'),
        'adjsfcalb':        os.path.join(DATA_DIR, 'adjsfcalb_monthly.npz'),
    }
    with Pool(5) as pool:
        results = list(tqdm(pool.imap(load_npz_file, files.values()),
                            total=5, desc='加载辐射数据'))
    data_dict = {k: v for k, v in zip(files.keys(), results)}
    save_cache(data_dict, 'raw_radiation_data')
    return data_dict

def filter_dates(dates, start, end):
    dates_int = np.array([int(d) for d in dates])
    return (dates_int >= start) & (dates_int <= end)

def crop_region(data, lat, lon):
    lat_mask = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    lon_mask = (lon >= LON_MIN) & (lon <= LON_MAX)
    return (data[:, lat_mask, :][:, :, lon_mask],
            lat[lat_mask], lon[lon_mask])


# ── ADRE 计算 ────────────────────────────────────────────────────────────────

def calculate_adre(rad_dict, dates_mask):
    cached = load_cache(f"adre_results_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[ADRE 计算与数据严格对齐  {CACHE_TAG}]")

    assert_ceres_inputs_consistent(rad_dict)

    lat = np.asarray(rad_dict["adjclrswup"]["lat"], dtype=np.float64)
    lon = np.asarray(rad_dict["adjclrswup"]["lon"], dtype=np.float64)
    all_dates = to_yyyymm_array(rad_dict["adjclrswup"]["dates"])
    target_dates_rad = all_dates[dates_mask]

    def clean_flux(x):
        x = np.asarray(x, dtype=np.float32)
        return np.where(np.isfinite(x) & (x >= 0.0) & (x <= 1500.0), x, np.nan)

    def clean_alb(x):
        x = np.asarray(x, dtype=np.float32)
        return np.where(np.isfinite(x) & (x > 0.0) & (x <= 1.0), x, np.nan)

    pristine_full = clean_flux(subset_by_dates_exact(
        rad_dict["adjpristineswup"]["data"],
        rad_dict["adjpristineswup"]["dates"],
        target_dates_rad,
        "adjpristineswup",
    ))
    clrsky_full = clean_flux(subset_by_dates_exact(
        rad_dict["adjclrswup"]["data"],
        rad_dict["adjclrswup"]["dates"],
        target_dates_rad,
        "adjclrswup",
    ))
    allnoaero_full = clean_flux(subset_by_dates_exact(
        rad_dict["adjallnoaeroswup"]["data"],
        rad_dict["adjallnoaeroswup"]["dates"],
        target_dates_rad,
        "adjallnoaeroswup",
    ))
    allsky_full = clean_flux(subset_by_dates_exact(
        rad_dict["adjallswup"]["data"],
        rad_dict["adjallswup"]["dates"],
        target_dates_rad,
        "adjallswup",
    ))
    adjsfcalb_full = clean_alb(subset_by_dates_exact(
        rad_dict["adjsfcalb"]["data"],
        rad_dict["adjsfcalb"]["dates"],
        target_dates_rad,
        "adjsfcalb",
    ))

    pristine, lat_c, lon_c = crop_region(pristine_full, lat, lon)
    clrsky, _, _ = crop_region(clrsky_full, lat, lon)
    allnoaero, _, _ = crop_region(allnoaero_full, lat, lon)
    allsky, _, _ = crop_region(allsky_full, lat, lon)
    adjsfcalb, _, _ = crop_region(adjsfcalb_full, lat, lon)

    print(
        f"  [目标网格] lat=[{lat_c[0]:.2f},{lat_c[-1]:.2f}]({len(lat_c)}), "
        f"lon=[{lon_c[0]:.2f},{lon_c[-1]:.2f}]({len(lon_c)})"
    )

    aod_aligned = {}
    aod_dates_map = {}
    for tag, path in AODSOURCES.items():
        aligned, common_dates = load_aod_source(
            tag, path, lat_c, lon_c, target_dates_rad
        )
        aod_aligned[tag] = aligned
        aod_dates_map[tag] = to_yyyymm_array(common_dates)

    common_all = target_dates_rad.copy()
    for tag in AODSOURCES:
        common_all = np.intersect1d(common_all, aod_dates_map[tag])
    common_all = to_yyyymm_array(common_all)

    if len(common_all) == 0:
        raise ValueError("CERES 与 AOD 无共同日期")

    print(
        f"\n  [全局时间对齐] 共同日期: {len(common_all)} 月 "
        f"({common_all[0]}–{common_all[-1]})"
    )

    pristine = subset_by_dates_exact(pristine, target_dates_rad, common_all, "pristine_cropped")
    clrsky = subset_by_dates_exact(clrsky, target_dates_rad, common_all, "clrsky_cropped")
    allnoaero = subset_by_dates_exact(allnoaero, target_dates_rad, common_all, "allnoaero_cropped")
    allsky = subset_by_dates_exact(allsky, target_dates_rad, common_all, "allsky_cropped")
    adjsfcalb = subset_by_dates_exact(adjsfcalb, target_dates_rad, common_all, "adjsfcalb_cropped")

    for tag in AODSOURCES:
        aod_aligned[tag] = subset_by_dates_exact(
            aod_aligned[tag],
            aod_dates_map[tag],
            common_all,
            f"AOD_{tag}",
        )

    adre_clr = (pristine - clrsky).astype(np.float32)
    adre_all = (allnoaero - allsky).astype(np.float32)

    awe_clr = np.where(np.isfinite(adre_clr) & (adre_clr > 0), adre_clr, np.nan).astype(np.float32)
    awe_all = np.where(np.isfinite(adre_all) & (adre_all > 0), adre_all, np.nan).astype(np.float32)

    # 关键修正：NaN 保持 NaN，不再被误变成 0
    ace_clr = np.where(np.isfinite(adre_clr), np.minimum(adre_clr, 0.0), np.nan).astype(np.float32)
    ace_all = np.where(np.isfinite(adre_all), np.minimum(adre_all, 0.0), np.nan).astype(np.float32)

    ace_clr_cond = np.where(np.isfinite(adre_clr) & (adre_clr < 0), adre_clr, np.nan).astype(np.float32)
    ace_all_cond = np.where(np.isfinite(adre_all) & (adre_all < 0), adre_all, np.nan).astype(np.float32)

    r = {
        "adre_clr": adre_clr,
        "adre_all": adre_all,
        "awe_clr": awe_clr,
        "awe_all": awe_all,
        "ace_clr": ace_clr,
        "ace_all": ace_all,
        "ace_clr_cond": ace_clr_cond,
        "ace_all_cond": ace_all_cond,
        "adjsfcalb": adjsfcalb.astype(np.float32),
        "aod_LGHAP": aod_aligned["LGHAP"].astype(np.float32),
        "aod_Merra2": aod_aligned["Merra2"].astype(np.float32),
        "lat": lat_c,
        "lon": lon_c,
        "dates": common_all,
    }

    print("\n  [自验证]")
    print(f"    ADRE clr 均值: {np.nanmean(adre_clr):.3f}")
    print(f"    ACE contribution clr 均值: {np.nanmean(r['ace_clr']):.3f}")
    print(f"    ACE conditional clr 均值:  {np.nanmean(r['ace_clr_cond']):.3f}")
    print(f"    ACE contribution NaN 数: {np.isnan(r['ace_clr']).sum():,}")
    for tag in AODSOURCES:
        k = f"aod_{tag}"
        print(f"    AOD ({tag}) 均值: {np.nanmean(r[k]):.4f}")

    save_cache(r, f"adre_results_{CACHE_TAG}")
    return r

# ── 格点级有效性 ─────────────────────────────────────────────────────────────
def yearly_mean_grid(data, dates):
    """
    按气象年聚合：
      Year(y)=Mar(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)

    有效性：
      每个气象年理论 12 个月；
      年均值要求该格点 >= ceil(12*VALIDITY_FRAC) 个有效月。
    """
    dates = to_yyyymm_array(dates)
    metyears = np.array([get_metyear(d) for d in dates], dtype=np.int32)

    expected_months = 12
    need_months = int(np.ceil(expected_months * VALIDITY_FRAC))

    out = []
    yr_list = []

    for y in sorted(np.unique(metyears)):
        year_mask = metyears == y
        if np.sum(year_mask) < need_months:
            continue

        year_data = np.asarray(data[year_mask], dtype=np.float32)
        valid_count = np.sum(np.isfinite(year_data), axis=0)
        valid_per_grid = valid_count >= need_months

        with np.errstate(all="ignore"):
            year_mean = np.nanmean(year_data, axis=0)

        year_mean = np.where(valid_per_grid, year_mean, np.nan).astype(np.float32)

        out.append(year_mean)
        yr_list.append(int(y))

    if not out:
        return np.empty((0,) + data.shape[1:], dtype=np.float32), np.array([], dtype=np.int32)

    return np.stack(out, axis=0).astype(np.float32), np.array(yr_list, dtype=np.int32)

def seasonal_yearly_mean_grid(data, dates, season_months):
    """
    季节趋势聚合。
    DJF(y)=Dec(y)+Jan(y+1)+Feb(y+1)

    有效性：
      每季理论 3 个月；
      >= ceil(3*VALIDITY_FRAC) 个有效月。
      当 VALIDITY_FRAC=0.8 时，要求 3 个月均有效。
    """
    dates = to_yyyymm_array(dates)
    years_for_loop = sorted(np.unique([get_metyear(d) for d in dates]))

    expected_months = len(season_months)
    need_months = int(np.ceil(expected_months * VALIDITY_FRAC))

    out = []
    yr_list = []

    years = np.array([int(d[:4]) for d in dates], dtype=np.int32)
    months = np.array([int(d[4:6]) for d in dates], dtype=np.int8)

    for y in years_for_loop:
        if 12 in season_months:
            mask = (
                ((years == y) & (months == 12)) |
                ((years == y + 1) & np.isin(months, [1, 2]))
            )
        else:
            mask = (years == y) & np.isin(months, season_months)

        if np.sum(mask) < need_months:
            continue

        season_data = np.asarray(data[mask], dtype=np.float32)
        valid_count = np.sum(np.isfinite(season_data), axis=0)
        valid_per_grid = valid_count >= need_months

        with np.errstate(all="ignore"):
            season_mean = np.nanmean(season_data, axis=0)

        season_mean = np.where(valid_per_grid, season_mean, np.nan).astype(np.float32)

        out.append(season_mean)
        yr_list.append(int(y))

    if not out:
        return np.empty((0,) + data.shape[1:], dtype=np.float32), np.array([], dtype=np.int32)

    return np.stack(out, axis=0).astype(np.float32), np.array(yr_list, dtype=np.int32)

def monthly_climatology(data, dates):
    """
    按日历月计算格点月气候态。
    每个格点、每个月要求有效样本数 >= ceil(N_month * VALIDITY_FRAC)。
    """
    dates = to_yyyymm_array(dates)
    months = np.array([int(d[4:6]) for d in dates], dtype=np.int8)

    clim = {}

    for m in range(1, 13):
        month_mask = months == m
        n_month = int(np.sum(month_mask))

        if n_month == 0:
            continue

        month_data = np.asarray(data[month_mask], dtype=np.float32)
        need = int(np.ceil(n_month * VALIDITY_FRAC))
        valid_count = np.sum(np.isfinite(month_data), axis=0)
        ok = valid_count >= need

        with np.errstate(all="ignore"):
            month_mean = np.nanmean(month_data, axis=0)

        month_mean = np.where(ok, month_mean, np.nan).astype(np.float32)
        clim[m] = month_mean

    return clim


def monthly_anomaly(data, dates, clim):
    """
    月异常：
      x'(t)=x(t)-clim(month)
    clim 中为 NaN 的格点继续保持 NaN。
    """
    dates = to_yyyymm_array(dates)
    anom = np.full_like(np.asarray(data, dtype=np.float32), np.nan, dtype=np.float32)

    for i, d in enumerate(dates):
        m = int(d[4:6])
        if m in clim:
            anom[i] = data[i] - clim[m]

    return anom


# ── FDR 校正 ──────────────────────────────────────────────────────────────────
def apply_fdr(pvalue_2d, test_mask=None):
    """
    Benjamini-Hochberg FDR 校正。
    若提供 test_mask，则只在 test_mask=True 且 p 有效的格点内做 FDR。
    这可避免对研究区外格点一起校正导致过度保守。
    """
    pvalue_2d = np.asarray(pvalue_2d, dtype=np.float64)
    flat = pvalue_2d.ravel()

    valid = np.isfinite(flat)

    if test_mask is not None:
        test_mask_flat = np.asarray(test_mask, dtype=bool).ravel()
        if test_mask_flat.shape != flat.shape:
            raise ValueError("apply_fdr: test_mask shape 与 pvalue_2d 不一致")
        valid = valid & test_mask_flat

    q = np.full(flat.shape, np.nan, dtype=np.float64)

    if valid.sum() > 0:
        pv = flat[valid]
        n = len(pv)

        order = np.argsort(pv)
        pv_sorted = pv[order]

        ranks = np.arange(1, n + 1, dtype=np.float64)
        q_sorted = pv_sorted * n / ranks

        q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
        q_sorted = np.minimum(q_sorted, 1.0)

        q_valid = np.empty(n, dtype=np.float64)
        q_valid[order] = q_sorted
        q[valid] = q_valid

    return q.reshape(pvalue_2d.shape).astype(np.float32)

def lag1_autocorr(y):
    """
    对已按时间排序的一维序列计算 lag-1 autocorrelation。
    """
    v = np.asarray(y, dtype=np.float64)
    v = v[np.isfinite(v)]

    if len(v) < 4:
        return 0.0

    mu = np.mean(v)
    num = np.sum((v[:-1] - mu) * (v[1:] - mu))
    den = np.sum((v - mu) ** 2)

    return float(num / den) if den != 0 else 0.0


def tsmk_single(y, x_year):
    """
    单格点 Theil-Sen + MK。

    y:
      年均或季节均值序列。
    x_year:
      对应真实年份，例如 2005, 2006, ..., 2021。

    Theil-Sen 斜率单位：
      per year
    """
    y = np.asarray(y, dtype=np.float64)
    x_year = np.asarray(x_year, dtype=np.float64)

    valid = np.isfinite(y) & np.isfinite(x_year)

    if valid.sum() < GRID_VALID_MIN:
        return np.nan, np.nan, False

    yv = y[valid]
    xv = x_year[valid]

    order = np.argsort(xv)
    xv = xv[order]
    yv = yv[order]

    try:
        sl = float(stats.theilslopes(yv, xv).slope)

        r1 = lag1_autocorr(yv)
        use_hr = abs(r1) >= AUTOCORR_THRESHOLD

        if use_hr:
            res = mk.hamed_rao_modification_test(yv)
        else:
            res = mk.original_test(yv)

        return sl, float(res.p), bool(use_hr)

    except Exception:
        return np.nan, np.nan, False


def tsmk_grid(data_yt, years, fdr_mask=None):
    """
    格点级 TS+MK。
    data_yt:
      shape=(n_year, nlat, nlon)
    years:
      shape=(n_year,), 真实年份。
    fdr_mask:
      shape=(nlat, nlon)，建议传入 India/China mask。
    """
    data_yt = np.asarray(data_yt, dtype=np.float32)
    years = np.asarray(years, dtype=np.float64)

    if data_yt.shape[0] != len(years):
        raise ValueError(
            f"tsmk_grid: data_yt time dim={data_yt.shape[0]}, "
            f"but len(years)={len(years)}"
        )

    n_y, n_la, n_lo = data_yt.shape

    min_valid_years = max(GRID_VALID_MIN, int(np.ceil(n_y * VALIDITY_FRAC)))

    slope = np.full((n_la, n_lo), np.nan, dtype=np.float32)
    pvalue = np.full((n_la, n_lo), np.nan, dtype=np.float32)

    valid_mask = np.sum(np.isfinite(data_yt), axis=0) >= min_valid_years
    valid_grids = int(np.sum(valid_mask))
    total_grids = n_la * n_lo

    print(
        f"    格点有效性: {valid_grids}/{total_grids} "
        f"({valid_grids/total_grids*100:.1f}%), "
        f"min_valid_years={min_valid_years}/{n_y}"
    )

    hr_cnt = 0
    v_cnt = 0

    for i in range(n_la):
        for j in range(n_lo):
            if not valid_mask[i, j]:
                continue

            sl, pv, use_hr = tsmk_single(data_yt[:, i, j], years)

            slope[i, j] = sl
            pvalue[i, j] = pv

            if np.isfinite(sl):
                v_cnt += 1
                if use_hr:
                    hr_cnt += 1

    hr_ratio = hr_cnt / v_cnt if v_cnt > 0 else 0.0

    if fdr_mask is not None:
        fdr_test_mask = valid_mask & np.asarray(fdr_mask, dtype=bool)
    else:
        fdr_test_mask = valid_mask

    pvalue_fdr = apply_fdr(pvalue, test_mask=fdr_test_mask)

    return slope, pvalue, pvalue_fdr, float(hr_ratio)


# ── 统计量计算 ────────────────────────────────────────────────────────────────
def compute_all_statistics(results, filtered_dates, country_mask_2d=None):
    cached = load_cache(f"all_statistics_tsmk_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[Theil-Sen + Mann-Kendall 统计量计算  {CACHE_TAG}]")

    filtered_dates = to_yyyymm_array(filtered_dates)

    var_names = [
        "adre_clr", "adre_all",
        "awe_clr", "awe_all",
        "ace_clr", "ace_all",
        "ace_clr_cond", "ace_all_cond",
        "adjsfcalb",
        "aod_LGHAP", "aod_Merra2",
    ]

    sd = {
        "mean": {},
        "yearly_trend": {},
        "seasonal_trend": {},
        "monthly_clim": {},
        "anomaly_trend": {},
    }

    for var in tqdm(var_names, desc="处理变量"):
        if var not in results:
            print(f"  跳过缺失变量: {var}")
            continue

        print(f"\n  变量: {var}")

        data = np.asarray(results[var], dtype=np.float32)

        with np.errstate(all="ignore"):
            sd["mean"][var] = np.nanmean(data, axis=0).astype(np.float32)

        # 年际趋势：气象年
        print("    计算气象年趋势...")
        yd, years = yearly_mean_grid(data, filtered_dates)

        if len(years) >= GRID_VALID_MIN:
            sl, pv, pv_fdr, hr = tsmk_grid(
                yd,
                years,
                fdr_mask=country_mask_2d,
            )
            sd["yearly_trend"][var] = {
                "slope": sl,
                "pvalue": pv,
                "pvalue_fdr": pv_fdr,
                "years": years,
                "hamed_rao_ratio": hr,
                "year_definition": "Year(y)=Mar(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)",
                "validity_frac": VALIDITY_FRAC,
            }
            print(f"    Hamed-Rao 使用率: {hr*100:.1f}%")
        else:
            print(f"    年数不足，跳过 yearly trend: n_year={len(years)}")

        # 季节趋势
        sd["seasonal_trend"][var] = {}

        for season, months in SEASONS.items():
            print(f"    计算 {season} 趋势...")
            syd, syrs = seasonal_yearly_mean_grid(data, filtered_dates, months)

            if len(syrs) >= GRID_VALID_MIN:
                sl_s, pv_s, pv_fdr_s, hr_s = tsmk_grid(
                    syd,
                    syrs,
                    fdr_mask=country_mask_2d,
                )
                sd["seasonal_trend"][var][season] = {
                    "slope": sl_s,
                    "pvalue": pv_s,
                    "pvalue_fdr": pv_fdr_s,
                    "years": syrs,
                    "hamed_rao_ratio": hr_s,
                    "validity_frac": VALIDITY_FRAC,
                }
            else:
                print(f"      {season} 年数不足，跳过: n_year={len(syrs)}")

        # 月气候态
        sd["monthly_clim"][var] = monthly_climatology(data, filtered_dates)

        # 去固定月气候态异常趋势
        print("    计算固定月气候态异常趋势...")
        clim_for_anom = monthly_climatology(data, filtered_dates)
        anom = monthly_anomaly(data, filtered_dates, clim_for_anom)

        ayd, ayrs = yearly_mean_grid(anom, filtered_dates)

        if len(ayrs) >= GRID_VALID_MIN:
            sl_a, pv_a, pv_fdr_a, hr_a = tsmk_grid(
                ayd,
                ayrs,
                fdr_mask=country_mask_2d,
            )
            sd["anomaly_trend"][var] = {
                "slope": sl_a,
                "pvalue": pv_a,
                "pvalue_fdr": pv_fdr_a,
                "years": ayrs,
                "hamed_rao_ratio": hr_a,
                "anomaly_definition": "x' = x - calendar-month climatology",
                "validity_frac": VALIDITY_FRAC,
            }
        else:
            print(f"    异常趋势年数不足，跳过: n_year={len(ayrs)}")

    save_cache(sd, f"all_statistics_tsmk_{CACHE_TAG}")
    return sd


# ── 绘图 ─────────────────────────────────────────────────────────────────────
def setup_map(ax):
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    if not os.path.exists(SHAPEFILE_PATH):
        raise FileNotFoundError(f"Required shapefile not found:\n  {SHAPEFILE_PATH}")
    shp = Reader(SHAPEFILE_PATH)
    ax.add_geometries(shp.geometries(), ccrs.PlateCarree(),
                      facecolor='none', edgecolor='k', linewidth=0.5, zorder=9)
    ax.set_xticks(np.arange(70, 140, 10), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(10, 60, 10),  crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14)


def plot_trend(slope, pvalue, pvalue_fdr, lon, lat, title, cmap_obj,
               vmin, vmax, n_levels, out_png, csv_path,
               is_ace=False, hr_ratio=0.0,
               is_cond=False,
               country_mask_2d=None):
    """
    ★ v6 改动：
    - 只显示 MK sig & FDR q<0.05 的实心菱形（每格独立打点）
    - 移除空心菱形（raw sig only）
    - India/China 内 slope 为 NaN 的格点显示灰色方块
    - 同时保存 PNG + SVG
    """
    slope_plot = slope.copy().astype(np.float64)
    if country_mask_2d is not None:
        slope_plot[~country_mask_2d] = np.nan

    fig, ax = plt.subplots(1, 1, figsize=(14, 9),
                           subplot_kw={'projection': ccrs.PlateCarree()})
    setup_map(ax)
    lo2, la2 = np.meshgrid(lon, lat)

    raw_vmax              = max(abs(vmin), abs(vmax))
    ticks, step, adj_vmax = symmetric_ticks(raw_vmax, n_target=6)
    boundaries = ticks; n_colors = len(boundaries) - 1

    if hasattr(cmap_obj, 'colors'):
        cf = list(cmap_obj.colors)
    else:
        cf = [cmap_obj(i) for i in np.linspace(0, 1, 256)]
    idx  = np.linspace(0, len(cf) - 1, n_colors, dtype=int)
    cmap = mcolors.ListedColormap([cf[k] for k in idx])
    norm = mcolors.BoundaryNorm(boundaries, n_colors)

    im = ax.pcolormesh(lo2, la2, slope_plot,
                       transform=ccrs.PlateCarree(),
                       cmap=cmap, norm=norm, zorder=1)

    # ★ v6：灰色方块 — India/China 内数据不足（slope=NaN）
    if country_mask_2d is not None:
        insuf = country_mask_2d & np.isnan(slope)
        if np.any(insuf):
            ax.scatter(lo2[insuf], la2[insuf],
                       c=GRAY_INSUF, s=18, marker='s', edgecolors='none',
                       transform=ccrs.PlateCarree(), zorder=2, rasterized=True)

    # ★ v6：仅显示 MK sig & FDR q<0.05 的实心菱形，每格独立
    fdr_sig = (pvalue_fdr < SIG_LEVEL) & np.isfinite(slope)
    if country_mask_2d is not None:
        fdr_sig = fdr_sig & country_mask_2d
    if np.any(fdr_sig):
        ax.scatter(lo2[fdr_sig], la2[fdr_sig],
                   c='black', s=12, marker='d', edgecolors='none',
                   transform=ccrs.PlateCarree(), zorder=5, rasterized=True)

    cb = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.10,
                      shrink=CBAR_SHRINK, extend='both', ticks=ticks)
    cb.ax.tick_params(labelsize=14)
    fmt = tick_formatter(step)
    cb.ax.set_xticklabels([fmt(t) for t in ticks])

    if is_ace:
        if is_cond:
            cb.set_label('ACE Conditional Intensity Trend (W m$^{-2}$ yr$^{-1}$)',
                         fontsize=15)
        else:
            cb.set_label('ACE Contribution Trend (W m$^{-2}$ yr$^{-1}$)',
                         fontsize=15)
        cb.ax.text(0.0, -2.0, '\u2190 Cooling Enhanced',
                   transform=cb.ax.transAxes, fontsize=14,
                   ha='left', va='top', color='blue', fontweight='bold')
        cb.ax.text(1.0, -2.0, 'Cooling Weakened \u2192',
                   transform=cb.ax.transAxes, fontsize=14,
                   ha='right', va='top', color='red', fontweight='bold')
    else:
        cb.set_label('Theil-Sen slope (per year)', fontsize=15)

    # ★ v6：图例只保留 FDR sig 实心菱形 + 灰色格点
    leg_handles = [
        Line2D([0], [0], marker='d', color='w', mfc='black', ms=8,
               label=f'MK sig. & FDR q<{SIG_LEVEL}'),
        Patch(facecolor=GRAY_INSUF, edgecolor='none',
              label='< 80% valid months'),
    ]
    legend = ax.legend(handles=leg_handles, loc='lower right', fontsize=14)
    legend.set_zorder(10)

    txt = ax.text(0.02, 0.02, f'Hamed-Rao usage: {hr_ratio*100:.1f}%',
                  transform=ax.transAxes, fontsize=14, va='bottom',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    txt.set_zorder(10)

    ax.set_title(title, fontsize=18, fontweight='bold')
    plt.tight_layout()

    # ★ v6：PNG + SVG
    savefig_both(fig, out_png)

    pd.DataFrame(slope, index=lat, columns=lon).to_csv(
        csv_path.replace('.csv', '_slope.csv'))
    pd.DataFrame(pvalue, index=lat, columns=lon).to_csv(
        csv_path.replace('.csv', '_pvalue.csv'))
    pd.DataFrame(pvalue_fdr, index=lat, columns=lon).to_csv(
        csv_path.replace('.csv', '_pvalue_fdr.csv'))


# ============================================================
# ★ v6 新增：ALB 年均值趋势线图
# ============================================================
def weighted_annual_mean(data3d, dates, lat, mask_2d):
    """
    面积加权气象年均值。
    Year(y)=Mar(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)

    对区域月均值序列，要求每个气象年 >= ceil(12*VALIDITY_FRAC) 个有效月。
    """
    dates = to_yyyymm_array(dates)
    metyears = np.array([get_metyear(d) for d in dates], dtype=np.int32)

    cos_w = np.cos(np.deg2rad(lat))
    w2d = cos_w[:, np.newaxis] * np.ones((1, data3d.shape[2]))
    w2d = np.where(mask_2d, w2d, 0.0)

    expected_months = 12
    need_months = int(np.ceil(expected_months * VALIDITY_FRAC))

    yr_list = []
    ann_list = []

    for y in sorted(np.unique(metyears)):
        ymask = metyears == y
        if np.sum(ymask) < need_months:
            continue

        ydata = np.asarray(data3d[ymask], dtype=np.float32)

        monthly_vals = []

        for t in range(ydata.shape[0]):
            field = ydata[t]
            valid = np.isfinite(field) & mask_2d

            if valid.any() and np.sum(w2d[valid]) > 0:
                monthly_vals.append(
                    float(np.sum(field[valid] * w2d[valid]) / np.sum(w2d[valid]))
                )
            else:
                monthly_vals.append(np.nan)

        monthly_vals = np.array(monthly_vals, dtype=np.float64)
        n_valid = int(np.sum(np.isfinite(monthly_vals)))

        if n_valid >= need_months:
            ann_list.append(float(np.nanmean(monthly_vals)))
        else:
            ann_list.append(np.nan)

        yr_list.append(int(y))

    return np.array(ann_list, dtype=np.float64), np.array(yr_list, dtype=np.int32)


def plot_albedo_trend_line(results, dates, lat, lon, cmask_int, output_dir):
    """
    ★ v6 新增：
    CERES ALB 年均值趋势线图
    China：红色方形实线 + 红色虚线 TS 拟合
    India：蓝色圆形实线 + 蓝色虚线 TS 拟合
    图例标注 slope per decade，保存画图数据到 CSV
    """
    print("\n[ALB 年均值趋势线图]")
    alb3d = results['adjsfcalb']

    india_mask = (cmask_int == COUNTRYIDINDIA)
    china_mask = (cmask_int == COUNTRYIDCHINA)

    ai, yi = weighted_annual_mean(alb3d, dates, lat, india_mask)
    ac, yc = weighted_annual_mean(alb3d, dates, lat, china_mask)

    # 确保年份对齐
    common_years = np.intersect1d(yi, yc)
    ai_sel = np.array([ai[np.where(yi == y)[0][0]] for y in common_years])
    ac_sel = np.array([ac[np.where(yc == y)[0][0]] for y in common_years])
    years  = common_years

    # Theil-Sen 拟合
    def ts_fit(ann, yrs):
        fin = np.isfinite(ann)
        if fin.sum() < 5:
            return np.full(len(yrs), np.nan), np.nan
        sl, ic, _, _ = stats.theilslopes(ann[fin], yrs[fin].astype(float))
        return (ic + sl * yrs.astype(float)).astype(np.float64), float(sl)

    ti, si = ts_fit(ai_sel, years)
    tc, sc = ts_fit(ac_sel, years)

    # slope per decade
    si_dec = si * 10
    sc_dec = sc * 10

    print(f"  India TS slope: {si:+.6f} yr\u207b\u00b9  ({si_dec:+.5f} decade\u207b\u00b9)")
    print(f"  China TS slope: {sc:+.6f} yr\u207b\u00b9  ({sc_dec:+.5f} decade\u207b\u00b9)")

    # 保存 CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, 'ALB_annual_trend_china_india.csv')
    pd.DataFrame({
        'year': years,
        'ALB_India': ai_sel, 'ALB_China': ac_sel,
        'TS_India': ti, 'TS_China': tc,
        'TS_slope_India_per_yr': si, 'TS_slope_China_per_yr': sc,
        'TS_slope_India_per_decade': si_dec, 'TS_slope_China_per_decade': sc_dec,
    }).to_csv(csv_path, index=False)
    print(f"  \u2713 CSV: {os.path.basename(csv_path)}")

    # 绘图
    fig, ax = plt.subplots(figsize=(18, 5))

    ax.plot(years, ai_sel, 'o-', color='#2874a6', lw=1.5, ms=5, alpha=0.65,
            label='India')
    ax.plot(years, ac_sel, 's-', color='#c0392b', lw=1.5, ms=5, alpha=0.65,
            label='China')
    ax.plot(years, ti, '--', color='#1a5276', lw=2.2,
            label=f'India TS ({si_dec:+.5f} decade\u207b\u00b9)')
    ax.plot(years, tc, '--', color='#7b241c', lw=2.2,
            label=f'China TS ({sc_dec:+.5f} decade\u207b\u00b9)')

    ax.set_xlabel('Year', fontsize=16)
    ax.set_ylabel('ALB', fontsize=16)
    ax.set_xlim(years[0] - 0.5, years[-1] + 0.5)
    ax.set_title('CERES Surface Albedo Annual Mean '
                 f'{years[0]}\u2013{years[-1]}',
                 fontsize=18, fontweight='bold')
    ax.legend(fontsize=14, ncol=2)
    ax.grid(alpha=0.3, ls='--')
    ax.tick_params(labelsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    png_path = os.path.join(output_dir, 'ALB_annual_trend_china_india.png')
    savefig_both(fig, png_path)


# ── 主函数 ────────────────────────────────────────────────────────────────────
def main(force=False):
    print("=" * 70)
    print("022stepTsMK  v6")
    print("  \u2460 LGHAP AOD lat 翻转修正")
    print("  \u2461 MERRA2 AOD 灵活对齐")
    print("  \u2462 LGHAP + MERRA2 AOD 趋势")
    print("  \u2463 ACE contribution + conditional")
    print("  \u2464 colorbar shrink=0.64")
    print("  \u2465 country_mask (India+China)")
    print("  \u2605 v6: PNG+SVG | FDR-only \u25c6 | gray insuf | ALB trend line")
    print(f"DJF(y)=Dec(y)+Jan(y+1)+Feb(y+1) | FDR校正 | 格点级有效性")
    print("=" * 70)

    if force:
        clear_cache()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载 CERES 辐射数据
    rad_dict = load_radiation_data()
    lat      = rad_dict['adjclrswup']['lat']
    lon      = rad_dict['adjclrswup']['lon']
    dates    = rad_dict['adjclrswup']['dates']
    dmask    = filter_dates(dates, DATE_START, DATE_END)

    # 2. 计算 ADRE + 对齐两套 AOD
    results = calculate_adre(rad_dict, dmask)
    lat_c   = results['lat']
    lon_c   = results['lon']
    fdates  = results['dates']
    print(f"\n数据范围: {fdates[0]} ~ {fdates[-1]}  ({len(fdates)} 月)")

    # ★ v6：加载 country mask（整型 + 布尔）
    print("\n[加载 country mask]")
    cmask_int, country_mask_2d = load_country_mask_on_grid(lat_c, lon_c)

    # 3. TS+MK 统计
    sd = compute_all_statistics(results, fdates, country_mask_2d=country_mask_2d)

    # 变量标签字典
    var_label = {
        'adre_clr':      ('021', 'ADRE in the Clear-Sky',                     False, False),
        'adre_all':      ('022', 'ADRE in the All-Sky',                       False, False),
        'awe_clr':       ('023', 'AWE in the Clear-Sky',                      False, False),
        'awe_all':       ('024', 'AWE in the All-Sky',                        False, False),
        'ace_clr':       ('025', 'ACE Contribution in the Clear-Sky',         True,  False),
        'ace_all':       ('026', 'ACE Contribution in the All-Sky',           True,  False),
        'ace_clr_cond':  ('025c', 'ACE Conditional Intensity in the Clear-Sky', True, True),
        'ace_all_cond':  ('026c', 'ACE Conditional Intensity in the All-Sky',   True, True),
        'adjsfcalb':     ('027', 'ALB',                                        False, False),
        'aod_LGHAP':     ('028', 'AOD (LGHAP)',                                False, False),
        'aod_Merra2':    ('029', 'AOD (MERRA2)',                               False, False),
    }

    # 4. 年际趋势图
    g2 = os.path.join(OUTPUT_DIR, '02_yearly_trend')
    os.makedirs(g2, exist_ok=True)
    print("\n[图组2: 年际趋势 (TS+MK)]")
    for var, (prefix, label, is_ace, is_cond) in tqdm(var_label.items(),
                                                        desc='年际趋势'):
        if var not in sd['yearly_trend']:
            continue
        tr  = sd['yearly_trend'][var]
        sl  = tr['slope']
        vf  = sl[np.isfinite(sl)]
        if 'alb' in var:
            vmax = 0.01
        elif 'aod' in var.lower():
            vmax = 0.005
        else:
            vmax = max(0.5, float(np.nanpercentile(np.abs(vf), 95))) \
                   if len(vf) > 0 else 1.0
        plot_trend(
            sl, tr['pvalue'], tr['pvalue_fdr'], lon_c, lat_c,
            f'{label} Yearly Trend (TS+MK)',
            cmaps.cmp_b2r, -vmax, vmax, 12,
            os.path.join(g2, f'{prefix}_{var}_trend.png'),
            os.path.join(g2, f'{prefix}_{var}_trend.csv'),
            is_ace=is_ace, hr_ratio=tr['hamed_rao_ratio'],
            is_cond=is_cond,
            country_mask_2d=country_mask_2d)

    # 5. 季节趋势图
    g3 = os.path.join(OUTPUT_DIR, '03_seasonal_trend')
    os.makedirs(g3, exist_ok=True)
    print("\n[图组3: 季节趋势 (TS+MK)]")
    for season in tqdm(SEASONS.keys(), desc='季节'):
        for var, (prefix, label, is_ace, is_cond) in var_label.items():
            if var not in sd['seasonal_trend']:
                continue
            if season not in sd['seasonal_trend'][var]:
                continue
            tr  = sd['seasonal_trend'][var][season]
            sl  = tr['slope']; vf = sl[np.isfinite(sl)]
            if 'alb' in var:
                vmax = 0.01
            elif 'aod' in var.lower():
                vmax = 0.005
            else:
                vmax = max(0.5, float(np.nanpercentile(np.abs(vf), 95))) \
                       if len(vf) > 0 else 1.0
            plot_trend(
                sl, tr['pvalue'], tr['pvalue_fdr'], lon_c, lat_c,
                f'{label} {season} Trend (TS+MK)',
                cmaps.cmp_b2r, -vmax, vmax, 12,
                os.path.join(g3, f'{prefix}_{var}_{season}_trend.png'),
                os.path.join(g3, f'{prefix}_{var}_{season}_trend.csv'),
                is_ace=is_ace, hr_ratio=tr['hamed_rao_ratio'],
                is_cond=is_cond,
                country_mask_2d=country_mask_2d)

    # 6. 异常趋势图
    g5 = os.path.join(OUTPUT_DIR, '05_anomaly_trend')
    os.makedirs(g5, exist_ok=True)
    print("\n[图组5: 去季节异常趋势 (TS+MK)]")
    for var, (prefix, label, is_ace, is_cond) in tqdm(var_label.items(),
                                                        desc='异常趋势'):
        prefix_a = '0' + str(int(prefix.replace('c','')) + 30) + \
                   ('c' if is_cond else '')
        if var not in sd['anomaly_trend']:
            continue
        tr  = sd['anomaly_trend'][var]
        sl  = tr['slope']; vf = sl[np.isfinite(sl)]
        if 'alb' in var:
            vmax = 0.005
        elif 'aod' in var.lower():
            vmax = 0.003
        else:
            vmax = max(0.3, float(np.nanpercentile(np.abs(vf), 95))) \
                   if len(vf) > 0 else 0.5
        plot_trend(
            sl, tr['pvalue'], tr['pvalue_fdr'], lon_c, lat_c,
            f'{label} Anomaly Trend (TS+MK)',
            cmaps.cmp_b2r, -vmax, vmax, 12,
            os.path.join(g5, f'{prefix_a}_{var}_anomaly_trend.png'),
            os.path.join(g5, f'{prefix_a}_{var}_anomaly_trend.csv'),
            is_ace=is_ace, hr_ratio=tr['hamed_rao_ratio'],
            is_cond=is_cond,
            country_mask_2d=country_mask_2d)

    # ★ v6 新增：ALB 年均值趋势线图
    g_alb = os.path.join(OUTPUT_DIR, '02_yearly_trend')
    plot_albedo_trend_line(results, fdates, lat_c, lon_c, cmask_int, g_alb)

    # 7. 方法说明
    method_cn = """\
方法说明 — 022stepTsMK v6
===========================
1. 数据：CERES 辐射通量（2005.03–2022.02）+ LGHAP AOD + MERRA2 AOD
2. ADRE = pristine_SWup − clearsky_SWup (晴空)
         / allnoaero_SWup − allsky_SWup (全天空)
3. AWE = ADRE > 0（增暖效应）
   ACE contribution（主文）= min(ADRE, 0)，非冷却月置 0
   ACE conditional intensity（补充）= ADRE | ADRE<0，非冷却月置 NaN
4. 趋势方法：Theil-Sen 斜率 + Mann-Kendall 检验
   - 自相关 |r1| >= 0.428 → Hamed-Rao 修正 MK；FDR 校正多重检验
5. 显著性标记：
   - 实心菱形 ◆ = MK 显著 & FDR q < 0.05（每格独立打点）
   - 不再显示 raw-only 空心菱形
6. 灰色方块 = India/China 内数据不足（< 80% 有效月）格点
7. DJF(y) = Dec(y) + Jan(y+1) + Feb(y+1)
8. Colorbar shrink = 0.64
9. Country mask：India(=1) + China(=2)
10. 输出格式：PNG 300dpi + SVG 400dpi
11. ALB 趋势线图：China 红色方形实线 + TS 虚线拟合，
    India 蓝色圆形实线 + TS 虚线拟合，slope per decade
"""
    method_en = """\
Method Description — 022stepTsMK v6
======================================
1. Data: CERES radiation fluxes (2005.03–2022.02)
        + LGHAP AOD + MERRA2 AOD
2. ADRE = pristine_SWup − clearsky_SWup (clear-sky)
         / allnoaero_SWup − allsky_SWup (all-sky)
3. AWE = ADRE > 0 (warming)
   ACE contribution (main text) = min(ADRE, 0); non-cooling months → 0
   ACE conditional intensity (supplement) = ADRE | ADRE<0; non-cooling → NaN
4. Trend: Theil-Sen slope + Mann-Kendall test
   - |r1| >= 0.428 → Hamed-Rao modified MK; FDR correction
5. Significance markers:
   - Filled diamond ◆ = MK sig. & FDR q < 0.05 (every grid independently)
   - Raw-sig-only hollow diamond removed
6. Grey squares = India/China grids with < 80% valid months
7. DJF(y) = Dec(y) + Jan(y+1) + Feb(y+1)
8. Colorbar shrink = 0.64
9. Country mask: India(=1) + China(=2)
10. Output: PNG 300dpi + SVG 400dpi
11. ALB trend line plot: China red squares + TS dashed fit,
    India blue circles + TS dashed fit, slope per decade
"""
    for fname, content in [("method_cn.txt", method_cn),
                            ("method_en.txt", method_en)]:
        with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8") as f:
            f.write(content)

    print("\n" + "=" * 70)
    print("\u2713 完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main(force=('--force' in sys.argv or '-f' in sys.argv))
