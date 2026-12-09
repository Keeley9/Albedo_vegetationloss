
# -*- coding: utf-8 -*-
"""
022stepTsMK_clear_yearly.py
===========================
Fig.1 专用精简分支（自 022stepTsMK.py 整理，2026-12-06，W2）：

只做一件事——晴空（clear-sky）气象年尺度 Theil-Sen + Mann-Kendall 趋势，
输出两张三拼版 subplot(1,3)，PNG 300dpi + SVG 400dpi：
  图1：(a) ACE conditional intensity 趋势（负值 = 冷却增强，与回归链定义一致）
       (b) ALB (adjsfcalb) 趋势
       (c) AOD (LGHAP) 趋势
  组分图（方法完全相同，数据替换为 MERRA2）：
       (a) MERRA2 AOD  (b) MERRA2 AAOD  (c) MERRA2 SAOD 趋势
       输入为 W1 提取/派生的 MERRA2_AOD_total / MERRA2_AAOD_1deg /
       MERRA2_AOD_scattering npz，联合掩膜规则同主链（三者均 >=80% 有效月）。

相对 022stepTsMK.py 的精简：
  - 仅晴空链：不加载/不分析 all-sky（allnoaero、allsky）
  - 仅 conditional ACE：不算 contribution/AWE
  - 仅气象年趋势：不算季节趋势、去季节异常趋势、ALB 趋势线图
  - AOD 仅用 LGHAP（主分析）；MERRA2 交叉验证留在完整版

保留的 W2 修订（与完整版一致）：
  1. ACE = conditional intensity：np.where(ADRE<0, ADRE, NaN)，与 061/065 回归链一致
  2. Hamed-Rao 阈值动态化：|r1| >= 1.96/sqrt(n)，n 为各格点序列有效长度
  3. 联合有效性掩膜：格点须 ACE/ALB/AOD 三者在窗口内均 >=80% 有效月
  4. 正 ADRE 月份比例诊断（全部月份 + DJF），量化样本选择
  5. 输出/缓存全部在 /work/home/keyue/albedo/code1206/ 下，与旧版隔离

输入（只读，不重跑 011）：
  - CERES 月值：aaaa_code/01Output/011Month/{adjpristineswup,adjclrswup,adjsfcalb}_monthly.npz
  - LGHAP AOD：data/AODMerra2/LGHAP_AOD_total_1deg.npz
  - country mask：aaaa_code/03Output/country_mask.npz
  - shapefile：data/世界国家.shp

服务器运行：
    python 022stepTsMK_clear_yearly.py          # 正常（有缓存用缓存）
    python 022stepTsMK_clear_yearly.py --force  # 清缓存重算
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats
from tqdm import tqdm
import os, pickle, shutil, sys, warnings
warnings.filterwarnings('ignore')
import cmaps
import pymannkendall as mk


# ── colorbar 步长工具 ─────────────────────────────────────────────────────────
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
DATA_DIR          = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
OUTPUT_DIR        = "/work/home/keyue/albedo/code1206/02Output/022TsMKclearYearly"
CACHE_DIR         = "/work/home/keyue/albedo/code1206/02Output/022cacheClearYearly"
SHAPEFILE_PATH    = "/work/home/keyue/albedo/data/世界国家.shp"
COUNTRY_MASK_PATH = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"
AOD_LGHAP_PATH    = "/work/home/keyue/albedo/data/AODMerra2/LGHAP_AOD_total_1deg.npz"

# MERRA2 气溶胶组分三拼版输入（W1 提取/派生，格式 data/lat/lon/dates）
MERRA2_AOD_PATH  = "/work/home/keyue/albedo/data/AODMerra2/MERRA2_AOD_total.npz"
MERRA2_AAOD_PATH = "/work/home/keyue/albedo/data/AODMerra2/MERRA2_AAOD_1deg.npz"
MERRA2_SAOD_PATH = "/work/home/keyue/albedo/data/AODMerra2/MERRA2_AOD_scattering.npz"

MERRAFILL = 1.0e15

LON_MIN, LON_MAX     = 65, 135
LAT_MIN, LAT_MAX     = 5, 55
DATE_START, DATE_END = 200503, 202202

# Hamed-Rao 动态阈值：Bartlett 95% 界限 1.96/sqrt(n)，n=17 时约 0.475
def autocorr_threshold(n):
    n = max(int(n), 2)
    return 1.96 / np.sqrt(float(n))

GRID_VALID_MIN = 9
VALIDITY_FRAC  = 0.8
SIG_LEVEL      = 0.05

# 三拼版色标下限（若数据 p95 更大则自适应放大），对齐投稿拼版 022_trend_0613.png
FIG1_VMAX_ACE = 0.5      # W m-2 yr-1
FIG1_VMAX_ALB = 0.01     # yr-1
FIG1_VMAX_AOD = 0.015    # yr-1

# MERRA2 组分三拼版色标下限（AAOD 量级约为 AOD 的 6%，下限相应调小）
FIGC_VMAX_AOD  = 0.015   # yr-1
FIGC_VMAX_AAOD = 0.002   # yr-1
FIGC_VMAX_SAOD = 0.015   # yr-1

GRAY_INSUF = "#b0b0b0"

COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2

import matplotlib as mpl
mpl.rcParams['svg.fonttype'] = 'none'  # SVG 保留可编辑文本，font-family="Liberation Sans"
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans', 'DejaVu Sans']
plt.rcParams['font.size']   = 16

CACHE_TAG = "v1_clearyearly_jointmask_dynhr"


# ── 保存工具：PNG + SVG ──────────────────────────────────────────────────────
def savefig_both(fig, path_png, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig.savefig(path_png, dpi=dpi_png, bbox_inches='tight')
    path_svg = os.path.splitext(path_png)[0] + ".svg"
    fig.savefig(path_svg, dpi=dpi_svg, bbox_inches='tight', format='svg')
    plt.close(fig)
    print(f"  ✓ 保存: {os.path.basename(path_png)}  +  .svg")


# ── country mask ─────────────────────────────────────────────────────────────
def load_country_mask_on_grid(target_lat, target_lon):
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

    print(
        f"  [country mask] India={int(np.sum(mapped == COUNTRYIDINDIA))}  "
        f"China={int(np.sum(mapped == COUNTRYIDCHINA))}"
    )

    return mapped, india_china_bool


# ── AOD 清洗与对齐 ────────────────────────────────────────────────────────────
def clean_aod_3d(data):
    arr   = np.asarray(data, dtype=np.float32)
    arr[arr >= MERRAFILL * 0.9] = np.nan
    valid = np.isfinite(arr) & (arr >= 0.0)
    return np.where(valid, arr, np.nan).astype(np.float32)

def _fix_lghap_latflip(data, lat, lon):
    lat = np.asarray(lat, dtype=np.float64)
    if lat[0] > lat[-1]:
        lat  = lat[::-1].copy()
        data = data[:, ::-1, :].copy()
    return data, lat, np.asarray(lon, dtype=np.float64)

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
    return out.astype(np.float32)

def load_lghap_aod(path, targetlat, targetlon, target_dates):
    print(f"\n  [AOD 加载: LGHAP]  {path}")
    npz      = np.load(path, allow_pickle=True)
    raw_data = npz['data']
    raw_lat  = npz['lat'].astype(np.float64)
    raw_lon  = npz['lon'].astype(np.float64)
    raw_dates = np.array([str(d) for d in npz['dates']])
    raw_data = clean_aod_3d(raw_data)
    raw_data, raw_lat, raw_lon = _fix_lghap_latflip(raw_data, raw_lat, raw_lon)
    print(f"    原始维度: T={raw_data.shape[0]}, "
          f"lat=[{raw_lat[0]:.2f},{raw_lat[-1]:.2f}]({len(raw_lat)}), "
          f"lon=[{raw_lon[0]:.2f},{raw_lon[-1]:.2f}]({len(raw_lon)})")
    dates_int  = np.array([int(d) for d in raw_dates])
    time_mask  = (dates_int >= DATE_START) & (dates_int <= DATE_END)
    raw_data   = raw_data[time_mask]; raw_dates = raw_dates[time_mask]
    print(f"    时间过滤后: T={raw_data.shape[0]}  ({raw_dates[0]}–{raw_dates[-1]})")
    common_dates = np.intersect1d(raw_dates, target_dates)
    if len(common_dates) == 0:
        raise ValueError("LGHAP AOD 与目标数据无共同日期！")
    mask_aod  = np.isin(raw_dates, common_dates)
    raw_data  = raw_data[mask_aod]
    print(f"    时间交集: {len(common_dates)} 月  ({common_dates[0]}–{common_dates[-1]})")
    lat_mask = (raw_lat >= LAT_MIN - 2.0) & (raw_lat <= LAT_MAX + 2.0)
    lon_mask = (raw_lon >= LON_MIN - 2.0) & (raw_lon <= LON_MAX + 2.0)
    raw_data = raw_data[:, lat_mask, :][:, :, lon_mask]
    raw_lat  = raw_lat[lat_mask]; raw_lon = raw_lon[lon_mask]
    aligned  = align_3d_to_target_exact(raw_data, raw_lat, raw_lon, targetlat, targetlon)
    print(f"    对齐后维度: {aligned.shape}  "
          f"有效值: {np.sum(np.isfinite(aligned))/aligned.size*100:.1f}%")
    return aligned, common_dates


# ── MERRA2 组分变量加载（nearest 重网格回退，与完整版一致）────────────────────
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

def align_3d_flexible(data, srclat, srclon, targetlat, targetlon, exactatol=0.01):
    """先尝试精确匹配；失败则 nearest 重网格（MERRA2 与 CERES 网格有半格偏移）。"""
    try:
        out = align_3d_to_target_exact(data, srclat, srclon, targetlat, targetlon,
                                       atol=exactatol)
        return out, "exact"
    except Exception:
        lattol = get_auto_tol(srclat, targetlat)
        lontol = get_auto_tol(srclon, targetlon)
        ilat, maxlatdiff, _ = find_coord_index_nearest(srclat, targetlat, lattol)
        ilon, maxlondiff, _ = find_coord_index_nearest(srclon, targetlon, lontol)
        out = np.asarray(data, dtype=np.float32)[:, ilat, :][:, :, ilon]
        print(f"    nearest 重网格: maxLatDiff={maxlatdiff:.4f} maxLonDiff={maxlondiff:.4f}")
        return out.astype(np.float32), "nearestregrid"

def load_merra2_var(tag, path, targetlat, targetlon, target_dates):
    """加载 W1 提取的 MERRA2 变量 npz（data/lat/lon/dates），对齐到目标网格与日期。"""
    print(f"\n  [MERRA2 加载: {tag}]  {os.path.basename(path)}")
    npz = np.load(path, allow_pickle=True)
    raw_data  = clean_aod_3d(npz['data'])
    raw_lat   = npz['lat'].astype(np.float64)
    raw_lon   = npz['lon'].astype(np.float64)
    raw_dates = to_yyyymm_array(npz['dates'])

    dates_int = np.array([int(d) for d in raw_dates])
    time_mask = (dates_int >= DATE_START) & (dates_int <= DATE_END)
    raw_data  = raw_data[time_mask]; raw_dates = raw_dates[time_mask]

    common_dates = np.intersect1d(raw_dates, target_dates)
    if len(common_dates) == 0:
        raise ValueError(f"{tag} 与目标数据无共同日期！")
    mask_t   = np.isin(raw_dates, common_dates)
    raw_data = raw_data[mask_t]

    lat_mask = (raw_lat >= LAT_MIN - 2.0) & (raw_lat <= LAT_MAX + 2.0)
    lon_mask = (raw_lon >= LON_MIN - 2.0) & (raw_lon <= LON_MAX + 2.0)
    raw_data = raw_data[:, lat_mask, :][:, :, lon_mask]
    raw_lat  = raw_lat[lat_mask]; raw_lon = raw_lon[lon_mask]

    aligned, mode = align_3d_flexible(raw_data, raw_lat, raw_lon, targetlat, targetlon)
    print(f"    空间对齐: {mode}  维度: {aligned.shape}  "
          f"有效值: {np.sum(np.isfinite(aligned))/aligned.size*100:.1f}%  "
          f"均值: {np.nanmean(aligned):.5f}")
    return aligned


def load_merra2_composition(lat_c, lon_c, common_all):
    """
    加载 MERRA2 AOD/AAOD/SAOD 三变量并对齐到共同日期。
    联合掩膜：三者均 >=80% 有效月（MERRA2 近全覆盖，约束很松，逻辑与主链一致）。
    """
    cached = load_cache(f"merra2_comp_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[MERRA2 组分加载  {CACHE_TAG}]")
    aod  = load_merra2_var("AOD",  MERRA2_AOD_PATH,  lat_c, lon_c, common_all)
    aaod = load_merra2_var("AAOD", MERRA2_AAOD_PATH, lat_c, lon_c, common_all)
    saod = load_merra2_var("SAOD", MERRA2_SAOD_PATH, lat_c, lon_c, common_all)

    aod  = subset_by_dates_exact(aod,  common_all, common_all, "merra2_aod")
    aaod = subset_by_dates_exact(aaod, common_all, common_all, "merra2_aaod")
    saod = subset_by_dates_exact(saod, common_all, common_all, "merra2_saod")

    def _vf(x):
        return np.mean(np.isfinite(x), axis=0)

    jointmask = ((_vf(aod)  >= VALIDITY_FRAC)
                 & (_vf(aaod) >= VALIDITY_FRAC)
                 & (_vf(saod) >= VALIDITY_FRAC))

    r = {
        "aod_MERRA2":  aod.astype(np.float32),
        "aaod_MERRA2": aaod.astype(np.float32),
        "saod_MERRA2": saod.astype(np.float32),
        "jointmask_comp": jointmask.astype(np.int8),
    }
    print(f"  组分联合掩膜通过格点: {int(np.sum(jointmask))}/{jointmask.size}"
          f" ({np.mean(jointmask)*100:.1f}%)")
    save_cache(r, f"merra2_comp_{CACHE_TAG}")
    return r


# ── 缓存 ──────────────────────────────────────────────────────────────────────
def save_cache(data, name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, f"{name}.pkl"), 'wb') as f:
        pickle.dump(data, f)
    print(f"  ✓ 缓存保存: {name}")

def load_cache(name):
    p = os.path.join(CACHE_DIR, f"{name}.pkl")
    if os.path.exists(p):
        with open(p, 'rb') as f:
            print(f"  ✓ 使用缓存: {name}")
            return pickle.load(f)
    return None

def clear_cache():
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)


# ── 日期工具 ─────────────────────────────────────────────────────────────────
def to_yyyymm_array(dates):
    out = []
    for d in np.asarray(dates).ravel():
        if isinstance(d, bytes):
            s = d.decode()
        else:
            s = str(d)
        out.append(s[:6])
    return np.array(out, dtype="U6")

def get_metyear(d):
    """气象年：Year(y)=Mar(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)"""
    s = str(d)[:6]
    y = int(s[:4])
    m = int(s[4:6])
    return y - 1 if m in [1, 2] else y

def subset_by_dates_exact(data, dates, target_dates, label="data"):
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

def filter_dates(dates, start, end):
    dates_int = np.array([int(d) for d in dates])
    return (dates_int >= start) & (dates_int <= end)

def crop_region(data, lat, lon):
    lat_mask = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    lon_mask = (lon >= LON_MIN) & (lon <= LON_MAX)
    return (data[:, lat_mask, :][:, :, lon_mask],
            lat[lat_mask], lon[lon_mask])


# ── 辐射数据加载（仅晴空所需三变量）──────────────────────────────────────────
def load_npz_file(fp):
    f = np.load(fp)
    return {'data': f['data'], 'dates': f['dates'],
            'lat': f['lat'], 'lon': f['lon']}

def load_radiation_data():
    cached = load_cache('raw_radiation_clear')
    if cached:
        return cached
    files = {
        'adjclrswup':      os.path.join(DATA_DIR, 'adjclrswup_monthly.npz'),
        'adjpristineswup': os.path.join(DATA_DIR, 'adjpristineswup_monthly.npz'),
        'adjsfcalb':       os.path.join(DATA_DIR, 'adjsfcalb_monthly.npz'),
    }
    data_dict = {}
    for key, fp in tqdm(files.items(), desc='加载辐射数据'):
        data_dict[key] = load_npz_file(fp)
    save_cache(data_dict, 'raw_radiation_clear')
    return data_dict

def assert_ceres_inputs_consistent(rad_dict):
    required = ["adjclrswup", "adjpristineswup", "adjsfcalb"]
    ref = rad_dict["adjclrswup"]
    ref_dates = to_yyyymm_array(ref["dates"])
    ref_lat = np.asarray(ref["lat"], dtype=np.float64)
    ref_lon = np.asarray(ref["lon"], dtype=np.float64)
    for key in required:
        if key not in rad_dict:
            raise KeyError(f"rad_dict 缺少变量: {key}")
        cur = rad_dict[key]
        if not np.array_equal(to_yyyymm_array(cur["dates"]), ref_dates):
            raise ValueError(f"CERES 日期不一致: {key} vs adjclrswup")
        if not np.allclose(np.asarray(cur["lat"], dtype=np.float64), ref_lat, atol=1e-6):
            raise ValueError(f"CERES lat 不一致: {key} vs adjclrswup")
        if not np.allclose(np.asarray(cur["lon"], dtype=np.float64), ref_lon, atol=1e-6):
            raise ValueError(f"CERES lon 不一致: {key} vs adjclrswup")


# ── ADRE / ACE 计算（晴空链）+ 联合掩膜 ──────────────────────────────────────
def calculate_adre_clear(rad_dict, dates_mask):
    cached = load_cache(f"adre_clear_results_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[ADRE 计算（晴空链）与数据严格对齐  {CACHE_TAG}]")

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
        target_dates_rad, "adjpristineswup"))
    clrsky_full = clean_flux(subset_by_dates_exact(
        rad_dict["adjclrswup"]["data"],
        rad_dict["adjclrswup"]["dates"],
        target_dates_rad, "adjclrswup"))
    alb_full = clean_alb(subset_by_dates_exact(
        rad_dict["adjsfcalb"]["data"],
        rad_dict["adjsfcalb"]["dates"],
        target_dates_rad, "adjsfcalb"))

    pristine, lat_c, lon_c = crop_region(pristine_full, lat, lon)
    clrsky, _, _ = crop_region(clrsky_full, lat, lon)
    adjsfcalb, _, _ = crop_region(alb_full, lat, lon)

    print(
        f"  [目标网格] lat=[{lat_c[0]:.2f},{lat_c[-1]:.2f}]({len(lat_c)}), "
        f"lon=[{lon_c[0]:.2f},{lon_c[-1]:.2f}]({len(lon_c)})"
    )

    aod_lghap, aod_dates = load_lghap_aod(
        AOD_LGHAP_PATH, lat_c, lon_c, target_dates_rad)

    common_all = np.intersect1d(target_dates_rad, to_yyyymm_array(aod_dates))
    common_all = to_yyyymm_array(common_all)
    if len(common_all) == 0:
        raise ValueError("CERES 与 AOD 无共同日期")
    print(f"\n  [全局时间对齐] 共同日期: {len(common_all)} 月 "
          f"({common_all[0]}–{common_all[-1]})")

    pristine  = subset_by_dates_exact(pristine, target_dates_rad, common_all, "pristine_cropped")
    clrsky    = subset_by_dates_exact(clrsky, target_dates_rad, common_all, "clrsky_cropped")
    adjsfcalb = subset_by_dates_exact(adjsfcalb, target_dates_rad, common_all, "alb_cropped")
    aod_lghap = subset_by_dates_exact(aod_lghap, to_yyyymm_array(aod_dates), common_all, "aod_LGHAP")

    adre_clr = (pristine - clrsky).astype(np.float32)

    # ACE conditional intensity（主分析，与 061/065 回归链一致）：
    # 仅冷却月份（ADRE<0）取值，其余 NaN；NaN 保持 NaN
    ace_clr_cond = np.where(np.isfinite(adre_clr) & (adre_clr < 0),
                            adre_clr, np.nan).astype(np.float32)

    # ── 联合有效性掩膜（W2）：
    # 格点仅当 ACE(cond)/ALB/AOD 三者在窗口内均 >=80% 有效月才进入分析
    def _vf(x):
        return np.mean(np.isfinite(x), axis=0)

    jointmask = (( _vf(ace_clr_cond) >= VALIDITY_FRAC)
                 & (_vf(adjsfcalb)   >= VALIDITY_FRAC)
                 & (_vf(aod_lghap)   >= VALIDITY_FRAC))

    r = {
        "adre_clr": adre_clr,
        "ace_clr_cond": ace_clr_cond,
        "adjsfcalb": adjsfcalb.astype(np.float32),
        "aod_LGHAP": aod_lghap.astype(np.float32),
        "lat": lat_c,
        "lon": lon_c,
        "dates": common_all,
        "jointmask": jointmask.astype(np.int8),
    }

    print("\n  [自验证]")
    print(f"    ADRE clr 均值: {np.nanmean(adre_clr):.3f}")
    print(f"    ACE conditional clr 均值: {np.nanmean(ace_clr_cond):.3f}")
    print(f"    AOD (LGHAP) 均值: {np.nanmean(r['aod_LGHAP']):.4f}")
    print(f"    联合掩膜通过格点: {int(np.sum(jointmask))}/{jointmask.size}"
          f" ({np.mean(jointmask)*100:.1f}%)")

    save_cache(r, f"adre_clear_results_{CACHE_TAG}")
    return r


# ── 气象年聚合 ───────────────────────────────────────────────────────────────
def yearly_mean_grid(data, dates):
    """
    按气象年聚合：Year(y)=Mar(y)+...+Dec(y)+Jan(y+1)+Feb(y+1)
    年均值要求该格点该年 >= ceil(12*VALIDITY_FRAC) 个有效月。
    """
    dates = to_yyyymm_array(dates)
    metyears = np.array([get_metyear(d) for d in dates], dtype=np.int32)

    need_months = int(np.ceil(12 * VALIDITY_FRAC))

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


# ── FDR 校正 ──────────────────────────────────────────────────────────────────
def apply_fdr(pvalue_2d, test_mask=None):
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
    v = np.asarray(y, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 4:
        return 0.0
    mu = np.mean(v)
    num = np.sum((v[:-1] - mu) * (v[1:] - mu))
    den = np.sum((v - mu) ** 2)
    return float(num / den) if den != 0 else 0.0


def tsmk_single(y, x_year):
    """单格点 Theil-Sen + MK；HR 阈值随序列有效长度动态计算。"""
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
        use_hr = abs(r1) >= autocorr_threshold(len(yv))
        if use_hr:
            res = mk.hamed_rao_modification_test(yv)
        else:
            res = mk.original_test(yv)
        return sl, float(res.p), bool(use_hr)
    except Exception:
        return np.nan, np.nan, False


def tsmk_grid(data_yt, years, fdr_mask=None):
    data_yt = np.asarray(data_yt, dtype=np.float32)
    years = np.asarray(years, dtype=np.float64)
    if data_yt.shape[0] != len(years):
        raise ValueError("tsmk_grid: 时间维与 years 长度不一致")

    n_y, n_la, n_lo = data_yt.shape
    min_valid_years = max(GRID_VALID_MIN, int(np.ceil(n_y * VALIDITY_FRAC)))

    slope  = np.full((n_la, n_lo), np.nan, dtype=np.float32)
    pvalue = np.full((n_la, n_lo), np.nan, dtype=np.float32)

    valid_mask = np.sum(np.isfinite(data_yt), axis=0) >= min_valid_years
    print(f"    格点有效性: {int(np.sum(valid_mask))}/{n_la*n_lo}, "
          f"min_valid_years={min_valid_years}/{n_y}")

    hr_cnt = 0
    v_cnt = 0
    for i in tqdm(range(n_la), desc='    TS+MK', leave=False):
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


# ── 三变量趋势计算（联合掩膜后）──────────────────────────────────────────────
def compute_trends(results, country_mask_2d):
    cached = load_cache(f"trends_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[气象年趋势计算  {CACHE_TAG}]")

    incountry = np.asarray(country_mask_2d, dtype=bool)
    joint = np.asarray(results["jointmask"], dtype=bool) & incountry
    print(f"  联合掩膜×国境 格点数: {int(np.sum(joint))} / 国境内 {int(np.sum(incountry))}"
          f" (保留 {np.sum(joint)/max(np.sum(incountry),1)*100:.1f}%)")

    var_names = ["ace_clr_cond", "adjsfcalb", "aod_LGHAP"]
    out = {}

    for var in var_names:
        arr = np.asarray(results[var], dtype=np.float32).copy()
        arr[:, ~joint] = np.nan

        print(f"\n  变量: {var}")
        yd, years = yearly_mean_grid(arr, results["dates"])
        print(f"    气象年数: {len(years)}  ({years[0] if len(years) else '-'}–"
              f"{years[-1] if len(years) else '-'})")

        if len(years) >= GRID_VALID_MIN:
            sl, pv, pv_fdr, hr = tsmk_grid(yd, years, fdr_mask=country_mask_2d)
            out[var] = {
                "slope": sl, "pvalue": pv, "pvalue_fdr": pv_fdr,
                "years": years, "hamed_rao_ratio": hr,
                "yearly_mean": yd,
            }
            print(f"    Hamed-Rao 使用率: {hr*100:.1f}%")
        else:
            raise ValueError(f"{var} 气象年数不足: n={len(years)}")

    save_cache(out, f"trends_{CACHE_TAG}")
    return out


# ── MERRA2 组分趋势计算（与主链方法完全相同，仅数据替换）─────────────────────
def compute_merra2_trends(comp, dates, country_mask_2d):
    cached = load_cache(f"merra2_trends_{CACHE_TAG}")
    if cached:
        return cached

    print(f"\n[MERRA2 组分气象年趋势计算  {CACHE_TAG}]")

    incountry = np.asarray(country_mask_2d, dtype=bool)
    joint = np.asarray(comp["jointmask_comp"], dtype=bool) & incountry
    print(f"  组分联合掩膜×国境 格点数: {int(np.sum(joint))} / 国境内 {int(np.sum(incountry))}"
          f" (保留 {np.sum(joint)/max(np.sum(incountry),1)*100:.1f}%)")

    out = {}
    for var in ["aod_MERRA2", "aaod_MERRA2", "saod_MERRA2"]:
        arr = np.asarray(comp[var], dtype=np.float32).copy()
        arr[:, ~joint] = np.nan

        print(f"\n  变量: {var}")
        yd, years = yearly_mean_grid(arr, dates)
        if len(years) >= GRID_VALID_MIN:
            sl, pv, pv_fdr, hr = tsmk_grid(yd, years, fdr_mask=country_mask_2d)
            out[var] = {
                "slope": sl, "pvalue": pv, "pvalue_fdr": pv_fdr,
                "years": years, "hamed_rao_ratio": hr,
                "yearly_mean": yd,
            }
            print(f"    Hamed-Rao 使用率: {hr*100:.1f}%")
        else:
            raise ValueError(f"{var} 气象年数不足: n={len(years)}")

    save_cache(out, f"merra2_trends_{CACHE_TAG}")
    return out


def plot_merra2_composite(trends, lon, lat, country_mask_2d, out_png):
    """
    MERRA2 组分三拼版：(a) AOD (b) AAOD (c) SAOD 气象年趋势。
    排版与图1三拼版完全一致（数据替换为 MERRA2 组分）。
    """
    print("\n[MERRA2 组分三拼版: AOD/AAOD/SAOD 气象年趋势]")

    fig, axes = plt.subplots(
        1, 3, figsize=(21, 6.0),
        subplot_kw={'projection': ccrs.PlateCarree()})

    panels = [
        ('a', 'aod_MERRA2',  FIGC_VMAX_AOD,  'MERRA2 AOD Theil-Sen slope (yr$^{-1}$)'),
        ('b', 'aaod_MERRA2', FIGC_VMAX_AAOD, 'MERRA2 AAOD Theil-Sen slope (yr$^{-1}$)'),
        ('c', 'saod_MERRA2', FIGC_VMAX_SAOD, 'MERRA2 SAOD Theil-Sen slope (yr$^{-1}$)'),
    ]

    for ax, (letter, var, vfloor, cblabel) in zip(axes, panels):
        tr = trends[var]
        im, cb = _draw_trend_panel(
            ax, tr['slope'], tr['pvalue_fdr'], lon, lat,
            cmaps.cmp_b2r, vfloor, country_mask_2d)

        ax.text(-0.06, 1.04, letter, transform=ax.transAxes,
                fontsize=26, fontweight='bold', ha='left', va='bottom')

        txt = ax.text(0.02, 0.98, f"Hamed-Rao usage: {tr['hamed_rao_ratio']*100:.1f}%",
                      transform=ax.transAxes, fontsize=13, va='top', ha='left',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
        txt.set_zorder(10)

        cb.set_label(cblabel, fontsize=15)

    leg_handles = [
        Line2D([0], [0], marker='d', color='w', mfc='black', ms=8,
               label=f'MK sig. & FDR q<{SIG_LEVEL}'),
        Patch(facecolor=GRAY_INSUF, edgecolor='none',
              label='< 80% valid months'),
    ]
    legend = axes[0].legend(handles=leg_handles, loc='lower right', fontsize=13)
    legend.set_zorder(10)

    plt.tight_layout()
    savefig_both(fig, out_png)

    for letter, var, vfloor, cblabel in panels:
        tr = trends[var]
        base = out_png.replace('.png', f'_panel{letter}_{var}')
        pd.DataFrame(tr['slope'], index=lat, columns=lon).to_csv(base + '_slope.csv')
        pd.DataFrame(tr['pvalue_fdr'], index=lat, columns=lon).to_csv(base + '_pfdr.csv')
    print(f"  ✓ 面板数据 CSV 已导出")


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


def _draw_trend_panel(ax, slope, pvalue_fdr, lon, lat, cmap_obj, vmax_floor,
                      country_mask_2d):
    """在指定 ax 上绘制单个趋势面板，返回 (im, cb)。"""
    slope_plot = slope.copy().astype(np.float64)
    if country_mask_2d is not None:
        slope_plot[~country_mask_2d] = np.nan

    setup_map(ax)
    lo2, la2 = np.meshgrid(lon, lat)

    vf = slope_plot[np.isfinite(slope_plot)]
    vmax_data = float(np.nanpercentile(np.abs(vf), 95)) if len(vf) > 0 else vmax_floor
    raw_vmax = max(vmax_floor, vmax_data)
    ticks, step, adj_vmax = symmetric_ticks(raw_vmax, n_target=6)
    boundaries = ticks
    n_colors = len(boundaries) - 1

    if hasattr(cmap_obj, 'colors'):
        cf = list(cmap_obj.colors)
    else:
        cf = [cmap_obj(i) for i in np.linspace(0, 1, 256)]
    idx = np.linspace(0, len(cf) - 1, n_colors, dtype=int)
    cmap = mcolors.ListedColormap([cf[k] for k in idx])
    norm = mcolors.BoundaryNorm(boundaries, n_colors)

    im = ax.pcolormesh(lo2, la2, slope_plot,
                       transform=ccrs.PlateCarree(),
                       cmap=cmap, norm=norm, zorder=1)

    # 国境内数据不足格点：灰色方块
    if country_mask_2d is not None:
        insuf = country_mask_2d & np.isnan(slope)
        if np.any(insuf):
            ax.scatter(lo2[insuf], la2[insuf],
                       c=GRAY_INSUF, s=18, marker='s', edgecolors='none',
                       transform=ccrs.PlateCarree(), zorder=2, rasterized=True)

    # FDR 显著：实心黑菱形，逐格独立
    fdr_sig = (pvalue_fdr < SIG_LEVEL) & np.isfinite(slope)
    if country_mask_2d is not None:
        fdr_sig = fdr_sig & country_mask_2d
    if np.any(fdr_sig):
        ax.scatter(lo2[fdr_sig], la2[fdr_sig],
                   c='black', s=12, marker='d', edgecolors='none',
                   transform=ccrs.PlateCarree(), zorder=5, rasterized=True)

    cb = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.10,
                      shrink=0.9, extend='both', ticks=ticks)
    cb.ax.tick_params(labelsize=13)
    fmt = tick_formatter(step)
    labels = [fmt(t) for t in ticks]
    if len(labels) > 9:
        stride = int(np.ceil(len(labels) / 7.0))
        labels = [lab if (k % stride == 0) else '' for k, lab in enumerate(labels)]
    cb.ax.set_xticklabels(labels)
    return im, cb


def plot_fig1_composite(trends, lon, lat, country_mask_2d, out_png):
    """
    图1三拼版：(a) ACE conditional (b) ALB (c) AOD(LGHAP) 气象年趋势。
    排版对齐投稿拼版 022_trend_0613.png。
    """
    print("\n[图1三拼版: ACE(cond)/ALB/AOD 晴空气象年趋势]")

    fig, axes = plt.subplots(
        1, 3, figsize=(21, 6.0),
        subplot_kw={'projection': ccrs.PlateCarree()})

    panels = [
        ('a', 'ace_clr_cond', FIG1_VMAX_ACE, 'ace'),
        ('b', 'adjsfcalb',    FIG1_VMAX_ALB, 'alb'),
        ('c', 'aod_LGHAP',    FIG1_VMAX_AOD, 'aod'),
    ]

    for ax, (letter, var, vfloor, kind) in zip(axes, panels):
        tr = trends[var]
        im, cb = _draw_trend_panel(
            ax, tr['slope'], tr['pvalue_fdr'], lon, lat,
            cmaps.cmp_b2r, vfloor, country_mask_2d)

        # 面板字母：左上角外侧加粗
        ax.text(-0.06, 1.04, letter, transform=ax.transAxes,
                fontsize=26, fontweight='bold', ha='left', va='bottom')

        # Hamed-Rao usage：面板内左上白框
        txt = ax.text(0.02, 0.98, f"Hamed-Rao usage: {tr['hamed_rao_ratio']*100:.1f}%",
                      transform=ax.transAxes, fontsize=13, va='top', ha='left',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
        txt.set_zorder(10)

        if kind == 'ace':
            cb.set_label('ACE Theil-Sen slope (W m$^{-2}$ yr$^{-1}$)', fontsize=15)
            cb.ax.text(0.0, -2.2, '◀ Cooling Enhanced',
                       transform=cb.ax.transAxes, fontsize=13,
                       ha='left', va='top', color='blue', fontweight='bold')
            cb.ax.text(1.0, -2.2, 'Cooling Weakened ▶',
                       transform=cb.ax.transAxes, fontsize=13,
                       ha='right', va='top', color='red', fontweight='bold')
        elif kind == 'alb':
            cb.set_label('ALB Theil-Sen slope (yr$^{-1}$)', fontsize=15)
        else:
            cb.set_label('AOD Theil-Sen slope (yr$^{-1}$)', fontsize=15)

    # 图例仅 panel a 右下角
    leg_handles = [
        Line2D([0], [0], marker='d', color='w', mfc='black', ms=8,
               label=f'MK sig. & FDR q<{SIG_LEVEL}'),
        Patch(facecolor=GRAY_INSUF, edgecolor='none',
              label='< 80% valid months'),
    ]
    legend = axes[0].legend(handles=leg_handles, loc='lower right', fontsize=13)
    legend.set_zorder(10)

    plt.tight_layout()
    savefig_both(fig, out_png)

    # 同步导出三面板数据 CSV
    for letter, var, vfloor, kind in panels:
        tr = trends[var]
        base = out_png.replace('.png', f'_panel{letter}_{var}')
        pd.DataFrame(tr['slope'], index=lat, columns=lon).to_csv(base + '_slope.csv')
        pd.DataFrame(tr['pvalue_fdr'], index=lat, columns=lon).to_csv(base + '_pfdr.csv')
    print(f"  ✓ 面板数据 CSV 已导出")


# ============================================================
# 正 ADRE 月份比例诊断（晴空链，W2 样本选择证据）
# ============================================================
def save_positive_adre_diagnostics(results, cmask_int, output_dir):
    outdir = os.path.join(output_dir, 'positive_adre_diag')
    os.makedirs(outdir, exist_ok=True)

    dates = to_yyyymm_array(results["dates"])
    months = np.array([int(d[4:6]) for d in dates], dtype=np.int32)
    djfidx = np.isin(months, [12, 1, 2])

    arr = np.asarray(results["adre_clr"], dtype=np.float32)
    finite = np.isfinite(arr)
    positive = finite & (arr >= 0.0)

    nfin = np.sum(finite, axis=0)
    npos = np.sum(positive, axis=0)
    posfrac_all = np.where(nfin > 0, npos / np.maximum(nfin, 1), np.nan).astype(np.float32)

    arrd = arr[djfidx]
    finited = np.isfinite(arrd)
    positived = finited & (arrd >= 0.0)
    nfind = np.sum(finited, axis=0)
    nposd = np.sum(positived, axis=0)
    posfrac_djf = np.where(nfind > 0, nposd / np.maximum(nfind, 1), np.nan).astype(np.float32)

    lat = np.asarray(results['lat'], dtype=np.float64)
    lon = np.asarray(results['lon'], dtype=np.float64)
    incountry = np.isin(cmask_int, [COUNTRYIDINDIA, COUNTRYIDCHINA])

    np.savez_compressed(
        os.path.join(outdir, 'positive_adre_fraction_clrsky.npz'),
        lat=lat.astype(np.float32), lon=lon.astype(np.float32),
        countrymask=cmask_int.astype(np.int8),
        dates=dates,
        posfrac_clr_allmonths=posfrac_all,
        posfrac_clr_djf=posfrac_djf,
    )

    for field, ttl, tag in (
        (posfrac_all, 'Positive-ADRE month fraction, clear-sky, all months', 'allmonths'),
        (posfrac_djf, 'Positive-ADRE month fraction, clear-sky, DJF', 'djf'),
    ):
        f2 = np.asarray(field, dtype=np.float32).copy() * 100.0
        f2[~incountry] = np.nan
        lo2, la2 = np.meshgrid(lon, lat)
        figx, axx = plt.subplots(1, 1, figsize=(14, 9),
                                 subplot_kw={'projection': ccrs.PlateCarree()})
        setup_map(axx)
        imx = axx.pcolormesh(lo2, la2, f2, transform=ccrs.PlateCarree(),
                             cmap='YlOrRd', vmin=0.0, vmax=100.0, zorder=1)
        cbx = plt.colorbar(imx, ax=axx, orientation='horizontal', pad=0.10, shrink=0.64)
        cbx.set_label('Positive-ADRE month fraction (%)', fontsize=15)
        cbx.ax.tick_params(labelsize=14)
        axx.set_title(ttl, fontsize=18, fontweight='bold')
        plt.tight_layout()
        savefig_both(figx, os.path.join(outdir, f'posfrac_clr_{tag}.png'))

    rows = []
    for key, arr2 in (('allmonths', posfrac_all), ('djf', posfrac_djf)):
        for cname, cid in (("India", COUNTRYIDINDIA), ("China", COUNTRYIDCHINA)):
            sel = arr2[cmask_int == cid]
            sel = sel[np.isfinite(sel)]
            if len(sel) == 0:
                continue
            rows.append({
                'field': f'posfrac_clr_{key}', 'country': cname, 'ngrids': int(len(sel)),
                'mean_pct': float(np.mean(sel) * 100.0),
                'median_pct': float(np.median(sel) * 100.0),
                'p90_pct': float(np.quantile(sel, 0.9) * 100.0),
                'grids_over20pct_pct': float(np.mean(sel > 0.2) * 100.0),
                'grids_over50pct_pct': float(np.mean(sel > 0.5) * 100.0),
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, 'positive_adre_country_stats.csv'),
        index=False, float_format='%.2f')

    print('\n  正ADRE月份比例（晴空，分国家 mean%/p90%）:')
    for row in rows:
        print(f"    {row['field']:<26s} {row['country']:<6s} "
              f"mean={row['mean_pct']:.1f}%  p90={row['p90_pct']:.1f}%  "
              f">20%的格点占{row['grids_over20pct_pct']:.1f}%")
    print(f"  ✓ 输出目录: {outdir}")


# ── 主函数 ────────────────────────────────────────────────────────────────────
def main(force=False):
    print("=" * 70)
    print("022stepTsMK_clear_yearly  v1")
    print("  Fig.1 专用分支：晴空 conditional ACE / ALB / AOD(LGHAP)")
    print("  气象年 TS+MK | 动态HR阈值 | 联合掩膜 | subplot(1,3) PNG+SVG")
    print("=" * 70)

    if force:
        clear_cache()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载 CERES 晴空所需变量
    rad_dict = load_radiation_data()
    dates = rad_dict['adjclrswup']['dates']
    dmask = filter_dates(dates, DATE_START, DATE_END)

    # 2. ADRE + ACE(cond) + LGHAP 对齐 + 联合掩膜
    results = calculate_adre_clear(rad_dict, dmask)
    lat_c = results['lat']
    lon_c = results['lon']
    print(f"\n数据范围: {results['dates'][0]} ~ {results['dates'][-1]}"
          f"  ({len(results['dates'])} 月)")

    # 3. country mask
    print("\n[加载 country mask]")
    cmask_int, country_mask_2d = load_country_mask_on_grid(lat_c, lon_c)

    # 4. 气象年趋势（联合掩膜）
    trends = compute_trends(results, country_mask_2d)

    # 5. 图1三拼版 PNG+SVG
    plot_fig1_composite(
        trends, lon_c, lat_c, country_mask_2d,
        os.path.join(OUTPUT_DIR, 'Fig1_ACEcond_ALB_AOD_clearsky_yearly_trend.png'))

    # 5b. MERRA2 组分三拼版：AOD/AAOD/SAOD 气象年趋势（方法相同，数据替换）
    comp = load_merra2_composition(lat_c, lon_c, results['dates'])
    comp_trends = compute_merra2_trends(comp, results['dates'], country_mask_2d)
    plot_merra2_composite(
        comp_trends, lon_c, lat_c, country_mask_2d,
        os.path.join(OUTPUT_DIR, 'FigS_MERRA2_AOD_AAOD_SAOD_yearly_trend.png'))

    # 6. 正 ADRE 诊断（晴空）
    save_positive_adre_diagnostics(results, cmask_int, OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("✓ 完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main(force=('--force' in sys.argv or '-f' in sys.argv))
