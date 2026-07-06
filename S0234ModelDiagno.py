#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
045stepModelDiagnostics.py  v11

代码功能说明（中文）：
  本脚本执行面板回归前置诊断，用于补充材料：

  ① 去季节有效性 + 残差改进对比
     四个变量各出一张 ACF 对比图：
       ALB / AOD：raw + anomaly 两组（证明去季节效果）
       ACE clear-sky / ACE all-sky：raw + anomaly + OLS 残差三组
     残差来自各自的主模型：
       ACE_clear: ACE_clr′ ~ ALB′ + AOD′
       ACE_all:   ACE_all′ ~ ALB′ + AOD′

  ② 残差自相关空间分布（clear-sky 和 all-sky 平级输出）
     格点级 OLS 残差 lag-1 ACF（r₁）和 Durbin–Watson 地图

  ③ ADF 平稳性通过率（四个变量均需检验，排除伪回归）

  配色：
     ACF 图 India 浅蓝→中蓝→深蓝 / China 浅粉→中粉→深粉
     所有地图白色底图（含海洋）
     PNG 300dpi + SVG 400dpi
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf as sm_acf, adfuller
from multiprocessing import Pool
from tqdm import tqdm
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader

# ============================================================
# 路径
# ============================================================
RADDIR         = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
AODLGHAP       = "/work/home/keyue/albedo/data/AODMerra2/LGHAP_AOD_total_1deg.npz"
COUNTRYPATH    = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"
SHAPEFILE_PATH = "/work/home/keyue/albedo/data/世界国家.shp"
OUTPUTBASE     = "/work/home/keyue/albedo/aaaa_code/04Output/045ModelDiagnosticsACENan"

# ============================================================
# 配置
# ============================================================
LON_MIN, LON_MAX = 65.0, 135.0
LAT_MIN, LAT_MAX =  5.0,  55.0

DATESTART    = 200503
DATEEND      = 202202
VALIDFRAC    = 0.8
MERRAFILL    = 1.0e15

COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2

R1THRESHOLD  = 0.428
DW_THRESHOLD = 2.0 * (1.0 - R1THRESHOLD)
DW_UPPER     = 4.0 - DW_THRESHOLD
SIG_LEVEL    = 0.05
ADFMAXLAG    = 5

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.size"]   = 16

FONTTITLE     = 18
FONTLABEL     = 16
FONTTICK      = 14
FONTLEGEND    = 13
FONTNOTESMALL = 11

# ── ACF 柱状图配色 ──────────────────────────────────────────
INDIA_RAW   = "#aed6f1"
INDIA_ANOM  = "#2e86c1"
INDIA_RESID = "#1a5276"

CHINA_RAW   = "#fadbd8"
CHINA_ANOM  = "#e74c3c"
CHINA_RESID = "#922b21"

INDIACOLOR  = "#2874a6"
CHINACOLOR  = "#c0392b"
GRAY_INSUF  = "#b0b0b0"
REDBROWN_DW = "#8B2500"

ZO_OCEAN    = 0
ZO_LAND     = 1
ZO_BORDER   = 3
ZO_GRAY     = 5
ZO_FILL     = 6
ZO_MARK     = 8
ZO_TEXTBOX  = 10
ZO_LEGEND   = 11


def getnworkers():
    ncpu = os.cpu_count() or 4
    return max(1, min(24, ncpu - 1))

NWORKERS = getnworkers()


# ============================================================
# 通用工具
# ============================================================
def normalize_name(s):
    return str(s).replace("_","").replace(":","").replace(" ","").replace("\u3000","").lower()

def to_str_array(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v)
                     for v in np.asarray(values).ravel()])

def neededcount(n):
    return int(np.ceil(float(n) * VALIDFRAC))

def filter_dates_mask(dates):
    dates = to_str_array(dates)
    return np.array([DATESTART <= int(d) <= DATEEND for d in dates], dtype=bool)

def clean_nonneg(data):
    arr = np.asarray(data, dtype=np.float32)
    return np.where(np.isfinite(arr) & (arr >= 0), arr, np.nan).astype(np.float32)

def clean_aod(data):
    arr = np.asarray(data, dtype=np.float32)
    arr = np.where(arr >= MERRAFILL * 0.9, np.nan, arr)
    return np.where(np.isfinite(arr) & (arr >= 0), arr, np.nan).astype(np.float32)

def npz_get(obj, wantedname):
    mp  = {normalize_name(k): k for k in obj.files}
    key = normalize_name(wantedname)
    if key not in mp:
        raise KeyError(f"npz missing: {wantedname}; available={list(obj.files)}")
    return obj[mp[key]]

def get_months(dates):
    return np.array([int(d[4:6]) for d in to_str_array(dates)], dtype=np.int16)

def normalize_lon_360(lon):
    lon = np.asarray(lon, dtype=np.float64)
    return np.where(lon < 0, lon + 360.0, lon)


# ============================================================
# 坐标排序 + 研究区裁剪
# ============================================================
def sort_ascending(data, axis_vals, axis=1):
    axis_vals = np.asarray(axis_vals, dtype=np.float64)
    if axis_vals[0] > axis_vals[-1]:
        axis_vals = axis_vals[::-1]
        if data.ndim == 3:
            data = data[:, ::-1, :] if axis == 1 else data[:, :, ::-1]
        elif data.ndim == 2:
            data = data[::-1, :] if axis == 0 else data[:, ::-1]
    return data, axis_vals

def sort_lon_ascending(data, lon):
    lon = normalize_lon_360(lon)
    if not np.all(np.diff(lon) > 0):
        order = np.argsort(lon)
        lon   = lon[order]
        if data.ndim == 3:   data = data[:, :, order]
        elif data.ndim == 2: data = data[:, order]
    return data, lon

def crop_to_study_region(data, lat, lon):
    data, lat = sort_ascending(data, lat, axis=1)
    data, lon = sort_lon_ascending(data, lon)
    lat_mask  = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    lon_mask  = (lon >= LON_MIN) & (lon <= LON_MAX)
    if data.ndim == 3:
        data_crop = data[:, lat_mask, :][:, :, lon_mask]
    else:
        data_crop = data[lat_mask, :][:, lon_mask]
    return data_crop, lat[lat_mask], lon[lon_mask]

def nn_index(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return np.array([int(np.argmin(np.abs(source - v))) for v in target], dtype=np.int32)


# ============================================================
# 数据加载
# ============================================================
def load_and_crop(path, cleaner=clean_nonneg):
    obj       = np.load(path, allow_pickle=True)
    raw_data  = np.asarray(npz_get(obj, "data"), dtype=np.float32)
    raw_dates = to_str_array(npz_get(obj, "dates"))
    raw_lat   = np.asarray(npz_get(obj, "lat"),  dtype=np.float64)
    raw_lon   = np.asarray(npz_get(obj, "lon"),  dtype=np.float64)
    dm        = filter_dates_mask(raw_dates)
    data_crop, lat_c, lon_c = crop_to_study_region(
        cleaner(raw_data[dm]), raw_lat, raw_lon)
    return {"data": data_crop, "dates": raw_dates[dm],
            "lat": lat_c, "lon": lon_c}

def load_lghap_aod(target_lat, target_lon, target_dates):
    print("    Loading LGHAP AOD...")
    obj       = np.load(AODLGHAP, allow_pickle=True)
    raw_data  = clean_aod(np.asarray(npz_get(obj, "data"), dtype=np.float32))
    raw_lat   = np.asarray(npz_get(obj, "lat"),   dtype=np.float64)
    raw_lon   = np.asarray(npz_get(obj, "lon"),   dtype=np.float64)
    raw_dates = to_str_array(npz_get(obj, "dates"))
    dm        = filter_dates_mask(raw_dates)
    raw_data  = raw_data[dm]; raw_dates = raw_dates[dm]
    common = np.intersect1d(raw_dates, to_str_array(target_dates))
    if len(common) == 0:
        raise ValueError("LGHAP AOD: no date overlap")
    idx      = np.isin(raw_dates, common)
    raw_data = raw_data[idx]; raw_dates = raw_dates[idx]
    data_c, lat_c, lon_c = crop_to_study_region(raw_data, raw_lat, raw_lon)
    print(f"    LGHAP crop: lat=[{lat_c[0]:.2f},{lat_c[-1]:.2f}]({len(lat_c)})"
          f"  lon=[{lon_c[0]:.2f},{lon_c[-1]:.2f}]({len(lon_c)})")
    ilat = nn_index(lat_c, target_lat)
    ilon = nn_index(lon_c, target_lon)
    aligned = data_c[:, ilat, :][:, :, ilon]
    dmap    = {d: i for i, d in enumerate(raw_dates)}
    ord_idx = np.array([dmap[d] for d in common if d in dmap], dtype=np.int32)
    return aligned[ord_idx].astype(np.float32), common

def load_country_mask(target_lat, target_lon):
    obj  = np.load(COUNTRYPATH, allow_pickle=True)
    fmap = {normalize_name(k): k for k in obj.files}
    def _get(wantkeys):
        for w in wantkeys:
            if w in fmap: return obj[fmap[w]]
        raise KeyError(f"missing: {wantkeys}")
    raw_mask = np.asarray(_get(["countrymask","countrymap","mask"]), dtype=np.int8)
    raw_lat  = np.asarray(_get(["lat","latitude"]),  dtype=np.float64)
    raw_lon  = np.asarray(_get(["lon","longitude"]), dtype=np.float64)
    mc, latc, lonc = crop_to_study_region(raw_mask, raw_lat, raw_lon)
    ilat = nn_index(latc, target_lat)
    ilon = nn_index(lonc, target_lon)
    mapped = mc[ilat, :][:, ilon].astype(np.int8)
    print(f"  country mask: India={int(np.sum(mapped==COUNTRYIDINDIA))} "
          f"China={int(np.sum(mapped==COUNTRYIDCHINA))} grids")
    return mapped

def select_dates(data, src_dates, target_dates):
    src_dates = to_str_array(src_dates)
    dmap = {d: i for i, d in enumerate(src_dates)}
    idx  = np.array([dmap[d] for d in target_dates if d in dmap], dtype=np.int32)
    return data[idx]


# ============================================================
# 月气候态与月异常
# ============================================================
def compute_climatology(data, dates):
    months = get_months(dates)
    clim   = np.full((12, data.shape[1], data.shape[2]), np.nan, dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        if len(idx) == 0: continue
        stack = data[idx]
        valid = np.sum(np.isfinite(stack), axis=0) >= neededcount(len(idx))
        clim[m-1] = np.where(valid, np.nanmean(stack, axis=0), np.nan)
    return clim.astype(np.float32)

def compute_anomaly(data, dates, clim):
    months = get_months(dates)
    anom   = np.full_like(data, np.nan, dtype=np.float32)
    for t, m in enumerate(months):
        anom[t] = data[t] - clim[m-1]
    return anom.astype(np.float32)


# ============================================================
# 保存工具
# ============================================================
def savefig_both(fig, path_png, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig.savefig(path_png, dpi=dpi_png, bbox_inches="tight")
    path_svg = os.path.splitext(path_png)[0] + ".svg"
    fig.savefig(path_svg, dpi=dpi_svg, bbox_inches="tight", format="svg")
    plt.close(fig)
    print(f"  -> {os.path.basename(path_png)}  +  .svg")


# ============================================================
# 地图工具（白色底图含海洋）
# ============================================================
_GEOMCACHE = {}

def get_geoms():
    if SHAPEFILE_PATH not in _GEOMCACHE:
        try:
            _GEOMCACHE[SHAPEFILE_PATH] = list(Reader(SHAPEFILE_PATH).geometries())
        except Exception:
            _GEOMCACHE[SHAPEFILE_PATH] = []
    return _GEOMCACHE[SHAPEFILE_PATH]

def setup_map(ax, lat, lon):
    pad = 1
    ax.set_extent([LON_MIN - pad, LON_MAX + pad,
                   LAT_MIN - pad, LAT_MAX + pad],
                  crs=ccrs.PlateCarree())
    ax.set_facecolor("white")
    geoms = get_geoms()
    if geoms:
        ax.add_geometries(geoms, ccrs.PlateCarree(),
                          facecolor="white", edgecolor="#333",
                          linewidth=0.4, zorder=ZO_BORDER)
    else:
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, zorder=ZO_BORDER)
        ax.coastlines(linewidth=0.4, zorder=ZO_BORDER)
    xt = np.arange(70, 136, 10)
    yt = np.arange(10, 56, 10)
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                      linewidth=0.3, color="gray", alpha=0.5,
                      linestyle="--", zorder=ZO_BORDER - 1)
    gl.xlocator = mticker.FixedLocator(xt.tolist())
    gl.ylocator = mticker.FixedLocator(yt.tolist())
    for ln in xt:
        if LON_MIN <= ln <= LON_MAX:
            ax.text(ln, LAT_MIN - 1.5, f"{ln}\u00b0E",
                    transform=ccrs.PlateCarree(),
                    ha="center", va="top", fontsize=FONTTICK - 2, zorder=ZO_TEXTBOX)
    for la in yt:
        if LAT_MIN <= la <= LAT_MAX:
            ax.text(LON_MIN - 1.5, la, f"{la}\u00b0N",
                    transform=ccrs.PlateCarree(),
                    ha="right", va="center", fontsize=FONTTICK - 2, zorder=ZO_TEXTBOX)

def apply_country_mask(field2d, countrymask):
    out = np.asarray(field2d, dtype=np.float64).copy()
    out[~np.isin(countrymask, [COUNTRYIDINDIA, COUNTRYIDCHINA])] = np.nan
    return out.astype(np.float32)

def draw_gray_insuf(ax, lat, lon, countrymask, field_2d, s=22):
    if field_2d is None:
        return
    in_mask = np.isin(countrymask, [COUNTRYIDINDIA, COUNTRYIDCHINA])
    insuf   = in_mask & np.isnan(field_2d)
    if not np.any(insuf):
        return
    lo2, la2 = np.meshgrid(lon, lat)
    ax.scatter(lo2[insuf], la2[insuf],
               c=GRAY_INSUF, s=s, marker="s", edgecolors="none",
               transform=ccrs.PlateCarree(), zorder=ZO_GRAY, rasterized=True)

def cmap_set_bad_none(cmap_in):
    c = copy.copy(cmap_in)
    c.set_bad(color="none")
    return c


# ============================================================
# 区域加权均值
# ============================================================
def regional_mean_ts(data3d, countrymask, lat, cid):
    cmask = countrymask == cid
    w2d   = np.cos(np.deg2rad(lat))[:, np.newaxis] * np.ones((1, data3d.shape[2]))
    total = int(np.sum(cmask))
    out   = np.full(data3d.shape[0], np.nan, dtype=np.float64)
    ii, jj = np.where(cmask)
    wflat  = w2d[ii, jj]
    for t in range(data3d.shape[0]):
        vals  = data3d[t, ii, jj].astype(np.float64)
        valid = np.isfinite(vals)
        if valid.sum() >= neededcount(total):
            out[t] = np.sum(vals[valid]*wflat[valid]) / np.sum(wflat[valid])
    return out


# ============================================================
# ACF 计算
# ============================================================
def compute_acf_vals(series, nlags=24):
    valid = series[np.isfinite(series)]
    if len(valid) < nlags + 5:
        return np.full(nlags + 1, np.nan)
    try:
        return sm_acf(valid, nlags=nlags, alpha=0.05)[0].astype(np.float64)
    except Exception:
        return np.full(nlags + 1, np.nan)


# ============================================================
# OLS 残差：y ~ x1 + x2
# ============================================================
def compute_ols_residual_ts(y_anom3d, x1_anom3d, x2_anom3d,
                             countrymask, lat, cid):
    y_ts  = regional_mean_ts(y_anom3d,  countrymask, lat, cid)
    x1_ts = regional_mean_ts(x1_anom3d, countrymask, lat, cid)
    x2_ts = regional_mean_ts(x2_anom3d, countrymask, lat, cid)
    valid = np.isfinite(y_ts) & np.isfinite(x1_ts) & np.isfinite(x2_ts)
    if valid.sum() < 10:
        return np.full_like(y_ts, np.nan)
    yv = y_ts[valid]; x1v = x1_ts[valid]; x2v = x2_ts[valid]
    X  = np.column_stack([np.ones(valid.sum()), x1v, x2v])
    try:
        coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        resid_full    = np.full_like(y_ts, np.nan)
        resid_full[valid] = yv - X @ coef
        return resid_full
    except Exception:
        return np.full_like(y_ts, np.nan)


# ============================================================
# 变量显示名与文件名
# ============================================================
_VAR_DISPLAY = {
    "ALB":       "ALB",
    "ACE_clear": "ACE in the clear-sky",
    "ACE_all":   "ACE in the all-sky",
    "AOD":       "AOD",
}
_VAR_FILE = {
    "ALB":       "ACF_raw_anomaly_ALB_china_india.png",
    "ACE_clear": "ACF_raw_anomaly_residual_ACE_clear_china_india.png",
    "ACE_all":   "ACF_raw_anomaly_residual_ACE_all_china_india.png",
    "AOD":       "ACF_raw_anomaly_AOD_china_india.png",
}


# ============================================================
# ① ACF 对比图
#    ALB / AOD：2 组（raw + anomaly）—— 自变量只需证明去季节有效
#    ACE_clear / ACE_all：3 组（+ OLS 残差）—— 因变量需诊断残差
# ============================================================
def plot_acf_comparison(raw_dict, anom_dict, outdir,
                         nlags=24, varname="ALB",
                         resid_dict=None, reg_expr=None):
    """
    resid_dict: 若不为 None → 画三组；为 None → 只画两组。
    """
    os.makedirs(outdir, exist_ok=True)
    lags        = np.arange(nlags + 1)
    ci_val      = 1.96 / np.sqrt(204)
    var_display = _VAR_DISPLAY.get(varname, varname)
    out_fname   = _VAR_FILE.get(varname,
                                f"ACF_{varname}_china_india.png")
    has_resid   = resid_dict is not None

    country_order = [
        ("India", INDIA_RAW, INDIA_ANOM, INDIA_RESID),
        ("China", CHINA_RAW, CHINA_ANOM, CHINA_RESID),
    ]

    # ── 预计算 ACF → 公共 y-range ──────────────────────────
    all_acf_vals = []
    acf_cache = {}
    for cname, _, _, _ in country_order:
        r = compute_acf_vals(raw_dict[cname],   nlags=nlags)
        a = compute_acf_vals(anom_dict[cname],  nlags=nlags)
        e = compute_acf_vals(resid_dict[cname], nlags=nlags) if has_resid else None
        acf_cache[cname] = (r, a, e)
        for arr in ([r, a, e] if has_resid else [r, a]):
            if arr is not None:
                v = arr[np.isfinite(arr)]
                if len(v):
                    all_acf_vals.extend(v.tolist())
    if all_acf_vals:
        ylo = min(-0.5, np.floor(min(all_acf_vals) * 5) / 5 - 0.1)
        yhi = max( 1.1, np.ceil(max(all_acf_vals) * 5) / 5 + 0.1)
    else:
        ylo, yhi = -0.5, 1.1

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 9.6))
    fig.subplots_adjust(left=0.08, right=0.97,
                        bottom=0.13, top=0.78, wspace=0.15)

    csv_rows = []
    ngroups = 3 if has_resid else 2
    w = 0.25

    for ax, (cname, c_raw, c_anom, c_resid) in zip(axes, country_order):
        raw_acf, anom_acf, resid_acf = acf_cache[cname]

        if has_resid:
            ax.bar(lags - w,  raw_acf,   width=w, color=c_raw,
                   label="Raw monthly",            zorder=2)
            ax.bar(lags,      anom_acf,  width=w, color=c_anom,
                   label="Monthly anomaly",        zorder=2)
            ax.bar(lags + w,  resid_acf, width=w, color=c_resid,
                   label=f"OLS residual ({reg_expr})",
                   zorder=2)
        else:
            # 只有两组：居中排列
            ax.bar(lags - w/2, raw_acf,  width=w, color=c_raw,
                   label="Raw monthly",            zorder=2)
            ax.bar(lags + w/2, anom_acf, width=w, color=c_anom,
                   label="Monthly anomaly",        zorder=2)

        ax.axhline(0,        color="black", linewidth=0.9, zorder=4)
        ax.axhline( ci_val,  color="gray",  linewidth=1.0, linestyle="--",
                    label=f"95% CI (\u00b1{ci_val:.3f})", zorder=4)
        ax.axhline(-ci_val,  color="gray",  linewidth=1.0, linestyle="--", zorder=4)

        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("Autocorrelation", fontsize=FONTLABEL)

        for lag_k in [12, 24]:
            if lag_k <= nlags:
                ax.axvline(lag_k, color="darkred", linewidth=0.8,
                           linestyle=":", alpha=0.75, zorder=5)
                ax.text(lag_k + 0.35, yhi - 0.05, f"lag {lag_k}",
                        fontsize=FONTNOTESMALL, color="darkred",
                        va="top", zorder=6)

        # 统计框
        r1_raw  = raw_acf[1]  if len(raw_acf)  >= 2  and np.isfinite(raw_acf[1])  else np.nan
        r1_anom = anom_acf[1] if len(anom_acf)  >= 2  and np.isfinite(anom_acf[1]) else np.nan
        r12_raw = raw_acf[12] if len(raw_acf)  >= 13 and np.isfinite(raw_acf[12]) else np.nan
        r12_anom= anom_acf[12]if len(anom_acf)  >= 13 and np.isfinite(anom_acf[12])else np.nan

        stat_lines = [
            "lag-1  r\u2081:",
            f"  Raw:     {r1_raw:+.3f}",
            f"  Anomaly: {r1_anom:+.3f}",
        ]
        if has_resid and resid_acf is not None:
            r1_resid = resid_acf[1] if len(resid_acf) >= 2 and np.isfinite(resid_acf[1]) else np.nan
            stat_lines.append(f"  Residual:{r1_resid:+.3f}")
        stat_lines += [
            "lag-12 r\u2081\u2082:",
            f"  Raw:     {r12_raw:+.3f}",
            f"  Anomaly: {r12_anom:+.3f}",
        ]

        ax.text(0.97, 0.03, "\n".join(stat_lines),
                transform=ax.transAxes, fontsize=FONTNOTESMALL,
                ha="right", va="bottom", family="monospace",
                bbox=dict(boxstyle="round,pad=0.40", facecolor="white",
                          alpha=0.93, edgecolor="gray", linewidth=0.8),
                zorder=ZO_TEXTBOX)

        ax.set_xlim(-0.8, nlags + 0.8)
        ax.set_xlabel("Lag (months)", fontsize=FONTLABEL)
        ax.set_title(cname, fontsize=FONTTITLE, fontweight="bold", pad=8)
        ax.tick_params(labelsize=FONTTICK)
        ax.grid(True, axis="y", alpha=0.15, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        leg = ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02),
                        fontsize=FONTLEGEND - 1, framealpha=0.92,
                        edgecolor="gray", handlelength=1.2, handleheight=0.9)
        leg.set_zorder(ZO_LEGEND)

        for lag_i in range(nlags + 1):
            row = {"variable": varname, "country": cname, "lag": lag_i,
                   "raw_acf": float(raw_acf[lag_i]) if np.isfinite(raw_acf[lag_i]) else None,
                   "anom_acf": float(anom_acf[lag_i]) if np.isfinite(anom_acf[lag_i]) else None}
            if has_resid and resid_acf is not None:
                row["resid_acf"] = float(resid_acf[lag_i]) if np.isfinite(resid_acf[lag_i]) else None
            csv_rows.append(row)

    # 总标题
    title_main = f"ACF comparison \u2014 {var_display}"
    fig.text(0.5, 0.96, title_main,
             ha="center", va="top", fontsize=FONTTITLE, fontweight="bold")
    if has_resid:
        fig.text(0.5, 0.855,
                 f"Residual from {reg_expr} (dependent variable diagnostic)",
                 ha="center", va="top",
                 fontsize=FONTNOTESMALL + 1, style="italic", color="#444444")
    else:
        fig.text(0.5, 0.855,
                 "Independent variable: deseasonalization check only",
                 ha="center", va="top",
                 fontsize=FONTNOTESMALL + 1, style="italic", color="#444444")

    savefig_both(fig, os.path.join(outdir, out_fname))
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(outdir, out_fname.replace(".png", "_data.csv")), index=False)


def run_deseasonalization_check(alb_raw, ace_clr_raw, ace_all_raw, aod_raw,
                                 alb_anom, ace_clr_anom, ace_all_anom, aod_anom,
                                 countrymask, lat, outdir):
    print("\n[\u2460 Deseasonalization + residual ACF]")
    print("  ALB / AOD: raw + anomaly (independent variables)")
    print("  ACE_clear / ACE_all: + OLS residual (dependent variables)")

    # ── 残差只为因变量计算 ───────────────────────────────────
    resid_ace_clr = {}
    resid_ace_all = {}
    for cid, cname in [(COUNTRYIDCHINA, "China"), (COUNTRYIDINDIA, "India")]:
        resid_ace_clr[cname] = compute_ols_residual_ts(
            ace_clr_anom, alb_anom, aod_anom, countrymask, lat, cid)
        resid_ace_all[cname] = compute_ols_residual_ts(
            ace_all_anom, alb_anom, aod_anom, countrymask, lat, cid)

    # ALB — 自变量，只需 raw + anomaly
    raw_alb  = {cn: regional_mean_ts(alb_raw, countrymask, lat, cid)
                for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    anom_alb = {cn: regional_mean_ts(alb_anom, countrymask, lat, cid)
                for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    print("\n  [ALB] raw + anomaly only (independent variable)...")
    plot_acf_comparison(raw_alb, anom_alb, outdir, nlags=24, varname="ALB",
                         resid_dict=None, reg_expr=None)

    # ACE clear-sky — 因变量
    raw_ace_clr  = {cn: regional_mean_ts(ace_clr_raw, countrymask, lat, cid)
                    for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    anom_ace_clr = {cn: regional_mean_ts(ace_clr_anom, countrymask, lat, cid)
                    for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    print("\n  [ACE_clear] raw + anomaly + residual...")
    plot_acf_comparison(raw_ace_clr, anom_ace_clr, outdir, nlags=24,
                         varname="ACE_clear",
                         resid_dict=resid_ace_clr,
                         reg_expr="ACE\u2032 ~ ALB\u2032 + AOD\u2032")

    # ACE all-sky — 因变量
    raw_ace_all  = {cn: regional_mean_ts(ace_all_raw, countrymask, lat, cid)
                    for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    anom_ace_all = {cn: regional_mean_ts(ace_all_anom, countrymask, lat, cid)
                    for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    print("\n  [ACE_all] raw + anomaly + residual...")
    plot_acf_comparison(raw_ace_all, anom_ace_all, outdir, nlags=24,
                         varname="ACE_all",
                         resid_dict=resid_ace_all,
                         reg_expr="ACE\u2032 ~ ALB\u2032 + AOD\u2032")

    # AOD — 自变量，只需 raw + anomaly
    raw_aod  = {cn: regional_mean_ts(aod_raw, countrymask, lat, cid)
                for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    anom_aod = {cn: regional_mean_ts(aod_anom, countrymask, lat, cid)
                for cid, cn in [(COUNTRYIDCHINA,"China"),(COUNTRYIDINDIA,"India")]}
    print("\n  [AOD] raw + anomaly only (independent variable)...")
    plot_acf_comparison(raw_aod, anom_aod, outdir, nlags=24, varname="AOD",
                         resid_dict=None, reg_expr=None)


# ============================================================
# ② 格点级 OLS 残差 worker
# ============================================================
def regress_worker(args):
    i, j, ace_t, alb_t, aod_t = args
    valid = np.isfinite(ace_t) & np.isfinite(alb_t) & np.isfinite(aod_t)
    nv    = int(valid.sum())
    if nv < neededcount(len(ace_t)):
        return i, j, np.nan, np.nan
    yv = ace_t[valid]; x1v = alb_t[valid]; x2v = aod_t[valid]
    X  = np.column_stack([np.ones(nv), x1v, x2v])
    try:
        coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ coef
    except Exception:
        return i, j, np.nan, np.nan
    if len(resid) >= 4:
        mu  = resid.mean()
        num = float(np.sum((resid[:-1]-mu)*(resid[1:]-mu)))
        den = float(np.sum((resid-mu)**2))
        r1  = num / den if den > 0 else np.nan
    else:
        r1 = np.nan
    try:
        dw = float(durbin_watson(resid))
    except Exception:
        dw = np.nan
    return i, j, r1, dw


# ============================================================
# ② r₁ 地图
# ============================================================
def plot_r1_map(r1_map, lon, lat, countrymask, outpng, sky_label="in the clear-sky"):
    lo2, la2   = np.meshgrid(lon, lat)
    in_mask    = np.isin(countrymask, [COUNTRYIDCHINA, COUNTRYIDINDIA])
    valid_vals = r1_map[in_mask & np.isfinite(r1_map)]

    if valid_vals.size > 0:
        vref = float(np.nanpercentile(np.abs(valid_vals), 95))
        vmax = max(0.3, round(vref * 1.3, 1))
    else:
        vmax = 0.5
    nstep = 10
    step  = round(vmax / (nstep // 2), 3)
    if step <= 0:
        step = 0.1
    half = np.arange(step, vmax + step * 0.5, step)
    boundaries = np.round(np.concatenate([-half[::-1], [0], half]), 4)
    norm_ = mcolors.BoundaryNorm(boundaries, ncolors=256, clip=False)

    cmap_r1 = LinearSegmentedColormap.from_list(
        "r1_green", ["#d5f5e3", "#27ae60", "#196f3d", "#27ae60", "#d5f5e3"], N=256)
    cmap_r1 = cmap_set_bad_none(cmap_r1)
    cmap_r1.set_under("#d5f5e3")
    cmap_r1.set_over("#d5f5e3")

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 8.8),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    setup_map(ax, lat, lon)
    draw_gray_insuf(ax, lat, lon, countrymask, r1_map, s=22)

    field_plot = apply_country_mask(r1_map, countrymask)
    im = ax.pcolormesh(lo2, la2, field_plot,
                       transform=ccrs.PlateCarree(),
                       cmap=cmap_r1, norm=norm_,
                       shading="auto", zorder=ZO_FILL)

    exc_mask = (np.abs(r1_map) > R1THRESHOLD) & in_mask & np.isfinite(r1_map)
    if np.any(exc_mask):
        ax.scatter(lo2[exc_mask], la2[exc_mask], s=14, color="black",
                   marker="x", linewidths=0.7,
                   transform=ccrs.PlateCarree(), zorder=ZO_MARK)

    stat_lines = [f"|r\u2081| > {R1THRESHOLD}:"]
    for cid, cname in [(COUNTRYIDCHINA, "China"), (COUNTRYIDINDIA, "India")]:
        cmask_  = (countrymask == cid) & np.isfinite(r1_map)
        ntot    = int(np.sum(cmask_))
        nexc    = int(np.sum(cmask_ & (np.abs(r1_map) > R1THRESHOLD)))
        pct_    = float(nexc/ntot*100) if ntot > 0 else np.nan
        r1med   = float(np.nanmedian(r1_map[cmask_]))
        stat_lines.append(f"  {cname}: {nexc}/{ntot} ({pct_:.1f}%), med={r1med:+.3f}")

    ax.text(0.98, 0.02, "\n".join(stat_lines),
            transform=ax.transAxes, fontsize=FONTNOTESMALL,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      alpha=0.92, edgecolor="gray", linewidth=0.8),
            zorder=ZO_TEXTBOX)

    leg_els = [
        Line2D([], [], color="black", marker="x", linestyle="none",
               markersize=7, markeredgewidth=1.0,
               label=f"|r\u2081| > {R1THRESHOLD} (significant autocorrelation)"),
        Patch(facecolor=GRAY_INSUF, edgecolor="none",
              label="< 80% valid months"),
    ]
    ax.legend(handles=leg_els, loc="lower left", fontsize=FONTLEGEND - 1,
              framealpha=0.92, edgecolor="gray").set_zorder(ZO_LEGEND)

    cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.08, shrink=0.64, extend="both")
    cb.set_label("Lag-1 residual ACF (r\u2081)", fontsize=FONTLABEL)
    if len(boundaries) > 12:
        major_idx = np.arange(0, len(boundaries), 2)
    else:
        major_idx = np.arange(len(boundaries))
    major_vals = boundaries[major_idx]
    minor_vals = boundaries[~np.isin(np.arange(len(boundaries)), major_idx)]
    cb.set_ticks(major_vals)
    cb.set_ticklabels([f"{v:g}" for v in major_vals])
    if len(minor_vals) > 0:
        cb.ax.xaxis.set_minor_locator(mticker.FixedLocator(minor_vals))
    cb.ax.tick_params(labelsize=FONTTICK - 2, which="major")
    cb.ax.tick_params(which="minor", length=3)

    ax.set_title(f"Residual lag-1 ACF (r\u2081) {sky_label}",
                 fontsize=FONTTITLE, fontweight="bold", pad=10)
    fig.subplots_adjust(left=0.05, right=0.97, bottom=0.14, top=0.92)
    savefig_both(fig, outpng)

    csv_rows = []
    for i in range(len(lat)):
        for j in range(len(lon)):
            if in_mask[i, j]:
                cname = "China" if countrymask[i, j] == COUNTRYIDCHINA else "India"
                csv_rows.append({
                    "lat": float(lat[i]), "lon": float(lon[j]),
                    "country": cname,
                    "r1": float(r1_map[i, j]) if np.isfinite(r1_map[i, j]) else None,
                    "exceed_threshold": bool(exc_mask[i, j]) if np.isfinite(r1_map[i, j]) else None,
                })
    pd.DataFrame(csv_rows).to_csv(
        outpng.replace(".png", "_data.csv"), index=False)


# ============================================================
# ② DW 地图
# ============================================================
def plot_dw_map(dw_map, lon, lat, countrymask, outpng, sky_label="in the clear-sky"):
    lo2, la2 = np.meshgrid(lon, lat)
    dw_lo = DW_THRESHOLD; dw_hi = DW_UPPER
    in_mask = np.isin(countrymask, [COUNTRYIDCHINA, COUNTRYIDINDIA])

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 8.8),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    setup_map(ax, lat, lon)
    draw_gray_insuf(ax, lat, lon, countrymask, dw_map, s=22)

    nstep = 10
    step_ = round((dw_hi - dw_lo) / nstep, 2)
    if step_ <= 0:
        step_ = 0.1
    boundaries_dw = np.round(np.arange(dw_lo, dw_hi + step_ * 0.5, step_), 3)
    if 2.0 not in boundaries_dw:
        boundaries_dw = np.sort(np.append(boundaries_dw, 2.0))

    cmap_dw = LinearSegmentedColormap.from_list(
        "dw_green", ["#d5f5e3", "#27ae60", "#196f3d", "#27ae60", "#d5f5e3"], N=256)
    cmap_dw = cmap_set_bad_none(cmap_dw)
    cmap_dw.set_under(REDBROWN_DW)
    cmap_dw.set_over(REDBROWN_DW)

    norm_dw = mcolors.BoundaryNorm(boundaries_dw, ncolors=256, clip=False)

    field_plot = apply_country_mask(dw_map, countrymask)
    im = ax.pcolormesh(lo2, la2, field_plot,
                       transform=ccrs.PlateCarree(),
                       cmap=cmap_dw, norm=norm_dw,
                       shading="auto", zorder=ZO_FILL)

    cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.08, shrink=0.64, extend="both")
    cb.set_label("Durbin\u2013Watson statistic", fontsize=FONTLABEL)
    if len(boundaries_dw) > 12:
        major_idx = np.arange(0, len(boundaries_dw), 2)
    else:
        major_idx = np.arange(len(boundaries_dw))
    major_vals = boundaries_dw[major_idx]
    minor_vals = boundaries_dw[~np.isin(np.arange(len(boundaries_dw)), major_idx)]
    cb.set_ticks(major_vals)
    cb.set_ticklabels([f"{v:.2f}" for v in major_vals])
    if len(minor_vals) > 0:
        cb.ax.xaxis.set_minor_locator(mticker.FixedLocator(minor_vals))
    cb.ax.tick_params(labelsize=FONTTICK - 2, which="major")
    cb.ax.tick_params(which="minor", length=3)

    stat_lines = [f"DW thresholds: [{dw_lo:.3f}, {dw_hi:.3f}]"]
    for cid, cname in [(COUNTRYIDCHINA, "China"), (COUNTRYIDINDIA, "India")]:
        cmask_ = (countrymask == cid) & np.isfinite(dw_map)
        ntot   = int(np.sum(cmask_))
        nlow   = int(np.sum(dw_map[cmask_] < dw_lo))
        nhigh  = int(np.sum(dw_map[cmask_] > dw_hi))
        dwmed  = float(np.nanmedian(dw_map[cmask_]))
        stat_lines.append(
            f"  {cname}: <{dw_lo:.2f}: {nlow}  >{dw_hi:.2f}: {nhigh}  "
            f"med={dwmed:.2f}")
    ax.text(0.98, 0.02, "\n".join(stat_lines),
            transform=ax.transAxes, fontsize=FONTNOTESMALL,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      alpha=0.92, edgecolor="gray", linewidth=0.8),
            zorder=ZO_TEXTBOX)

    leg_els = [
        Patch(facecolor="#196f3d", edgecolor="none",
              label=f"Normal range ({dw_lo:.2f}\u2013{dw_hi:.2f})"),
        Patch(facecolor=REDBROWN_DW, edgecolor="none",
              label="Strong autocorrelation (outside range)"),
        Patch(facecolor=GRAY_INSUF, edgecolor="none",
              label="< 80% valid months"),
    ]
    ax.legend(handles=leg_els, loc="lower left", fontsize=FONTLEGEND - 1,
              framealpha=0.92, edgecolor="gray").set_zorder(ZO_LEGEND)

    ax.set_title(f"Durbin\u2013Watson statistic {sky_label}",
                 fontsize=FONTTITLE, fontweight="bold", pad=10)
    fig.subplots_adjust(left=0.05, right=0.97, bottom=0.14, top=0.92)
    savefig_both(fig, outpng)

    csv_rows = []
    for i in range(len(lat)):
        for j in range(len(lon)):
            if in_mask[i, j]:
                cname = "China" if countrymask[i, j] == COUNTRYIDCHINA else "India"
                csv_rows.append({
                    "lat": float(lat[i]), "lon": float(lon[j]),
                    "country": cname,
                    "DW": float(dw_map[i, j]) if np.isfinite(dw_map[i, j]) else None,
                })
    pd.DataFrame(csv_rows).to_csv(
        outpng.replace(".png", "_data.csv"), index=False)


# ============================================================
# ② 运行残差自相关
# ============================================================
def run_residual_autocorrelation_one(ace_anom, alb_anom, aod_anom,
                                      countrymask, lat, lon, outdir,
                                      sky_label="in the clear-sky"):
    os.makedirs(outdir, exist_ok=True)
    ntime, nlat, nlon = ace_anom.shape

    tasks = [(i, j,
              ace_anom[:, i, j].astype(np.float64),
              alb_anom[:, i, j].astype(np.float64),
              aod_anom[:, i, j].astype(np.float64))
             for i in range(nlat) for j in range(nlon)
             if np.isin(countrymask[i, j], [COUNTRYIDCHINA, COUNTRYIDINDIA])]

    print(f"  grids: {len(tasks)}")
    r1_map = np.full((nlat, nlon), np.nan, dtype=np.float32)
    dw_map = np.full((nlat, nlon), np.nan, dtype=np.float32)

    chunksize = max(1, len(tasks) // (NWORKERS * 4))
    with Pool(NWORKERS) as pool:
        for out in tqdm(pool.imap(regress_worker, tasks, chunksize=chunksize),
                        total=len(tasks), desc=f"  OLS {sky_label}"):
            i_, j_, r1, dw = out
            r1_map[i_, j_] = r1
            dw_map[i_, j_] = dw

    plot_r1_map(r1_map, lon, lat, countrymask,
                os.path.join(outdir, "residual_lag1_ACF_map.png"),
                sky_label=sky_label)
    plot_dw_map(dw_map, lon, lat, countrymask,
                os.path.join(outdir, "residual_DW_map.png"),
                sky_label=sky_label)

    rows = []
    for cid, cname in [(COUNTRYIDCHINA, "China"), (COUNTRYIDINDIA, "India")]:
        cmask_   = (countrymask == cid) & np.isfinite(r1_map)
        r1vals   = r1_map[cmask_]
        dwvals   = dw_map[(countrymask == cid) & np.isfinite(dw_map)]
        ntot     = int(np.sum(cmask_))
        nexc     = int(np.sum(cmask_ & (np.abs(r1_map) > R1THRESHOLD)))
        nlow_dw  = int(np.sum(dwvals < DW_THRESHOLD))
        nhigh_dw = int(np.sum(dwvals > DW_UPPER))
        rows.append({
            "sky":               sky_label,
            "country":           cname,
            "n_valid_grids":     ntot,
            "n_r1_exceed":       nexc,
            "pct_r1_exceed":     float(nexc/ntot*100) if ntot > 0 else np.nan,
            "r1_median":         float(np.nanmedian(r1vals)),
            "r1_mean":           float(np.nanmean(r1vals)),
            "DW_threshold_low":  DW_THRESHOLD,
            "DW_threshold_high": DW_UPPER,
            "n_DW_below_low":    nlow_dw,
            "n_DW_above_high":   nhigh_dw,
            "pct_DW_outlier":    float((nlow_dw+nhigh_dw)/len(dwvals)*100)
                                 if len(dwvals) > 0 else np.nan,
            "DW_median":         float(np.nanmedian(dwvals)),
        })
        print(f"  {cname}: r\u2081>{R1THRESHOLD} = {nexc}/{ntot} "
              f"({rows[-1]['pct_r1_exceed']:.1f}%)  "
              f"DW outlier = {nlow_dw+nhigh_dw} ({rows[-1]['pct_DW_outlier']:.1f}%)  "
              f"median DW={rows[-1]['DW_median']:.2f}")

    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "residual_autocorr_summary.csv"), index=False)
    return rows


def run_residual_autocorrelation(ace_clr_anom, ace_all_anom,
                                  alb_anom, aod_anom,
                                  countrymask, lat, lon, outdir_base):
    print("\n[\u2461 Residual autocorrelation (grid-level)]")
    all_rows = []

    dir_clr = os.path.join(outdir_base, "clearsky")
    print(f"\n  --- in the clear-sky ---")
    rows_clr = run_residual_autocorrelation_one(
        ace_clr_anom, alb_anom, aod_anom,
        countrymask, lat, lon, dir_clr, sky_label="in the clear-sky")
    all_rows.extend(rows_clr)

    dir_all = os.path.join(outdir_base, "allsky")
    print(f"\n  --- in the all-sky ---")
    rows_all = run_residual_autocorrelation_one(
        ace_all_anom, alb_anom, aod_anom,
        countrymask, lat, lon, dir_all, sky_label="in the all-sky")
    all_rows.extend(rows_all)

    return all_rows


# ============================================================
# ③ ADF 平稳性检验（四个变量均需——排除伪回归）
# ============================================================
def adf_worker(args):
    i, j, series = args
    valid = series[np.isfinite(series)]
    if len(valid) < 15:
        return i, j, np.nan, False
    try:
        _, pval, _, _, _, _ = adfuller(valid, maxlag=ADFMAXLAG,
                                        autolag="AIC", regression="c")
        return i, j, float(pval), bool(pval < SIG_LEVEL)
    except Exception:
        return i, j, np.nan, False


def run_adf_for_variable(data3d, varname, countrymask, lat, lon, outdir):
    tasks = [(i, j, data3d[:, i, j].astype(np.float64))
             for i in range(data3d.shape[1])
             for j in range(data3d.shape[2])
             if np.isin(countrymask[i, j], [COUNTRYIDCHINA, COUNTRYIDINDIA])]
    print(f"  ADF {varname}: {len(tasks)} grids")

    nlat, nlon = data3d.shape[1], data3d.shape[2]
    passed_map = np.full((nlat, nlon), np.nan, dtype=np.float32)

    chunksize = max(1, len(tasks) // (NWORKERS * 4))
    with Pool(NWORKERS) as pool:
        for out in tqdm(pool.imap(adf_worker, tasks, chunksize=chunksize),
                        total=len(tasks), desc=f"  ADF {varname}"):
            i_, j_, pval, passed = out
            if np.isfinite(pval):
                passed_map[i_, j_] = 1.0 if passed else 0.0

    lo2, la2 = np.meshgrid(lon, lat)
    in_mask  = np.isin(countrymask, [COUNTRYIDCHINA, COUNTRYIDINDIA])

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 8.8),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    setup_map(ax, lat, lon)

    field_plot = apply_country_mask(passed_map, countrymask)
    cmap_      = mcolors.ListedColormap(["#e74c3c", "#27ae60"])
    cmap_      = cmap_set_bad_none(cmap_)
    norm_      = mcolors.BoundaryNorm([0, 0.5, 1.0], 2)
    ax.pcolormesh(lo2, la2, field_plot,
                  transform=ccrs.PlateCarree(),
                  cmap=cmap_, norm=norm_, shading="auto", zorder=ZO_FILL)

    rows = []
    stat_lines = []
    for cid, cname in [(COUNTRYIDCHINA, "China"), (COUNTRYIDINDIA, "India")]:
        cmask_  = (countrymask == cid) & np.isfinite(passed_map)
        ntot    = int(np.sum(cmask_))
        npass   = int(np.sum(passed_map[cmask_] == 1.0)) if ntot > 0 else 0
        pct_    = float(npass/ntot*100) if ntot > 0 else np.nan
        n_insuf = int(np.sum((countrymask == cid) & np.isnan(passed_map)))
        stat_lines.append(f"{cname}: {npass}/{ntot} ({pct_:.1f}%)")
        rows.append({"variable": varname, "country": cname,
                     "n_valid": ntot, "n_stationary": npass,
                     "pct_stationary": pct_, "n_insuf": n_insuf})
        print(f"    {cname}: {npass}/{ntot} ({pct_:.1f}%) stationary  "
              f"insuf={n_insuf}")

    leg_els = [
        Patch(facecolor="#27ae60", edgecolor="none", label="Stationary (p < 0.05)"),
        Patch(facecolor="#e74c3c", edgecolor="none", label="Unit root"),
        Line2D([], [], color="none", label="\u2500" * 24),
        *[Line2D([], [], color="none", label=s) for s in stat_lines],
    ]
    leg = ax.legend(handles=leg_els, loc="lower right",
                    fontsize=FONTLEGEND - 1, framealpha=0.92, edgecolor="gray",
                    handlelength=1.2, handleheight=1.2,
                    borderpad=0.6, labelspacing=0.35)
    leg.set_zorder(ZO_LEGEND)

    var_short = _VAR_DISPLAY.get(varname, varname)
    ax.set_title(f"ADF stationarity \u2014 {var_short}",
                 fontsize=FONTTITLE, fontweight="bold", pad=10)
    fig.subplots_adjust(left=0.05, right=0.97, bottom=0.14, top=0.92)
    savefig_both(fig, os.path.join(outdir, f"ADF_passrate_map_{varname}.png"))

    csv_rows = []
    for i in range(len(lat)):
        for j in range(len(lon)):
            if in_mask[i, j]:
                cname = "China" if countrymask[i, j] == COUNTRYIDCHINA else "India"
                csv_rows.append({
                    "lat": float(lat[i]), "lon": float(lon[j]),
                    "country": cname,
                    "ADF_passed": float(passed_map[i, j])
                                 if np.isfinite(passed_map[i, j]) else None,
                })
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(outdir, f"ADF_passrate_map_{varname}_data.csv"), index=False)
    return rows


def run_stationarity_check(alb_anom, ace_clr_anom, ace_all_anom, aod_anom,
                            countrymask, lat, lon, outdir):
    print("\n[\u2462 ADF stationarity (all 4 variables — spurious regression check)]")
    os.makedirs(outdir, exist_ok=True)
    all_rows = []
    for data3d, varname in [
        (alb_anom,     "ALB"),
        (ace_clr_anom, "ACE_clear"),
        (ace_all_anom, "ACE_all"),
        (aod_anom,     "AOD"),
    ]:
        all_rows.extend(run_adf_for_variable(
            data3d, varname, countrymask, lat, lon, outdir))
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(outdir, "ADF_passrate_summary.csv"), index=False)
    return df


# ============================================================
# 汇总 + method.txt
# ============================================================
def save_summary_and_method(autocorr_rows, adf_df, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for row in autocorr_rows:
        rows.append({"diagnostic": "residual_r1",
                     "sky": row["sky"],
                     "country": row["country"],
                     "metric": f"pct_r1_exceed_{R1THRESHOLD}",
                     "value": row["pct_r1_exceed"], "unit": "%"})
        rows.append({"diagnostic": "residual_DW_outlier",
                     "sky": row["sky"],
                     "country": row["country"],
                     "metric": "pct_DW_outlier",
                     "value": row["pct_DW_outlier"], "unit": "%"})
    for _, row in adf_df.iterrows():
        rows.append({"diagnostic": "ADF_stationarity",
                     "sky": "both",
                     "country": row["country"],
                     "metric": f"pct_stationary_{row['variable']}",
                     "value": row["pct_stationary"], "unit": "%"})
    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "045_diagnostics_summary.csv"), index=False)

    zh = f"""方法说明（中文）— 045stepModelDiagnostics v11
{"="*60}

一、去季节有效性 + 残差改进对比（① ACF comparison）
{"─"*60}

1.1  设计逻辑
  主模型为 ACE′ ~ ALB′ + AOD′。OLS 假设约束的是残差 ε 的行为，
  不是自变量 X 的行为。因此：

  · ALB 和 AOD（自变量）：只需证明去季节有效 → raw + anomaly 两组
  · ACE_clear 和 ACE_all（因变量）：额外诊断残差 → raw + anomaly + OLS 残差三组

  这避免了对自变量强行回归取残差的不必要操作。

1.2  残差来源
  ACE_clear 面板：ε = ACE_clr′ − β̂₀ − β̂₁·ALB′ − β̂₂·AOD′
  ACE_all 面板：  ε = ACE_all′ − β̂₀ − β̂₁·ALB′ − β̂₂·AOD′
  China / India 分别拟合。

1.3  ACF 计算
  lag 0–24，95% CI：|ACF(k)| < 1.96/√N（N≈204）。

1.4  配色
  India 面板：浅蓝（raw）→ 中蓝（anomaly）→ 深蓝（residual）
  China 面板：浅粉（raw）→ 中粉（anomaly）→ 深粉（residual）
  ALB / AOD 面板只有前两组（浅色和中色），居中排列。

二、残差自相关空间分布（② Grid-level diagnostics）
{"─"*60}
  clear-sky: ACE_clr′ ~ 1 + ALB′ + AOD′
  all-sky:   ACE_all′ ~ 1 + ALB′ + AOD′
  格点级 OLS 后计算残差的 r₁ 和 DW。

  r₁ 地图：深绿中心 → 浅绿两端，× 标记 |r₁|>{R1THRESHOLD}
  DW 地图：深绿中心 → 浅绿两端，越界=红棕({REDBROWN_DW})
           colorbar extend='both'，箭头红棕色
  所有地图白色底图含海洋。

三、ADF 平稳性检验
{"─"*60}
  ★ 四个变量均需检验（含自变量 ALB 和 AOD）。
  原因：若自变量含单位根（非平稳），则即使残差无自相关，
  回归本身可能是伪回归（spurious regression），t 统计量和 R² 虚高。
  → 必须确认 y 和 X 均为平稳序列。

  ADF 检验：H₀ 含单位根，p < {SIG_LEVEL} → 拒绝 → 平稳（绿色）
  maxlag={ADFMAXLAG}，AIC，含常数项
  白色底图，不绘制灰色标记

四、诊断逻辑总结
{"─"*60}
  ┌─────────────────────────────────────────────────────┐
  │ 诊断项            │ ALB/AOD(X)  │ ACE(Y)           │
  ├─────────────────────────────────────────────────────┤
  │ ACF 去季节效果     │ ✅ 2组      │ ✅ 3组(含残差)   │
  │ OLS 残差 ACF       │ ❌          │ ✅               │
  │ 格点级 r₁/DW 地图  │ ❌          │ ✅               │
  │ ADF 平稳性         │ ✅          │ ✅               │
  └─────────────────────────────────────────────────────┘

五、输出格式
  PNG 300dpi + SVG 400dpi + _data.csv
"""

    en = f"""Methods (English) — 045stepModelDiagnostics v11
{"="*60}

1. Deseasonalization + residual ACF
{"─"*60}
  Main model: ACE' ~ ALB' + AOD'. OLS assumptions constrain
  the error term (epsilon), not the regressors (X).

  · ALB, AOD (independent): raw + anomaly only (2 groups)
  · ACE_clear, ACE_all (dependent): + OLS residual (3 groups)

  Residual:
    ACE_clear: e = ACE_clr' - b0 - b1*ALB' - b2*AOD'
    ACE_all:   e = ACE_all' - b0 - b1*ALB' - b2*AOD'

  95% CI: |ACF(k)| < 1.96/sqrt(N).
  Colors: India blue gradient, China pink gradient.

2. Residual autocorrelation (grid-level)
{"─"*60}
  r1 map: green (dark center -> light edges), x for |r1|>{R1THRESHOLD}
  DW map: green (dark center -> light edges), red-brown outside range
  White background including ocean.

3. ADF stationarity (all 4 variables)
{"─"*60}
  All variables (including ALB, AOD) must pass ADF to rule out
  spurious regression. Non-stationary regressors can inflate
  t-statistics and R² even with well-behaved residuals.

  p < {SIG_LEVEL} -> stationary. White background.

4. Diagnostic logic summary
{"─"*60}
  | Diagnostic        | ALB/AOD (X)  | ACE (Y)          |
  |-------------------|-------------|------------------|
  | ACF deseason      | 2 groups    | 3 groups (+resid)|
  | OLS residual ACF  | No          | Yes              |
  | Grid r1/DW maps   | No          | Yes              |
  | ADF stationarity  | Yes         | Yes              |

5. Output: PNG 300dpi + SVG 400dpi + _data.csv
"""

    for sub in ["", "01_deseasonalization_check",
                "02_residual_autocorrelation",
                "02_residual_autocorrelation/clearsky",
                "02_residual_autocorrelation/allsky",
                "03_stationarity"]:
        d = os.path.join(outdir, sub) if sub else outdir
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "method_zh.txt"), "w", encoding="utf-8") as f:
            f.write(zh)
        with open(os.path.join(d, "method_en.txt"), "w", encoding="utf-8") as f:
            f.write(en)
    print("  \u2713 method.txt saved")


# ============================================================
# main
# ============================================================
def main(force=False):
    print("=" * 80)
    print("045stepModelDiagnostics.py  v11")
    print(f"  \u2460 ACF: ALB/AOD 2-group; ACE_clear/ACE_all 3-group (+residual)")
    print(f"  \u2461 Residual r\u2081 + DW maps (clearsky/ + allsky/)")
    print(f"     DW range: [{DW_THRESHOLD:.3f}, {DW_UPPER:.3f}]  r\u2081={R1THRESHOLD}")
    print(f"  \u2462 ADF stationarity (all 4 variables)")
    print(f"  \u2605 PNG 300dpi + SVG 400dpi")
    print("=" * 80)
    os.makedirs(OUTPUTBASE, exist_ok=True)

    print("\n[Loading CERES data]")
    alb_d   = load_and_crop(os.path.join(RADDIR, "adjsfcalb_monthly.npz"))
    pris_d  = load_and_crop(os.path.join(RADDIR, "adjpristineswup_monthly.npz"))
    clr_d   = load_and_crop(os.path.join(RADDIR, "adjclrswup_monthly.npz"))
    allno_d = load_and_crop(os.path.join(RADDIR, "adjallnoaeroswup_monthly.npz"))
    allsk_d = load_and_crop(os.path.join(RADDIR, "adjallswup_monthly.npz"))

    lat = alb_d["lat"]; lon = alb_d["lon"]
    print(f"  region: lat=[{lat[0]:.2f},{lat[-1]:.2f}]({len(lat)})  "
          f"lon=[{lon[0]:.2f},{lon[-1]:.2f}]({len(lon)})")

    common = alb_d["dates"].copy()
    for d in [pris_d["dates"], clr_d["dates"], allno_d["dates"], allsk_d["dates"]]:
        common = np.intersect1d(common, to_str_array(d))
    print(f"  common dates: {len(common)} months ({common[0]} ~ {common[-1]})")

    alb_data   = select_dates(alb_d["data"],   alb_d["dates"],   common)
    pris_data  = select_dates(pris_d["data"],  pris_d["dates"],  common)
    clr_data   = select_dates(clr_d["data"],   clr_d["dates"],   common)
    allno_data = select_dates(allno_d["data"], allno_d["dates"], common)
    allsk_data = select_dates(allsk_d["data"], allsk_d["dates"], common)

    adre_clr = (pris_data - clr_data).astype(np.float32)
    adre_all = (allno_data - allsk_data).astype(np.float32)
    ace_clr  = np.where(adre_clr < 0, adre_clr, np.nan).astype(np.float32)
    ace_all  = np.where(adre_all < 0, adre_all, np.nan).astype(np.float32)

    print("\n[Loading LGHAP AOD]")
    aod_data, aod_dates = load_lghap_aod(lat, lon, common)

    final = np.intersect1d(common, aod_dates)
    print(f"\n[Aligned] {len(final)} months ({final[0]} ~ {final[-1]})")

    alb_data = select_dates(alb_data, common,    final)
    ace_clr  = select_dates(ace_clr,  common,    final)
    ace_all  = select_dates(ace_all,  common,    final)
    aod_data = select_dates(aod_data, aod_dates, final)

    print("\n[Country mask]")
    countrymask = load_country_mask(lat, lon)

    print("\n[Monthly climatology & anomaly]")
    alb_anom     = compute_anomaly(alb_data, final, compute_climatology(alb_data, final))
    ace_clr_anom = compute_anomaly(ace_clr,  final, compute_climatology(ace_clr,  final))
    ace_all_anom = compute_anomaly(ace_all,  final, compute_climatology(ace_all,  final))
    aod_anom     = compute_anomaly(aod_data, final, compute_climatology(aod_data, final))

    # ── ① ACF ────────────────────────────────────────────────
    dir1 = os.path.join(OUTPUTBASE, "01_deseasonalization_check")
    run_deseasonalization_check(
        alb_raw=alb_data, ace_clr_raw=ace_clr, ace_all_raw=ace_all,
        aod_raw=aod_data,
        alb_anom=alb_anom, ace_clr_anom=ace_clr_anom,
        ace_all_anom=ace_all_anom, aod_anom=aod_anom,
        countrymask=countrymask, lat=lat, outdir=dir1)

    # ── ② Grid-level diagnostics ────────────────────────────
    dir2 = os.path.join(OUTPUTBASE, "02_residual_autocorrelation")
    autocorr_rows = run_residual_autocorrelation(
        ace_clr_anom, ace_all_anom,
        alb_anom, aod_anom,
        countrymask, lat, lon, dir2)

    # ── ③ ADF ────────────────────────────────────────────────
    dir3 = os.path.join(OUTPUTBASE, "03_stationarity")
    adf_df = run_stationarity_check(
        alb_anom, ace_clr_anom, ace_all_anom, aod_anom,
        countrymask, lat, lon, dir3)

    # ── Summary ──────────────────────────────────────────────
    save_summary_and_method(autocorr_rows, adf_df, OUTPUTBASE)

    print("\n" + "=" * 80)
    print(f"\u2713 Done. Output: {OUTPUTBASE}")
    print("=" * 80)


if __name__ == "__main__":
    main(force=("--force" in sys.argv) or ("-f" in sys.argv))
