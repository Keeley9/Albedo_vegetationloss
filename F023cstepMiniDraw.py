#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
083cstepMiniDraw.py

功能：
  重绘 083_CERES_CMIP_compare_clearsky 与 figL4_ALB_trend_1985-2014。

核心要求：
  1. country mask 使用 CSV：03Output/country_mask.csv
  2. CERES+LGHAP a/d：
       final valid =
         ACE >=80% valid
       ∩ ALB >=80% valid
       ∩ AOD >=80% valid
       ∩ 065b PartialR2_ALBRelated_grid.csv 中 PartialR2_ALBRelated 非空
       ∩ beta_ALB 与 beta_AOD 均有限
       设置在代码开头：
         CERES_VALID_FRAC = 0.80
     PartialR2 CSV 格式：
       lat lon countryid PartialR2_ALBRelated FullModelR2 RestrictedR2_R1
     countryid=1 India, countryid=2 China
  3. CMIP6 b/e 输出两个版本：
       时间段为 1985-2014 和 2005-2014
       直接从 CNRM-ESM2-1 NetCDF 重算 per-grid panel beta
       同样执行 ACE/ALB/AOD 三者 >=50% valid
       设置在代码开头：
         CMIP_VALID_FRAC = 0.50
  4. c/f：
       bar 图恢复 4 柱原 panel 统计形式：
       在每个国家内部，把所有有效格点作为样本，做一次空间横截面回归：
         mean ACE_g = α + β_ALB · mean ALB_g + β_AOD · mean AOD_g + ε_g
       4 组为：
         CMIP6 CNRM-ESM2-1 (1985-2014)
         CMIP6 CNRM-ESM2-1 (2005-2014)
         CERES + LGHAP (2005-2022)
         CERES + Merra2 (2005-2022)
       统计排除未通过 source-specific valid threshold 的格点
  5. 全部字体 DejaVu Sans
  6. cbar 每个地图 panel 都 extend="both"，刻度文字隔一个显示
  7. a/b 右下角显示有效格点数和 Pos%；d/e 显示有效格点数和 Neg%
  8. f 的 y range 为 -30 到 0
  9. 输出 PNG + SVG + 画图 CSV + method.txt
"""

import os
import glob
import copy
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import netCDF4 as nc4
from scipy.stats import theilslopes, t as student_t

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 15

# ============================================================
# 用户可调设置
# ============================================================
CERES_VALID_FRAC = 0.80
CMIP_VALID_FRAC = 0.50

# ============================================================
# 路径
# ============================================================
OUT_DIR = "/work/home/keyue/albedo/aaaa_code/08Output/083CMIPRobustValidation"
MINI_DIR = os.path.join(OUT_DIR, "083cstepMiniDraw")
MINI_CSV = os.path.join(MINI_DIR, "csv")
os.makedirs(MINI_DIR, exist_ok=True)
os.makedirs(MINI_CSV, exist_ok=True)

MASK_CSV = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.csv"

SHAPEFILE = "/work/home/keyue/albedo/data/世界国家.shp"
SHAPEFILE2 = "/work/home/keyue/CAPE/data/世界国家.shp"

CERES_DIR = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
CERES_CLR_UP = os.path.join(CERES_DIR, "adjclrswup_monthly.npz")
CERES_PRST = os.path.join(CERES_DIR, "adjpristineswup_monthly.npz")
CERES_ALB = os.path.join(CERES_DIR, "adjsfcalb_monthly.npz")

AOD_DIR = "/work/home/keyue/albedo/data/AODMerra2"
LGHAP_AOD = os.path.join(AOD_DIR, "LGHAP_AOD_total_1deg.npz")

BETA_061_BASE = "/work/home/keyue/albedo/aaaa_code/06Output/061AODPanel"
PARTIAL_R2_LGHAP = (
    "/work/home/keyue/albedo/aaaa_code/06Output/065bDrawMini/"
    "LGHAP/clearsky/deseasonal_nofilter/csv/PartialR2_ALBRelated_grid.csv"
)

CMIP_HIST = "/work/home/keyue/albedo/data/CMIP/CNRMESM_historical/r1i1p1f2"
CMIP_VARS = {
    "rsuscs": "rsuscs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsdscs": "rsdscs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsutcsaf": "rsutcsaf_AERmon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsutcs": "rsutcs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "od550aer": "od550aer_AERmon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
}

BETA_PATHS = {}
for src in ["LGHAP", "Merra2"]:
    for sky in ["clearsky", "allsky"]:
        for bv in ["beta1", "beta2", "nobs"]:
            fn = {
                "beta1": "A1_beta1_monthly_beta.csv",
                "beta2": "A1_beta2_monthly_beta.csv",
                "nobs": "nobs.csv",
            }[bv]
            BETA_PATHS[(src, sky, bv)] = os.path.join(
                BETA_061_BASE, f"{src}/{sky}/deseasonal_nofilter/{fn}"
            )

# ============================================================
# 绘图配置
# ============================================================
LAT_MIN, LAT_MAX = 5.0, 55.0
LON_MIN, LON_MAX = 65.0, 135.0

CERES_PERIOD = (200501, 202212)
CMIP_30YR_PERIOD = (198501, 201412)
CMIP_10YR_PERIOD = (200501, 201412)

YRANGE_BALB = (0.0, 60.0)
YRANGE_BAOD = (-30.0, 0.0)

GRAY_INSUF = "#b0b0b0"
ALLOWED_STEPS = [
    0.001, 0.002, 0.005,
    0.01, 0.02, 0.05,
    0.1, 0.2, 0.5,
    1, 2, 5, 10, 20, 50,
]

SUMMARY_STYLES = [
    ("CMIP_1985_2014", "#ea4c89", "", "#a01060",
     "CMIP6 CNRM-ESM2-1 (1985\u20132014)"),
    ("CMIP_2005_2014", "#f7c8c9", "///", "#c0392b",
     "CMIP6 CNRM-ESM2-1 (2005\u20132014)"),
    ("CERES_LGHAP_full", "#bff199", "...", "#4a7c05",
     "CERES + LGHAP (2005\u20132022)"),
    ("CERES_Merra2_full", "#79ceb8", "|", "#1a7a62",
     "CERES + Merra2 (2005\u20132022)"),
]

ZO_BORDER = 3
ZO_GRAY = 5
ZO_FILL = 6
ZO_TEXT = 10

FONT_PANEL_LETTER = 24
FONT_TITLE = 18
FONT_CBAR_LABEL = 15
FONT_CBAR_TICK = 13
FONT_LATLON = 13
FONT_STAT = 12
FONT_BAR_YLABEL = 18
FONT_BAR_TICK = 16
FONT_BAR_TITLE = 18
FONT_BAR_VALUE = 14
FONT_LEGEND = 13

MIN_XSEC_GRID = 10

# ============================================================
# 基础工具
# ============================================================
def print_step(msg):
    print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)

def print_sub(msg):
    print(f"  {msg}", flush=True)

def savefig(fig, path, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi_png, bbox_inches="tight")
    svg = os.path.splitext(path)[0] + ".svg"
    fig.savefig(svg, dpi=dpi_svg, bbox_inches="tight", format="svg")
    plt.close(fig)
    print(f"  → {os.path.relpath(path, OUT_DIR)} + .svg", flush=True)

def frac_tag(frac):
    return f"{int(round(frac * 100)):02d}pct"

def get_metyear(yyyymm):
    year = int(str(yyyymm)[:4])
    month = int(str(yyyymm)[4:6])
    return year - 1 if month in [1, 2] else year

def normalize_lon(lon):
    lon = np.asarray(lon, dtype=np.float64).copy()
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lon = np.where(lon <= -180.0, lon + 360.0, lon)
    return lon

def get_shp():
    for path in [SHAPEFILE, SHAPEFILE2]:
        if os.path.exists(path):
            return path
    return None

_GEOMCACHE = {}
def get_geoms():
    shp = get_shp()
    if shp is None:
        return []
    if shp not in _GEOMCACHE:
        try:
            _GEOMCACHE[shp] = list(Reader(shp).geometries())
        except Exception:
            _GEOMCACHE[shp] = []
    return _GEOMCACHE[shp]

def choose_step(vref, n=6):
    return min(ALLOWED_STEPS, key=lambda x: abs(x - vref / max(n, 1)))

def sym_ticks(flat, n=6):
    values = np.asarray(flat, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.array([-1.0, 0.0, 1.0]), 1.0

    vref = float(np.nanpercentile(np.abs(values), 90))
    if vref == 0:
        vref = max(float(np.nanmax(np.abs(values))), 1e-9)

    step = choose_step(vref, n)
    nn = max(int(np.ceil(vref / step)), 1)
    ticks = np.round(np.arange(-nn * step, nn * step + step * 1e-6, step), 10)
    return np.unique(ticks), step

def fmt_ticks(ticks, step):
    if step < 0.01:
        return [f"{t:.3f}" for t in ticks]
    if step < 0.1:
        return [f"{t:.2f}" for t in ticks]
    if step < 1:
        return [f"{t:.1f}" for t in ticks]
    return [f"{int(round(t))}" for t in ticks]

def find_merra2_aod_path():
    # 精确候选，按优先级排列
    candidates = [
        os.path.join(AOD_DIR, "MERRA2_AOD_total.npz"),
        os.path.join(AOD_DIR, "Merra2_AOD_total.npz"),
        os.path.join(AOD_DIR, "MERRA2_AOD_total_1deg.npz"),
        os.path.join(AOD_DIR, "Merra2_AOD_total_1deg.npz"),
        os.path.join(AOD_DIR, "MERRA2_AOD_total_1deg_monthly.npz"),
        os.path.join(AOD_DIR, "Merra2_AOD_total_1deg_monthly.npz"),
        os.path.join(AOD_DIR, "MERRA2_AOD_1deg.npz"),
        os.path.join(AOD_DIR, "Merra2_AOD_1deg.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    # 回退到自动搜索，但排除已知分量文件
    EXCLUDE = ["_OC.", "_BC.", "_DU.", "_SS.", "_SU.",
               "_sulfate.", "_dust.", "_smoke.",
               "_oc.", "_bc.", "_du.", "_ss.", "_su."]
    found = []
    for path in glob.glob(os.path.join(AOD_DIR, "*.npz")):
        base = os.path.basename(path)
        base_lower = base.lower()
        if "merra" not in base_lower:
            continue
        if "lghap" in base_lower:
            continue
        if any(kw in base for kw in EXCLUDE):
            print_sub(f"跳过分量文件: {base}")
            continue
        found.append(path)

    if len(found) == 1:
        return found[0]

    if len(found) > 1:
        # 优先选名字含 total 的
        total_found = [p for p in found if "total" in os.path.basename(p).lower()]
        if total_found:
            return sorted(total_found)[0]
        return sorted(found)[0]

    raise FileNotFoundError(
        f"未找到 Merra2 total AOD npz。\n"
        f"AOD_DIR = {AOD_DIR}\n"
        f"预期文件: MERRA2_AOD_total.npz\n"
        f"目录内容: {glob.glob(os.path.join(AOD_DIR, '*.npz'))}"
    )

# ============================================================
# country mask
# ============================================================
def load_country_mask_csv():
    print_step("读取 CSV country mask")
    raw = pd.read_csv(MASK_CSV, index_col=0)

    lon = np.asarray(raw.columns.astype(float), dtype=np.float64)
    lat = np.asarray(raw.index.astype(float), dtype=np.float64)
    cmask = raw.values.astype(np.int8)

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        cmask = cmask[::-1, :]

    if not np.all(np.diff(lon) > 0):
        order = np.argsort(lon)
        lon = lon[order]
        cmask = cmask[:, order]

    print_sub(
        f"lat {lat.min():.1f}–{lat.max():.1f} ({len(lat)}), "
        f"lon {lon.min():.1f}–{lon.max():.1f} ({len(lon)})"
    )
    print_sub(f"India={int((cmask == 1).sum())}, China={int((cmask == 2).sum())}")
    return lat, lon, cmask

# ============================================================
# NPZ / CERES / AOD
# ============================================================
def load_npz_monthly(path):
    obj = np.load(path, allow_pickle=True)
    data = obj["data"].astype(np.float32)
    dates = obj["dates"].astype(str)
    lat = obj["lat"].astype(np.float64)
    lon = obj["lon"].astype(np.float64)

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[:, ::-1, :]

    lon = normalize_lon(lon)
    if not np.all(np.diff(lon) > 0):
        order = np.argsort(lon)
        lon = lon[order]
        data = data[:, :, order]

    return data, dates, lat, lon

def subset_region(data, lat, lon, pad=2.0):
    ilat = np.where((lat >= LAT_MIN - pad) & (lat <= LAT_MAX + pad))[0]
    ilon = np.where((lon >= LON_MIN - pad) & (lon <= LON_MAX + pad))[0]
    return data[:, ilat, :][:, :, ilon], lat[ilat], lon[ilon]

def align_to_target(data3d, src_lat, src_lon, tgt_lat, tgt_lon):
    ilat = np.array([int(np.argmin(np.abs(src_lat - value))) for value in tgt_lat])
    ilon = np.array([int(np.argmin(np.abs(src_lon - value))) for value in tgt_lon])
    return data3d[:, ilat, :][:, :, ilon]

def index_by_dates(dates_src, dates_target):
    lookup = {date: idx for idx, date in enumerate(dates_src)}
    return np.array([lookup[date] for date in dates_target], dtype=np.int32)

def build_joint_mask_frac(ace3d, alb3d, aod3d, cmask, label, valid_frac):
    ntime = ace3d.shape[0]
    need = int(np.ceil(ntime * valid_frac))

    v_ace = np.sum(np.isfinite(ace3d), axis=0) >= need
    v_alb = np.sum(np.isfinite(alb3d), axis=0) >= need
    v_aod = np.sum(np.isfinite(aod3d), axis=0) >= need

    joint = v_ace & v_alb & v_aod & ((cmask == 1) | (cmask == 2))

    print_sub(f"{label}: N={ntime}, need={need} months ({valid_frac:.0%})")
    for cid, cname in [(1, "India"), (2, "China")]:
        total = int((cmask == cid).sum())
        valid = int(((cmask == cid) & joint).sum())
        print_sub(f"  {cname}: {valid}/{total} ({100 * valid / max(total, 1):.1f}%)")
    return joint, ntime, need

def load_ceres_source_inputs(tgt_lat, tgt_lon, cmask, aod_path, source_label):
    cache = os.path.join(
        MINI_CSV,
        f"ceres_inputs_{source_label}_{CERES_PERIOD[0]}_{CERES_PERIOD[1]}_valid{frac_tag(CERES_VALID_FRAC)}.npz",
    )
    if os.path.exists(cache):
        print_step(f"读取缓存 CERES inputs: {source_label}")
        obj = np.load(cache, allow_pickle=True)
        return {key: obj[key] for key in obj.files}

    print_step(f"读取 CERES + {source_label} inputs")
    clr, d_clr, lat_c, lon_c = load_npz_monthly(CERES_CLR_UP)
    prst, d_prst, lat_p, lon_p = load_npz_monthly(CERES_PRST)
    alb, d_alb, lat_a, lon_a = load_npz_monthly(CERES_ALB)
    aod, d_aod, lat_o, lon_o = load_npz_monthly(aod_path)

    clr, lat_c, lon_c = subset_region(clr, lat_c, lon_c)
    prst, lat_p, lon_p = subset_region(prst, lat_p, lon_p)
    alb, lat_a, lon_a = subset_region(alb, lat_a, lon_a)
    aod, lat_o, lon_o = subset_region(aod, lat_o, lon_o)

    common = np.intersect1d(d_clr, d_prst)
    common = np.intersect1d(common, d_alb)
    common = np.intersect1d(common, d_aod)
    common = common[np.array([CERES_PERIOD[0] <= int(date) <= CERES_PERIOD[1] for date in common])]

    idx_clr = index_by_dates(d_clr, common)
    idx_prst = index_by_dates(d_prst, common)
    idx_alb = index_by_dates(d_alb, common)
    idx_aod = index_by_dates(d_aod, common)

    clr_t = align_to_target(clr[idx_clr], lat_c, lon_c, tgt_lat, tgt_lon)
    prst_t = align_to_target(prst[idx_prst], lat_p, lon_p, tgt_lat, tgt_lon)
    alb_t = align_to_target(alb[idx_alb], lat_a, lon_a, tgt_lat, tgt_lon)
    aod_t = align_to_target(aod[idx_aod], lat_o, lon_o, tgt_lat, tgt_lon)

    adre = prst_t - clr_t
    ace = np.where(adre < 0, adre, np.nan).astype(np.float32)
    alb_t = np.where(np.isfinite(alb_t) & (alb_t > 0) & (alb_t <= 1), alb_t, np.nan).astype(np.float32)
    aod_max = 10.0 if source_label == "Merra2" else 10.0
    aod_t = np.where(
        np.isfinite(aod_t) & (aod_t >= 0) & (aod_t <= aod_max),
        aod_t,
        np.nan
    ).astype(np.float32)

    joint, ntime, need = build_joint_mask_frac(
        ace, alb_t, aod_t, cmask,
        f"CERES+{source_label} 2005–2022",
        CERES_VALID_FRAC,
    )

    with np.errstate(all="ignore"):
        mean_ace = np.nanmean(ace, axis=0).astype(np.float32)
        mean_alb = np.nanmean(alb_t, axis=0).astype(np.float32)
        mean_aod = np.nanmean(aod_t, axis=0).astype(np.float32)

    np.savez_compressed(
        cache,
        ACE=ace,
        ALB=alb_t,
        AOD=aod_t,
        dates=common,
        joint=joint,
        mean_ACE=mean_ace,
        mean_ALB=mean_alb,
        mean_AOD=mean_aod,
        ntime=np.array([ntime]),
        need=np.array([need]),
    )

    return {
        "ACE": ace,
        "ALB": alb_t,
        "AOD": aod_t,
        "dates": common,
        "joint": joint,
        "mean_ACE": mean_ace,
        "mean_ALB": mean_alb,
        "mean_AOD": mean_aod,
        "ntime": np.array([ntime]),
        "need": np.array([need]),
    }

# ============================================================
# 065b PartialR2 mask
# ============================================================
def load_partial_r2_mask(path, lat, lon, cmask, label):
    if path is None or not os.path.exists(path):
        print_sub(f"{label}: PartialR2 CSV 不存在，跳过该附加掩膜")
        return np.ones((len(lat), len(lon)), dtype=bool)

    print_step(f"{label}: 读取 065b PartialR2 mask")
    print_sub(path)

    df = pd.read_csv(path, sep=None, engine="python")

    required = ["lat", "lon", "PartialR2_ALBRelated"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"{path} 缺少列 {col}")

    cid_col = "countryid" if "countryid" in df.columns else "country"
    if cid_col not in df.columns:
        raise KeyError(f"{path} 缺少 countryid/country 列")

    lat_vals = pd.to_numeric(df["lat"], errors="coerce")
    lon_vals = pd.to_numeric(df["lon"], errors="coerce")
    cid_vals = pd.to_numeric(df[cid_col], errors="coerce")
    pr2_vals = pd.to_numeric(df["PartialR2_ALBRelated"], errors="coerce")

    mask = np.zeros((len(lat), len(lon)), dtype=bool)

    for idx in range(len(df)):
        if not np.isfinite(pr2_vals.iloc[idx]):
            continue
        if not np.isfinite(lat_vals.iloc[idx]) or not np.isfinite(lon_vals.iloc[idx]):
            continue
        if not np.isfinite(cid_vals.iloc[idx]):
            continue

        cid = int(cid_vals.iloc[idx])
        if cid not in [1, 2]:
            continue

        i = int(np.argmin(np.abs(lat - float(lat_vals.iloc[idx]))))
        j = int(np.argmin(np.abs(lon - float(lon_vals.iloc[idx]))))

        if cmask[i, j] == cid:
            mask[i, j] = True

    for cid, cname in [(1, "India"), (2, "China")]:
        n = int(((cmask == cid) & mask).sum())
        print_sub(f"{cname}: PartialR2 non-empty n={n}")

    return mask

# ============================================================
# 061 beta CSV
# ============================================================
def load_beta_csv(src, sky, bv, lat, lon):
    path = BETA_PATHS.get((src, sky, bv))
    if path is None or not os.path.exists(path):
        print_sub(f"缺少 CSV: {src}/{sky}/{bv}")
        return None

    df = pd.read_csv(path)
    field = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)
    cols_lower = [col.lower() for col in df.columns]

    if "lat" in cols_lower and "lon" in cols_lower:
        lat_col = [col for col in df.columns if col.lower() == "lat"][0]
        lon_col = [col for col in df.columns if col.lower() == "lon"][0]
        excluded = {"lat", "lon", "country", "countryid", "dates", "date", "unnamed: 0"}
        value_cols = [col for col in df.columns if col.lower() not in excluded]

        if bv == "nobs":
            preferred = [col for col in value_cols if "nobs" in col.lower() or "obs" in col.lower()]
        elif bv == "beta1":
            preferred = [col for col in value_cols if "beta" in col.lower() or "alb" in col.lower()]
        elif bv == "beta2":
            preferred = [col for col in value_cols if "beta" in col.lower() or "aod" in col.lower()]
        else:
            preferred = []

        val_col = preferred[0] if preferred else value_cols[0]

        for _, row in df.iterrows():
            i = int(np.argmin(np.abs(lat - float(row[lat_col]))))
            j = int(np.argmin(np.abs(lon - float(row[lon_col]))))
            field[i, j] = float(row[val_col])
    else:
        arr = df.values.astype(np.float32)
        if arr.shape == field.shape:
            field = arr
        elif arr.T.shape == field.shape:
            field = arr.T
        else:
            arr2 = df.iloc[:, 1:].values.astype(np.float32)
            if arr2.shape == field.shape:
                field = arr2
            elif arr2.T.shape == field.shape:
                field = arr2.T
            else:
                raise ValueError(f"无法识别 CSV 形状: {path}, shape={arr.shape}")

    return field

# ============================================================
# CMIP NetCDF 读取 / 重映射
# ============================================================
def decode_cf_time(time_var):
    units = getattr(time_var, "units")
    calendar = getattr(time_var, "calendar", "standard")
    dates = nc4.num2date(
        time_var[:],
        units=units,
        calendar=calendar,
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=False,
    )
    return np.array([f"{date.year:04d}{date.month:02d}" for date in dates])

def load_cmip_var_raw(varname, p0, p1):
    fn = CMIP_VARS[varname].format(exp="historical")
    path = os.path.join(CMIP_HIST, fn)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with nc4.Dataset(path, "r") as ds:
        vname = varname if varname in ds.variables else None
        if vname is None:
            for key in ds.variables:
                if varname.lower() in key.lower():
                    vname = key
                    break
        if vname is None:
            raise KeyError(f"{varname} not found in {path}")

        var = ds.variables[vname]
        arr = var[:]
        if np.ma.isMaskedArray(arr):
            arr = arr.filled(np.nan)
        data = np.asarray(arr, dtype=np.float32)

        for attr in ["_FillValue", "missing_value"]:
            if hasattr(var, attr):
                fv = float(getattr(var, attr))
                data[np.abs(data - fv) < max(abs(fv) * 1e-6, 1e-12)] = np.nan

        lat_key = next(key for key in ds.variables if key.lower() in ["lat", "latitude"])
        lon_key = next(key for key in ds.variables if key.lower() in ["lon", "longitude"])
        slat = np.asarray(ds.variables[lat_key][:], dtype=np.float64)
        slon = np.asarray(ds.variables[lon_key][:], dtype=np.float64)
        dates = decode_cf_time(ds.variables["time"])

    if slat[0] > slat[-1]:
        slat = slat[::-1]
        data = data[:, ::-1, :]

    slon = normalize_lon(slon)
    if not np.all(np.diff(slon) > 0):
        order = np.argsort(slon)
        slon = slon[order]
        data = data[:, :, order]

    keep = np.array([p0 <= int(date) <= p1 for date in dates])
    return data[keep], dates[keep], slat, slon

def subset_dates(data, dates, common):
    lookup = {date: idx for idx, date in enumerate(dates)}
    idx = np.array([lookup[date] for date in common], dtype=np.int32)
    return data[idx]

def precompute_bins(src_lat, src_lon, tgt_lat, tgt_lon):
    lat_bins = []
    lon_bins = []

    for lat0 in tgt_lat:
        idx = np.where((src_lat >= lat0 - 0.5) & (src_lat < lat0 + 0.5))[0]
        if not len(idx):
            idx = np.array([int(np.argmin(np.abs(src_lat - lat0)))])
        lat_bins.append(idx)

    for lon0 in tgt_lon:
        idx = np.where((src_lon >= lon0 - 0.5) & (src_lon < lon0 + 0.5))[0]
        if not len(idx):
            idx = np.array([int(np.argmin(np.abs(src_lon - lon0)))])
        lon_bins.append(idx)

    return lat_bins, lon_bins

def remap_to_target(data, src_lat, src_lon, tgt_lat, tgt_lon):
    lat_bins, lon_bins = precompute_bins(src_lat, src_lon, tgt_lat, tgt_lon)
    cos = np.cos(np.deg2rad(src_lat)).astype(np.float64)
    out = np.full((data.shape[0], len(tgt_lat), len(tgt_lon)), np.nan, dtype=np.float32)

    for i, ii in enumerate(lat_bins):
        weights = cos[ii][None, :, None]
        for j, jj in enumerate(lon_bins):
            block = data[:, ii, :][:, :, jj].astype(np.float64)
            finite = np.isfinite(block)
            den = np.sum(np.where(finite, weights, 0.0), axis=(1, 2))
            num = np.sum(np.where(finite, block * weights, 0.0), axis=(1, 2))
            ok = den > 0
            out[ok, i, j] = (num[ok] / den[ok]).astype(np.float32)

    return out

def load_cmip_clear_inputs(tgt_lat, tgt_lon, p0, p1):
    cache = os.path.join(MINI_CSV, f"cmip_clear_inputs_{p0}_{p1}.npz")
    if os.path.exists(cache):
        print_step(f"读取缓存 CMIP inputs {p0}–{p1}")
        obj = np.load(cache, allow_pickle=True)
        return {key: obj[key] for key in obj.files}

    print_step(f"读取并重映射 CMIP6 CNRM-ESM2-1 {p0}–{p1}")

    raw = {}
    dates_map = {}
    src_lat = src_lon = None

    for var in ["rsutcsaf", "rsutcs", "rsuscs", "rsdscs", "od550aer"]:
        print_sub(f"load {var}")
        data, dates, slat, slon = load_cmip_var_raw(var, p0, p1)
        raw[var] = data
        dates_map[var] = dates
        src_lat, src_lon = slat, slon

    common = dates_map["rsutcsaf"]
    for var in ["rsutcs", "rsuscs", "rsdscs", "od550aer"]:
        common = np.intersect1d(common, dates_map[var])
    common = np.array(sorted(common))

    remapped = {}
    for var in raw:
        print_sub(f"remap {var}")
        dat = subset_dates(raw[var], dates_map[var], common)
        remapped[var] = remap_to_target(dat, src_lat, src_lon, tgt_lat, tgt_lon)

    adre = (remapped["rsutcsaf"] - remapped["rsutcs"]).astype(np.float32)
    adre = np.where(np.abs(adre) < 300, adre, np.nan).astype(np.float32)
    ace = np.where(adre < 0, adre, np.nan).astype(np.float32)

    with np.errstate(invalid="ignore", divide="ignore"):
        alb = np.where(remapped["rsdscs"] > 10, remapped["rsuscs"] / remapped["rsdscs"], np.nan)
    alb = np.where((alb >= 0) & (alb <= 1), alb, np.nan).astype(np.float32)

    aod = remapped["od550aer"]
    aod = np.where((aod >= 0) & (aod < 10), aod, np.nan).astype(np.float32)

    with np.errstate(all="ignore"):
        mean_ace = np.nanmean(ace, axis=0).astype(np.float32)
        mean_alb = np.nanmean(alb, axis=0).astype(np.float32)
        mean_aod = np.nanmean(aod, axis=0).astype(np.float32)

    np.savez_compressed(
        cache,
        ACE=ace,
        ALB=alb,
        AOD=aod,
        dates=common,
        mean_ACE=mean_ace,
        mean_ALB=mean_alb,
        mean_AOD=mean_aod,
    )

    return {
        "ACE": ace,
        "ALB": alb,
        "AOD": aod,
        "dates": common,
        "mean_ACE": mean_ace,
        "mean_ALB": mean_alb,
        "mean_AOD": mean_aod,
    }

# ============================================================
# 月异常 / per-grid panel 回归
# ============================================================
def deseason_anomaly(data3d, dates, valid_frac):
    arr = np.asarray(data3d, dtype=np.float32)
    months = np.array([int(str(date)[4:6]) for date in dates], dtype=np.int8)
    clim = np.full((12, *arr.shape[1:]), np.nan, dtype=np.float32)

    for month in range(1, 13):
        idx = np.where(months == month)[0]
        if not len(idx):
            continue
        stack = arr[idx]
        need = int(np.ceil(len(idx) * valid_frac))
        ok = np.sum(np.isfinite(stack), axis=0) >= need
        with np.errstate(all="ignore"):
            tmp = np.nanmean(stack, axis=0)
        clim[month - 1, ok] = tmp[ok]

    anom = np.full_like(arr, np.nan, dtype=np.float32)
    for month in range(1, 13):
        idx = np.where(months == month)[0]
        if len(idx):
            anom[idx] = arr[idx] - clim[month - 1]

    return anom

def regress_grid(y, x, z, metyears, min_obs):
    finite = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    if finite.sum() < min_obs:
        return np.nan, np.nan, np.nan, np.nan, int(finite.sum())

    yy = y[finite].astype(np.float64)
    xx = x[finite].astype(np.float64)
    zz = z[finite].astype(np.float64)
    my = metyears[finite]

    years = np.array(sorted(np.unique(my)), dtype=np.int32)
    if len(years) > 1:
        year_dummy = np.column_stack([(my == year).astype(np.float64) for year in years[1:]])
        X = np.column_stack([np.ones(len(yy)), xx, zz, year_dummy])
    else:
        X = np.column_stack([np.ones(len(yy)), xx, zz])

    if np.linalg.matrix_rank(X) < X.shape[1]:
        return np.nan, np.nan, np.nan, np.nan, int(finite.sum())

    try:
        coef, _, _, _ = np.linalg.lstsq(X, yy, rcond=None)
        yhat = X @ coef
        resid = yy - yhat
        xtxi = np.linalg.inv(X.T @ X)
        vcov = xtxi @ (X.T @ (resid[:, None] ** 2 * X)) @ xtxi
        se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
        df = len(yy) - X.shape[1]
        pval = 2 * (1 - student_t.cdf(np.abs(coef / np.where(se > 0, se, np.nan)), df=df))
        return float(coef[1]), float(coef[2]), float(pval[1]), float(pval[2]), int(finite.sum())
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, int(finite.sum())

def run_cmip_beta(lat, lon, cmask, p0, p1, tag):
    cache = os.path.join(
        MINI_CSV,
        f"cmip_beta_{tag}_clearsky_cmipvalid{frac_tag(CMIP_VALID_FRAC)}.npz",
    )
    if os.path.exists(cache):
        print_step(f"读取缓存 CMIP beta: {tag}, valid={CMIP_VALID_FRAC:.0%}")
        obj = np.load(cache, allow_pickle=True)
        return {key: obj[key] for key in obj.files}

    cmip = load_cmip_clear_inputs(lat, lon, p0, p1)
    joint, ntime, need = build_joint_mask_frac(
        cmip["ACE"], cmip["ALB"], cmip["AOD"], cmask,
        f"CMIP6 {tag}",
        CMIP_VALID_FRAC,
    )

    ace_anom = deseason_anomaly(cmip["ACE"], cmip["dates"], CMIP_VALID_FRAC)
    alb_anom = deseason_anomaly(cmip["ALB"], cmip["dates"], CMIP_VALID_FRAC)
    aod_anom = deseason_anomaly(cmip["AOD"], cmip["dates"], CMIP_VALID_FRAC)
    metyears = np.array([get_metyear(date) for date in cmip["dates"]], dtype=np.int32)

    beta_alb = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)
    beta_aod = np.full_like(beta_alb, np.nan)
    p_alb = np.full_like(beta_alb, np.nan)
    p_aod = np.full_like(beta_alb, np.nan)
    nobs = np.full_like(beta_alb, np.nan)

    print_step(f"重算 CMIP per-grid panel regression: {tag}")
    for i in range(len(lat)):
        for j in range(len(lon)):
            if not joint[i, j]:
                continue
            b1, b2, p1v, p2v, n = regress_grid(
                ace_anom[:, i, j],
                alb_anom[:, i, j],
                aod_anom[:, i, j],
                metyears,
                need,
            )
            beta_alb[i, j] = b1
            beta_aod[i, j] = b2
            p_alb[i, j] = p1v
            p_aod[i, j] = p2v
            nobs[i, j] = n

    valid = joint & np.isfinite(beta_alb) & np.isfinite(beta_aod)

    np.savez_compressed(
        cache,
        beta_alb=beta_alb,
        beta_aod=beta_aod,
        p_alb=p_alb,
        p_aod=p_aod,
        nobs=nobs,
        joint=joint,
        valid=valid,
        dates=cmip["dates"],
        mean_ACE=cmip["mean_ACE"],
        mean_ALB=cmip["mean_ALB"],
        mean_AOD=cmip["mean_AOD"],
        ntime=np.array([ntime]),
        need=np.array([need]),
        cmip_valid_frac=np.array([CMIP_VALID_FRAC]),
    )

    return {
        "beta_alb": beta_alb,
        "beta_aod": beta_aod,
        "p_alb": p_alb,
        "p_aod": p_aod,
        "nobs": nobs,
        "joint": joint,
        "valid": valid,
        "dates": cmip["dates"],
        "mean_ACE": cmip["mean_ACE"],
        "mean_ALB": cmip["mean_ALB"],
        "mean_AOD": cmip["mean_AOD"],
        "ntime": np.array([ntime]),
        "need": np.array([need]),
        "cmip_valid_frac": np.array([CMIP_VALID_FRAC]),
    }

# ============================================================
# 国家内空间横截面回归，用于 bar
# ============================================================
def cross_section_regression(mean_ace, mean_alb, mean_aod, cmask, cid, valid_mask):
    sel = (
        (cmask == cid)
        & valid_mask
        & np.isfinite(mean_ace)
        & np.isfinite(mean_alb)
        & np.isfinite(mean_aod)
    )
    y = mean_ace[sel].astype(np.float64)
    x1 = mean_alb[sel].astype(np.float64)
    x2 = mean_aod[sel].astype(np.float64)

    if len(y) < MIN_XSEC_GRID:
        return {
            "beta_ALB": np.nan,
            "beta_AOD": np.nan,
            "p_ALB": np.nan,
            "p_AOD": np.nan,
            "R2": np.nan,
            "n_grid": int(len(y)),
        }

    X = np.column_stack([np.ones(len(y)), x1, x2])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return {
            "beta_ALB": np.nan,
            "beta_AOD": np.nan,
            "p_ALB": np.nan,
            "p_AOD": np.nan,
            "R2": np.nan,
            "n_grid": int(len(y)),
        }

    try:
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ coef
        resid = y - yhat
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        df = len(y) - X.shape[1]
        sigma2 = ss_res / max(df, 1)
        xtxi = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.maximum(np.diag(xtxi * sigma2), 0.0))
        pval = 2 * (1 - student_t.cdf(np.abs(coef / np.where(se > 0, se, np.nan)), df=df))

        return {
            "beta_ALB": float(coef[1]),
            "beta_AOD": float(coef[2]),
            "p_ALB": float(pval[1]),
            "p_AOD": float(pval[2]),
            "R2": float(r2),
            "n_grid": int(len(y)),
        }
    except Exception:
        return {
            "beta_ALB": np.nan,
            "beta_AOD": np.nan,
            "p_ALB": np.nan,
            "p_AOD": np.nan,
            "R2": np.nan,
            "n_grid": int(len(y)),
        }

def build_bar_data(cmip_30, cmip_10, ceres_lghap, ceres_merra2,
                   cmask, ceres_lghap_valid, ceres_merra2_valid):
    rows = []

    configs = [
        ("CMIP_1985_2014", cmip_30["mean_ACE"], cmip_30["mean_ALB"], cmip_30["mean_AOD"], cmip_30["joint"], CMIP_VALID_FRAC),
        ("CMIP_2005_2014", cmip_10["mean_ACE"], cmip_10["mean_ALB"], cmip_10["mean_AOD"], cmip_10["joint"], CMIP_VALID_FRAC),
        ("CERES_LGHAP_full", ceres_lghap["mean_ACE"], ceres_lghap["mean_ALB"], ceres_lghap["mean_AOD"], ceres_lghap_valid, CERES_VALID_FRAC),
        ("CERES_Merra2_full", ceres_merra2["mean_ACE"], ceres_merra2["mean_ALB"], ceres_merra2["mean_AOD"], ceres_merra2_valid, CERES_VALID_FRAC),
    ]

    for group, mean_ace, mean_alb, mean_aod, valid_mask, valid_frac in configs:
        for cid, country in [(1, "India"), (2, "China")]:
            result = cross_section_regression(mean_ace, mean_alb, mean_aod, cmask, cid, valid_mask)
            rows.append({
                "group": group,
                "country": country,
                "countryid": cid,
                "regression_type": "national_spatial_cross_section_of_period_means",
                "formula": "mean_ACE_g = alpha + beta_ALB * mean_ALB_g + beta_AOD * mean_AOD_g + epsilon_g",
                "valid_frac": valid_frac,
                **result,
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MINI_CSV, "083c_bar_spatial_xsec_panel_data.csv"), index=False)
    return df

# ============================================================
# CSV 输出
# ============================================================
def save_grid_csv(path, lat, lon, cmask, field_dict, valid_mask):
    lon2, lat2 = np.meshgrid(lon, lat)
    region = (cmask == 1) | (cmask == 2)
    ii, jj = np.where(region)

    data = {
        "lat": lat2[ii, jj],
        "lon": lon2[ii, jj],
        "countryid": cmask[ii, jj],
        "valid_final": valid_mask[ii, jj].astype(int),
    }

    for name, field in field_dict.items():
        data[f"{name}_raw"] = field[ii, jj]
        plot_field = np.where(valid_mask, field, np.nan)
        data[f"{name}_plot"] = plot_field[ii, jj]

    pd.DataFrame(data).to_csv(path, index=False)

# ============================================================
# 地图绘图
# ============================================================
def setup_map(ax, pad=1):
    ax.set_extent(
        [LON_MIN - pad, LON_MAX + pad, LAT_MIN - pad, LAT_MAX + pad],
        crs=ccrs.PlateCarree(),
    )
    ax.set_facecolor("white")

    geoms = get_geoms()
    if geoms:
        ax.add_geometries(
            geoms,
            ccrs.PlateCarree(),
            facecolor="white",
            edgecolor="#333333",
            linewidth=0.5,
            zorder=ZO_BORDER,
        )

    xticks = np.arange(70, 136, 10)
    yticks = np.arange(10, 56, 10)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=0.25,
        color="gray",
        alpha=0.4,
        linestyle="--",
        zorder=ZO_BORDER - 1,
    )
    gl.xlocator = mticker.FixedLocator(xticks.tolist())
    gl.ylocator = mticker.FixedLocator(yticks.tolist())

    for lon0 in xticks:
        ax.text(
            lon0,
            LAT_MIN - 1.6,
            f"{lon0}\u00b0E",
            transform=ccrs.PlateCarree(),
            ha="center",
            va="top",
            fontsize=FONT_LATLON,
            zorder=ZO_TEXT,
        )

    for lat0 in yticks:
        ax.text(
            LON_MIN - 1.6,
            lat0,
            f"{lat0}\u00b0N",
            transform=ccrs.PlateCarree(),
            ha="right",
            va="center",
            fontsize=FONT_LATLON,
            zorder=ZO_TEXT,
        )

def stat_box_text(field, cmask, valid_mask, metric):
    lines = []
    for cid, country in [(1, "India"), (2, "China")]:
        sel = (cmask == cid) & valid_mask & np.isfinite(field)
        vals = field[sel]
        if len(vals) == 0:
            continue

        if metric == "pos":
            pct = 100 * np.sum(vals > 0) / len(vals)
            lines.append(f"{country}: n={len(vals)}, Pos={pct:.0f}%")
        else:
            pct = 100 * np.sum(vals < 0) / len(vals)
            lines.append(f"{country}: n={len(vals)}, Neg={pct:.0f}%")
    return "\n".join(lines)

def draw_map_panel(fig, ax, field, lat, lon, cmask, valid_mask,
                   boundaries, step, title, cbar_label, metric, letter,
                   grey_note):
    setup_map(ax)

    region = (cmask == 1) | (cmask == 2)
    valid = region & valid_mask & np.isfinite(field)
    invalid = region & ~valid

    lon2, lat2 = np.meshgrid(lon, lat)

    if np.any(invalid):
        ii, jj = np.where(invalid)
        ax.scatter(
            lon2[ii, jj],
            lat2[ii, jj],
            c=GRAY_INSUF,
            s=22,
            marker="s",
            edgecolors="none",
            transform=ccrs.PlateCarree(),
            zorder=ZO_GRAY,
        )

    n_seg = len(boundaries) - 1
    cmap = copy.copy(plt.cm.get_cmap("RdBu_r", n_seg))
    cmap.set_bad(color="none")
    norm = mcolors.BoundaryNorm(boundaries, n_seg)

    if np.any(valid):
        ii, jj = np.where(valid)
        sc = ax.scatter(
            lon2[ii, jj],
            lat2[ii, jj],
            c=field[ii, jj],
            cmap=cmap,
            norm=norm,
            s=22,
            marker="s",
            edgecolors="none",
            transform=ccrs.PlateCarree(),
            zorder=ZO_FILL,
        )

        cb = plt.colorbar(
            sc,
            ax=ax,
            orientation="horizontal",
            pad=0.05,
            shrink=0.85,
            extend="both",
            ticks=boundaries.tolist(),
        )
        cb.set_label(cbar_label, fontsize=FONT_CBAR_LABEL)

        labels = fmt_ticks(boundaries, step)
        labels = [label if idx % 2 == 0 else "" for idx, label in enumerate(labels)]
        cb.ax.set_xticklabels(labels, fontsize=FONT_CBAR_TICK)
        cb.ax.tick_params(which="major", length=5, width=1.0, direction="out")

        minor_pos = [(boundaries[k] + boundaries[k + 1]) / 2 for k in range(len(boundaries) - 1)]
        cb.ax.xaxis.set_minor_locator(mticker.FixedLocator(minor_pos))
        cb.ax.tick_params(which="minor", length=3, width=0.7, direction="out", labelbottom=False)

    n_inv = int(invalid.sum())
    n_all = int(region.sum())
    ax.text(
        0.02,
        0.98,
        f"Grey: {grey_note}\n  {n_inv}/{n_all} ({100 * n_inv / max(n_all, 1):.1f}%)",
        transform=ax.transAxes,
        fontsize=FONT_STAT - 1,
        va="top",
        ha="left",
        style="italic",
        color="#555555",
        zorder=ZO_TEXT,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.85, edgecolor="#aaaaaa", linewidth=0.6),
    )

    box = stat_box_text(field, cmask, valid_mask, metric)
    if box:
        ax.text(
            0.98,
            0.03,
            box,
            transform=ax.transAxes,
            fontsize=FONT_STAT,
            va="bottom",
            ha="right",
            zorder=ZO_TEXT,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      alpha=0.92, edgecolor="#888888", linewidth=0.8),
        )

    ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
    ax.text(
        -0.04,
        1.07,
        letter,
        transform=ax.transAxes,
        fontsize=FONT_PANEL_LETTER,
        fontweight="bold",
        va="top",
        ha="right",
        zorder=ZO_TEXT + 2,
    )

# ============================================================
# bar 图绘制
# ============================================================
def draw_bar_panel(ax, df_bar, value_col, ylabel, ylim, title, letter):
    countries = ["India", "China"]
    x = np.arange(len(countries))
    width = 0.18
    n_bars = len(SUMMARY_STYLES)

    for idx, (group, color, hatch, edge, _) in enumerate(SUMMARY_STYLES):
        vals = []
        for country in countries:
            row = df_bar[(df_bar["group"] == group) & (df_bar["country"] == country)]
            vals.append(float(row[value_col].iloc[0]) if len(row) else np.nan)

        offset = (idx - (n_bars - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width * 0.9,
            color=color,
            hatch=hatch,
            edgecolor=edge,
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )

        for bar, val in zip(bars, vals):
            if not np.isfinite(val):
                continue
            if value_col == "beta_ALB":
                y_text = val + max(ylim[1] * 0.012, 0.4)
                va = "bottom"
            else:
                y_text = val - max(abs(ylim[0]) * 0.012, 0.4)
                va = "top"

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_text,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=FONT_BAR_VALUE,
                fontweight="bold",
                color=edge,
                zorder=5,
            )

    if value_col == "beta_AOD":
        ax.axhline(0, color="black", lw=0.8, ls="--", zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(countries, fontsize=FONT_BAR_TICK)
    ax.set_ylabel(ylabel, fontsize=FONT_BAR_YLABEL)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=FONT_BAR_TITLE, fontweight="bold")
    ax.text(
        0.5,
        0.97,
        f"Spatial x-section of period means\nvalid grids only",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_STAT,
        color="#444444",
    )
    ax.grid(axis="y", alpha=0.3, ls="--", zorder=1)
    ax.tick_params(labelsize=FONT_BAR_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.14,
        1.07,
        letter,
        transform=ax.transAxes,
        fontsize=FONT_PANEL_LETTER,
        fontweight="bold",
        va="top",
        ha="right",
        zorder=ZO_TEXT + 2,
    )

# ============================================================
# 主图
# ============================================================
def row_boundaries(field1, mask1, field2, mask2):
    values = []
    for field, mask in [(field1, mask1), (field2, mask2)]:
        sel = mask & np.isfinite(field)
        if np.any(sel):
            values.append(field[sel])
    if not values:
        return np.array([-1.0, 0.0, 1.0]), 1.0
    return sym_ticks(np.concatenate(values))

def make_compare_figure(lat, lon, cmask, ceres_balb, ceres_baod, ceres_valid,
                        cmip_map, cmip_map_period_label, cmip_map_tag, df_bar):
    print_step(f"绘制主图：CMIP map = {cmip_map_period_label}")

    cmip_valid = cmip_map["valid"]

    bnd_alb, step_alb = row_boundaries(ceres_balb, ceres_valid, cmip_map["beta_alb"], cmip_valid)
    bnd_aod, step_aod = row_boundaries(ceres_baod, ceres_valid, cmip_map["beta_aod"], cmip_valid)

    fig = plt.figure(figsize=(25, 14))
    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.82],
        hspace=0.30,
        wspace=0.06,
        left=0.05,
        right=0.985,
        top=0.90,
        bottom=0.06,
    )

    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
    ax_e = fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())
    ax_f = fig.add_subplot(gs[1, 2])

    cb_alb = r"$\beta_{\mathrm{ALB}}$ (W m$^{-2}$ per unit ALB)"
    cb_aod = r"$\beta_{\mathrm{AOD}}$ (W m$^{-2}$ per unit AOD)"

    grey_ceres = f"ACE/ALB/AOD <{int(CERES_VALID_FRAC * 100)}% valid or no 065b cell"
    grey_cmip = f"ACE/ALB/AOD <{int(CMIP_VALID_FRAC * 100)}% valid or no panel beta"

    draw_map_panel(
        fig, ax_a, ceres_balb, lat, lon, cmask, ceres_valid,
        bnd_alb, step_alb,
        "CERES + LGHAP (2005\u20132022)",
        cb_alb, "pos", "a", grey_ceres,
    )
    draw_map_panel(
        fig, ax_b, cmip_map["beta_alb"], lat, lon, cmask, cmip_valid,
        bnd_alb, step_alb,
        f"CMIP6 CNRM-ESM2-1 ({cmip_map_period_label})",
        cb_alb, "pos", "b", grey_cmip,
    )
    draw_bar_panel(
        ax_c, df_bar, "beta_ALB",
        r"Panel $\beta_{\mathrm{ALB}}$ (W m$^{-2}$)",
        YRANGE_BALB,
        r"Panel summary $",
        "c",
    )

    draw_map_panel(
        fig, ax_d, ceres_baod, lat, lon, cmask, ceres_valid,
        bnd_aod, step_aod,
        "CERES + LGHAP (2005\u20132022)",
        cb_aod, "neg", "d", grey_ceres,
    )
    draw_map_panel(
        fig, ax_e, cmip_map["beta_aod"], lat, lon, cmask, cmip_valid,
        bnd_aod, step_aod,
        f"CMIP6 CNRM-ESM2-1 ({cmip_map_period_label})",
        cb_aod, "neg", "e", grey_cmip,
    )
    draw_bar_panel(
        ax_f, df_bar, "beta_AOD",
        r"Panel $\beta_{\mathrm{AOD}}$ (W m$^{-2}$)",
        YRANGE_BAOD,
        r"Panel summary $",
        "f",
    )

    legend_handles = [
        mpatches.Patch(
            facecolor=color,
            hatch=hatch,
            edgecolor=edge,
            linewidth=0.8,
            alpha=0.9,
            label=label,
        )
        for _, color, hatch, edge, label in SUMMARY_STYLES
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.845, 0.50),
        ncol=1,
        fontsize=FONT_LEGEND,
        framealpha=0.92,
        title="Panel statistic source",
        title_fontsize=FONT_LEGEND + 1,
        handlelength=2.0,
        borderpad=0.8,
    )

    fig.suptitle(
        r"Surface-albedo and aerosol sensitivity of ACE: observation vs CMIP6 "
        r"($\beta_{\mathrm{ALB}}$, $\beta_{\mathrm{AOD}}$)",
        fontsize=FONT_TITLE + 2,
        fontweight="bold",
        y=0.985,
    )

    out = os.path.join(
        MINI_DIR,
        f"083_CERES_CMIP_compare_clearsky_CMIP{cmip_map_tag}.png",
    )
    savefig(fig, out)

# ============================================================
# figL4
# ============================================================
def compute_cmip_alb_annual_1985_2014(lat, lon, cmask):
    cache_csv = os.path.join(
        MINI_CSV,
        f"083c_figL4_ALB_annual_1985_2014_cmipvalid{frac_tag(CMIP_VALID_FRAC)}.csv",
    )
    if os.path.exists(cache_csv):
        return pd.read_csv(cache_csv)

    cmip = load_cmip_clear_inputs(lat, lon, CMIP_30YR_PERIOD[0], CMIP_30YR_PERIOD[1])
    alb = cmip["ALB"]
    dates = cmip["dates"]

    metyears = np.array([get_metyear(date) for date in dates], dtype=np.int32)
    years = np.array(sorted(np.unique(metyears)), dtype=np.int32)
    cos = np.cos(np.deg2rad(lat))

    rows = []
    for year in years:
        idx = np.where(metyears == year)[0]
        need = int(np.ceil(len(idx) * CMIP_VALID_FRAC))
        row = {"metyear": int(year), "valid_frac": CMIP_VALID_FRAC, "need_months": need}

        for cid, country in [(1, "India"), (2, "China")]:
            ii, jj = np.where(cmask == cid)
            weights = cos[ii]
            monthly_values = []

            for t_idx in idx:
                vals = alb[t_idx, ii, jj]
                finite = np.isfinite(vals)
                if np.any(finite):
                    monthly_values.append(float(np.sum(vals[finite] * weights[finite]) / np.sum(weights[finite])))

            row[f"ALB_{country}"] = float(np.nanmean(monthly_values)) if len(monthly_values) >= need else np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(cache_csv, index=False)
    return df

def redraw_figL4(lat, lon, cmask):
    print_step("绘制 figL4_ALB_trend_1985-2014")
    df = compute_cmip_alb_annual_1985_2014(lat, lon, cmask)

    years = df["metyear"].values.astype(np.int32)
    india = df["ALB_India"].values.astype(np.float64)
    china = df["ALB_China"].values.astype(np.float64)

    def ts_line(values, years_):
        finite = np.isfinite(values)
        if finite.sum() < 5:
            return np.full(len(years_), np.nan), np.nan
        slope, intercept, _, _ = theilslopes(values[finite], years_[finite].astype(float))
        return (intercept + slope * years_.astype(float)).astype(np.float32), float(slope)

    india_ts, india_slope = ts_line(india, years)
    china_ts, china_slope = ts_line(china, years)

    df_out = pd.DataFrame({
        "metyear": years,
        "ALB_India": india,
        "ALB_China": china,
        "TS_India": india_ts,
        "TS_China": china_ts,
        "slope_India": india_slope,
        "slope_China": china_slope,
        "cmip_valid_frac": CMIP_VALID_FRAC,
    })
    df_out.to_csv(os.path.join(MINI_CSV, "083c_figL4_ALB_trend_1985-2014_plotdata.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(years, india, "o-", color="#2874a6", lw=1.0, ms=3, alpha=0.65, label="India")
    ax.plot(years, china, "s-", color="#c0392b", lw=1.0, ms=3, alpha=0.65, label="China")
    ax.plot(years, india_ts, "--", color="#1a5276", lw=2.2,
            label=f"India TS ({india_slope:+.2e} yr\u207b\u00b9)")
    ax.plot(years, china_ts, "--", color="#7b241c", lw=2.2,
            label=f"China TS ({china_slope:+.2e} yr\u207b\u00b9)")

    ax.axvspan(2005, 2014, color="gold", alpha=0.18)
    ax.set_xlabel("Year", fontsize=FONT_BAR_YLABEL)
    ax.set_ylabel("ALB", fontsize=FONT_BAR_YLABEL)
    ax.set_xlim(1984, 2016)
    ax.set_title("CNRM-ESM2-1 surface albedo 1985\u20132014",
                 fontsize=FONT_BAR_TITLE, fontweight="bold")
    ax.legend(fontsize=FONT_STAT, ncol=2)
    ax.grid(alpha=0.3, ls="--")
    ax.tick_params(labelsize=FONT_BAR_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    savefig(fig, os.path.join(MINI_DIR, "figL4_ALB_trend_1985-2014.png"))

# ============================================================
# method.txt
# ============================================================
def write_method_txt(info):
    bar_table = info["df_bar"].to_string(index=False)

    text = f"""
083cstepMiniDraw.py 方法说明
============================

一、核心输出
------------
本脚本输出两个版本的主图：

1. CMIP map 使用 1985–2014：
   {os.path.join(MINI_DIR, "083_CERES_CMIP_compare_clearsky_CMIP1985-2014.png")}
   {os.path.join(MINI_DIR, "083_CERES_CMIP_compare_clearsky_CMIP1985-2014.svg")}

2. CMIP map 使用 2005–2014：
   {os.path.join(MINI_DIR, "083_CERES_CMIP_compare_clearsky_CMIP2005-2014.png")}
   {os.path.join(MINI_DIR, "083_CERES_CMIP_compare_clearsky_CMIP2005-2014.svg")}

同时输出：
   {os.path.join(MINI_DIR, "figL4_ALB_trend_1985-2014.png")}
   {os.path.join(MINI_DIR, "figL4_ALB_trend_1985-2014.svg")}

画图数据和中间缓存：
   {MINI_CSV}

二、有效性阈值
--------------
本脚本在代码开头设置：
  CERES_VALID_FRAC = {CERES_VALID_FRAC}
  CMIP_VALID_FRAC  = {CMIP_VALID_FRAC}

CERES:
  ACE、ALB、AOD 每个格点分别要求 >= {int(CERES_VALID_FRAC * 100)}% valid。

CMIP:
  ACE、ALB、AOD 每个格点分别要求 >= {int(CMIP_VALID_FRAC * 100)}% valid。

三、country mask
---------------
使用：
  {MASK_CSV}

countryid:
  1 = India
  2 = China

四、CERES+LGHAP a/d final valid mask
------------------------------------
a/d 使用同一个 final valid mask：

  final_valid_CERES_LGHAP =
      ACE valid >= CERES_VALID_FRAC
    ∩ ALB valid >= CERES_VALID_FRAC
    ∩ AOD_LGHAP valid >= CERES_VALID_FRAC
    ∩ 065b LGHAP PartialR2_ALBRelated 非空
    ∩ LGHAP beta_ALB finite
    ∩ LGHAP beta_AOD finite

CERES+LGHAP period:
  {CERES_PERIOD[0]}–{CERES_PERIOD[1]}

CERES+LGHAP 总月数:
  N = {info["ceres_lghap_ntime"]}

CERES+LGHAP valid months threshold:
  need = ceil(N × {CERES_VALID_FRAC}) = {info["ceres_lghap_need"]}

065b LGHAP PartialR2 CSV:
  {PARTIAL_R2_LGHAP}

PartialR2 CSV 需要包含：
  lat
  lon
  countryid
  PartialR2_ALBRelated
  FullModelR2
  RestrictedR2_R1

本次 CERES+LGHAP final valid 格点数：
  India = {info["ceres_lghap_counts"].get("India", "NA")}
  China = {info["ceres_lghap_counts"].get("China", "NA")}

五、CERES+Merra2 c/f final valid mask
-------------------------------------
c/f 中 CERES+Merra2 的 bar 也使用与 CERES+LGHAP 同结构的筛选。
区别只是 AOD 与 beta 来源改为 Merra2：

  final_valid_CERES_Merra2 =
      ACE valid >= CERES_VALID_FRAC
    ∩ ALB valid >= CERES_VALID_FRAC
    ∩ AOD_Merra2 valid >= CERES_VALID_FRAC
    ∩ 065b Merra2 PartialR2_ALBRelated 非空（若该 CSV 存在）
    ∩ Merra2 beta_ALB finite
    ∩ Merra2 beta_AOD finite

CERES+Merra2 period:
  {CERES_PERIOD[0]}–{CERES_PERIOD[1]}

CERES+Merra2 总月数:
  N = {info.get("ceres_merra2_ntime", "NA")}

CERES+Merra2 valid months threshold:
  need = ceil(N × {CERES_VALID_FRAC}) = {info.get("ceres_merra2_need", "NA")}

本次 CERES+Merra2 final valid 格点数：
  India = {info.get("ceres_merra2_counts", {}).get("India", "NA")}
  China = {info.get("ceres_merra2_counts", {}).get("China", "NA")}

六、CMIP6 b/e per-grid panel beta
---------------------------------
b/e 不使用旧 layer3 beta CSV。
本脚本直接读取 CNRM-ESM2-1 historical NetCDF 并重算两个 period：

  1985–2014
  2005–2014

变量：
  rsutcsaf
  rsutcs
  rsuscs
  rsdscs
  od550aer

计算：
  ADRE_clear = rsutcsaf - rsutcs
  ACE_clear = ADRE_clear if ADRE_clear < 0 else NaN
  ALB = rsuscs / rsdscs, only where rsdscs > 10 and 0 <= ALB <= 1
  AOD = od550aer, only where 0 <= AOD < 10

每个 period 单独执行：
  ACE valid >= CMIP_VALID_FRAC
  ALB valid >= CMIP_VALID_FRAC
  AOD valid >= CMIP_VALID_FRAC

地图 b/e 的 per-grid panel regression 公式为：
  ACE'_g,t = α_g + β_ALB,g × ALB'_g,t + β_AOD,g × AOD'_g,t + YearFE_t + ε_g,t

其中：
  ACE'、ALB'、AOD' 为月异常。
  YearFE 为 meteorological-year fixed effects。
  Jan/Feb 归入上一年 meteorological year。
  标准误使用 HC0 sandwich robust SE。
  地图显示每个格点的 β_ALB 或 β_AOD。

七、bar 图的原 panel 统计形式
-----------------------------
c/f bar 图不是格点 β 的面积加权平均。
本版恢复为国家内空间横截面回归。

对每个 source 和每个国家，先计算每个有效格点的 period mean：
  mean ACE_g
  mean ALB_g
  mean AOD_g

然后在该国家内部，把所有有效格点作为样本，做一次 OLS：
  mean ACE_g = α + β_ALB · mean ALB_g + β_AOD · mean AOD_g + ε_g

bar 图中的 β_ALB 和 β_AOD 就是这个国家内空间横截面回归系数。

4 组 source：
  1. CMIP6 CNRM-ESM2-1 (1985–2014)
  2. CMIP6 CNRM-ESM2-1 (2005–2014)
  3. CERES + LGHAP (2005–2022)
  4. CERES + Merra2 (2005–2022)

valid mask:
  CMIP 使用各自 period 的 CMIP_VALID_FRAC joint valid mask。
  CERES+LGHAP 使用 final_valid_CERES_LGHAP。
  CERES+Merra2 使用 final_valid_CERES_Merra2，即 ACE/ALB/AOD_Merra2 80% joint valid
  + Merra2 PartialR2 非空（若存在）+ Merra2 beta_ALB/beta_AOD finite。

本次 bar 数据：
{bar_table}

八、地图标注
------------
a/b:
  显示 β_ALB。
  右下角显示有效格点数 n 与 Pos%。

d/e:
  显示 β_AOD。
  右下角显示有效格点数 n 与 Neg%。

灰色格点：
  未通过 source-specific valid mask，或没有可绘制 beta。

colorbar:
  每个地图 panel 单独 colorbar。
  extend 固定为 both。
  刻度文字隔一个显示。

九、figL4_ALB_trend_1985-2014
------------------------------
figL4 使用 CMIP6 1985–2014 ALB：
  ALB = rsuscs / rsdscs

年度有效月份阈值使用 CMIP_VALID_FRAC = {CMIP_VALID_FRAC}。
国家年平均使用 cos(latitude) area-weighted mean。
趋势线使用 Theil-Sen slope。
图宽度缩短，高度保持不变。
"""
    with open(os.path.join(MINI_DIR, "method.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)

# ============================================================
# 数据准备
# ============================================================
def prepare_all_data(lat, lon, cmask):
    print_step("准备 CERES+LGHAP")
    lghap = load_ceres_source_inputs(lat, lon, cmask, LGHAP_AOD, "LGHAP")
    partial_lghap = load_partial_r2_mask(PARTIAL_R2_LGHAP, lat, lon, cmask, "CERES+LGHAP")

    ceres_balb = load_beta_csv("LGHAP", "clearsky", "beta1", lat, lon)
    ceres_baod = load_beta_csv("LGHAP", "clearsky", "beta2", lat, lon)

    ceres_lghap_valid = (
        lghap["joint"]
        & partial_lghap
        & np.isfinite(ceres_balb)
        & np.isfinite(ceres_baod)
    )

    lghap_counts = {}
    for cid, country in [(1, "India"), (2, "China")]:
        count = int(((cmask == cid) & ceres_lghap_valid).sum())
        lghap_counts[country] = count
        print_sub(f"CERES+LGHAP final valid {country}: {count}")

    print_step("准备 CERES+Merra2")
    merra2_aod_path = find_merra2_aod_path()
    print_sub(f"Merra2 AOD path: {merra2_aod_path}")

    merra2 = load_ceres_source_inputs(lat, lon, cmask, merra2_aod_path, "Merra2")

    partial_merra2_path = PARTIAL_R2_LGHAP.replace("/LGHAP/", "/Merra2/")
    if not os.path.exists(partial_merra2_path):
        print_sub(f"⚠ CERES+Merra2 PartialR2 CSV 不存在: {partial_merra2_path}")
        print_sub("  将跳过 Merra2 PartialR2 附加筛选，仅使用 ACE/ALB/AOD 80% + beta finite")
        partial_merra2_path = None

    partial_merra2 = load_partial_r2_mask(
        partial_merra2_path, lat, lon, cmask, "CERES+Merra2"
    )

    merra2_balb = load_beta_csv("Merra2", "clearsky", "beta1", lat, lon)
    merra2_baod = load_beta_csv("Merra2", "clearsky", "beta2", lat, lon)

    ceres_merra2_valid = (
        merra2["joint"]
        & partial_merra2
        & np.isfinite(merra2_balb)
        & np.isfinite(merra2_baod)
    )

    merra2_counts = {}
    for cid, country in [(1, "India"), (2, "China")]:
        count = int(((cmask == cid) & ceres_merra2_valid).sum())
        merra2_counts[country] = count
        print_sub(f"CERES+Merra2 final valid {country}: {count}")

    print_step("准备 CMIP6")
    cmip_30 = run_cmip_beta(
        lat, lon, cmask,
        CMIP_30YR_PERIOD[0], CMIP_30YR_PERIOD[1],
        "1985_2014"
    )
    cmip_10 = run_cmip_beta(
        lat, lon, cmask,
        CMIP_10YR_PERIOD[0], CMIP_10YR_PERIOD[1],
        "2005_2014"
    )

    print_step("保存画图 CSV")
    save_grid_csv(
        os.path.join(MINI_CSV, "083c_CERES_LGHAP_clearsky_grid.csv"),
        lat, lon, cmask,
        {
            "beta_ALB": ceres_balb,
            "beta_AOD": ceres_baod,
            "mean_ACE": lghap["mean_ACE"],
            "mean_ALB": lghap["mean_ALB"],
            "mean_AOD": lghap["mean_AOD"],
        },
        ceres_lghap_valid,
    )

    save_grid_csv(
        os.path.join(MINI_CSV, "083c_CERES_Merra2_clearsky_grid.csv"),
        lat, lon, cmask,
        {
            "beta_ALB": merra2_balb,
            "beta_AOD": merra2_baod,
            "mean_ACE": merra2["mean_ACE"],
            "mean_ALB": merra2["mean_ALB"],
            "mean_AOD": merra2["mean_AOD"],
        },
        ceres_merra2_valid,
    )

    save_grid_csv(
        os.path.join(MINI_CSV, "083c_CMIP6_CNRM_ESM2_1_1985_2014_clearsky_grid.csv"),
        lat, lon, cmask,
        {
            "beta_ALB": cmip_30["beta_alb"],
            "beta_AOD": cmip_30["beta_aod"],
            "nobs": cmip_30["nobs"],
            "mean_ACE": cmip_30["mean_ACE"],
            "mean_ALB": cmip_30["mean_ALB"],
            "mean_AOD": cmip_30["mean_AOD"],
        },
        cmip_30["valid"],
    )

    save_grid_csv(
        os.path.join(MINI_CSV, "083c_CMIP6_CNRM_ESM2_1_2005_2014_clearsky_grid.csv"),
        lat, lon, cmask,
        {
            "beta_ALB": cmip_10["beta_alb"],
            "beta_AOD": cmip_10["beta_aod"],
            "nobs": cmip_10["nobs"],
            "mean_ACE": cmip_10["mean_ACE"],
            "mean_ALB": cmip_10["mean_ALB"],
            "mean_AOD": cmip_10["mean_AOD"],
        },
        cmip_10["valid"],
    )

    df_bar = build_bar_data(
        cmip_30,
        cmip_10,
        lghap,
        merra2,
        cmask,
        ceres_lghap_valid,
        ceres_merra2_valid,
    )

    return {
        "ceres_balb": ceres_balb,
        "ceres_baod": ceres_baod,
        "ceres_lghap_valid": ceres_lghap_valid,
        "ceres_lghap_counts": lghap_counts,
        "ceres_lghap_ntime": int(lghap["ntime"][0]),
        "ceres_lghap_need": int(lghap["need"][0]),
        "ceres_merra2_counts": merra2_counts,
        "ceres_merra2_ntime": int(merra2["ntime"][0]),
        "ceres_merra2_need": int(merra2["need"][0]),
        "cmip_30": cmip_30,
        "cmip_10": cmip_10,
        "df_bar": df_bar,
    }

# ============================================================
# main
# ============================================================
def main():
    print_step("083cstepMiniDraw.py")
    print_sub(f"MINI_DIR = {MINI_DIR}")
    print_sub(f"CERES_VALID_FRAC = {CERES_VALID_FRAC}")
    print_sub(f"CMIP_VALID_FRAC  = {CMIP_VALID_FRAC}")

    lat, lon, cmask = load_country_mask_csv()
    info = prepare_all_data(lat, lon, cmask)

    make_compare_figure(
        lat, lon, cmask,
        info["ceres_balb"], info["ceres_baod"], info["ceres_lghap_valid"],
        info["cmip_30"], "1985\u20132014", "1985-2014",
        info["df_bar"],
    )

    make_compare_figure(
        lat, lon, cmask,
        info["ceres_balb"], info["ceres_baod"], info["ceres_lghap_valid"],
        info["cmip_10"], "2005\u20132014", "2005-2014",
        info["df_bar"],
    )

    redraw_figL4(lat, lon, cmask)
    write_method_txt(info)

    print_step("输出文件汇总")
    for root, dirs, files in os.walk(MINI_DIR):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if fn.endswith((".png", ".svg", ".csv", ".npz", ".txt")):
                fp = os.path.join(root, fn)
                rel = os.path.relpath(fp, MINI_DIR)
                print(f"  {rel} ({os.path.getsize(fp):,} bytes)", flush=True)

    print_step("083cstepMiniDraw 完成")

if __name__ == "__main__":
    main()

