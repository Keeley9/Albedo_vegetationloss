#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=======================================================================
023stepACEDecomposition.py  v4
=======================================================================
v4 改动（在 v3 基础上修改灰色逻辑）：
- 灰色 = India/China 掩膜内、但数据有效率 < 80% 的格点
- 白色 = India/China 掩膜外（海洋 + 非研究区陆地）
- v3 旧逻辑（将所有非 India/China 格点染灰）已移除
- 所有绘图函数的 draw_gray_invalid 调用均传入对应的 field
=======================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import os
from glob import glob
from tqdm import tqdm
from scipy import stats
import pymannkendall as mk
import geopandas as gpd
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')

# ============== 配置参数 ==============
DATA_DIR       = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
MASK_PATH      = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"
SHAPEFILE_PATH = "/work/home/keyue/albedo/data/世界国家.shp"
OUTPUT_DIR     = "/work/home/keyue/albedo/aaaa_code/02Output/023ACEDecomposition"
CACHE_DIR      = "/work/home/keyue/albedo/aaaa_code/02Output/023cache"

# ============== 字体大小 ==============
FONT_MIN    = 16
FONT_LABEL  = 18
FONT_TITLE  = 20
FONT_LEGEND = 14
FONT_TICK   = 16
FONT_STATS  = 12

plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['font.size']   = FONT_MIN

# ============== 控制 ==============
FORCE_RECALCULATE = True
PLOT_ONLY         = False

SIG_LEVEL                = 0.05
EPSILON_DEFAULT          = 0.1
VALIDITY_THRESHOLD       = 0.8
MIN_FREQ_FOR_INTENSITY   = 0.1
DATE_START, DATE_END     = 200503, 202202

SEASONS = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11],
}

N_WORKERS = cpu_count() - 1

COLORS = {
    'china':     '#c0392b',
    'india':     '#2874a6',
    'trend_pos': '#c0392b',
    'trend_neg': '#2874a6',
}

ATTRIB_COLORS = {
    'shared':   '#f5c77e',
    'freq_dom': '#7dcea0',
    'int_dom':  '#85c1e9',
}

# ★ v4：灰色 = 数据不足格点（India/China 内）
INVALID_GRAY = '#b0b0b0'

SIZE_PERCENTILES = [50, 75, 90, 97]
SIZE_VALUES      = [20, 40, 65, 100, 150]

# ============== Shapefile ==============
print("加载 Shapefile...")
try:
    WORLD_SHP = gpd.read_file(SHAPEFILE_PATH)
    print(f"  OK: {len(WORLD_SHP)} features")
except Exception as e:
    print(f"  警告: {e}")
    WORLD_SHP = None


# ============================================================
# 保存函数（PNG 300dpi + SVG 400dpi）
# ============================================================
def savefig_both(fig, path_png, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig.savefig(path_png, dpi=dpi_png, bbox_inches='tight')
    path_svg = os.path.splitext(path_png)[0] + '.svg'
    fig.savefig(path_svg, dpi=dpi_svg, bbox_inches='tight', format='svg')
    plt.close(fig)
    print(f"    → {os.path.basename(path_png)}  +  {os.path.basename(path_svg)}")


# ============================================================
# country mask 加载
# ============================================================
def load_country_mask_on_grid(target_lat, target_lon):
    """
    返回 2D int8 数组 (nlat, nlon)：1=India, 2=China, 0=其他。
    ★ v4：返回值类型改为 int8（含具体国家编号），供后续判断使用。
    """
    npz   = np.load(MASK_PATH, allow_pickle=True)
    _fmap = {k.lower().replace('_','').replace(':',''): k for k in npz.files}

    def _get(wantkeys):
        for w in wantkeys:
            if w in _fmap:
                return npz[_fmap[w]]
        raise KeyError(f"country_mask.npz 缺少字段: {wantkeys}")

    raw_mask = np.asarray(_get(['countrymask','countrymap','mask']), dtype=np.int8)
    raw_lat  = np.asarray(_get(['lat','latitude']),  dtype=np.float64)
    raw_lon  = np.asarray(_get(['lon','longitude']), dtype=np.float64)

    if raw_lat.size > 1 and raw_lat[0] > raw_lat[-1]:
        raw_lat  = raw_lat[::-1]
        raw_mask = raw_mask[::-1, :]

    def nn_idx(source, target):
        return np.array([int(np.argmin(np.abs(source - v))) for v in target],
                        dtype=np.int32)

    ilat   = nn_idx(raw_lat, np.asarray(target_lat, dtype=np.float64))
    ilon   = nn_idx(raw_lon, np.asarray(target_lon, dtype=np.float64))
    mapped = raw_mask[ilat, :][:, ilon].astype(np.int8)

    n_india = int(np.sum(mapped == 1))
    n_china = int(np.sum(mapped == 2))
    print(f"  [country mask] India={n_india}  China={n_china}  "
          f"total={mapped.size}")
    return mapped          # ★ 返回 int8（1/2/0），不再是 bool


def get_in_mask(country_mask_int8):
    """True = 在 India 或 China 掩膜内"""
    return np.isin(country_mask_int8, [1, 2])


# ============================================================
# SCI 风格标题
# ============================================================
_METHOD_DISPLAY = {
    'tsmk': 'Theil-Sen + Mann-Kendall',
    'ols':  'OLS',
    'TsMK': 'Theil-Sen + Mann-Kendall',
    'OLS':  'OLS',
}
_SKY_DISPLAY = {
    'clear': 'Clear-Sky',
    'all':   'All-Sky',
}

def sci_title(var_symbol, sky_type, method_name, season=None, suffix='Trend'):
    symbol_name_map = {
        'C⁻':  'ACE Contribution',
        'μ⁻':  'ACE Conditional Intensity',
        'f⁻':  'Cooling Frequency',
    }
    label = symbol_name_map.get(var_symbol, var_symbol)
    sky   = _SKY_DISPLAY.get(sky_type, sky_type)
    meth  = _METHOD_DISPLAY.get(method_name, method_name)
    if season:
        return f'{label} ({var_symbol}) {suffix} — {season} | {sky} | {meth}'
    return f'{label} ({var_symbol}) {suffix} | {sky} | {meth}'


# ============================================================
# 缓存管理
# ============================================================
class CacheManager:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def get_cache_path(self, sky_type, period, season=None):
        fn = f"{sky_type}_{period}_{season}_cache.npz" if season \
             else f"{sky_type}_{period}_cache.npz"
        return os.path.join(self.cache_dir, fn)

    def cache_exists(self, sky_type, period, season=None):
        return os.path.exists(self.get_cache_path(sky_type, period, season))

    def save_cache(self, data_dict, sky_type, period, season=None):
        path = self.get_cache_path(sky_type, period, season)
        np.savez_compressed(path, **data_dict)
        print(f"    缓存已保存: {os.path.basename(path)}")

    def load_cache(self, sky_type, period, season=None):
        path = self.get_cache_path(sky_type, period, season)
        if not os.path.exists(path):
            return None
        print(f"    加载缓存: {os.path.basename(path)}")
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    def clear_all_cache(self):
        for f in glob(os.path.join(self.cache_dir, "*.npz")):
            os.remove(f)
            print(f"    删除缓存: {os.path.basename(f)}")


cache_manager = CacheManager(CACHE_DIR)


# ============================================================
# 数据加载
# ============================================================
def load_npz_data(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {'data': d['data'].astype(np.float32),
            'dates': d['dates'], 'lat': d['lat'], 'lon': d['lon']}


def load_country_mask():
    """旧版 mask 加载（供区域平均使用）"""
    print("加载 country mask (legacy)...")
    d     = np.load(MASK_PATH, allow_pickle=True)
    _fmap = {k.lower().replace('_','').replace(':',''): k for k in d.files}
    def _get(wantkeys):
        for w in wantkeys:
            if w in _fmap:
                return d[_fmap[w]]
        raise KeyError(f"缺少字段: {wantkeys}")
    mask    = _get(['countrymask','countrymap','mask'])
    raw_lat = _get(['lat','latitude'])
    raw_lon = _get(['lon','longitude'])
    print(f"  China(=2): {np.sum(mask==2)}  India(=1): {np.sum(mask==1)}")
    return mask, raw_lat, raw_lon


def match_mask_to_data(mask, mask_lat, mask_lon, data_lat, data_lon):
    if (len(mask_lat) == len(data_lat) and len(mask_lon) == len(data_lon) and
            np.allclose(mask_lat, data_lat, atol=0.1) and
            np.allclose(mask_lon, data_lon, atol=0.1)):
        return mask
    print("  经纬度不一致，最近邻重采样...")
    out = np.zeros((len(data_lat), len(data_lon)), dtype=np.int8)
    for i, dlat in enumerate(data_lat):
        for j, dlon in enumerate(data_lon):
            li = int(np.argmin(np.abs(mask_lat - dlat)))
            lj = int(np.argmin(np.abs(mask_lon - dlon)))
            if abs(mask_lat[li]-dlat) < 0.6 and abs(mask_lon[lj]-dlon) < 0.6:
                out[i, j] = mask[li, lj]
    return out


def filter_date_range(dates, data):
    idx = np.array([i for i, d in enumerate(dates)
                    if DATE_START <= int(d) <= DATE_END])
    return dates[idx], data[idx]


# ============================================================
# ACE 指标计算
# ============================================================
def calculate_ace_indicators_monthly(adre, epsilon=EPSILON_DEFAULT):
    ace_indicator = (adre < -epsilon).astype(np.float32)
    ace_intensity = np.where(adre < -epsilon, adre, np.nan)
    return ace_indicator, ace_intensity


def calculate_yearly_indicators(dates, adre, ace_indicator, ace_intensity):
    n_months, n_lat, n_lon = adre.shape
    years_all    = np.array([int(str(d)[:4]) for d in dates])
    unique_years = np.unique(years_all)
    complete_years = np.array([y for y in unique_years
                                if np.sum(years_all == y) >= 12 * VALIDITY_THRESHOLD])
    n_years = len(complete_years)
    freq           = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)
    cond_intensity = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)
    contribution   = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)

    for yi, year in enumerate(complete_years):
        ym     = years_all == year
        n      = ym.sum()
        adre_y = adre[ym]; ind_y = ace_indicator[ym]; int_y = ace_intensity[ym]
        valid  = np.sum(np.isfinite(adre_y), axis=0)
        vgrid  = valid >= n * VALIDITY_THRESHOLD
        cnt    = np.nansum(ind_y, axis=0)
        freq[yi] = np.where(vgrid & (valid > 0), cnt / valid, np.nan)
        with np.errstate(all='ignore'):
            cond_intensity[yi] = np.where(vgrid & (cnt > 0),
                                          np.nansum(int_y, axis=0) / cnt, np.nan)
        contribution[yi] = np.where(vgrid & (valid > 0),
                                    np.nansum(int_y, axis=0) / valid, np.nan)
    return complete_years, freq, cond_intensity, contribution


def get_season_year(yyyymm, season_months):
    year  = int(str(yyyymm)[:4])
    month = int(str(yyyymm)[-2:])
    if 12 in season_months:
        if month in [1, 2]:
            return year - 1
    return year


def calculate_seasonal_indicators(dates, adre, ace_indicator, ace_intensity, season_name):
    n_months, n_lat, n_lon = adre.shape
    season_months = SEASONS[season_name]
    season_idx, season_years = [], []
    for i, d in enumerate(dates):
        m = int(str(d)[-2:])
        if m in season_months:
            season_idx.append(i)
            season_years.append(get_season_year(d, season_months))
    season_idx   = np.array(season_idx)
    season_years = np.array(season_years)
    unique_years = np.unique(season_years)
    complete_years = np.array([y for y in unique_years
                                if np.sum(season_years == y) >= 2])
    n_years = len(complete_years)
    freq           = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)
    cond_intensity = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)
    contribution   = np.full((n_years, n_lat, n_lon), np.nan, dtype=np.float32)
    for yi, year in enumerate(complete_years):
        ym    = season_years == year
        idx   = season_idx[ym]
        n_s   = len(idx)
        if n_s < 2:
            continue
        adre_s = adre[idx]; ind_s = ace_indicator[idx]; int_s = ace_intensity[idx]
        valid  = np.sum(np.isfinite(adre_s), axis=0)
        vgrid  = valid >= n_s * VALIDITY_THRESHOLD
        cnt    = np.nansum(ind_s, axis=0)
        freq[yi] = np.where(vgrid & (valid > 0), cnt / valid, np.nan)
        with np.errstate(all='ignore'):
            cond_intensity[yi] = np.where(vgrid & (cnt > 0),
                                          np.nansum(int_s, axis=0) / cnt, np.nan)
        contribution[yi] = np.where(vgrid & (valid > 0),
                                    np.nansum(int_s, axis=0) / valid, np.nan)
    return complete_years, freq, cond_intensity, contribution


# ============================================================
# 趋势计算
# ============================================================
def _trend_worker_tsmk(args):
    i, j, ts = args
    valid = ~np.isnan(ts)
    if valid.sum() < 5:
        return i, j, np.nan, np.nan, False
    y = ts[valid]
    try:
        result = mk.original_test(y)
        r1 = np.corrcoef(y[:-1], y[1:])[0, 1] if valid.sum() > 3 else 0
        return i, j, result.slope, result.p, abs(r1) > 1.96 / np.sqrt(valid.sum())
    except:
        return i, j, np.nan, np.nan, False


def _trend_worker_ols(args):
    i, j, ts = args
    valid = ~np.isnan(ts)
    if valid.sum() < 5:
        return i, j, np.nan, np.nan
    x = np.arange(len(ts))[valid]; y = ts[valid]
    try:
        sl, _, _, pv, _ = stats.linregress(x, y)
        return i, j, sl, pv
    except:
        return i, j, np.nan, np.nan


def calculate_trend_grid_parallel(years, data, method='tsmk'):
    n_years, n_lat, n_lon = data.shape
    tasks  = [(i, j, data[:, i, j]) for i in range(n_lat) for j in range(n_lon)]
    worker = _trend_worker_tsmk if method == 'tsmk' else _trend_worker_ols
    with Pool(N_WORKERS) as pool:
        results = list(tqdm(pool.imap(worker, tasks, chunksize=100),
                            total=len(tasks), desc="      趋势计算", leave=False))
    slope         = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    pvalue        = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    autocorr_flag = np.zeros((n_lat, n_lon), dtype=bool)
    for res in results:
        if method == 'tsmk':
            i, j, s, p, ac = res; autocorr_flag[i, j] = ac
        else:
            i, j, s, p = res
        slope[i, j] = s; pvalue[i, j] = p
    return slope, pvalue, autocorr_flag


# ============================================================
# 归因分析
# ============================================================
def calculate_attribution(freq_mean, intensity_mean, freq_slope, intensity_slope):
    freq_term      = intensity_mean * freq_slope
    intensity_term = freq_mean     * intensity_slope
    valid    = ~np.isnan(freq_term) & ~np.isnan(intensity_term)
    dominant = np.full_like(freq_term, np.nan)
    freq_dom = np.abs(freq_term) > np.abs(intensity_term)
    dominant = np.where(valid &  freq_dom, 1, dominant)
    dominant = np.where(valid & ~freq_dom, 2, dominant)
    ratio    = np.abs(freq_term) / (np.abs(intensity_term) + 1e-10)
    shared   = (ratio > 0.5) & (ratio < 2.0)
    dominant = np.where(valid & shared, 0, dominant)
    return freq_term, intensity_term, dominant


# ============================================================
# 区域平均
# ============================================================
def get_cosine_weights(lat):
    return np.cos(np.deg2rad(lat))


def calculate_regional_mean(data, mask, lat, country_code):
    cm = mask == country_code
    w  = get_cosine_weights(lat)
    if data.ndim == 3:
        out = np.full(data.shape[0], np.nan)
        for t in range(data.shape[0]):
            dt    = data[t]
            valid = cm & ~np.isnan(dt)
            if np.sum(valid) > 0:
                w2d    = np.broadcast_to(w[:, np.newaxis], dt.shape)
                out[t] = np.average(dt[valid], weights=w2d[valid])
        return out
    valid = cm & ~np.isnan(data)
    if np.sum(valid) > 0:
        w2d = np.broadcast_to(w[:, np.newaxis], data.shape)
        return np.average(data[valid], weights=w2d[valid])
    return np.nan


# ============================================================
# CSV 输出
# ============================================================
def save_timeseries_to_csv(output_path, years, china_data, india_data,
                            china_slope, india_slope, var_name, period=''):
    cdt = china_slope*10 if (china_slope is not None and np.isfinite(china_slope)) else np.nan
    idt = india_slope*10 if (india_slope is not None and np.isfinite(india_slope)) else np.nan
    df  = pd.DataFrame({'year': years, 'china': china_data, 'india': india_data})
    df['china_trend_per_decade'] = np.nan
    df['india_trend_per_decade'] = np.nan
    df.loc[0, 'china_trend_per_decade'] = cdt
    df.loc[0, 'india_trend_per_decade'] = idt
    df.to_csv(output_path, index=False, float_format='%.6f')
    print(f"    CSV: {os.path.basename(output_path)}")
    return cdt, idt


def save_seasonal_timeseries_to_csv(output_path, seasonal_data_dict, var_name):
    all_years = sorted({y for d in seasonal_data_dict.values()
                        for y in d.get('years', [])})
    df = pd.DataFrame({'year': all_years})
    trend_rows = []
    for season in ['DJF', 'MAM', 'JJA', 'SON']:
        if season not in seasonal_data_dict:
            continue
        sd     = seasonal_data_dict[season]
        ymap_c = dict(zip(sd.get('years', []), sd.get('china', [])))
        ymap_i = dict(zip(sd.get('years', []), sd.get('india', [])))
        df[f'{season}_china'] = [ymap_c.get(y, np.nan) for y in all_years]
        df[f'{season}_india'] = [ymap_i.get(y, np.nan) for y in all_years]
        csl = sd.get('china_slope', np.nan)
        isl = sd.get('india_slope', np.nan)
        trend_rows.append({
            'season': season,
            'china_trend_per_decade': csl*10 if np.isfinite(csl) else np.nan,
            'india_trend_per_decade': isl*10 if np.isfinite(isl) else np.nan,
        })
    df.to_csv(output_path, index=False, float_format='%.6f')
    pd.DataFrame(trend_rows).to_csv(
        output_path.replace('.csv', '_trend_summary.csv'),
        index=False, float_format='%.6f')
    print(f"    CSV: {os.path.basename(output_path)}")


# ============================================================
# 地图底图：白色背景（海洋 + 陆地均为白色）
# ============================================================
def add_basemap(ax, extent=[65, 135, 5, 55]):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor('white')                     # ★ 白色背景
    if WORLD_SHP is not None:
        WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='dimgray',
                                transform=ccrs.PlateCarree(), zorder=2)


def add_gridlines(ax, fontsize=None):
    if fontsize is None:
        fontsize = FONT_TICK
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray',
                      alpha=0.5, linestyle='--', zorder=3)
    gl.top_labels = gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': fontsize}
    gl.ylabel_style = {'size': fontsize}
    return gl


def get_size_by_percentile(abs_slope):
    valid = ~np.isnan(abs_slope)
    if not np.any(valid):
        return np.full_like(abs_slope, SIZE_VALUES[0])
    pct   = np.nanpercentile(abs_slope[valid], SIZE_PERCENTILES)
    sizes = np.full_like(abs_slope, SIZE_VALUES[0], dtype=float)
    for p, s in zip(pct, SIZE_VALUES[1:]):
        sizes = np.where(abs_slope >= p, s, sizes)
    return sizes


def apply_country_mask_to_field(field, country_mask_int8):
    """
    将非 India/China 格点置 NaN（pcolormesh 中显示为白色背景）。
    India/China 内的 NaN 保留（由 draw_gray_insuf 处理为灰色）。
    """
    if country_mask_int8 is None:
        return field
    out = field.copy().astype(np.float64)
    out[~get_in_mask(country_mask_int8)] = np.nan
    return out


# ============================================================
# ★ v4 核心：灰色 = India/China 内数据不足格点
# ============================================================
def draw_gray_insuf(ax, lat, lon, country_mask_int8, field_2d, s=20):
    """
    在 India/China 掩膜内、但 field_2d 为 NaN（数据有效率 < 80%）的格点
    绘制灰色散点。

    规则：
      - country_mask_int8 in {1,2} AND np.isnan(field_2d) → 灰色
      - country_mask_int8 == 0                             → 白色（不处理）
      - country_mask_int8 in {1,2} AND 有值               → 由调用方绘制
    """
    if country_mask_int8 is None or field_2d is None:
        return
    in_mask  = get_in_mask(country_mask_int8)            # India/China
    insuf    = in_mask & np.isnan(field_2d)              # 数据不足
    if not np.any(insuf):
        return
    lo2, la2 = np.meshgrid(lon, lat)
    ax.scatter(lo2[insuf], la2[insuf],
               c=INVALID_GRAY, s=s, marker='s', edgecolors='none',
               transform=ccrs.PlateCarree(), zorder=1, rasterized=True)


# ============================================================
# ★ v4 绘图函数
# ============================================================

def plot_mean_map(data, lat, lon, title, cmap, vmin, vmax, output_path,
                  extend='both', unit='', country_mask_int8=None):
    """均值地图。★ v4：灰色 = India/China 内数据不足格点。"""
    data_plot = apply_country_mask_to_field(data, country_mask_int8)

    fig, ax   = plt.subplots(figsize=(12, 8),
                              subplot_kw={'projection': ccrs.PlateCarree()})
    add_basemap(ax)

    # ★ 灰色：India/China 内数据不足格点（在 data 层之下）
    draw_gray_insuf(ax, lat, lon, country_mask_int8, data, s=18)

    lo2, la2 = np.meshgrid(lon, lat)
    im = ax.pcolormesh(lo2, la2, data_plot, cmap=cmap, vmin=vmin, vmax=vmax,
                       transform=ccrs.PlateCarree(), zorder=2)
    if WORLD_SHP is not None:
        WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='dimgray',
                                transform=ccrs.PlateCarree(), zorder=5)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02, extend=extend)
    cbar.set_label(unit, fontsize=FONT_LABEL)
    cbar.ax.tick_params(labelsize=FONT_TICK)
    add_gridlines(ax)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    plt.tight_layout()
    savefig_both(fig, output_path)


def plot_trend_map(slope, pvalue, lat, lon, title, output_path,
                   unit='decade⁻¹', country_mask_int8=None):
    """
    趋势地图（散点符号）。
    ★ v4：
      - 灰色散点 = India/China 内 slope 为 NaN（数据不足）
      - 白色背景 = 非 India/China 区域
    """
    fig, ax = plt.subplots(figsize=(12, 8),
                            subplot_kw={'projection': ccrs.PlateCarree()})
    add_basemap(ax)

    # ★ 灰色：India/China 内 slope 为 NaN 的格点
    draw_gray_insuf(ax, lat, lon, country_mask_int8, slope, s=18)

    lo2, la2     = np.meshgrid(lon, lat)
    slope_decade = slope * 10

    # 只在 India/China 且有值的格点打趋势点
    in_mask = get_in_mask(country_mask_int8) if country_mask_int8 is not None \
              else np.ones(slope.shape, dtype=bool)
    valid = ~np.isnan(slope_decade) & in_mask
    if not np.any(valid):
        plt.close(fig)
        print(f"    警告: 无有效数据，跳过 {os.path.basename(output_path)}")
        return

    sig    = (pvalue < SIG_LEVEL) & valid
    nonsig = (~sig) & valid
    pos    = slope_decade > 0
    neg    = slope_decade < 0
    sizes  = get_size_by_percentile(np.abs(slope_decade))

    n_sp = int(np.sum(sig & pos)); n_sn = int(np.sum(sig & neg))
    n_np = int(np.sum(nonsig & pos)); n_nn = int(np.sum(nonsig & neg))

    for mask_, marker_, color_, fill_ in [
        (sig & pos,    '^', COLORS['trend_pos'], COLORS['trend_pos']),
        (sig & neg,    'v', COLORS['trend_neg'], COLORS['trend_neg']),
        (nonsig & pos, '^', COLORS['trend_pos'], 'none'),
        (nonsig & neg, 'v', COLORS['trend_neg'], 'none'),
    ]:
        if np.any(mask_):
            alpha_ = 1.0 if fill_ != 'none' else 0.5
            lw_    = 0.3 if fill_ != 'none' else 1.0
            s_     = sizes[mask_] if fill_ != 'none' else sizes[mask_] * 0.7
            ax.scatter(lo2[mask_], la2[mask_], s=s_,
                       marker=marker_, c=fill_, edgecolors=color_,
                       linewidths=lw_, alpha=alpha_,
                       transform=ccrs.PlateCarree(), zorder=10)

    if WORLD_SHP is not None:
        WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='dimgray',
                                transform=ccrs.PlateCarree(), zorder=8)
    add_gridlines(ax)

    leg_els = [
        Line2D([0],[0], marker='^', color='w',
               markerfacecolor=COLORS['trend_pos'],
               markersize=10, markeredgecolor='black', markeredgewidth=0.5,
               label='Increasing (sig.)'),
        Line2D([0],[0], marker='^', color='w', markerfacecolor='none',
               markersize=8, markeredgecolor=COLORS['trend_pos'], markeredgewidth=1.2,
               label='Increasing (non-sig.)'),
        Line2D([0],[0], marker='v', color='w',
               markerfacecolor=COLORS['trend_neg'],
               markersize=10, markeredgecolor='black', markeredgewidth=0.5,
               label='Decreasing (sig.)'),
        Line2D([0],[0], marker='v', color='w', markerfacecolor='none',
               markersize=8, markeredgecolor=COLORS['trend_neg'], markeredgewidth=1.2,
               label='Decreasing (non-sig.)'),
        mpatches.Patch(facecolor=INVALID_GRAY, edgecolor='none',
                       label='Insufficient data (< 80% valid)'),   # ★ v4 说明
    ]
    leg = ax.legend(handles=leg_els, loc='lower left', fontsize=FONT_LEGEND - 2,
                    framealpha=0.95, ncol=2, columnspacing=0.5)
    leg.set_zorder(100)

    ax.text(0.98, 0.02,
            f'Sig.+: {n_sp}  Sig.−: {n_sn}  Non-sig.: {n_np + n_nn}',
            transform=ax.transAxes, fontsize=FONT_STATS,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      alpha=0.95, edgecolor='gray'),
            zorder=100)

    ax.set_title(f'{title}\n(Unit: {unit})', fontsize=FONT_TITLE, fontweight='bold')
    plt.tight_layout()
    savefig_both(fig, output_path)


def plot_intensity_trend_map(slope, lat, lon, title, output_path,
                              unit='W m⁻² decade⁻¹', country_mask_int8=None):
    """μ⁻ 趋势（连续色块）。★ v4：灰色 = India/China 内数据不足。"""
    slope_decade = slope * 10
    slope_plot   = apply_country_mask_to_field(slope_decade, country_mask_int8)

    fig, ax = plt.subplots(figsize=(12, 8),
                            subplot_kw={'projection': ccrs.PlateCarree()})
    add_basemap(ax)

    # ★ 灰色：India/China 内 slope 为 NaN 的格点
    draw_gray_insuf(ax, lat, lon, country_mask_int8, slope, s=18)

    lo2, la2 = np.meshgrid(lon, lat)
    valid    = ~np.isnan(slope_plot)
    if not np.any(valid):
        plt.close(fig); return
    vmax = np.nanpercentile(np.abs(slope_plot[valid]), 95)
    if vmax == 0: vmax = 1
    im = ax.pcolormesh(lo2, la2, slope_plot, cmap='RdBu_r',
                       vmin=-vmax, vmax=vmax,
                       transform=ccrs.PlateCarree(), zorder=2)
    if WORLD_SHP is not None:
        WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='dimgray',
                                transform=ccrs.PlateCarree(), zorder=5)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02, extend='both')
    cbar.set_label(unit, fontsize=FONT_LABEL)
    cbar.ax.tick_params(labelsize=FONT_TICK)
    add_gridlines(ax)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    plt.tight_layout()
    savefig_both(fig, output_path)


def plot_attribution_map(dominant, lat, lon, output_path, title='',
                          country_mask_int8=None):
    """
    归因地图。
    ★ v4：
      - 灰色 = India/China 内 dominant 为 NaN（数据不足）
      - 白色 = 非 India/China 区域
    """
    from matplotlib.offsetbox import (AnchoredOffsetbox, VPacker, HPacker,
                                       TextArea, DrawingArea)
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(12, 8),
                            subplot_kw={'projection': ccrs.PlateCarree()})
    add_basemap(ax)

    lo2, la2 = np.meshgrid(lon, lat)

    # ★ 灰色：India/China 内 dominant 为 NaN
    draw_gray_insuf(ax, lat, lon, country_mask_int8, dominant, s=18)

    dom_plot = apply_country_mask_to_field(dominant.astype(np.float64),
                                            country_mask_int8)

    cmap   = mcolors.ListedColormap([
        ATTRIB_COLORS['shared'],
        ATTRIB_COLORS['freq_dom'],
        ATTRIB_COLORS['int_dom'],
    ])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)

    ax.pcolormesh(lo2, la2, dom_plot,
                  cmap=cmap, norm=norm,
                  transform=ccrs.PlateCarree(),
                  zorder=2, alpha=0.7)

    if WORLD_SHP is not None:
        WORLD_SHP.boundary.plot(ax=ax, linewidth=1.0, color='#333333',
                                transform=ccrs.PlateCarree(), zorder=5)

    # 统计（仅 India/China 有值格点）
    n_sh = int(np.nansum(dom_plot == 0))
    n_f  = int(np.nansum(dom_plot == 1))
    n_i  = int(np.nansum(dom_plot == 2))

    def legend_row(color, label):
        box  = DrawingArea(18, 12, 0, 0)
        rect = Rectangle((1, 1), 14, 10,
                          facecolor=color, edgecolor='black',
                          linewidth=0.5, alpha=0.7)
        box.add_artist(rect)
        txt = TextArea(label,
                       textprops=dict(fontsize=FONT_LEGEND,
                                      family=plt.rcParams['font.family']))
        return HPacker(children=[box, txt], align='center', pad=0, sep=6)

    rows = [
        legend_row(ATTRIB_COLORS['shared'],   'Shared / Non-sig.'),
        legend_row(ATTRIB_COLORS['freq_dom'], 'f⁻-dominated'),
        legend_row(ATTRIB_COLORS['int_dom'],  'μ⁻-dominated'),
        legend_row(INVALID_GRAY, 'Insufficient data (< 80% valid)'),  # ★ v4
        TextArea('─' * 24,
                 textprops=dict(fontsize=FONT_LEGEND,
                                family=plt.rcParams['font.family'])),
        TextArea(f'Shared / Non-sig. : {n_sh}',
                 textprops=dict(fontsize=FONT_LEGEND,
                                family=plt.rcParams['font.family'])),
        TextArea(f'f⁻-dominated      : {n_f}',
                 textprops=dict(fontsize=FONT_LEGEND,
                                family=plt.rcParams['font.family'])),
        TextArea(f'μ⁻-dominated      : {n_i}',
                 textprops=dict(fontsize=FONT_LEGEND,
                                family=plt.rcParams['font.family'])),
    ]

    legend_box   = VPacker(children=rows, align='left', pad=0, sep=3)
    anchored_box = AnchoredOffsetbox(
        loc='lower right', child=legend_box,
        pad=0.35, borderpad=0.55, frameon=True,
        bbox_to_anchor=(0.995, 0.02),
        bbox_transform=ax.transAxes)
    anchored_box.patch.set_boxstyle('round,pad=0.35')
    anchored_box.patch.set_facecolor('white')
    anchored_box.patch.set_alpha(0.95)
    anchored_box.patch.set_edgecolor('gray')
    anchored_box.set_zorder(100)
    ax.add_artist(anchored_box)

    add_gridlines(ax)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    plt.tight_layout()
    savefig_both(fig, output_path)


def plot_seasonal_attribution_2x2(seasonal_caches, sky_type, lat, method_name='TsMK',
                                   country_mask_int8=None):
    """★ v4：灰色 = India/China 内数据不足。"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14),
                              subplot_kw={'projection': ccrs.PlateCarree()})
    axes  = axes.flatten()
    cmap  = mcolors.ListedColormap([ATTRIB_COLORS['shared'],
                                    ATTRIB_COLORS['freq_dom'],
                                    ATTRIB_COLORS['int_dom']])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)

    for idx, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[idx]
        if season not in seasonal_caches:
            ax.set_visible(False); continue
        cache = seasonal_caches[season]
        lon_  = cache['lon']
        fm    = cache['freq_mean']
        im_   = cache.get('intensity_mean', np.full_like(fm, np.nan))
        fs    = cache.get(f'freq_slope_{method_name.lower()}')
        is_   = cache.get(f'intensity_slope_{method_name.lower()}')
        if fs is None or is_ is None:
            ax.set_visible(False); continue

        _, _, dom = calculate_attribution(fm, im_, fs, is_)
        dom_plot  = apply_country_mask_to_field(dom.astype(np.float64),
                                                 country_mask_int8)

        add_basemap(ax)
        # ★ 灰色：India/China 内 dom 为 NaN
        draw_gray_insuf(ax, lat, lon_, country_mask_int8, dom, s=14)

        lo2, la2 = np.meshgrid(lon_, lat)
        ax.pcolormesh(lo2, la2, dom_plot, cmap=cmap, norm=norm,
                      transform=ccrs.PlateCarree(), zorder=2, alpha=0.7)
        if WORLD_SHP is not None:
            WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='#333333',
                                    transform=ccrs.PlateCarree(), zorder=5)
        add_gridlines(ax, fontsize=12)
        ax.set_title(season, fontsize=FONT_TITLE - 2, fontweight='bold', pad=4)

        n_sh = int(np.nansum(dom_plot == 0))
        n_f  = int(np.nansum(dom_plot == 1))
        n_i  = int(np.nansum(dom_plot == 2))
        ax.text(0.98, 0.02, f'Sh:{n_sh}  f⁻:{n_f}  μ⁻:{n_i}',
                transform=ax.transAxes, fontsize=FONT_STATS,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
                zorder=100)

    leg_els = [
        mpatches.Patch(facecolor=ATTRIB_COLORS['shared'],   edgecolor='black',
                       linewidth=0.5, alpha=0.7, label='Shared / Non-sig.'),
        mpatches.Patch(facecolor=ATTRIB_COLORS['freq_dom'], edgecolor='black',
                       linewidth=0.5, alpha=0.7, label='f⁻-dominated'),
        mpatches.Patch(facecolor=ATTRIB_COLORS['int_dom'],  edgecolor='black',
                       linewidth=0.5, alpha=0.7, label='μ⁻-dominated'),
        mpatches.Patch(facecolor=INVALID_GRAY, edgecolor='none',
                       label='Insufficient data (< 80% valid)'),      # ★ v4
    ]
    meth_disp = _METHOD_DISPLAY.get(method_name, method_name)
    sky_disp  = _SKY_DISPLAY.get(sky_type, sky_type)
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.04, right=0.96,
                        hspace=0.20, wspace=0.08)
    fig.suptitle(
        f'C⁻ Attribution (f⁻ vs μ⁻) by Season | {sky_disp} | {meth_disp}',
        fontsize=FONT_TITLE, fontweight='bold')
    fig.legend(handles=leg_els, loc='lower center', fontsize=FONT_LEGEND,
               ncol=4, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))

    odir  = os.path.join(OUTPUT_DIR, sky_type, 'attribution')
    os.makedirs(odir, exist_ok=True)
    opath = os.path.join(odir, f'attribution_seasonal_2x2_{method_name}.png')
    savefig_both(fig, opath)


def plot_seasonal_2x2(seasonal_caches, sky_type, method_name, lat,
                       var_type='contribution', country_mask_int8=None):
    """★ v4：灰色 = India/China 内数据不足。"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14),
                              subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()
    sky_disp  = _SKY_DISPLAY.get(sky_type, sky_type)
    meth_disp = _METHOD_DISPLAY.get(method_name, method_name)
    sym, unit = ('C⁻', 'W m⁻² decade⁻¹') if var_type == 'contribution' \
                else ('f⁻', 'decade⁻¹')

    for idx, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[idx]
        if season not in seasonal_caches:
            ax.set_visible(False); continue
        cache  = seasonal_caches[season]
        lon_   = cache['lon']
        mkey   = method_name.lower()
        slope  = cache[f'contrib_slope_{mkey}' if var_type == 'contribution'
                       else f'freq_slope_{mkey}']
        pvalue = cache[f'contrib_pvalue_{mkey}' if var_type == 'contribution'
                       else f'freq_pvalue_{mkey}']

        add_basemap(ax)
        # ★ 灰色：India/China 内 slope 为 NaN
        draw_gray_insuf(ax, lat, lon_, country_mask_int8, slope, s=14)

        lo2, la2     = np.meshgrid(lon_, lat)
        slope_decade = slope * 10
        in_mask = get_in_mask(country_mask_int8) if country_mask_int8 is not None \
                  else np.ones(slope.shape, dtype=bool)
        valid  = ~np.isnan(slope_decade) & in_mask
        sig    = (pvalue < SIG_LEVEL) & valid
        nonsig = (~sig) & valid
        pos    = slope_decade > 0; neg = slope_decade < 0
        sizes  = get_size_by_percentile(np.abs(slope_decade)) * 0.5

        for mask_, marker_, color_, fill_ in [
            (sig & pos,    '^', COLORS['trend_pos'], COLORS['trend_pos']),
            (sig & neg,    'v', COLORS['trend_neg'], COLORS['trend_neg']),
            (nonsig & pos, '^', COLORS['trend_pos'], 'none'),
            (nonsig & neg, 'v', COLORS['trend_neg'], 'none'),
        ]:
            if np.any(mask_):
                ax.scatter(lo2[mask_], la2[mask_], s=sizes[mask_],
                           marker=marker_, c=fill_, edgecolors=color_,
                           linewidths=0.2 if fill_ != 'none' else 0.6,
                           alpha=1.0 if fill_ != 'none' else 0.4,
                           transform=ccrs.PlateCarree(), zorder=10)

        if WORLD_SHP is not None:
            WORLD_SHP.boundary.plot(ax=ax, linewidth=0.8, color='dimgray',
                                    transform=ccrs.PlateCarree(), zorder=8)
        add_gridlines(ax, fontsize=12)
        ax.set_title(season, fontsize=FONT_TITLE - 2, fontweight='bold', pad=4)
        n_sp = int(np.sum(sig & pos)); n_sn = int(np.sum(sig & neg))
        ax.text(0.98, 0.02, f'+:{n_sp}  −:{n_sn}',
                transform=ax.transAxes, fontsize=FONT_STATS,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
                zorder=100)

    leg_els = [
        Line2D([0],[0], marker='^', color='w',
               markerfacecolor=COLORS['trend_pos'],
               markersize=10, markeredgecolor='black', markeredgewidth=0.5,
               label='Increasing (sig.)'),
        Line2D([0],[0], marker='v', color='w',
               markerfacecolor=COLORS['trend_neg'],
               markersize=10, markeredgecolor='black', markeredgewidth=0.5,
               label='Decreasing (sig.)'),
        Line2D([0],[0], marker='^', color='w', markerfacecolor='none',
               markersize=8, markeredgecolor='gray', markeredgewidth=1.0,
               label='Non-sig.'),
        mpatches.Patch(facecolor=INVALID_GRAY, edgecolor='none',
                       label='Insufficient data (< 80% valid)'),       # ★ v4
    ]
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.04, right=0.96,
                        hspace=0.20, wspace=0.08)
    fig.suptitle(f'{sym} Trend by Season | {sky_disp} | {meth_disp}\n(Unit: {unit})',
                 fontsize=FONT_TITLE, fontweight='bold')
    fig.legend(handles=leg_els, loc='lower center', fontsize=FONT_LEGEND,
               ncol=4, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))

    odir  = os.path.join(OUTPUT_DIR, sky_type, 'seasonal', method_name)
    os.makedirs(odir, exist_ok=True)
    opath = os.path.join(odir, f'{var_type}_trend_seasonal_2x2.png')
    savefig_both(fig, opath)


def plot_seasonal_timeseries_2x2(seasonal_caches, sky_type, matched_mask, lat,
                                  var_type='frequency'):
    """时间序列 2×2（无地图，不涉及灰色逻辑）。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes      = axes.flatten()
    sky_disp  = _SKY_DISPLAY.get(sky_type, sky_type)
    seasonal_csv_data = {}

    sym_map  = {'frequency': 'f⁻', 'intensity': 'μ⁻', 'contribution': 'C⁻'}
    sym      = sym_map.get(var_type, var_type)
    unit_map = {'frequency': '', 'intensity': 'W m⁻²', 'contribution': 'W m⁻²'}
    unit     = unit_map.get(var_type, '')

    for idx, season in enumerate(['DJF', 'MAM', 'JJA', 'SON']):
        ax = axes[idx]
        if season not in seasonal_caches:
            ax.set_visible(False); continue
        cache = seasonal_caches[season]
        years = cache['years']
        if var_type == 'frequency':
            data_ = cache['freq']
        elif var_type == 'intensity':
            data_ = cache.get('cond_intensity')
            if data_ is None:
                ax.set_visible(False); continue
        else:
            data_ = cache['contribution']

        china_ = calculate_regional_mean(data_, matched_mask, lat, 2)
        india_ = calculate_regional_mean(data_, matched_mask, lat, 1)
        resc   = _trend_worker_tsmk((0, 0, china_))
        resi   = _trend_worker_tsmk((0, 0, india_))
        csl, isl = resc[2], resi[2]
        seasonal_csv_data[season] = {'years': years, 'china': china_,
                                      'india': india_, 'china_slope': csl,
                                      'india_slope': isl}

        ax.plot(years, china_, 'o-', color=COLORS['china'], lw=2, ms=5, label='China')
        ax.plot(years, india_, 's-', color=COLORS['india'], lw=2, ms=5, label='India')
        if np.isfinite(csl):
            ax.plot(years, csl*(years - years[0]) + np.nanmean(china_),
                    '--', color=COLORS['china'], alpha=0.7, lw=1.5)
        if np.isfinite(isl):
            ax.plot(years, isl*(years - years[0]) + np.nanmean(india_),
                    '--', color=COLORS['india'], alpha=0.7, lw=1.5)

        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_xlim(years[0]-0.5, years[-1]+0.5)
        if var_type == 'frequency':
            ax.set_ylim(0.86, 1.02)
            ax.set_yticks(np.arange(0.86, 1.03, 0.02))
            ax.axhline(1.0, color='gray', ls=':', lw=1, alpha=0.5)
        else:
            all_ = np.concatenate([china_, india_])
            v_   = all_[np.isfinite(all_)]
            if len(v_) > 0:
                rng = max(v_.max()-v_.min(), abs(v_.max())*0.1, 1e-6)
                ax.set_ylim(v_.min()-0.2*rng, v_.max()+0.2*rng)
            ax.axhline(0, color='gray', ls=':', lw=1)

        ax.set_xlabel('Year', fontsize=FONT_LABEL - 2)
        ax.set_ylabel(f'{sym} ({unit})' if unit else sym, fontsize=FONT_LABEL - 2)
        ax.set_title(season, fontsize=FONT_TITLE - 2, fontweight='bold', pad=4)
        ax.tick_params(labelsize=FONT_TICK - 2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if np.isfinite(csl) and np.isfinite(isl):
            ax.text(0.98, 0.02,
                    f'China: {csl*10:.3f}/decade\nIndia: {isl*10:.3f}/decade',
                    transform=ax.transAxes, fontsize=FONT_STATS,
                    ha='right', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
                    zorder=100)

    leg_els = [
        Line2D([0],[0], marker='o', color=COLORS['china'], lw=2, ms=8, label='China'),
        Line2D([0],[0], marker='s', color=COLORS['india'], lw=2, ms=8, label='India'),
    ]
    name_map = {'frequency':    'Cooling Frequency (f⁻)',
                'intensity':    'ACE Conditional Intensity (μ⁻)',
                'contribution': 'ACE Contribution (C⁻)'}
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.08, right=0.96,
                        hspace=0.35, wspace=0.30)
    fig.suptitle(
        f'{name_map.get(var_type, var_type)} Seasonal Time Series | {sky_disp}',
        fontsize=FONT_TITLE, fontweight='bold', y=0.98)
    fig.legend(handles=leg_els, loc='upper center', fontsize=FONT_LEGEND,
               ncol=2, framealpha=0.95, bbox_to_anchor=(0.5, 0.92))

    ts_dir = os.path.join(OUTPUT_DIR, sky_type, 'timeseries')
    os.makedirs(ts_dir, exist_ok=True)
    opath  = os.path.join(ts_dir, f'{var_type}_timeseries_seasonal_2x2.png')
    savefig_both(fig, opath)
    save_seasonal_timeseries_to_csv(
        os.path.join(ts_dir, f'{var_type}_timeseries_seasonal.csv'),
        seasonal_csv_data, var_type)


def plot_time_series(years, china_data, india_data, var_name, unit, output_path,
                     china_slope=None, india_slope=None,
                     is_frequency=False, period_label=''):
    """单时间序列（无地图）。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, china_data, 'o-', color=COLORS['china'], lw=2, ms=6, label='China')
    ax.plot(years, india_data, 's-', color=COLORS['india'], lw=2, ms=6, label='India')
    if china_slope is not None and np.isfinite(china_slope):
        ax.plot(years, china_slope*(years-years[0])+np.nanmean(china_data),
                '--', color=COLORS['china'], alpha=0.7, lw=1.5)
    if india_slope is not None and np.isfinite(india_slope):
        ax.plot(years, india_slope*(years-years[0])+np.nanmean(india_data),
                '--', color=COLORS['india'], alpha=0.7, lw=1.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(years[0]-0.5, years[-1]+0.5)
    if is_frequency:
        ax.set_ylim(0.86, 1.02)
        ax.set_yticks(np.arange(0.86, 1.03, 0.02))
        ax.axhline(1.0, color='gray', ls=':', lw=1, alpha=0.5)
    else:
        all_ = np.concatenate([china_data, india_data])
        v_   = all_[np.isfinite(all_)]
        if len(v_) > 0:
            rng = max(v_.max()-v_.min(), abs(v_.max())*0.1, 1e-6)
            ax.set_ylim(v_.min()-0.2*rng, v_.max()+0.2*rng)
        ax.axhline(0, color='gray', ls=':', lw=1)
    ax.set_xlabel('Year', fontsize=FONT_LABEL)
    ax.set_ylabel(f'{var_name} ({unit})' if unit else var_name, fontsize=FONT_LABEL)
    title_ = f'{var_name} {period_label}'.strip() if period_label else var_name
    ax.set_title(f'{title_}: China vs India', fontsize=FONT_TITLE, fontweight='bold')
    ax.legend(loc='upper left', fontsize=FONT_LEGEND, framealpha=0.95)
    ax.tick_params(labelsize=FONT_TICK)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    cdt = china_slope*10 if (china_slope is not None and np.isfinite(china_slope)) else np.nan
    idt = india_slope*10 if (india_slope is not None and np.isfinite(india_slope)) else np.nan
    if np.isfinite(cdt) and np.isfinite(idt):
        ax.text(0.98, 0.02,
                f'Trend/decade — China: {cdt:.3f}  India: {idt:.3f}',
                transform=ax.transAxes, fontsize=FONT_STATS,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.9, edgecolor='gray'),
                zorder=100)
    plt.tight_layout()
    savefig_both(fig, output_path)

    csv_path = output_path.replace('.png', '.csv')
    save_timeseries_to_csv(csv_path, years, china_data, india_data,
                            china_slope, india_slope, var_name, period_label)


# ============================================================
# 绘图调度
# ============================================================
def plot_yearly_results(cache_data, sky_type, method_name, matched_mask, lat,
                         country_mask_int8=None):
    method_dir = os.path.join(OUTPUT_DIR, sky_type, 'yearly', method_name)
    os.makedirs(method_dir, exist_ok=True)
    lon      = cache_data['lon']
    mth      = method_name.lower()
    sky_disp = _SKY_DISPLAY.get(sky_type, sky_type)

    print(f"\n  绘图 {sky_type} yearly {method_name}...")

    plot_mean_map(cache_data['freq_mean'], lat, lon,
                  f'Cooling Frequency (f⁻) Mean | {sky_disp}',
                  'YlOrRd', 0, 1,
                  os.path.join(method_dir, 'freq_mean.png'),
                  extend='neither', unit='fraction',
                  country_mask_int8=country_mask_int8)

    plot_trend_map(cache_data[f'freq_slope_{mth}'],
                   cache_data[f'freq_pvalue_{mth}'],
                   lat, lon,
                   sci_title('f⁻', sky_type, method_name),
                   os.path.join(method_dir, 'freq_trend.png'),
                   unit='decade⁻¹', country_mask_int8=country_mask_int8)

    im_ = np.where(cache_data['freq_mean'] > MIN_FREQ_FOR_INTENSITY,
                   cache_data['intensity_mean'], np.nan)
    valid_im = ~np.isnan(im_)
    if np.any(valid_im):
        plot_mean_map(im_, lat, lon,
                      f'ACE Conditional Intensity (μ⁻) Mean | {sky_disp}',
                      'RdBu_r',
                      np.nanpercentile(im_[valid_im], 5),
                      np.nanpercentile(im_[valid_im], 95),
                      os.path.join(method_dir, 'intensity_mean.png'),
                      extend='both', unit='W m⁻²',
                      country_mask_int8=country_mask_int8)

    is_plot = np.where(cache_data['freq_mean'] > MIN_FREQ_FOR_INTENSITY,
                       cache_data[f'intensity_slope_{mth}'], np.nan)
    if np.any(~np.isnan(is_plot)):
        plot_intensity_trend_map(is_plot, lat, lon,
                                 sci_title('μ⁻', sky_type, method_name),
                                 os.path.join(method_dir, 'intensity_trend.png'),
                                 unit='W m⁻² decade⁻¹',
                                 country_mask_int8=country_mask_int8)

    cm_ = cache_data['contribution_mean']
    valid_cm = ~np.isnan(cm_)
    if np.any(valid_cm):
        plot_mean_map(cm_, lat, lon,
                      f'ACE Contribution (C⁻) Mean | {sky_disp}',
                      'RdBu_r',
                      np.nanpercentile(cm_[valid_cm], 5),
                      np.nanpercentile(cm_[valid_cm], 95),
                      os.path.join(method_dir, 'contribution_mean.png'),
                      extend='both', unit='W m⁻²',
                      country_mask_int8=country_mask_int8)

    plot_trend_map(cache_data[f'contrib_slope_{mth}'],
                   cache_data[f'contrib_pvalue_{mth}'],
                   lat, lon,
                   sci_title('C⁻', sky_type, method_name),
                   os.path.join(method_dir, 'contribution_trend.png'),
                   unit='W m⁻² decade⁻¹', country_mask_int8=country_mask_int8)


def plot_seasonal_results(cache_data, sky_type, method_name, season, lat,
                           country_mask_int8=None):
    method_dir = os.path.join(OUTPUT_DIR, sky_type, 'seasonal', method_name)
    os.makedirs(method_dir, exist_ok=True)
    lon = cache_data['lon']
    mth = method_name.lower()

    plot_trend_map(cache_data[f'freq_slope_{mth}'],
                   cache_data[f'freq_pvalue_{mth}'],
                   lat, lon,
                   sci_title('f⁻', sky_type, method_name, season=season),
                   os.path.join(method_dir, f'freq_trend_{season}.png'),
                   unit='decade⁻¹', country_mask_int8=country_mask_int8)

    plot_trend_map(cache_data[f'contrib_slope_{mth}'],
                   cache_data[f'contrib_pvalue_{mth}'],
                   lat, lon,
                   sci_title('C⁻', sky_type, method_name, season=season),
                   os.path.join(method_dir, f'contribution_trend_{season}.png'),
                   unit='W m⁻² decade⁻¹', country_mask_int8=country_mask_int8)


def plot_attribution_results(cache_data, sky_type, lat, country_mask_int8=None):
    attrib_dir = os.path.join(OUTPUT_DIR, sky_type, 'attribution')
    os.makedirs(attrib_dir, exist_ok=True)
    sky_disp   = _SKY_DISPLAY.get(sky_type, sky_type)
    plot_attribution_map(
        cache_data['dominant'], lat, cache_data['lon'],
        os.path.join(attrib_dir, 'attribution_yearly.png'),
        title=f'C⁻ Attribution: f⁻ vs μ⁻ Dominance | {sky_disp} | Annual',
        country_mask_int8=country_mask_int8)


def plot_timeseries_results(cache_data, sky_type, matched_mask, lat,
                             period_label='Annual'):
    ts_dir   = os.path.join(OUTPUT_DIR, sky_type, 'timeseries')
    os.makedirs(ts_dir, exist_ok=True)
    years    = cache_data['years']
    sky_disp = _SKY_DISPLAY.get(sky_type, sky_type)
    print(f"  时间序列 {sky_type} {period_label}...")

    china_freq = calculate_regional_mean(cache_data['freq'],         matched_mask, lat, 2)
    india_freq = calculate_regional_mean(cache_data['freq'],         matched_mask, lat, 1)
    china_cont = calculate_regional_mean(cache_data['contribution'], matched_mask, lat, 2)
    india_cont = calculate_regional_mean(cache_data['contribution'], matched_mask, lat, 1)

    rfc = _trend_worker_tsmk((0, 0, china_freq))
    rfi = _trend_worker_tsmk((0, 0, india_freq))
    rcc = _trend_worker_tsmk((0, 0, china_cont))
    rci = _trend_worker_tsmk((0, 0, india_cont))

    plot_time_series(years, china_freq, india_freq,
                     f'Cooling Frequency (f⁻) | {sky_disp}', '',
                     os.path.join(ts_dir, 'freq_timeseries_yearly.png'),
                     rfc[2], rfi[2], is_frequency=True, period_label=period_label)

    ci_ = cache_data.get('cond_intensity')
    if ci_ is not None:
        china_int = calculate_regional_mean(ci_, matched_mask, lat, 2)
        india_int = calculate_regional_mean(ci_, matched_mask, lat, 1)
        ric_ = _trend_worker_tsmk((0, 0, china_int))
        rii_ = _trend_worker_tsmk((0, 0, india_int))
        plot_time_series(years, china_int, india_int,
                         f'ACE Conditional Intensity (μ⁻) | {sky_disp}', 'W m⁻²',
                         os.path.join(ts_dir, 'intensity_timeseries_yearly.png'),
                         ric_[2], rii_[2], period_label=period_label)

    plot_time_series(years, china_cont, india_cont,
                     f'ACE Contribution (C⁻) | {sky_disp}', 'W m⁻²',
                     os.path.join(ts_dir, 'contribution_timeseries_yearly.png'),
                     rcc[2], rci[2], period_label=period_label)


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("023stepACEDecomposition.py  v4")
    print("  ★ 灰色 = India/China 内数据有效率 < 80% 的格点")
    print("  ★ 白色 = 非 India/China 区域（海洋 + 研究区外陆地）")
    print("  ★ PNG 300dpi + SVG 400dpi 双格式输出")
    print("=" * 70)

    if FORCE_RECALCULATE:
        print("\n强制重算，清除旧缓存...")
        cache_manager.clear_all_cache()

    for sky in ['clear', 'all']:
        for period in ['yearly', 'seasonal']:
            for method in ['TsMK', 'OLS']:
                os.makedirs(os.path.join(OUTPUT_DIR, sky, period, method), exist_ok=True)
        for sub in ['timeseries', 'attribution']:
            os.makedirs(os.path.join(OUTPUT_DIR, sky, sub), exist_ok=True)

    mask_legacy, mask_lat_l, mask_lon_l = load_country_mask()

    print("\n加载 ADRE 数据...")
    pristine_d = load_npz_data(os.path.join(DATA_DIR, 'adjpristineswup_monthly.npz'))
    clr_d      = load_npz_data(os.path.join(DATA_DIR, 'adjclrswup_monthly.npz'))
    all_d_raw  = load_npz_data(os.path.join(DATA_DIR, 'adjallswup_monthly.npz'))

    dates         = pristine_d['dates']
    lat           = pristine_d['lat']
    lon           = pristine_d['lon']
    adre_clr_full = pristine_d['data'] - clr_d['data']
    adre_all_full = pristine_d['data'] - all_d_raw['data']

    dates,     adre_clr_full = filter_date_range(dates,              adre_clr_full)
    dates_all, adre_all_full = filter_date_range(all_d_raw['dates'], adre_all_full)

    matched_mask     = match_mask_to_data(mask_legacy, mask_lat_l, mask_lon_l, lat, lon)
    # ★ v4：country_mask_int8 保留 1/2/0 编码（int8）
    country_mask_int8 = load_country_mask_on_grid(lat, lon)

    print(f"  日期范围: {dates[0]} ~ {dates[-1]}, {len(dates)} 月")

    for sky_type in ['clear', 'all']:
        print(f"\n{'='*60}\n  {sky_type}-sky\n{'='*60}")
        adre = adre_clr_full if sky_type == 'clear' else adre_all_full

        # ── 年度计算 ──
        print("\n  [年度] 计算 ACE 指标...")
        ace_ind, ace_int_arr = calculate_ace_indicators_monthly(adre)
        years, freq, cond_int, contrib = calculate_yearly_indicators(
            dates, adre, ace_ind, ace_int_arr)

        yearly_cache = {
            'years': years, 'lat': lat, 'lon': lon,
            'freq': freq,              'freq_mean':          np.nanmean(freq,     axis=0),
            'cond_intensity': cond_int, 'intensity_mean':    np.nanmean(cond_int, axis=0),
            'contribution': contrib,    'contribution_mean':  np.nanmean(contrib,  axis=0),
        }

        for mname, mkey in [('TsMK','tsmk'), ('OLS','ols')]:
            print(f"    趋势: {mname}...")
            fs,  fp,  _ = calculate_trend_grid_parallel(years, freq,     mkey)
            is_, ip_, _ = calculate_trend_grid_parallel(years, cond_int, mkey)
            cs,  cp,  _ = calculate_trend_grid_parallel(years, contrib,  mkey)
            yearly_cache.update({
                f'freq_slope_{mkey}':      fs,  f'freq_pvalue_{mkey}':      fp,
                f'intensity_slope_{mkey}': is_, f'intensity_pvalue_{mkey}': ip_,
                f'contrib_slope_{mkey}':   cs,  f'contrib_pvalue_{mkey}':   cp,
            })

        ft, it_, dom = calculate_attribution(
            yearly_cache['freq_mean'], yearly_cache['intensity_mean'],
            yearly_cache['freq_slope_tsmk'], yearly_cache['intensity_slope_tsmk'])
        yearly_cache.update({'freq_term': ft, 'intensity_term': it_, 'dominant': dom})
        cache_manager.save_cache(yearly_cache, sky_type, 'yearly')

        for mname in ['TsMK', 'OLS']:
            plot_yearly_results(yearly_cache, sky_type, mname, matched_mask, lat,
                                country_mask_int8=country_mask_int8)
        plot_attribution_results(yearly_cache, sky_type, lat,
                                 country_mask_int8=country_mask_int8)
        plot_timeseries_results(yearly_cache, sky_type, matched_mask, lat,
                                period_label='Annual')

        # ── 季节计算 ──
        print("\n  [季节] 计算...")
        seasonal_caches = {}
        for season in SEASONS:
            print(f"    {season}...")
            ace_ind, ace_int_arr = calculate_ace_indicators_monthly(adre)
            sy, sf, si_, sc = calculate_seasonal_indicators(
                dates, adre, ace_ind, ace_int_arr, season)
            if len(sy) < 5:
                print(f"      年份不足({len(sy)})，跳过"); continue

            sc_ = {
                'years': sy, 'lat': lat, 'lon': lon,
                'freq': sf,            'freq_mean':      np.nanmean(sf,  axis=0),
                'contribution': sc,
                'cond_intensity': si_, 'intensity_mean': np.nanmean(si_, axis=0),
            }
            for mname, mkey in [('TsMK','tsmk'), ('OLS','ols')]:
                fs, fp, _     = calculate_trend_grid_parallel(sy, sf,  mkey)
                cs, cp, _     = calculate_trend_grid_parallel(sy, sc,  mkey)
                is__, ip__, _ = calculate_trend_grid_parallel(sy, si_, mkey)
                sc_.update({
                    f'freq_slope_{mkey}':      fs,   f'freq_pvalue_{mkey}':      fp,
                    f'contrib_slope_{mkey}':   cs,   f'contrib_pvalue_{mkey}':   cp,
                    f'intensity_slope_{mkey}': is__, f'intensity_pvalue_{mkey}': ip__,
                })
            cache_manager.save_cache(sc_, sky_type, 'seasonal', season)
            seasonal_caches[season] = sc_
            for mname in ['TsMK', 'OLS']:
                plot_seasonal_results(sc_, sky_type, mname, season, lat,
                                      country_mask_int8=country_mask_int8)

        if len(seasonal_caches) >= 4:
            for mname in ['TsMK', 'OLS']:
                plot_seasonal_2x2(seasonal_caches, sky_type, mname, lat,
                                  'frequency',    country_mask_int8=country_mask_int8)
                plot_seasonal_2x2(seasonal_caches, sky_type, mname, lat,
                                  'contribution', country_mask_int8=country_mask_int8)
            for vt in ['frequency', 'intensity', 'contribution']:
                plot_seasonal_timeseries_2x2(seasonal_caches, sky_type,
                                             matched_mask, lat, vt)
            for mname in ['TsMK', 'OLS']:
                plot_seasonal_attribution_2x2(seasonal_caches, sky_type, lat, mname,
                                              country_mask_int8=country_mask_int8)

    print("\n" + "=" * 70)
    print(f"完成! 输出目录: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
