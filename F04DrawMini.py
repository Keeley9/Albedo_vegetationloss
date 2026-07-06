#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
065bstepDraw.py  v7 — Mini

五组核心图（交互项模型）：
  Fig01: Model fit comparison R0→R1→R2→R3 + ΔR² 柱状图
  Fig02: Observed vs fitted ACE scatter (grid-month scale)
  Fig03: Trend in ALB-path contribution (map + pyramid)
  Fig04: Trend in AOD contribution (map + pyramid)
  Fig05: Partial R² of ALB-related terms (map + pyramid)

★ v7 修改：
  - China/India 外格点白色（不填色）
  - 仅 India/China 内 <80% valid 标灰
  - Partial R² colorbar 0–1
  - zorder: 白色底=1, SHP边界=2, 坐标轴/经纬网格=3, 填色=4, 灰色=5, stat=6, cbar=7, title=8
  - 输出目录 065bDrawMini
  - PNG 300dpi + SVG 400dpi
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

import cmaps

# ============================================================
# 路径
# ============================================================
BASEINPUT  = "/work/home/keyue/albedo/aaaa_code/06Output/065aCalculate"
BASEOUTPUT = "/work/home/keyue/albedo/aaaa_code/06Output/065bDrawMini"
SHAPEFILE_PATH     = "/work/home/keyue/CAPE/data/世界国家.shp"
SHAPEFILE_PATH_ALT = "/work/home/keyue/albedo/data/世界国家.shp"

# ============================================================
# 配置
# ============================================================
VALIDITYFRAC   = 0.8
COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2
SOURCELIST     = ["LGHAP", "Merra2"]
SOURCETITLE    = {"LGHAP": "LGHAP", "Merra2": "MERRA-2"}

MODECONFIGS = [
    {"modename": "deseasonal_nofilter",       "modeltype": "deseasonal",
     "modelshort": "Deseasonal + Year FE",    "filterlabel": "Data validity filter"},
    {"modename": "rawMonthlyMonthFE_nofilter", "modeltype": "rawMonthlyMonthFE",
     "modelshort": "Raw + Month FE + Year FE","filterlabel": "Data validity filter"},
]

SKYDISPLAY  = {"clearsky": "Clear-sky", "allsky": "All-sky"}
INDIACOLOR  = "#61b3de"
CHINACOLOR  = "#e58084"
GRAYCOLOR   = "#b0b0b0"

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.size"]   = 16

FONTTITLE       = 20
FONTLABEL       = 18
FONTTICK        = 15
FONTLEGEND      = 15
FONTNOTE        = 15
FONTLEGENDINNER = 13
FONTNOTESMALL   = 12
CBARSHRINK      = 0.66
SUPTITLE_Y      = 0.985
SUBTITLE_Y      = 0.930
DPI_PNG         = 300
DPI_SVG         = 400

ALLOWEDSTEPS = [0.001,0.002,0.005,0.01,0.02,0.05,
                0.1,0.2,0.5,1,2,5,10,20,50,100,200,500]

# ── zorder 定义 ──────────────────────────────────────────────
ZO_CANVAS = 1   # 白色底
ZO_BORDER = 2   # SHP 边界
ZO_AXIS   = 3   # 坐标轴框/文字/经纬网格
ZO_FILL   = 4   # 填色格
ZO_GRAY   = 5   # 灰色格（<80% valid）
ZO_STAT   = 6   # stat box
ZO_CBAR   = 7   # colorbar（matplotlib 自动管理，此处仅概念）
ZO_TITLE  = 8   # title


# ============================================================
# 工具
# ============================================================
def neededcount(n):
    return int(np.ceil(float(n) * VALIDITYFRAC))

def compose_short_header(source, sky, cfg):
    return (f"{SKYDISPLAY[sky]} | {SOURCETITLE.get(source, source)} | "
            f"{cfg['modelshort']} | {cfg['filterlabel']}")

def pick_shapefile_path():
    for p in [SHAPEFILE_PATH, SHAPEFILE_PATH_ALT]:
        if os.path.exists(p): return p
    return None

def savefig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI_PNG, bbox_inches="tight")
    svg = os.path.splitext(path)[0] + ".svg"
    fig.savefig(svg, dpi=DPI_SVG, bbox_inches="tight", format="svg")
    plt.close(fig)
    print(f"  \u2192 {os.path.basename(path)}  +  .svg")


# ============================================================
# colorbar 工具（不修改逻辑，保留原版）
# ============================================================
def choose_step(vref, ntarget=3):
    ideal = float(vref) / float(ntarget)
    return min(ALLOWEDSTEPS, key=lambda x: abs(x - ideal))

def choose_step_ceil(vref, ntarget=3):
    ideal = float(vref) / float(ntarget)
    cands = [x for x in ALLOWEDSTEPS if x >= ideal]
    return cands[0] if cands else ALLOWEDSTEPS[-1]

def format_ticklabels(ticks, step):
    if step < 0.01:  return [f"{t:.3f}" for t in ticks]
    elif step < 0.1: return [f"{t:.2f}" for t in ticks]
    elif step < 1:   return [f"{t:.2f}" for t in ticks]
    else:            return [f"{t:.1f}" for t in ticks]

def get_discrete_cbar_params(data, ntarget=3, nbins=12, qref=90, ensurecover=True):
    arr   = np.asarray(data, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0: vref = 1.0
    else:
        vref = float(np.nanpercentile(np.abs(valid), qref))
        if (not np.isfinite(vref)) or vref <= 0:
            vref = max(float(np.nanmax(np.abs(valid))) if valid.size > 0 else 1.0, 1.0)
    majorstep   = choose_step_ceil(vref, ntarget) if ensurecover else choose_step(vref, ntarget)
    vmax        = float(ntarget * majorstep)
    boundaries  = np.linspace(-vmax, vmax, nbins + 1)
    majorticks  = np.arange(-vmax, vmax + majorstep * 0.5, majorstep)
    majorlabels = format_ticklabels(majorticks, majorstep)
    minorstep   = majorstep / 2.0
    minorticks  = np.arange(-vmax, vmax + minorstep * 0.5, minorstep)
    minorticks  = np.array([t for t in minorticks if np.min(np.abs(majorticks - t)) > 1e-12])
    colors = cmaps.cmp_b2r(np.linspace(0, 1, nbins))
    cmap   = mcolors.ListedColormap(colors)
    norm   = mcolors.BoundaryNorm(boundaries, cmap.N, clip=False)
    return {"cmap": cmap, "norm": norm, "boundaries": boundaries,
            "majorticks": majorticks, "minorticks": minorticks,
            "majorlabels": majorlabels, "vmax": vmax, "majorstep": majorstep}

def get_ratio_cbar_params():
    """R² [0, 1] YlOrRd"""
    majorticks  = np.arange(0.0, 1.0 + 0.2, 0.2)
    majorlabels = [f"{t:.1f}" for t in majorticks]
    minorticks  = np.arange(0.0, 1.0 + 0.1, 0.1)
    minorticks  = np.array([t for t in minorticks if np.min(np.abs(majorticks - t)) > 1e-12])
    boundaries  = np.linspace(0.0, 1.0, 11)
    colors = plt.cm.YlOrRd(np.linspace(0, 1, 10))
    cmap   = mcolors.ListedColormap(colors)
    norm   = mcolors.BoundaryNorm(boundaries, cmap.N, clip=True)
    return {"cmap": cmap, "norm": norm, "boundaries": boundaries,
            "majorticks": majorticks, "minorticks": minorticks,
            "majorlabels": majorlabels, "vmax": 1.0, "majorstep": 0.2}

def get_partial_r2_cbar_params_fixed():
    """★ Partial R² 固定 [0, 1]，YlGnBu 色阶"""
    majorticks  = np.arange(0.0, 1.0 + 0.2, 0.2)
    majorlabels = [f"{t:.1f}" for t in majorticks]
    minorticks  = np.arange(0.0, 1.0 + 0.1, 0.1)
    minorticks  = np.array([t for t in minorticks if np.min(np.abs(majorticks - t)) > 1e-12])
    boundaries  = np.linspace(0.0, 1.0, 11)
    colors = plt.cm.YlGnBu(np.linspace(0.08, 0.92, 10))
    cmap   = mcolors.ListedColormap(colors)
    norm   = mcolors.BoundaryNorm(boundaries, cmap.N, clip=True)
    return {"cmap": cmap, "norm": norm, "boundaries": boundaries,
            "majorticks": majorticks, "minorticks": minorticks,
            "majorlabels": majorlabels, "vmax": 1.0, "majorstep": 0.2}

def get_delta_r2_cbar_params(data, ntarget=4, nbins=10):
    arr   = np.asarray(data, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0: vmax = 0.2
    else:
        vmax = float(np.nanpercentile(valid, 95))
        if (not np.isfinite(vmax)) or vmax <= 0: vmax = 0.2
        vmax = max(vmax, 0.01)
    majorstep   = choose_step_ceil(vmax, ntarget)
    vmaxadj     = float(ntarget * majorstep)
    boundaries  = np.linspace(0.0, vmaxadj, nbins + 1)
    majorticks  = np.arange(0.0, vmaxadj + majorstep * 0.5, majorstep)
    majorlabels = format_ticklabels(majorticks, majorstep)
    minorstep   = majorstep / 2.0
    minorticks  = np.arange(0.0, vmaxadj + minorstep * 0.5, minorstep)
    minorticks  = np.array([t for t in minorticks if np.min(np.abs(majorticks - t)) > 1e-12])
    colors = plt.cm.Blues(np.linspace(0.08, 0.92, nbins))
    cmap   = mcolors.ListedColormap(colors)
    norm   = mcolors.BoundaryNorm(boundaries, cmap.N, clip=True)
    return {"cmap": cmap, "norm": norm, "boundaries": boundaries,
            "majorticks": majorticks, "minorticks": minorticks,
            "majorlabels": majorlabels, "vmax": vmaxadj, "majorstep": majorstep}


# ============================================================
# shapefile / map
# ============================================================
SHAPEGEOMCACHE = {}
def get_shapefile_geometries(shppath):
    if shppath is None: return []
    if shppath not in SHAPEGEOMCACHE:
        try:    SHAPEGEOMCACHE[shppath] = list(Reader(shppath).geometries())
        except: SHAPEGEOMCACHE[shppath] = []
    return SHAPEGEOMCACHE[shppath]


def setup_map(ax, shppath, lat, lon):
    """★ v7 zorder：白色底=1，SHP=2，坐标轴/网格=3"""
    latmin = float(np.min(lat)) - 0.5; latmax = float(np.max(lat)) + 0.5
    lonmin = float(np.min(lon)) - 0.5; lonmax = float(np.max(lon)) + 0.5
    ax.set_extent([lonmin, lonmax, latmin, latmax], crs=ccrs.PlateCarree())
    ax.set_facecolor("white")  # ZO_CANVAS=1

    # SHP 边界 zorder=ZO_BORDER=2
    if shppath and os.path.exists(shppath):
        geoms = get_shapefile_geometries(shppath)
        if geoms:
            ax.add_geometries(geoms, ccrs.PlateCarree(),
                              facecolor="white", edgecolor="black",
                              linewidth=0.6, zorder=ZO_BORDER)
        else:
            ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=ZO_BORDER)
            ax.coastlines(linewidth=0.5, zorder=ZO_BORDER)
    else:
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=ZO_BORDER)
        ax.coastlines(linewidth=0.5, zorder=ZO_BORDER)

    # 坐标轴 / 经纬网格 zorder=ZO_AXIS=3
    xt = np.arange(np.ceil(lonmin / 10) * 10, lonmax + 1, 10)
    yt = np.arange(np.ceil(latmin / 10) * 10, latmax + 1, 10)
    ax.set_xticks(xt, crs=ccrs.PlateCarree())
    ax.set_yticks(yt, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=FONTTICK)
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                      linewidth=0.4, color="gray", alpha=0.5,
                      linestyle="--", zorder=ZO_AXIS)
    gl.xlocator = mticker.FixedLocator(xt.tolist())
    gl.ylocator = mticker.FixedLocator(yt.tolist())


def draw_gray_insuf(ax, lat, lon, countrymask, graymask):
    """★ 仅在 India/China 内标注 <80% valid 的灰色格点"""
    lo2, la2 = np.meshgrid(lon, lat)
    in_country = np.isin(countrymask, [COUNTRYIDINDIA, COUNTRYIDCHINA])
    insuf = in_country & graymask
    handles = []
    if np.any(insuf):
        ax.scatter(lo2[insuf], la2[insuf], c=GRAYCOLOR, s=16, marker="s",
                   edgecolors="none", transform=ccrs.PlateCarree(),
                   zorder=ZO_GRAY, rasterized=True)
        handles.append(Patch(facecolor=GRAYCOLOR, edgecolor="gray",
                             linewidth=0.7, label="< 80% valid months"))
    return handles


def mask_outside_country(field, countrymask):
    """★ China/India 外的格点置 NaN → 白色"""
    out = np.asarray(field, dtype=np.float64).copy()
    outside = ~np.isin(countrymask, [COUNTRYIDINDIA, COUNTRYIDCHINA])
    out[outside] = np.nan
    return out.astype(np.float32)


def add_map_subtitle(ax, subtitle):
    if not subtitle: return
    ax.text(0.985, 0.015, subtitle, transform=ax.transAxes,
            fontsize=FONTNOTESMALL, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      alpha=0.85, edgecolor="gray", linewidth=0.8),
            zorder=ZO_STAT)


def add_country_stat_box(ax, field, lat, countrymask, label="Mean"):
    """右下角国家统计框 zorder=ZO_STAT"""
    lines = []
    for cid, cn in [(COUNTRYIDINDIA,"India"),(COUNTRYIDCHINA,"China")]:
        sel = (countrymask == cid) & np.isfinite(field)
        ii, jj = np.where(sel)
        if not len(ii): continue
        v = field[ii, jj].astype(np.float64)
        w = np.cos(np.deg2rad(lat[ii]))
        wm = float(np.sum(v * w) / np.sum(w))
        lines.append(f"{cn}: {label}={wm:+.4f}  n={len(v)}")
    if lines:
        ax.text(0.02, 0.02, "\n".join(lines), transform=ax.transAxes,
                fontsize=FONTNOTESMALL, va="bottom", ha="left",
                family="DejaVu Serif",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          alpha=0.92, edgecolor="#888", linewidth=0.8),
                zorder=ZO_STAT)


def set_fig_titles(fig, title, subtitle, third_line=None):
    fig.suptitle(title, fontsize=FONTTITLE, fontweight="bold", y=SUPTITLE_Y,
                 zorder=ZO_TITLE)
    if subtitle:
        fig.text(0.5, SUBTITLE_Y, subtitle,
                 fontsize=FONTNOTE, ha="center", va="top", zorder=ZO_TITLE)
    if third_line:
        fig.text(0.5, SUBTITLE_Y - 0.040, third_line,
                 fontsize=FONTNOTESMALL, ha="center", va="top", zorder=ZO_TITLE)


# ============================================================
# 通用 colorbar 渲染
# ============================================================
def _render_cbar(fig, im, ax, info, unit, extend="both"):
    cb = plt.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.06, shrink=CBARSHRINK,
                      ticks=info["majorticks"],
                      boundaries=info["boundaries"],
                      spacing="proportional", extend=extend)
    cb.set_label(unit, fontsize=FONTLABEL)
    cb.ax.set_xticklabels(info["majorlabels"])
    cb.ax.tick_params(which="major", labelsize=FONTTICK, length=6, width=0.8)
    cb.ax.xaxis.set_minor_locator(FixedLocator(info["minorticks"]))
    cb.ax.tick_params(which="minor", length=4, width=0.8)
    return cb


# ============================================================
# 统计
# ============================================================
def get_summary_value(summarydf, metricid, country, column):
    sub = summarydf[(summarydf["metricid"] == metricid) & (summarydf["country"] == country)]
    return sub.iloc[0][column] if len(sub) > 0 else np.nan

def weighted_country_monthly_mean(cube, countrymask, lat, countryid):
    ntime = cube.shape[0]
    total = int(np.sum(countrymask == countryid))
    out   = np.full(ntime, np.nan, dtype=np.float64)
    ii, jj = np.where(countrymask == countryid)
    wts = np.cos(np.deg2rad(lat[ii]))
    for t in range(ntime):
        vals = cube[t, ii, jj]; valid = np.isfinite(vals)
        if valid.sum() >= neededcount(total):
            out[t] = np.sum(vals[valid] * wts[valid]) / np.sum(wts[valid])
    return out

def sample_country_points(yobs, yfit, countrymask, cid, maxpoints=30000, seed=0):
    sp = (countrymask == cid)
    obs1 = yobs[:, sp].ravel(); fit1 = yfit[:, sp].ravel()
    valid = np.isfinite(obs1) & np.isfinite(fit1)
    obs1 = obs1[valid]; fit1 = fit1[valid]
    if len(obs1) > maxpoints:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(obs1), size=maxpoints, replace=False)
        obs1 = obs1[idx]; fit1 = fit1[idx]
    return obs1, fit1

def extract_country_values(field2d, countrymask, cid):
    mask = (countrymask == cid) & np.isfinite(field2d)
    return field2d[mask].astype(np.float64)

def country_weighted_mean(field, lat, countrymask, cid):
    sel = (countrymask == cid) & np.isfinite(field)
    ii, jj = np.where(sel)
    if not len(ii): return np.nan
    w = np.cos(np.deg2rad(lat[ii])); v = field[ii, jj].astype(np.float64)
    return float(np.sum(v * w) / np.sum(w))


# ============================================================
# Partial R² 计算
# ============================================================
def compute_partial_r2(r2_full, r2_reduced):
    f = np.asarray(r2_full,    dtype=np.float64)
    r = np.asarray(r2_reduced, dtype=np.float64)
    valid = np.isfinite(f) & np.isfinite(r) & (r < 1.0)
    out   = np.full_like(f, np.nan)
    out[valid] = 1.0 - (1.0 - f[valid]) / (1.0 - r[valid])
    out = np.where(np.isfinite(out), np.clip(out, 0.0, 1.0), np.nan)
    return out.astype(np.float32)


# ============================================================
# Fig01：Model fit comparison R0→R1→R2→R3
# ============================================================
def plot_fig01_r2_bars(summarydf, outpng, subtitle):
    model_keys = [
        ("RestrictedR2_R0", "R0\n(FE only)"),
        ("RestrictedR2_R1", "R1\n(AOD + FE)"),
        ("RestrictedR2_R2", "R2\n(ALB + AOD + FE)"),
        ("FullModelR2",     "R3 / Full\n(+ Interaction)"),
    ]
    delta_keys = [
        ("DeltaR2_ALBAdded",         "\u0394R\u00b2\nALB added\n(R2 \u2212 R1)"),
        ("DeltaR2_InteractionAdded", "\u0394R\u00b2\nInteraction\n(R3 \u2212 R2)"),
    ]
    india_r2  = [get_summary_value(summarydf, k, "India", "areaweightedmean") for k, _ in model_keys]
    china_r2  = [get_summary_value(summarydf, k, "China", "areaweightedmean") for k, _ in model_keys]
    india_dr2 = [get_summary_value(summarydf, k, "India", "areaweightedmean") for k, _ in delta_keys]
    china_dr2 = [get_summary_value(summarydf, k, "China", "areaweightedmean") for k, _ in delta_keys]

    fig = plt.figure(figsize=(18.0, 8.6))
    gs  = fig.add_gridspec(1, 2, width_ratios=[4, 2],
                           left=0.06, right=0.98, bottom=0.13, top=0.83, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1])

    x1 = np.arange(len(model_keys), dtype=np.float64)
    x2 = np.arange(len(delta_keys), dtype=np.float64)
    width = 0.32

    b1i = ax1.bar(x1 - width/2, india_r2, width=width,
                  color=INDIACOLOR, edgecolor="black", lw=0.9, zorder=3, label="India")
    b1c = ax1.bar(x1 + width/2, china_r2, width=width,
                  color=CHINACOLOR, edgecolor="black", lw=0.9, zorder=3, label="China")
    for bars, vals in [(b1i, india_r2), (b1c, china_r2)]:
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x()+b.get_width()/2, v+0.006,
                         f"{v:.3f}", ha="center", va="bottom", fontsize=11, zorder=8)

    for xi in range(1, len(india_r2)):
        iv, iv_p = india_r2[xi], india_r2[xi-1]
        if np.isfinite(iv) and np.isfinite(iv_p):
            d = iv - iv_p; s = "+" if d >= 0 else ""
            ax1.text(xi - width/2 - 0.01, max(iv, iv_p) + 0.052,
                     f"India {s}{d:.3f}", fontsize=9.5, color=INDIACOLOR,
                     ha="right", va="bottom", zorder=10)
    for xi in range(1, len(china_r2)):
        cv, cv_p = china_r2[xi], china_r2[xi-1]
        if np.isfinite(cv) and np.isfinite(cv_p):
            d = cv - cv_p; s = "+" if d >= 0 else ""
            ax1.text(xi + width/2 - 0.01, max(cv, cv_p) + 0.048,
                     f"China {s}{d:.3f}", fontsize=9.5, color=CHINACOLOR,
                     ha="left", va="bottom", zorder=10)

    ax1.plot(x1 - width/2, [v if np.isfinite(v) else np.nan for v in india_r2],
             color=INDIACOLOR, lw=1.5, ls="--", marker="o", ms=5, zorder=5)
    ax1.plot(x1 + width/2, [v if np.isfinite(v) else np.nan for v in china_r2],
             color=CHINACOLOR, lw=1.5, ls="--", marker="s", ms=5, zorder=5)

    ax1.set_xticks(x1); ax1.set_xticklabels([l for _,l in model_keys], fontsize=13)
    ax1.set_ylabel("Area-weighted mean R\u00b2", fontsize=FONTLABEL)
    ax1.set_ylim(0.0, 1.18); ax1.grid(True, axis="y", alpha=0.22, zorder=0)
    ax1.tick_params(labelsize=FONTTICK)
    ax1.legend(loc="upper left", fontsize=FONTLEGEND, framealpha=0.92).set_zorder(20)
    ax1.set_title("Model R\u00b2 by specification", fontsize=17, fontweight="bold")

    b2i = ax2.bar(x2 - width/2, india_dr2, width=width,
                  color=INDIACOLOR, edgecolor="black", lw=0.9, zorder=3, label="India")
    b2c = ax2.bar(x2 + width/2, china_dr2, width=width,
                  color=CHINACOLOR, edgecolor="black", lw=0.9, zorder=3, label="China")
    all_dr2  = [v for v in india_dr2 + china_dr2 if np.isfinite(v)]
    ymax_dr2 = max(max(all_dr2) * 1.38, 0.05) if all_dr2 else 0.2
    for bars, vals in [(b2i, india_dr2), (b2c, china_dr2)]:
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(b.get_x()+b.get_width()/2, v+ymax_dr2*0.03,
                         f"{v:.3f}", ha="center", va="bottom", fontsize=12, zorder=8)
    ax2.axhline(0.0, color="black", lw=1.0, zorder=4)
    ax2.set_xticks(x2); ax2.set_xticklabels([l for _,l in delta_keys], fontsize=12)
    ax2.set_ylabel("\u0394R\u00b2 (incremental gain)", fontsize=FONTLABEL)
    ax2.set_ylim(0.0, ymax_dr2); ax2.grid(True, axis="y", alpha=0.22, zorder=0)
    ax2.tick_params(labelsize=FONTTICK)
    ax2.legend(loc="upper right", fontsize=FONTLEGEND, framealpha=0.92).set_zorder(20)
    ax2.set_title("Incremental R\u00b2 gain", fontsize=17, fontweight="bold")

    set_fig_titles(fig,
        "Model fit comparison: R0 (FE only) \u2192 R1 (+ AOD) \u2192 R2 (+ ALB) \u2192 R3 (+ Interaction)",
        subtitle)
    savefig(fig, outpng)


# ============================================================
# Fig02：Observed vs fitted scatter
# ============================================================
def plot_fig02_scatter(fitdict, outpng, subtitle, modeltype):
    yobs = np.asarray(fitdict["yobs"], dtype=np.float64)
    yfit = np.asarray(fitdict["yfit"], dtype=np.float64)
    cm   = np.asarray(fitdict["countrymask"], dtype=np.int16)

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 7.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.11, top=0.80, wspace=0.14)

    for ax, cid, cname, color, seed in zip(
            axes, [COUNTRYIDINDIA, COUNTRYIDCHINA],
            ["India", "China"], [INDIACOLOR, CHINACOLOR], [0, 1]):
        obs1, fit1 = sample_country_points(yobs, yfit, cm, cid, 30000, seed)
        if obs1.size > 0:
            xymin = float(min(np.nanmin(obs1), np.nanmin(fit1)))
            xymax = float(max(np.nanmax(obs1), np.nanmax(fit1)))
        else: xymin, xymax = -1.0, 1.0
        ax.scatter(obs1, fit1, s=9, color=color, alpha=0.22, edgecolor="none", zorder=2)
        ax.plot([xymin, xymax], [xymin, xymax], "k--", lw=1.2, zorder=4)
        ax.set_xlim(xymin, xymax); ax.set_ylim(xymin, xymax)
        corr = np.corrcoef(obs1, fit1)[0,1] if obs1.size >= 2 else np.nan
        rmse = np.sqrt(np.mean((fit1-obs1)**2)) if obs1.size > 0 else np.nan
        bias = np.mean(fit1-obs1) if obs1.size > 0 else np.nan
        ax.set_title(cname, fontsize=17, fontweight="bold")
        ax.set_xlabel("Observed ACE term", fontsize=FONTLABEL)
        ax.grid(True, alpha=0.20, zorder=0); ax.tick_params(labelsize=FONTTICK)
        note = f"r = {corr:.2f}\nRMSE = {rmse:.3f}\nBias = {bias:.3f}"
        ax.text(0.03, 0.97, note, transform=ax.transAxes,
                ha="left", va="top", fontsize=FONTNOTESMALL,
                bbox=dict(boxstyle="round", facecolor="white",
                          alpha=0.88, edgecolor="gray"), zorder=20)
    axes[0].set_ylabel("Fitted ACE term", fontsize=FONTLABEL)
    third = ("ACE term denotes monthly anomalies (deseasonal specification)"
             if modeltype == "deseasonal" else None)
    set_fig_titles(fig, "Observed vs fitted ACE at grid-month scale", subtitle, third)
    savefig(fig, outpng)


# ============================================================
# 通用地图绘制（★ v7：mask outside country → NaN → 白色）
# ============================================================
def plot_symmetric_map(field_raw, lon, lat, title, unit, outpng,
                       shppath, countrymask, graymask, subtitle):
    """对称 colorbar 地图，China/India 外白色"""
    field = mask_outside_country(field_raw, countrymask)
    info  = get_discrete_cbar_params(field, ntarget=3, nbins=12, qref=90, ensurecover=True)
    lo2, la2 = np.meshgrid(lon, lat)

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 8.8),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(top=0.93, bottom=0.04, left=0.04, right=0.98)
    setup_map(ax, shppath, lat, lon)

    cmap_use = info["cmap"].copy(); cmap_use.set_bad(color="none")
    im = ax.pcolormesh(lo2, la2, field, transform=ccrs.PlateCarree(),
                       cmap=cmap_use, norm=info["norm"],
                       shading="auto", zorder=ZO_FILL)

    handles = draw_gray_insuf(ax, lat, lon, countrymask, graymask)
    if handles:
        ax.legend(handles=handles, loc="upper left",
                  fontsize=FONTLEGENDINNER, framealpha=0.92).set_zorder(ZO_STAT)

    _render_cbar(fig, im, ax, info, unit, extend="both")
    add_country_stat_box(ax, field_raw, lat, countrymask)
    ax.set_title(title, fontsize=FONTTITLE, fontweight="bold", pad=8)
    add_map_subtitle(ax, subtitle)
    savefig(fig, outpng)
    return info


def plot_positive_map(field_raw, lon, lat, title, unit, outpng,
                      shppath, countrymask, graymask, subtitle, info):
    """正值地图 [0, vmax]，China/India 外白色"""
    field = mask_outside_country(field_raw, countrymask)
    lo2, la2 = np.meshgrid(lon, lat)

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 8.8),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(top=0.93, bottom=0.04, left=0.04, right=0.98)
    setup_map(ax, shppath, lat, lon)

    cmap_use = info["cmap"].copy(); cmap_use.set_bad(color="none")
    im = ax.pcolormesh(lo2, la2,
                       np.clip(np.where(np.isfinite(field), field, np.nan), 0, info["vmax"]),
                       transform=ccrs.PlateCarree(),
                       cmap=cmap_use, norm=info["norm"],
                       shading="auto", zorder=ZO_FILL)

    handles = draw_gray_insuf(ax, lat, lon, countrymask, graymask)
    if handles:
        ax.legend(handles=handles, loc="upper left",
                  fontsize=FONTLEGENDINNER, framealpha=0.92).set_zorder(ZO_STAT)

    cb = plt.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.06, shrink=CBARSHRINK,
                      ticks=info["majorticks"], boundaries=info["boundaries"],
                      spacing="proportional", extend="neither")
    cb.set_label(unit, fontsize=FONTLABEL)
    cb.ax.set_xticklabels(info["majorlabels"])
    cb.ax.tick_params(which="major", labelsize=FONTTICK, length=6, width=0.8)
    cb.ax.xaxis.set_minor_locator(FixedLocator(info["minorticks"]))
    cb.ax.tick_params(which="minor", length=4, width=0.8)

    add_country_stat_box(ax, field_raw, lat, countrymask)
    ax.set_title(title, fontsize=FONTTITLE, fontweight="bold", pad=8)
    add_map_subtitle(ax, subtitle)
    savefig(fig, outpng)


# ============================================================
# 金字塔
# ============================================================
def _pyramid_bins_from_cbar(cbar_info):
    vmax = float(cbar_info["vmax"]); step = float(cbar_info["majorstep"])
    breaks = np.arange(-vmax, vmax + step * 0.5, step)
    inner = breaks[(breaks > -vmax + step * 0.1) & (breaks < vmax - step * 0.1)]
    if inner.size > 6:
        idx = np.round(np.linspace(0, inner.size-1, 5)).astype(int)
        inner = inner[idx]
    breaks_use = np.unique(np.round(np.concatenate([[-vmax], inner, [vmax]]), 10))
    def fmt(v):
        if abs(step) < 0.01:  return f"{v:.3f}"
        elif abs(step) < 0.1: return f"{v:.2f}"
        elif abs(step) < 1:   return f"{v:.2f}"
        else:                  return f"{v:.1f}"
    labels = [f"<{fmt(breaks_use[0])}"]
    for k in range(len(breaks_use)-1):
        labels.append(f"[{fmt(breaks_use[k])}, {fmt(breaks_use[k+1])})")
    labels[-1] = labels[-1].replace(")", "]")
    labels.append(f">{fmt(breaks_use[-1])}")
    ext = np.concatenate([[breaks_use[0]-(breaks_use[1]-breaks_use[0])/2],
                          breaks_use,
                          [breaks_use[-1]+(breaks_use[-1]-breaks_use[-2])/2]])
    centers = np.array([(ext[k]+ext[k+1])/2 for k in range(len(ext)-1)])
    height  = float((breaks_use[1]-breaks_use[0]) * 0.82)
    return {"breaks": breaks_use, "labels": labels, "centers": centers,
            "height": height, "step": step}

def _pyramid_bins_positive(cbar_info):
    vmax = float(cbar_info["vmax"]); step = float(cbar_info["majorstep"])
    breaks = np.arange(0, vmax + step * 0.5, step)
    breaks = np.unique(np.round(breaks, 10))
    if len(breaks) < 2: breaks = np.array([0, vmax])
    def fmt(v):
        if abs(step) < 0.01:  return f"{v:.3f}"
        elif abs(step) < 0.1: return f"{v:.2f}"
        elif abs(step) < 1:   return f"{v:.2f}"
        else:                  return f"{v:.1f}"
    labels = [f"<{fmt(breaks[0])}"]
    for k in range(len(breaks)-1):
        labels.append(f"[{fmt(breaks[k])}, {fmt(breaks[k+1])})")
    labels[-1] = labels[-1].replace(")", "]")
    labels.append(f">{fmt(breaks[-1])}")
    ext = np.concatenate([[max(0, breaks[0]-(breaks[1]-breaks[0])/2)],
                          breaks,
                          [breaks[-1]+(breaks[-1]-breaks[-2])/2]])
    centers = np.array([(ext[k]+ext[k+1])/2 for k in range(len(ext)-1)])
    height  = float((breaks[1]-breaks[0]) * 0.82) if len(breaks) >= 2 else 0.05
    return {"breaks": breaks, "labels": labels, "centers": centers,
            "height": height, "step": step}

def _histshare(values, breaks):
    values = values[np.isfinite(values)]; n = values.size
    if n == 0: return np.zeros(len(breaks)+1)
    counts = np.zeros(len(breaks)+1, dtype=np.int64)
    counts[0] = int(np.sum(values < breaks[0]))
    for k in range(len(breaks)-1):
        if k < len(breaks)-2:
            counts[k+1] = int(np.sum((values >= breaks[k]) & (values < breaks[k+1])))
        else:
            counts[k+1] = int(np.sum((values >= breaks[k]) & (values <= breaks[k+1])))
    counts[-1] = int(np.sum(values > breaks[-1]))
    return counts.astype(np.float64) / float(n) * 100.0


def plot_pyramid(field, countrymask, title, ylabel, outpng, subtitle,
                 cbar_info, positive_only=False):
    scheme = _pyramid_bins_positive(cbar_info) if positive_only else _pyramid_bins_from_cbar(cbar_info)
    breaks = scheme["breaks"]; labels = scheme["labels"]
    centers = scheme["centers"]; height = scheme["height"]; step = scheme["step"]

    vi = extract_country_values(field, countrymask, COUNTRYIDINDIA)
    vc = extract_country_values(field, countrymask, COUNTRYIDCHINA)
    si = _histshare(vi, breaks); sc = _histshare(vc, breaks)

    mi = float(np.nanmean(vi)) if vi.size > 0 else np.nan
    mc = float(np.nanmean(vc)) if vc.size > 0 else np.nan

    all_y = list(centers)
    if np.isfinite(mi): all_y.append(mi)
    if np.isfinite(mc): all_y.append(mc)
    ymin = float(min(all_y) - 0.90 * abs(height))
    ymax = float(max(all_y) + 0.90 * abs(height))

    datamax = float(np.nanmax(np.concatenate([si, sc]))) if (si.size+sc.size) > 0 else 1.0
    if not np.isfinite(datamax) or datamax <= 0: datamax = 1.0
    xmax = float(datamax * 1.18)
    if xmax >= 10:   xmax = float(np.ceil(xmax))
    elif xmax >= 2:  xmax = float(np.ceil(xmax * 2) / 2)
    else:            xmax = float(np.ceil(xmax * 10) / 10)

    fig, ax = plt.subplots(figsize=(13.0, max(9.6, len(labels) * 1.2)))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.09, top=0.84)

    heights = np.full(centers.shape, height)
    ax.barh(centers, -si, height=heights, color=INDIACOLOR, edgecolor="white", lw=1.0, zorder=3)
    ax.barh(centers,  sc, height=heights, color=CHINACOLOR, edgecolor="white", lw=1.0, zorder=3)
    ax.axvline(0.0, color="black", lw=1.1, zorder=4)

    pad = max(xmax - datamax, xmax * 0.01) * 0.16
    for y, s in zip(centers, si):
        if np.isfinite(s) and s >= 0.1:
            ax.text(-(s+pad), y, f"{s:.1f}%", ha="right", va="center", fontsize=13, zorder=8)
    for y, s in zip(centers, sc):
        if np.isfinite(s) and s >= 0.1:
            ax.text(s+pad, y, f"{s:.1f}%", ha="left", va="center", fontsize=13, zorder=8)

    def _fmt(v):
        if abs(step) < 0.01: return f"{v:.3f}"
        elif abs(step) < 0.1: return f"{v:.2f}"
        elif abs(step) < 1: return f"{v:.2f}"
        else: return f"{v:.1f}"

    dy = 0.10 * abs(height)
    for mv, side, color in [(mi,"left",INDIACOLOR),(mc,"right",CHINACOLOR)]:
        if not np.isfinite(mv): continue
        xlo, xhi = (-xmax, 0.0) if side == "left" else (0.0, xmax)
        ax.hlines(mv, xlo, xhi, colors=color, linestyles="--", lw=2.2, zorder=7)
        ytxt = mv + dy
        if ytxt > ymax - 0.05*abs(height): ytxt = mv - dy
        xann = -xmax*0.97 if side=="left" else xmax*0.97
        ha = "left" if side=="left" else "right"
        ax.text(xann, ytxt, _fmt(mv), color=color, ha=ha, va="center", fontsize=12, zorder=9)

    ax.grid(True, axis="x", alpha=0.22, zorder=0)
    ax.set_xlim(-xmax, xmax)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, pos: f"{abs(x):.0f}" if xmax>=5 else f"{abs(x):.1f}"))
    ax.set_xlabel("Share among valid country grids (%)", fontsize=FONTLABEL)
    ax.set_yticks(centers); ax.set_yticklabels(labels, fontsize=FONTTICK)
    ax.set_ylabel(ylabel, fontsize=FONTLABEL)
    ax.set_ylim(ymin, ymax); ax.tick_params(labelsize=FONTTICK)

    handles = [Patch(facecolor=INDIACOLOR, edgecolor="black", label="India"),
               Patch(facecolor=CHINACOLOR, edgecolor="black", label="China"),
               Line2D([0],[0], color=INDIACOLOR, ls="--", lw=2.2, label="India mean"),
               Line2D([0],[0], color=CHINACOLOR, ls="--", lw=2.2, label="China mean")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98,0.98),
              fontsize=FONTLEGEND, framealpha=0.92).set_zorder(20)
    set_fig_titles(fig, title, subtitle)
    savefig(fig, outpng)


# ============================================================
# 数据读取
# ============================================================
def load_case_files(caseindir):
    main_npz = np.load(os.path.join(caseindir, "01_mainMetrics.npz"), allow_pickle=True)
    fit_npz  = np.load(os.path.join(caseindir, "02_monthlyFitCubes.npz"), allow_pickle=True)
    sumdf    = pd.read_csv(os.path.join(caseindir, "04_countrySummary.csv"))
    main = {k: np.asarray(main_npz[k]) for k in main_npz.files}
    fit  = {k: np.asarray(fit_npz[k])  for k in fit_npz.files}
    return main, fit, sumdf


# ============================================================
# case 绘图
# ============================================================
def draw_case(source, sky, cfg, shppath):
    caseindir = os.path.join(BASEINPUT, source, sky, cfg["modename"])
    if not os.path.exists(os.path.join(caseindir, "01_mainMetrics.npz")):
        print(f"  - 缺少 065a 输入，跳过: {caseindir}"); return

    outdir = os.path.join(BASEOUTPUT, source, sky, cfg["modename"])
    os.makedirs(outdir, exist_ok=True)

    main, fit, summarydf = load_case_files(caseindir)
    lat = np.asarray(main["lat"], dtype=np.float64)
    lon = np.asarray(main["lon"], dtype=np.float64)
    cm  = np.asarray(main["countrymask"], dtype=np.int16)
    graymask = np.asarray(main["statuscode"], dtype=np.int16) != 6
    subtitle = compose_short_header(source, sky, cfg)

    # Partial R²
    pr2 = compute_partial_r2(
        np.asarray(main["FullModelR2"],     dtype=np.float64),
        np.asarray(main["RestrictedR2_R1"], dtype=np.float64))

    for cid, cn in [(COUNTRYIDINDIA,"India"),(COUNTRYIDCHINA,"China")]:
        v = country_weighted_mean(pr2, lat, cm, cid)
        print(f"    Partial R\u00b2 (ALB-related | AOD+FE) {cn}: {v:.4f} ({v*100:.2f}%)")

    # ── Fig01 ─────────────────────────────────────────────
    print("  [Fig01] R\u00b2 model comparison bars")
    plot_fig01_r2_bars(summarydf,
                       os.path.join(outdir, "fig01_R2_model_comparison.png"),
                       subtitle)

    # ── Fig02 ─────────────────────────────────────────────
    print("  [Fig02] Observed vs fitted scatter")
    plot_fig02_scatter(fit,
                       os.path.join(outdir, "fig02_observed_vs_fitted_scatter.png"),
                       subtitle, cfg["modeltype"])

    # ── Fig03 ─────────────────────────────────────────────
    print("  [Fig03] TrendALBPath map + pyramid")
    info03 = plot_symmetric_map(
        np.asarray(main["TrendALBPath"], dtype=np.float32), lon, lat,
        "Trend in the ALB-path contribution "
        r"($\beta_1$\u00b7ALB\u2032 + $\beta_{12}$\u00b7ALB\u2032\u00d7AOD\u2032)",
        "Trend in contribution to ACE (W m\u207b\u00b2 yr\u207b\u00b9)",
        os.path.join(outdir, "fig03a_TrendALBPath_map.png"),
        shppath, cm, graymask, subtitle)

    plot_pyramid(
        np.asarray(main["TrendALBPath"], dtype=np.float64), cm,
        "Distribution of ALB-path contribution trends",
        "Trend interval in contribution to ACE (W m\u207b\u00b2 yr\u207b\u00b9)",
        os.path.join(outdir, "fig03b_TrendALBPath_pyramid.png"),
        subtitle, info03)

    # ── Fig04 ─────────────────────────────────────────────
    print("  [Fig04] TrendBeta2AOD map + pyramid")
    info04 = plot_symmetric_map(
        np.asarray(main["TrendBeta2AOD"], dtype=np.float32), lon, lat,
        r"Trend in the AOD contribution ($\beta_2$\u00b7AOD\u2032)",
        "Trend in contribution to ACE (W m\u207b\u00b2 yr\u207b\u00b9)",
        os.path.join(outdir, "fig04a_TrendBeta2AOD_map.png"),
        shppath, cm, graymask, subtitle)

    plot_pyramid(
        np.asarray(main["TrendBeta2AOD"], dtype=np.float64), cm,
        "Distribution of AOD contribution trends",
        "Trend interval in contribution to ACE (W m\u207b\u00b2 yr\u207b\u00b9)",
        os.path.join(outdir, "fig04b_TrendBeta2AOD_pyramid.png"),
        subtitle, info04)

    # ── Fig05 ─────────────────────────────────────────────
    print("  [Fig05] Partial R\u00b2 (ALB-related) map + pyramid")
    info05 = get_partial_r2_cbar_params_fixed()

    plot_positive_map(
        pr2, lon, lat,
        "Partial R\u00b2: ACE variance explained by ALB-related terms\n"
        "(ALB\u2032 + ALB\u2032\u00d7AOD\u2032, controlling for AOD\u2032 and Year FE)",
        "Partial R\u00b2",
        os.path.join(outdir, "fig05a_PartialR2_ALBRelated_map.png"),
        shppath, cm, graymask, subtitle, info05)

    plot_pyramid(
        pr2.astype(np.float64), cm,
        "Distribution of Partial R\u00b2 (ALB-related terms)",
        "Partial R\u00b2 interval",
        os.path.join(outdir, "fig05b_PartialR2_ALBRelated_pyramid.png"),
        subtitle, info05, positive_only=True)

    # ── CSV ───────────────────────────────────────────────
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)

    lo2, la2 = np.meshgrid(lon, lat)
    df_pr2 = pd.DataFrame({
        "lat": la2.ravel(), "lon": lo2.ravel(),
        "countryid": cm.ravel(),
        "PartialR2_ALBRelated": pr2.ravel(),
        "FullModelR2": np.asarray(main["FullModelR2"]).ravel(),
        "RestrictedR2_R1": np.asarray(main["RestrictedR2_R1"]).ravel(),
    })
    df_pr2 = df_pr2[df_pr2["countryid"].isin([COUNTRYIDINDIA, COUNTRYIDCHINA])]
    df_pr2.to_csv(os.path.join(csvdir, "PartialR2_ALBRelated_grid.csv"), index=False)

    rows = []
    for cid, cn in [(COUNTRYIDINDIA,"India"),(COUNTRYIDCHINA,"China")]:
        rows.append({
            "country": cn,
            "PartialR2_ALBRelated_wtmean": country_weighted_mean(pr2, lat, cm, cid),
            "FullModelR2_wtmean": country_weighted_mean(
                np.asarray(main["FullModelR2"], dtype=np.float64), lat, cm, cid),
            "RestrictedR2_R1_wtmean": country_weighted_mean(
                np.asarray(main["RestrictedR2_R1"], dtype=np.float64), lat, cm, cid),
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(csvdir, "PartialR2_ALBRelated_countrySummary.csv"), index=False)
    print(f"  \u2192 csv/PartialR2 files saved")


# ============================================================
# method.txt
# ============================================================
def save_method():
    os.makedirs(BASEOUTPUT, exist_ok=True)
    content = """========================================
065b v7 Mini \u2014 方法说明
========================================
五组核心图（交互项模型诊断）：

Fig01: Model fit comparison
  R0 (FE only) → R1 (+ AOD) → R2 (+ ALB) → R3 (+ Interaction)

Fig02: Observed vs fitted ACE at grid-month scale

Fig03: Trend in ALB-path contribution (map + pyramid)
  β₁·ALB′ + β₁₂·ALB′×AOD′

Fig04: Trend in AOD contribution (map + pyramid)
  β₂·AOD′（对照 Fig03）

Fig05: Partial R² of ALB-related terms (map + pyramid)
  Partial R² = 1 − (1 − R²_full) / (1 − R²_R1)
  Full:    ACE′ = β₁·ALB′ + β₂·AOD′ + β₁₂·ALB′×AOD′ + Year FE + ε
  Reduced: ACE′ = β₂·AOD′ + Year FE + ε
  colorbar 固定 [0, 1]

v7 修改：
  - China/India 外格点白色（不填色，NaN → set_bad="none"）
  - 仅 India/China 内 <80% valid 标灰
  - Partial R² colorbar 固定 0–1
  - zorder: 白色底=1, SHP=2, 坐标轴/网格=3, 填色=4, 灰色=5, stat=6
  - 输出目录 065bDrawMini
  - PNG 300dpi + SVG 400dpi
"""
    for fn in ["methodzh.txt", "methoden.txt", "method.txt"]:
        with open(os.path.join(BASEOUTPUT, fn), "w", encoding="utf-8") as f:
            f.write(content)


# ============================================================
# main
# ============================================================
def main(testmode=False):
    print("=" * 100)
    print("065bstepDraw.py  v7 Mini")
    print("  Fig01: R\u00b2 comparison  |  Fig02: obs vs fit scatter")
    print("  Fig03: TrendALBPath     |  Fig04: TrendBeta2AOD")
    print("  Fig05: Partial R\u00b2 [0\u20131] (ALB-related terms)")
    print("  \u2605 white outside China/India | gray <80% inside | PNG+SVG")
    print("=" * 100)

    os.makedirs(BASEOUTPUT, exist_ok=True)
    save_method()
    shppath = pick_shapefile_path()

    sourcelist = ["LGHAP"] if testmode else SOURCELIST
    skylist    = ["clearsky"] if testmode else ["clearsky", "allsky"]
    modelcfgs  = [MODECONFIGS[0]] if testmode else MODECONFIGS

    for source in sourcelist:
        for sky in skylist:
            for cfg in modelcfgs:
                print(f"\n[{source} | {sky} | {cfg['modename']}]")
                draw_case(source, sky, cfg, shppath)

    print("\n" + "=" * 100)
    print("\u2713 065b v7 Mini 完成")
    print(f"  输出目录: {BASEOUTPUT}")
    print("=" * 100)


if __name__ == "__main__":
    testmode = ("--test" in sys.argv)
    main(testmode=testmode)

