#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0651stepGridRegFourSpec.py
W3 第1步：四规格逐格点生产脚本（计算 + SI 图表）

基于第0步（0650testStability1206.py）的决策结果：
  16/16 预设判据通过 → S-a 保留为归因主规格，S-b/S-c/S-d 为稳健性规格。
  本脚本生产投稿级 SI 材料，不改写主结论。

计算核心（fit_cell / pooled_fits / grid_summary / grid_agreement /
decision_checks / panel 缓存）直接复用 0650 模块，0650 再复用 065a 原函数，
保证规格定义与第0步、与投稿版完全一致。

规格：
  S-a  月异常 + 气象年哑变量（主规格）
  S-b  月异常 + 截距
  S-c  月异常 + 线性时间项
  S-d  气象年均值 + 交互（n≈17，交互项仅供参照）
  S-d0 气象年均值无交互（年度规格的主报告版）

每个 source×sky 输出（06Output/0651FourSpec/{source}/{sky}/）：
  01_pooled_coefficients.csv  汇总面板 β（DK 与聚类 SE）
  02_grid_spec_summary.csv    逐格点归因国家汇总（共同样本 + S-a 自身样本）
  03_grid_agreement.csv       S-a vs 其他规格一致性统计
  04_decision_checks.csv      预设判据复核
  05_gridFields.npz           全部逐格点字段
  Fig1_beta1_fourSpec.png/svg      四规格 β1 地图（2×2，共享色标）
  Fig2_signAgreement.png/svg       S-a vs S-b/S-c/S-d 符号一致性分类地图
  Fig3_pooledBeta1.png/svg         汇总 β1 森林图（印度/中国，含 95% CI）
  Fig4_decomposition.png/svg       归因分解分组条形图（四规格并排）

注意（写入 SI 图注）：
  - 逐格点 S-d β1 噪声大（n=17），地图展示符号与显著性结构，
    国家尺度数值以汇总面板回归为准；
  - S-d 交互项在年度样本下不可解释，正文/SI 引用年度规格时以 S-d0 为准。

运行：
  python 0651stepGridRegFourSpec.py                      # 全部 source（clearsky）
  python 0651stepGridRegFourSpec.py --source LGHAP       # 仅 LGHAP
  python 0651stepGridRegFourSpec.py --force              # 重建 panel 缓存
"""

import os
import sys
import importlib.util
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["font.family"]  = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]
mpl.rcParams["font.size"] = 13
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.io.shapereader import Reader
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    HASCARTOPY = True
except Exception:
    HASCARTOPY = False

try:
    import cmaps as CMAPSLIB
    HASCMAPS = True
except Exception:
    CMAPSLIB = None
    HASCMAPS = False


# ============================================================
# 复用 0650（其内部已复用 065a）
# ============================================================
HERE     = os.path.dirname(os.path.abspath(__file__))
SRC0650  = os.path.join(HERE, "0650testStability1206.py")

def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

T = _load_module(SRC0650, "m0650")   # 计算核心
M = T.M                              # 065a 原模块


# ============================================================
# 路径与配置
# ============================================================
OUTBASE = "/work/home/keyue/albedo/code1206/06Output/0651FourSpec"

SHAPEFILE_PATH     = "/work/home/keyue/CAPE/data/世界国家.shp"
SHAPEFILE_PATH_ALT = "/work/home/keyue/albedo/data/世界国家.shp"

SPECS_MAIN = ["Sa", "Sb", "Sc", "Sd"]
SPECS_ALL  = SPECS_MAIN + ["Sd0"]
SPECPANEL  = {"Sa": "S-a: monthly + met-year FE", "Sb": "S-b: monthly, intercept only",
              "Sc": "S-c: monthly + linear time", "Sd": "S-d: met-year means",
              "Sd0": "S-d0: met-year means, no interaction"}
SPECSHORT  = {"Sa": "S-a\n+year FE", "Sb": "S-b\nintercept", "Sc": "S-c\n+linear time",
              "Sd": "S-d\nannual", "Sd0": "S-d0\nannual, no inter."}
_SPECORE   = (r"\beta_0+\beta_1\mathrm{ALB}'+\beta_2\mathrm{AOD}'"
              r"+\beta_{12}\mathrm{ALB}'\times\mathrm{AOD}'")
SPECFORMULA = {
    "Sa":  r"$\mathrm{ACE}'=" + _SPECORE + r"+\sum_y\gamma_yD_y+\varepsilon$",
    "Sb":  r"$\mathrm{ACE}'=" + _SPECORE + r"+\varepsilon$",
    "Sc":  r"$\mathrm{ACE}'=" + _SPECORE + r"+\gamma t+\varepsilon$",
    "Sd":  r"$\mathrm{ACE}'_y=\beta_0+\beta_1\mathrm{ALB}'_y+\beta_2\mathrm{AOD}'_y"
           r"+\beta_{12}\mathrm{ALB}'_y\times\mathrm{AOD}'_y+\varepsilon_y$",
    "Sd0": r"$\mathrm{ACE}'_y=\beta_0+\beta_1\mathrm{ALB}'_y+\beta_2\mathrm{AOD}'_y+\varepsilon_y$",
}
SPECCOLORS = {"Sa": "#7f71ea", "Sb": "#ea719f", "Sc": "#dcea71", "Sd": "#71eabb", "Sd0": "#1bb67b"}
SPECLETTER = {"Sa": "a", "Sb": "b", "Sc": "c", "Sd": "d"}
FIELDKEYS  = ["beta1", "beta2", "beta12", "se1", "dof",
              "ALBpath", "AODpath", "Linear", "Unattr", "Obs"]

GRAYCOLOR  = "#bdbdbd"
SOURCETITLE = {"LGHAP": "LGHAP", "Merra2": "MERRA-2"}
SKYTITLE    = {"clearsky": "Clear-sky", "allsky": "All-sky"}


# ============================================================
# 地图工具
# ============================================================
def pick_shapefile_path():
    for p in [SHAPEFILE_PATH, SHAPEFILE_PATH_ALT]:
        if os.path.exists(p):
            return p
    return None

def get_shapefile_geometries(shppath):
    if shppath and os.path.exists(shppath):
        try:
            return list(Reader(shppath).geometries())
        except Exception:
            return []
    return []

def setup_map(ax, shppath, lat, lon):
    latmin = float(np.min(lat)) - 0.5; latmax = float(np.max(lat)) + 0.5
    lonmin = float(np.min(lon)) - 0.5; lonmax = float(np.max(lon)) + 0.5
    ax.set_extent([lonmin, lonmax, latmin, latmax], crs=ccrs.PlateCarree())
    geoms = get_shapefile_geometries(shppath)
    if geoms:
        ax.add_geometries(geoms, ccrs.PlateCarree(), facecolor="none",
                          edgecolor="black", linewidth=0.6, zorder=9)
    else:
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=9)
        ax.coastlines(linewidth=0.5, zorder=9)
    xt = np.arange(np.ceil(lonmin / 10) * 10, lonmax + 1, 10)
    yt = np.arange(np.ceil(latmin / 10) * 10, latmax + 1, 10)
    ax.set_xticks(xt, crs=ccrs.PlateCarree())
    ax.set_yticks(yt, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=10)

def choose_step(v, ntarget=5):
    raw  = v / max(ntarget, 1)
    mag  = 10.0 ** np.floor(np.log10(raw))
    for m in [1.0, 2.0, 2.5, 5.0, 10.0]:
        if raw <= m * mag:
            return m * mag
    return 10.0 * mag

def diverging_cbar(vmax, ntarget=5, nbins=10):
    vmax = max(float(vmax), 1e-9)
    step = choose_step(vmax, ntarget)
    vmax = step * ntarget
    boundaries  = np.linspace(-vmax, vmax, nbins + 1)
    majorticks  = np.arange(-vmax, vmax + step * 0.5, step)
    minorstep   = step / 2.0
    minorticks  = np.arange(-vmax, vmax + minorstep * 0.5, minorstep)
    minorticks  = np.array([t for t in minorticks
                            if np.min(np.abs(majorticks - t)) > 1e-12])
    if HASCMAPS:
        colors = CMAPSLIB.cmp_b2r(np.linspace(0, 1, nbins))
    else:
        colors = plt.cm.RdBu_r(np.linspace(0, 1, nbins))
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(boundaries, cmap.N, clip=False)
    return {"cmap": cmap, "norm": norm, "boundaries": boundaries,
            "majorticks": majorticks, "minorticks": minorticks, "vmax": vmax}

def add_diverging_cbar(fig, im, axs, info, unit):
    cb = fig.colorbar(im, ax=axs, orientation="horizontal",
                      pad=0.05, shrink=0.7, aspect=32,
                      ticks=info["majorticks"], boundaries=info["boundaries"],
                      spacing="proportional", extend="both")
    cb.set_label(unit, fontsize=12)
    cb.ax.tick_params(which="major", labelsize=10, length=5, width=0.8)
    cb.ax.xaxis.set_minor_locator(FixedLocator(info["minorticks"]))
    cb.ax.tick_params(which="minor", length=3, width=0.8)
    return cb

def savefig(fig, pathpng):
    os.makedirs(os.path.dirname(pathpng), exist_ok=True)
    fig.savefig(pathpng, dpi=300, bbox_inches="tight")
    fig.savefig(pathpng[:-4] + ".svg", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"    [fig] {pathpng}")


# ============================================================
# 计算：逐格点 + 汇总（复用 0650 核心）
# ============================================================
def compute_grids(source, sky, panel):
    """逐格点四规格，返回全部字段地图 + 共同样本行。"""
    acekey = "ACEclear" if sky == "clearsky" else "ACEall"
    y3, x3, z3, *_ = M.get_model_arrays(panel, acekey, "deseasonal")
    months   = np.asarray(panel["months"],   dtype=np.int16)
    metyears = np.asarray(panel["metyears"], dtype=np.int32)
    dates    = M.to_str_array(panel["dates"])
    tdec     = np.array([int(d[:4]) + (int(d[4:6]) - 0.5) / 12.0 for d in dates])
    years    = np.array(sorted(np.unique(metyears)), dtype=np.int32)
    nyears   = len(years)
    lat      = np.asarray(panel["lat"], dtype=np.float64)
    cmask    = np.asarray(panel["countrymask"], dtype=np.int8)
    nlat, nlon = cmask.shape

    maps = {f"{s}_{k}": np.full((nlat, nlon), np.nan, dtype=np.float32)
            for s in SPECS_ALL for k in FIELDKEYS}
    countrycells = {"India": [], "China": []}

    for cname, cid in T.COUNTRIES.items():
        cells = list(zip(*np.where(cmask == cid)))
        for (i, j) in tqdm(cells, desc=f"{source}|{sky}|{cname}"):
            res, rows = T.fit_cell(y3[:, i, j].astype(np.float64), x3[:, i, j].astype(np.float64),
                                   z3[:, i, j].astype(np.float64), months, metyears, tdec, years, nyears)
            for s, r in res.items():
                for k in FIELDKEYS:
                    if k in r:
                        maps[f"{s}_{k}"][i, j] = r[k]
            w = float(np.cos(np.deg2rad(lat[i])))
            full = all(s in res for s in SPECS_ALL) and all(
                np.isfinite(res[s][k]) for s in SPECS_ALL for k in ["beta1", "se1", "ALBpath", "AODpath", "Obs"])
            ownSa = ("Sa" in res) and np.isfinite(res["Sa"]["ALBpath"])
            if full and "m" in rows and "a" in rows:
                countrycells[cname].append({"res": res, "rows": rows, "w": w, "sample": "common"})
            elif ownSa:
                countrycells[cname].append({"res": res, "rows": rows, "w": w, "sample": "saonly"})
    return maps, countrycells, lat, np.asarray(panel["lon"]), cmask


def build_tables(source, sky, countrycells):
    sumrows, agrrows, poolrows, chkrows = [], [], [], []
    for cname, entries in countrycells.items():
        common = [e for e in entries if e["sample"] == "common"]
        if len(common) < 10:
            print(f"  ⚠ {cname} 共同样本过少 ({len(common)})，跳过表格")
            continue
        cres = [e["res"] for e in common]
        crow = [e["rows"] for e in common]
        cw   = np.array([e["w"] for e in common])
        own  = [e["res"] for e in entries]
        ow   = np.array([e["w"] for e in entries])

        gs  = T.grid_summary(cres, cw, "common")
        gsa = T.grid_summary(own, ow, "Sa_pool", ["Sa"])
        gsum = pd.concat([gs, gsa], ignore_index=True)
        agr  = T.grid_agreement(cres, cw)
        pool = T.pooled_fits(crow, cw)
        chk  = T.decision_checks(cname, pool, gsum, agr)
        for df in (gsum, agr, pool):
            df.insert(0, "country", cname)
        sumrows.append(gsum); agrrows.append(agr); poolrows.append(pool); chkrows.append(chk)
    if not sumrows:
        return None, None, None, None
    return (pd.concat(sumrows,  ignore_index=True), pd.concat(agrrows,  ignore_index=True),
            pd.concat(poolrows, ignore_index=True), pd.concat(chkrows,  ignore_index=True))


# ============================================================
# 图1：四规格 β1 地图（2×2）
# ============================================================
def fig_beta1(maps, lat, lon, cmask, shppath, source, sky, outdir):
    fields = [maps[f"{s}_beta1"].astype(np.float64) for s in SPECS_MAIN]
    inmask = np.isin(cmask, [1, 2])
    pooled = np.concatenate([f[np.isfinite(f) & inmask] for f in fields[:3]])
    v95    = float(np.nanpercentile(np.abs(pooled), 95)) if pooled.size else 1.0
    info   = diverging_cbar(v95, ntarget=5, nbins=10)
    lo2, la2 = np.meshgrid(lon, lat)

    fig, axs = plt.subplots(2, 2, figsize=(15.5, 12.5),
                            subplot_kw={"projection": ccrs.PlateCarree()})
    axs = axs.ravel()
    im = None
    for k, spec in enumerate(SPECS_MAIN):
        ax = axs[k]
        setup_map(ax, shppath, lat, lon)
        f   = np.where(inmask, fields[k], np.nan)
        bad = inmask & ~np.isfinite(fields[k])
        im  = ax.pcolormesh(lo2, la2, f, transform=ccrs.PlateCarree(),
                            cmap=info["cmap"], norm=info["norm"], shading="auto", zorder=3)
        if np.any(bad):
            gm = np.where(bad, 1.0, np.nan).astype(np.float32)
            ax.pcolormesh(lo2, la2, gm, transform=ccrs.PlateCarree(),
                          cmap=mcolors.ListedColormap([GRAYCOLOR]), vmin=0, vmax=1,
                          shading="auto", alpha=0.45, zorder=4)
        vals = fields[k][inmask & np.isfinite(fields[k])]
        pos  = 100.0 * np.sum(vals > 0) / len(vals) if len(vals) else np.nan
        ax.set_title(f"({SPECLETTER[spec]}) {SPECPANEL[spec]}", fontsize=13, loc="left")
        ax.text(0.5, 0.985, SPECFORMULA[spec], transform=ax.transAxes,
                fontsize=8.5, va="top", ha="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          alpha=0.85, edgecolor="gray", linewidth=0.6), zorder=50)
        ax.text(0.985, 0.015, f"positive area {pos:.1f}%", transform=ax.transAxes,
                fontsize=10, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85, edgecolor="gray", linewidth=0.7), zorder=50)
    fig.suptitle(f"Grid-level ACE–ALB sensitivity (β$_1$) across specifications — "
                 f"{SOURCETITLE.get(source, source)}, {SKYTITLE[sky]}",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    add_diverging_cbar(fig, im, list(axs), info, "W m$^{-2}$ per unit ALB")
    handles = [Patch(facecolor=GRAYCOLOR, edgecolor="gray", linewidth=0.7,
                     label="Insufficient valid months in this specification")]
    axs[0].legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
    savefig(fig, os.path.join(outdir, "Fig1_beta1_fourSpec.png"))


# ============================================================
# 图2：符号一致性分类地图（1×3）
# ============================================================
CATCOLORS = {1: "#2166ac", 2: "#b2182b", 3: "#f4a582", 4: "#92c5de"}
CATLABELS = {1: "Both positive", 2: "Both negative",
             3: "Flip: S-a positive, other negative", 4: "Flip: S-a negative, other positive"}

def sign_category(sa, other):
    out = np.full(sa.shape, np.nan)
    both = np.isfinite(sa) & np.isfinite(other)
    out[both & (sa > 0) & (other > 0)] = 1
    out[both & (sa < 0) & (other < 0)] = 2
    out[both & (sa > 0) & (other < 0)] = 3
    out[both & (sa < 0) & (other > 0)] = 4
    return out

def fig_signagreement(maps, lat, lon, cmask, shppath, source, sky, outdir):
    sa = maps["Sa_beta1"].astype(np.float64)
    inmask = np.isin(cmask, [1, 2])
    lo2, la2 = np.meshgrid(lon, lat)
    others = ["Sb", "Sc", "Sd"]

    fig, axs = plt.subplots(1, 3, figsize=(20.5, 7.6),
                            subplot_kw={"projection": ccrs.PlateCarree()})
    cmap = mcolors.ListedColormap([CATCOLORS[c] for c in [1, 2, 3, 4]])
    norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    for k, spec in enumerate(others):
        ax = axs[k]
        setup_map(ax, shppath, lat, lon)
        ob  = maps[f"{spec}_beta1"].astype(np.float64)
        cat = sign_category(sa, ob)
        cat = np.where(inmask, cat, np.nan)
        ax.pcolormesh(lo2, la2, cat, transform=ccrs.PlateCarree(),
                      cmap=cmap, norm=norm, shading="auto", zorder=3)
        bad = inmask & (~np.isfinite(sa) | ~np.isfinite(ob))
        if np.any(bad):
            gm = np.where(bad, 1.0, np.nan).astype(np.float32)
            ax.pcolormesh(lo2, la2, gm, transform=ccrs.PlateCarree(),
                          cmap=mcolors.ListedColormap([GRAYCOLOR]), vmin=0, vmax=1,
                          shading="auto", alpha=0.45, zorder=4)
        se  = maps[f"{spec}_se1"].astype(np.float64)
        dof = maps[f"{spec}_dof"].astype(np.float64)
        sig = np.isfinite(ob) & np.isfinite(se) & (se > 0) & np.isfinite(dof)
        tc  = np.array([stats.t.ppf(0.975, max(int(d), 1)) if np.isfinite(d) else np.nan
                        for d in dof[sig].ravel()])
        sigmask = np.zeros_like(sig)
        if len(tc):
            sigvals = np.abs(ob[sig]) > tc * se[sig]
            idx = np.where(sig)
            sigmask[idx[0][sigvals], idx[1][sigvals]] = True
        sigmask &= inmask
        if np.any(sigmask):
            ii, jj = np.where(sigmask)
            ax.scatter(lon[jj], lat[ii], s=5, c="black", marker="D",
                       transform=ccrs.PlateCarree(), zorder=6, linewidths=0)
        agree = 100.0 * np.sum((cat == 1) | (cat == 2)) / np.sum(np.isfinite(cat)) if np.any(np.isfinite(cat)) else np.nan
        ax.set_title(f"({'abc'[k]}) S-a vs {SPECPANEL[spec]}", fontsize=13, loc="left")
        ax.text(0.985, 0.015, f"sign agreement {agree:.1f}%", transform=ax.transAxes,
                fontsize=10, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85, edgecolor="gray", linewidth=0.7), zorder=50)

    handles = [Patch(facecolor=CATCOLORS[c], edgecolor="none", label=CATLABELS[c]) for c in [1, 2, 3, 4]]
    handles.append(Patch(facecolor=GRAYCOLOR, edgecolor="gray", linewidth=0.7,
                         label="Insufficient in either spec"))
    handles.append(Line2D([0], [0], marker="D", color="none", markerfacecolor="black",
                          markersize=6, label="β₁ significant in the other spec (95%)"))
    fig.suptitle(f"Sign agreement of grid-level β$_1$ — {SOURCETITLE.get(source, source)}, {SKYTITLE[sky]}",
                 fontsize=15, fontweight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, 0.085))
    fl1 = "    ".join(f"{sp}: {SPECFORMULA[sp]}" for sp in ["Sa", "Sb"])
    fl2 = "    ".join(f"{sp}: {SPECFORMULA[sp]}" for sp in ["Sc", "Sd"])
    fig.text(0.5, 0.048, fl1, ha="center", fontsize=8)
    fig.text(0.5, 0.010, fl2, ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.20, 1, 0.95])
    savefig(fig, os.path.join(outdir, "Fig2_signAgreement.png"))


# ============================================================
# 图3：汇总 β1 森林图
# ============================================================
def fig_pooled(pooldf, source, sky, outdir):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 7.4), sharey=True)
    colors = SPECCOLORS
    for k, cname in enumerate(["India", "China"]):
        ax = axs[k]
        sub = pooldf[pooldf["country"] == cname].set_index("spec").loc[SPECS_ALL]
        xs = np.arange(len(SPECS_ALL))
        for x, spec in zip(xs, SPECS_ALL):
            r = sub.loc[spec]
            ax.errorbar(x, r["beta1"],
                        yerr=[[r["beta1"] - r["beta1_ciLow"]], [r["beta1_ciHigh"] - r["beta1"]]],
                        fmt="o", color=colors[spec], ecolor=colors[spec],
                        markeredgecolor="black", markeredgewidth=0.8,
                        elinewidth=1.8, capsize=5, markersize=7, zorder=5)
            ax.text(x, r["beta1_ciHigh"] + 1.5, f"{r['beta1']:.1f}", ha="center",
                    fontsize=10, color="black")
        ax.axhline(0, color="black", linewidth=0.8, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([SPECSHORT[sp] for sp in SPECS_ALL], fontsize=9, color="black")
        ax.set_title(f"({'ab'[k]}) {cname}", fontsize=13, loc="left")
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(-0.6, len(SPECS_ALL) - 0.4)
    axs[0].set_ylabel("Pooled β$_1$ (W m$^{-2}$ per unit ALB)", fontsize=12)
    fig.suptitle(f"Pooled ACE–ALB sensitivity with 95% CI — {SOURCETITLE.get(source, source)}, {SKYTITLE[sky]}",
                 fontsize=14, fontweight="bold")
    flines = "\n".join(f"{sp}:  {SPECFORMULA[sp]}" for sp in SPECS_ALL)
    fig.text(0.5, 0.195, flines, ha="center", va="top", fontsize=9, linespacing=1.7)
    fig.tight_layout(rect=[0, 0.26, 1, 0.94])
    savefig(fig, os.path.join(outdir, "Fig3_pooledBeta1.png"))


# ============================================================
# 图4：归因分解分组条形图
# ============================================================
def fig_decomposition(gsum, source, sky, outdir):
    terms  = ["ALBpath", "AODpath", "LinearTime", "Unattributed"]
    labels = ["ALB path", "AOD path", "Linear time", "Unattributed"]
    colors = ["#60709f", "#9f608f", "#609f70", "#9f8f60"]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.4), sharey=False)
    for k, cname in enumerate(["India", "China"]):
        ax = axs[k]
        sub = gsum[(gsum["country"] == cname) & (gsum["sample"] == "common")].set_index("spec").loc[SPECS_ALL]
        nT, nS = len(terms), len(SPECS_ALL)
        width = 0.8 / nT
        xs = np.arange(nS)
        for it, term in enumerate(terms):
            vals = [sub.loc[s, term] for s in SPECS_ALL]
            ax.bar(xs + (it - (nT - 1) / 2) * width, vals, width * 0.92,
                   color=colors[it], label=labels[it], zorder=3)
        obs = [sub.loc[s, "TrendACEObs"] for s in SPECS_ALL]
        ax.scatter(xs, obs, marker="_", s=900, color="black", linewidths=2.4,
                   zorder=6, label="Observed ACE trend")
        ax.axhline(0, color="black", linewidth=0.8, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([SPECSHORT[sp] for sp in SPECS_ALL], fontsize=9, color="black")
        ax.set_title(f"({'ab'[k]}) {cname}", fontsize=13, loc="left")
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("Area-weighted mean trend (W m$^{-2}$ yr$^{-1}$)", fontsize=12)
    _h, _l = axs[0].get_legend_handles_labels()
    fig.legend(_h, _l, loc="lower center", ncol=5, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, 0.150))
    fig.suptitle(f"ACE trend decomposition across specifications — "
                 f"{SOURCETITLE.get(source, source)}, {SKYTITLE[sky]}",
                 fontsize=14, fontweight="bold")
    flines = "\n".join(f"{sp}:  {SPECFORMULA[sp]}" for sp in SPECS_ALL)
    fig.text(0.5, 0.135, flines, ha="center", va="top", fontsize=9, linespacing=1.7)
    fig.tight_layout(rect=[0, 0.21, 1, 0.94])
    savefig(fig, os.path.join(outdir, "Fig4_decomposition.png"))


# ============================================================
# 单 case 驱动
# ============================================================
def run_case(source, sky, panel):
    outdir = os.path.join(OUTBASE, source, sky)
    os.makedirs(outdir, exist_ok=True)
    print(f"\n{'='*90}\n[case] {source} | {sky}\n{'='*90}")

    maps, countrycells, lat, lon, cmask = compute_grids(source, sky, panel)
    for cname, entries in countrycells.items():
        ncommon = sum(1 for e in entries if e["sample"] == "common")
        print(f"  {cname}: 总样本={len(entries)}, 四规格共同样本={ncommon}")

    gsum, agr, pool, chk = build_tables(source, sky, countrycells)
    if gsum is not None:
        for df in (gsum, agr, pool, chk):
            df.insert(0, "sky", sky); df.insert(0, "source", source)
        pool.to_csv(os.path.join(outdir, "01_pooled_coefficients.csv"), index=False)
        gsum.to_csv(os.path.join(outdir, "02_grid_spec_summary.csv"),  index=False)
        agr.to_csv( os.path.join(outdir, "03_grid_agreement.csv"),     index=False)
        chk.to_csv( os.path.join(outdir, "04_decision_checks.csv"),    index=False)

    np.savez_compressed(os.path.join(outdir, "05_gridFields.npz"),
                        lat=lat, lon=lon, countrymask=cmask, **maps)

    if HASCARTOPY:
        shppath = pick_shapefile_path()
        fig_beta1(maps, lat, lon, cmask, shppath, source, sky, outdir)
        fig_signagreement(maps, lat, lon, cmask, shppath, source, sky, outdir)
        if pool is not None:
            fig_pooled(pool, source, sky, outdir)
            fig_decomposition(gsum, source, sky, outdir)
    else:
        print("  ⚠ cartopy 不可用，跳过地图绘制（仅输出表格与 npz）")

    return gsum, agr, pool, chk


# ============================================================
# main
# ============================================================
def main():
    force   = ("--force" in sys.argv) or ("-f" in sys.argv)
    sources = ["LGHAP", "Merra2"]
    skies   = ["clearsky"]
    for a in sys.argv[1:]:
        if a.startswith("--source"):
            sel = a.split("=")[-1] if "=" in a else None
            if sel is None and sys.argv.index(a) + 1 < len(sys.argv):
                nxt = sys.argv[sys.argv.index(a) + 1]
                if not nxt.startswith("--"):
                    sel = nxt
            if sel:
                sources = [s for s in sources if s.lower() == sel.lower()] or sources
        if a == "--lghap":
            sources = ["LGHAP"]
        if a == "--merra2only":
            sources = ["Merra2"]
    os.makedirs(OUTBASE, exist_ok=True)
    print("=" * 100)
    print("0651stepGridRegFourSpec.py  W3 第1步：四规格生产")
    print(f"  sources={sources}, skies={skies}")
    print(f"  输出: {OUTBASE}")
    if not HASCARTOPY:
        print("  ⚠ cartopy/cmaps 缺失：仅计算，不绘图")
    print("=" * 100)

    allsum, allagr, allpool, allchk = [], [], [], []
    for source in sources:
        panel = T.get_panel(source, force)
        for sky in skies:
            gsum, agr, pool, chk = run_case(source, sky, panel)
            if gsum is not None:
                allsum.append(gsum); allagr.append(agr)
                allpool.append(pool); allchk.append(chk)

    if allpool:
        pd.concat(allpool, ignore_index=True).to_csv(os.path.join(OUTBASE, "ALL_pooled_coefficients.csv"), index=False)
        pd.concat(allsum,  ignore_index=True).to_csv(os.path.join(OUTBASE, "ALL_grid_spec_summary.csv"),  index=False)
        pd.concat(allagr,  ignore_index=True).to_csv(os.path.join(OUTBASE, "ALL_grid_agreement.csv"),     index=False)
        pd.concat(allchk,  ignore_index=True).to_csv(os.path.join(OUTBASE, "ALL_decision_checks.csv"),    index=False)
        chk = pd.concat(allchk, ignore_index=True)
        print("\n[判据复核]")
        print(chk[["source", "sky", "country", "check", "pass"]].to_string(index=False))
        nfail = int((~chk["pass"].astype(bool)).sum())
        print(f"\n  判据未通过项数: {nfail} / {len(chk)}")

    print("\n" + "=" * 100)
    print(f"✓ 完成，输出目录: {OUTBASE}")
    print("=" * 100)


if __name__ == "__main__":
    main()
