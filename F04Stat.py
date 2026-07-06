#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
065cPanelStat.py  v2

Pathway attribution: 控制 AOD 后 ALB 对 ACE trend 的净贡献。

核心问题：
  1. 控制 AOD 与 year FE 后，ALB pathway 独立贡献了多少 ACE trend？
  2. 分解残差（48% in India）来自 year FE（背景项）还是纯模型残差（漏掉的驱动）？

Reads:  065aCalculate/{source}/{sky}/{modename}/01_mainMetrics.npz
Outputs: 065cPanelStat/{source}/{sky}/{modename}/

Output files:
  01_pathway_attribution_summary.csv : 国家级 pathway 贡献、占比、residual 拆解
  02_pathway_grid_distribution.csv   : 格点级 sign/magnitude 分布
  03_pathway_closure_check.csv       : 分解闭合性验证
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ============================================================
# 路径
# ============================================================
BASEINPUT  = "/work/home/keyue/albedo/aaaa_code/06Output/065aCalculate"
BASEOUTPUT = "/work/home/keyue/albedo/aaaa_code/06Output/065cPanelStat"

# ============================================================
# 配置
# ============================================================
COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2

SOURCELIST = ["LGHAP", "Merra2"]
MODECONFIGS = [
    {"modename": "deseasonal_nofilter",        "modelshort": "Deseasonal + Year FE"},
    {"modename": "rawMonthlyMonthFE_nofilter", "modelshort": "Raw + Month FE + Year FE"},
]
SKYLIST = ["clearsky", "allsky"]


# ============================================================
# 工具函数
# ============================================================
def country_stats(field2d, lat, countrymask, countryid):
    """格点级 area-weighted mean 与 sign 统计。"""
    mask = (countrymask == countryid) & np.isfinite(field2d)
    ii, jj = np.where(mask)
    n_total = int(np.sum(countrymask == countryid))
    n_valid = int(ii.size)

    if n_valid == 0:
        return {
            "n_total": n_total, "n_valid": 0,
            "area_weighted_mean": np.nan,
            "n_negative": 0, "pct_negative": np.nan,
            "n_positive": 0, "pct_positive": np.nan,
            "mean_negative": np.nan, "mean_positive": np.nan,
            "wt_mean_negative": np.nan, "wt_mean_positive": np.nan,
        }

    values = field2d[ii, jj].astype(np.float64)
    weights = np.cos(np.deg2rad(lat[ii].astype(np.float64)))
    wt_mean = float(np.sum(values * weights) / np.sum(weights))

    neg = values < 0
    pos = values > 0
    n_neg = int(neg.sum())
    n_pos = int(pos.sum())

    mean_neg = float(np.mean(values[neg])) if n_neg > 0 else np.nan
    mean_pos = float(np.mean(values[pos])) if n_pos > 0 else np.nan
    wt_mean_neg = float(np.sum(values[neg] * weights[neg]) / np.sum(weights[neg])) if n_neg > 0 else np.nan
    wt_mean_pos = float(np.sum(values[pos] * weights[pos]) / np.sum(weights[pos])) if n_pos > 0 else np.nan

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "area_weighted_mean": wt_mean,
        "n_negative": n_neg,
        "pct_negative": round(n_neg / n_valid * 100, 2),
        "n_positive": n_pos,
        "pct_positive": round(n_pos / n_valid * 100, 2),
        "mean_negative": mean_neg,
        "mean_positive": mean_pos,
        "wt_mean_negative": wt_mean_neg,
        "wt_mean_positive": wt_mean_pos,
    }


# ============================================================
# 主计算
# ============================================================
def process_case(source, sky, modecfg):
    casedir = os.path.join(BASEINPUT, source, sky, modecfg["modename"])
    npzpath = os.path.join(casedir, "01_mainMetrics.npz")

    if not os.path.exists(npzpath):
        print(f"  ⚠ Missing: {npzpath}")
        return None, None, None

    data = np.load(npzpath, allow_pickle=True)

    lat = np.asarray(data["lat"], dtype=np.float64)
    lon = np.asarray(data["lon"], dtype=np.float64)
    countrymask = np.asarray(data["countrymask"], dtype=np.int16)

    # 主分解字段
    trend_ace_obs      = np.asarray(data["TrendACEObserved"], dtype=np.float64)
    trend_alb_path     = np.asarray(data["TrendALBPath"],     dtype=np.float64)
    trend_aod_path     = np.asarray(data["TrendBeta2AOD"],    dtype=np.float64)
    trend_residual_fe  = np.asarray(data["TrendResidualFE"],  dtype=np.float64)

    # 子成分
    trend_beta1_alb    = np.asarray(data["TrendBeta1ALB"],    dtype=np.float64)
    trend_interaction  = np.asarray(data["TrendInteraction"], dtype=np.float64)

    # ★ residual 拆解：year FE 项 vs 纯残差项
    trend_year_fe      = np.asarray(data["TrendYearFERefit"],       dtype=np.float64)
    trend_resid_only   = np.asarray(data["TrendResidualOnlyRefit"], dtype=np.float64)

    # ── 01: Country-level attribution ──
    summary_rows = []
    for cid, cname in [(COUNTRYIDINDIA, "India"), (COUNTRYIDCHINA, "China")]:
        mask = (countrymask == cid)
        ii, jj = np.where(mask & np.isfinite(trend_ace_obs))
        if ii.size == 0:
            continue

        weights = np.cos(np.deg2rad(lat[ii]))

        def wt_mean(field):
            vals = field[ii, jj].astype(np.float64)
            valid = np.isfinite(vals)
            if not valid.any():
                return np.nan
            return float(np.sum(vals[valid] * weights[valid]) / np.sum(weights[valid]))

        ace_nat   = wt_mean(trend_ace_obs)
        alb_nat   = wt_mean(trend_alb_path)
        aod_nat   = wt_mean(trend_aod_path)
        res_nat   = wt_mean(trend_residual_fe)
        b1alb_nat = wt_mean(trend_beta1_alb)
        inter_nat = wt_mean(trend_interaction)
        fe_nat    = wt_mean(trend_year_fe)
        resid_nat = wt_mean(trend_resid_only)

        def share(x):
            return (x / ace_nat * 100) if (np.isfinite(ace_nat) and abs(ace_nat) > 1e-10) else np.nan

        summary_rows.append({
            "source": source, "sky": sky,
            "modename": modecfg["modename"], "modelshort": modecfg["modelshort"],
            "country": cname,
            "ACE_trend_national":     round(ace_nat, 6),
            # ── ALB pathway（控制 AOD 后的净贡献，核心结果）──
            "ALB_path_national":      round(alb_nat, 6),
            "ALB_path_share_pct":     round(share(alb_nat), 2) if np.isfinite(share(alb_nat)) else np.nan,
            "Beta1ALB_component":     round(b1alb_nat, 6),
            "Interaction_component":  round(inter_nat, 6),
            # ── AOD pathway ──
            "AOD_path_national":      round(aod_nat, 6),
            "AOD_path_share_pct":     round(share(aod_nat), 2) if np.isfinite(share(aod_nat)) else np.nan,
            # ── Residual 拆解：FE 背景项 vs 纯模型残差 ──
            "Residual_FE_national":   round(res_nat, 6),
            "Residual_FE_share_pct":  round(share(res_nat), 2) if np.isfinite(share(res_nat)) else np.nan,
            "YearFE_component":       round(fe_nat, 6),
            "YearFE_share_pct":       round(share(fe_nat), 2) if np.isfinite(share(fe_nat)) else np.nan,
            "ModelResidual_component":round(resid_nat, 6),
            "ModelResidual_share_pct":round(share(resid_nat), 2) if np.isfinite(share(resid_nat)) else np.nan,
            # ── 闭合检查 ──
            "Closure_check":          round(alb_nat + aod_nat + res_nat, 6),
            "n_valid_grids":          int(ii.size),
        })

    summary_df = pd.DataFrame(summary_rows)

    # ── 02: Grid-level distribution ──
    dist_rows = []
    for cid, cname in [(COUNTRYIDINDIA, "India"), (COUNTRYIDCHINA, "China")]:
        for fieldname, field in [
            ("TrendALBPath",        trend_alb_path),
            ("TrendBeta2AOD",       trend_aod_path),
            ("TrendBeta1ALB",       trend_beta1_alb),
            ("TrendInteraction",    trend_interaction),
            ("TrendResidualFE",     trend_residual_fe),
            ("TrendYearFERefit",    trend_year_fe),
            ("TrendResidualOnlyRefit", trend_resid_only),
            ("TrendACEObserved",    trend_ace_obs),
        ]:
            st = country_stats(field, lat, countrymask, cid)
            st.update({
                "source": source, "sky": sky,
                "modename": modecfg["modename"],
                "country": cname,
                "variable": fieldname,
            })
            dist_rows.append(st)

    dist_df = pd.DataFrame(dist_rows)

    # ── 03: Closure check ──
    closure = trend_alb_path + trend_aod_path + trend_residual_fe
    closure_diff = np.where(
        np.isfinite(closure) & np.isfinite(trend_ace_obs),
        closure - trend_ace_obs, np.nan)

    closure_rows = []
    for cid, cname in [(COUNTRYIDINDIA, "India"), (COUNTRYIDCHINA, "China")]:
        mask = (countrymask == cid) & np.isfinite(closure_diff)
        vals = closure_diff[mask]
        if vals.size == 0:
            continue
        closure_rows.append({
            "source": source, "sky": sky,
            "modename": modecfg["modename"],
            "country": cname,
            "n_grids": int(vals.size),
            "mean_closure_error": float(np.mean(vals)),
            "max_abs_closure_error": float(np.max(np.abs(vals))),
            "pct_below_1e4": round(float(np.sum(np.abs(vals) < 1e-4)) / vals.size * 100, 2),
        })
    closure_df = pd.DataFrame(closure_rows)

    return summary_df, dist_df, closure_df


# ============================================================
# main
# ============================================================
def main(testmode=False):
    print("=" * 80)
    print("065cPanelStat.py  v2")
    print("Pathway attribution: ALB net contribution to ACE trend (AOD controlled)")
    print("+ residual decomposition (year FE vs pure model residual)")
    print("=" * 80)

    os.makedirs(BASEOUTPUT, exist_ok=True)

    sourcelist = ["LGHAP"] if testmode else SOURCELIST
    skylist    = ["clearsky"] if testmode else SKYLIST
    modelcfgs  = [MODECONFIGS[0]] if testmode else MODECONFIGS

    all_summary, all_dist, all_closure = [], [], []

    for source in sourcelist:
        for sky in skylist:
            for cfg in modelcfgs:
                print(f"\n[{source} | {sky} | {cfg['modename']}]")
                s, d, c = process_case(source, sky, cfg)

                outdir = os.path.join(BASEOUTPUT, source, sky, cfg["modename"])
                if s is not None and len(s) > 0:
                    all_summary.append(s)
                    os.makedirs(outdir, exist_ok=True)
                    s.to_csv(os.path.join(outdir, "01_pathway_attribution_summary.csv"),
                             index=False, float_format="%.6f")
                    print(f"  → 01_pathway_attribution_summary.csv")
                if d is not None and len(d) > 0:
                    all_dist.append(d)
                    d.to_csv(os.path.join(outdir, "02_pathway_grid_distribution.csv"),
                             index=False, float_format="%.6f")
                    print(f"  → 02_pathway_grid_distribution.csv")
                if c is not None and len(c) > 0:
                    all_closure.append(c)
                    c.to_csv(os.path.join(outdir, "03_pathway_closure_check.csv"),
                             index=False, float_format="%.8f")
                    print(f"  → 03_pathway_closure_check.csv")

    # ── 全局汇总 ──
    if all_summary:
        df = pd.concat(all_summary, ignore_index=True)
        df.to_csv(os.path.join(BASEOUTPUT, "all_pathway_attribution_summary.csv"),
                  index=False, float_format="%.6f")
        print(f"\n{'='*80}")
        print("PATHWAY ATTRIBUTION SUMMARY")
        print("="*80)
        for _, row in df.iterrows():
            print(f"\n  [{row['source']} | {row['sky']} | {row['modelshort']}] {row['country']}:")
            print(f"    National ACE trend:    {row['ACE_trend_national']:+.4f} W m⁻² yr⁻¹")
            print(f"    ALB pathway:           {row['ALB_path_national']:+.4f}  ({row['ALB_path_share_pct']:+.1f}%)")
            print(f"      ├ β₁·ALB:            {row['Beta1ALB_component']:+.4f}")
            print(f"      └ interaction:       {row['Interaction_component']:+.4f}")
            print(f"    AOD pathway:           {row['AOD_path_national']:+.4f}  ({row['AOD_path_share_pct']:+.1f}%)")
            print(f"    Residual (FE total):   {row['Residual_FE_national']:+.4f}  ({row['Residual_FE_share_pct']:+.1f}%)")
            print(f"      ├ year FE:           {row['YearFE_component']:+.4f}  ({row['YearFE_share_pct']:+.1f}%)")
            print(f"      └ model residual:    {row['ModelResidual_component']:+.4f}  ({row['ModelResidual_share_pct']:+.1f}%)")
            print(f"    Closure check:         {row['Closure_check']:+.6f}")

    if all_dist:
        pd.concat(all_dist, ignore_index=True).to_csv(
            os.path.join(BASEOUTPUT, "all_pathway_grid_distribution.csv"),
            index=False, float_format="%.6f")
    if all_closure:
        pd.concat(all_closure, ignore_index=True).to_csv(
            os.path.join(BASEOUTPUT, "all_pathway_closure_check.csv"),
            index=False, float_format="%.8f")

    # ── method ──
    method_txt = """========================================
065cPanelStat.py  v2 — Method
========================================

Research goal:
  Quantify the NET contribution of ALB to the ACE trend AFTER controlling
  for AOD and meteorological-year fixed effects.

Decomposition:
  ACE_trend(i) = ALB_path(i) + AOD_path(i) + Residual_FE(i)

  ALB_path(i)      = β₁×Trend(ALB') + β₁₂×Trend(ALB'×AOD')   [TrendALBPath]
  AOD_path(i)      = β₂×Trend(AOD')                          [TrendBeta2AOD]
  Residual_FE(i)   = ACE_trend - ALB_path - AOD_path         [TrendResidualFE]

Residual decomposition (to confirm residual is background, not missing driver):
  Residual_FE ≈ YearFE_component + ModelResidual_component
  YearFE_component        = Trend of year-FE-only fitted series [TrendYearFERefit]
  ModelResidual_component = Trend of pure model residuals       [TrendResidualOnlyRefit]

Interpretation:
  - If residual is dominated by YearFE, it represents a spatially uniform
    background forcing not attributable to local ALB/AOD variability.
  - If dominated by ModelResidual, the linear model misses a driver.

National aggregation:
  National X = Σᵢ [cos(latᵢ)·X(i)] / Σᵢ cos(latᵢ)
  Share (%)  = X_national / ACE_trend_national × 100
"""
    with open(os.path.join(BASEOUTPUT, "method.txt"), "w", encoding="utf-8") as f:
        f.write(method_txt)

    print(f"\n{'='*80}\n✓ 065cPanelStat v2 complete\n  Output: {BASEOUTPUT}\n{'='*80}")


if __name__ == "__main__":
    testmode = ("--test" in sys.argv)
    main(testmode=testmode)

