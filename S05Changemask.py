#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
066stepLUBackground_v2.py

修复版本：
  - country mask 改为读取 CSV 格式
  - 字体改为 DejaVu Sans
  - 输出目录改为 06Output/066v2
  - 新增合并图 DE_combined：
      上半 D_fig1_beta_ALB，下半 E_fig4_ALB_path_contribution
      India 左列，China 右列
      去除 Urban，x 轴顺序固定为
      Forest / Shrub_Savanna / Grassland / Cropland_Mosaic / Barren
      bar 上标注两位有效小数数值
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import theilslopes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec

import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"]   = 15

# ============================================================
# 路径
# ============================================================
FRAC_DIR  = "/work/home/keyue/albedo/aaaa_code/07Output/071inventory/LanduseFraction"
RADDIR    = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"
AODLGHAP  = "/work/home/keyue/albedo/data/AODMerra2/LGHAP_AOD_total_1deg.npz"
MASK_CSV  = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.csv"
SHAPEFILE = "/work/home/keyue/albedo/data/世界国家.shp"

OUTPUT_ROOT = "/work/home/keyue/albedo/aaaa_code/06Output/066v2"

SKY_DIRS = {
    "clearsky": os.path.join(OUTPUT_ROOT, "clearsky"),
    "allsky":   os.path.join(OUTPUT_ROOT, "allsky"),
}
for d in SKY_DIRS.values():
    os.makedirs(d, exist_ok=True)

SHARED_DIR = os.path.join(OUTPUT_ROOT, "shared")
os.makedirs(SHARED_DIR, exist_ok=True)

# ============================================================
# 配置
# ============================================================
VALIDITYFRAC   = 0.8
COUNTRYIDINDIA = 1
COUNTRYIDCHINA = 2
COUNTRIES      = {"India": COUNTRYIDINDIA, "China": COUNTRYIDCHINA}

DATE_START = 200503
DATE_END   = 202102
LU_YEARS_NEEDED = list(range(2004, 2022))
STUDY_YEARS     = list(range(2005, 2021))
DELTA_ALB_SPAN  = 10

THRESHOLD_CANDIDATES  = [0.50, 0.40, 0.30]
MIN_GRIDS_PER_CLASS   = 10
MIN_ROWS_PER_CLASS    = 30

LON_MIN, LON_MAX = 65.0, 135.0
LAT_MIN, LAT_MAX = 5.0,  55.0

IGBP17_TO_6 = {
    1:"Forest",2:"Forest",3:"Forest",4:"Forest",5:"Forest",
    6:"Shrub_Savanna",7:"Shrub_Savanna",8:"Shrub_Savanna",9:"Shrub_Savanna",
    10:"Grassland",
    11:"Wetland",
    12:"Cropland_Mosaic",14:"Cropland_Mosaic",
    13:"Urban",
    15:"Snow_Ice",
    16:"Barren",
    17:"Water",
}
ALL_REGRESSION_CLASSES = [
    "Forest","Shrub_Savanna","Grassland",
    "Cropland_Mosaic","Urban","Barren",
]

# 合并图专用：固定 x 轴顺序，去除 Urban
PLOT_CLASSES   = ["Forest","Shrub_Savanna","Grassland","Cropland_Mosaic","Barren"]
PLOT_XLABELS   = ["Forest","Shrub/\nSavanna","Grassland","Cropland","Barren"]

LU_COLORS = {
    "Forest":         "#005a00",
    "Shrub_Savanna":  "#ccbb44",
    "Grassland":      "#aadd77",
    "Cropland_Mosaic":"#ffbb22",
    "Urban":          "#ff0000",
    "Barren":         "#aaaaaa",
    "Mixed":          "#dddddd",
}
COUNTRY_COLORS = {"India":"#2874a6","China":"#c0392b"}
COUNTRY_Q_COLORS = {
    "China": {"Q10":"#f5b7b1","Q50":"#e74c3c","Q90":"#7b241c"},
    "India": {"Q10":"#aed6f1","Q50":"#2874a6","Q90":"#1a2a6c"},
}

REQUIRED_NPZ_FIELDS = [
    "dominant_matrix","lu_use_years","active_classes","ref_class",
    "threshold","ii_country","jj_country","lat_grid","lon_grid",
    "lat_all","lon_all",
]

ZO_SCATTER = 3
ZO_BORDER  = 5
ZO_TEXT    = 8

ALLOWED_STEPS = [
    0.001,0.002,0.005,0.01,0.02,0.05,
    0.1,0.2,0.5,1,2,5,10,20,50,
]

YRANGE_BALB = (-2.0,  100.0)
YRANGE_BAOD = (-20.0,   2.0)
YRANGE_BINT = (-125.0, 200.0)
YRANGE_ME   = (-2.0,   90.0)

ERRBAR_LABEL = (
    "Error bars: 95% CI (±1.96 × HC0 SE)\n"
    "HC0: heteroskedasticity-robust sandwich SE"
)

LU_CONTRIB_ORDER = ["Forest","Shrub_Savanna","Grassland","Cropland_Mosaic","Barren"]
LU_CONTRIB_LABELS = {
    "Cropland_Mosaic":"Crop","Forest":"Forest",
    "Shrub_Savanna":"Shrub","Grassland":"Grassland","Barren":"Barren",
}

FIGSIZE_E_ALBPATH    = (930.0/72.0, 350.0/72.0)
YRANGE_E_ALBPATH     = (-1.5, 1.5)
MINOR_TICK_E_ALBPATH = 0.1

# ============================================================
# 工具函数
# ============================================================
def neededcount(n):
    return int(np.ceil(float(n)*VALIDITYFRAC))

def to_str_array(v):
    return np.array([x.decode() if isinstance(x,bytes) else str(x)
                     for x in np.asarray(v).ravel()])

def get_metyear(d):
    y=int(str(d)[:4]); m=int(str(d)[4:6])
    return y-1 if m in [1,2] else y

def normalize_lon(lon):
    lon=np.asarray(lon,dtype=np.float64)
    return np.where(lon<0,lon+360.0,lon)

def savefig_both(fig, path, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi_png, bbox_inches="tight")
    svg=os.path.splitext(path)[0]+".svg"
    fig.savefig(svg, dpi=dpi_svg, bbox_inches="tight", format="svg")
    plt.close(fig)
    print(f"  → {os.path.relpath(path,OUTPUT_ROOT)} + .svg", flush=True)

def print_step(msg):
    print(f"\n{'='*70}\n{msg}\n{'='*70}", flush=True)

def print_sub(msg):
    print(f"  {msg}", flush=True)

def safe_load_field(npz, cands):
    for k in cands:
        if k in npz.files: return np.asarray(npz[k])
    norm = lambda s: s.replace("_","").replace(" ","").lower()
    for k in npz.files:
        for c in cands:
            if norm(k)==norm(c): return np.asarray(npz[k])
    raise KeyError(f"找不到 {cands}，实际: {list(npz.files)}")

def align_grid(data, src_lat, src_lon, tgt_lat, tgt_lon):
    src_lat=np.asarray(src_lat,dtype=np.float64)
    src_lon=normalize_lon(src_lon)
    tgt_lat=np.asarray(tgt_lat,dtype=np.float64)
    tgt_lon=normalize_lon(tgt_lon)
    if src_lat[0]>src_lat[-1]:
        src_lat=src_lat[::-1]
        data=data[:,::-1,:] if data.ndim==3 else data[::-1,:]
    if not np.all(np.diff(src_lon)>0):
        order=np.argsort(src_lon); src_lon=src_lon[order]
        data=data[:,:,order] if data.ndim==3 else data[:,order]
    ilat=np.array([np.argmin(np.abs(src_lat-v)) for v in tgt_lat])
    ilon=np.array([np.argmin(np.abs(src_lon-v)) for v in tgt_lon])
    return data[:,ilat,:][:,:,ilon] if data.ndim==3 else data[ilat,:][:,ilon]

def npz_is_complete(path, required):
    if not os.path.exists(path): return False
    try:
        obj=np.load(path,allow_pickle=True)
        missing=[f for f in required if f not in obj.files]
        if missing:
            print_sub(f"NPZ 缺少 {missing}，重建"); return False
        return True
    except Exception as e:
        print_sub(f"NPZ 读取失败 ({e})，重建"); return False

def choose_step(vref, n_target=6):
    ideal=vref/n_target
    return min(ALLOWED_STEPS, key=lambda x: abs(x-ideal))

def sym_ticks(vref, n_target=6):
    step=choose_step(vref,n_target)
    return np.arange(-vref,vref+step,step), step

def fmt_ticks(ticks, step):
    if step<0.01:  return [f"{t:.3f}" for t in ticks]
    if step<0.1:   return [f"{t:.2f}" for t in ticks]
    if step<1:     return [f"{t:.1f}" for t in ticks]
    return [f"{int(t)}" for t in ticks]

# ============================================================
# CSV country mask
# ============================================================
def load_country_mask_csv():
    print_sub(f"读取 CSV country mask: {MASK_CSV}")
    raw       = pd.read_csv(MASK_CSV, index_col=0)
    mask_lons = np.array(raw.columns.astype(float))
    mask_lats = np.array(raw.index.astype(float))
    mask_data = raw.values.astype(np.int8)
    print_sub(f"  lat {mask_lats.min():.1f}~{mask_lats.max():.1f} ({len(mask_lats)})  "
              f"lon {mask_lons.min():.1f}~{mask_lons.max():.1f} ({len(mask_lons)})")
    print_sub(f"  India={int(np.sum(mask_data==1))}  China={int(np.sum(mask_data==2))}")
    return mask_data, mask_lats, mask_lons

def build_country_masks_from_csv(mask_data, mask_lats, mask_lons, lat_all, lon_all):
    nlat=len(lat_all); nlon=len(lon_all)
    aligned=np.zeros((nlat,nlon),dtype=np.int8)
    for i,la in enumerate(lat_all):
        di=np.abs(mask_lats-la)
        if di.min()>1.0: continue
        mi=int(np.argmin(di))
        for j,lo in enumerate(lon_all):
            dj=np.abs(mask_lons-lo)
            if dj.min()>1.0: continue
            mj=int(np.argmin(dj))
            aligned[i,j]=mask_data[mi,mj]
    masks={}
    for country,cid in COUNTRIES.items():
        masks[country]=(aligned==cid)
        print_sub(f"  {country}: {int(np.sum(masks[country]))} 格点")
    return masks

# ============================================================
# 回归工具
# ============================================================
def ols_hc0(y, X):
    y=np.asarray(y,dtype=np.float64).ravel()
    X=np.asarray(X,dtype=np.float64)
    n,k=X.shape
    if n<k+2: return None
    if np.linalg.matrix_rank(X)<k: return None
    try:
        coef,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        yhat=X@coef; e=y-yhat
        XtXi=np.linalg.inv(X.T@X)
        meat=X.T@(e[:,None]**2*X)
        vcov=XtXi@meat@XtXi
        se=np.sqrt(np.maximum(np.diag(vcov),0.))
        return coef,se,e,yhat
    except Exception: return None

def make_year_dummies(metyears):
    years=np.array(sorted(np.unique(metyears)),dtype=np.int32)
    if len(years)<=1: return np.empty((len(metyears),0),dtype=np.float64)
    return np.column_stack([(metyears==y).astype(np.float64) for y in years[1:]])

def compute_model_metrics(y, X):
    n=len(y); k=X.shape[1]
    res=ols_hc0(y,X)
    if res is None:
        return {m:np.nan for m in ["R2","AdjR2","AIC","BIC","RMSE","RSS","k"]}
    coef=res[0]; yhat=X@coef
    rss=float(np.sum((y-yhat)**2)); tss=float(np.sum((y-np.mean(y))**2))
    r2  =1-rss/tss if tss>0 else np.nan
    adj =1-(1-r2)*(n-1)/(n-k-1) if (n-k-1)>0 else np.nan
    aic =n*np.log(rss/n)+2*k if rss>0 else np.nan
    bic =n*np.log(rss/n)+k*np.log(n) if rss>0 else np.nan
    return {"R2":r2,"AdjR2":adj,"AIC":aic,"BIC":bic,
            "RMSE":float(np.sqrt(rss/n)),"RSS":rss,"k":k}

# ============================================================
# 地图设置
# ============================================================
def setup_map_ax(ax, pad=1):
    ax.set_extent([LON_MIN-pad,LON_MAX+pad,LAT_MIN-pad,LAT_MAX+pad],
                  crs=ccrs.PlateCarree())
    ax.set_facecolor("#e8f4f8")
    if os.path.exists(SHAPEFILE):
        shp=Reader(SHAPEFILE)
        ax.add_geometries(shp.geometries(),ccrs.PlateCarree(),
                          facecolor="#f5f5f0",edgecolor="#333333",
                          linewidth=0.5,zorder=ZO_BORDER)
    xt=np.arange(70,136,10); yt=np.arange(10,56,10)
    gl=ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,
                    linewidth=0.4,color="gray",alpha=0.5,
                    linestyle="--",zorder=ZO_BORDER-1)
    gl.xlocator=mticker.FixedLocator(xt.tolist())
    gl.ylocator=mticker.FixedLocator(yt.tolist())
    for lo in xt:
        if LON_MIN<=lo<=LON_MAX:
            ax.text(lo,LAT_MIN-1.2,f"{int(lo)}°E",
                    transform=ccrs.PlateCarree(),
                    ha="center",va="top",fontsize=11,zorder=ZO_TEXT)
    for la in yt:
        if LAT_MIN<=la<=LAT_MAX:
            ax.text(LON_MIN-1.2,la,f"{int(la)}°N",
                    transform=ccrs.PlateCarree(),
                    ha="right",va="center",fontsize=11,zorder=ZO_TEXT)

# ============================================================
# 数据加载
# ============================================================
def clean_rad(x):
    a=np.asarray(x,dtype=np.float32)
    return np.where(np.isfinite(a)&(a>=0.),a,np.nan)

def clean_alb(x):
    a=np.asarray(x,dtype=np.float32)
    return np.where(np.isfinite(a)&(a>0.)&(a<=1.),a,np.nan)

def clean_aod(x):
    a=np.asarray(x,dtype=np.float32)
    a[a>1e10]=np.nan
    return np.where(np.isfinite(a)&(a>=0.),a,np.nan)

def load_rad_npz(filename, cleaner=None):
    path=os.path.join(RADDIR,filename)
    obj=np.load(path,allow_pickle=True)
    data=safe_load_field(obj,["data"])
    dates=to_str_array(safe_load_field(obj,["dates"]))
    lat=np.asarray(safe_load_field(obj,["lat"]),dtype=np.float64)
    lon=np.asarray(safe_load_field(obj,["lon"]),dtype=np.float64)
    if cleaner: data=cleaner(data)
    return data.astype(np.float32),dates,lat,lon

def compute_climatology(data3d, dates):
    months=np.array([int(d[4:6]) for d in dates],dtype=np.int8)
    clim=np.full((12,*data3d.shape[1:]),np.nan,dtype=np.float32)
    for m in range(1,13):
        idx=np.where(months==m)[0]
        if not len(idx): continue
        stk=data3d[idx]; need=neededcount(len(idx))
        ok=np.sum(np.isfinite(stk),axis=0)>=need
        with np.errstate(all="ignore"):
            tmp=np.nanmean(stk,axis=0)
        clim[m-1,ok]=tmp[ok]
    return clim

def compute_anomaly(data3d, dates, clim):
    months=np.array([int(d[4:6]) for d in dates],dtype=np.int8)
    anom=np.full_like(data3d,np.nan,dtype=np.float32)
    for m in range(1,13):
        idx=np.where(months==m)[0]
        if not len(idx): continue
        anom[idx]=data3d[idx]-clim[m-1]
    return anom

# ============================================================
# LU 数据
# ============================================================
def load_fraction_year(year):
    fp=os.path.join(FRAC_DIR,f"igbp_fraction_1deg_{year}.npz")
    if not os.path.exists(fp): raise FileNotFoundError(fp)
    obj=np.load(fp,allow_pickle=True)
    frac=np.asarray(obj["fraction"],dtype=np.float32)
    lat=np.asarray(obj["lat_centers"],dtype=np.float64)
    lon=np.asarray(obj["lon_centers"],dtype=np.float64)
    if frac.shape[0]==17: frac=frac.transpose(1,2,0)
    return frac,lat,lon

def merge_to_6class(frac17):
    cls=ALL_REGRESSION_CLASSES+["Wetland","Snow_Ice","Water"]
    result={c:np.zeros(frac17.shape[:2],dtype=np.float32) for c in cls}
    for igbp,c in IGBP17_TO_6.items():
        if c in result: result[c]+=frac17[:,:,igbp-1]
    return result

def get_dominant_vectorized(frac_dict, candidates, threshold):
    excl={"Snow_Ice","Water"}
    stack=np.stack([
        frac_dict.get(c,np.zeros(list(frac_dict.values())[0].shape,dtype=np.float32))
        for c in candidates
    ],axis=0)
    argmax=np.argmax(stack,axis=0).astype(np.int8)
    max_frac=np.max(stack,axis=0).astype(np.float32)
    dom=np.where(max_frac>=threshold,argmax+1,0).astype(np.int8)
    for i,c in enumerate(candidates):
        if c in excl: dom[dom==i+1]=0
    return dom,max_frac

def rolling_mode_3yr_vectorized(dom_list, years_list):
    smooth={}
    for i,y in enumerate(years_list):
        if i<2:
            smooth[y]=dom_list[i].copy()
        else:
            d0,d1,d2=dom_list[i-2],dom_list[i-1],dom_list[i]
            nc=int(max(d0.max(),d1.max(),d2.max()))+1
            counts=np.zeros((nc,*d0.shape),dtype=np.int8)
            for dc in [d0,d1,d2]:
                for c in range(nc):
                    counts[c]+=(dc==c).astype(np.int8)
            mode=np.argmax(counts,axis=0).astype(np.int8)
            mode[np.max(counts,axis=0)==1]=d1[np.max(counts,axis=0)==1]
            smooth[y]=mode
    return smooth

# ============================================================
# Step 0：LU 分布诊断
# ============================================================
def step0_diagnose(country_masks, lat_all, lon_all):
    print_step("Step 0：LU 类别分布诊断")
    diag_year=2010
    frac17,_,_=load_fraction_year(diag_year)
    fd=merge_to_6class(frac17)
    candidates=ALL_REGRESSION_CLASSES+["Wetland","Snow_Ice","Water"]
    rows=[]
    for thresh in THRESHOLD_CANDIDATES:
        dom_int,_=get_dominant_vectorized(fd,candidates,thresh)
        for country,mask in country_masks.items():
            total=int(mask.sum())
            for ci,cls in enumerate(candidates):
                n=int(np.sum((dom_int==ci+1)&mask))
                rows.append({"threshold":thresh,"country":country,
                             "lu_class":cls,"n_grids":n,
                             "pct":round(100*n/total,2) if total else 0})
            n_mix=int(np.sum((dom_int==0)&mask))
            rows.append({"threshold":thresh,"country":country,
                         "lu_class":"Mixed","n_grids":n_mix,
                         "pct":round(100*n_mix/total,2) if total else 0})
    df_diag=pd.DataFrame(rows)
    df_diag.to_csv(os.path.join(SHARED_DIR,"S0_lu_class_distribution.csv"),index=False)
    for thresh in THRESHOLD_CANDIDATES:
        print_sub(f"\n  ── 阈值 {thresh}")
        for country in COUNTRIES:
            sub=(df_diag[(df_diag["threshold"]==thresh)&
                         (df_diag["country"]==country)&
                         (df_diag["n_grids"]>0)]
                 .sort_values("n_grids",ascending=False))
            print_sub(f"  {country}:")
            for _,r in sub.iterrows():
                ok=" ✓" if r["n_grids"]>=MIN_GRIDS_PER_CLASS else " ✗"
                print_sub(f"    {r['lu_class']:20s}: {int(r['n_grids']):4d} ({r['pct']:.1f}%){ok}")
    _plot_diagnosis(df_diag, diag_year)
    return df_diag

def _plot_diagnosis(df_diag, year):
    fig,axes=plt.subplots(len(COUNTRIES),len(THRESHOLD_CANDIDATES),
                          figsize=(18,10),sharey="row")
    fig.subplots_adjust(top=0.88,bottom=0.14,hspace=0.45,wspace=0.28)
    for ri,country in enumerate(COUNTRIES):
        for ci,thresh in enumerate(THRESHOLD_CANDIDATES):
            ax=axes[ri,ci]
            sub=(df_diag[(df_diag["country"]==country)&
                         (df_diag["threshold"]==thresh)&
                         (~df_diag["lu_class"].isin(["Mixed","Snow_Ice","Water","Wetland"]))]
                 .sort_values("n_grids",ascending=False))
            cls=sub["lu_class"].tolist(); val=sub["n_grids"].tolist()
            bars=ax.bar(range(len(cls)),val,
                        color=[LU_COLORS.get(c,"#888") for c in cls],
                        edgecolor="black",linewidth=0.7,width=0.65,zorder=3)
            for b,v in zip(bars,val):
                ax.text(b.get_x()+b.get_width()/2,
                        b.get_height()+max(val+[1])*0.02,
                        str(int(v)),ha="center",va="bottom",
                        fontsize=10,fontweight="bold",zorder=ZO_TEXT)
            ax.axhline(MIN_GRIDS_PER_CLASS,color="red",linewidth=1.4,
                       linestyle="--",alpha=0.8,zorder=4,
                       label=f"Min grids = {MIN_GRIDS_PER_CLASS}")
            ax.set_xticks(range(len(cls)))
            ax.set_xticklabels([c.replace("_","\n") for c in cls],fontsize=9)
            ax.set_title(f"Dominant threshold = {thresh}",fontsize=12,fontweight="bold")
            ax.grid(True,axis="y",alpha=0.22,zorder=0)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=10)
            if ci==0: ax.set_ylabel(f"{country}\nN grids (1°×1°)",fontsize=12)
            if ri==0 and ci==0: ax.legend(fontsize=9,framealpha=0.9)
    fig.suptitle(f"Land-cover class distribution across thresholds ({year})",
                 fontsize=13,fontweight="bold")
    savefig_both(fig,os.path.join(SHARED_DIR,"S0_diagnosis_lu_distribution.png"))

def determine_active_classes(df_diag, country):
    best_thresh=THRESHOLD_CANDIDATES[-1]; best_classes=[]
    for thresh in THRESHOLD_CANDIDATES:
        sub=df_diag[(df_diag["threshold"]==thresh)&
                    (df_diag["country"]==country)&
                    (df_diag["lu_class"].isin(ALL_REGRESSION_CLASSES))]
        valid=sub[sub["n_grids"]>=MIN_GRIDS_PER_CLASS]["lu_class"].tolist()
        if len(valid)>=2:
            best_thresh=thresh; best_classes=valid; break
    if len(best_classes)<2:
        best_thresh=THRESHOLD_CANDIDATES[-1]
        best_classes=[c for c in ALL_REGRESSION_CLASSES
                      if df_diag[(df_diag["country"]==country)&
                                 (df_diag["threshold"]==best_thresh)&
                                 (df_diag["lu_class"]==c)]["n_grids"].sum()>0]
    ref=next((r for r in ["Cropland_Mosaic","Grassland","Shrub_Savanna","Forest"]
               if r in best_classes), best_classes[0])
    print_sub(f"  {country}: 阈值={best_thresh}, 类别={best_classes}, 基准={ref}")
    return best_classes, best_thresh, ref

# ============================================================
# Step A：构建 LU
# ============================================================
def step_a_build_lu(country_masks, lat_all, lon_all, active_config):
    print_step("Step A：构建 LU 主导类别")
    results={}
    for country,(active_classes,threshold,ref_class) in active_config.items():
        outpath=os.path.join(SHARED_DIR,f"A_lu_dominant_{country.lower()}_mini.npz")
        if npz_is_complete(outpath,REQUIRED_NPZ_FIELDS):
            print_sub(f"{country}: 缓存完整，跳过")
            results[country]=np.load(outpath,allow_pickle=True)
            continue
        if os.path.exists(outpath): os.remove(outpath)
        mask=country_masks[country]; ii,jj=np.where(mask); n_grids=len(ii)
        print_sub(f"{country}: {n_grids} 格点, 阈值={threshold}")
        candidates=active_classes+[c for c in ["Wetland","Snow_Ice","Water"]
                                    if c not in active_classes]
        dom_raw_list=[]
        for year in LU_YEARS_NEEDED:
            frac17,_,_=load_fraction_year(year)
            fd=merge_to_6class(frac17)
            dom_int,_=get_dominant_vectorized(fd,candidates,threshold)
            dom_active=np.zeros_like(dom_int)
            for ai,cls in enumerate(active_classes):
                dom_active[dom_int==candidates.index(cls)+1]=ai+1
            dom_raw_list.append(dom_active.astype(np.int8))
        smooth_dict=rolling_mode_3yr_vectorized(dom_raw_list,LU_YEARS_NEEDED)
        lu_use_years=list(range(2005,2016))
        lu_dominant_use={}
        for y in lu_use_years:
            lag=y-1
            lu_dominant_use[y]=(smooth_dict[lag] if lag in smooth_dict
                                 else smooth_dict[min(smooth_dict.keys())])
        ny=len(lu_use_years)
        dominant_mat=np.zeros((ny,n_grids),dtype=np.int8)
        for t,y in enumerate(lu_use_years):
            dominant_mat[t]=lu_dominant_use[y][ii,jj]
        np.savez_compressed(outpath,
            dominant_matrix=dominant_mat,
            lu_use_years=np.array(lu_use_years,dtype=np.int32),
            active_classes=np.array(active_classes),
            ref_class=np.array([ref_class]),
            threshold=np.array([threshold]),
            ii_country=ii.astype(np.int32),
            jj_country=jj.astype(np.int32),
            lat_grid=lat_all[ii].astype(np.float32),
            lon_grid=lon_all[jj].astype(np.float32),
            lat_all=lat_all.astype(np.float32),
            lon_all=lon_all.astype(np.float32))
        print_sub(f"→ {os.path.basename(outpath)}")
        results[country]=np.load(outpath,allow_pickle=True)
    return results

# ============================================================
# Step B：构建月度面板
# ============================================================
def step_b_build_panels(lu_objs, active_config):
    print_step("Step B：构建月度面板（clearsky + allsky）")

    prist, dates_p, lat_p, lon_p   = load_rad_npz("adjpristineswup_monthly.npz",  clean_rad)
    clr,   dates_c, lat_c, lon_c   = load_rad_npz("adjclrswup_monthly.npz",        clean_rad)
    allna, dates_na,lat_na,lon_na  = load_rad_npz("adjallnoaeroswup_monthly.npz",  clean_rad)
    allflx,dates_a, lat_a, lon_a   = load_rad_npz("adjallswup_monthly.npz",        clean_rad)
    alb,   dates_alb,lat_alb,lon_alb=load_rad_npz("adjsfcalb_monthly.npz",         clean_alb)

    aod_obj  =np.load(AODLGHAP,allow_pickle=True)
    aod_data =clean_aod(safe_load_field(aod_obj,["data","aod","AOD","arr_0"]))
    aod_dates=to_str_array(safe_load_field(aod_obj,["dates","date"]))
    aod_lat  =np.asarray(safe_load_field(aod_obj,["lat","latitude"]), dtype=np.float64)
    aod_lon  =np.asarray(safe_load_field(aod_obj,["lon","longitude"]),dtype=np.float64)

    def dset(dates):
        return set(d for d in dates if DATE_START<=int(d)<=DATE_END)

    common=sorted(dset(dates_p)&dset(dates_c)&dset(dates_na)&
                  dset(dates_a)&dset(dates_alb)&dset(aod_dates))
    if not common: raise RuntimeError("公共日期为空")
    common_arr  =np.array(common)
    metyears_arr=np.array([get_metyear(d) for d in common_arr],dtype=np.int32)
    months_arr  =np.array([int(d[4:6]) for d in common_arr],   dtype=np.int8)
    print_sub(f"公共日期: {common[0]}~{common[-1]} ({len(common)} 月)")

    lat_all=np.asarray(list(lu_objs.values())[0]["lat_all"],dtype=np.float64)
    lon_all=np.asarray(list(lu_objs.values())[0]["lon_all"],dtype=np.float64)

    def sub(data,dates_src,tgt):
        return data[np.isin(to_str_array(dates_src),tgt)]

    prist_s =align_grid(sub(prist, dates_p,  common_arr),lat_p, lon_p, lat_all,lon_all)
    clr_s   =align_grid(sub(clr,   dates_c,  common_arr),lat_c, lon_c, lat_all,lon_all)
    allna_s =align_grid(sub(allna, dates_na, common_arr),lat_na,lon_na,lat_all,lon_all)
    allflx_s=align_grid(sub(allflx,dates_a,  common_arr),lat_a, lon_a, lat_all,lon_all)
    alb_s   =align_grid(sub(alb,   dates_alb,common_arr),lat_alb,lon_alb,lat_all,lon_all)
    aod_s   =align_grid(sub(aod_data,aod_dates,common_arr),aod_lat,aod_lon,lat_all,lon_all)

    adre_clear=(prist_s-clr_s).astype(np.float32)
    adre_all  =(allna_s-allflx_s).astype(np.float32)
    ace_clear =np.where(adre_clear<0,adre_clear,np.nan).astype(np.float32)
    ace_all   =np.where(adre_all  <0,adre_all,  np.nan).astype(np.float32)

    clim_clear=compute_climatology(ace_clear,common_arr)
    clim_all  =compute_climatology(ace_all,  common_arr)
    clim_alb  =compute_climatology(alb_s,    common_arr)
    clim_aod  =compute_climatology(aod_s,    common_arr)

    ace_clear_anom=compute_anomaly(ace_clear,common_arr,clim_clear)
    ace_all_anom  =compute_anomaly(ace_all,  common_arr,clim_all)
    alb_anom      =compute_anomaly(alb_s,    common_arr,clim_alb)
    aod_anom      =compute_anomaly(aod_s,    common_arr,clim_aod)

    alb_out=os.path.join(SHARED_DIR,"B_alb_anom_full.npz")
    if not os.path.exists(alb_out):
        np.savez_compressed(alb_out,alb_anom=alb_anom,dates=common_arr,
                            lat=lat_all.astype(np.float32),
                            lon=lon_all.astype(np.float32))

    panels_clear={}; panels_all={}

    for country,lu_obj in lu_objs.items():
        active_classes=active_config[country][0]
        dom_mat     =np.asarray(lu_obj["dominant_matrix"],dtype=np.int8)
        lu_use_years=np.asarray(lu_obj["lu_use_years"],   dtype=np.int32)
        ii          =np.asarray(lu_obj["ii_country"],     dtype=np.int32)
        jj          =np.asarray(lu_obj["jj_country"],     dtype=np.int32)
        lat_grid    =np.asarray(lu_obj["lat_grid"],       dtype=np.float32)
        n_grids=len(ii); ntime=len(common_arr)
        print_sub(f"\n{country}: {n_grids} 格点...")

        date_vec   =np.tile(common_arr,   n_grids)
        metyear_vec=np.tile(metyears_arr, n_grids)
        month_vec  =np.tile(months_arr,   n_grids)
        grid_vec   =np.repeat(np.arange(n_grids),ntime)
        lat_vec    =np.repeat(lat_grid,ntime)
        w_vec      =np.repeat(
            np.cos(np.deg2rad(lat_grid.astype(np.float64))).astype(np.float32),
            ntime)

        cls_map=np.array(["Mixed"]+active_classes)
        lu_int_vec=np.full(ntime*n_grids,-1,dtype=np.int8)
        for yi,y in enumerate(lu_use_years):
            my_mask=metyear_vec==y
            if not np.any(my_mask): continue
            lu_int_vec[my_mask]=dom_mat[yi,grid_vec[my_mask]]
        lu_str_vec=np.where(
            (lu_int_vec>=0)&(lu_int_vec<len(cls_map)),
            cls_map[np.clip(lu_int_vec,0,len(cls_map)-1)],
            "Unknown")

        alb_vec=alb_anom[:,ii,jj].ravel(order="F")
        aod_vec=aod_anom[:,ii,jj].ravel(order="F")

        for sky_label,ace_anom_full,panels_dict in [
            ("clearsky",ace_clear_anom,panels_clear),
            ("allsky",  ace_all_anom,  panels_all),
        ]:
            outpath=os.path.join(SKY_DIRS[sky_label],
                                 f"B_panel_{country.lower()}_mini.csv")
            rebuild=False
            if os.path.exists(outpath):
                try:
                    chk=pd.read_csv(outpath,nrows=3)
                    if "dominant_lu" not in chk.columns: rebuild=True
                except Exception: rebuild=True
            if rebuild and os.path.exists(outpath): os.remove(outpath)
            if os.path.exists(outpath) and not rebuild:
                panels_dict[country]=pd.read_csv(outpath)
                print_sub(f"  {sky_label}/{country}: panel 已存在，跳过")
                continue

            ace_vec=ace_anom_full[:,ii,jj].ravel(order="F")
            int_vec=(alb_anom[:,ii,jj]*aod_anom[:,ii,jj]).ravel(order="F")
            valid=(np.isfinite(ace_vec)&np.isfinite(alb_vec)&
                   np.isfinite(aod_vec)&(lu_int_vec>=0))
            df=pd.DataFrame({
                "country":country,"sky":sky_label,
                "grid_id":grid_vec[valid].astype(np.int32),
                "lat":lat_vec[valid],"area_weight":w_vec[valid],
                "date":date_vec[valid],
                "metyear":metyear_vec[valid].astype(np.int32),
                "month":month_vec[valid].astype(np.int8),
                "ACE_anom":ace_vec[valid].astype(np.float32),
                "ALB_anom":alb_vec[valid].astype(np.float32),
                "AOD_anom":aod_vec[valid].astype(np.float32),
                "INT_anom":int_vec[valid].astype(np.float32),
                "dominant_lu":lu_str_vec[valid],
            })
            df.to_csv(outpath,index=False)
            panels_dict[country]=df
            print_sub(f"  {sky_label}/{country}: {int(valid.sum()):,} 行")

    return panels_clear,panels_all

# ============================================================
# Step C：面板回归
# ============================================================
def run_regression_for_country(country, df, active_classes, ref_class):
    print_sub(f"\n  {country}: 类别={active_classes}, 基准={ref_class}")
    df_reg=df[df["dominant_lu"].isin(active_classes)].copy()
    if len(df_reg)<50: return None,None

    usable=[c for c in active_classes
            if (df_reg["dominant_lu"]==c).sum()>=MIN_ROWS_PER_CLASS]
    for c in active_classes:
        n=int((df_reg["dominant_lu"]==c).sum())
        print_sub(f"    {c:20s}: {n:,} 行 {'✓' if n>=MIN_ROWS_PER_CLASS else '✗ 排除'}")
    if len(usable)<2: return None,None

    if ref_class not in usable:
        ref_class=next((r for r in ["Cropland_Mosaic","Grassland","Shrub_Savanna","Forest"]
                         if r in usable), usable[0])
    df_reg=df_reg[df_reg["dominant_lu"].isin(usable)].copy()
    non_ref=[c for c in usable if c!=ref_class]

    y    =df_reg["ACE_anom"].values.astype(np.float64)
    alb  =df_reg["ALB_anom"].values.astype(np.float64)
    aod  =df_reg["AOD_anom"].values.astype(np.float64)
    int_v=df_reg["INT_anom"].values.astype(np.float64)
    lu   =df_reg["dominant_lu"].values
    yd   =make_year_dummies(df_reg["metyear"].values.astype(np.int32))

    def build_X(ia,io,ii_):
        parts=[np.ones(len(y))[:,None]]
        if ia:
            parts.append(alb[:,None])
            for c in non_ref:
                d=(lu==c).astype(np.float64); parts.append((d*alb)[:,None])
        if io:
            parts.append(aod[:,None])
            for c in non_ref:
                d=(lu==c).astype(np.float64); parts.append((d*aod)[:,None])
        if ii_:
            parts.append(int_v[:,None])
            for c in non_ref:
                d=(lu==c).astype(np.float64); parts.append((d*int_v)[:,None])
        if yd.shape[1]>0: parts.append(yd)
        return np.column_stack(parts)

    X_full=build_X(True,True,True)
    result=ols_hc0(y,X_full)
    if result is None: return None,None
    coef,se,resid,yhat=result
    n,k=X_full.shape
    tval=coef/np.where(se>0,se,np.nan)
    pval=2*(1-stats.t.cdf(np.abs(tval),df=n-k))

    n_extra=len(non_ref); idx=1
    alb_ri=idx; alb_ex=list(range(idx+1,idx+1+n_extra)); idx+=1+n_extra
    aod_ri=idx; aod_ex=list(range(idx+1,idx+1+n_extra)); idx+=1+n_extra
    int_ri=idx; int_ex=list(range(idx+1,idx+1+n_extra)); idx+=1+n_extra

    rows=[]
    for param,ri_,ex in [("beta_ALB",alb_ri,alb_ex),
                          ("beta_AOD",aod_ri,aod_ex),
                          ("beta_INT",int_ri,int_ex)]:
        rows.append({"country":country,"lu_class":ref_class,"param":param,
                     "coef":float(coef[ri_]),"se_hc0":float(se[ri_]),
                     "pval":float(pval[ri_]),
                     "ci95_lo":float(coef[ri_]-1.96*se[ri_]),
                     "ci95_hi":float(coef[ri_]+1.96*se[ri_]),"note":"reference"})
        for i_cls,cls in enumerate(non_ref):
            b  =float(coef[ri_])+float(coef[ex[i_cls]])
            se_=float(np.sqrt(max(se[ri_],0)**2+max(se[ex[i_cls]],0)**2))
            pv =float(2*(1-stats.t.cdf(abs(b/se_) if se_>0 else 0,df=n-k)))
            rows.append({"country":country,"lu_class":cls,"param":param,
                         "coef":b,"se_hc0":se_,"pval":pv,
                         "ci95_lo":b-1.96*se_,"ci95_hi":b+1.96*se_,
                         "note":f"ref={ref_class}+interaction"})
    df_coef=pd.DataFrame(rows)

    sst=float(np.sum((y-np.mean(y))**2)); nested_rows=[]
    for label,ia,io,ii_ in [("M0: FE only",False,False,False),
                              ("M1: +AOD by LU",False,True,False),
                              ("M2: +ALB by LU",True,True,False),
                              ("M3: +INT by LU",True,True,True)]:
        Xb=build_X(ia,io,ii_); res=ols_hc0(y,Xb)
        r2=1-np.sum((y-Xb@res[0])**2)/sst if (res and sst>0) else np.nan
        nested_rows.append({"country":country,"model":label,"r2":r2})
    for i in range(1,4):
        nested_rows[i]["delta_r2"]=(nested_rows[i]["r2"]-nested_rows[i-1]["r2"]
                                    if all(np.isfinite([nested_rows[i]["r2"],
                                                        nested_rows[i-1]["r2"]]))
                                    else np.nan)
    nested_rows[0]["delta_r2"]=np.nan
    return df_coef,pd.DataFrame(nested_rows)

def step_c_regression(panels, active_config, sky_dir):
    print_step(f"Step C：面板回归  [{os.path.basename(sky_dir)}]")
    all_coef=[]; all_nested=[]
    for country,df in panels.items():
        active_classes,_,ref_class=active_config[country]
        dc,dn=run_regression_for_country(country,df,active_classes,ref_class)
        if dc is not None:
            all_coef.append(dc); all_nested.append(dn)
    if not all_coef: return None,None
    df_coef_all  =pd.concat(all_coef,  ignore_index=True)
    df_nested_all=pd.concat(all_nested,ignore_index=True)
    df_coef_all.to_csv(  os.path.join(sky_dir,"C_mini_coefficients_all.csv"),index=False)
    df_nested_all.to_csv(os.path.join(sky_dir,"C_nested_r2_all.csv"),       index=False)
    return df_coef_all,df_nested_all

# ============================================================
# 工具：sig / bbox / errbar
# ============================================================
def _get_sig_label(p):
    if p<0.001: return "p<0.001"
    if p<0.01:  return "p<0.01"
    if p<0.05:  return "p<0.05"
    return "n.s."

def _sig_bbox(p):
    if p<0.05:
        return dict(boxstyle="round,pad=0.25",facecolor="#d5f5e3",
                    edgecolor="#27ae60",linewidth=1.2,alpha=0.92)
    return dict(boxstyle="round,pad=0.25",facecolor="#fdebd0",
                edgecolor="#e59866",linewidth=1.2,alpha=0.92)

def _add_errbar_annotation(ax, text=ERRBAR_LABEL):
    ax.text(0.02,0.98,text,transform=ax.transAxes,fontsize=8.5,
            va="top",ha="left",style="italic",color="#444444",zorder=ZO_TEXT+2,
            bbox=dict(boxstyle="round,pad=0.30",facecolor="white",
                      alpha=0.88,edgecolor="#aaaaaa",linewidth=0.7))

def _nc_sky_label(sky_label):
    if sky_label=="clearsky":
        return "clear-sky (adj. pristine − adj. clear-sky)"
    return "all-sky (adj. all-sky no aerosol − adj. all-sky)"

def _coef_bar_ax(ax, sub, classes, xlabels, ylabel, country_title,
                 country_color, fixed_ylim=None, annotate_values=True):
    """通用 bar 绘制，classes/xlabels 已按调用方指定顺序传入。"""
    coefs=[float(sub.loc[c,"coef"])   if c in sub.index else np.nan for c in classes]
    ses  =[float(sub.loc[c,"se_hc0"]) if c in sub.index else np.nan for c in classes]
    pvs  =[float(sub.loc[c,"pval"])   if c in sub.index else np.nan for c in classes]
    x=np.arange(len(classes))

    ax.bar(x,coefs,color=[LU_COLORS.get(c,"#888") for c in classes],
           edgecolor="black",linewidth=0.9,width=0.55,zorder=3)
    ax.errorbar(x,coefs,
                yerr=[1.96*s if np.isfinite(s) else 0 for s in ses],
                fmt="none",color="black",capsize=5,linewidth=1.5,zorder=4)
    ax.axhline(0,color="black",linewidth=0.9,linestyle="--",zorder=2)
    if fixed_ylim: ax.set_ylim(fixed_ylim)

    cur=ax.get_ylim(); rng=cur[1]-cur[0]
    for xi,(cls,coef,se,p) in enumerate(zip(classes,coefs,ses,pvs)):
        if not np.isfinite(coef): continue
        err=1.96*se if np.isfinite(se) else 0
        # 数值标注
        if annotate_values:
            ax.text(xi, coef+err+0.01*rng,
                    f"{coef:.2f}",
                    ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold",
                    color="black", zorder=ZO_TEXT+1)
        # sig label
        if np.isfinite(p):
            ypos=min(coef+err+0.07*rng, cur[1]-0.04*rng)
            ax.text(xi,ypos,_get_sig_label(p),ha="center",va="bottom",
                    fontsize=9.5,fontweight="bold",zorder=ZO_TEXT,bbox=_sig_bbox(p))

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels,fontsize=11)
    ax.set_ylabel(ylabel,fontsize=12)
    ax.set_title(country_title,fontsize=14,fontweight="bold",color=country_color)
    ax.grid(True,axis="y",alpha=0.22,zorder=0)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    _add_errbar_annotation(ax)

# ============================================================
# Step D：独立系数图
# ============================================================
def step_d_figures(df_coef, panels, sky_dir, sky_label):
    print_step(f"Step D：系数图  [{sky_label}]")
    if df_coef is None: return
    countries=df_coef["country"].unique().tolist()
    ncols=len(countries); sky_nc=_nc_sky_label(sky_label)

    for param,fname,ylabel,ylim,suptitle in [
        ("beta_ALB","D_fig1_beta_ALB.png",
         r"$\hat{\beta}_{\rm ALB}$  (W m$^{-2}$ per unit ALB)",
         YRANGE_BALB,r"Estimated $\hat{\beta}_{\rm ALB}$"),
        ("beta_AOD","D_fig2_beta_AOD.png",
         r"$\hat{\beta}_{\rm AOD}$  (W m$^{-2}$ per unit AOD)",
         YRANGE_BAOD,r"Estimated $\hat{\beta}_{\rm AOD}$"),
        ("beta_INT","D_fig3_beta_INT.png",
         r"$\hat{\beta}_{\rm INT}$  (W m$^{-2}$ per unit ALB per unit AOD)",
         YRANGE_BINT,r"Estimated $\hat{\beta}_{\rm INT}$"),
    ]:
        fig,axes=plt.subplots(1,ncols,figsize=(8*ncols,7.0),sharey=False)
        if ncols==1: axes=[axes]
        fig.subplots_adjust(top=0.84,bottom=0.22,wspace=0.38)
        for ax,country in zip(axes,countries):
            sub=df_coef[(df_coef["country"]==country)&
                        (df_coef["param"]==param)].set_index("lu_class")
            if sub.empty: continue
            # 独立图保留原始类别顺序（含 Urban），不强制 PLOT_CLASSES
            cls_avail=[c for c in sub.index.tolist()]
            xlbls=[c.replace("_","\n") for c in cls_avail]
            _coef_bar_ax(ax,sub,cls_avail,xlbls,ylabel,
                         country,COUNTRY_COLORS.get(country,"black"),ylim)
        fig.suptitle(f"{suptitle}\n{sky_nc}",fontsize=13,fontweight="bold",y=0.97)
        savefig_both(fig,os.path.join(sky_dir,fname))

    # D_fig4 ME by AOD（独立图，同样保留原始类别）
    fig,axes=plt.subplots(1,ncols,figsize=(9*ncols,6.5),sharey=False)
    if ncols==1: axes=[axes]
    fig.subplots_adjust(top=0.84,bottom=0.20,wspace=0.35)
    for ax,country in zip(axes,countries):
        df_c=panels.get(country)
        sub_c=df_coef[df_coef["country"]==country]
        cls_c=sub_c[sub_c["param"]=="beta_ALB"]["lu_class"].tolist()
        if not cls_c or df_c is None: continue
        df_v=df_c[df_c["dominant_lu"].isin(cls_c)]
        q_vals={"Q10":float(np.nanpercentile(df_v["AOD_anom"],10)),
                "Q50":float(np.nanpercentile(df_v["AOD_anom"],50)),
                "Q90":float(np.nanpercentile(df_v["AOD_anom"],90))}
        qcols=COUNTRY_Q_COLORS.get(country,
               {"Q10":"#d5dbdb","Q50":"#808b96","Q90":"#212f3d"})
        x=np.arange(len(cls_c)); width=0.22
        for qi,(ql,qv) in enumerate(q_vals.items()):
            mes=[]; ses=[]
            for cls in cls_c:
                ra=sub_c[(sub_c["param"]=="beta_ALB")&(sub_c["lu_class"]==cls)]
                ri=sub_c[(sub_c["param"]=="beta_INT")&(sub_c["lu_class"]==cls)]
                if ra.empty or ri.empty:
                    mes.append(np.nan); ses.append(np.nan); continue
                b1=float(ra.iloc[0]["coef"]); b12=float(ri.iloc[0]["coef"])
                s1=float(ra.iloc[0]["se_hc0"]); s12=float(ri.iloc[0]["se_hc0"])
                mes.append(b1+b12*qv)
                ses.append(float(np.sqrt(s1**2+(qv*s12)**2)))
            xpos=x+(qi-1)*width
            ax.bar(xpos,mes,width=width,color=qcols[ql],edgecolor="black",
                   linewidth=0.8,zorder=3,label=f"AOD' {ql} = {qv:.4f}")
            ax.errorbar(xpos,mes,
                        yerr=[1.96*s if np.isfinite(s) else 0 for s in ses],
                        fmt="none",color="black",capsize=4,linewidth=1.2,zorder=4)
        ax.axhline(0,color="black",linewidth=0.9,linestyle="--",zorder=2)
        ax.set_ylim(YRANGE_ME)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_","\n") for c in cls_c],fontsize=11)
        ax.set_ylabel(r"ME = $\hat{\beta}_{\rm ALB}$ + $\hat{\beta}_{\rm INT}$ × AOD$'$"
                      "\n(W m$^{-2}$ per unit ALB)",fontsize=12)
        ax.set_title(country,fontsize=14,fontweight="bold",
                     color=COUNTRY_COLORS.get(country,"black"))
        ax.legend(fontsize=10,framealpha=0.92,loc="upper right")
        ax.grid(True,axis="y",alpha=0.22,zorder=0)
        ax.tick_params(labelsize=11)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        _add_errbar_annotation(ax)
    fig.suptitle(r"Marginal effect of surface albedo on ACE across AOD$'$ quantiles"
                 f"\n{sky_nc}",fontsize=13,fontweight="bold",y=0.97)
    savefig_both(fig,os.path.join(sky_dir,"D_fig4_ME_by_AOD.png"))

# ============================================================
# Step E：ΔALB & Direct_base
# ============================================================
def compute_delta_alb():
    out_npz=os.path.join(SHARED_DIR,"E_delta_alb_map.npz")
    if os.path.exists(out_npz):
        obj=np.load(out_npz,allow_pickle=True)
        return (np.asarray(obj["delta_alb"]),np.asarray(obj["slope"]),
                np.asarray(obj["lat"]),np.asarray(obj["lon"]))
    print_sub("计算 ΔALB...")
    alb_obj =np.load(os.path.join(SHARED_DIR,"B_alb_anom_full.npz"),allow_pickle=True)
    alb_anom=np.asarray(alb_obj["alb_anom"],dtype=np.float32)
    dates   =to_str_array(alb_obj["dates"])
    lat_all =np.asarray(alb_obj["lat"],dtype=np.float64)
    lon_all =np.asarray(alb_obj["lon"],dtype=np.float64)
    metyears=np.array([get_metyear(d) for d in dates],dtype=np.int32)
    uniq_yr =np.array(sorted(np.unique(
        metyears[(metyears>=STUDY_YEARS[0])&(metyears<=STUDY_YEARS[-1])])))
    nlat,nlon=alb_anom.shape[1:]
    annual=np.full((len(uniq_yr),nlat,nlon),np.nan,dtype=np.float32)
    for yi,y in enumerate(uniq_yr):
        idx=np.where(metyears==y)[0]
        if len(idx)<9: continue
        stk=alb_anom[idx]; need=neededcount(len(idx))
        ok=np.sum(np.isfinite(stk),axis=0)>=need
        with np.errstate(all="ignore"):
            tmp=np.nanmean(stk,axis=0)
        annual[yi,ok]=tmp[ok]
    slope_map=np.full((nlat,nlon),np.nan,dtype=np.float32)
    yr_arr=uniq_yr.astype(np.float64)
    for i in range(nlat):
        for j in range(nlon):
            ts=annual[:,i,j]; ok=np.isfinite(ts)
            if ok.sum()<int(0.8*len(uniq_yr)): continue
            try: slope_map[i,j]=float(theilslopes(ts[ok],yr_arr[ok])[0])
            except Exception: pass
    delta_alb_map=(slope_map*DELTA_ALB_SPAN).astype(np.float32)
    np.savez_compressed(out_npz,delta_alb=delta_alb_map,slope=slope_map,
                        lat=lat_all.astype(np.float32),
                        lon=lon_all.astype(np.float32))
    return delta_alb_map,slope_map,lat_all,lon_all

def compute_direct_base_for_sky(df_coef, lu_objs, active_config,
                                 delta_alb_map, lat_all, lon_all,
                                 sky_dir, sky_label):
    print_step(f"Step E：Direct_base  [{sky_label}]")
    results={}
    for country in lu_objs:
        lu_obj=lu_objs[country]
        active_classes=active_config[country][0]
        ii  =np.asarray(lu_obj["ii_country"],dtype=np.int32)
        jj  =np.asarray(lu_obj["jj_country"],dtype=np.int32)
        lat_g=np.asarray(lu_obj["lat_grid"],dtype=np.float32)
        lon_g=np.asarray(lu_obj["lon_grid"],dtype=np.float32)
        dom_mat=np.asarray(lu_obj["dominant_matrix"],dtype=np.int8)
        ly=np.asarray(lu_obj["lu_use_years"],dtype=np.int32)
        mid=2010
        yi_mid=int(np.where(ly==mid)[0][0]) if mid in ly else len(ly)//2
        dom_mid=dom_mat[yi_mid]
        cls_map=np.array(["Mixed"]+active_classes)
        lu_vec=cls_map[np.clip(dom_mid,0,len(cls_map)-1)]
        beta_map={cls:float(df_coef[(df_coef["country"]==country)&
                                     (df_coef["param"]=="beta_ALB")&
                                     (df_coef["lu_class"]==cls)].iloc[0]["coef"])
                  for cls in active_classes
                  if len(df_coef[(df_coef["country"]==country)&
                                  (df_coef["param"]=="beta_ALB")&
                                  (df_coef["lu_class"]==cls)])>0}
        beta_vec=np.array([beta_map.get(c,np.nan) for c in lu_vec],dtype=np.float32)
        delta_vec=delta_alb_map[ii,jj]
        direct_vec=beta_vec*delta_vec
        df_r=pd.DataFrame({"country":country,"sky":sky_label,
                           "grid_id":np.arange(len(ii)),
                           "lat":lat_g,"lon":lon_g,"lu_class":lu_vec,
                           "beta1":beta_vec,"delta_alb":delta_vec,
                           "direct_base":direct_vec})
        df_r.dropna(subset=["direct_base"],inplace=True)
        n_pos=int((df_r["direct_base"]>0).sum())
        n_neg=int((df_r["direct_base"]<0).sum())
        mn=float(df_r["direct_base"].mean())
        print_sub(f"  {country}: n={len(df_r)}, warming={n_pos}, "
                  f"cooling={n_neg}, mean={mn:.4f}")
        df_r.to_csv(os.path.join(sky_dir,f"E_direct_base_{country.lower()}.csv"),
                    index=False)
        results[country]=df_r
    return results

def plot_direct_base_map(direct_results_sky_dict, delta_alb_map,
                          lat_all, lon_all, india_mask, china_mask):
    print_sub("绘制 Direct_base 地图...")
    combined_mask=india_mask|china_mask
    ii_c,jj_c=np.where(combined_mask)
    lats_c=lat_all[ii_c]; lons_c=lon_all[jj_c]
    vals_d=delta_alb_map[ii_c,jj_c]; fin_m=np.isfinite(vals_d)

    fig,ax=plt.subplots(figsize=(14,8),subplot_kw={"projection":ccrs.PlateCarree()})
    setup_map_ax(ax,pad=1)
    vref=float(np.nanpercentile(np.abs(vals_d[fin_m]),90)) if fin_m.any() else 0.01
    ticks,step=sym_ticks(vref)
    sc=ax.scatter(lons_c[fin_m],lats_c[fin_m],c=vals_d[fin_m],
                  cmap="RdBu_r",vmin=-vref,vmax=vref,s=20,marker="s",
                  edgecolors="none",transform=ccrs.PlateCarree(),zorder=ZO_SCATTER)
    cb=plt.colorbar(sc,ax=ax,orientation="horizontal",pad=0.06,
                    shrink=0.7,extend="both",ticks=ticks)
    cb.set_label(f"ΔALB = Theil-Sen slope × {DELTA_ALB_SPAN} yr  (dimensionless)",fontsize=13)
    cb.ax.set_xticklabels(fmt_ticks(ticks,step),fontsize=11)
    for country,(xt_,yt_) in [("India",(78,10)),("China",(105,38))]:
        ax.text(xt_,yt_,country,transform=ccrs.PlateCarree(),fontsize=13,
                fontweight="bold",color=COUNTRY_COLORS[country],zorder=ZO_TEXT,
                bbox=dict(boxstyle="round,pad=0.3",facecolor="white",alpha=0.8))
    ax.set_title(f"Cumulative ΔALB (Theil-Sen × {DELTA_ALB_SPAN} yr)",
                 fontsize=14,fontweight="bold")
    savefig_both(fig,os.path.join(SHARED_DIR,"E_fig1_delta_alb_map.png"))

    sky_labels=list(direct_results_sky_dict.keys())
    countries_d=list(list(direct_results_sky_dict.values())[0].keys())
    n_sky=len(sky_labels); n_ctr=len(countries_d)
    fig,axes=plt.subplots(n_sky,n_ctr,figsize=(12*n_ctr,9*n_sky),
                           subplot_kw={"projection":ccrs.PlateCarree()})
    if n_ctr==1: axes=axes[:,np.newaxis]
    fig.subplots_adjust(top=0.92,hspace=0.12,wspace=0.08)
    all_db=[]
    for dr_dict in direct_results_sky_dict.values():
        for df_r in dr_dict.values():
            all_db.extend(df_r["direct_base"].dropna().tolist())
    vref_db=float(np.nanpercentile(np.abs(all_db),90)) if all_db else 0.1
    ticks_db,step_db=sym_ticks(vref_db); sc_last=None
    for ri,sky in enumerate(sky_labels):
        dr_dict=direct_results_sky_dict[sky]
        for ci,country in enumerate(countries_d):
            ax=axes[ri,ci]; setup_map_ax(ax,pad=1)
            df_r=dr_dict.get(country)
            if df_r is None or len(df_r)==0: continue
            fin=df_r.dropna(subset=["direct_base"])
            sc=ax.scatter(fin["lon"],fin["lat"],c=fin["direct_base"],
                          cmap="RdBu_r",vmin=-vref_db,vmax=vref_db,
                          s=22,marker="s",edgecolors="none",
                          transform=ccrs.PlateCarree(),zorder=ZO_SCATTER)
            sc_last=sc
            n_pos=int((fin["direct_base"]>0).sum()); n_neg=int((fin["direct_base"]<0).sum())
            ax.text(0.02,0.97,
                    f"Warming={n_pos} / Cooling={n_neg}\n"
                    f"Mean = {float(fin['direct_base'].mean()):+.3f} W m⁻²",
                    transform=ax.transAxes,fontsize=10,va="top",
                    color=COUNTRY_COLORS.get(country,"black"),fontweight="bold",
                    zorder=ZO_TEXT,
                    bbox=dict(boxstyle="round,pad=0.3",facecolor="white",alpha=0.85))
            ax.set_title(f"{country}  |  {_nc_sky_label(sky)}",fontsize=12,
                         fontweight="bold",color=COUNTRY_COLORS.get(country,"black"))
    if sc_last:
        cbar_ax=fig.add_axes([0.15,0.04,0.70,0.015])
        cb2=plt.colorbar(sc_last,cax=cbar_ax,orientation="horizontal",
                         extend="both",ticks=ticks_db)
        cb2.set_label(r"Direct$_{\rm base}$ = $\hat{\beta}_{\rm ALB} \times \Delta$ALB"
                      "  (W m$^{-2}$)",fontsize=13)
        cb2.ax.set_xticklabels(fmt_ticks(ticks_db,step_db),fontsize=11)
    fig.suptitle(r"Direct$_{\rm base}$ = $\hat{\beta}_{\rm ALB} \times \Delta$ALB"
                 "  |  clear-sky vs all-sky",fontsize=14,fontweight="bold",y=0.97)
    savefig_both(fig,os.path.join(SHARED_DIR,"E_fig2_direct_base_map.png"))

def plot_direct_base_bar_for_sky(direct_results, sky_dir, sky_label):
    print_sub(f"  绘制 {sky_label} Direct_base 条形图...")
    countries=list(direct_results.keys()); ncols=len(countries)
    all_means=[]; all_stds=[]
    for df_r in direct_results.values():
        for cls in ALL_REGRESSION_CLASSES:
            sub=df_r[df_r["lu_class"]==cls]
            if len(sub)==0: continue
            all_means.append(float(sub["direct_base"].mean()))
            all_stds.append(float(sub["direct_base"].std()))
    if all_means:
        gmax=max(abs(m)+s for m,s in zip(all_means,all_stds)
                 if np.isfinite(m) and np.isfinite(s))
        shared_ylim=(-gmax*1.2,gmax*1.2)
    else: shared_ylim=(-0.05,0.05)

    fig,axes=plt.subplots(1,ncols,figsize=(10*ncols,6.5),sharey=False)
    if ncols==1: axes=[axes]
    fig.subplots_adjust(top=0.84,bottom=0.22,wspace=0.35)
    for ax,country in zip(axes,countries):
        df_r=direct_results[country]
        classes=[c for c in ALL_REGRESSION_CLASSES if c in df_r["lu_class"].unique()]
        means=[float(df_r[df_r["lu_class"]==c]["direct_base"].mean()) for c in classes]
        stds =[float(df_r[df_r["lu_class"]==c]["direct_base"].std())  for c in classes]
        x=np.arange(len(classes))
        ax.bar(x,means,color=[LU_COLORS.get(c,"#888") for c in classes],
               edgecolor="black",linewidth=0.9,width=0.55,zorder=3)
        ax.errorbar(x,means,yerr=stds,fmt="none",color="black",
                    capsize=5,linewidth=1.5,zorder=4)
        ax.axhline(0,color="black",linewidth=0.9,linestyle="--",zorder=2)
        ax.set_ylim(shared_ylim)
        yrange=shared_ylim[1]-shared_ylim[0]
        for xi,(cls,mn,std) in enumerate(zip(classes,means,stds)):
            n=len(df_r[df_r["lu_class"]==cls])
            if not (np.isfinite(mn) and np.isfinite(std)): continue
            ypos=mn+std+yrange*0.04
            ax.text(xi,ypos,f"n={n}\n{mn:+.3f}",ha="center",va="bottom",
                    fontsize=10,fontweight="bold",zorder=ZO_TEXT,
                    bbox=dict(boxstyle="round,pad=0.2",facecolor="white",
                              alpha=0.88,edgecolor="#aaaaaa",linewidth=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_","\n") for c in classes],fontsize=11)
        ax.set_ylabel(r"Direct$_{\rm base}$ = $\hat{\beta}_{\rm ALB} \times \Delta$ALB"
                      "  (W m$^{-2}$)",fontsize=12)
        ax.set_title(country,fontsize=14,fontweight="bold",
                     color=COUNTRY_COLORS.get(country,"black"))
        ax.grid(True,axis="y",alpha=0.22,zorder=0)
        ax.tick_params(labelsize=11)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        _add_errbar_annotation(ax,"Error bars: ±1 std across grid cells")
    fig.suptitle(r"Direct$_{\rm base}$ by land-cover class"
                 f"\n{_nc_sky_label(sky_label)}",
                 fontsize=13,fontweight="bold",y=0.97)
    savefig_both(fig,os.path.join(sky_dir,"E_fig3_direct_base_bar.png"))

# ============================================================
# Step E2：ALB-path contribution by AOD' quantile
# ============================================================
def _lookup_coef_se(df_coef, country, lu_class, param):
    row=df_coef[(df_coef["country"]==country)&
                (df_coef["lu_class"]==lu_class)&
                (df_coef["param"]==param)]
    if row.empty: return np.nan,np.nan
    return float(row.iloc[0]["coef"]),float(row.iloc[0]["se_hc0"])

def compute_alb_path_contribution(df_coef, panels, lu_objs, active_config,
                                   delta_alb_map, sky_dir, sky_label):
    print_step(f"Step E2：ALB-path contribution  [{sky_label}]")
    rows=[]
    for country in ["India","China"]:
        if country not in lu_objs or country not in panels: continue
        df_panel=panels[country]
        active_classes=active_config[country][0]
        df_valid=df_panel[df_panel["dominant_lu"].isin(active_classes)].copy()
        if df_valid.empty: continue
        q_values={"Q10":float(np.nanpercentile(df_valid["AOD_anom"],10)),
                  "Q50":float(np.nanpercentile(df_valid["AOD_anom"],50)),
                  "Q90":float(np.nanpercentile(df_valid["AOD_anom"],90))}
        lu_obj  =lu_objs[country]
        ii      =np.asarray(lu_obj["ii_country"],dtype=np.int32)
        jj      =np.asarray(lu_obj["jj_country"],dtype=np.int32)
        dom_mat =np.asarray(lu_obj["dominant_matrix"],dtype=np.int8)
        ly      =np.asarray(lu_obj["lu_use_years"],dtype=np.int32)
        mid=2010
        yi_mid=int(np.where(ly==mid)[0][0]) if mid in ly else len(ly)//2
        dom_mid=dom_mat[yi_mid]
        cls_map=np.array(["Mixed"]+active_classes)
        lu_vec=cls_map[np.clip(dom_mid,0,len(cls_map)-1)]
        delta_vec_all=delta_alb_map[ii,jj].astype(np.float64)
        for lu_class in LU_CONTRIB_ORDER:
            b_alb,se_alb=_lookup_coef_se(df_coef,country,lu_class,"beta_ALB")
            b_int,se_int=_lookup_coef_se(df_coef,country,lu_class,"beta_INT")
            class_mask=lu_vec==lu_class
            delta_vec=delta_vec_all[class_mask]
            delta_vec=delta_vec[np.isfinite(delta_vec)]
            for q_label,q_val in q_values.items():
                if (lu_class not in active_classes or
                    not np.isfinite(b_alb) or not np.isfinite(b_int) or
                    len(delta_vec)==0):
                    rows.append({"country":country,"sky":sky_label,
                                 "lu_class":lu_class,
                                 "lu_label":LU_CONTRIB_LABELS.get(lu_class,lu_class),
                                 "AOD_quantile":q_label,"AOD_anom_value":q_val,
                                 "beta_ALB":b_alb,"se_ALB_hc0":se_alb,
                                 "beta_INT":b_int,"se_INT_hc0":se_int,
                                 "ME_ALB":np.nan,"ME_se_hc0":np.nan,"n_grids":0,
                                 "delta_alb_mean":np.nan,"delta_alb_std":np.nan,
                                 "contribution_mean":np.nan,"contribution_std":np.nan})
                    continue
                me    =b_alb+b_int*q_val
                me_se =np.sqrt(se_alb**2+(q_val*se_int)**2)
                contrib=me*delta_vec
                n_g   =int(np.sum(np.isfinite(contrib)))
                rows.append({"country":country,"sky":sky_label,
                             "lu_class":lu_class,
                             "lu_label":LU_CONTRIB_LABELS.get(lu_class,lu_class),
                             "AOD_quantile":q_label,"AOD_anom_value":q_val,
                             "beta_ALB":b_alb,"se_ALB_hc0":se_alb,
                             "beta_INT":b_int,"se_INT_hc0":se_int,
                             "ME_ALB":me,"ME_se_hc0":me_se,"n_grids":n_g,
                             "delta_alb_mean":float(np.nanmean(delta_vec)) if len(delta_vec) else np.nan,
                             "delta_alb_std": float(np.nanstd(delta_vec,ddof=1)) if len(delta_vec)>1 else 0.,
                             "contribution_mean":float(np.nanmean(contrib)) if n_g else np.nan,
                             "contribution_std": float(np.nanstd(contrib,ddof=1)) if n_g>1 else 0.})
    df_out=pd.DataFrame(rows)
    out_csv=os.path.join(sky_dir,"E_ALB_path_contribution_by_AOD_LU.csv")
    df_out.to_csv(out_csv,index=False)
    print_sub(f"→ {os.path.relpath(out_csv,OUTPUT_ROOT)}")
    return df_out

def plot_alb_path_contribution(df_contrib, sky_dir, sky_label):
    """独立的 E_fig4（原始尺寸，India 左 China 右）。"""
    print_sub(f"  绘制 {sky_label} ALB-path contribution...")
    if df_contrib is None or df_contrib.empty: return
    _draw_albpath_axes(df_contrib, sky_label,
                       os.path.join(sky_dir,"E_fig4_ALB_path_contribution_by_AOD_LU.png"),
                       figsize=FIGSIZE_E_ALBPATH,
                       annotate_values=True)

def _draw_albpath_axes(df_contrib, sky_label, outpath,
                       figsize=FIGSIZE_E_ALBPATH, annotate_values=True):
    """
    核心绘制函数，供独立 E_fig4 和合并 DE 图复用。
    返回 (fig, axes_list) 或直接保存（当 outpath 不为 None）。
    """
    quantiles=["Q10","Q50","Q90"]
    x=np.arange(len(LU_CONTRIB_ORDER),dtype=np.float64); width=0.22

    fig,axes=plt.subplots(1,2,figsize=figsize,sharey=True)
    fig.subplots_adjust(left=0.075,right=0.985,bottom=0.25,top=0.78,wspace=0.10)

    for ax,country in zip(axes,["India","China"]):
        sub_c=df_contrib[df_contrib["country"]==country].copy()
        qcols=COUNTRY_Q_COLORS[country]
        for qi,q_label in enumerate(quantiles):
            means=[]; stds=[]
            xpos=x+(qi-1)*width
            for lu_class in LU_CONTRIB_ORDER:
                row=sub_c[(sub_c["lu_class"]==lu_class)&
                          (sub_c["AOD_quantile"]==q_label)]
                if row.empty: means.append(np.nan); stds.append(np.nan); continue
                v=float(row.iloc[0]["contribution_mean"])
                e=float(row.iloc[0]["contribution_std"])
                means.append(v if np.isfinite(v) else np.nan)
                stds.append( e if np.isfinite(e) else np.nan)
            means_a=np.asarray(means); stds_a=np.asarray(stds)
            finite=np.isfinite(means_a)
            if not np.any(finite): continue
            ax.bar(xpos[finite],means_a[finite],width=width*0.92,
                   color=qcols[q_label],edgecolor="black",linewidth=0.8,
                   zorder=3,label=f"AOD' {q_label}")
            ax.errorbar(xpos[finite],means_a[finite],yerr=stds_a[finite],
                        fmt="none",color="black",capsize=3,linewidth=1.0,zorder=4)
            if annotate_values:
                for xx,yy in zip(xpos[finite],means_a[finite]):
                    offset=0.04
                    if yy>=0:
                        label_y=min(yy+offset,YRANGE_E_ALBPATH[1]-0.06); va="bottom"
                    else:
                        label_y=max(yy-offset,YRANGE_E_ALBPATH[0]+0.06); va="top"
                    ax.text(xx,label_y,f"{yy:.2f}",ha="center",va=va,
                            fontsize=7.5,rotation=90,fontweight="bold",
                            color="black",zorder=ZO_TEXT)

        ax.axhline(0,color="black",linewidth=0.9,linestyle="--",zorder=2)
        ax.set_ylim(YRANGE_E_ALBPATH)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(MINOR_TICK_E_ALBPATH))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(axis="y",which="major",labelsize=10,length=4)
        ax.tick_params(axis="y",which="minor",length=2.5,labelleft=False)
        ax.set_xticks(x)
        ax.set_xticklabels([LU_CONTRIB_LABELS[c] for c in LU_CONTRIB_ORDER],
                           fontsize=9,rotation=0)
        ax.set_title(country,fontsize=13,fontweight="bold",
                     color=COUNTRY_COLORS[country])
        ax.grid(True,axis="y",which="major",alpha=0.25,zorder=0)
        ax.grid(True,axis="y",which="minor",alpha=0.10,zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if country=="India":
            ax.set_ylabel("ALB-path contribution to ACE\n"
                          r"$(\hat{\beta}_{\rm ALB}+\hat{\beta}_{\rm INT}\times AOD'_q)\times \Delta$ALB"
                          "\n(W m$^{-2}$)",fontsize=10)
        if country=="China":
            ax.legend(fontsize=8.5,framealpha=0.92,loc="upper right",
                      title="AOD' quantile",title_fontsize=8.5)
        ax.text(0.02,0.98,"Error bars: ±1 std across grid cells",
                transform=ax.transAxes,fontsize=7.5,va="top",ha="left",
                style="italic",color="#444444",zorder=ZO_TEXT+1,
                bbox=dict(boxstyle="round,pad=0.25",facecolor="white",
                          alpha=0.85,edgecolor="#aaaaaa",linewidth=0.6))

    fig.suptitle(r"Model-implied ALB-path contribution to ACE across AOD$'$ quantiles"
                 f"  |  {_nc_sky_label(sky_label)}",
                 fontsize=12.5,fontweight="bold",y=0.965)

    if outpath:
        savefig_both(fig,outpath)
    return fig,axes

# ============================================================
# 合并图 DE_combined
# ============================================================
def plot_de_combined(df_coef, df_contrib, sky_dir, sky_label):
    """
    上半：beta_ALB（India 左，China 右）
    下半：ALB-path contribution（India 左，China 右）
    x 轴固定为 PLOT_CLASSES，去除 Urban，bar 标注两位有效小数
    """
    print_sub(f"  绘制 DE_combined [{sky_label}]...")
    if df_coef is None or df_contrib is None or df_contrib.empty:
        return

    countries = ["India", "China"]
    quantiles  = ["Q10", "Q50", "Q90"]
    x          = np.arange(len(PLOT_CLASSES), dtype=np.float64)
    width      = 0.22

    fig = plt.figure(figsize=(20, 14))
    gs  = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.42, wspace=0.28,
        top=0.91, bottom=0.08,
        left=0.08, right=0.97,
    )

    for ci, country in enumerate(countries):
        qcols = COUNTRY_Q_COLORS[country]

        # ── 上半：beta_ALB ──────────────────────────────────
        ax_top = fig.add_subplot(gs[0, ci])
        sub = df_coef[
            (df_coef["country"] == country) &
            (df_coef["param"]   == "beta_ALB")
        ].set_index("lu_class")

        coefs = [float(sub.loc[c,"coef"])   if c in sub.index else np.nan for c in PLOT_CLASSES]
        ses   = [float(sub.loc[c,"se_hc0"]) if c in sub.index else np.nan for c in PLOT_CLASSES]
        pvs   = [float(sub.loc[c,"pval"])   if c in sub.index else np.nan for c in PLOT_CLASSES]

        ax_top.bar(x, coefs,
                   color=[LU_COLORS.get(c,"#888") for c in PLOT_CLASSES],
                   edgecolor="black", linewidth=0.9, width=0.55, zorder=3)
        ax_top.errorbar(x, coefs,
                        yerr=[1.96*s if np.isfinite(s) else 0 for s in ses],
                        fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
        ax_top.axhline(0, color="black", linewidth=0.9, linestyle="--", zorder=2)
        ax_top.set_ylim(YRANGE_BALB)
        cur = ax_top.get_ylim(); rng = cur[1]-cur[0]

        for xi, (coef, se, p) in enumerate(zip(coefs, ses, pvs)):
            if not np.isfinite(coef): continue
            err = 1.96*se if np.isfinite(se) else 0
            # 数值标注（两位有效小数）
            ax_top.text(xi, coef+err+0.01*rng,
                        f"{coef:.2f}",
                        ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold",
                        color="black", zorder=ZO_TEXT+1)
            if np.isfinite(p):
                ypos = min(coef+err+0.07*rng, cur[1]-0.04*rng)
                ax_top.text(xi, ypos, _get_sig_label(p),
                            ha="center", va="bottom", fontsize=9.5,
                            fontweight="bold", zorder=ZO_TEXT, bbox=_sig_bbox(p))

        ax_top.set_xticks(x)
        ax_top.set_xticklabels(PLOT_XLABELS, fontsize=11)
        ax_top.set_ylabel(r"$\hat{\beta}_{\rm ALB}$  (W m$^{-2}$ per unit ALB)",
                          fontsize=11)
        ax_top.set_title(f"{country}  —  β_ALB",
                         fontsize=13, fontweight="bold",
                         color=COUNTRY_COLORS[country])
        ax_top.grid(True, axis="y", alpha=0.22, zorder=0)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        _add_errbar_annotation(ax_top)

        # ── 下半：ALB-path contribution ─────────────────────
        ax_bot = fig.add_subplot(gs[1, ci])
        sub_c  = df_contrib[df_contrib["country"] == country].copy()

        for qi, q_label in enumerate(quantiles):
            means = []; stds = []
            xpos  = x + (qi-1)*width
            for lu_class in PLOT_CLASSES:
                row = sub_c[
                    (sub_c["lu_class"]    == lu_class) &
                    (sub_c["AOD_quantile"] == q_label)
                ]
                if row.empty:
                    means.append(np.nan); stds.append(np.nan); continue
                v = float(row.iloc[0]["contribution_mean"])
                e = float(row.iloc[0]["contribution_std"])
                means.append(v if np.isfinite(v) else np.nan)
                stds.append( e if np.isfinite(e) else np.nan)

            means_a = np.asarray(means); stds_a = np.asarray(stds)
            finite  = np.isfinite(means_a)
            if not np.any(finite): continue

            ax_bot.bar(xpos[finite], means_a[finite],
                       width=width*0.92, color=qcols[q_label],
                       edgecolor="black", linewidth=0.8,
                       zorder=3, label=f"AOD' {q_label}")
            ax_bot.errorbar(xpos[finite], means_a[finite],
                            yerr=stds_a[finite],
                            fmt="none", color="black",
                            capsize=3, linewidth=1.0, zorder=4)

            # 数值标注（两位有效小数，旋转 90°）
            for xx, yy in zip(xpos[finite], means_a[finite]):
                offset = 0.04
                if yy >= 0:
                    label_y = min(yy+offset, YRANGE_E_ALBPATH[1]-0.06); va="bottom"
                else:
                    label_y = max(yy-offset, YRANGE_E_ALBPATH[0]+0.06); va="top"
                ax_bot.text(xx, label_y, f"{yy:.2f}",
                            ha="center", va=va, fontsize=7.5,
                            rotation=90, fontweight="bold",
                            color="black", zorder=ZO_TEXT)

        ax_bot.axhline(0, color="black", linewidth=0.9, linestyle="--", zorder=2)
        ax_bot.set_ylim(YRANGE_E_ALBPATH)
        ax_bot.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
        ax_bot.yaxis.set_minor_locator(mticker.MultipleLocator(MINOR_TICK_E_ALBPATH))
        ax_bot.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_bot.tick_params(axis="y", which="major", labelsize=10, length=4)
        ax_bot.tick_params(axis="y", which="minor", length=2.5, labelleft=False)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(PLOT_XLABELS, fontsize=11)
        ax_bot.set_ylabel(
            "ALB-path contribution to ACE\n"
            r"$(\hat{\beta}_{\rm ALB}+\hat{\beta}_{\rm INT}\times AOD'_q)\times \Delta$ALB"
            "\n(W m$^{-2}$)", fontsize=10)
        ax_bot.set_title(f"{country}  —  ALB-path contribution",
                         fontsize=13, fontweight="bold",
                         color=COUNTRY_COLORS[country])
        ax_bot.grid(True, axis="y", which="major", alpha=0.25, zorder=0)
        ax_bot.grid(True, axis="y", which="minor", alpha=0.10, zorder=0)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        if country == "China":
            ax_bot.legend(fontsize=9, framealpha=0.92, loc="upper right",
                          title="AOD' quantile", title_fontsize=9)
        ax_bot.text(0.02, 0.98, "Error bars: ±1 std across grid cells",
                    transform=ax_bot.transAxes, fontsize=7.5,
                    va="top", ha="left", style="italic",
                    color="#444444", zorder=ZO_TEXT+1,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              alpha=0.85, edgecolor="#aaaaaa", linewidth=0.6))

    # 行标签
    fig.text(0.01, 0.72, "(a) β_ALB",
             va="center", rotation=90, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.28, "(b) ALB-path contribution",
             va="center", rotation=90, fontsize=13, fontweight="bold")

    sky_str = "clear-sky" if sky_label == "clearsky" else "all-sky"
    fig.suptitle(
        f"β_ALB and ALB-path contribution to ACE  |  {sky_str}\n"
        "Urban excluded  |  x-axis: Forest / Shrub/Savanna / Grassland / Cropland / Barren",
        fontsize=13, fontweight="bold",
    )

    savefig_both(fig, os.path.join(sky_dir, "DE_combined.png"))

# ============================================================
# Step F：模型比较
# ============================================================
def step_f_model_comparison(panels, active_config, sky_dir, sky_label):
    print_step(f"Step F：模型比较  [{sky_label}]")
    compare_rows=[]
    for country,df in panels.items():
        active_classes,_,ref_class=active_config[country]
        df_reg=df[df["dominant_lu"].isin(active_classes)].copy()
        usable=[c for c in active_classes
                if (df_reg["dominant_lu"]==c).sum()>=MIN_ROWS_PER_CLASS]
        if len(usable)<2: continue
        if ref_class not in usable: ref_class=usable[0]
        df_reg=df_reg[df_reg["dominant_lu"].isin(usable)].copy()
        non_ref=[c for c in usable if c!=ref_class]
        y    =df_reg["ACE_anom"].values.astype(np.float64)
        alb  =df_reg["ALB_anom"].values.astype(np.float64)
        aod  =df_reg["AOD_anom"].values.astype(np.float64)
        int_v=df_reg["INT_anom"].values.astype(np.float64)
        lu_v =df_reg["dominant_lu"].values
        yd   =make_year_dummies(df_reg["metyear"].values.astype(np.int32))
        n=len(y)

        parts_p=[np.ones(n)[:,None],alb[:,None],aod[:,None],int_v[:,None]]
        if yd.shape[1]>0: parts_p.append(yd)
        X_pool=np.column_stack(parts_p); m_p=compute_model_metrics(y,X_pool)
        m_p.update({"country":country,"model":"Pooled_no_LU_strat","sky":sky_label})

        parts_lu=[np.ones(n)[:,None],alb[:,None]]
        for c in non_ref:
            d=(lu_v==c).astype(np.float64); parts_lu.append((d*alb)[:,None])
        parts_lu.append(aod[:,None])
        for c in non_ref:
            d=(lu_v==c).astype(np.float64); parts_lu.append((d*aod)[:,None])
        parts_lu.append(int_v[:,None])
        for c in non_ref:
            d=(lu_v==c).astype(np.float64); parts_lu.append((d*int_v)[:,None])
        if yd.shape[1]>0: parts_lu.append(yd)
        X_lu=np.column_stack(parts_lu); m_lu=compute_model_metrics(y,X_lu)
        m_lu.update({"country":country,"model":"LU_stratified_066v2","sky":sky_label})

        q=X_lu.shape[1]-X_pool.shape[1]; dfu=n-X_lu.shape[1]
        if (q>0 and dfu>0 and
            np.isfinite(m_p.get("RSS",np.nan)) and
            np.isfinite(m_lu.get("RSS",np.nan)) and m_lu["RSS"]>0):
            f_stat=((m_p["RSS"]-m_lu["RSS"])/q)/(m_lu["RSS"]/dfu)
            f_pval=float(1-stats.f.cdf(f_stat,q,dfu))
        else: f_stat=f_pval=np.nan

        m_p.update({"F_vs_pooled":np.nan,"F_pval":np.nan,"extra_params":0})
        m_lu.update({"F_vs_pooled":round(f_stat,4) if np.isfinite(f_stat) else np.nan,
                     "F_pval":round(f_pval,6) if np.isfinite(f_pval) else np.nan,
                     "extra_params":q})
        compare_rows.extend([m_p,m_lu])
        sig="★ Sig. (p<0.05)" if (np.isfinite(f_pval) and f_pval<0.05) else "n.s."
        print_sub(f"  {country}: Pooled R²={m_p['R2']:.4f}, LU R²={m_lu['R2']:.4f}, "
                  f"F={f_stat:.3f}, p={f_pval:.4f} → {sig}")

    df_compare=pd.DataFrame(compare_rows)
    df_compare.to_csv(os.path.join(sky_dir,"F_model_comparison.csv"),index=False)

    countries=df_compare["country"].unique().tolist()
    metrics=["R2","AdjR2","RMSE","AIC","BIC"]
    metric_labels={"R2":"R²","AdjR2":"Adj R²","RMSE":"RMSE (W m⁻²)",
                   "AIC":"AIC","BIC":"BIC"}
    better_lower={"RMSE","AIC","BIC"}
    model_colors={"Pooled_no_LU_strat":"#7f8c8d","LU_stratified_066v2":"#e74c3c"}
    models=["Pooled_no_LU_strat","LU_stratified_066v2"]
    mlabels={"Pooled_no_LU_strat":"Pooled","LU_stratified_066v2":"LU-strat"}
    ncols=len(countries)
    fig,axes=plt.subplots(len(metrics),ncols,figsize=(8*ncols,4.5*len(metrics)))
    if ncols==1: axes=axes[:,np.newaxis]
    fig.subplots_adjust(top=0.92,bottom=0.06,hspace=0.55,wspace=0.35)
    for ci,country in enumerate(countries):
        sub_c=df_compare[df_compare["country"]==country]
        for mi,metric in enumerate(metrics):
            ax=axes[mi,ci]
            vals=[float(sub_c[sub_c["model"]==m].iloc[0][metric])
                  if len(sub_c[sub_c["model"]==m]) else np.nan for m in models]
            bars=ax.bar(range(len(models)),vals,
                        color=[model_colors.get(m,"#888") for m in models],
                        edgecolor="black",linewidth=0.8,width=0.55,zorder=3)
            for b,v in zip(bars,vals):
                if not np.isfinite(v): continue
                fv=f"{v:.4f}" if abs(v)<10 else (f"{v:.1f}" if abs(v)<1000 else f"{v:.0f}")
                ax.text(b.get_x()+b.get_width()/2,
                        b.get_height()+abs(b.get_height())*0.03+1e-5,
                        fv,ha="center",va="bottom",fontsize=11,
                        fontweight="bold",zorder=ZO_TEXT)
            if len(vals)==2 and all(np.isfinite(vals)):
                delta=vals[1]-vals[0]
                better=(delta<0) if metric in better_lower else (delta>0)
                ax.text(0.98,0.97,f"Δ={'▲' if delta>0 else '▼'}{abs(delta):.4f}",
                        transform=ax.transAxes,ha="right",va="top",
                        fontsize=11,fontweight="bold",
                        color="#27ae60" if better else "#e74c3c",zorder=ZO_TEXT)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([mlabels.get(m,m) for m in models],fontsize=12)
            ax.set_ylabel(metric_labels[metric],fontsize=12)
            ax.tick_params(labelsize=11)
            ax.grid(True,axis="y",alpha=0.22,zorder=0)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            if mi==0:
                ax.set_title(country,fontsize=14,fontweight="bold",
                             color=COUNTRY_COLORS.get(country,"black"))
    fig.suptitle(f"Pooled vs LU-stratified  |  {_nc_sky_label(sky_label)}\n"
                 "Green Δ = improvement; Red Δ = degradation",
                 fontsize=14,fontweight="bold",y=0.98)
    savefig_both(fig,os.path.join(sky_dir,"F_fig_model_comparison.png"))
    return df_compare

# ============================================================
# README
# ============================================================
def save_readme():
    txt=(f"066stepLUBackground v2 (CSV mask)\n"
         f"Output: {OUTPUT_ROOT}\n"
         f"Country mask: {MASK_CSV}\n"
         f"Font: DejaVu Sans\n\n"
         "Changes from v9:\n"
         "  - CSV country mask replaces npz to fix 17 China grid cells outside study area\n"
         "  - Added DE_combined.png:\n"
         "      top row: beta_ALB (India left, China right)\n"
         "      bottom row: ALB-path contribution (India left, China right)\n"
         "      Urban excluded, x-axis: Forest/Shrub_Savanna/Grassland/Cropland_Mosaic/Barren\n"
         "      bar values annotated to 2 decimal places\n"
         "  - Output directory: 066v2\n"
         "  - Font: DejaVu Sans\n")
    with open(os.path.join(OUTPUT_ROOT,"README.txt"),"w",encoding="utf-8") as f:
        f.write(txt)
    print_sub("→ README.txt")

# ============================================================
# main
# ============================================================
def main():
    print_step("066stepLUBackground_v2.py  (CSV mask + DE combined)")
    print_sub(f"OUTPUT_ROOT = {OUTPUT_ROOT}")

    save_readme()

    # CSV mask
    mask_data,mask_lats,mask_lons=load_country_mask_csv()
    _,lat_all,lon_all=load_fraction_year(LU_YEARS_NEEDED[0])
    country_masks=build_country_masks_from_csv(mask_data,mask_lats,mask_lons,
                                                lat_all,lon_all)
    india_mask=country_masks["India"]
    china_mask=country_masks["China"]

    # Step 0
    df_diag=step0_diagnose(country_masks,lat_all,lon_all)

    print_step("确定各国回归类别配置")
    active_config={}
    for country in COUNTRIES:
        cls,thresh,ref=determine_active_classes(df_diag,country)
        active_config[country]=(cls,thresh,ref)

    # Step A
    lu_objs=step_a_build_lu(country_masks,lat_all,lon_all,active_config)

    # Step B
    panels_clear,panels_all=step_b_build_panels(lu_objs,active_config)

    # ΔALB
    delta_alb_map,slope_map,lat_all_,lon_all_=compute_delta_alb()

    direct_results_all_sky={}

    for sky_label,panels,sky_dir in [
        ("clearsky",panels_clear,SKY_DIRS["clearsky"]),
        ("allsky",  panels_all,  SKY_DIRS["allsky"]),
    ]:
        print_step(f"{'='*20} {sky_label.upper()} {'='*20}")

        # Step C
        df_coef,df_nested=step_c_regression(panels,active_config,sky_dir)
        if df_coef is None:
            print_sub(f"[{sky_label}] 回归失败，跳过"); continue

        # Step D（独立系数图）
        step_d_figures(df_coef,panels,sky_dir,sky_label)

        # Step E（Direct_base）
        direct_results=compute_direct_base_for_sky(
            df_coef,lu_objs,active_config,
            delta_alb_map,lat_all_,lon_all_,sky_dir,sky_label)
        direct_results_all_sky[sky_label]=direct_results
        plot_direct_base_bar_for_sky(direct_results,sky_dir,sky_label)

        # Step E2（ALB-path contribution）
        contrib_df=compute_alb_path_contribution(
            df_coef,panels,lu_objs,active_config,
            delta_alb_map,sky_dir,sky_label)
        plot_alb_path_contribution(contrib_df,sky_dir,sky_label)

        # DE 合并图
        plot_de_combined(df_coef,contrib_df,sky_dir,sky_label)

        # Step F
        step_f_model_comparison(panels,active_config,sky_dir,sky_label)

    if direct_results_all_sky:
        plot_direct_base_map(direct_results_all_sky,delta_alb_map,
                             lat_all_,lon_all_,india_mask,china_mask)

    print_step("066v2 完成 — 输出文件汇总")
    for root,dirs,files in os.walk(OUTPUT_ROOT):
        dirs[:]=sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.endswith((".png",".svg",".csv",".npz",".txt")):
                fp=os.path.join(root,fname)
                rel=os.path.relpath(fp,OUTPUT_ROOT)
                print(f"  {rel}  ({os.path.getsize(fp):,} bytes)",flush=True)


if __name__=="__main__":
    main()

