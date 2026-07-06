#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
084bstepHistNoLuValidation.py  (v3)

代码功能说明（中文）：
  使用 CMIP6 hist-noLu 受控实验进行多模式验证。
  v3 改进：
  1. 柱状图：左 India 右 China，rsutcs 和 ADRE 放在同一 panel
     ADRE bar 加斜线纹理，所有 bar 深色描边
  2. 散点图：加入 CERES 观测（趋势）、填充透明度+描边
  3. 蓝紫色改为偏蓝黑紫 (#2d1b69)
  4. 柱状图数据单独输出到 CSV
  5. 所有数值保留 2 位小数，p<0.001 除外
  6. 配色在 bar 与 scatter 之间完全统一

输出目录：08Output/084bHistNoLuValidation/
"""

import os, warnings, copy
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import multiprocessing as mp
import netCDF4 as nc4
import cftime
from scipy.stats import theilslopes, pearsonr
from scipy.stats import t as tdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 15

# ============================================================
# 路径
# ============================================================
CMIP_BASE     = "/work/home/keyue/albedo/data/CMIP"
OUT_DIR       = "/work/home/keyue/albedo/aaaa_code/08Output/084bHistNoLuValidation"
CSV_DIR       = os.path.join(OUT_DIR, "csv")
NPZ_DIR       = os.path.join(OUT_DIR, "npz_cache")
MASK_PATH     = "/work/home/keyue/albedo/aaaa_code/03Output/country_mask.npz"
SHAPEFILE     = "/work/home/keyue/albedo/data/世界国家.shp"
SHAPEFILE2    = "/work/home/keyue/CAPE/data/世界国家.shp"
BETA_061_BASE = "/work/home/keyue/albedo/aaaa_code/06Output/061AODPanel"
CERES_MONTH   = "/work/home/keyue/albedo/aaaa_code/01Output/011Month"

CNRM_FILE_TEMPLATES = {
    "rsuscs":   "rsuscs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsdscs":   "rsdscs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsutcsaf": "rsutcsaf_AERmon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsutcs":   "rsutcs_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsutaf":   "rsutaf_AERmon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "rsut":     "rsut_Amon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
    "od550aer": "od550aer_AERmon_CNRM-ESM2-1_{exp}_r1i1p1f2_gr_185001-201412.nc",
}

for d in [OUT_DIR, CSV_DIR, NPZ_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# 模式配置
# ============================================================
RUNS = [
    {"model": "CNRM",  "model_id": "CNRM-ESM2-1",  "real": "r1i1p1f2",
     "grid": "gr", "role": "main", "has_rsutcsaf": True,
     "hist_dir": os.path.join(CMIP_BASE, "CNRMESM_historical/r1i1p1f2"),
     "nolu_dir": os.path.join(CMIP_BASE, "CNRMESM_histnoLu/r1i1p1f2"),
     "hist_exp": "historical", "nolu_exp": "hist-noLu",
     "file_templates": CNRM_FILE_TEMPLATES},
    {"model": "IPSL",  "model_id": "IPSL-CM6A-LR", "real": "r2i1p1f1",
     "grid": "gr", "role": "main", "has_rsutcsaf": False,
     "hist_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_historical/r2i1p1f1"),
     "nolu_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_histnoLu/r2i1p1f1"),
     "hist_exp": "historical", "nolu_exp": "hist-noLu",
     "file_templates": None},
    {"model": "IPSL",  "model_id": "IPSL-CM6A-LR", "real": "r3i1p1f1",
     "grid": "gr", "role": "ensemble", "has_rsutcsaf": False,
     "hist_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_historical/r3i1p1f1"),
     "nolu_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_histnoLu/r3i1p1f1"),
     "hist_exp": "historical", "nolu_exp": "hist-noLu",
     "file_templates": None},
    {"model": "IPSL",  "model_id": "IPSL-CM6A-LR", "real": "r4i1p1f1",
     "grid": "gr", "role": "ensemble", "has_rsutcsaf": False,
     "hist_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_historical/r4i1p1f1"),
     "nolu_dir": os.path.join(CMIP_BASE, "IPSLCM6ALR_histnoLu/r4i1p1f1"),
     "hist_exp": "historical", "nolu_exp": "hist-noLu",
     "file_templates": None},
    {"model": "MIROC", "model_id": "MIROC-ES2L",   "real": "r1i1p1f2",
     "grid": "gn", "role": "main", "has_rsutcsaf": False,
     "hist_dir": os.path.join(CMIP_BASE, "MIROCES2L_historical/r1i1p1f2"),
     "nolu_dir": os.path.join(CMIP_BASE, "MIROCES2L_histnoLu/r1i1p1f2"),
     "hist_exp": "historical", "nolu_exp": "hist-noLu",
     "file_templates": None},
]

COMMON_VARS = ["rsutcs", "rsut", "rsuscs", "rsdscs", "od550aer"]

# ============================================================
# ★ 统一配色：scatter 和 bar 完全一致
# ============================================================
LAT_MIN, LAT_MAX = 5.0, 55.0
LON_MIN, LON_MAX = 65.0, 135.0
PERIOD           = (200501, 201412)
VALID_FRAC       = 0.80
MIN_OBS_XSEC    = 10
GRAY_INSUF       = "#b0b0b0"

CLR = {
    "CNRM_ADRE":   "#1a7a3a",   # 深绿
    "CNRM_rsutcs": "#7dcea0",   # 浅绿
    "IPSL_r2":     "#aed6f1",   # 浅蓝
    "IPSL_r3":     "#2874a6",   # 蓝
    "IPSL_r4":     "#2d1b69",   # ★ 蓝黑紫（更偏暗）
    "MIROC_r1":    "#e67e22",   # 橙
    "CERES":       "#c0392b",   # 红（CERES 观测）
}

def _darken(hexc, factor=0.55):
    """将颜色加深用于描边"""
    r, g, b = int(hexc[1:3],16), int(hexc[3:5],16), int(hexc[5:7],16)
    return f"#{int(r*factor):02x}{int(g*factor):02x}{int(b*factor):02x}"

EDGE = {k: _darken(v) for k, v in CLR.items()}

MK = {
    "CNRM_ADRE": "^", "CNRM_rsutcs": "v",
    "IPSL_r2": "o", "IPSL_r3": "D", "IPSL_r4": "s",
    "MIROC_r1": "P", "CERES": "*",
}

ZO_LAND=1; ZO_BORDER=3; ZO_GRAY=5; ZO_FILL=6
ZO_MARK=8; ZO_TEXT=10; ZO_LEGEND=11
FONTTITLE=18; FONTLABEL=16; FONTTICK=13
FONTLEGEND=11; FONTSMALL=10
ALLOWED_STEPS = [0.001,0.002,0.005,0.01,0.02,0.05,
                 0.1,0.2,0.5,1,2,5,10,20,50]
TARGET_LAT = np.arange(LAT_MIN+0.5, LAT_MAX, 1.0)
TARGET_LON = np.arange(LON_MIN+0.5, LON_MAX, 1.0)

# ============================================================
# ★ 格式化：统一 2 位小数，p<0.001 除外
# ============================================================
def fmt_val(v, decimals=2):
    if not np.isfinite(v): return "---"
    return f"{v:.{decimals}f}"

def fmt_pval(p):
    if not np.isfinite(p): return "---"
    if p < 0.001: return "p<0.001"
    return f"p={p:.3f}"

def fmt_stat_label(prefix, slope, r2, p, n):
    """散点/柱统一的统计标注"""
    p_s = "p<0.001" if p < 0.001 else f"p={p:.2f}"
    return f"{prefix}  slope={slope:+.2f}  R\u00b2={r2:.2f}  {p_s}  n={n}"

# ============================================================
# 工具函数（与 v2 相同）
# ============================================================
def getnworkers(): return max(1, min(mp.cpu_count()-1, 8))
def print_step(m): print(f"\n{'='*70}\n{m}\n{'='*70}", flush=True)
def print_sub(m):  print(f"  {m}", flush=True)

def savefig(fig, path, dpi_png=300, dpi_svg=400):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi_png, bbox_inches="tight")
    svg = os.path.splitext(path)[0]+".svg"
    fig.savefig(svg, dpi=dpi_svg, bbox_inches="tight", format="svg")
    plt.close(fig)
    print_sub(f"\u2192 {os.path.relpath(path, OUT_DIR)}  +  .svg")

def normalize_lon(lon):
    lon = np.asarray(lon, dtype=np.float64).copy()
    return np.where(lon>180., lon-360., np.where(lon<=-180., lon+360., lon))

def get_shp():
    for p in [SHAPEFILE, SHAPEFILE2]:
        if os.path.exists(p): return p
    return None

_GC = {}
def get_geoms():
    s = get_shp()
    if s and s not in _GC:
        try: _GC[s] = list(Reader(s).geometries())
        except: _GC[s] = []
    return _GC.get(s, [])

def _choose_step(vref, n=6):
    return min(ALLOWED_STEPS, key=lambda x: abs(x - vref/max(n,1)))

def sym_ticks(flat, n=6):
    f = flat[np.isfinite(flat)]
    if not len(f): return np.array([-1.,0.,1.]),1,-1.,1.
    vref = float(np.nanpercentile(np.abs(f),90))
    if vref==0: vref = max(float(np.nanmax(np.abs(f))),1e-9)
    step = _choose_step(vref,n)
    nn = max(int(np.ceil(vref/step)),1)
    tks = np.round(np.arange(-nn*step, nn*step+step*1e-6, step),10)
    return tks, step, float(-nn*step), float(nn*step)

def fmt_t(tks, step):
    if step<0.01:  return [f"{t:.3f}" for t in tks]
    if step<0.1:   return [f"{t:.2f}" for t in tks]
    if step<1:     return [f"{t:.1f}" for t in tks]
    return [f"{int(round(t))}" for t in tks]

def cw(field, lat, cmask, cid, jm=None):
    cos = np.cos(np.deg2rad(lat))
    sel = (cmask==cid)&np.isfinite(field)
    if jm is not None: sel = sel & jm
    ii,jj = np.where(sel)
    if not len(ii): return np.nan
    w = cos[ii]; v = field[ii,jj]; fin = np.isfinite(v)
    return float(np.sum(v[fin]*w[fin])/np.sum(w[fin])) if fin.any() else np.nan

def save_field_csv(field, lat, lon, cmask, vname, fn):
    lo2,la2 = np.meshgrid(lon,lat)
    m = (cmask==1)|(cmask==2); ii,jj = np.where(m)
    pd.DataFrame({"lat":la2[ii,jj],"lon":lo2[ii,jj],
                  "country":cmask[ii,jj],vname:field[ii,jj]}).to_csv(fn,index=False)

def mean_with_validity(data3d, min_frac=VALID_FRAC):
    n_total = data3d.shape[0]
    min_valid = int(np.ceil(n_total*min_frac))
    valid_count = np.sum(np.isfinite(data3d), axis=0)
    with np.errstate(all="ignore"):
        m = np.nanmean(data3d, axis=0)
    return np.where(valid_count>=min_valid, m, np.nan).astype(np.float32)

# ============================================================
# 国家掩膜
# ============================================================
def load_country_mask():
    obj = np.load(MASK_PATH, allow_pickle=True); cm=None
    for k in ["data","mask","country_mask","countrymask","arr_0"]:
        if k in obj.files: cm=np.asarray(obj[k],dtype=np.int8); break
    if cm is None:
        for k in obj.files:
            if k not in ("lat","lon","latitude","longitude","lats","lons"):
                cm=np.asarray(obj[k],dtype=np.int8); break
    cl=co=None
    for k in ["lat","latitude","lats"]:
        if k in obj.files: cl=np.asarray(obj[k],dtype=np.float64); break
    for k in ["lon","longitude","lons"]:
        if k in obj.files: co=np.asarray(obj[k],dtype=np.float64); break
    if cl[0]>cl[-1]: cl=cl[::-1]; cm=cm[::-1,:]
    co=normalize_lon(co)
    if not np.all(np.diff(co)>0):
        si=np.argsort(co); co=co[si]; cm=cm[:,si]
    il=np.array([int(np.argmin(np.abs(cl-v))) for v in TARGET_LAT])
    io=np.array([int(np.argmin(np.abs(co-v))) for v in TARGET_LON])
    return cm[il,:][:,io].astype(np.int8)

# ============================================================
# NC 读取 + remap
# ============================================================
def decode_cf_robust(time_var):
    units = getattr(time_var,"units","days since 1850-01-01")
    calendar = getattr(time_var,"calendar","standard")
    values = np.asarray(time_var[:],dtype=np.float64)
    try:
        times = cftime.num2date(values, units=units, calendar=calendar)
        return np.array([f"{t.year:04d}{t.month:02d}" for t in times])
    except: pass
    n=len(values)
    if n==1980:
        d=[]
        for y in range(1850,2015):
            for mo in range(1,13): d.append(f"{y:04d}{mo:02d}")
        return np.array(d[:n])
    return np.array(["NaT"]*n)

def _remap_worker(args):
    frame,slat,slon,tlat,tlon = args
    cos = np.cos(np.deg2rad(slat)).astype(np.float64)
    out = np.full((len(tlat),len(tlon)),np.nan,dtype=np.float32)
    for i,tl in enumerate(tlat):
        ii = np.where((slat>=tl-0.5)&(slat<tl+0.5))[0]
        if not len(ii): ii=[int(np.argmin(np.abs(slat-tl)))]
        for j,to in enumerate(tlon):
            jj = np.where((slon>=to-0.5)&(slon<to+0.5))[0]
            if not len(jj): jj=[int(np.argmin(np.abs(slon-to)))]
            blk=frame[np.ix_(ii,jj)]
            w=np.broadcast_to(cos[ii][:,None],blk.shape).astype(np.float32)
            fin=np.isfinite(blk)
            if fin.sum()==0: continue
            out[i,j]=float(np.sum(blk[fin]*w[fin])/np.sum(w[fin]))
    return out

def load_and_remap_var(filepath, varname, p0, p1, nw=1):
    with nc4.Dataset(filepath,"r") as ds:
        lk=next(k for k in ds.variables if k.lower() in ["lat","latitude"])
        ok=next(k for k in ds.variables if k.lower() in ["lon","longitude"])
        slat=np.asarray(ds.variables[lk][:],dtype=np.float64)
        slon=np.asarray(ds.variables[ok][:],dtype=np.float64)
        dates=decode_cf_robust(ds.variables["time"])
        vn2=varname if varname in ds.variables else \
            next((k for k in ds.variables if k.lower()==varname.lower()),varname)
        var=ds.variables[vn2]; data=np.asarray(var[:],dtype=np.float32)
        fill=None
        for a in ["_FillValue","missing_value"]:
            if hasattr(var,a): fill=float(getattr(var,a)); break
        if fill is not None:
            data[np.abs(data-fill)<np.abs(fill)*1e-3]=np.nan
    data=np.where(np.isfinite(data),data,np.nan).astype(np.float32)
    if slat[0]>slat[-1]: slat=slat[::-1]; data=data[:,::-1,:]
    slon=normalize_lon(slon)
    if not np.all(np.diff(slon)>0):
        si=np.argsort(slon); slon=slon[si]; data=data[:,:,si]
    mt=np.array([p0<=int(d)<=p1 for d in dates])
    data=data[mt]; dates=dates[mt]
    args_=[(data[t].copy(),slat,slon,
            TARGET_LAT.astype(np.float64),TARGET_LON.astype(np.float64))
           for t in range(len(dates))]
    if nw>1:
        with mp.Pool(nw) as pool: results=pool.map(_remap_worker,args_)
    else: results=[_remap_worker(a) for a in args_]
    return np.stack(results,axis=0).astype(np.float32), dates

def find_nc(directory, varname, templates=None, exp_name=None):
    if not os.path.isdir(directory): return None
    if templates and varname in templates and exp_name:
        fn=templates[varname].format(exp=exp_name)
        fp=os.path.join(directory,fn)
        if os.path.exists(fp): return fp
        p2=os.path.dirname(directory)
        fp2=os.path.join(p2,fn)
        if os.path.exists(fp2): return fp2
    prefix=f"{varname}_"
    for fn in sorted(os.listdir(directory)):
        if fn.startswith(prefix) and fn.endswith(".nc"):
            return os.path.join(directory,fn)
    for fn in sorted(os.listdir(directory)):
        if fn.endswith(".nc") and varname in fn.split("_"):
            return os.path.join(directory,fn)
    return None

def load_run(run_cfg, exp_key, nw, period=PERIOD):
    tag=f"{run_cfg['model']}_{run_cfg['real']}_{exp_key}"
    p0,p1=period
    cache=os.path.join(NPZ_DIR,f"{tag}_{p0}_{p1}.npz")
    if os.path.exists(cache):
        print_sub(f"  [{tag}] cache found")
        obj=np.load(cache,allow_pickle=True)
        return {k:obj[k] for k in obj.files}
    exp_dir=run_cfg["hist_dir"] if exp_key=="historical" else run_cfg["nolu_dir"]
    exp_name=run_cfg.get("hist_exp","historical") if exp_key=="historical" \
        else run_cfg.get("nolu_exp","hist-noLu")
    templates=run_cfg.get("file_templates",None)
    print_sub(f"  [{tag}] loading + remapping")
    if not os.path.isdir(exp_dir):
        print_sub(f"    \u2716 {exp_dir} NOT FOUND")
        base=os.path.dirname(os.path.dirname(exp_dir))
        ms=run_cfg["model"]
        real=run_cfg["real"]
        alts=[]
        if os.path.isdir(base):
            for dn in sorted(os.listdir(base)):
                if ms.lower()[:4] in dn.lower() and \
                   exp_key.replace("-","").lower() in dn.replace("-","").lower():
                    alt=os.path.join(base,dn,real)
                    if os.path.isdir(alt): alts.append(alt)
        if alts:
            exp_dir=alts[0]; print_sub(f"    \u2192 auto: {exp_dir}")
        else:
            return {"dates":np.array([])}
    out={}
    var_list=list(COMMON_VARS)
    if run_cfg.get("has_rsutcsaf",False):
        var_list.extend(["rsutcsaf","rsutaf"])
    for vn in var_list:
        fp=find_nc(exp_dir,vn,templates=templates,exp_name=exp_name)
        if fp is None:
            print_sub(f"    \u26a0 {vn} not found"); continue
        print_sub(f"    {vn} -> {os.path.basename(fp)}")
        data,dates=load_and_remap_var(fp,vn,p0,p1,nw)
        out[vn]=data
        if "dates" not in out: out["dates"]=dates
        print_sub(f"      -> {data.shape} NaN={100*np.isnan(data).mean():.1f}%")
    if "dates" not in out: out["dates"]=np.array([])
    np.savez_compressed(cache,**{k:v for k,v in out.items()})
    return out

def derive_alb(rsuscs,rsdscs):
    with np.errstate(invalid="ignore",divide="ignore"):
        alb=np.where(rsdscs>10.,rsuscs/rsdscs,np.nan)
    return np.where((alb>=0)&(alb<=1.),alb,np.nan).astype(np.float32)

def derive_aod(od550aer):
    return np.where((od550aer>=0)&(od550aer<10),od550aer,np.nan).astype(np.float32)

# ============================================================
# 截面回归
# ============================================================
def xsec_regression(y, x1, x2):
    fin=np.isfinite(y)&np.isfinite(x1)&np.isfinite(x2)
    n=int(fin.sum())
    if n<MIN_OBS_XSEC: return (np.nan,)*6
    yf=y[fin].astype(np.float64)
    x1f=x1[fin].astype(np.float64)
    x2f=x2[fin].astype(np.float64)
    X=np.column_stack([np.ones(n),x1f,x2f])
    try:
        coef,_,_,_=np.linalg.lstsq(X,yf,rcond=None)
        yh=X@coef; e=yf-yh
        ss_r=float(np.sum(e**2)); ss_t=float(np.sum((yf-yf.mean())**2))
        r2=1-ss_r/ss_t if ss_t>0 else np.nan
        XtXi=np.linalg.inv(X.T@X); s2=ss_r/max(n-3,1)
        se=np.sqrt(np.maximum(np.diag(XtXi*s2),0.))
        df=n-3
        pval=2*(1-tdist.cdf(np.abs(coef/np.where(se>0,se,np.nan)),df=df))
        return (float(coef[1]),float(coef[2]),
                float(pval[1]),float(pval[2]),float(r2),n)
    except: return (np.nan,)*6

# ============================================================
# 地图工具
# ============================================================
def setup_map(ax,pad=1):
    ax.set_extent([LON_MIN-pad,LON_MAX+pad,LAT_MIN-pad,LAT_MAX+pad],
                  crs=ccrs.PlateCarree())
    ax.set_facecolor("white")
    geoms=get_geoms()
    if geoms:
        ax.add_geometries(geoms,ccrs.PlateCarree(),facecolor="white",
                          edgecolor="#333",linewidth=0.5,zorder=ZO_BORDER)
    xt=np.arange(70,136,10); yt=np.arange(10,56,10)
    gl=ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,
                    linewidth=0.25,color="gray",alpha=0.4,
                    linestyle="--",zorder=ZO_BORDER-1)
    gl.xlocator=mticker.FixedLocator(xt.tolist())
    gl.ylocator=mticker.FixedLocator(yt.tolist())
    for ln in xt:
        ax.text(ln,LAT_MIN-1.5,f"{ln}\u00b0E",transform=ccrs.PlateCarree(),
                ha="center",va="top",fontsize=8,zorder=ZO_TEXT)
    for lt in yt:
        ax.text(LON_MIN-1.5,lt,f"{lt}\u00b0N",transform=ccrs.PlateCarree(),
                ha="right",va="center",fontsize=8,zorder=ZO_TEXT)

def draw_map_panel(fig,ax,field,lat,lon,cmask,title,cblbl,jm=None):
    in_mask=(cmask==1)|(cmask==2)
    valid=in_mask&(jm if jm is not None else np.ones_like(cmask,dtype=bool))&np.isfinite(field)
    invalid=in_mask&~valid; fv=field[valid]
    if not len(fv):
        setup_map(ax); ax.set_title(title,fontsize=FONTTITLE-2,fontweight="bold"); return
    boundaries,step,vmin_p,vmax_p=sym_ticks(fv)
    boundaries=np.unique(boundaries)
    if len(boundaries)<2: boundaries=np.array([vmin_p,0.,vmax_p])
    n_seg=len(boundaries)-1
    cmap_b=copy.copy(plt.cm.get_cmap("RdBu_r",n_seg)); cmap_b.set_bad(color="none")
    norm=mcolors.BoundaryNorm(boundaries,n_seg)
    lo2,la2=np.meshgrid(lon,lat); setup_map(ax)
    if invalid.any():
        ii,jj=np.where(invalid)
        ax.scatter(lo2[ii,jj],la2[ii,jj],c=GRAY_INSUF,s=18,marker="s",
                   edgecolors="none",transform=ccrs.PlateCarree(),zorder=ZO_GRAY)
    if valid.any():
        ii,jj=np.where(valid)
        sc=ax.scatter(lo2[ii,jj],la2[ii,jj],c=field[ii,jj],cmap=cmap_b,norm=norm,
                      s=18,marker="s",edgecolors="none",transform=ccrs.PlateCarree(),zorder=ZO_FILL)
        d_min=float(np.nanmin(fv)); d_max=float(np.nanmax(fv))
        ext="both"
        if d_min>=float(boundaries[0]) and d_max<=float(boundaries[-1]): ext="neither"
        elif d_min<float(boundaries[0]) and d_max<=float(boundaries[-1]): ext="min"
        elif d_min>=float(boundaries[0]) and d_max>float(boundaries[-1]): ext="max"
        cb=plt.colorbar(sc,ax=ax,orientation="horizontal",pad=0.04,
                        shrink=0.80,extend=ext,ticks=boundaries.tolist())
        cb.set_label(cblbl,fontsize=FONTSMALL+1)
        cb.ax.set_xticklabels(fmt_t(boundaries,step),fontsize=FONTSMALL-1)
    txt_parts=[]
    for cid,cn in [(1,"India"),(2,"China")]:
        wm=cw(field,lat,cmask,cid,jm); n=int(((cmask==cid)&valid).sum())
        txt_parts.append(f"{cn} n={n}\nmean={wm:+.5f}")
    ax.text(0.98,0.03,"\n\u2500\u2500\u2500\n".join(txt_parts),
            transform=ax.transAxes,fontsize=FONTSMALL-1,va="bottom",ha="right",
            zorder=ZO_TEXT,bbox=dict(boxstyle="round,pad=0.35",facecolor="white",
                                     alpha=0.92,edgecolor="#888",linewidth=0.8))
    ax.set_title(title,fontsize=FONTTITLE-2,fontweight="bold")


# ============================================================
# 处理一个 run
# ============================================================
def process_one_run(run_cfg, cmask, nw):
    tag=f"{run_cfg['model']}_{run_cfg['real']}"
    print_step(f"Processing {tag} ({run_cfg['role']})")
    hist=load_run(run_cfg,"historical",nw)
    nolu=load_run(run_cfg,"hist-noLu",nw)
    if len(hist.get("dates",[]))==0 or len(nolu.get("dates",[]))==0:
        print_sub(f"  \u2716 insufficient data, skip"); return None
    dates_h=hist["dates"].astype(str); dates_n=nolu["dates"].astype(str)
    common=np.intersect1d(dates_h,dates_n)
    if len(common)==0: print_sub(f"  \u2716 no common dates"); return None
    print_sub(f"  common dates: {len(common)} ({common[0]}\u2013{common[-1]})")
    def sel(data,src_dates,target):
        dmap={d:i for i,d in enumerate(src_dates)}
        return data[np.array([dmap[d] for d in target],dtype=np.int32)]
    has_alb="rsuscs" in hist and "rsdscs" in hist and "rsuscs" in nolu and "rsdscs" in nolu
    has_aod="od550aer" in hist and "od550aer" in nolu
    has_rsutcs="rsutcs" in hist and "rsutcs" in nolu
    has_rsut="rsut" in hist and "rsut" in nolu
    if not (has_alb and has_rsutcs):
        print_sub(f"  \u2716 missing ALB or rsutcs"); return None
    alb_h=derive_alb(sel(hist["rsuscs"],dates_h,common),sel(hist["rsdscs"],dates_h,common))
    alb_n=derive_alb(sel(nolu["rsuscs"],dates_n,common),sel(nolu["rsdscs"],dates_n,common))
    rsutcs_h=sel(hist["rsutcs"],dates_h,common); rsutcs_n=sel(nolu["rsutcs"],dates_n,common)
    aod_h=derive_aod(sel(hist["od550aer"],dates_h,common)) if has_aod else None
    aod_n=derive_aod(sel(nolu["od550aer"],dates_n,common)) if has_aod else None
    rsut_h=sel(hist["rsut"],dates_h,common) if has_rsut else None
    rsut_n=sel(nolu["rsut"],dates_n,common) if has_rsut else None

    delta_ALB=(mean_with_validity(alb_h)-mean_with_validity(alb_n)).astype(np.float32)
    delta_rsutcs=(mean_with_validity(rsutcs_h)-mean_with_validity(rsutcs_n)).astype(np.float32)
    if aod_h is not None and aod_n is not None:
        delta_AOD=(mean_with_validity(aod_h)-mean_with_validity(aod_n)).astype(np.float32)
    else:
        delta_AOD=np.zeros_like(delta_ALB); print_sub("  \u26a0 \u0394AOD=0")
    delta_rsut=None
    if rsut_h is not None and rsut_n is not None:
        delta_rsut=(mean_with_validity(rsut_h)-mean_with_validity(rsut_n)).astype(np.float32)
    delta_ADRE=None
    if run_cfg.get("has_rsutcsaf",False):
        if "rsutcsaf" in hist and "rsutcsaf" in nolu:
            af_h=sel(hist["rsutcsaf"],dates_h,common)
            af_n=sel(nolu["rsutcsaf"],dates_n,common)
            delta_ADRE=(mean_with_validity(af_h-rsutcs_h)-
                        mean_with_validity(af_n-rsutcs_n)).astype(np.float32)
            print_sub("  \u2713 \u0394ADRE computed")

    jm=(np.isfinite(delta_ALB)&np.isfinite(delta_rsutcs)&
        np.isfinite(delta_AOD)&((cmask==1)|(cmask==2)))
    for cid,cn in [(1,"India"),(2,"China")]:
        print_sub(f"  {cn} valid: {int(((cmask==cid)&jm).sum())}")

    xsec_rsutcs={}
    for cid,cn in [(1,"India"),(2,"China")]:
        ii,jj=np.where((cmask==cid)&jm)
        r=xsec_regression(delta_rsutcs[ii,jj],delta_ALB[ii,jj],delta_AOD[ii,jj])
        xsec_rsutcs[cn]=r
        b1,_,p1,_,r2,n=r; s1="\u2713" if np.isfinite(b1) and b1>0 else "\u2717"
        print_sub(f"  {cn} \u0394rsutcs: \u03b2={b1:+.2f}{s1} R\u00b2={r2:.2f} p={p1:.4f} n={n}")

    xsec_ADRE={}
    if delta_ADRE is not None:
        jm_a=jm&np.isfinite(delta_ADRE)
        for cid,cn in [(1,"India"),(2,"China")]:
            ii,jj=np.where((cmask==cid)&jm_a)
            r=xsec_regression(delta_ADRE[ii,jj],delta_ALB[ii,jj],delta_AOD[ii,jj])
            xsec_ADRE[cn]=r
            b1,_,p1,_,r2,n=r; s1="\u2713" if np.isfinite(b1) and b1>0 else "\u2717"
            print_sub(f"  {cn} \u0394ADRE:  \u03b2={b1:+.2f}{s1} R\u00b2={r2:.2f} p={p1:.4f} n={n}")

    country_stats={}
    for cid,cn in [(1,"India"),(2,"China")]:
        d={"delta_ALB":cw(delta_ALB,TARGET_LAT,cmask,cid,jm),
           "delta_rsutcs":cw(delta_rsutcs,TARGET_LAT,cmask,cid,jm),
           "delta_AOD":cw(delta_AOD,TARGET_LAT,cmask,cid,jm)}
        if delta_rsut is not None: d["delta_rsut"]=cw(delta_rsut,TARGET_LAT,cmask,cid,jm)
        if delta_ADRE is not None: d["delta_ADRE"]=cw(delta_ADRE,TARGET_LAT,cmask,cid,jm)
        country_stats[cn]=d
    for f2,nm in [(delta_ALB,"delta_ALB"),(delta_rsutcs,"delta_rsutcs"),(delta_AOD,"delta_AOD")]:
        save_field_csv(f2,TARGET_LAT,TARGET_LON,cmask,nm,os.path.join(CSV_DIR,f"{tag}_{nm}.csv"))
    if delta_ADRE is not None:
        save_field_csv(delta_ADRE,TARGET_LAT,TARGET_LON,cmask,"delta_ADRE",
                       os.path.join(CSV_DIR,f"{tag}_delta_ADRE.csv"))

    return {"delta_ALB":delta_ALB,"delta_rsutcs":delta_rsutcs,
            "delta_AOD":delta_AOD,"delta_rsut":delta_rsut,"delta_ADRE":delta_ADRE,
            "xsec_rsutcs":xsec_rsutcs,"xsec_ADRE":xsec_ADRE,
            "country":country_stats,"jm":jm,
            "tag":tag,"role":run_cfg["role"],
            "model":run_cfg["model"],"model_id":run_cfg["model_id"],"real":run_cfg["real"]}


# ============================================================
# ★ 加载 CERES 观测趋势（用于 scatter 中的 CERES 散点）
# ============================================================
def load_ceres_trends(cmask, nw):
    """
    从 CERES 月均值 NPZ 加载 ALB 和 ACE，
    计算 2005–2014 的逐格点 Theil-Sen 年趋势 × 10 年 = 总变化量。
    返回 (trend_ALB, trend_ACE, jm_ceres) 形状 = (nlat, nlon)
    """
    cache = os.path.join(NPZ_DIR, "ceres_trends_200501_201412.npz")
    if os.path.exists(cache):
        print_sub("  [CERES trends] cache found")
        obj = np.load(cache)
        return obj["trend_ALB"], obj["trend_ACE"], obj["jm"]

    alb_fn = os.path.join(CERES_MONTH, "adjsfcalb_monthly.npz")
    prs_fn = os.path.join(CERES_MONTH, "adjpristineswup_monthly.npz")
    clr_fn = os.path.join(CERES_MONTH, "adjclrswup_monthly.npz")
    for fn in [alb_fn, prs_fn, clr_fn]:
        if not os.path.exists(fn):
            print_sub(f"  \u26a0 CERES file not found: {os.path.basename(fn)}")
            return None, None, None

    print_sub("  [CERES trends] loading monthly data...")
    alb_obj = np.load(alb_fn); prs_obj = np.load(prs_fn); clr_obj = np.load(clr_fn)
    dates_c = alb_obj["dates"].astype(str)
    alb_full = alb_obj["data"].astype(np.float32)
    prs_full = prs_obj["data"].astype(np.float32)
    clr_full = clr_obj["data"].astype(np.float32)
    lat_c = alb_obj["lat"].astype(np.float64)
    lon_c = alb_obj["lon"].astype(np.float64)

    # ADRE = pristine - clearsky; ACE = min(ADRE, 0)
    adre = prs_full - clr_full
    adre = np.where(np.abs(adre) < 300, adre, np.nan)
    ace = np.where(adre < 0, adre, np.nan).astype(np.float32)

    # 子集 2005-2014
    mt = np.array([200501 <= int(d) <= 201412 for d in dates_c])
    alb_sub = alb_full[mt]; ace_sub = ace[mt]; dates_sub = dates_c[mt]

    # 裁剪到研究区
    ila = np.array([int(np.argmin(np.abs(lat_c - v))) for v in TARGET_LAT])
    ilo = np.array([int(np.argmin(np.abs(lon_c - v))) for v in TARGET_LON])
    alb_r = alb_sub[:, ila, :][:, :, ilo]
    ace_r = ace_sub[:, ila, :][:, :, ilo]

    # 年均值
    years_d = np.array([int(d[:4]) for d in dates_sub])
    uniq_y = np.unique(years_d)
    nlat, nlon = len(TARGET_LAT), len(TARGET_LON)
    alb_yr = np.full((len(uniq_y), nlat, nlon), np.nan, dtype=np.float32)
    ace_yr = np.full((len(uniq_y), nlat, nlon), np.nan, dtype=np.float32)
    for yi, yv in enumerate(uniq_y):
        ym = years_d == yv
        n_m = ym.sum()
        if n_m < 9: continue
        with np.errstate(all="ignore"):
            a_m = alb_r[ym]
            n_valid = np.sum(np.isfinite(a_m), axis=0)
            alb_yr[yi] = np.where(n_valid >= int(np.ceil(n_m * 0.8)),
                                   np.nanmean(a_m, axis=0), np.nan)
            c_m = ace_r[ym]
            n_valid2 = np.sum(np.isfinite(c_m), axis=0)
            ace_yr[yi] = np.where(n_valid2 >= int(np.ceil(n_m * 0.8)),
                                   np.nanmean(c_m, axis=0), np.nan)

    print_sub(f"  [CERES trends] computing Theil-Sen per grid ({nlat}x{nlon})...")
    trend_ALB = np.full((nlat, nlon), np.nan, dtype=np.float32)
    trend_ACE = np.full((nlat, nlon), np.nan, dtype=np.float32)
    yrs_f = uniq_y.astype(np.float64)
    for i in range(nlat):
        for j in range(nlon):
            if (cmask[i, j] != 1) and (cmask[i, j] != 2): continue
            va = alb_yr[:, i, j]; vc = ace_yr[:, i, j]
            fin_a = np.isfinite(va); fin_c = np.isfinite(vc)
            if fin_a.sum() >= 7:
                sl, _, _, _ = theilslopes(va[fin_a], yrs_f[fin_a])
                trend_ALB[i, j] = sl * 10.0   # 10 年总变化
            if fin_c.sum() >= 7:
                sl, _, _, _ = theilslopes(vc[fin_c], yrs_f[fin_c])
                trend_ACE[i, j] = sl * 10.0

    jm_c = np.isfinite(trend_ALB) & np.isfinite(trend_ACE) & ((cmask==1)|(cmask==2))
    np.savez_compressed(cache, trend_ALB=trend_ALB, trend_ACE=trend_ACE, jm=jm_c)
    for cid, cn in [(1,"India"),(2,"China")]:
        n = int(((cmask==cid)&jm_c).sum())
        print_sub(f"  CERES {cn}: {n} grids with valid trends")
    return trend_ALB, trend_ACE, jm_c


# ============================================================
# 加载 CERES 061 β_ALB（用于 bar chart）
# ============================================================
def load_ceres_beta(cmask):
    """返回 dict { 'India': float, 'China': float } 或 None"""
    ceres_fn = os.path.join(BETA_061_BASE,
                             "LGHAP/clearsky/A1_beta1_monthly_beta.csv")
    if not os.path.exists(ceres_fn):
        # 尝试子目录
        alt = os.path.join(BETA_061_BASE,
                            "LGHAP/clearsky/deseasonal_nofilter/A1_beta1_monthly_beta.csv")
        if os.path.exists(alt): ceres_fn = alt
        else:
            print_sub(f"  \u26a0 CERES 061 beta CSV not found"); return None

    cdf = pd.read_csv(ceres_fn)
    cl = [c.lower() for c in cdf.columns]
    if "lat" not in cl or "lon" not in cl:
        print_sub("  \u26a0 CERES beta CSV missing lat/lon"); return None
    lc = [c for c in cdf.columns if c.lower()=="lat"][0]
    oc = [c for c in cdf.columns if c.lower()=="lon"][0]
    vc = [c for c in cdf.columns if c.lower() not in ("lat","lon","country","dates")][0]

    cfield = np.full((len(TARGET_LAT),len(TARGET_LON)),np.nan,dtype=np.float32)
    for _,rd in cdf.iterrows():
        la=float(rd[lc]); lo=float(rd[oc])
        if LAT_MIN<=la<=LAT_MAX and LON_MIN<=lo<=LON_MAX:
            i=np.argmin(np.abs(TARGET_LAT-la)); j=np.argmin(np.abs(TARGET_LON-lo))
            cfield[i,j]=float(rd[vc])
    vals={}
    for cid,cn in [(1,"India"),(2,"China")]:
        wm=cw(cfield,TARGET_LAT,cmask,cid)
        if np.isfinite(wm): vals[cn]=wm
    return vals if vals else None


# ============================================================
# 汇总表
# ============================================================
def make_summary_table(all_results):
    print_step("Summary table")
    rows=[]
    for res in all_results:
        for cn in ["India","China"]:
            xr=res["xsec_rsutcs"].get(cn,(np.nan,)*6)
            xa=res["xsec_ADRE"].get(cn,(np.nan,)*6)
            cs=res["country"].get(cn,{})
            rows.append({"model":res["model"],"model_id":res["model_id"],
                "run":res["tag"],"real":res["real"],"role":res["role"],
                "country":cn,
                "beta_ALB_rsutcs":xr[0],"pval_ALB_rsutcs":xr[2],"R2_rsutcs":xr[4],"n_rsutcs":xr[5],
                "beta_ALB_ADRE":xa[0],"pval_ALB_ADRE":xa[2],"R2_ADRE":xa[4],"n_ADRE":xa[5],
                "delta_ALB_mean":cs.get("delta_ALB",np.nan),
                "delta_rsutcs_mean":cs.get("delta_rsutcs",np.nan),
                "delta_ADRE_mean":cs.get("delta_ADRE",np.nan),
                "delta_AOD_mean":cs.get("delta_AOD",np.nan)})
    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR,"hist_noLu_summary.csv"),index=False)
    print_sub(f"  {len(df)} rows\n")
    for _,r in df.iterrows():
        b1=r["beta_ALB_rsutcs"]; s1="\u2713" if np.isfinite(b1) and b1>0 else "\u2717"
        ba=r["beta_ALB_ADRE"]
        ba_s=f"{ba:+.2f}" if np.isfinite(ba) else "---"
        print_sub(f"  {r['run']:<25s} {r['country']:>7s}  rsutcs={b1:+.2f}{s1}  ADRE={ba_s}")
    return df


# ============================================================
# 差值地图
# ============================================================
def plot_delta_maps(res, cmask):
    tag=res["tag"]; print_sub(f"  delta maps: {tag}")
    panels=[("delta_ALB","\u0394ALB (hist\u2212noLu)","albedo"),
            ("delta_rsutcs","\u0394rsutcs (hist\u2212noLu)","W m\u207b\u00b2"),
            ("delta_AOD","\u0394AOD (hist\u2212noLu)","")]
    if res["delta_ADRE"] is not None:
        panels.append(("delta_ADRE","\u0394ADRE (hist\u2212noLu)","W m\u207b\u00b2"))
    elif res.get("delta_rsut") is not None:
        panels.append(("delta_rsut","\u0394rsut (hist\u2212noLu)","W m\u207b\u00b2"))
    fig,axes=plt.subplots(2,2,figsize=(26,18),
                           subplot_kw={"projection":ccrs.PlateCarree()},
                           gridspec_kw={"hspace":0.30,"wspace":0.08})
    for idx,ax in enumerate(axes.flat):
        if idx<len(panels):
            key,title,unit=panels[idx]; field=res.get(key,None)
            if field is None: ax.set_visible(False); continue
            draw_map_panel(fig,ax,field,TARGET_LAT,TARGET_LON,cmask,title,unit,jm=res["jm"])
        else: ax.set_visible(False)
    fig.suptitle(f"hist \u2212 hist-noLu  |  {res['model_id']} {res['real']}  (2005\u20132014)",
                 fontsize=FONTTITLE,fontweight="bold",y=0.98)
    savefig(fig,os.path.join(OUT_DIR,f"fig_delta_maps_{tag}.png"))


# ============================================================
# ★ 散点辅助：统一散点绘制 + 拟合线 + 统计标注
# ============================================================
def _scatter_fit(ax, x, y, color, edge_color, marker, label_prefix,
                 ms=38, alpha_fill=0.50, lw_edge=0.7):
    fin = np.isfinite(x) & np.isfinite(y)
    n = int(fin.sum())
    if n < 5: return None
    ax.scatter(x[fin], y[fin], s=ms, alpha=alpha_fill, color=color,
               marker=marker, edgecolors=edge_color, linewidths=lw_edge,
               zorder=ZO_FILL)
    sl, ic, _, _ = theilslopes(y[fin], x[fin])
    xfit = np.linspace(float(x[fin].min()), float(x[fin].max()), 60)
    ax.plot(xfit, ic + sl * xfit, "-", color=edge_color, lw=2.2, zorder=ZO_MARK)
    r, p = pearsonr(x[fin], y[fin]); r2 = r ** 2
    lbl = fmt_stat_label(label_prefix, sl, r2, p, n)
    return mpatches.Patch(facecolor=color, edgecolor=edge_color, linewidth=1.2,
                          alpha=0.75, label=lbl)


# ============================================================
# ★ 截面散点图（加入 CERES + 统一描边透明度）
# ============================================================
def plot_xsec_scatter(all_results, cmask, ceres_trends):
    print_step("Cross-section scatter: \u0394Y vs \u0394ALB")

    def _clr_key(res):
        if res["model"]=="CNRM":  return "CNRM_rsutcs"
        if res["model"]=="MIROC": return "MIROC_r1"
        r=res["real"]
        if "r2" in r: return "IPSL_r2"
        if "r3" in r: return "IPSL_r3"
        if "r4" in r: return "IPSL_r4"
        return "IPSL_r2"

    trend_ALB, trend_ACE, jm_ceres = ceres_trends

    fig, axes = plt.subplots(1, 2, figsize=(24, 11))

    for ax_idx, (cid, cn) in enumerate([(1, "India"), (2, "China")]):
        ax = axes[ax_idx]
        handles = []

        for res in all_results:
            sel = (cmask == cid) & res["jm"]
            if int(sel.sum()) < 5: continue
            ii, jj = np.where(sel)
            x = res["delta_ALB"][ii, jj]

            # Δrsutcs
            ck = _clr_key(res)
            h = _scatter_fit(ax, x, res["delta_rsutcs"][ii, jj],
                             CLR[ck], EDGE[ck], MK[ck],
                             f"{res['model_id']} {res['real']} \u0394rsutcs")
            if h: handles.append(h)

            # CNRM ΔADRE
            if res["delta_ADRE"] is not None:
                jm_a = sel & np.isfinite(res["delta_ADRE"])
                ii2, jj2 = np.where(jm_a)
                if len(ii2) >= 5:
                    h2 = _scatter_fit(ax, res["delta_ALB"][ii2, jj2],
                                       res["delta_ADRE"][ii2, jj2],
                                       CLR["CNRM_ADRE"], EDGE["CNRM_ADRE"],
                                       MK["CNRM_ADRE"],
                                       f"{res['model_id']} \u0394ADRE",
                                       ms=45, alpha_fill=0.60)
                    if h2: handles.append(h2)

        # ★ CERES 观测趋势（trend_ALB vs trend_ACE）
        if trend_ALB is not None and jm_ceres is not None:
            sel_c = (cmask == cid) & jm_ceres
            ii_c, jj_c = np.where(sel_c)
            if len(ii_c) >= 5:
                h_c = _scatter_fit(ax,
                                    trend_ALB[ii_c, jj_c],
                                    trend_ACE[ii_c, jj_c],
                                    CLR["CERES"], EDGE["CERES"], MK["CERES"],
                                    "CERES obs (ACE trend)",
                                    ms=50, alpha_fill=0.55, lw_edge=0.9)
                if h_c: handles.append(h_c)

        ax.axhline(0, color="gray", lw=0.8, ls="--", zorder=1)
        ax.axvline(0, color="gray", lw=0.8, ls="--", zorder=1)
        ax.set_xlabel("\u0394ALB (per unit ALB)", fontsize=FONTLABEL)
        ax.set_ylabel("\u0394Y (W m\u207b\u00b2 per unit ALB)", fontsize=FONTLABEL)
        ax.set_title(cn, fontsize=FONTTITLE, fontweight="bold")
        if handles:
            ax.legend(handles=handles, fontsize=FONTLEGEND - 1, loc="best",
                      framealpha=0.92, handlelength=1.2, handletextpad=0.5)
        ax.grid(alpha=0.25, ls="--")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle(
        "\u0394rsutcs & \u0394ADRE vs \u0394ALB  |  hist \u2212 noLu + CERES obs  (2005\u20132014)",
        fontsize=FONTTITLE, fontweight="bold", y=1.02)
    fig.text(0.5, 0.97,
             "Green=CNRM (dark=\u0394ADRE, light=\u0394rsutcs)  "
             "Blue=IPSL  Orange=MIROC  Red=CERES",
             ha="center", fontsize=FONTSMALL + 1, style="italic")
    savefig(fig, os.path.join(OUT_DIR, "fig_xsec_scatter_deltaALB_multiY.png"))


# ============================================================
# ★ 柱状图：India 左 China 右，rsutcs+ADRE 同 panel，ADRE 斜纹
#    柱状数据单独输出 CSV
# ============================================================
def plot_beta_bar(summary_df, ceres_beta, cmask):
    print_step("Multi-model \u03b2_ALB bar chart (v3: India|China panels)")

    # ── 构造绘图数据表 ───────────────────────────────────────
    #  每行: (label, color_key, beta_rsutcs, beta_ADRE)
    #  beta_ADRE = NaN 表示该模式没有 ADRE
    bar_entries = []   # list of dict

    # CNRM
    cnrm = summary_df[summary_df["model"]=="CNRM"]
    if len(cnrm):
        for cn in ["India","China"]:
            sub=cnrm[cnrm["country"]==cn]
            if len(sub):
                bar_entries.append({
                    "label":"CNRM-ESM2-1","color_rsutcs":"CNRM_rsutcs",
                    "color_ADRE":"CNRM_ADRE","country":cn,
                    "beta_rsutcs":float(sub["beta_ALB_rsutcs"].iloc[0]),
                    "p_rsutcs":float(sub["pval_ALB_rsutcs"].iloc[0]),
                    "beta_ADRE":float(sub["beta_ALB_ADRE"].iloc[0])
                        if np.isfinite(sub["beta_ALB_ADRE"].iloc[0]) else np.nan,
                    "p_ADRE":float(sub["pval_ALB_ADRE"].iloc[0])
                        if np.isfinite(sub["pval_ALB_ADRE"].iloc[0]) else np.nan,
                })

    # IPSL r2/r3/r4
    for real, ck in [("r2i1p1f1","IPSL_r2"),("r3i1p1f1","IPSL_r3"),
                      ("r4i1p1f1","IPSL_r4")]:
        sub=summary_df[(summary_df["model"]=="IPSL")&(summary_df["real"]==real)]
        if len(sub):
            for cn in ["India","China"]:
                s2=sub[sub["country"]==cn]
                if len(s2):
                    bar_entries.append({
                        "label":f"IPSL {real[:2]}","color_rsutcs":ck,
                        "color_ADRE":None,"country":cn,
                        "beta_rsutcs":float(s2["beta_ALB_rsutcs"].iloc[0]),
                        "p_rsutcs":float(s2["pval_ALB_rsutcs"].iloc[0]),
                        "beta_ADRE":np.nan,"p_ADRE":np.nan,
                    })

    # MIROC
    miroc=summary_df[summary_df["model"]=="MIROC"]
    if len(miroc):
        for cn in ["India","China"]:
            sub=miroc[miroc["country"]==cn]
            if len(sub):
                bar_entries.append({
                    "label":"MIROC-ES2L","color_rsutcs":"MIROC_r1",
                    "color_ADRE":None,"country":cn,
                    "beta_rsutcs":float(sub["beta_ALB_rsutcs"].iloc[0]),
                    "p_rsutcs":float(sub["pval_ALB_rsutcs"].iloc[0]),
                    "beta_ADRE":np.nan,"p_ADRE":np.nan,
                })

    # CERES（只有 ADRE 路径的 β）
    if ceres_beta:
        for cn in ["India","China"]:
            if cn in ceres_beta:
                bar_entries.append({
                    "label":"CERES+LGHAP (obs)","color_rsutcs":None,
                    "color_ADRE":"CERES","country":cn,
                    "beta_rsutcs":np.nan,"p_rsutcs":np.nan,
                    "beta_ADRE":ceres_beta[cn],"p_ADRE":np.nan,
                })

    # ── 输出 CSV ─────────────────────────────────────────────
    bar_df = pd.DataFrame(bar_entries)
    bar_csv_fn = os.path.join(CSV_DIR, "fig_beta_ALB_dual_bar_data.csv")
    bar_df.to_csv(bar_csv_fn, index=False)
    print_sub(f"  \u2713 bar data CSV: {bar_csv_fn}")

    # ── 绘图 ─────────────────────────────────────────────────
    countries = ["India", "China"]
    # 确定每个国家有哪些唯一 label（保持顺序）
    all_labels = []
    for e in bar_entries:
        if e["label"] not in all_labels: all_labels.append(e["label"])

    fig, axes = plt.subplots(1, 2, figsize=(22, 9), gridspec_kw={"wspace": 0.25})

    for ax_idx, cn in enumerate(countries):
        ax = axes[ax_idx]
        entries_cn = [e for e in bar_entries if e["country"] == cn]
        labels_cn = []
        for e in entries_cn:
            if e["label"] not in labels_cn: labels_cn.append(e["label"])

        x = np.arange(len(labels_cn))
        width = 0.35
        drawn_legend = {}

        for li, lbl in enumerate(labels_cn):
            es = [e for e in entries_cn if e["label"] == lbl]
            if not es: continue
            e = es[0]

            # rsutcs bar（实心）
            if np.isfinite(e["beta_rsutcs"]):
                ck = e["color_rsutcs"]
                fc = CLR[ck]; ec = EDGE[ck]
                b = ax.bar(li - width / 2, e["beta_rsutcs"], width * 0.90,
                           color=fc, edgecolor=ec, linewidth=1.5,
                           zorder=3, alpha=0.88)
                # 标注数值
                v = e["beta_rsutcs"]
                ya = v + (0.8 if v >= 0 else -0.8)
                p_s = "p<0.001" if e["p_rsutcs"] < 0.001 else \
                    f"p={e['p_rsutcs']:.2f}" if np.isfinite(e["p_rsutcs"]) else ""
                ax.text(li - width / 2, ya, f"{v:+.2f}\n{p_s}",
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=FONTSMALL - 1, fontweight="bold",
                        color=ec, zorder=5)
                if lbl not in drawn_legend:
                    drawn_legend[lbl + "_rs"] = mpatches.Patch(
                        facecolor=fc, edgecolor=ec, linewidth=1.2,
                        label=f"{lbl} \u0394rsutcs")

            # ADRE bar（斜纹 ///）
            if np.isfinite(e["beta_ADRE"]):
                ck_a = e["color_ADRE"]
                if ck_a is None: continue
                fc_a = CLR[ck_a]; ec_a = EDGE[ck_a]
                b2 = ax.bar(li + width / 2, e["beta_ADRE"], width * 0.90,
                            color=fc_a, edgecolor=ec_a, linewidth=1.5,
                            hatch="///", zorder=3, alpha=0.88)
                v2 = e["beta_ADRE"]
                ya2 = v2 + (0.8 if v2 >= 0 else -0.8)
                p_s2 = ""
                if np.isfinite(e["p_ADRE"]):
                    p_s2 = "p<0.001" if e["p_ADRE"] < 0.001 else f"p={e['p_ADRE']:.2f}"
                ax.text(li + width / 2, ya2, f"{v2:+.2f}\n{p_s2}",
                        ha="center", va="bottom" if v2 >= 0 else "top",
                        fontsize=FONTSMALL - 1, fontweight="bold",
                        color=ec_a, zorder=5)
                if lbl not in drawn_legend or (lbl + "_ad") not in drawn_legend:
                    drawn_legend[lbl + "_ad"] = mpatches.Patch(
                        facecolor=fc_a, edgecolor=ec_a, linewidth=1.2,
                        hatch="///", label=f"{lbl} \u0394ADRE")

        ax.axhline(0, color="black", lw=0.8, ls="--", zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_cn, fontsize=FONTSMALL, rotation=25, ha="right")
        ax.set_ylabel(r"$\hat{\beta}_{\rm ALB}$  (W m$^{-2}$ per unit ALB)",
                      fontsize=FONTLABEL - 1)
        ax.set_title(cn, fontsize=FONTTITLE, fontweight="bold")
        if drawn_legend:
            ax.legend(handles=list(drawn_legend.values()),
                      fontsize=FONTLEGEND - 1, loc="best", framealpha=0.92)
        ax.grid(axis="y", alpha=0.3, ls="--", zorder=1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle(
        r"Multi-model $\hat{\beta}_{\rm ALB}$: "
        "solid = \u0394rsutcs (total TOA)  |  hatched = \u0394ADRE (aerosol pathway)",
        fontsize=FONTTITLE - 1, fontweight="bold", y=1.02)
    plt.tight_layout()
    savefig(fig, os.path.join(OUT_DIR, "fig_beta_ALB_dual_bar.png"))


# ============================================================
# 气溶胶调制占比
# ============================================================
def report_aerosol_fraction(all_results, cmask):
    print_step("Aerosol modulation fraction (CNRM)")
    cnrm = [r for r in all_results if r["model"]=="CNRM" and r["delta_ADRE"] is not None]
    if not cnrm: print_sub("  no CNRM \u0394ADRE data"); return
    res = cnrm[0]; rows = []
    for cid, cn in [(1,"India"),(2,"China")]:
        jm_a = res["jm"] & np.isfinite(res["delta_ADRE"])
        sm = (cmask == cid) & jm_a; ii, jj = np.where(sm)
        if len(ii) == 0: continue
        rs = res["delta_rsutcs"][ii, jj]; ad = res["delta_ADRE"][ii, jj]
        safe = np.abs(rs) > 1e-6
        ratio = np.where(safe, ad / rs * 100, np.nan)
        cos = np.cos(np.deg2rad(TARGET_LAT[ii])); fin = np.isfinite(ratio)
        wm = float(np.sum(ratio[fin]*cos[fin])/np.sum(cos[fin])) if fin.any() else np.nan
        rows.append({"country":cn,"n":int(fin.sum()),"frac_pct_mean":wm,
                     "frac_pct_median":float(np.nanmedian(ratio)),
                     "frac_pct_p25":float(np.nanpercentile(ratio,25)),
                     "frac_pct_p75":float(np.nanpercentile(ratio,75))})
        print_sub(f"  {cn}: \u0394ADRE/\u0394rsutcs = {wm:+.1f}%  "
                  f"[P25={rows[-1]['frac_pct_p25']:+.1f}%, P75={rows[-1]['frac_pct_p75']:+.1f}%]")
    pd.DataFrame(rows).to_csv(os.path.join(CSV_DIR,"CNRM_aerosol_modulation_fraction.csv"),
                               index=False)

def report_ensemble_spread(all_results):
    print_step("Ensemble spread (IPSL)")
    ipsl=[r for r in all_results if r["model"]=="IPSL"]
    if len(ipsl)<2: print_sub("  <2 IPSL, skip"); return
    rows=[]
    for res in ipsl:
        for cn in ["India","China"]:
            xr=res["xsec_rsutcs"].get(cn,(np.nan,)*6)
            cs=res["country"].get(cn,{})
            rows.append({"run":res["tag"],"real":res["real"],"role":res["role"],
                         "country":cn,"beta_ALB_rsutcs":xr[0],"R2_rsutcs":xr[4],
                         "delta_ALB":cs.get("delta_ALB",np.nan),
                         "delta_rsutcs":cs.get("delta_rsutcs",np.nan)})
    edf=pd.DataFrame(rows)
    edf.to_csv(os.path.join(CSV_DIR,"ensemble_spread_IPSL.csv"),index=False)
    for cn in ["India","China"]:
        sub=edf[edf["country"]==cn]; b=sub["beta_ALB_rsutcs"].dropna().values
        if len(b)>=2:
            print_sub(f"  {cn}: mean={np.mean(b):+.2f} std={np.std(b):.2f} "
                      f"range=[{np.min(b):+.2f},{np.max(b):+.2f}]")


# ============================================================
# method.txt
# ============================================================
def save_method():
    zh = """
084bstepHistNoLuValidation.py  方法说明 (v3)
================================================
1. hist-noLu 实验与 historical 共享完全相同的大气强迫，
   唯一差异为土地利用保持 1850 年不变。
   ΔX = X_hist − X_noLu = 纯粹由土地利用变化导致的效应。

2. 双因变量设计
   (a) Δrsutcs → 反照率变化对 TOA 总短波辐射的影响（一阶效应）
   (b) ΔADRE = Δ(rsutcsaf − rsutcs) → 对气溶胶辐射效应的调制（二阶效应，仅 CNRM）

3. CERES 观测：计算 2005–2014 逐格点 Theil-Sen 年趋势 × 10 年的
   ALB 和 ACE 总变化量，在散点图中作为观测参考。

4. 80% 有效月要求。

5. 配色统一：scatter 和 bar 完全一致。
"""
    en = """
084bstepHistNoLuValidation.py  Methods (v3)
================================================
1. hist-noLu shares identical atmospheric forcings with historical;
   only land use differs (fixed at 1850).

2. Dual dependent variable:
   (a) delta_rsutcs: total TOA SW response (1st-order)
   (b) delta_ADRE: aerosol modulation (2nd-order, CNRM only)

3. CERES: 2005-2014 Theil-Sen ALB and ACE trends (x10yr) as
   observational reference in the scatter.

4. 80% validity.  5. Consistent colors across scatter and bar.
"""
    for fn,c in [("method_zh.txt",zh),("method_en.txt",en)]:
        with open(os.path.join(OUT_DIR,fn),"w",encoding="utf-8") as f: f.write(c)
    print_sub("  \u2713 method.txt saved")


# ============================================================
# main
# ============================================================
def main():
    print_step("084b v3 \u2014 Multi-model hist\u2212noLu validation")
    nw = getnworkers()
    print_sub(f"nworkers={nw}")

    cmask = load_country_mask()
    print_sub(f"mask: India={int((cmask==1).sum())}  China={int((cmask==2).sum())}")

    # ── 目录检查 ─────────────────────────────────────────────
    print_step("Directory check")
    for rc in RUNS:
        for key in ["hist_dir","nolu_dir"]:
            d=rc[key]; ex=os.path.isdir(d)
            mk="\u2713" if ex else "\u2716"
            info=f"({len([f for f in os.listdir(d) if f.endswith('.nc')])} .nc)" if ex else "NOT FOUND"
            print_sub(f"  {mk} {rc['model']:6s} {key}: {os.path.relpath(d,CMIP_BASE)}  {info}")
    if os.path.isdir(CMIP_BASE):
        for d in sorted(os.listdir(CMIP_BASE)):
            if "cnrm" in d.lower():
                full=os.path.join(CMIP_BASE,d)
                if os.path.isdir(full):
                    print_sub(f"    found: {d}/ -> {sorted(os.listdir(full))}")

    # ── 处理所有 run ─────────────────────────────────────────
    all_results = []
    for rc in RUNS:
        res = process_one_run(rc, cmask, nw)
        if res is not None: all_results.append(res)
        else: print_sub(f"  \u26a0 {rc['model']}_{rc['real']} skipped")
    if not all_results:
        print_step("\u2716 No valid results."); return

    # ── CERES 趋势 + β ──────────────────────────────────────
    print_step("Loading CERES data")
    ceres_trends = load_ceres_trends(cmask, nw)
    ceres_beta = load_ceres_beta(cmask)
    if ceres_beta:
        for cn,v in ceres_beta.items():
            print_sub(f"  CERES 061 \u03b2_ALB {cn}: {v:+.2f}")

    # ── 汇总表 ───────────────────────────────────────────────
    summary_df = make_summary_table(all_results)

    # ── 差值地图 ─────────────────────────────────────────────
    print_step("Delta maps")
    for res in all_results:
        if res["role"] == "main": plot_delta_maps(res, cmask)

    # ── 截面散点图 ───────────────────────────────────────────
    plot_xsec_scatter(all_results, cmask, ceres_trends)

    # ── 柱状图 ───────────────────────────────────────────────
    plot_beta_bar(summary_df, ceres_beta, cmask)

    # ── 气溶胶调制占比 ──────────────────────────────────────
    report_aerosol_fraction(all_results, cmask)

    # ── Ensemble spread ──────────────────────────────────────
    report_ensemble_spread(all_results)

    # ── method.txt ───────────────────────────────────────────
    save_method()

    # ── 文件汇总 ─────────────────────────────────────────────
    print_step("Output files")
    for root, dirs, files in os.walk(OUT_DIR):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if fn.endswith((".png",".svg",".csv",".txt",".npz")):
                fp = os.path.join(root, fn)
                print(f"  {os.path.relpath(fp, OUT_DIR)}  ({os.path.getsize(fp):,} bytes)",
                      flush=True)

    print_step("084b v3 done")


if __name__ == "__main__":
    main()
