"""Field observations, terrain associations and signed Start 11 budgets."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from rasterio.transform import xy
from scipy.interpolate import griddata

from iMPACTools import observed_erosion as obs, observed_budget as budget, sediment_budget as sb
from iMPACTools.rusle_viewer import _layer
from iMPACTools.spatial_interpolation import idw


def illustration():
    fig = go.Figure()
    for name,value,colour in [("Gross loss",12,"#dc8639"),("Deposition",-8,"#3687bd"),
                              ("Tillage",-6,"#8262bc"),("Combined",-2,"#12877b")]:
        fig.add_bar(x=[name],y=[value],marker_color=colour,text=[f"{value:+}"],
                    textposition="outside",hoverinfo="skip")
    fig.update_layout(height=235,margin=dict(l=4,r=4,t=6,b=4),showlegend=False,
                      yaxis=dict(title="t/ha/yr",range=[-12,16],fixedrange=True),
                      xaxis=dict(fixedrange=True))
    fig.add_hline(y=0,line_width=1,line_color="grey")
    return fig


def linked(site,frame,feature,i):
    a = np.where(site.inside,site.layers[feature],np.nan)
    lo,hi = np.nanpercentile(a,[2,98])
    d = _layer(a,"YlGnBu",feature,lo,max(lo+1e-10,hi),4 if feature=="K (IDW)" else 2)
    d.update(width=a.shape[1],height=a.shape[0],x=frame.col.tolist(),y=frame.row.tolist(),
             labels=frame.ID.astype(str).tolist(),focus=int(i),
             dotColors=["#cf6317" if above else "#192c51" for above in frame.Z>frame.Z.median()],
             values={str(j):f"{a.flat[j]:.4g}" for j in np.flatnonzero(np.isfinite(a))})
    return d


def scatter(frame,x,y,i,xlabel,ylabel,fit=False,agreement=False):
    fig = go.Figure()
    if fit:
        ends = frame.sort_values(x).iloc[[0,-1]]
        fig.add_scatter(x=ends[x],y=ends.Fitted,mode="lines",line=dict(color="#db8640"),hoverinfo="skip")
    if agreement:
        ends = [min(frame[x].min(),frame[y].min()),max(frame[x].max(),frame[y].max())]
        fig.add_scatter(x=ends,y=ends,mode="lines",line=dict(color="grey",dash="dash"),hoverinfo="skip")
    fig.add_scatter(x=frame[x],y=frame[y],text=frame.ID.astype(str),mode="markers",
                    marker=dict(size=10,color="#159681"),hovertemplate="ID %{text} · %{x:.4g}, %{y:.4g}<extra></extra>")
    if i in frame.index:
        fig.add_scatter(x=[frame.loc[i,x]],y=[frame.loc[i,y]],mode="markers",
                        marker=dict(symbol="circle-open",size=18,color="#ed4474",line=dict(width=3)),hoverinfo="skip")
    fig.update_layout(height=300,margin=dict(l=8,r=10,b=8,t=10),showlegend=False,
                      xaxis_title=xlabel,yaxis_title=ylabel)
    return fig


def corr(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan,np.nan
    a,b = pd.Series(np.asarray(x)),pd.Series(np.asarray(y))
    return a.corr(b),a.rank().corr(b.rank())


def associations(site,df,feature,cutoff,power):
    common = df.dropna(subset=obs.FEATURES)
    ranking = pd.DataFrame([(f,*corr(common[f],common.Z)) for f in obs.FEATURES],
                           columns=["Feature","Pearson","Spearman"])
    ranking["Absolute rho"] = ranking.Spearman.abs()
    rows = [["Field points",len(df),*corr(df[feature],df.Z)]]
    mask = site.inside & np.isfinite(site.layers[feature])
    if cutoff is not None:
        mask &= site.layers["D8 accumulation (cells)"]<=cutoff
    pts = df[["X","Y"]].to_numpy(float)
    if np.linalg.matrix_rank(pts-pts.mean(axis=0))==2:
        centres = np.column_stack(xy(site.grid["transform"],*np.where(mask),offset="center"))
        linear = griddata(pts,df.Z.to_numpy(),centres,method="linear")
        ok = np.isfinite(linear)
        if ok.sum()>=3:
            terrain = site.layers[feature][mask][ok]
            estimates = {"IDW":idw(pts,df.Z.to_numpy(),tuple(centres[ok].T),power),
                         "Linear":linear[ok],"Nearest":griddata(pts,df.Z.to_numpy(),centres[ok],method="nearest")}
            rows.extend([name,len(z),*corr(terrain,z)] for name,z in estimates.items())
    return ranking.sort_values("Absolute rho",ascending=False),pd.DataFrame(
        rows,columns=["Support","Count","Pearson","Spearman"]),len(common)


def moran(values,w):
    z = np.asarray(values,float)-np.mean(values)
    return float((z @ w @ z)/(z @ z)) if z @ z>1e-20 else np.nan


def pattern(df,k,variable):
    w = obs.neighbours(df,k)
    values = df[variable].to_numpy()
    stat = moran(values,w)
    if not np.isfinite(stat):
        return None,stat
    rng = np.random.RandomState(42)
    null = [moran(rng.permutation(values),w) for _ in range(299)]
    fig = go.Figure(go.Histogram(x=null,marker_color="#69b7a9",nbinsx=20))
    fig.add_vline(x=stat,line_color="#de723a",line_width=3)
    fig.update_layout(xaxis_title="Moran’s I",yaxis_title="Shuffles",height=230,margin=dict(t=8,b=5,l=5,r=5))
    return fig,stat


def session_pairs(snapshot,df):
    run = SimpleNamespace(**snapshot)
    return sb.field_pairs(run,run,run.tillage,run.combined,df,0),snapshot["info"]


def diagnose(pairs,sign,model,k):
    frame = pairs.copy()
    scores = pd.DataFrame(index=pd.Index(budget.MODELS,name="Model"))
    scores["n"] = len(frame)
    if len(frame)>1:
        scores["rho_raw_Z"] = [corr(frame[m],frame.Z)[1] for m in budget.MODELS]
    if sign and len(frame):
        frame["Assumed_FRN"] = sign*frame.Z
        errors = frame[budget.MODELS].sub(frame.Assumed_FRN,axis=0)
        scores["Bias"] = errors.mean()
        scores["MAE"] = errors.abs().mean()
        scores["RMSE"] = np.sqrt(errors.pow(2).mean())
        if len(frame)>=3:
            count = min(k,len(frame)-2)
            w = obs.neighbours(frame,count)
            scores["k"] = count
            scores["Moran_I_error"] = [moran(errors[m],w) for m in budget.MODELS]
        frame["Error"] = errors[model]
        frame["Delta_abs_error"] = errors.Combined.abs()-errors.Water.abs()
    return frame,scores.reset_index()


def archive(df,ranking,support,settings,pairs,scores):
    name = f"{settings['site']}_Observed_{settings['source'].replace(' ','_')}_Streamlit"
    buffer = BytesIO()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/name
        obs.save(folder,df,ranking,support,settings)
        if len(pairs):
            pairs.to_csv(folder/"model_points.csv",index=False)
            scores.to_csv(folder/"model_summary.csv",index=False)
        with ZipFile(buffer,"w",ZIP_DEFLATED) as z:
            for path in folder.iterdir():
                z.write(path,path.relative_to(tmp))
    return name+".zip",buffer.getvalue()
