"""Spatial validation of frozen Test 9 water and tillage candidates."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import process_calibration as calibration, joint_monte_carlo as joint, observed_erosion

MODELS = calibration.MODELS
GROUPS = ['West best', 'Equal sets', 'Equal models', 'All 16']
KEY = ['ID', 'row', 'col']


def choose(root, site):
    options = []
    for path in sorted((root/'iMPACT-Test'/'results').glob(site+'_ProcessCalibration_*'),reverse=True):
        if all((path/f).is_file() for f in ['settings.csv','points.csv','fits.csv','candidates.csv']):
            info = pd.read_csv(path/'settings.csv').iloc[0]
            options.append((f'{info.tracer} · {path.name}', (path,info.tracer,int(info.Z_multiplier))))
    for tracer in ('Pu','Cs'):
        if (root/'Case_studies'/site/'soil_loss'/f'SL_{tracer}.xlsx').exists():
            for sign, meaning in [(1,'loss'),(-1,'gain')]:
                options.append((f'Rebuild Test 9 · {tracer} · assume positive Z means {meaning}',
                                (None,tracer,sign)))
    menu = w.Dropdown(options=options,description='Test 9',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def _predictions(data, rows):
    """Use Test 9 route indices and unit tillage maps at the original cells."""
    result = np.empty((len(rows),len(data.cells)))
    for i,model in enumerate(MODELS):
        subset = rows.model.eq(model).to_numpy()
        if not subset.any():
            continue
        m,t = divmod(i,2)
        route = rows.loc[subset,'route'].to_numpy(int)
        water = data.water[m][:,data.cells][route].astype(float)
        result[subset] = water + rows.loc[subset,'k'].to_numpy()[:,None]*data.ctx.basis[t,data.cells]
    return result


def _saved(path,data,pct):
    pts = pd.read_csv(path/'points.csv',dtype={'ID':str})
    ref = data.points.assign(ID=data.points.ID.astype(str))
    aligned = ref[KEY].merge(pts,on=KEY,how='left',validate='one_to_one')
    if (len(pts)!=len(ref) or not np.array_equal(aligned.fit,ref.fit)
            or not np.allclose(aligned[['X','Y']],ref[['X','Y']],atol=1e-5,rtol=0)
            or not np.allclose(aligned[['Z','target']],ref[['Z','target']],equal_nan=True)):
        raise ValueError('Check site, coordinates, western targets and blank eastern targets.')
    grid = pd.read_csv(path/'candidates.csv',index_col='candidate',float_precision='round_trip')
    best = pd.read_csv(path/'fits.csv',index_col='candidate',float_precision='round_trip')
    expected = calibration.accepted(grid,pct)
    if (not grid.index.is_unique or not grid.model.isin(MODELS).all()
            or not grid.route.isin(range(len(data.cover))).all()
            or not grid.k.isin(calibration.K).all() or not np.isfinite(grid.RMSE).all()
            or not np.array_equal(grid.index.isin(expected.index),grid.accepted)
            or best.model.tolist()!=MODELS or not best.index.is_unique):
        raise ValueError('Invalid Test 9 candidate grid or acceptance flags.')
    route = grid.route.to_numpy(int)
    cols = ['C','TC0','k','RMSE']
    if (not np.allclose(data.cover[route],grid.C) or not np.allclose(data.capacity[route],grid.TC0)
            or not np.allclose(best[cols],grid.loc[best.index,cols])
            or not np.array_equal(best.model,grid.loc[best.index,'model'])
            or not np.allclose(best.RMSE,grid.groupby('model').RMSE.min().loc[MODELS])
            or not np.allclose(_predictions(data,best),aligned[MODELS].to_numpy().T,atol=1e-6)):
        raise ValueError('The Test 9 fits do not match these maps or candidate parameters.')
    return grid,best


def load(root,site,maps,choice):
    path,tracer,sign = choice
    folder = None
    if path:
        meta = pd.read_csv(path/'settings.csv').iloc[0].to_dict()
        if (meta['site']!=site or meta['tracer']!=tracer or meta['Z_multiplier']!=sign
                or meta['storage_pct']!=25):
            raise ValueError('Choose a matching Test 9 process calibration.')
        pct = float(meta['allowance_pct'])
        boundary = float(meta['west_max_column'])
        if meta['ensemble']!='Rebuilt Start 10':
            folder = root/'iMPACT-Start'/'results'/meta['ensemble']
            if folder.parent != root/'iMPACT-Start'/'results' or not folder.is_dir():
                raise ValueError('Restore the original Start 10 ensemble to replay the accepted candidates.')
    else:
        pct = 5.
        # Use coordinates alone to freeze the split before reading eastern target values.
        raw = observed_erosion.load_site(root/'Case_studies'/site).tables[tracer]
        boundary = raw.loc[maps.valid[raw.row.to_numpy(),raw.col.to_numpy()],'col'].quantile(.70)
    if not np.isfinite([pct,boundary]).all() or pct<0:
        raise ValueError('Check the split and tolerance.')
    ensemble = joint.load(root,site,maps,folder)
    data = calibration.prepare(root,ensemble,maps,tracer,sign,boundary=boundary)
    grid,best = _saved(path,data,pct) if path else calibration.fit(data)
    return replay(data,grid,best,pct,path.name if path else 'Test 9 defaults')


def replay(data,grid,best,pct,source):
    """Reconstruct the frozen predictions without using eastern targets."""
    ensemble = data.ctx.data
    site = ensemble.meta['site']
    tracer,sign,boundary = data.tracer,data.sign,data.boundary
    pool = calibration.accepted(grid,pct)
    rows = grid.loc[grid.index.isin(pool.index.union(best.index))].copy()
    rows['accepted'] = rows.index.isin(pool.index)
    rows['model_best'] = rows.index.isin(best.index)
    pred = _predictions(data,rows)
    west = data.points.fit.to_numpy()
    errors = data.target - pred[:,west]
    if not np.allclose(np.sqrt(np.mean(errors**2,axis=1)),rows.RMSE,atol=1e-6):
        raise ValueError('Replay failed to reproduce western errors. Check the original inputs.')
    settings = dict(ensemble.meta,source=source,tracer=tracer,
                    Z_multiplier=sign,allowance_pct=pct,west_max_column=boundary,
                    west=int(west.sum()),east=int((~west).sum()),accepted=len(pool),
                    storage_pct=25,residuals='centred signed west target minus prediction')
    print(f"{site} · {tracer} · {len(pool)} accepted sets across {pool.model.nunique()} formulations "
          f"at +{pct:g}% | {west.sum()} west, {(~west).sum()} reserved")
    print(f"Assumed positive Z = {'loss' if sign==1 else 'gain'} | {settings['source']}")
    return SimpleNamespace(rows=rows,settings=settings,points=data.points,west=west,
                           pred=pred[:,~west],west_error=-errors,noise=errors-errors.mean(axis=1,keepdims=True),
                           folder=data.ctx.net.folder,mask=ensemble.mask,ensemble=ensemble)


def weights(data):
    rows = data.rows
    accepted = rows.accepted.to_numpy(float)
    best = rows.model_best.to_numpy(float)
    count = rows.accepted.groupby(rows.model).transform('sum').to_numpy()
    per_model = accepted/np.maximum(count,1)
    groups = {model:best*rows.model.eq(model).to_numpy() for model in MODELS}
    groups.update({'West best':(rows.index==rows.RMSE.idxmin()).astype(float),
                   'Equal sets':accepted,'Equal models':per_model,'All 16':best})
    return {key:v/v.sum() for key,v in groups.items()}


def _quantiles(values,w,p):
    order = np.argsort(values)
    cdf = np.cumsum(w[order])
    return values[order[np.searchsorted(cdf,p*cdf[-1])]]


def freeze(data,level=90):
    """Exact empirical mixture with one centred residual per western sample and candidate."""
    if not 0<level<100:
        raise ValueError('Choose a central level between 0 and 100.')
    tail = (1-level/100)/2
    probs = np.array([tail,.5,1-tail])
    east = data.points.loc[~data.west].reset_index(drop=True)
    records = []
    for name,w in weights(data).items():
        use = w>0
        residuals = data.noise[use]
        full_w = np.repeat(w[use]/residuals.shape[1],residuals.shape[1])
        for j,point in east.iterrows():
            values = data.pred[use,j]
            low,median,high = _quantiles(values,w[use],probs)
            predictive = (values[:,None]+residuals).ravel()
            a,b,c = _quantiles(predictive,full_w,probs)
            records.append(dict(forecast=name,ID=point.ID,row=point.row,col=point.col,
                                prediction=w[use]@values,solution_low=low,solution_median=median,
                                solution_high=high,low=a,median=b,high=c,
                                gain_pct=100*full_w[predictive<0].sum()))
    return SimpleNamespace(data=data,level=level,forecast=pd.DataFrame(records))


def evaluate(frozen):
    d = frozen.data
    source = observed_erosion.load_site(d.folder).tables[d.settings['tracer']]
    east = d.points.loc[~d.west,KEY+['X','Y']].merge(
        source[KEY+['X','Y','Z']],on=KEY,how='left',validate='one_to_one',suffixes=('','_ref'))
    if (not np.allclose(east[['X','Y']],east[['X_ref','Y_ref']],rtol=0,atol=1e-5)
            or not np.isfinite(east.Z).all()):
        raise ValueError('Eastern coordinates or targets have changed.')
    east['target'] = d.settings['Z_multiplier']*east.Z
    detail = frozen.forecast.merge(east[KEY+['Z','target']],on=KEY,validate='many_to_one')
    detail['error'] = detail.prediction-detail.target
    detail['covered'] = detail.target.between(detail.low,detail.high)
    detail['width'] = detail.high-detail.low
    miss = (detail.low-detail.target).clip(lower=0)+(detail.target-detail.high).clip(lower=0)
    detail['interval_score'] = detail.width+2*miss/(1-frozen.level/100)
    table = detail.groupby('forecast',sort=False).agg(
        east_RMSE=('error',lambda e: np.sqrt(np.mean(e**2))),
        MAE=('error',lambda e:e.abs().mean()),bias=('error','mean'),
        covered=('covered','sum'),coverage_pct=('covered',lambda v:100*v.mean()),
        width=('width','mean'),interval_score=('interval_score','mean'))
    candidates = d.rows.copy()
    error = d.pred-east.target.to_numpy()
    candidates['east_RMSE'] = np.sqrt(np.mean(error**2,axis=1))
    candidates['east_bias'] = error.mean(axis=1)
    for name,w in weights(d).items():
        candidates['weight_'+name] = w
        table.loc[name,'west_RMSE'] = np.sqrt(np.mean((w @ d.west_error)**2))
    table['east_minus_west'] = table.east_RMSE-table.west_RMSE
    return SimpleNamespace(frozen=frozen,table=table,detail=detail,candidates=candidates)


def inspect(frozen,result=None):
    data = frozen.data
    frame = result.detail if result is not None else frozen.forecast
    labels = frame.loc[frame.forecast=='Equal sets','ID'].tolist()
    point = w.Dropdown(description='East ID',options=[(str(v),i) for i,v in enumerate(labels)])
    method = w.Dropdown(description='Forecast',options=GROUPS+MODELS,value='Equal sets')
    def draw(index,name):
        selected = frame.loc[frame.forecast==name].reset_index(drop=True)
        row = selected.iloc[index]
        fig,(ax,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
        ax.imshow(np.where(data.mask,1.,np.nan),cmap='Greys',vmin=0,vmax=6)
        west = data.points.loc[data.west]
        ax.scatter(west.col,west.row,s=20,color='#137570',label='West')
        ax.scatter(selected.col,selected.row,s=32,color='#be621b',label='East')
        ax.scatter(row.col,row.row,s=145,facecolors='none',edgecolors='#762781',lw=2)
        ax.set_axis_off()
        ax.legend(fontsize=8)
        ax.set_title(f"{data.settings['tracer']} · {row.ID}")
        y = np.arange(len(selected))
        b.axhspan(index-.4,index+.4,color='#efe6fa')
        b.axvline(0,color='grey',ls='--',lw=.8)
        b.hlines(y,selected.low,selected.high,color='#93cbce',lw=8,label='With residuals')
        b.hlines(y,selected.solution_low,selected.solution_high,color='#106560',lw=3,label='Solutions')
        b.scatter(selected.prediction,y,color='#152d48',s=24,zorder=4,label='Mean')
        if result is not None:
            b.scatter(selected.target,y,color='#b54319',marker='x',s=55,zorder=5,label='FRN')
        b.set(yticks=y,yticklabels=selected.ID,xlabel='Signed net loss (t/ha/yr)',
              title=f'{name} · central {frozen.level:g}%')
        b.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=4)
        plt.show()
        plt.close(fig)
        print(f"ID {row.ID} | Predicted net gain frequency {row.gain_pct:.1f}% | "
              f"Predictive limits {row.low:.2f} to {row.high:.2f} t/ha/yr")
        if result is not None:
            print(f'Assumed FRN {row.target:.2f} | Error {row.error:+.2f} | Covered {bool(row.covered)}')
    panel = w.interactive_output(draw,dict(index=point,name=method))
    display(w.VBox([w.HBox([point,method]),panel]))
    return point,method


def transfer(result):
    pool = result.candidates.loc[result.candidates.accepted]
    fig,(ax,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for law,marker,color in [('Linear','o','#167a78'),('Quadratic','x','#bd5b22')]:
        rows = pool[pool.model.str.endswith('_'+law)]
        if len(rows):
            ax.scatter(rows.RMSE,rows.east_RMSE,marker=marker,color=color,label=law,alpha=.8)
    ax.set(xlabel='West RMSE (t/ha/yr)',ylabel='East RMSE (t/ha/yr)',title='Accepted parameter sets')
    ax.legend()
    metrics = result.table.loc[GROUPS]
    for name,row in metrics.iterrows():
        b.scatter(row.width,row.coverage_pct,s=65,label=name)
    b.set(xlabel='Mean predictive width (t/ha/yr)',ylabel='Eastern coverage (%)',
          ylim=(-5,105),title='Coverage and width')
    b.legend(fontsize=8,loc='best')
    plt.show()
    plt.close(fig)
    display(pool.groupby('model').agg(sets=('C','size'),west_min=('RMSE','min'),
            west_max=('RMSE','max'),east_min=('east_RMSE','min'),east_max=('east_RMSE','max')).round(3))


def save(destination,result):
    f = result.frozen
    destination.mkdir(parents=True,exist_ok=False)
    result.table.to_csv(destination/'metrics.csv')
    result.detail.to_csv(destination/'predictions.csv',index=False)
    result.candidates.to_csv(destination/'solutions.csv')
    east = f.data.points.loc[~f.data.west,KEY].reset_index(drop=True)
    by_set = pd.DataFrame(f.data.pred.T,columns=f.data.rows.index)
    east.join(by_set).to_csv(destination/'candidate_predictions.csv',index=False)
    pd.DataFrame([dict(f.data.settings,level_pct=f.level,point_estimate='weighted mean',
                       quantile='inverse empirical CDF')]).to_csv(destination/'settings.csv',index=False)
