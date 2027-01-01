"""Optional western calibration choices for the Explore 2 gross-loss baseline."""
from types import SimpleNamespace
import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .catchment_maps import load_rusle_maps, read_aligned_maps


def calibration_choices(root, site):
    choices = []
    for kind, files in [('ProcessCalibration', ['points.csv','candidates.csv','fits.csv']),
                        ('Calibration', ['points.csv'])]:
        for path in sorted((root/'iMPACT-Test'/'results').glob(site+'_'+kind+'_*'),reverse=True):
            if all((path/name).is_file() for name in ['settings.csv',*files]):
                choices.append(('Test 9 · '+path.name, path))
    choices.append(('Calibrated C · reproduce Test 9 practice (simulated targets)', 'Practice'))
    for name in ('Pu','Cs'):
        if (root/'Case_studies'/site/'soil_loss'/f'SL_{name}.xlsx').exists():
            choices.append((f'Best western fit · rebuild Test 9 with {name} (positive Z = loss)',name))
    return choices


def selector(root, source):
    menu = w.Dropdown(description='Model', layout=w.Layout(width='95%'))
    def update(change=None):
        folder = source.value
        choices = [('Reference · keep the selected source unchanged', None)]
        if folder.parent.name == 'Case_studies':
            choices.extend(calibration_choices(root,folder.name))
        menu.options = choices
        menu.index = 0
        menu.disabled = len(choices)==1
    source.observe(update,names='value')
    update()
    display(menu)
    return menu


def _process(root,site,maps,choice):
    from . import process_validation
    if isinstance(choice,str):
        spec = (None,choice,1)
    else:
        meta = pd.read_csv(choice/'settings.csv').iloc[0]
        spec = (choice,meta.tracer,int(meta.Z_multiplier))
    from contextlib import redirect_stdout
    from io import StringIO
    print('Checking western calibration and the original factor maps…',flush=True)
    with redirect_stdout(StringIO()):
        replay = process_validation.load(root,site,maps,spec)
    best = replay.rows.loc[replay.rows.RMSE.idxmin()]
    return western_source(root,site,maps,replay,best)


def water_factors(root,site,maps,ensemble,water):
    """Recover the two spatial factors for a frozen Start 10 water formulation."""
    from . import multimodel, structural
    info = ensemble.meta
    terms = ensemble.table.loc[water]
    mask = ensemble.mask
    results = root/'iMPACT-Start'/'results'
    # Recover the physical K and LS separately. A net-loss map cannot replace either.
    soil = info['soil'].split(' · ')[0]
    sample_file = None
    if not soil.startswith('Start 7 defaults'):
        folder = results/soil
        if folder.parent != results or not (folder/'calculation.csv').is_file():
            raise ValueError('Restore the original Start 7 calculation for this ensemble.')
        sample_file = next(folder.glob('*.xlsx'),None)
        if sample_file is None:
            raise ValueError('Restore the Start 7 sample workbook.')
    soils,_ = multimodel._soil(root/'Case_studies'/site,sample_file,maps.grid,mask)
    K = dict(zip(['Nomograph','EPIC'],soils))[terms['K equation']]
    terrain = info['terrain']
    if terrain == 'Start 8 defaults · Dinf':
        slopes = structural.paired_ls(root,SimpleNamespace(site=site,maps=maps),None)
        LS = dict(zip(['Piecewise','Quadratic'],slopes))[terms['S equation']]
    else:
        folder = results/terrain
        name = 'LS_factor.tif' if terms['S equation']=='Piecewise' else 'LS_quadratic.tif'
        if folder.parent != results or not (folder/name).is_file():
            raise ValueError('Restore the original Start 8 terrain export.')
        layers,_ = read_aligned_maps(root/'Case_studies'/site,dict(dem='topo/dem_catchment.tif',
                                                                  LS=(folder/name).resolve()))
        LS = layers['LS']
    K,LS = (np.where(mask,x,np.nan) for x in (K,LS))
    expected = ensemble.rates[ensemble.table.index.get_loc(water)]
    if not np.allclose((terms.R*K*LS*info['C']*info['P'])[mask],expected,rtol=1e-5,atol=1e-8):
        raise ValueError('The original K and LS no longer reproduce this formulation.')
    return K,LS


def western_source(root,site,maps,replay,best):
    tracer,sign = replay.settings['tracer'],replay.settings['Z_multiplier']
    water,law = best.model.split('_')
    ensemble = replay.ensemble
    info = ensemble.meta
    terms = ensemble.table.loc[water]
    terrain = info['terrain']
    K,LS = water_factors(root,site,maps,ensemble,water)
    metadata = dict(model=best.model,calibration=replay.settings['source'],tracer=tracer,
                    accepted_sets=replay.settings['accepted'],allowance_pct=replay.settings['allowance_pct'],
                    Z_multiplier=sign,objective='Western net redistribution RMSE',
                    west_RMSE=best.RMSE,TC0=best.TC0,k=best.k,tillage_law=law,
                    R_source=info['record'],R_years=info['years'],K_source=info['soil'],
                    LS_source=terrain,CP_source='Test 9 fitted C and Start 10 P',
                    R_equation=terms['R equation'],K_equation=terms['K equation'],
                    S_equation=terms['S equation'],scenario=info['scenario'],ensemble=info['ensemble'])
    print(f"Western fit · {best.model} | {tracer} | assumed positive Z = "
          f"{'loss' if sign==1 else 'gain'} | net RMSE {best.RMSE:.2f} t/ha/yr")
    print(f"{info['scenario']} | Gross source only. TC₀ and k belong to the net fit.")
    print(f"One of {metadata['accepted_sets']} sets within {metadata['allowance_pct']:g}% of the western minimum.")
    if best.k == 0:
        print('At k = 0 both tillage laws give identical predictions.')
    return terms.R,K,LS,best.C,info['P'],metadata


def apply(root,base,choice):
    if choice is None:
        return base
    from . import calibration,validation
    if base.site not in ('Montefrio','SantaCruz') or (root/base.source).parent != root/'Case_studies':
        raise ValueError('Start from a supplied orchard before applying a calibration.')
    maps = load_rusle_maps(root/'Case_studies'/base.site)
    if choice in ('Pu','Cs') or '_ProcessCalibration_' in getattr(choice,'name',''):
        R,K,LS,C,P,meta = _process(root,base.site,maps,choice)
    else:
        def fit_c(points):
            x = points.potential.to_numpy()
            return np.clip(x @ points.target.to_numpy() / (x @ x),0,1)
        source = calibration.SYNTHETIC if choice=='Practice' else choice
        points,settings,factors = validation.load_run(root,base.site,maps,source,fit_c)
        R,K,LS,C,P = settings['R'],maps.K,maps.LS,factors['Automatic'],settings['P']
        west = points.loc[points.fit]
        score = np.sqrt(np.mean((west.potential*C-west.target)**2))
        meta = dict(model='RUSLE',calibration=settings['run'],targets=settings['source'],
                    west_RMSE=score,objective='Western gross RMSE',CP_source='Test 9 automatic C',
                    K_source='Supplied IDW',LS_source='Supplied LS',R_source='Test 9')
        print(f"Western fit · {settings['source']} | RMSE {score:.2f} t/ha/yr")
    valid = np.isfinite(K)&np.isfinite(LS)
    A = R*K*LS*C*P
    if (not 0<C<=1 or not 0<P<=1 or not np.isfinite(A[valid]).all()
            or np.any(A[valid]<0) or not np.nansum(A)>0):
        raise ValueError('This fit has no usable positive gross baseline. Select another model.')
    meta.update(quantity='Gross sheet and rill source',reference=base.source)
    return SimpleNamespace(site=base.site,source=meta['calibration'],origin='Test 9 · '+meta['model'],
                           metadata=meta,grid=base.grid,ha=base.ha,valid=valid,A=A,
                           R=R,K=K,LS=LS,C=C,P=P)


def challenge(base,run,controls,simulate):
    if base is run:
        print('Optional: select a supplied orchard and a calibrated model above to compare two baselines.')
        return
    def draw(**plan):
        scenario = simulate(**plan)
        common = base.valid & run.valid & np.isfinite(scenario)
        multiplier = (1+plan['r_change']/100)*(1-plan['cut']/100)
        x = base.A[common].sum()*base.ha
        y = run.A[common].sum()*run.ha
        future = scenario[common].sum()*run.ha
        if min(x,y)<=0:
            print('Choose a larger common area to compare positive totals.')
            return
        assert np.isclose(future,y*multiplier)
        table = pd.DataFrame({'Baseline':[x,y],'Scenario':[x*multiplier,future]},
                             index=['Reference','Calibrated'])
        table['Change (t/yr)'] = table.Scenario-table.Baseline
        table['Change (%)'] = table['Change (t/yr)']/table.Baseline*100
        fig,ax = plt.subplots(figsize=(7,2.7),layout='constrained')
        table[['Baseline','Scenario']].plot.barh(ax=ax,color=['#366680','#d17a39'])
        ax.set(xlabel='Gross loss (t/yr)',title=f'Same {common.sum()*run.ha:.3f} ha in all four calculations')
        ax.legend(loc='upper left',bbox_to_anchor=(1,1))
        plt.show()
        plt.close(fig)
        display(table.round(2))
        print(f'Mixed comparison {future/x-1:+.1%} | Within-model change {future/y-1:+.1%}')
    display(w.VBox([w.HBox([controls['r_change'],controls['cut']]),
                    w.HBox([controls['missing'],controls['pattern']]),w.interactive_output(draw,controls)]))
