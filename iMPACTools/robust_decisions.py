"""Paired scenarios, decision dashboard and evidence export for Explore 10."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display
from . import seasonal_sensitivity as lab

PLANS = lab.PLANS
RULES = ['Mean loss','Worst loss','Max regret','Target met (%)']
COLORS = ['#657885','#0a7d69','#c36028','#614889']


def choose(root):
    options = [('Montefrío · rebuild Explore 9 (1,000 draws)',None)]
    for kind in ['Seasonal','Mitigation']:
        for p in sorted((root/'iMPACT-Explore'/'results').glob('Montefrio_'+kind+'_*'),reverse=True):
            if p.is_dir():
                options.append((p.name,p))
    menu = w.Dropdown(options=options,description='Source',layout=w.Layout(width='95%'))
    display(menu)
    return menu


def rebuild(data):
    # Reuse the Explore 9 design, seasonal loss shares and shared random inputs.
    widths = np.array([.25]*4+[.15])
    X = np.random.default_rng(42).uniform(np.r_[1-widths,.4,.4],np.r_[1+widths,1.,1.],(1000,7))
    m = data.months
    R = m.R_trial.to_numpy()*X[:,lab.SEASON]
    original = m.C.to_numpy()
    cover = original+X[:,5:6]*(m.C_cover.to_numpy()-original)
    strips = 1-X[:,6:7]*(1-data.strip_ratio)
    scale = data.total*X[:,4:5]/(m.R_trial @ m.C)
    losses = {}
    for plan,share in data.summary['share'].items():
        ratio = cover if plan in ('Cover','Both') else original
        if plan in ('Strips','Both'):
            ratio = ratio*strips
        losses[plan] = (scale*R*((1-share)*original+share*ratio)).sum(axis=1)
    return pd.DataFrame(X,columns=lab.FACTORS),pd.DataFrame(losses)


def load(root,folder):
    data, seed = None, 42
    folder_name = folder.name if folder else 'Explore 9 default'
    if folder is not None and folder.name.startswith('Montefrio_Seasonal_'):
        meta = pd.read_csv(folder/'settings.csv')
        if len(meta)!=1:
            raise ValueError('Select one Explore 9 run.')
        source = str(meta.source.iloc[0])
        seed = int(meta.seed.iloc[0])
        plans = pd.read_csv(folder/'plans.csv',index_col='Plan').loc[PLANS]
        inputs = pd.read_csv(folder/'inputs.csv',index_col='draw').loc[:,lab.FACTORS]
        raw = pd.read_csv(folder/'losses.csv',index_col=['plan','draw'])
        if (not raw.index.is_unique or len(raw)!=4*len(inputs) or not inputs.index.is_unique
                or len(inputs)!=meta.draws.iloc[0] or len(inputs)==0
                or not np.allclose(raw[lab.PERIODS[:4]].sum(axis=1),raw.Annual)):
            raise ValueError('Check the paired draws and seasonal sums in Explore 9.')
        losses = raw.Annual.unstack('plan').reindex(index=inputs.index,columns=PLANS)
    else:
        data = lab.load(root,folder)
        plans,source = data.summary,data.source
        inputs,losses = rebuild(data)
    if not (np.isfinite(losses.values).all() and np.isfinite(inputs.values).all()
            and (losses.values>=0).all() and (losses.Untreated>0).all()
            and (losses.sub(losses.Untreated,axis=0)<=1e-7).all().all()
            and np.isfinite(plans.ha).all() and (plans.ha>=0).all()):
        raise ValueError('Check draw IDs, annual losses and selected areas.')
    cover,strip,budget = 200.,400.,1200.
    note = 'Explore 8 classroom prices'
    if source.startswith('Montefrio_Mitigation_'):
        saved = root/'iMPACT-Explore'/'results'
        cost_folder = next((p for p in saved.glob('Montefrio_Mitigation_*') if p.name==source),None)
        if cost_folder is None and folder_name.startswith('Montefrio_Seasonal_') and all(
                field in meta for field in ('cover_cost', 'strip_cost', 'budget')):
            row = meta.iloc[0]
            cover,strip,budget = float(row.cover_cost),float(row.strip_cost),float(row.budget)
            if not np.isfinite([cover,strip,budget]).all() or min(cover,strip,budget)<0:
                raise ValueError('Check the archived Explore 8 costs.')
            note = 'Explore 8 prices saved with the seasonal experiment.'
        elif cost_folder is None:
            note = 'Original cost folder missing. Illustrative €200/€400 rates and €1,200 ceiling applied.'
        else:
            row = pd.read_csv(cost_folder/'summary.csv').iloc[0]
            table = pd.read_csv(cost_folder/'strategies.csv',index_col='strategy').loc[PLANS[1:]]
            cover,strip,budget = float(row.cover_cost),float(row.strip_cost),float(row.budget)
            if not (np.allclose(table.treated_ha,plans.ha.iloc[1:])
                    and np.allclose(table.remaining,plans.nominal_t_yr.iloc[1:],rtol=1e-5)
                    and np.allclose(table.spent,table.treated_ha*np.array([cover,strip,cover+strip]))
                    and np.isfinite([cover,strip,budget]).all() and min(cover,strip,budget)>=0):
                raise ValueError('The Explore 8 costs and Explore 9 plans do not match.')
            note = 'Verified against '+source
    inputs.index.name = losses.index.name = 'draw'
    return SimpleNamespace(inputs=inputs,losses=losses,plans=plans,source=folder_name,origin=source,
                           spatial=data, seed=seed, folder=folder,
                           note=note,cover=cover,strip=strip,budget=budget)


def figure(report,target):
    fig,axes = plt.subplots(1,3,figsize=(11.8,3.55),sharey=True,layout='constrained')
    for ax,key,title in zip(axes,['Mean loss','Target met (%)','Max regret'],
                            ['Mean loss · t/yr ↓',f'At least {target:g}% saved · % of draws ↑','Maximum regret · t/yr ↓']):
        vals = report[key]
        bars = ax.barh(report.index,vals,color=[COLORS[PLANS.index(n)] for n in report.index],height=.62)
        ax.bar_label(bars,fmt='%.1f',padding=3)
        ax.set(title=title,xlim=(0,max(1,vals.max())*1.35),xticks=[])
        ax.spines[['right','top','bottom']].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('Montefrío   |   Which plan would you choose before seeing the weather?',
                 fontweight='bold',color='#203e55')
    return fig


def leaders(report,rule):
    values = report[rule]
    optimum = values.max() if rule=='Target met (%)' else values.min()
    return values.index[np.isclose(values,optimum,rtol=1e-10,atol=1e-8)].tolist()


def studio(data,assess):
    opts = dict(budget=w.IntSlider(description='Budget €',min=0,max=max(3000,int(data.budget*2)),
                                  value=int(data.budget),step=50,continuous_update=False),
                target=w.IntSlider(description='Save (%)',min=0,max=60,value=20,step=5,continuous_update=False),
                premium=w.IntSlider(description='Strips ±%',min=-50,max=100,value=0,step=5,continuous_update=False),
                severe=w.Checkbox(description='Highest untreated losses only'),
                rule=w.Dropdown(description='Rule',options=RULES,value='Max regret'))
    def update(rule,**settings):
        report,losses,_,_ = assess(**settings)
        fig = figure(report,settings['target'])
        plt.show()
        plt.close(fig)
        print(f'{len(losses)} draws · {rule} · '+', '.join(leaders(report,rule)))
        display(report.round(2))
    out = w.interactive_output(update,opts)
    items = list(opts.values())
    display(w.VBox([w.HBox(items[:2]),w.HBox(items[2:4]),items[4],out]))
    return opts


def export(root,data,settings,report,losses,regret,cost,stress,monitoring,process=None):
    statement = w.Textarea(description='Advice',placeholder='Give your recommendation and one monitoring priority.',
                           layout=w.Layout(width='95%',height='95px'))
    button = w.Button(description='Save decision',icon='save')
    out = w.Output()
    @out.capture(clear_output=True)
    def save(_):
        path = root/'iMPACT-Explore'/'results'/pd.Timestamp.now().strftime('Montefrio_Decision_%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True)
        record = dict(source=data.source,origin=data.origin,prices=data.note,cover_price=data.cover,
                      strip_price=data.strip,draws=len(losses),leaders=' / '.join(leaders(report,settings['rule'])),**settings)
        pd.DataFrame([record]).to_csv(path/'decision.csv',index=False)
        data.plans.assign(annual_eur=cost,affordable=cost<=settings['budget']+1e-8).to_csv(path/'plans.csv')
        report.to_csv(path/'comparison.csv')
        losses.to_csv(path/'losses.csv')
        regret.to_csv(path/'regret.csv')
        data.inputs.loc[losses.index].to_csv(path/'inputs.csv')
        stress.to_csv(path/'stress.csv',index=False)
        monitoring.to_csv(path/'monitoring.csv',index=False)
        if process is not None:
            from . import robust_processes
            robust_processes.save(path, process)
        (path/'advice.txt').write_text(statement.value,encoding='utf8')
        print('Saved in',path)
    button.on_click(save)
    display(statement,button,out)
    return button
