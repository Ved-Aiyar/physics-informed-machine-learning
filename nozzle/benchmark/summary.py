from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import csv

root = Path(__file__).resolve().parent
data = np.genfromtxt(root/'results.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
colors={'ANN':'#285589','Hybrid':'#b04919','PINN':'#00796c'}
rows=[]
for kind in ['PINN','ANN','Hybrid']:
    budgets=[0] if kind=='PINN' else [32,160,800]
    values=[]
    for n in budgets:
        sub=data[(data['model']==kind)&(data['labels']==n)]
        assert len(sub)==12
        stats=[]
        for seed in [42,7,17]:
            run=sub[sub['seed']==seed]
            assert np.allclose(run['r'],[.55,.65,.75,.45])
            stats.append([run['L2_percent'][:3].mean(),run['L2_percent'][3],
                          run['max_flux_drift_percent'][:3].mean(),run['max_flux_drift_percent'][3],
                          run['training_seconds'][0]])
        stats=np.array(stats)
        values.append(stats)
        row=[kind,n,*stats.mean(axis=0),*stats[:,:2].std(axis=0,ddof=1)]
        print(kind,n,np.round(row[2:],6))
        rows.append(row)
    for i,ax in enumerate(axes):
        v=np.array(values)[:,:,i]
        if kind=='PINN':
            ax.axhline(v.mean(),ls='--',color=colors[kind],label='PINN (0 labels)')
        else:
            ax.plot(range(3),v.mean(axis=1),marker='o',color=colors[kind],lw=2,label=kind)
            for x,points in enumerate(v):
                ax.scatter(x+np.array([-.05,0,.05]),points,s=17,color=colors[kind],alpha=.45)
for ax,title in zip(axes,['Inside the range  •  3 geometries','Outside the range  •  r = 0.45']):
    ax.set_yscale('log')
    ax.set_xticks(range(3),['32','160','800'])
    ax.set_xlim(-.25,2.25)
    ax.set_xlabel('Labelled Mach values')
    ax.set_title(title,loc='left',weight='bold',size=12)
    ax.grid(axis='y',alpha=.2,which='both')
    ax.spines[['right','top']].set_visible(False)
    ax.set_ylabel('Relative Mach error (%) · log scale')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.supxlabel('Lines show three-run means. Small dots show individual ANN and hybrid runs. Lower is better.',fontsize=10)
fig.savefig(root/'comparison.png',dpi=165)
with open(root/'summary.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','labels','inside_L2_pct','outside_L2_pct','inside_flux_pct','outside_flux_pct','mean_seconds','inside_L2_sd','outside_L2_sd'])
    writer.writerows(rows)
