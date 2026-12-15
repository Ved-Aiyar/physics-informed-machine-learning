from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def read(name):
    return np.genfromtxt(root/name,delimiter=',',names=True,dtype=None,encoding='utf8')
data=read('summary.csv')
fresh=read('confirmation.csv')
for row in data:
    print(row['name'],*[round(row[k],5) for k in ['inside','outside','cpu_s']])
for name in np.unique(fresh['name']):
    for group in ['inside','low','high']:
        sub=fresh[(fresh['name']==name)&(fresh['group']==group)]
        print(name,group,sub['L2'].mean(),sub['drift'].mean(),sub['L2'].reshape(3,-1).mean(axis=1))
groups=[('Hidden layers',[1,0,2,3],'depth'),('Neurons per layer',[4,5,0,6,7],'width'),
        ('Activation function',[0,8,9,10,11],'activation'),('Physics loss weight',[12,13,0,14,15],'physics_weight')]
fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
for ax,(title,idx,key) in zip(axes.flat,groups):
    vals=data['inside'][idx]
    labels=[str(v) if key=='activation' else f'{v:g}' for v in data[key][idx]]
    colors=['#d27933' if i==0 else '#007568' if i==data['inside'].argmin() else '#315677' for i in idx]
    bars=ax.barh(labels,vals,color=colors,height=.58)
    ax.invert_yaxis()
    ax.set_xlim(0,max(vals)*1.32)
    ax.bar_label(bars,labels=[f'{v:.4f}%' for v in vals],padding=4,size=10)
    ax.set_title(title,loc='left',weight='bold',size=12)
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(length=0)
fig.suptitle('Mean interpolation error across three seeds and three nozzle ratios',weight='bold',size=14)
fig.supxlabel('Shorter bars indicate lower error. Orange marks the baseline. Each panel has its own scale.',size=10)
fig.savefig(root/'sensitivity.png',dpi=165)
