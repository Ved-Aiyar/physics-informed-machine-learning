"""Select by mean interpolation error, then check only baseline and winner on fresh cases."""
import csv
import numpy as np
import torch
from study import ROOT, CONFIG, SEEDS, DENSE, TEST, build
from nozzle_reference import solve_profile, flux

FRESH = [0.51,0.57,0.63,0.69,0.73,0.79,0.43,0.47,0.83,0.87]

def summarize():
    rows = np.genfromtxt(ROOT/'validation.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    scores = {}
    with open(ROOT/'summary.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','depth','width','activation','physics_weight','parameters','cpu_s','inside','inside_sd','outside','outside_sd','inside_drift','outside_drift'])
        for name,settings in CONFIG.items():
            subset=rows[rows['name']==name]
            assert len(subset)==12 and np.allclose(subset['r'].reshape(3,4),TEST)
            inside=subset['L2'].reshape(3,4)[:,:3].mean(axis=1)
            outside=subset['L2'].reshape(3,4)[:,3]
            drift=subset['drift'].reshape(3,4)
            scores[name]=inside.mean()
            writer.writerow([name,*settings,subset['parameters'][0],subset['cpu_s'].mean(),
                             inside.mean(),inside.std(ddof=1),outside.mean(),outside.std(ddof=1),
                             drift[:,:3].mean(),drift[:,3].mean()])
    return min(scores,key=scores.get)

def confirm(winner):
    assert not np.isclose(np.array(FRESH)[:,None],np.r_[DENSE,TEST]).any()
    x=np.linspace(-1,1,401)
    t=torch.from_numpy(1-x[:,None]**2)
    with open(ROOT/'confirmation.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','seed','r','group','L2','drift','pred','truth'])
        for name in dict.fromkeys(['baseline',winner]):
            for seed in SEEDS:
                model=build(name)
                model.load_state_dict(torch.load(ROOT/f'{name}_{seed}.pt',weights_only=True))
                model.eval()
                for r in FRESH:
                    areas,truth,_=solve_profile(x,r)
                    with torch.no_grad():
                        pred=model(t,torch.full_like(t,r)).numpy().ravel()
                    assert np.all((pred>0)&(pred<1)) and pred[0]==0.2
                    err=100*np.linalg.norm(pred-truth)/np.linalg.norm(truth)
                    drift=100*max(abs(areas*flux(pred)/flux(0.2)-1))
                    group='low' if r<0.5 else 'high' if r>0.8 else 'inside'
                    writer.writerow([name,seed,r,group,err,drift,pred[200],truth[200]])

if __name__=='__main__':
    torch.set_num_threads(1)
    winner=summarize()
    print('Selected:',winner)
    confirm(winner)
