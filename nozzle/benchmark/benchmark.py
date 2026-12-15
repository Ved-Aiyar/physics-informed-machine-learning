"""Phase 6–7. Compare supervision at matched initializations and label locations."""
import csv
import time
import numpy as np
import torch
from train import ROOT, SEEDS, INLET, DENSE, TEST, NozzlePINN, physics_loss, training_inputs

def labels(count):
    # One half suffices because the two halves have identical network inputs.
    rows = np.loadtxt(ROOT/'reference_dense.csv', delimiter=',', skiprows=1)
    profiles = rows.reshape(len(DENSE),401,6)
    assert np.allclose(profiles[:,:,0],DENSE[:,None])
    assert np.allclose(profiles[0,:,1],np.linspace(-1,1,401))
    # Nested samples in (-1,0], including the throat, excluding the fixed inlet.
    data = profiles[:,200//count:201:200//count,:].reshape(-1,6)
    assert len(data)==count*len(DENSE)
    return tuple(torch.from_numpy(data[:,[i]]) for i in [2,0,4])

def fit(kind, count, seed):
    torch.manual_seed(seed)
    model = NozzlePINN().double()
    points = torch.from_numpy(training_inputs(DENSE))
    t = points[:,:1].clone().requires_grad_()
    r = points[:,1:]
    if count:
        t_obs, r_obs, target = labels(count)
    adam = torch.optim.Adam(model.parameters(),lr=0.003)
    refine = torch.optim.LBFGS(model.parameters(), max_iter=500, history_size=40,
                              tolerance_change=1e-15, tolerance_grad=1e-10,
                              line_search_fn='strong_wolfe')
    def closure():
        model.zero_grad(set_to_none=True)
        t.grad = None
        loss = torch.zeros((),dtype=torch.float64)
        if kind != 'ANN':
            loss = physics_loss(model,t,r)
        if count:
            loss = loss + (model(t_obs,r_obs)-target).square().mean()
        loss.backward()
        return loss
    start = time.perf_counter()
    for _ in range(1200):
        closure()
        adam.step()
    refine.step(closure)
    seconds = time.perf_counter()-start
    torch.save(model.state_dict(),ROOT/f'{kind}_{count}_{seed}.pt')
    return model, seconds

def evaluate(model):
    test = np.loadtxt(ROOT/'reference_test.csv',delimiter=',',skiprows=1)
    for ratio in TEST:
        r,x,t,a,truth,_ = test[np.isclose(test[:,0],ratio)].T.copy()
        assert len(t)==401
        with torch.no_grad():
            pred = model(torch.from_numpy(t[:,None]),torch.from_numpy(r[:,None])).numpy().ravel()
        assert np.all((pred>0)&(pred<1)) and pred[0]==INLET
        error = 100*np.linalg.norm(pred-truth)/np.linalg.norm(truth)
        flux = a*pred/(1+0.2*pred**2)**3
        drift = 100*np.max(np.abs(flux/flux[0]-1))
        yield ratio,error,drift,pred[200],truth[200]

if __name__=='__main__':
    torch.set_num_threads(1)
    assert not np.isclose(DENSE[:,None],TEST).any()
    cases = [('PINN',0)] + [(kind,n) for n in (2,10,50) for kind in ('ANN','Hybrid')]
    with open(ROOT/'results.csv','w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['model','labels','seed','training_seconds','r','L2_percent','max_flux_drift_percent','throat_M','reference_throat'])
        for kind,n in cases:
            for seed in SEEDS:
                model,seconds=fit(kind,n,seed)
                for case in evaluate(model):
                    writer.writerow([kind,n*len(DENSE),seed,seconds,*case])
                file.flush()
                print(kind,n,seed,round(seconds,2),flush=True)
