"""Phase 8. Hybrid nozzle architecture study."""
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

def fit(name, seed):
    weight = CONFIG[name][3]
    torch.manual_seed(seed)
    model = build(name)
    points = torch.from_numpy(training_inputs(DENSE))
    t = points[:,:1].clone().requires_grad_()
    r = points[:,1:]
    t_obs, r_obs, target = labels(2)
    adam = torch.optim.Adam(model.parameters(),lr=0.003)
    refine = torch.optim.LBFGS(model.parameters(), max_iter=500, history_size=40,
                              tolerance_change=1e-15, tolerance_grad=1e-10,
                              line_search_fn='strong_wolfe')
    def closure():
        model.zero_grad(set_to_none=True)
        t.grad = None
        data_loss = (model(t_obs,r_obs)-target).square().mean()
        loss = weight * physics_loss(model,t,r) + data_loss
        loss.backward()
        return loss
    start = time.process_time()
    for _ in range(1200):
        closure()
        adam.step()
    refine.step(closure)
    seconds = time.process_time()-start
    torch.save(model.state_dict(),ROOT/f'{name}_{seed}.pt')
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

from concurrent.futures import ProcessPoolExecutor
from torch import nn

CONFIG = {'baseline': (2,24,'Tanh',1)}
for depth in (1,4,6):
    CONFIG[f'depth{depth}'] = (depth,24,'Tanh',1)
for width in (8,16,32,64):
    CONFIG[f'width{width}'] = (2,width,'Tanh',1)
for activation in ('Sigmoid','SiLU','Softplus','Sine'):
    CONFIG[activation] = (2,24,activation,1)
for weight in (0.01,0.1,10,100):
    CONFIG[f'physics{weight}'] = (2,24,'Tanh',weight)

class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)

class Variant(NozzlePINN):
    def __init__(self, depth, width, activation):
        nn.Module.__init__(self)
        layers = []
        activation_class = Sine if activation=='Sine' else getattr(nn,activation)
        for i in range(depth):
            layers.extend([nn.Linear(2 if i==0 else width,width), activation_class()])
        self.net = nn.Sequential(*layers,nn.Linear(width,1))

def build(name):
    return Variant(*CONFIG[name][:3]).double()

def run(job):
    torch.set_num_threads(1)
    name,seed = job
    model,seconds = fit(name,seed)
    size = sum(p.numel() for p in model.parameters())
    return [[name,seed,size,seconds,*row] for row in evaluate(model)]

if __name__=='__main__':
    torch.set_num_threads(1)
    jobs = [(name,seed) for name in CONFIG for seed in SEEDS]
    assert not np.isclose(DENSE[:,None],TEST).any()
    with ProcessPoolExecutor(max_workers=4) as pool, open(ROOT/'validation.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','seed','parameters','cpu_s','r','L2','drift','pred','truth'])
        for rows in pool.map(run,jobs):
            writer.writerows(rows)
            f.flush()
            print(rows[0][:4],flush=True)
