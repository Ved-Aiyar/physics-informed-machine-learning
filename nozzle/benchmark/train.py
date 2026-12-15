"""Physics-only training. Run python train.py, then python evaluate.py."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from nozzle_geometry import DENSE, TEST, area, training_inputs

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 7, 17)
INLET = 0.2

class NozzlePINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 24), nn.Tanh(),
                                 nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, t, r):
        features = torch.cat((2*t-1, (r-0.65)/0.15), dim=1)
        return INLET + t*self.net(features)

def physics_loss(model, t, r):
    mach = model(t, r)
    # Each row is independent, so the gradient of the sum gives each row's slope.
    slope = torch.autograd.grad(mach.sum(), t, create_graph=True)[0]
    residual = area(t, r)*(1-mach**2)*slope - (1-r)*mach*(1+0.2*mach**2)
    return residual.square().mean()

def train(seed):
    torch.manual_seed(seed)
    model = NozzlePINN().double()
    points = torch.from_numpy(training_inputs(DENSE))
    assert not np.isclose(DENSE[:, None], TEST).any()
    t = points[:, :1].clone().requires_grad_()
    r = points[:, 1:]
    history = []
    def closure():
        model.zero_grad(set_to_none=True)
        t.grad = None
        loss = physics_loss(model, t, r)
        loss.backward()
        history.append(loss.item())
        return loss

    adam = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(1200):
        closure()
        adam.step()
    # L-BFGS may evaluate several trial steps per iteration.
    refine = torch.optim.LBFGS(model.parameters(), max_iter=500, history_size=40,
                              tolerance_change=1e-15, tolerance_grad=1e-10,
                              line_search_fn='strong_wolfe')
    refine.step(closure)
    final = physics_loss(model, t, r).item()
    history.append(final)
    np.savetxt(ROOT/f'loss_{seed}.csv',history,header='physics_mse',comments='')
    torch.save(model.state_dict(),ROOT/f'model_{seed}.pt')
    print(seed, 'initial and final MSE:', history[0], final, flush=True)

if __name__ == '__main__':
    torch.set_num_threads(1)
    print(torch.__version__, flush=True)
    for seed in SEEDS:
        train(seed)
