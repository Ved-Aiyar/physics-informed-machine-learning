"""Phase 3. Generate the two PINN input grids and illustrate the coordinate map."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SPARSE = np.array([0.50, 0.60, 0.70, 0.80])
DENSE = np.linspace(0.50, 0.80, 16)
TEST = np.array([0.55, 0.65, 0.75, 0.45])

def area(t, r):
    return 1 - (1-r)*t

def training_inputs(ratios):
    # Every geometry gets the same 81 physics checks, including both endpoints.
    t_grid = np.linspace(0, 1, 81)
    t = np.tile(t_grid, len(ratios))
    r = np.repeat(ratios, len(t_grid))
    return np.column_stack((t, r))

def plot_geometry():
    x = np.linspace(-1, 1, 401)
    t = 1 - x**2
    fig, (wall, curves) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    navy, teal, orange = '#173653', '#007f78', '#b74916'
    # Circular cross-section assumed only for the wall sketch.
    radius = np.sqrt(area(t, 0.5))
    wall.fill_between(x, -radius, radius, color='#e1f3f2')
    for sign in [-1, 1]:
        wall.plot(x, sign*radius, color=navy, lw=2.5)
    for position in [-0.5, 0.5]:
        y = np.sqrt(area(1-position**2, 0.5))
        wall.plot([position]*2, [-y,y], '--', color=orange)
        wall.text(position, 0, 't = 0.75', ha='center', va='center', color=orange,
                  bbox=dict(color='#e1f3f2', pad=3))
    wall.text(0,0,'Throat\nt = 1',ha='center',va='center',color=navy)
    for pos, name in [(-0.88,'Inlet'),(0.88,'Exit')]:
        wall.text(pos,0,name+'\nt = 0',ha='center',va='center',color=navy)
    wall.set_title('One nozzle, two positions with the same input  •  r = 0.50',loc='left',color=navy,weight='bold')
    wall.set_ylim(-1.15,1.15)
    wall.axis('off')
    for r, color in zip(SPARSE, [navy,teal,orange,'#8051a5']):
        curves.plot(x, area(t,r), lw=2.4, color=color, label=f'r = {r:.2f}')
        curves.scatter(0,r,color=color,zorder=3)
    curves.set_title('How the throat ratio changes the area',loc='left',color=navy,weight='bold')
    curves.set(xlim=(-1,1),ylim=(0.45,1.03),ylabel='Local area / inlet area',xlabel='Normalized axial position x')
    curves.set_xticks(np.arange(-1,1.01,0.25))
    curves.grid(alpha=.2)
    curves.spines[['right','top']].set_visible(False)
    curves.legend(ncol=4,loc='upper center',frameon=False,fontsize=9)
    fig.tight_layout(pad=1.6)
    fig.savefig(OUT/'nozzle_geometry.png',dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    for name, ratios in [('sparse', SPARSE), ('dense', DENSE)]:
        inputs = training_inputs(ratios)
        t, r = inputs.T
        assert not np.isclose(r[:,None], TEST).any()
        assert np.allclose(area(t[t==0],r[t==0]),1)
        assert np.allclose(area(t[t==1],r[t==1]),ratios)
        assert len(np.unique(inputs,axis=0)) == 81*len(ratios)
        np.savetxt(OUT/f'{name}_inputs.csv',inputs,delimiter=',',header='t,r',comments='',fmt='%.6f')
        print(name, inputs.shape)
    plot_geometry()
