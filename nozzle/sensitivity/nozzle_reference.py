"""Phase 4. Save next to nozzle_geometry.py and run python nozzle_reference.py."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from nozzle_geometry import area, SPARSE, DENSE, TEST

OUT = Path(__file__).resolve().parent
INLET = 0.20

def flux(mach):
    """Dimensionless isentropic mass flux for gamma = 1.4."""
    return mach / (1 + 0.2 * mach**2)**3

def solve_profile(x, r, inlet=INLET):
    if not 0 < inlet < 1 or not 0 < r <= 1:
        raise ValueError("Require 0 < inlet Mach < 1 and 0 < throat area ratio <= 1.")
    target = flux(inlet)
    if r * flux(1.0) <= target:
        raise ValueError("No strictly subsonic solution for this throat and inlet Mach.")
    areas = area(1 - x**2, r)
    def solve_point(a):
        return brentq(lambda m: a * flux(m) - target, 0, 1, xtol=1e-14)
    mach = np.array([solve_point(a) for a in areas])
    drift = areas * flux(mach) / target - 1
    return areas, mach, drift

def main():
    x = np.linspace(-1, 1, 401)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
    colors = ['#173653', '#007f78', '#b74916', '#8051a5']
    ax.axvline(0, color='#a5afbe', ls='--', lw=1)
    for name, ratios in [('sparse', SPARSE), ('dense', DENSE), ('test', TEST)]:
        rows = []
        for i, r in enumerate(ratios):
            areas, mach, drift = solve_profile(x, r)
            assert np.allclose(mach, mach[::-1], atol=1e-12, rtol=0)
            assert abs(mach[0] - INLET) < 1e-12 and mach.argmax() == 200
            assert np.max(abs(drift)) < 1e-11
            rows.append(np.column_stack((np.full_like(x,r), x, 1-x**2, areas, mach, drift)))
            if name == 'sparse':
                ax.plot(x,mach,color=colors[i],lw=2.5,label=f'r = {r:.2f}')
                ax.scatter(0,mach[200],color=colors[i],zorder=3)
                print(f'r={r:.2f}  throat Mach={mach[200]:.8f}')
        data = np.vstack(rows)
        np.savetxt(OUT/f'reference_{name}.csv',data,delimiter=',',fmt='%.15g',
                   header='r,x,t,area_ratio,mach,relative_mass_flow_error',comments='')
        print(name, len(data), 'rows, max relative mass flow error',abs(data[:,-1]).max())
    ax.set(xlabel='Normalized axial position x',ylabel='Mach number',xlim=(-1,1),ylim=(.18,.49))
    ax.set_title('A narrower throat produces a higher peak Mach number',loc='left',weight='bold')
    ax.legend(ncol=4,loc='upper center',frameon=False)
    ax.grid(alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'reference_mach.png',dpi=165)

if __name__ == '__main__':
    main()
