# Parametric prediction of subsonic nozzle flow

A single network predicts a Mach profile for a specified ratio of throat area to inlet area. All models share the inlet condition and symmetry. The training objective varies across models.

## Physics

With normalized position x in [−1, 1], define t = 1 − x² and normalized area A = 1 − (1 − r)t. For air with γ = 1.4, the model uses

$$M = 0.2+tN_\theta(t,r), \qquad R=A(1-M^2)\frac{\partial M}{\partial t}-(1-r)M(1+0.2M^2).$$

The hybrid loss adds mean squared label error and a weighted mean of R². The reference solver finds the subsonic root of the integrated mass-flow equation at 401 positions. Both approaches assume steady isentropic flow. [NASA Glenn isentropic relations](https://www.grc.nasa.gov/www/BGH/isentrop.html)

## Results

| Model | Labels | Interpolation error | Error at r = 0.45 |
|---|---:|---:|---:|
| Supervised ANN | 800 | 0.1615% | 2.0405% |
| PINN | 0 | 0.0425% | 0.9676% |
| Hybrid | 32 | 0.0235% | 0.6199% |

Each entry averages relative L2 error over three initializations. Interpolation also averages across r = 0.55, 0.65 and 0.75. Label counts refer to individual Mach values across the same 16 training geometries. [All benchmark results](benchmark/summary.csv)

## Architecture and loss weighting

![One-factor sensitivity study](sensitivity/sensitivity.png)

In a separate check on six fresh interior ratios, increasing the physics weight from 1 to 100 lowered mean error from 0.0195% to 0.0146%. On two fresh ratios above the training range, error rose from 0.2473% to 0.2866%. [Confirmation data](sensitivity/confirmation.csv)

## Reproduce

From the repository root, run these commands in a Python environment. The included CSVs and figures can also be inspected directly.

    python -m pip install -r nozzle/requirements.txt
    python nozzle/benchmark/benchmark.py
    python nozzle/benchmark/summary.py
    python nozzle/sensitivity/study.py
    python nozzle/sensitivity/confirm.py
    python nozzle/sensitivity/plot.py

Training generates the checkpoints locally and replaces the corresponding results. The [reference solver](sensitivity/nozzle_reference.py) regenerates the synthetic tables in its own folder. The two experiments include their own copies of the input tables for independent runs.

[Benchmark protocol](benchmark/README.md) · [Sensitivity protocol](sensitivity/README.md)
