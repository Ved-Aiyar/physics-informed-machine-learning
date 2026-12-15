# Nozzle study • Phases 6 and 7
Open comparison.png, summary.csv and results.csv. The 21 locally generated PyTorch state dictionaries follow model_labelsPerGeometry_seed.pt. CSV budgets are total labels across 16 geometries.

Reproduce with Python, torch (tested 2.15.0+cpu), numpy and matplotlib. Run python benchmark.py then python summary.py from this folder. This replaces results and weights. train.py supplies the Phase 5 model, and nozzle_geometry.py supplies collocation points. Reference tables come from the Phase 4 isentropic root solver. No network download is required after dependencies are installed.

## Design
All models share M=0.2+tN(t,r), t=1-x², normalized area=1-(1-r)t, and two 24-unit tanh layers. The shared prior fixes the inlet and imposes symmetry. The ANN fits Mach labels only. The PINN uses the mean squared differential residual only. Hybrid sums the two means with unit coefficients. Physics models use 81 locations for each of 16 throat ratios from 0.50 to 0.80 in 0.02 increments. The nested label sets sample 2, 10 or 50 points per geometry on (-1,0], including the throat. Two labels mean x=-0.5 and x=0. The number of training geometries stays fixed. All labels are noise-free. Counts describe the labels consumed, not simulation generation cost.

Each configuration starts from the same three seeds 42, 7 and 17. All use 1200 Adam steps then up to 500 L-BFGS iterations. Times cover the training loop on one CPU thread, excluding data generation, setup, saving and evaluation. Actual wall times vary. Equal optimizer settings do not imply equal compute or optimal tuning.

## Metrics
For each held-out ratio, relative L2 (%) = 100 times the Euclidean norm of Mach error divided by the norm of the reference profile over 401 axial points. Flux drift (%) = maximum absolute percentage deviation of normalized mass flow from inlet flow over those points. Inside values average r=0.55,0.65,0.75 within each seed. Outside uses r=0.45 only. Summary reports means and sample standard deviations across seeds. The test data are excluded from fitting. Phase 5 already used these test cases, so reserve new geometries for final confirmation before drawing broader conclusions. Comparisons apply to this symmetric, smooth subsonic model only.
