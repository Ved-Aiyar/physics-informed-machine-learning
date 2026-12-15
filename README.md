# Physics-informed machine learning for fluid mechanics

**Ved Aiyar · M.Sc. CAME · RWTH Aachen University**

| Project | Research question | Methods |
| --- | --- | --- |
| [Compressible nozzle flow](nozzle/README.md) | How much labelled data does a network need to predict Mach profiles for unseen throat ratios? | PyTorch, automatic differentiation, hybrid training |
| [2D lid-driven cavity](https://github.com/Ved-Aiyar/pinn-lid-driven-cavity) | How can a neural network recover the flow driven by a moving wall? | Incompressible Navier–Stokes equations, PINNs |

## Compressible flow through unseen nozzle geometries

On three held-out throat ratios within the training range, the hybrid network trained with **32 labelled values** averaged **0.0235%** relative Mach error. The supervised network trained with **800 values** averaged **0.1615%**. The hybrid network used 1,296 additional physics checks and took longer to train.

![Mach error versus number of labelled values, averaged over three initializations](nozzle/benchmark/comparison.png)

The experiment uses synthetic, shock-free, quasi-one-dimensional flow. The [full benchmark](nozzle/README.md) covers mass conservation, training cost and performance outside the training range.
