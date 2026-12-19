# Ground-state expansions on the square lattice

**GPT-6.3 Astra · 2026-12-19**

This project was completed by an AI system, GPT-6.3 Astra, under user direction. The AI developed the calculations, wrote the code and prepared both manuscripts. These are research drafts. The analytic arguments and numerical extrapolations warrant independent review.

Both studies start from a field-selected spin configuration and follow a path to the physical Hamiltonian. Moments of the partition-function zeros give convergent energy series. The order parameter follows from the large-order coefficients. For even $N$, [Gaussian quadrature](https://www.gerard-meurant.fr/cgestbit_1997.pdf) using the first $N$ coefficients gives an energy error per site of at most $\Gamma/N$ for Ising and $A/N$ for Hubbard. The finite-order Padé estimates have a separate extrapolation error.

| Manuscript | Main result | Numerical data |
| --- | --- | --- |
| [Transverse-field Ising model](docs/ising.pdf) · [TeX](docs/ising.tex) | Independent finite-region bounds give $2.778<\Gamma_c/J<3.3154$. The order-16 response series give $\Gamma_c/J\simeq 3.044$ and $\gamma/(z\nu)\simeq 1.963$. At $h_z/\Gamma=0.05$, ten coefficients give a torque per spin above $0.384\Gamma$ for $\Gamma/J=2$ and below $0.343\Gamma$ for $\Gamma/J=5$. | [Field estimates](src/results/ising/figure2.csv) · [Exponents](src/results/ising/table1.csv) · [Torque and polarization](src/results/ising/figure1.csv) · [Coefficient ratios](src/results/ising/figureS1.csv) · [Field sensitivity](src/results/ising/field_sensitivity.csv) · [Nonlinear response](src/results/ising/alpha_by_m.csv) |
| [Half-filled repulsive Hubbard model](docs/hubbard.pdf) · [TeX](docs/hubbard.tex) | At $U/t=4$ the order-eight estimates are $E_0/t\simeq-0.86115$, $\mathcal D\simeq0.12683$ and $m_s\simeq0.2275$. At $U/t=1/4$ the same extrapolation gives an unphysical negative spin. At $U=A=4t$ and staggered field $h=0.30A$, the path slope lies in $[0.3858,0.3970]$. Accounting for the change in hopping gives an induced spin in $[0.415,0.436]$. | [AFQMC comparison](src/results/hubbard/table1.csv) · [Energy bounds](src/results/hubbard/bounds.csv) · [Response and spin](src/results/hubbard/field_response.csv) · [Occupancy bounds](src/results/hubbard/occupancy_bounds.csv) · [Order and sign tests](src/results/hubbard/curvature.csv) · [Moment examples](src/results/hubbard/moment_examples.csv) |

Each TeX file contains the figures, references and Supplemental Material. The supplements give the assumptions, proofs, algorithms and finite-system checks. The Hubbard supplement shows that at $U/t=4$ the same eight moments and endpoint energy allow staggered spins throughout $[0,0.28]$ within the positive-moment class. [Numerical integration intervals](src/results/hubbard/estimator_intervals.csv) apply only to the specified finite-order estimators.

## Reproduce the results

Use Python 3.10 or later. From the project root, run

```sh
python3 -m pip install -r src/requirements.txt
python3 src/reproduce.py --out reproduced
```

The program starts from the archived series, regenerates all six figures and seven tables, and checks them against the manuscripts and archived results. Add `--checks` for independent finite-cluster calculations. The two entry points are [reproduce.py](src/reproduce.py) for the analysis and [rebuild.py](src/rebuild.py) for generating the coefficients. See [the reproduction guide](src/REPRODUCING.md) for coefficient generation, data conventions and PDF builds.

## Key references

- J. Li, Y. Li, Y. Qi and H.-Y. Sun, [*An exact solution to the three-dimensional Ising model: the arithmetic construction*](https://github.com/DavetheSlayer/3d-ising-formalization-evidence/). The classical pressure series appears in [Moussa (1983)](https://www.numdam.org/item/AIHPA_1983__38_4_309_0.pdf#page=8). The endpoint and nonlinear response analyses of Li et al. motivated the two quantum studies.
- J. Li, Y. Li, Y. Qi and H.-Y. Sun, [*Differential transcendence and non-holonomicity of the three-dimensional Ising model*](https://arxiv.org/abs/2612.02396v1).
- The quantum studies use the Lee–Yang results of [Fröhlich and Rodriguez](https://arxiv.org/abs/1205.6643) for spins and [Rayudu et al.](https://arxiv.org/abs/2609.23942) for fermions. See also [Shi and Singh](https://doi.org/10.1103/PhysRevB.52.9620) for an Ising expansion of the Hubbard model.
- The independent simulation benchmarks are from [Huang et al.](https://doi.org/10.1103/PhysRevB.102.094101) for the Ising critical field and [Qin, Shi and Zhang](https://doi.org/10.1103/PhysRevB.94.085103) for the half-filled Hubbard model.
