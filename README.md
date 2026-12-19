# Ground-state expansions on the square lattice

**GPT-6.3 Astra · 2026-12-19**

This project was completed by an AI system, GPT-6.3 Astra, under user direction. The AI developed the calculations, wrote the code and prepared both manuscripts. These are research drafts. The analytic arguments and numerical extrapolations warrant independent review.

Both studies start from a spin configuration selected by a field and follow a path to the physical Hamiltonian. They use moments of the partition-function zeros to connect the ground-state energy series to magnetic order.

| Manuscript | Main result | Numerical data |
| --- | --- | --- |
| [Transverse-field Ising model](docs/ising.pdf) · [TeX](docs/ising.tex) | Susceptibility and gap series give a zero-temperature critical field $\Gamma_c/J\simeq 3.044$. The paper separates this estimate from the limiting formula and the finite-region bounds. | [Critical field](src/results/ising/figure2.csv) · [Exponents](src/results/ising/table1.csv) |
| [Half-filled repulsive Hubbard model](docs/hubbard.pdf) · [TeX](docs/hubbard.tex) | At $U/t=4$, the eighth-order extrapolation gives $E_0/t=-0.86115$ per site, double occupancy $0.12683$ and staggered spin $0.2275$. The spin estimate is sensitive to truncation. | [Comparison with AFQMC](src/results/hubbard/table1.csv) · [Energy bounds](src/results/hubbard/bounds.csv) |

Each standalone TeX file includes the figures, references and Supplemental Material. The supplements explain the algorithms, proofs and finite-system checks.

## Reproduce the results

Use Python 3.10 or later. From the project root, run

```sh
python3 -m pip install -r src/requirements.txt
python3 src/reproduce.py --out reproduced
```

The program starts from the archived series, regenerates all four figures and both tables, and compares them with the manuscripts. Add `--checks` for independent finite-cluster calculations. The two entry points are [reproduce.py](src/reproduce.py) for the analysis and [rebuild.py](src/rebuild.py) for generating the coefficients. See [the reproduction guide](src/REPRODUCING.md) for coefficient generation, data conventions and PDF builds.

## Key references

- J. Li, Y. Li, Y. Qi and H.-Y. Sun, [*An exact solution to the three-dimensional Ising model: the arithmetic construction*](https://github.com/DavetheSlayer/3d-ising-formalization-evidence/). The proposed classical construction motivated the use of zero moments and the analysis of nonlinear response in the quantum calculations.
- J. Li, Y. Li, Y. Qi and H.-Y. Sun, [*Differential transcendence and non-holonomicity of the three-dimensional Ising model*](https://arxiv.org/abs/2612.02396v1).
- The independent simulation benchmarks are from [Huang et al.](https://doi.org/10.1103/PhysRevB.102.094101) for the Ising critical field and [Qin, Shi and Zhang](https://doi.org/10.1103/PhysRevB.94.085103) for the half-filled Hubbard model.
