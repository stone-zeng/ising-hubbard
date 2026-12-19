# Reproduction guide

Run all commands from the directory containing the top-level [README](../README.md). Use Python with assertions enabled. The archived tables were checked with Python 3.14.11, mpmath 1.4.1, NumPy 2.5.5 and SciPy 1.18.1. No network access is needed after installing the dependencies.

## Recompute the papers

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r src/requirements.txt
python3 src/reproduce.py --checks --out reproduced
```

Omit `--checks` for the shorter run. Choose `--model ising` or `--model hubbard` to run only one analysis. Without `--out` the driver uses a temporary directory. It does not change the published manuscripts or stored results.

Each model has a subdirectory under `src/data/` for inputs and `src/results/` for reference outputs. The driver writes full diagnostics under `reproduced/ising/` and `reproduced/hubbard/`. It checks the embedded input series, both figures and every main and supplemental table against the TeX sources. It verifies the archived results, requiring exact matches for fractions and the directed bounds in the Hubbard certificate files. Floating-point comparisons allow small round-off differences. The finite-region inequalities are checked with integers when `--checks` is enabled.

| File in `src/` | Role | Selected outputs |
| --- | --- | --- |
| [reproduce.py](reproduce.py) | Checks both analyses against the embedded inputs, figures and tables | PGFPlots figures and LaTeX rows |
| [rebuild.py](rebuild.py) | Compiles the C++17 sources in [cpp/](cpp/) and checks the generated coefficients | Input series |
| [finite.py](finite.py) | Finite-system expansion and Gaussian quadrature shared by both models | `plaquette.csv` for each model |
| [ising_cn.py](ising_cn.py) | Exact rational functions, pinned clusters and open rectangles, Ising S1 and S3 | `rational.csv`, `pinned.csv`, `rotation.csv` |
| [ising.py](ising.py) | Critical field, gap, exponents and nonlinear susceptibilities, Ising S2–S6 | `figure2.csv`, `table1.csv`, `field_sensitivity.csv`, `alpha_by_m.csv` |
| [ising_bounds.py](ising_bounds.py) | Integer checks of both finite-region inequalities, Ising S7–S8 | `upper.csv`, `lower.csv` |
| [hubbard.py](hubbard.py) | Extrapolations, energy bounds, open rectangles and exact diagonalization, Hubbard S1–S7 | `bulk.csv`, `table1.csv`, `bounds.csv`, `occupancy_bounds.csv` |
| [hubbard_bounds.py](hubbard_bounds.py) | Rational sign test, independent quadrature enclosures and moment examples, Hubbard S7–S8 | `weak_sign.csv`, `estimator_intervals.csv`, `moment_examples.csv` |

For the Ising model, `python3 src/ising_cn.py --formula 3` prints the third rational function. Use `--derive 8 1/3` to compute the first eight coefficients by direct cluster subtraction.

## Reading the diagnostics

- **Ising.** Table I compares direct and mapped estimates at the modified-ratio field. The $\eta$ row uses the gap to eliminate the coupling and therefore has one estimate. `inverse_pade.csv` lists individual continuations, and `inverse_summary.csv` gives their medians. Direct reversion is checked by Lagrange inversion with exact rational arithmetic. `field_sensitivity.csv` compares three input fields for Table S1. Table S2 uses the $\rho=0.52$ rows of `nonlinear_summary.csv`. Empty groups in `alpha_by_m.csv` have no admissible fits.
- **Hubbard.** `curvature.csv` gives both orders and their magnetization range tests for Table S1. `poles.csv` records the number of denominator zeros and the numerical roots. `weak_sign.csv` gives the one-sided bounds in Table S2. `moment_examples.csv` contains the data of Table S3, including lower bounds on leading minors and Bernstein coefficients. The examples share eight input moments and allow different slopes at a common energy. They refer to a class of functions.
- **Error interpretation.** `estimator_intervals.csv` bounds evaluation of the eighth-order estimators, including integration and directed rounding. The free row leaves the derivative blank because the free-band input has no interaction derivative. The bounds on the physical energy and double occupancy at $U/t=4$ use the archived exact coefficients, Gaussian quadrature, the Slater trial state and concavity. See `bounds.csv` and `occupancy_bounds.csv`.

## Regenerate the series

This step requires a C++17 compiler and the GMP development libraries including `gmpxx.h`. If the compiler does not find GMP, append `--gmp-root /path/to/gmp` to each `rebuild.py` command. With Homebrew this argument is `--gmp-root "$(brew --prefix gmp)"`.

```sh
python3 src/rebuild.py --out check-build
```

The default build checks all solver modes at low orders. Both entry points accept `--model ising` or `--model hubbard`. The full build computes one series at a time. For example, `python3 src/rebuild.py --model hubbard --full --out rebuilt` regenerates the five interacting inputs and all their derivatives. The highest orders can require several gigabytes of memory and substantially more time than the Python analysis.

```sh
python3 src/rebuild.py --full --out rebuilt
ISING_INPUTS="$PWD/rebuilt/ising" HUBBARD_INPUTS="$PWD/rebuilt/hubbard" \
    python3 src/reproduce.py --checks --out reproduced-from-scratch
```

- **Ising.** The high-field and gap files contain order, energy and susceptibility or gap in powers of $k=J/\Gamma$. The weak-field file uses $g^2=(\Gamma/J)^2$ and adds the plus-phase magnetization and susceptibility. `angle_low.csv` contains the first twelve powers starting at $x^0$ for each power of $k$. The fourth- and sixth-derivative files provide higher responses. The path files contain coefficients of $x^n$ in energy units set by the generator. `ising.py` divides by the field magnitude to match the Letter. The three floating-point rotations `critical_gap.csv`, `critical_path.csv` and `critical_chi.csv` use $k$ from gap reversion, the modified ratio and susceptibility reversion, respectively. Each input is rounded once to 17 decimal places. The pole tests use exact fractions for the stored decimal coefficients. These checks do not bound the initial floating-point error. The order-nine threshold checks use exact rational endpoints.
- **Hubbard.** At $t=1$, $A=4$, `series_U*.csv` gives order and centered energy coefficient as a fraction. `response_U*.csv` adds the derivative with respect to $U$ at fixed $t,A$. Both runs use exact rational dual numbers, through order six by default and order eight with `--full`. The linked solver accepts `1/4` as an argument and uses `1_4` in filenames. For example, `check-build/hubbard/build/linked_exact_dual 6 1/4` prints the six-order check including the constant. The free series is computed analytically. The open-rectangle check for $U/t=1/4$ uses integer $(U,t,A)=(1,4,16)$ and divides by four. Adding $U/4$ converts the centered energy to the physical convention at half filling.
- **External data.** The Ising comparison constants in `ising.py` and Hubbard [AFQMC table](data/hubbard/afqmc.csv) are published benchmarks. The full rebuild carries the benchmark inputs forward. Their sources are cited in the Letters.

## Compile the manuscripts

With a TeX Live installation containing REVTeX 4.2, NewTX, microtype, PGFPlots and latexmk, run

```sh
mkdir -p build
latexmk -pdf -outdir=build docs/ising.tex
latexmk -pdf -outdir=build docs/hubbard.tex
```

The TeX files are independent of the calculation scripts. The bibliography, plotted coordinates and supplemental derivations are embedded in each manuscript.
