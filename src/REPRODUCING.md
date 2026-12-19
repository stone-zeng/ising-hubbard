# Reproduction guide

Run all commands from the directory containing the top-level [README](../README.md). Use Python with assertions enabled. The archived tables were checked with Python 3.12.14, mpmath 1.4.1, NumPy 2.5.5 and SciPy 1.18.1. No network access is needed after installing the dependencies.

## Recompute the papers

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r src/requirements.txt
python3 src/reproduce.py --checks --out reproduced
```

Omit `--checks` for the shorter run. Choose `--model ising` or `--model hubbard` to run only one analysis. Without `--out` the driver uses a temporary directory. It does not change the published manuscripts or stored results.

Each model has a subdirectory under `src/data/` for inputs and `src/results/` for reference outputs. The driver writes full diagnostics under `reproduced/ising/` and `reproduced/hubbard/`. It compares each generated `figure1.tex`, `figure2.tex` and `table1.tex` fragment directly with the corresponding manuscript. Exact fractions are checked as strings. The comparison allows small round-off differences in floating-point columns. The finite-region inequalities are separately checked with integers.

| File in `src/` | Role | Selected outputs |
| --- | --- | --- |
| [reproduce.py](reproduce.py) | Runs both analyses, fills the figure layouts with regenerated points and verifies Table I | PGFPlots figures and LaTeX rows |
| [rebuild.py](rebuild.py) | Compiles the C++17 sources in [cpp/](cpp/) and checks the generated coefficients | Input series |
| [finite.py](finite.py) | Finite-system expansion and Gaussian quadrature shared by both models | `plaquette.csv` for each model |
| [ising_cn.py](ising_cn.py) | Exact rational functions, pinned clusters and open rectangles, Ising S1 and S3 | `rational.csv`, `pinned.csv`, `rotation.csv` |
| [ising.py](ising.py) | Critical field, gap, exponents and nonlinear susceptibilities, Ising S2–S6 | `figure2.csv`, `table1.csv`, `inverse_summary.csv`, `nonlinear_summary.csv` |
| [ising_bounds.py](ising_bounds.py) | Integer checks of both finite-region inequalities, Ising S7–S8 | `upper.csv`, `lower.csv` |
| [hubbard.py](hubbard.py) | Extrapolations, energy bounds, open rectangles and exact diagonalization, Hubbard S1–S6 | `bulk.csv`, `table1.csv`, `poles.csv`, `bounds.csv` |

For the Ising model, `python3 src/ising_cn.py --formula 3` prints the third rational function. Use `--derive 8 1/3` to compute the first eight coefficients by direct cluster subtraction.

## Regenerate the series

This step requires a C++17 compiler and the GMP development libraries including `gmpxx.h`. If the compiler does not find GMP, append `--gmp-root /path/to/gmp` to each `rebuild.py` command. With Homebrew this argument is `--gmp-root "$(brew --prefix gmp)"`.

```sh
python3 src/rebuild.py --out check-build
```

The default build checks all solver modes at low orders. Both entry points accept `--model ising` or `--model hubbard`. The full build computes one series at a time. The highest orders can require several gigabytes of memory and substantially more time than the Python analysis.

```sh
python3 src/rebuild.py --full --out rebuilt
ISING_INPUTS="$PWD/rebuilt/ising" HUBBARD_INPUTS="$PWD/rebuilt/hubbard" \
    python3 src/reproduce.py --checks --out reproduced-from-scratch
```

- **Ising.** The high-field and gap files contain order, energy and susceptibility or gap in powers of $k=J/\Gamma$. The weak-field file uses $g^2=(\Gamma/J)^2$ and adds the plus-phase magnetization and susceptibility. `angle_low.csv` contains the first twelve powers starting at $x^0$ for each power of $k$. The fourth- and sixth-derivative files provide higher responses. The path files contain coefficients of $x^n$ in energy units set by the generator. `ising.py` divides by the field magnitude to match the Letter. The critical path uses floating-point $k=0.32849591660423357$ derived from the susceptibility. The order-nine threshold checks use exact rational endpoints.
- **Hubbard.** At $t=1$, $A=4$, `series_U*.csv` gives order and centered energy coefficient as a fraction. `response_U*.csv` adds the derivative with respect to $U$ at fixed $t,A$. The full derivative run uses floating-point dual numbers. The short run checks exact dual numbers through order six. Adding $U/4$ converts the centered energy to the physical convention at half filling.
- **External data.** The Ising comparison constants in `ising.py` and Hubbard [AFQMC table](data/hubbard/afqmc.csv) are published benchmarks. The full rebuild carries these inputs forward. Their sources are cited in the Letters.

## Compile the manuscripts

With a TeX Live installation containing REVTeX 4.2, NewTX, microtype, PGFPlots and latexmk, run

```sh
mkdir -p build
latexmk -pdf -outdir=build docs/ising.tex
latexmk -pdf -outdir=build docs/hubbard.tex
```

The TeX files are independent of the calculation scripts. The bibliography, plotted coordinates and supplemental derivations are embedded in each manuscript.

