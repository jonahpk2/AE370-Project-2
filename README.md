# AE 370 Project 2 — Transient Euler–Bernoulli Bending of a Piper J-3 Cub Wing

The report examines how ramp duration affects the maximum tip deflection of an idealized cantilever wing at a fixed final lift. For the modeled section, the sweep places the 5% overshoot transition near 0.89 s, about 6.4 first-mode periods.

## Compile the report

The report source includes the six vector plots, table rows and numerical summaries in `figures/`. To compile in Overleaf, use `AE370_Project2.tex` as the main document and pdfLaTeX as the compiler. With a local TeX installation, run the following commands from the folder containing the main file.

```sh
pdflatex AE370_Project2.tex
pdflatex AE370_Project2.tex
```

## Reproduce the numerical studies

Use the [full project repository](https://github.com/jonahpk2/AE370-Project-2) for the Python scripts and requirements. The report-only archive includes the inputs needed to compile the paper separately. From the repository root, run the commands below, then compile the report again.

```sh
python -m pip install -r requirements.txt
python studies.py
python modal_study.py
```

- `wing_parameters.py` defines the section properties and aerodynamic loading in SI units.
- `beam_solver.py` builds the finite-difference operator and advances the solution using the implicit trapezoidal rule.
- `analytical.py` supplies the static and free-vibration benchmarks.
- `studies.py` runs the convergence tests, mesh sensitivity study and six representative load cases.
- `modal_study.py` computes the independent forced-response benchmark and the 157-case ramp sweep.

The two samples bracketing 5% overshoot can be checked in `figures/dense_daf.csv` at 0.88750 and 0.89375 s. The 5% criterion measures how closely a static calculation predicts the dynamic peak for this idealized model.
