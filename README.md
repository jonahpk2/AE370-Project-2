# AE 370 Project 2 — Transient Euler–Bernoulli wing bending

From this folder, run:

    python -m pip install -r requirements.txt
    python studies.py
    python modal_study.py
    pdflatex AE370_Project2.tex
    pdflatex AE370_Project2.tex

The study script recreates all PDF plots, the table fragments and summary macros used by the LaTeX report, and the case_results.csv file in figures/. It uses direct finite differences and a directly implemented implicit trapezoidal update; no external ODE integrator is used.

- wing_parameters.py: SI units, prescribed skin/spar section properties and constant-lift model.
- beam_solver.py: spatial discretization, sparse direct solve and time marching.
- analytical.py: continuum mode and static benchmark solutions.
- studies.py: space/time convergence, static check, grid/time sensitivity, six load cases, graphics and tables.

- modal_study.py: independent forced-response modal reference (32/64 modes), error metrics, and dense 157-case DAF sweep.

The report intentionally leaves title-page names, submission date, contribution table and repository URL blank. Fill them in before submission; edit the number of member lines to match your group. If using Overleaf, upload the entire ZIP contents including the figures/ directory. The figures and table fragments are included so compilation does not require rerunning Python.

The model is idealized and undamped; it is not an aircraft certification analysis.
