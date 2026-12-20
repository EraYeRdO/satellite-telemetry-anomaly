# Paper (arXiv preprint)

LaTeX source of *Operator-Focused Anomaly Detection in Satellite Telemetry: Fewer, Explainable Alarms from an LSTM Forecaster*.

## Build

```
latexmk -pdf main.tex
```

Needs a TeX Live with `booktabs`, `tikz` and `natbib`. On Windows, MiKTeX installs missing packages on first build, or upload the three source files to Overleaf.

## arXiv package

arXiv compiles the source itself and needs the bibliography as a `.bbl`, not a `.bib`:

```
latexmk -pdf main.tex
tar czf arxiv.tar.gz main.tex main.bbl dashboard.png
```

Suggested categories: primary `cs.LG`, cross-list `astro-ph.IM` and `eess.SP`. License: CC BY 4.0.
