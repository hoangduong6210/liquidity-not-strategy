# Liquidity, Not Strategy

**An honest, fully-reproducible machine-learning study of on-chain memecoin selection — where the edge isn't, and why.**

> **Headline.** In illiquid memecoin markets the binding constraint on returns is **pool liquidity (execution) — not exit timing or selection.** Using a phantom-free, execution-realistic backtester and a leakage-robust evaluation protocol, we show that the convex "let-it-ride" thesis fails (the automated-market-maker pool caps your realizable upside, and there is effectively no fat tail to harvest), and that free-data selection yields **no clean out-of-sample edge**. A naive protocol's apparent +0.85R edge is shown to be a data-leakage artifact.

📄 **[`PAPER.pdf`](PAPER.pdf)** — the paper (6 pages, 4 figures, 20 references).

---

## Why this repository exists

This is a **reproducibility / provenance release**: the paper *and* the work files needed to
verify its central claims, so the results can be independently checked end-to-end.

```
PAPER.pdf            the paper
figs/                the 4 figures
make_paper.py        rebuild PAPER.pdf from source
make_figs.py         rebuild the figures
src/execution.py     the phantom-free constant-product (CPMM) fill model
research/            the analysis that produces the paper's numbers
data/golden/         the empirical dataset (counterfactual token outcomes + time-series)
knowledge/           the minimal config the simulator reads
reports/             raw result outputs (no-edge scorer, exit-strategy experiment)
```

## Reproduce the results

```bash
pip install scikit-learn numpy matplotlib xhtml2pdf

python research/train_scorer_rich.py   # leakage-robust selection eval  -> "NO clean edge"
python research/test_convex_exit.py    # exit-strategy / illiquidity experiment
python make_figs.py && python make_paper.py   # rebuild figures + PAPER.pdf
```

`research/offline_eval.py` is the phantom-free simulator (entry/exit pool-capped limit fills);
`train_scorer_rich.py` performs the temporal three-way split, validation-tuned threshold,
untouched-test bootstrap-CI evaluation described in the paper.

**Note on the dataset snapshot.** The golden dataset is collected live and continues to grow, so
exact point estimates depend on the snapshot you run against; the *qualitative* finding — no clean
out-of-sample edge, with a bootstrap confidence interval spanning zero — is stable across snapshots
(and the point-estimate variance itself illustrates the small-sample limitation discussed in the
paper). `PAPER.pdf` reports the snapshot at time of writing.

## Status & honesty

This is a **preliminary** draft. The empirical claims rest on a small, single-regime sample
(~30 "runner" positives over ~2.3 days); with this sample one cannot statistically distinguish
"no edge" from "underpowered." The methodological contributions are robust to these limits; the
selection results are a rigorously-evaluated lower bound on what free data delivers here, not a
universal impossibility. See the paper's *Limitations* section.

## Author

Sole author and contributor. (Independent research; no co-authors.)

## License

- Paper content (`PAPER.pdf`, `figs/`): **CC BY 4.0**
- Code (`src/`, `research/`, `make_*.py`): **MIT**
- Dataset (`data/`): **CC BY 4.0**

See [`LICENSE`](LICENSE).
