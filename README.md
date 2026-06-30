# Liquidity, Not Strategy: An Honest Machine-Learning Study of On-Chain Memecoin Selection

**An honest, fully-reproducible machine learning study of on-chain memecoin selection.**

> **Headline result.** In illiquid on-chain memecoin markets, **pool liquidity (execution)** — not exit strategy or ML-based selection — is the binding constraint on realizable returns. Using a phantom-free constant-product AMM backtester and a strict leakage-robust evaluation protocol (temporal split, validation-only tuning, untouched test, bootstrap CIs), we show:
>
> - The convex "let-it-ride" thesis fails: AMM pools cap upside; the fat tail does not exist in practice (max 16.5×; only 1.7% reach 5×).
> - Free-data selection yields no clean out-of-sample edge (test EV −0.04R, 95% CI [−2.43, +2.23]).
> - Apparent edges (+0.85R) under naive protocols are data-leakage artifacts.

📄 [PAPER.pdf](PAPER.pdf) — 6-page workshop paper (4 figures, 20 references).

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

## Citation

```bibtex
@misc{hoang2026liquidity,
  author       = {Duong Viet Hoang},
  title        = {Liquidity, Not Strategy: An Honest Machine-Learning Study of On-Chain Memecoin Selection},
  year         = {2026},
  note         = {Preliminary workshop draft},
  howpublished = {\url{https://github.com/hoangduong6210/liquidity-not-strategy-on-chain-memecoin-selection}}
}
```

## License

- Paper content (`PAPER.pdf`, `figs/`): **CC BY 4.0**
- Code (`src/`, `research/`, `make_*.py`): **MIT**
- Dataset (`data/`): **CC BY 4.0**

See [`LICENSE`](LICENSE).
