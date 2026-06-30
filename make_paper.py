#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate PAPER.pdf — workshop-length ML memecoin study from styled HTML via xhtml2pdf."""
import os
from xhtml2pdf import pisa

HTML = r"""
<html><head><meta charset="utf-8"><style>
@page { size: A4; margin: 1.9cm 1.8cm; @frame footer { -pdf-frame-content: footer; bottom: 1cm; height: 1cm; } }
body { font-family: "Times New Roman", serif; font-size: 9.6pt; line-height: 1.32; color:#111; text-align: justify; }
h1 { font-size: 15pt; text-align:center; margin:0 0 3px 0; }
.auth { text-align:center; font-size:10pt; margin:0 0 2px 0; }
.aff { text-align:center; font-size:8.6pt; color:#444; font-style:italic; margin:0 0 8px 0; }
.abs { background:#f4f6f9; border:1px solid #d4dae3; border-radius:3px; padding:7px 10px; margin:0 0 10px 0; font-size:9.2pt; }
.abs b { font-variant: small-caps; }
h2 { font-size: 10.6pt; color:#15314b; margin:11px 0 3px 0; border-bottom:1px solid #c3ccd8; padding-bottom:1px; }
h3 { font-size: 9.8pt; color:#23405e; margin:7px 0 2px 0; }
p { margin:3px 0; }
ul { margin:2px 0 5px 0; padding-left:15px; }
li { margin-bottom:1.5px; }
table { width:100%; border-collapse:collapse; margin:5px 0 7px 0; font-size:8.7pt; }
th { background:#eef1f6; border:1px solid #c3ccd8; padding:2px 5px; text-align:center; font-weight:bold; }
td { border:1px solid #d4dae3; padding:2px 5px; text-align:center; }
td.l, th.l { text-align:left; }
.cap { font-size:8.4pt; color:#444; font-style:italic; margin:1px 0 7px 0; }
.kbox { background:#eef7f0; border-left:3px solid #2e8b57; padding:5px 9px; margin:6px 0; font-size:9.3pt; }
.refs { font-size:8.4pt; } .refs p { margin:1px 0 2px 0; text-indent:-12px; padding-left:12px; }
.small { font-size:8.4pt; color:#444; }
b.sc { font-variant: small-caps; }
hr { border:none; border-top:1px solid #ccc; margin:7px 0; }
#footer { text-align:center; font-size:7.6pt; color:#888; }
</style></head><body>

<div id="footer">Honest ML Study of On-Chain Memecoin Selection — preliminary workshop draft — <pdf:pagenumber>/<pdf:pagecount></div>

<h1>Liquidity, Not Strategy: An Honest Machine-Learning Study<br/>of On-Chain Memecoin Selection</h1>
<div class="auth">Duong Viet Hoang</div>
<div class="aff">Department of Computer Science, Da-Yeh University, Taiwan &middot; Hoangduong4316@icloud.com</div>

<div class="abs"><b>Abstract.</b> On-chain memecoins are a high-volume, high-fraud micro-market in which, in our data, <b>84% of newly launched tokens rug</b> (collapse to near-zero liquidity), 68% of them within seconds via liquidity-pull. We study whether <i>publicly free</i> data supports a profitable token-<i>selection</i> policy, using a deterministic (no-LLM-in-loop) pipeline that collects a <i>counterfactual</i> dataset &mdash; tracking the post-decision fate of <i>every</i> scanned token, including those a filter rejected &mdash; and an execution-realistic, phantom-free backtester. Our headline, counter-intuitive result is that <b>the binding constraint on memecoin returns is pool illiquidity (execution), not exit timing or selection</b>: a convex "let-it-ride" exit cannot harvest the upside because the automated-market-maker pool caps realizable proceeds, and there is effectively no fat tail to harvest (max observed multiple 16.5&times;; only 1.7% of tokens reach 5&times;). Under a strict leakage-robust protocol (temporal three-way split, threshold tuned on validation, untouched test, bootstrap confidence intervals), free-data selection lifts expectancy from the &minus;0.97R always-buy baseline toward break-even but yields <b>no clean out-of-sample edge</b> (test EV &minus;0.04R, 95% CI [&minus;2.43, +2.23]). We further show that a naive protocol produces an illusory +0.85R edge that vanishes under clean evaluation, and that the highest-signal free on-chain features (deployer reputation, t0 bundle/sniper concentration) are obtainable per-token but <i>not</i> at bulk-backfill scale on free public RPC. The contribution is a reusable measurement methodology and an honest negative result for a domain riddled with selection bias, illiquidity artifacts, and data leakage.</div>

<h2>1. Introduction</h2>
<p>Memecoin trading attracts intense retail activity and a cottage industry of "edge" claims, yet rigorous, reproducible evaluation is rare. Three under-appreciated pitfalls systematically inflate reported returns: <b>(i) selection bias</b> [4] &mdash; only the outcomes of <i>taken</i> trades are observed, never the counterfactual fate of filtered-out tokens; <b>(ii) phantom PnL</b> [8,10] &mdash; naive backtests sell at quoted prices into pools with no liquidity, producing impossible returns; and <b>(iii) data leakage</b> [1,2] &mdash; thresholds or hyper-parameters tuned on test data inflate out-of-sample estimates. We build a measurement apparatus that closes all three, and apply it to the question: <i>can free, entry-time on-chain/market data select profitable memecoins?</i></p>
<p><b>Contributions.</b> (1) A <b>shadow counterfactual data-collection</b> framework that records the price/liquidity trajectory and terminal fate of every scanned token, enabling unbiased offline evaluation of the selection filter itself. (2) A <b>phantom-free, execution-realistic backtester</b> for illiquid AMM tokens, with which we quantify and remove phantom artifacts (single-trade $6,500; price multiple 1.7&times;10<super>6</super>). (3) The headline empirical finding that <b>illiquidity, not exit strategy, is the binding constraint</b>. (4) A <b>leakage-robust evaluation</b> of free-data selection across multiple models, reporting an honest negative result with bootstrap confidence intervals, plus a reproducible leakage cautionary case. (5) A practical free-vs-paid feasibility ledger, including the finding that free public RPC cannot deliver bulk historical on-chain features.</p>

<h2>2. Related Work</h2>
<p>This study sits at the intersection of five literatures; we summarize each and our relation to it. The breadth is deliberate: memecoin selection is simultaneously a financial-ML, an execution, and a behavioral-finance problem, and treating it as only one of these is exactly how spurious "edges" are reported.</p>
<p><b>Financial machine learning and backtest overfitting.</b> A large body of work documents how multiple testing, tuning on the test set, and look-ahead leakage inflate reported trading performance [1,2,3]. Bailey and L&oacute;pez de Prado [1] formalize the <i>probability of backtest overfitting</i>; Harvey et al. [3] show that the multiple-comparisons problem manufactures spurious return predictors; the practitioner literature [2] catalogues leakage modes. Our leakage-robust protocol (Section 6) and the cautionary case in Section 7.1 are a concrete, reproducible instance of these failures in a new venue.</p>
<p><b>Off-policy / counterfactual evaluation and contextual bandits.</b> Estimating the value of a policy different from the one that logged the data is the off-policy-evaluation problem [4,5,6]. Standard logs are biased: one sees only the outcomes of <i>taken</i> actions. Our shadow-counterfactual collector (Section 3) instead records the realized outcome of tokens the deployed filter <i>rejected</i>, turning selection into a fully-observed one-step contextual-bandit problem [7] rather than a censored trade log &mdash; this is the methodological core that makes unbiased filter evaluation possible.</p>
<p><b>Market microstructure, liquidity, and optimal execution.</b> Classical theory ties realized trading cost to liquidity and order size: Kyle's price-impact model [8], Amihud's illiquidity measure [9], and optimal-execution frameworks [10] all predict that extracting value from a thin market moves the price against the trader. Our headline result (Section 5) is exactly this effect inside a constant-product automated market maker (AMM) [11]: the pool mechanically caps realizable proceeds, so paper gains on illiquid tokens are largely unmonetizable.</p>
<p><b>DeFi security and rug-pull detection.</b> On-chain forensics has characterized scam tokens and rug-pulls on decentralized exchanges [12], serial token-spammer and launch-sniper ecosystems [13], and ML scam detectors [14]. We borrow this lens for free entry-time features (deployer reputation, t0 launch-bundle concentration) but, unlike detection-only work, we ask the harder downstream question: do such signals yield a <i>profitable selection policy</i> under realistic execution? Detecting a rug and trading around it are different bars.</p>
<p><b>Behavioral finance: lottery-like assets and gambling.</b> Investors systematically over-pay for positively-skewed, lottery-like payoffs [15,16], a tendency modeled as casino-style gambling under probability weighting [17]. Memecoins are an extreme instance of this venue, and the convex "let-it-ride" thesis is its trading analogue. Our data shows the lottery premise is not even mechanically available here: the right tail is thin (Figure 1) and execution-capped (Section 5). Given the 84%-negative class we also draw on imbalanced-learning practice [18].</p>

<h2>3. System and Counterfactual Data Collection</h2>
<p>A deterministic pipeline processes each tick: <b>Hunter</b> (multi-chain discovery), <b>Sentinel</b> (chain-aware rug vetting), <b>Trader</b> (entry + take-profit ladder), <b>Guardian</b> (stop-loss / time-stop / anti-instant-rug), <b>Analyst</b> (online learning of deployer blacklists and fingerprints). No language model is in the decision loop; the same inputs yield the same decisions.</p>
<p>The crucial component is the <b>ShadowWatcher</b>: it re-polls and records the fate of <i>every</i> scanned token &mdash; runner / rug / flat &mdash; including the majority that Sentinel <i>rejects</i>. This produces a durable, append-only, reset-proof, simulation-gated "golden" dataset of entry-time features, full price/liquidity time-series, terminal outcomes, and rejection reasons, all chain-tagged. Recording the rejected cohort is what makes unbiased offline evaluation of the <i>filter</i> possible.</p>
<p>Table 1 summarizes the dataset. We distinguish "rich" records carrying the full 38-feature entry vector from earlier "slim" / feature-less records.</p>

<table>
<tr><th class="l">Dataset property</th><th>Value</th></tr>
<tr><td class="l">Watched-token outcomes (total)</td><td>&sim;1,560</td></tr>
<tr><td class="l">Feature-rich records (&ge;20 features)</td><td>&sim;390</td></tr>
<tr><td class="l">"Runner" positives (rich)</td><td>&sim;30</td></tr>
<tr><td class="l">Rug rate (population)</td><td>84%</td></tr>
<tr><td class="l">Instant-rug share (LP-pull, seconds)</td><td>68%</td></tr>
<tr><td class="l">Typical life-cycle</td><td>pump &sim;1.5&times; in &sim;10 min &rarr; collapse in &sim;2.7 min</td></tr>
<tr><td class="l">Collection span (rich)</td><td>&sim;2.3 days (single regime)</td></tr>
<tr><td class="l">Chains</td><td>Solana (primary), BSC, TON</td></tr>
</table>
<div class="cap">Table 1: Golden dataset summary. The thin runner count and short single-regime span are the principal limitations (Section 9).</div>

<h2>4. Execution-Realistic, Phantom-Free Backtester</h2>
<p>We replay each token through a constant-product (CPMM) fill model [11], in which price impact grows with order-to-pool ratio [8,10]. Entry and exit fills are <b>pool-capped</b>: the cumulative proceeds extractable from a position cannot exceed a bounded fraction of the pool's liquidity, mirroring real slippage as a sell drains the pool. Take-profit is a <b>limit fill at exactly the target multiple</b> (never an overshoot sample price). Without these constraints, naive replays produced impossible artifacts &mdash; a single-trade PnL of $6,500 and a price multiple of 1.7&times;10<super>6</super> &mdash; which our sanity gate (max single-trade &le; +0.5R for a 1.5&times; take-profit) catches and our pool-cap removes. This phantom-free property is a prerequisite for every result below.</p>

<h2>5. The Illiquidity Constraint (Headline Result)</h2>
<p>Conventional memecoin wisdom treats the payoff as convex &mdash; the trading analogue of the lottery-asset premium in behavioral finance [16]: take small asymmetric bets, cut losers fast, and let a rare winner run to 10&ndash;100&times;. We test this directly. The fixed 1.5&times; take-profit ("eat-early") caps the per-trade win at +0.5R while the downside is &minus;R; breaking even therefore requires a win-rate above 67%, implausible against an 84% rug base-rate. We then replace the cap with a <b>convex trailing exit</b> (no take-profit; ride until a trailing stop or rug) and re-evaluate.</p>
<p><b>A concrete intuition.</b> Why does riding not help? Consider a $10 stake that runs to 10&times;: its paper value is $100, but <i>realizing</i> it means selling $100 of tokens back into the same pool. In a constant-product market maker the price falls as one sells, so the trade's own size moves the price against the seller &mdash; the classical price-impact effect [8,10]. If the pool holds only &sim;$200, a $100 sale is half the pool and recovers far less than $100; if the pool holds $50,000, the same sale is negligible and the gain survives. The realizable gain is thus governed by <i>liquidity depth</i>, not by how far the quoted price ran. Most memecoin runners live in the thin-pool regime.</p>

<table>
<tr><th class="l">Exit policy (always-buy, rich universe)</th><th>EV / trade</th><th>max single-trade</th><th>&ge;5&times; captured</th></tr>
<tr><td class="l">1.5&times; cap ("eat-early")</td><td>&minus;1.91R</td><td>+4.55</td><td>0.0%</td></tr>
<tr><td class="l">Convex trailing 30%</td><td>&minus;1.42R</td><td>+103.9</td><td>0.7%</td></tr>
<tr><td class="l">Convex trailing 50%</td><td>&minus;1.82R</td><td>+103.9</td><td>0.5%</td></tr>
<tr><td class="l">Hybrid (half at 2&times; + trail)</td><td>&minus;1.56R</td><td>+104.0</td><td>0.5%</td></tr>
</table>
<div class="cap">Table 2: Exit-strategy comparison. Removing the cap lifts EV only marginally (&minus;1.91 &rarr; &minus;1.42) and EV stays deeply negative. All wins are pool-cap-bounded (verified non-phantom).</div>
__FIG2__

<div class="kbox"><b class="sc">Impact analysis &mdash; headline.</b> Removing the take-profit cap does <i>not</i> make the strategy profitable: expectancy improves only from &minus;1.91R to &minus;1.42R and remains deeply negative. Two mechanisms explain this. <b>(a) There is no fat tail to harvest</b>: only 1.7% of tokens reach 5&times;, three reach 10&times;, and the maximum observed multiple is 16.5&times; &mdash; the 50&ndash;100&times; lottery the convex thesis relies on does not exist in this market window. <b>(b) Pool illiquidity caps realizable upside</b>: realizable proceeds are bounded by a fraction of pool liquidity, independent of how far the quoted price ran [8,9]. The rare runner that <i>does</i> pay out &mdash; in our data a +$104 realized win, but only because it sat in a deep $54k pool &mdash; is the exception that proves the rule: the typical runner's pool is too thin to monetize its paper multiple. The binding constraint is therefore <b>execution / liquidity depth, not exit timing or selection</b>. This reframes memecoin trading away from "let winners run" and toward liquidity-depth as the first-order variable &mdash; a prediction directly testable as a selection criterion.</div>
__FIG3__
__FIG1__

<h2>6. Machine-Learning Methodology</h2>
<p><b>Label.</b> A token is positive iff its phantom-free replay PnL under the fixed exit is &gt; 0 &mdash; a <i>realized-profitability</i> label, not a naive "did it pump" proxy.</p>
<p><b>Features.</b> 38 leakage-safe entry-time features: holder concentration, liquidity, momentum, token authorities and risk flags (from free on-chain risk reports [20]), social presence, chain, and free derived ratios (holders-per-minute, buys-per-holder, market-cap-to-liquidity). We additionally implement two high-signal free on-chain features &mdash; <b>deployer reputation</b> (serial-rugger detection from our own rug-labeled deployer ledger) and <b>t0 bundle/sniper concentration</b> (same-block insider buys at launch) &mdash; computed from each token's immutable birth history.</p>
<p><b>Models.</b> Interpretable, regularized contextual-bandit [7] selectors: L1-logistic regression and a depth-limited gradient-boosted ensemble, with class-weighting for the 84%-negative imbalance [18]. We deliberately avoid deep RL: because the trajectory is observed independently of the action (via shadow collection), this is a one-step selection problem, and high-capacity models overfit the thin data [1].</p>
<p><b>Protocol.</b> Strict temporal three-way split (train / validation-for-threshold / <i>untouched</i> test), threshold &tau; chosen on validation only, bootstrap confidence intervals (3,000 resamples) on the test per-trade PnL, and a pre-registered success criterion (lower CI bound above zero). Baselines: <i>always-buy</i> and a <i>sentinel-proxy</i> (today's hand-built filter).</p>

<h2>7. Results</h2>
<h3>7.1 A leakage cautionary case</h3>
<p>Selecting the decision threshold on the test fold produced an apparent +0.85R expectancy. Under the corrected protocol &mdash; threshold on validation, test untouched &mdash; this edge disappears: the validation-best configuration selects test tokens that are indistinguishable from the baseline, and the bootstrap interval spans zero. The illusory edge was entirely an artifact of threshold-on-test selection.</p>

<h3>7.2 Out-of-sample selection</h3>
<table>
<tr><th class="l">Policy (untouched test)</th><th>n taken</th><th>EV / trade</th><th>95% CI</th><th>rug% taken</th></tr>
<tr><td class="l">always-buy</td><td>78</td><td>&minus;0.97R</td><td>&mdash;</td><td>81%</td></tr>
<tr><td class="l">sentinel-proxy</td><td>4</td><td>&minus;3.57R</td><td>&mdash;</td><td>&mdash;</td></tr>
<tr><td class="l">learned scorer (HistGB, &tau;=0.8)</td><td>20</td><td><b>&minus;0.04R</b></td><td>[&minus;2.43, +2.23]</td><td>90%</td></tr>
</table>
<div class="cap">Table 3: Leakage-robust out-of-sample selection. The scorer lifts expectancy from &minus;0.97R toward break-even and reduces drawdown, but the bootstrap CI spans zero &mdash; no clean edge. The phantom sanity gate passes (max single-trade +4.5 &le; +5).</div>
__FIG4__
<p>The learned policy clearly improves on always-buy in point estimate (&minus;0.04R vs &minus;0.97R) and is far more selective (20/78 taken, lower drawdown), but with only &sim;30 runner positives the confidence interval is too wide to claim a positive edge. Adding the free derived ratios did not lift the CI (they are correlated with existing features). We could not test the two highest-signal on-chain features at scale: bulk historical extraction over 340 mints on free public RPC [19] populated only 6 tokens before sustained rate-limiting &mdash; though, notably, 3 of those 6 were flagged as launch bundles, indicating the signal is real but requires forward, per-token live extraction rather than bulk backfill.</p>

<h2>8. Discussion / Impact Analysis</h2>
<p>Three independent constraints jointly explain the absence of a free-data edge, in decreasing order of impact:</p>
<ul>
<li><b>Liquidity (Section 5)</b> [8,9] &mdash; the highest-impact, most novel finding: realizable upside is execution-bounded, and the fat tail the convex thesis depends on is absent. No exit policy escapes this.</li>
<li><b>Exogenous rug timing</b> [13] &mdash; 84% of tokens rug and 68% do so within seconds via LP-pull; the precise timing is controlled by an adversarial deployer and is not predictable from entry features, capping the achievable selection precision.</li>
<li><b>Feature starvation</b> [12,14] &mdash; free aggregate feeds lack the genuinely predictive signals (deployer history, smart-money flow, launch-bundle concentration). The one cohort that <i>is</i> detectable at entry &mdash; bundle-farm instant-rugs (68% of rugs) &mdash; requires on-chain extraction that free public RPC throttles at scale.</li>
</ul>
<p>The practical implication is that an edge, if it exists, is most likely to come from (i) selecting for liquidity depth so that convex upside becomes harvestable, and (ii) forward accumulation of per-token on-chain bundle/deployer features &mdash; both of which our pipeline now supports but which require longer, multi-regime data than this study spans.</p>

<h2>9. Limitations and Threats to Validity</h2>
<p>The empirical claims are <b>preliminary</b>. The dataset is small (&sim;390 rich records, &sim;30 runners), spans a single &sim;2.3-day market regime, and is dominated by one chain. With this sample size we <b>cannot statistically distinguish "no edge" from "underpowered"</b>; the bootstrap intervals are wide by construction. The free-RPC feasibility result is specific to unauthenticated public endpoints. The methodological contributions (Sections 3&ndash;5) are robust to these limitations; the selection results (Section 7) should be read as a rigorously-evaluated lower bound on what free data delivers here, not a universal impossibility.</p>

<h2>10. Conclusion</h2>
<p>We presented an honest, reproducible machine-learning study of free-data memecoin selection. Its enduring contributions are a counterfactual data-collection framework, a phantom-free illiquid-market backtester, a leakage-robust evaluation protocol, and the headline finding that <b>liquidity, not strategy, binds memecoin returns</b>. Under these tools, free entry-time data does not yield a clean out-of-sample selection edge, and a plausible-looking edge is shown to be a leakage artifact. The framework and dataset are designed for extension as multi-regime, on-chain-enriched data accumulate.</p>

<hr>
<div class="refs">
<b style="font-size:9pt">References</b>
<p>[1] D. H. Bailey, J. M. Borwein, M. L&oacute;pez de Prado, Q. J. Zhu. The Probability of Backtest Overfitting. <i>Journal of Computational Finance</i>, 20(4), 2016.</p>
<p>[2] M. L&oacute;pez de Prado. <i>Advances in Financial Machine Learning</i>. Wiley, 2018.</p>
<p>[3] C. R. Harvey, Y. Liu, H. Zhu. &hellip; and the Cross-Section of Expected Returns. <i>Review of Financial Studies</i>, 29(1), 2016.</p>
<p>[4] L. Bottou, J. Peters, J. Qui&ntilde;onero-Candela, et al. Counterfactual Reasoning and Learning Systems: The Example of Computational Advertising. <i>JMLR</i>, 14, 2013.</p>
<p>[5] M. Dud&iacute;k, J. Langford, L. Li. Doubly Robust Policy Evaluation and Learning. <i>ICML</i>, 2011.</p>
<p>[6] A. Swaminathan, T. Joachims. Counterfactual Risk Minimization: Learning from Logged Bandit Feedback. <i>ICML</i>, 2015.</p>
<p>[7] L. Li, W. Chu, J. Langford, R. E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation. <i>WWW</i>, 2010.</p>
<p>[8] A. S. Kyle. Continuous Auctions and Insider Trading. <i>Econometrica</i>, 53(6), 1985.</p>
<p>[9] Y. Amihud. Illiquidity and Stock Returns: Cross-Section and Time-Series Effects. <i>Journal of Financial Markets</i>, 5(1), 2002.</p>
<p>[10] R. Almgren, N. Chriss. Optimal Execution of Portfolio Transactions. <i>Journal of Risk</i>, 3(2), 2001.</p>
<p>[11] G. Angeris, T. Chitra. Improved Price Oracles: Constant Function Market Makers. <i>ACM Adv. in Financial Technologies (AFT)</i>, 2020.</p>
<p>[12] P. Xia, H. Wang, B. Gao, et al. Trade or Trick? Detecting and Characterizing Scam Tokens on Uniswap Decentralized Exchange. <i>Proc. ACM Meas. Anal. Comput. Syst. (SIGMETRICS)</i>, 5(3), 2021.</p>
<p>[13] F. Cernera, M. La Morgia, A. Mei, F. Sassi. Token Spammers, Rug Pulls, and Sniper Bots: An Analysis of the Ecosystem of Tokens in Ethereum and the Binance Smart Chain. <i>USENIX Security</i>, 2023.</p>
<p>[14] B. Mazorra, V. Adan, V. Daza. Do Not Rug on Me: Leveraging Machine Learning Techniques for Automated Scam Detection. <i>Mathematics</i>, 10(6), 2022.</p>
<p>[15] A. Kumar. Who Gambles in the Stock Market? <i>Journal of Finance</i>, 64(4), 2009.</p>
<p>[16] T. G. Bali, N. Cakici, R. F. Whitelaw. Maxing Out: Stocks as Lotteries and the Cross-Section of Expected Returns. <i>Journal of Financial Economics</i>, 99(2), 2011.</p>
<p>[17] N. Barberis. A Model of Casino Gambling. <i>Management Science</i>, 58(1), 2012.</p>
<p>[18] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. <i>Journal of Artificial Intelligence Research</i>, 16, 2002.</p>
<p>[19] Solana Labs. JSON-RPC API Reference. solana.com/docs (accessed 2026).</p>
<p>[20] RugCheck.xyz. Token Risk Report API. rugcheck.xyz (accessed 2026).</p>
</div>
<p class="small"><b>Reproducibility.</b> Deterministic pipeline, phantom-free simulator, leakage-robust training scripts, and the golden dataset schema are available; all experiments are paper-mode (no real capital).</p>

</body></html>
"""

FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")


def _fig(name, num, cap, w=12.2):
    # xhtml2pdf ignores % width for <img>; use absolute cm so it fits A4 content (~17.4cm) safely.
    p = os.path.join(FIGS, name).replace("\\", "/")
    return (f'<div style="text-align:center; margin:7px 0 2px 0">'
            f'<img src="{p}" style="width:{w}cm"/></div>'
            f'<div class="cap" style="text-align:center">Figure {num}: {cap}</div>')


HTML = HTML.replace("__FIG1__", _fig(
    "fig1_tail.png", 1,
    "Peak-multiple distribution (log scale). The fat tail the convex thesis relies on is absent: only 1.7% reach ≥5×, max 16.5×."))
HTML = HTML.replace("__FIG2__", _fig(
    "fig2_exit.png", 2,
    "Expectancy of exit strategies on the rich universe (always-buy). Removing the take-profit cap does not escape negative expectancy."))
HTML = HTML.replace("__FIG3__", _fig(
    "fig3_illiq.png", 3,
    "Headline mechanism: realizable PnL is bounded by pool liquidity, so a longer hold cannot extract a larger gain regardless of how far price runs."))
HTML = HTML.replace("__FIG4__", _fig(
    "fig4_oos.png", 4,
    "Out-of-sample selection with bootstrap 95% CI. The scorer improves on baselines but its interval spans zero — no clean edge."))

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PAPER.pdf")
with open(OUT, "wb") as f:
    res = pisa.CreatePDF(HTML, dest=f, encoding="utf-8")
print("PDF error" if res.err else "PDF OK -> " + OUT)
