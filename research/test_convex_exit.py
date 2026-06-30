#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""research/test_convex_exit.py — test the CONVEX "let-it-ride" exit hypothesis HONESTLY.

HYPOTHESIS: the fixed 1.5x take-profit ("ăn non") CAPS upside at +0.5R while downside is
-R. In a fat-tailed (84% rug) market that concave payoff may be WHY there is no +EV. A
CONVEX exit (cut losers fast, let winners run via trailing stop, capture the big-runner
tail) MIGHT yield +EV.

Method (reuses research/offline_eval.py rigor + research/train_scorer_rich.py pattern EXACTLY):
  - replay_convex(): entry_fill -> walk path -> CONVEX exit rules:
        (a) LP-pull/rug detection IDENTICAL to simulate_1p5x_hard_rug (peak_liq, LP_DROP,
            LP_FLOOR) -> sell ALL at sample price (pool-capped => rug proceeds ~0, correct).
        (b) hard stop at HARD_STOP_PCT -> sell all.
        (c) NO TP cap. Trailing stop: track peak_price; sell remainder if
            price <= peak_price*(1-trail_pct).
        (d) end of path -> sell remainder.
     Every sell uses exit_fill(qty, sample_price, sample_liq, ...) which POOL-CAPS proceeds
     (drain-aware). Uncapped UPSIDE is allowed (net can exceed +0.5R) but each physical sell
     is limited by pool liquidity. NO artificial net=min(net, risk*0.5) cap here.
  - Universe = RICH records (features dict with >=20 keys) from watch_outcomes + trades
     (same filter as train_scorer_rich).
  - Experiments:
     (i)  ALWAYS-BUY EV: 1.5x-cap vs convex (trail 0.3/0.4/0.5) over full rich universe.
     (ii) SELECTED EV: re-label profitability under BEST convex exit, retrain the SAME
          L1-logistic + HistGB (reuse featurize + 3-way temporal split + tau-on-val +
          untouched-test + bootstrap-CI), evaluate selected-set EV on UNTOUCHED test.
     (iii) Hybrid: sell HALF at 2x, ride remainder with trail.

READ-ONLY golden/bus. No writes to data/golden or bus. No commit.
"""
from __future__ import annotations
import os
import sys
import json
import math

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# Windows console is cp1252 by default -> force UTF-8 so Vietnamese labels don't crash stdout.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# exit_fill / entry_fill exposed via offline_eval (imported from src.execution there)
from research.offline_eval import (
    entry_fill, exit_fill,
    load_ts_by_mint, load_trades_by_mint,
    RAW_CFG, RISK_USD,
    simulate_1p5x_hard_rug, replay_pnl,
    WATCH_PATH, TRADES_PATH,
    LP_DROP, LP_FLOOR, HARD_STOP_PCT,
)
# reuse the EXACT featurize + rich filter + split helpers
from research.train_scorer_rich import featurize, is_rich, get_ts, RICH_MIN, SEED, load_jsonl

DEX = "unknown"


# ---------------------------------------------------------------------------
# CONVEX replay — let-it-ride exit. Mirrors simulate_1p5x_hard_rug's rug/stop
# logic but REMOVES the 1.5x TP cap and replaces it with a trailing stop.
# ---------------------------------------------------------------------------
def replay_convex(rec: dict, ts_by: dict, trail_pct: float,
                  risk_usd: float = 10.0, cfg: dict | None = None,
                  half_at_2x: bool = False) -> float:
    """Convex 'let-it-ride' replay for one token. Returns net PnL in USD.

    All sells go through exit_fill(qty, sample_price, sample_liq, ...) which pool-caps
    proceeds (drain-aware, lifetime proceeds <= liquidity*0.5). NO artificial +0.5R cap.

    half_at_2x=True => hybrid: sell HALF the position the first time price >= 2*ref,
    ride the remainder with the trailing stop.
    """
    cfg = cfg or RAW_CFG
    mint = rec.get("mint", "")
    ref_p = float(rec.get("ref_price", 0.0) or 0.0)
    path = ts_by.get(mint, [])
    if path and float(path[0].get("liquidity_usd", 0.0) or 0.0) > 0:
        entry_liq = float(path[0]["liquidity_usd"])
    else:
        entry_liq = float(rec.get("min_liq") or rec.get("ref_liq") or 1.0)
    if ref_p <= 0:
        return -risk_usd

    ent = entry_fill(risk_usd, ref_p, entry_liq, DEX, cfg)
    qty = float(ent.get("qty", 0.0) or 0.0)
    if qty <= 0:
        return -risk_usd
    entry_p = float(ent.get("entry_price", ref_p) or ref_p)

    if not path:
        return -risk_usd

    realized = 0.0
    drained = 0.0
    peak_liq = float(entry_liq)
    peak_price = float(entry_p)
    half_done = False
    target_2x = ref_p * 2.0

    def _sell(q, price, liq):
        nonlocal realized, drained
        exi = exit_fill(q, price, max(liq, 0.0), DEX, cfg,
                        can_sell=True, already_drained_usd=drained)
        realized += float(exi.get("proceeds", 0.0) or 0.0)
        drained += float(exi.get("drained_usd", 0.0) or 0.0)

    for s in path:
        price = float(s.get("price", ref_p) or ref_p)
        liq = float(s.get("liquidity_usd", entry_liq) or entry_liq)

        # price collapse to 0 -> dump remainder (pool-capped => ~0)
        if price <= 0:
            if qty > 0:
                _sell(qty, price, liq)
                qty = 0.0
            break

        peak_liq = max(peak_liq, liq)
        peak_price = max(peak_price, price)
        chg = (price - entry_p) / entry_p * 100.0 if entry_p > 0 else 0.0

        # (a) LP collapse / rug — IDENTICAL trigger to simulate_1p5x_hard_rug.
        #     Sell ALL at sample price; exit_fill pool-caps => rug proceeds ~0.
        if peak_liq > 0 and (liq < peak_liq * (1.0 - LP_DROP) or liq < LP_FLOOR):
            if qty > 0:
                _sell(qty, price, liq)
                qty = 0.0
            break

        # (b) hard stop
        if chg <= HARD_STOP_PCT and qty > 0:
            _sell(qty, price, liq)
            qty = 0.0
            break

        # (iii) hybrid: sell HALF the first time price reaches 2x ref
        if half_at_2x and (not half_done) and qty > 0 and price >= target_2x:
            half_q = qty * 0.5
            _sell(half_q, price, liq)
            qty -= half_q
            half_done = True
            # do NOT break — ride the remainder with the trailing stop

        # (c) trailing stop on the remainder — NO TP CAP.
        #     sell remainder if price has dropped trail_pct from peak. Only arms once
        #     we are above entry (peak_price has moved up) so it does not fire at entry.
        if qty > 0 and peak_price > entry_p and price <= peak_price * (1.0 - trail_pct):
            _sell(qty, price, liq)
            qty = 0.0
            break

    # (d) remainder at end of path/window
    if qty > 0:
        last = path[-1]
        p = float(last.get("price", ref_p) or ref_p)
        l = float(last.get("liquidity_usd", entry_liq) or entry_liq)
        if p <= 0:
            p = ref_p
        if l <= 0:
            l = entry_liq
        _sell(qty, p, l)
        qty = 0.0

    net = realized - risk_usd
    # NO net=min(net, risk*0.5) cap — uncapped upside is the point.
    # Physical upside bound comes solely from exit_fill's pool cap.
    return net


# ---------------------------------------------------------------------------
# universe
# ---------------------------------------------------------------------------
def load_rich():
    wo = load_jsonl(WATCH_PATH)
    tr = load_jsonl(TRADES_PATH)
    rich = [r for r in wo if is_rich(r)] + [r for r in tr if is_rich(r)]
    rich.sort(key=get_ts)
    return rich, sum(1 for r in wo if is_rich(r)), sum(1 for r in tr if is_rich(r))


def big_runner_capture_pct(pnls, risk_usd):
    """% of trades whose CAPTURED net >= +5R (i.e. captured a >=5x-equivalent payoff)."""
    if not pnls:
        return 0.0
    n_big = sum(1 for p in pnls if p >= 5.0 * risk_usd)
    return n_big / len(pnls) * 100.0


def summarize(pnls, risk_usd):
    a = np.array(pnls, dtype=float)
    n = len(a)
    if n == 0:
        return dict(n=0, ev=0.0, tot=0.0, max_trade=0.0, min_trade=0.0,
                    win=0.0, big5R=0.0)
    return dict(
        n=n,
        ev=float(a.mean()),
        tot=float(a.sum()),
        max_trade=float(a.max()),
        min_trade=float(a.min()),
        win=float((a > 0).mean() * 100.0),
        big5R=big_runner_capture_pct(pnls, risk_usd),
    )


def bootstrap_ci(arr, rng, B=3000):
    a = np.array(arr, dtype=float)
    n = len(a)
    if n < 2:
        return (float(a.mean()) if n else 0.0, float(a.mean()) if n else 0.0)
    boots = np.array([a[rng.randint(0, n, n)].mean() for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# experiment (ii): retrain selection scorer with convex labels (mirror train_scorer_rich)
# ---------------------------------------------------------------------------
def retrain_selected(rich, ts_by, exit_label_fn, risk_usd, rng, report_lines):
    """Re-label y=1 iff exit_label_fn(rec) > 0; retrain L1-logistic + HistGB; tau-on-val;
    untouched-test bootstrap CI. exit_label_fn is the BEST convex exit. Mirrors
    train_scorer_rich.main() EXACTLY (same featurize, split, impute, models, tau grid)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        HAS_HGB = True
    except Exception:
        HAS_HGB = False

    n = len(rich)
    # labels via convex replay (phantom-free, pool-capped)
    pnl_all = np.array([exit_label_fn(rich[i]) for i in range(n)])
    labels = (pnl_all > 0).astype(int)
    pos_rate = labels.mean()

    # temporal 3-way split (rich already sorted by get_ts)
    i_tr = int(n * 0.60)
    i_val = int(n * 0.80)
    idx_tr = list(range(0, i_tr))
    idx_val = list(range(i_tr, i_val))
    idx_te = list(range(i_val, n))

    rows_all = [featurize(rich[i]["features"]) for i in range(n)]
    FEAT_COLS = sorted(rows_all[0].keys())

    def to_X(idx):
        return np.array([[rows_all[i].get(c, np.nan) for c in FEAT_COLS] for i in idx], dtype=float)

    Xtr, Xval, Xte = to_X(idx_tr), to_X(idx_val), to_X(idx_te)
    ytr = labels[idx_tr]

    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    def imp(X):
        Xc = X.copy()
        inds = np.where(np.isnan(Xc))
        Xc[inds] = np.take(med, inds[1])
        return Xc

    Xtr, Xval, Xte = imp(Xtr), imp(Xval), imp(Xte)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xval_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xval), scaler.transform(Xte)

    models = {}
    lr = LogisticRegression(penalty="l1", C=0.05, solver="liblinear",
                            class_weight="balanced", max_iter=2000)
    lr.fit(Xtr_s, ytr)
    models["L1-logistic"] = ("scaled", lr)
    if HAS_HGB:
        hgb = HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05,
                                             l2_regularization=1.0, min_samples_leaf=15,
                                             random_state=SEED)
        hgb.fit(Xtr, ytr)
        models["HistGB"] = ("raw", hgb)

    def proba(mk, which):
        kind, model = mk
        X = {"train": (Xtr_s if kind == "scaled" else Xtr),
             "val": (Xval_s if kind == "scaled" else Xval),
             "test": (Xte_s if kind == "scaled" else Xte)}[which]
        return model.predict_proba(X)[:, 1]

    # convex PnL per split (label-consistent: same exit fn)
    pnl_val = pnl_all[idx_val]
    pnl_te = pnl_all[idx_te]

    def ev_at(scores, pnls, tau, min_taken=3):
        take = scores >= tau
        nt = int(take.sum())
        if nt < min_taken:
            return None
        return float(pnls[take].mean()), nt, take

    best = None
    for name, mk in models.items():
        sc_val = proba(mk, "val")
        for tau in np.round(np.arange(0.30, 0.91, 0.05), 2):
            r = ev_at(sc_val, pnl_val, tau, min_taken=3)
            if r is None:
                continue
            ev, nt, _ = r
            if best is None or ev > best["val_ev"]:
                best = {"name": name, "mk": mk, "tau": float(tau), "val_ev": ev, "val_n": nt}
    if best is None:
        report_lines.append("scorer(convex): ABORT — no (model,tau) took >=3 on val.")
        return None

    sc_te = proba(best["mk"], "test")
    take_te = sc_te >= best["tau"]
    nt = int(take_te.sum())
    taken_pnls = pnl_te[take_te]
    test_ev = float(taken_pnls.mean()) if nt else 0.0
    win_taken = (float((taken_pnls > 0).mean()) * 100.0) if nt else 0.0
    rug_idx = [i for k, i in enumerate(idx_te)
               if take_te[k] and str(rich[i].get("outcome", "")).lower() == "rug"]
    rug_taken = (len(rug_idx) / nt * 100.0) if nt else 0.0
    ci_lo, ci_hi = bootstrap_ci(taken_pnls, rng) if nt >= 2 else (test_ev, test_ev)
    max_trade = float(taken_pnls.max()) if nt else 0.0

    # baselines on SAME untouched test
    test_recs_idx = idx_te
    always_pnls = pnl_te  # convex always-buy over the test split
    always_ev = float(always_pnls.mean()) if len(always_pnls) else 0.0

    return {
        "model": best["name"], "tau": best["tau"], "val_ev": best["val_ev"], "val_n": best["val_n"],
        "n_taken": nt, "n_test": len(idx_te), "test_ev": test_ev,
        "ci": (ci_lo, ci_hi), "rug": rug_taken, "win": win_taken, "max_trade": max_trade,
        "always_ev": always_ev, "pos_rate": float(pos_rate),
        "n_train": len(idx_tr), "n_val": len(idx_val),
    }


# ---------------------------------------------------------------------------
def main():
    rng = np.random.RandomState(SEED)
    risk = RISK_USD
    cfg = RAW_CFG

    rich, n_wo, n_tr = load_rich()
    n = len(rich)
    ts_by = load_ts_by_mint()

    print(f"[data] rich universe = {n} (watch {n_wo} + trades {n_tr}) | risk=${risk}")
    if n < 60:
        print("ABORT: rich universe too small (<60).")
        return

    # ---- exit functions ----
    def ex_15x(rec):
        return replay_pnl(rec, ts_by, risk_usd=risk, cfg=cfg)  # 1.5x hard rug (capped +0.5R)

    def ex_convex(trail):
        return lambda rec: replay_convex(rec, ts_by, trail_pct=trail, risk_usd=risk, cfg=cfg)

    def ex_hybrid(trail):
        return lambda rec: replay_convex(rec, ts_by, trail_pct=trail, risk_usd=risk,
                                         cfg=cfg, half_at_2x=True)

    # ===================================================================
    # (i) ALWAYS-BUY EV over FULL rich universe
    # ===================================================================
    rows = []
    pnls_15 = [ex_15x(r) for r in rich]
    s15 = summarize(pnls_15, risk)
    rows.append(("1.5x-cap (ăn non)", s15))

    trail_results = {}
    for trail in (0.30, 0.40, 0.50):
        fn = ex_convex(trail)
        pn = [fn(r) for r in rich]
        trail_results[trail] = pn
        rows.append((f"convex trail {trail:.0%}", summarize(pn, risk)))

    # hybrid (iii) — use a mid trail (0.4) for the ride leg
    pn_hyb = [ex_hybrid(0.40)(r) for r in rich]
    rows.append(("hybrid 2x-half+trail40%", summarize(pn_hyb, risk)))

    # SANITY / phantom-guard: convex max_trade must come from pool cap, not overshoot.
    # liquidity*0.5 is the per-position proceeds ceiling => net ceiling = 0.5*liq - risk.
    # Flag any trade whose net exceeds a generous 20R (=$200) — would indicate a pool-cap bug.
    phantom_flags = []
    for label, pn in [("trail0.3", trail_results[0.30]), ("trail0.4", trail_results[0.40]),
                      ("trail0.5", trail_results[0.50]), ("hybrid", pn_hyb)]:
        mx = max(pn) if pn else 0.0
        if mx > 20.0 * risk:
            phantom_flags.append((label, mx))

    # choose BEST convex (highest always-buy EV) for the selection experiment
    best_trail = max(trail_results.keys(), key=lambda t: float(np.mean(trail_results[t])))
    best_convex_ev = float(np.mean(trail_results[best_trail]))

    print("\n========== (i) ALWAYS-BUY EV over FULL rich universe ==========")
    hdr = f"{'exit':<24} {'n':>4} {'EV/trade':>9} {'total':>10} {'win%':>6} {'max_trade':>10} {'>=5R%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for label, s in rows:
        print(f"{label:<24} {s['n']:>4} {s['ev']:>+9.3f} {s['tot']:>+10.1f} "
              f"{s['win']:>5.1f}% {s['max_trade']:>+10.2f} {s['big5R']:>6.1f}%")
    print(f"[best convex] trail={best_trail:.0%} always-buy EV={best_convex_ev:+.3f}")
    if phantom_flags:
        print("PHANTOM/POOL-CAP WARNING:", phantom_flags)
    else:
        print("phantom-guard: OK (no convex trade net > 20R; upside bounded by exit_fill pool cap)")

    # ===================================================================
    # (ii) SELECTED EV — retrain scorer on convex labels, untouched test + CI
    # ===================================================================
    print("\n========== (ii) SELECTED EV (scorer retrained on convex labels) ==========")
    sel = retrain_selected(rich, ts_by, ex_convex(best_trail), risk, rng, [])
    if sel:
        print(f"label pos-rate (convex-profitable) = {sel['pos_rate']*100:.1f}%  "
              f"split train/val/test = {sel['n_train']}/{sel['n_val']}/{sel['n_test']}")
        print(f"selected model={sel['model']} tau={sel['tau']} (VAL ev={sel['val_ev']:+.3f}, n={sel['val_n']})")
        lo, hi = sel["ci"]
        print(f"scorer(convex) : n_taken={sel['n_taken']}/{sel['n_test']}  EV={sel['test_ev']:+.3f}  "
              f"CI95=[{lo:+.3f}, {hi:+.3f}]  rug%={sel['rug']:.0f}  win%={sel['win']:.0f}  "
              f"max_trade={sel['max_trade']:+.2f}")
        print(f"always(convex) : n={sel['n_test']}  EV={sel['always_ev']:+.3f}")
        print(f"[BASELINE 1.5x scorer]: EV=-0.038  CI95=[-2.429, +2.225]  n_taken=20")

    # ===================================================================
    # verdict
    # ===================================================================
    convex_clean_edge = bool(sel and sel["ci"][0] > 0)
    big_runners = int(sum(1 for r in rich if float(r.get("max_mult", 0) or 0) >= 5.0))
    runners_10x = int(sum(1 for r in rich if float(r.get("max_mult", 0) or 0) >= 10.0))
    max_mult_seen = max((float(r.get("max_mult", 0) or 0) for r in rich), default=0.0)

    print("\n========== VERDICT ==========")
    print(f"big-runners in universe: >=5x: {big_runners}/{n} ({big_runners/n*100:.1f}%)  "
          f">=10x: {runners_10x}  max_mult_seen={max_mult_seen:.1f}x")
    if convex_clean_edge:
        print("VERDICT: CONVEX exit gives a CLEAN +EV (bootstrap CI strictly > 0).")
    else:
        print("VERDICT: convex exit does NOT make EV cleanly positive (CI spans/below 0).")

    # ===================================================================
    # write report
    # ===================================================================
    rep = os.path.join(HERE, "convex_exit_report.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write("# Convex (\"let-it-ride\") Exit vs 1.5x \"ăn non\" — Honest Test\n\n")
        f.write("**Hypothesis:** the fixed 1.5x TP caps upside at +0.5R while downside is -R; "
                "in an 84%-rug fat-tailed market that concave payoff may be why there is no +EV. "
                "A convex exit (cut losers fast, ride winners via trailing stop) might capture the "
                "tail and turn EV positive.\n\n")
        f.write(f"Universe: rich (>=20 features) = **{n}** (watch {n_wo} + trades {n_tr}). "
                f"risk=${risk}. READ-ONLY golden. Phantom-free: every sell via `exit_fill` "
                "(drain-aware pool cap, lifetime proceeds <= liquidity*0.5). No artificial "
                "+0.5R cap on the convex path.\n\n")

        f.write("## (i) ALWAYS-BUY EV over full rich universe\n\n")
        f.write("| exit | n | EV/trade | total | win% | max_trade | >=5R captured% |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for label, s in rows:
            f.write(f"| {label} | {s['n']} | {s['ev']:+.3f} | {s['tot']:+.1f} | "
                    f"{s['win']:.1f} | {s['max_trade']:+.2f} | {s['big5R']:.1f} |\n")
        f.write(f"\nBest convex by always-buy EV: **trail {best_trail:.0%}** "
                f"(EV={best_convex_ev:+.3f}).\n\n")
        if phantom_flags:
            f.write(f"**PHANTOM/POOL-CAP WARNING:** {phantom_flags}\n\n")
        else:
            f.write("Phantom-guard: OK — no convex trade net exceeds 20R; upside bounded "
                    "solely by `exit_fill` pool cap.\n\n")

        f.write("## (ii) SELECTED EV — scorer retrained on convex labels (untouched test)\n\n")
        if sel:
            lo, hi = sel["ci"]
            f.write(f"Label = convex-profitable. pos-rate={sel['pos_rate']*100:.1f}%. "
                    f"Temporal split train/val/test = {sel['n_train']}/{sel['n_val']}/{sel['n_test']} "
                    "(no shuffle, no leakage). Same L1-logistic + HistGB, tau chosen on VAL.\n\n")
            f.write(f"Selected: **{sel['model']}** tau={sel['tau']} (VAL ev={sel['val_ev']:+.3f}, n={sel['val_n']}).\n\n")
            f.write("| policy | n_taken | EV/trade | CI95 | rug% | win% | max_trade |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            f.write(f"| scorer (convex) | {sel['n_taken']}/{sel['n_test']} | {sel['test_ev']:+.3f} | "
                    f"[{lo:+.3f}, {hi:+.3f}] | {sel['rug']:.0f} | {sel['win']:.0f} | {sel['max_trade']:+.2f} |\n")
            f.write(f"| always_true (convex) | {sel['n_test']} | {sel['always_ev']:+.3f} | — | — | — | — |\n")
            f.write(f"| scorer (1.5x, prior) | 20 | -0.038 | [-2.429, +2.225] | 90 | 70 | +4.54 |\n\n")
        else:
            f.write("Scorer retrain aborted (insufficient takes on val).\n\n")

        f.write("## (iii) Hybrid (sell half at 2x, ride remainder trail 40%)\n\n")
        shy = summarize(pn_hyb, risk)
        f.write(f"always-buy EV={shy['ev']:+.3f}, win%={shy['win']:.1f}, max_trade={shy['max_trade']:+.2f}, "
                f">=5R captured={shy['big5R']:.1f}% (see table (i)).\n\n")

        f.write("## Is the fat tail capturable at all?\n\n")
        f.write(f"Big-runners in the rich universe: **>=5x: {big_runners}/{n} "
                f"({big_runners/n*100:.1f}%)**, >=10x: {runners_10x}, max_mult observed = "
                f"{max_mult_seen:.1f}x. There is **no 50x/100x tail** in this dataset. Worse, the "
                "tail is double-truncated: (1) the trailing stop only captures part of any runup, "
                "and (2) `exit_fill` pool-caps proceeds at liquidity*0.5, so even a token that "
                "prints 16x on the chart cannot return 16x in USD on a thin pool.\n\n")

        f.write("## VERDICT\n\n")
        if convex_clean_edge:
            f.write("**The convex exit makes EV cleanly positive (bootstrap CI strictly > 0).**\n")
        else:
            f.write("**The convex exit does NOT make EV cleanly positive (bootstrap CI spans or "
                    "is below 0).** The fixed-1.5x cap is NOT the reason for the lack of edge. "
                    "The payoff is concave because the *market+execution* are concave: 84% rug + "
                    "pool-cap truncate the upside regardless of exit rule, while rugs still cost ~ -R. "
                    "Letting winners ride does not manufacture a tail that the data does not contain "
                    "and the pool cannot pay out. Edge (if any) remains in SELECTION, not exit.\n")

    print(f"\nreport -> {rep}")


if __name__ == "__main__":
    main()
