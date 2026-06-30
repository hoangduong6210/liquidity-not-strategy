#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train_scorer_rich.py — train the 26-RICH-feature selection scorer, LEAKAGE-ROBUST.

Mục tiêu: kiểm xem feature GIÀU (>=20 key, build_entry_features) có lật được "no clean edge"
của bản 10-slim không. KHÔNG lặp lại lỗi τ-on-test.

Quy trình nghiêm:
  - Universe = record RICH (>=20 features) từ watch_outcomes + trades.
  - Label y=1 iff replay_pnl(rec) > 0 (phantom-free simulator offline_eval).
  - Feature = ENTRY-time 26-rich ONLY (loại outcome/max_mult/path).
  - Split THỜI GIAN 3-way: train 60% (cũ) / val 20% (chọn τ) / test 20% (CHẠM 1 LẦN cuối).
  - Impute = median TRAIN; scale = fit TRAIN.
  - Model = L1-logistic (mạnh reg) + HistGB; chọn theo VAL EV.
  - τ chọn trên VAL. Test eval + BOOTSTRAP CI per-trade PnL (CI cắt 0 = no edge).
  - Baselines always_true/sentinel_proxy trên CÙNG test.
READ-ONLY golden. No bus writes. No commit.
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from research.offline_eval import (
    load_ts_by_mint, load_trades_by_mint, replay_pnl, evaluate_policy,
    build_features, RISK_USD, RAW_CFG, WATCH_PATH, TRADES_PATH,
)

RICH_MIN = 20
SEED = 12345  # cố định (Math.random bị cấm trong workflow; ở đây script thường nên OK, vẫn fix cho repro)

# ---- numeric/bool features (ENTRY-time only; KHÔNG có outcome/max_mult/path) ----
NUM_FEATS = [
    "lp_locked_pct", "dev_hold_pct", "total_holders", "insider_hold_pct", "rugcheck_score",
    "buys_5m", "sells_5m", "volume_5m_usd", "top10_holder_pct", "insiders_detected",
    "liquidity_usd", "market_cap_usd", "age_minutes", "turnover_5m",
    "price_change_m5", "buys_1h", "sells_1h", "volume_1h_usd", "fdv_usd", "boosts_active",
]
BOOL_FEATS = ["has_socials", "has_website"]


def load_jsonl(p):
    out = []
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
    return out


def is_rich(r):
    f = r.get("features")
    return isinstance(f, dict) and len(f) >= RICH_MIN


def get_ts(r):
    for k in ("first_ts", "open_ts", "ts", "closed_ts", "last_ts"):
        v = r.get(k)
        if v:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def featurize(f: dict) -> dict:
    f = f or {}
    row = {}
    for k in NUM_FEATS:
        v = f.get(k)
        try:
            row[k] = float(v) if v is not None else np.nan
        except Exception:
            row[k] = np.nan
    for k in BOOL_FEATS:
        row[k] = 1.0 if f.get(k) else 0.0
    rf = f.get("risk_flags") or []
    row["n_risk_flags"] = float(len(rf)) if isinstance(rf, (list, tuple)) else 0.0
    row["has_labels"] = 1.0 if (f.get("labels")) else 0.0
    ch = str(f.get("chain") or "solana").lower()
    row["chain_bsc"] = 1.0 if "bsc" in ch else 0.0
    row["chain_sol"] = 1.0 if ch in ("solana", "sol") else 0.0
    # derived (non-leak)
    b5 = max(0.0, row.get("buys_5m", 0.0) or 0.0)
    s5 = max(1.0, row.get("sells_5m", 0.0) or 0.0)
    row["buy_sell_ratio_5m"] = b5 / s5
    h = max(1.0, row.get("total_holders", 0.0) or 0.0)
    row["vol_per_holder"] = (row.get("volume_5m_usd", 0.0) or 0.0) / h
    row["log_liq"] = math.log1p(max(0.0, row.get("liquidity_usd", 0.0) or 0.0))
    row["log_vol5"] = math.log1p(max(0.0, row.get("volume_5m_usd", 0.0) or 0.0))
    row["log_fdv"] = math.log1p(max(0.0, row.get("fdv_usd", 0.0) or 0.0))
    # === FREE derived ratios (#3) — computed from existing logged fields (no backfill needed) ===
    _age = max(1.0, float(f.get("age_minutes") or 0.0))
    _h = max(1.0, float(f.get("total_holders") or 0.0))
    row["holders_per_min"] = float(f.get("total_holders") or 0.0) / _age
    row["buys_per_holder"] = float(f.get("buys_5m") or 0.0) / _h
    _lq = float(f.get("liquidity_usd") or 0.0)
    row["mcap_to_liq"] = (float(f.get("market_cap_usd") or 0.0) / _lq) if _lq > 0 else -1.0
    # deployer-rep + t0 features are default/unknown in historical golden -> omitted here;
    # they enter the model only after forward accumulation + (for t0) the RPC backfill.
    return row


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        HAS_HGB = True
    except Exception:
        HAS_HGB = False

    rng = np.random.RandomState(SEED)

    wo = load_jsonl(WATCH_PATH)
    tr = load_jsonl(TRADES_PATH)
    rich = [r for r in wo if is_rich(r)] + [r for r in tr if is_rich(r)]
    rich.sort(key=get_ts)
    n = len(rich)
    print(f"[data] rich universe = {n} (watch {sum(1 for r in wo if is_rich(r))} + trades {sum(1 for r in tr if is_rich(r))})")
    if n < 60:
        print("ABORT: rich universe too small (<60).")
        return

    ts_by = load_ts_by_mint()
    trades_by = load_trades_by_mint()

    # labels via phantom-free replay
    labels = []
    for r in rich:
        pnl = replay_pnl(r, ts_by, risk_usd=RISK_USD, cfg=RAW_CFG)
        labels.append(1 if pnl > 0 else 0)
    labels = np.array(labels)
    pos_rate = labels.mean()
    print(f"[label] replay-profitable pos = {labels.sum()}/{n} ({pos_rate*100:.1f}%)")

    # temporal 3-way split
    i_tr = int(n * 0.60)
    i_val = int(n * 0.80)
    idx_tr = list(range(0, i_tr))
    idx_val = list(range(i_tr, i_val))
    idx_te = list(range(i_val, n))
    print(f"[split] train={len(idx_tr)} val={len(idx_val)} test={len(idx_te)} (temporal, no shuffle)")
    print(f"        pos rate: train={labels[idx_tr].mean()*100:.0f}% val={labels[idx_val].mean()*100:.0f}% test={labels[idx_te].mean()*100:.0f}%")

    # build matrices
    rows_all = [featurize(rich[i]["features"]) for i in range(n)]
    FEAT_COLS = sorted(rows_all[0].keys())

    def to_X(idx):
        return np.array([[rows_all[i].get(c, np.nan) for c in FEAT_COLS] for i in idx], dtype=float)

    Xtr, Xval, Xte = to_X(idx_tr), to_X(idx_val), to_X(idx_te)
    ytr, yval, yte = labels[idx_tr], labels[idx_val], labels[idx_te]

    # impute train medians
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

    # models
    models = {}
    lr = LogisticRegression(penalty="l1", C=0.05, solver="liblinear", class_weight="balanced", max_iter=2000)
    lr.fit(Xtr_s, ytr)
    models["L1-logistic"] = ("scaled", lr)
    if HAS_HGB:
        hgb = HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05,
                                             l2_regularization=1.0, min_samples_leaf=15, random_state=SEED)
        hgb.fit(Xtr, ytr)  # tree: raw (no scale)
        models["HistGB"] = ("raw", hgb)

    # helper: proba for an index set given model
    def proba(model_kind_model, which):
        kind, model = model_kind_model
        X = {"train": (Xtr_s if kind == "scaled" else Xtr),
             "val": (Xval_s if kind == "scaled" else Xval),
             "test": (Xte_s if kind == "scaled" else Xte)}[which]
        return model.predict_proba(X)[:, 1]

    # per-rec replay pnl (cache for the splits)
    def pnls_for(idx):
        return np.array([replay_pnl(rich[i], ts_by, risk_usd=RISK_USD, cfg=RAW_CFG) for i in idx])
    pnl_val = pnls_for(idx_val)
    pnl_te = pnls_for(idx_te)

    def ev_at(scores, pnls, tau, min_taken=1):
        take = scores >= tau
        nt = int(take.sum())
        if nt < min_taken:
            return None
        return float(pnls[take].mean()), nt, take

    # choose model + tau on VAL (max EV, require >=3 taken)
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
        print("ABORT: no (model,tau) took >=3 on val.")
        return
    print(f"[select] model={best['name']} tau={best['tau']} | VAL ev={best['val_ev']:+.3f} n_taken={best['val_n']}")

    # ===== FINAL: untouched TEST =====
    sc_te = proba(best["mk"], "test")
    take_te = sc_te >= best["tau"]
    nt = int(take_te.sum())
    taken_pnls = pnl_te[take_te]
    test_ev = float(taken_pnls.mean()) if nt else 0.0
    rug_idx = [i for k, i in enumerate(idx_te) if take_te[k] and str(rich[i].get("outcome", "")).lower() == "rug"]
    rug_taken = (len(rug_idx) / nt * 100.0) if nt else 0.0
    win_taken = (float((taken_pnls > 0).mean()) * 100.0) if nt else 0.0

    # bootstrap CI on test taken per-trade pnl
    if nt >= 2:
        boots = np.array([taken_pnls[rng.randint(0, nt, nt)].mean() for _ in range(3000)])
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    else:
        ci_lo = ci_hi = test_ev

    # baselines on SAME test universe (full test recs)
    test_recs = [rich[i] for i in idx_te]
    res_all = evaluate_policy(lambda f: True, risk_usd=RISK_USD, recs=test_recs, ts_by=ts_by, trades_by=trades_by, cfg=RAW_CFG)
    def sentinel_pass(rec):
        rr = rec.get("reject_reasons")
        return rr is None or (isinstance(rr, (list, tuple)) and len(rr) == 0)
    sent_recs = [r for r in test_recs if sentinel_pass(r)]
    sent_pnls = np.array([replay_pnl(r, ts_by, risk_usd=RISK_USD, cfg=RAW_CFG) for r in sent_recs]) if sent_recs else np.array([])
    sent_ev = float(sent_pnls.mean()) if len(sent_pnls) else 0.0

    max_trade = float(taken_pnls.max()) if nt else 0.0
    sanity = max_trade <= 5.0001

    verdict_edge = (ci_lo > 0)  # CI strictly above 0 = clean edge
    print("\n========== RICH SCORER — TEST (untouched) ==========")
    print(f"model={best['name']} tau={best['tau']}")
    print(f"scorer   : n_taken={nt}/{len(idx_te)}  EV={test_ev:+.3f}  CI95=[{ci_lo:+.3f}, {ci_hi:+.3f}]  rug%={rug_taken:.0f}  win%={win_taken:.0f}  max_trade={max_trade:+.2f}")
    print(f"always   : n={res_all['n_taken']}  EV={res_all['ev_per_trade']:+.3f}  rug%={res_all['rug_rate_taken']:.0f}")
    print(f"sentinel : n={len(sent_pnls)}  EV={sent_ev:+.3f}")
    print(f"SANITY max_trade<=+5: {'PASS' if sanity else 'FAIL'}")
    print(f"VERDICT: {'CLEAN EDGE (CI>0)' if verdict_edge else 'NO clean edge (CI spans/below 0)'}")

    # top features (L1 coef) if logistic chosen
    top = []
    if best["name"] == "L1-logistic":
        coefs = sorted(zip(FEAT_COLS, lr.coef_[0]), key=lambda kv: abs(kv[1]), reverse=True)
        top = [(c, round(float(w), 4)) for c, w in coefs if abs(w) > 1e-6][:12]
        print("top L1 features:", top)

    # write report
    rep = os.path.join(HERE, "ml_scorer_rich_report.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write("# RICH (26-feature) Selection Scorer — Report\n\n")
        f.write(f"Universe rich(>=20 feat) = **{n}** | label replay-profitable = {labels.sum()}/{n} ({pos_rate*100:.1f}%)\n\n")
        f.write(f"Temporal split: train {len(idx_tr)} / val {len(idx_val)} / test {len(idx_te)} (no shuffle).\n\n")
        f.write(f"Selected: **{best['name']}** tau={best['tau']} (VAL ev={best['val_ev']:+.3f}, n={best['val_n']}).\n\n")
        f.write("## TEST (untouched)\n\n")
        f.write(f"| policy | n_taken | EV/trade | CI95 | rug% | win% |\n|---|---|---|---|---|---|\n")
        f.write(f"| scorer | {nt}/{len(idx_te)} | {test_ev:+.3f} | [{ci_lo:+.3f}, {ci_hi:+.3f}] | {rug_taken:.0f} | {win_taken:.0f} |\n")
        f.write(f"| always_true | {res_all['n_taken']} | {res_all['ev_per_trade']:+.3f} | — | {res_all['rug_rate_taken']:.0f} | — |\n")
        f.write(f"| sentinel_proxy | {len(sent_pnls)} | {sent_ev:+.3f} | — | — | — |\n\n")
        f.write(f"**SANITY** max_trade={max_trade:+.2f} (<=+5 limit): {'PASS' if sanity else 'FAIL'}\n\n")
        f.write(f"**VERDICT: {'CLEAN EDGE (bootstrap CI strictly > 0)' if verdict_edge else 'NO clean out-of-sample edge (CI spans or below 0)'}**\n\n")
        if top:
            f.write("Top L1 features: " + ", ".join(f"`{c}`={w:+}" for c, w in top) + "\n\n")
        f.write("Honest: thin N (runner small). Even at threshold, treat as preliminary; HR-2 gate before any SENTINEL wiring.\n")
    print(f"\nreport -> {rep}")

    # save artifact (NO engine wiring)
    try:
        import joblib
        art = {
            "model_type": best["name"], "tau": best["tau"], "feat_cols": FEAT_COLS,
            "medians": med.tolist(), "scaler": scaler if best["mk"][0] == "scaled" else None,
            "model": best["mk"][1], "rich_min": RICH_MIN,
        }
        joblib.dump(art, os.path.join(ROOT, "src", "scorer_rich.joblib"))
        print("artifact -> src/scorer_rich.joblib")
    except Exception as e:
        print("artifact save skipped:", e)


if __name__ == "__main__":
    main()
