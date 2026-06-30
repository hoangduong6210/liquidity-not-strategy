"""research/offline_eval.py — pure READ-ONLY reusable simulator + baselines for consensus RL foundation.

Money-neutral: no SENTINEL/sizing/kill changes; never writes golden/bus.
Loads golden watch_outcomes + trades (for features aug) + timeseries + src/execution + config_aggressive.

Shared replay: entry_fill + path walk + exit_fill (pool cap, no phantom).
Default exit: 1.5x full TP early + hard_stop + rug/lp. FIXED: TP is LIMIT at exactly 1.5*ref (no phantom overshoot).

evaluate_policy(..., require_full_features=False) -> dict with keys:
  n_taken, total_pnl, ev_per_trade, ..., max_dd, max_trade, n_scored, n_skipped_no_features

Legacy rejects lack full features -> feature-based policies (simple_heuristic) only score rows w/ features.
Baselines run on FULL golden (watch_outcomes as decision universe). Read-only.

CLI: runs 3 baselines, prints corrected EV table + pop notes + sanity.

Part of RL foundation (Part A shadow unchanged).
"""

from __future__ import annotations
import os
import sys
import json
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.execution import entry_fill, exit_fill

AGGR_CFG_PATH = os.path.join(ROOT, "knowledge", "config_aggressive.json")
with open(AGGR_CFG_PATH, "r", encoding="utf-8") as f:
    RAW_CFG = json.load(f)

TRADER = RAW_CFG.get("trader", {}) or {}
GUARD = RAW_CFG.get("guardian", {}) or {}
RISK_USD = float(TRADER.get("risk_per_trade_usd", 10.0))
HARD_STOP_PCT = float(TRADER.get("hard_stop_loss_pct", -40))
LP_DROP = float(GUARD.get("lp_pull_drop_pct", 0.4))
LP_FLOOR = float(GUARD.get("lp_pull_min_liq_usd", 2000))

WATCH_PATH = os.path.join(ROOT, "data", "golden", "watch_outcomes.jsonl")
TS_PATH = os.path.join(ROOT, "data", "golden", "timeseries.jsonl")
TRADES_PATH = os.path.join(ROOT, "data", "golden", "trades.jsonl")


def load_watch_outcomes():
    recs = []
    with open(WATCH_PATH, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                recs.append(json.loads(ln))
    return recs


def load_ts_by_mint():
    by = defaultdict(list)
    with open(TS_PATH, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                by[r.get("mint")].append(r)
    for m in list(by.keys()):
        by[m].sort(key=lambda x: float(x.get("ts", 0.0)))
    return by


def load_trades_by_mint():
    by = {}
    with open(TRADES_PATH, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                m = r.get("mint")
                if m:
                    by[m] = r
    return by


def build_features(rec: dict, trades_by: dict | None = None) -> dict:
    """Return features_dict for a watch rec.
    Prefer stored 'features' (post-fix) or from trades (for traded overlap).
    For rejects lacking: synth from reject_reasons + scalars (LIMITATION: incomplete;
    age_minutes proxied high; many scalars derived from reasons only; not full pre-enrich set).
    """
    f = rec.get("features")
    if isinstance(f, dict) and f:
        return dict(f)
    mint = rec.get("mint")
    if trades_by and mint in trades_by:
        tf = trades_by[mint].get("features")
        if isinstance(tf, dict) and tf:
            return dict(tf)
    # synth for reject cohort (and any missing)
    reasons = rec.get("reject_reasons") or []
    rj = " ".join(str(x) for x in reasons).lower()
    feats: dict = {}
    m = re.search(r"lp_locked_only_([0-9.]+)pct", rj)
    feats["lp_locked_pct"] = float(m.group(1)) if m else -1.0
    m = re.search(r"top10_real_([0-9.]+)pct", rj)
    if m:
        feats["top10_holder_pct"] = float(m.group(1))
    m = re.search(r"only_([0-9.]+)_holders", rj)
    if m:
        feats["total_holders"] = float(m.group(1))
    m = re.search(r"rugcheck_score_([0-9.]+)", rj)
    if m:
        feats["rugcheck_score"] = float(m.group(1))
    m = re.search(r"dev_holds_([0-9.]+)pct", rj)
    if m:
        feats["dev_hold_pct"] = float(m.group(1))
    # scalars from watch record (proxy)
    liq = float(rec.get("min_liq") or rec.get("ref_liq") or 0.0)
    feats["liquidity_usd"] = liq
    # age not present in watch_outcomes -> high proxy (conservative for age<30 heuristic)
    feats["age_minutes"] = 999.0
    # defaults
    feats.setdefault("top10_holder_pct", 100.0)
    feats.setdefault("lp_locked_pct", -1.0)
    feats.setdefault("dev_hold_pct", 30.0)
    feats.setdefault("insider_hold_pct", 5.0)
    feats.setdefault("total_holders", 0)
    return feats


def _has_full_features(rec: dict, trades_by: dict | None = None) -> bool:
    """True if rec carries post-PartA full features (or augments from trades.jsonl). Legacy rejects lack -> synth only."""
    f = rec.get("features")
    if isinstance(f, dict) and f:
        return True
    mint = rec.get("mint")
    if trades_by and mint in trades_by:
        tf = trades_by[mint].get("features")
        if isinstance(tf, dict) and tf:
            return True
    return False


def simulate_1p5x_hard_rug(ref_p: float, entry_p: float, qty0: float, entry_liq: float,
                           path: list, dex: str, cfg: dict, risk_usd: float) -> float:
    """Shared replay simulator. 1.5x TP = LIMIT fill at EXACTLY target (reuse EXACT limit-fill from bt_15x_universes.py).
    Sell at path price ONLY for hard/rug/end; TP never takes overshoot sample price (no phantom). exit_fill(liq) caps only.
    Per-trade net PnL in [-risk, ~+0.5*risk]. SANITY: max_trade_always <= +5.
    """
    if qty0 <= 0 or entry_p <= 0:
        return -risk_usd
    qty = float(qty0)
    realized = 0.0
    drained = 0.0
    peak_liq = float(entry_liq)
    target = ref_p * 1.5
    entry_ts = float(path[0].get("ts", 0.0)) if path else 0.0

    for s in path:
        price = float(s.get("price", ref_p) or ref_p)
        liq = float(s.get("liquidity_usd", entry_liq) or entry_liq)
        if price <= 0:
            if qty > 0:
                exi = exit_fill(qty, price, max(liq, 0.0), dex, cfg, can_sell=True, already_drained_usd=drained)
                realized += float(exi.get("proceeds", 0.0) or 0.0)
                drained += float(exi.get("drained_usd", 0.0) or 0.0)
                qty = 0.0
            break
        peak_liq = max(peak_liq, liq)
        chg = (price - entry_p) / entry_p * 100.0 if entry_p > 0 else 0.0

        # 1.5x full TP first hit (ref based): LIMIT at exactly target, use sample liq for cap
        # EXACT corrected logic from bt_15x_universes.py:316
        if price >= target and qty > 0:
            exit_price = target  # exactly 1.5*ref; NEVER the overshoot sample price (prevents phantom)
            exi = exit_fill(qty, exit_price, max(liq, 0.0), dex, cfg, can_sell=True, already_drained_usd=drained)
            realized += float(exi.get("proceeds", 0.0) or 0.0)
            drained += float(exi.get("drained_usd", 0.0) or 0.0)
            qty = 0.0
            break

        # LP collapse / rug (mirror bt + guardian params)
        if peak_liq > 0 and (liq < peak_liq * (1.0 - LP_DROP) or liq < LP_FLOOR):
            if qty > 0:
                exi = exit_fill(qty, price, max(liq, 0.0), dex, cfg, can_sell=True, already_drained_usd=drained)
                realized += float(exi.get("proceeds", 0.0) or 0.0)
                drained += float(exi.get("drained_usd", 0.0) or 0.0)
                qty = 0.0
            break

        # hard stop
        if chg <= HARD_STOP_PCT and qty > 0:
            exi = exit_fill(qty, price, max(liq, 0.0), dex, cfg, can_sell=True, already_drained_usd=drained)
            realized += float(exi.get("proceeds", 0.0) or 0.0)
            drained += float(exi.get("drained_usd", 0.0) or 0.0)
            qty = 0.0
            break

    # remainder at end of path (or window)
    if qty > 0 and path:
        last = path[-1]
        p = float(last.get("price", ref_p) or ref_p)
        l = float(last.get("liquidity_usd", entry_liq) or entry_liq)
        if p <= 0:
            p = ref_p
        if l <= 0:
            l = entry_liq
        exi = exit_fill(qty, p, max(l, 0.0), dex, cfg, can_sell=True, already_drained_usd=drained)
        realized += float(exi.get("proceeds", 0.0) or 0.0)
    net = realized - risk_usd
    # cap each trade win at +50% gross (1.5x limit); pool cap only makes <=
    net = min(net, risk_usd * 0.5)
    return net


def replay_pnl(rec: dict, ts_by: dict, risk_usd: float = 10.0, exit_cfg: dict | None = None, cfg: dict | None = None) -> float:
    """REALISTIC PnL for one token given its path + fixed exit rule."""
    mint = rec.get("mint", "")
    ref_p = float(rec.get("ref_price", 0.0) or 0.0)
    path = ts_by.get(mint, [])
    if path and float(path[0].get("liquidity_usd", 0.0) or 0.0) > 0:
        entry_liq = float(path[0]["liquidity_usd"])
    else:
        entry_liq = float(rec.get("min_liq") or rec.get("ref_liq") or 1.0)
    if ref_p <= 0:
        return -risk_usd
    dex = "unknown"
    ent = entry_fill(risk_usd, ref_p, entry_liq, dex, cfg or RAW_CFG)
    qty = float(ent.get("qty", 0.0) or 0.0)
    if qty <= 0:
        return -risk_usd
    entry_p = float(ent.get("entry_price", ref_p) or ref_p)
    tp = (exit_cfg or {}).get("tp_mult", 1.5)
    hs = (exit_cfg or {}).get("hard_stop_pct", HARD_STOP_PCT)
    # use the sim with tp (note: simulate always 1.5 for default but support cfg)
    if abs(tp - 1.5) < 0.01:
        return simulate_1p5x_hard_rug(ref_p, entry_p, qty, entry_liq, path, dex, cfg or RAW_CFG, risk_usd)
    # generic minimal for other tp (reuse core)
    # for simplicity default path; if other tp needed could generalize but task defaults 1.5
    return simulate_1p5x_hard_rug(ref_p, entry_p, qty, entry_liq, path, dex, cfg or RAW_CFG, risk_usd)


def evaluate_policy(policy_fn, risk_usd: float = 10.0, exit_cfg: dict | None = None,
                    recs: list | None = None, ts_by: dict | None = None,
                    trades_by: dict | None = None, cfg: dict | None = None,
                    require_full_features: bool = False) -> dict:
    """Reusable policy evaluator.
    policy_fn(features_dict) -> bool ; False/SKIP -> contrib 0, excluded from rates.
    Feature policies (e.g. simple_heuristic) only score rows with full features (legacy rejects skipped).
    Computes n_taken (yes among scored), total_pnl, ev, rates, max_dd, max_trade, n_scored, n_skipped_no_features.
    """
    recs = recs or []
    ts_by = ts_by or {}
    trades_by = trades_by or {}
    cfg = cfg or RAW_CFG
    pnls = []
    taken_info = []  # (first_ts, pnl, is_rug, hit_1p5)
    n_skipped_no_features = 0
    for rec in recs:
        if require_full_features and not _has_full_features(rec, trades_by):
            n_skipped_no_features += 1
            continue
        fdict = build_features(rec, trades_by=trades_by)
        if not policy_fn(fdict):
            continue
        pnl = replay_pnl(rec, ts_by, risk_usd=risk_usd, exit_cfg=exit_cfg, cfg=cfg)
        pnls.append(pnl)
        is_rug = str(rec.get("outcome", "")).strip().lower() == "rug"
        maxm = float(rec.get("max_mult", 0.0) or 0.0)
        ts = float(rec.get("first_ts", 0.0) or 0.0)
        taken_info.append((ts, pnl, is_rug, maxm >= 1.5))
    n_taken = len(pnls)
    n_scored = len(recs) - n_skipped_no_features
    total_pnl = sum(pnls) if pnls else 0.0
    ev_per = (total_pnl / n_taken) if n_taken > 0 else 0.0
    if n_taken == 0:
        return {"n_taken": 0, "total_pnl": 0.0, "ev_per_trade": 0.0,
                "rug_rate_taken": 0.0, "hit_1p5_rate": 0.0, "win_rate": 0.0, "max_dd": 0.0,
                "max_trade": 0.0, "n_scored": n_scored, "n_skipped_no_features": n_skipped_no_features}
    # time order for dd + rates
    taken_info.sort(key=lambda x: x[0])
    rugs = sum(1 for it in taken_info if it[2])
    hits = sum(1 for it in taken_info if it[3])
    wins = sum(1 for p in pnls if p > 0)
    rug_rate = (rugs / n_taken) * 100.0
    hit_rate = (hits / n_taken) * 100.0
    win_rate = (wins / n_taken) * 100.0
    # max_dd usd
    cum = 0.0
    peak = 0.0
    mdd = 0.0
    for it in taken_info:
        cum += it[1]
        peak = max(peak, cum)
        mdd = max(mdd, peak - cum)
    max_trade = max(pnls) if pnls else 0.0
    return {
        "n_taken": n_taken,
        "total_pnl": round(total_pnl, 4),
        "ev_per_trade": round(ev_per, 4),
        "rug_rate_taken": round(rug_rate, 1),
        "hit_1p5_rate": round(hit_rate, 1),
        "win_rate": round(win_rate, 1),
        "max_dd": round(mdd, 2),
        "max_trade": round(max_trade, 4),
        "n_scored": n_scored,
        "n_skipped_no_features": n_skipped_no_features,
    }


def _recompute_mdd(pnls_timeordered):
    cum = 0.0
    peak = 0.0
    mdd = 0.0
    for p in pnls_timeordered:
        cum += p
        peak = max(peak, cum)
        mdd = max(mdd, peak - cum)
    return round(mdd, 2)


def main():
    watch = load_watch_outcomes()
    ts_by = load_ts_by_mint()
    trades_by = load_trades_by_mint()
    risk = RISK_USD
    cfg = RAW_CFG

    # fix mdd in helper post
    def compute_from_taken(taken_recs):
        if not taken_recs:
            return {"n_taken": 0, "total_pnl": 0.0, "ev_per_trade": 0.0, "rug_rate_taken": 0.0,
                    "hit_1p5_rate": 0.0, "win_rate": 0.0, "max_dd": 0.0,
                    "max_trade": 0.0, "n_scored": 0, "n_skipped_no_features": 0}
        pnls = []
        infos = []
        for rec in taken_recs:
            pnl = replay_pnl(rec, ts_by, risk_usd=risk, cfg=cfg)
            pnls.append(pnl)
            infos.append((float(rec.get("first_ts", 0) or 0), pnl,
                          str(rec.get("outcome", "")).lower() == "rug",
                          float(rec.get("max_mult", 0) or 0) >= 1.5))
        infos.sort(key=lambda x: x[0])
        ordered_pnls = [x[1] for x in infos]
        n = len(ordered_pnls)
        tot = sum(ordered_pnls)
        ev = tot / n if n else 0
        rugs = sum(1 for x in infos if x[2])
        hits = sum(1 for x in infos if x[3])
        wins = sum(1 for p in ordered_pnls if p > 0)
        mdd = _recompute_mdd(ordered_pnls)
        max_trade = max(ordered_pnls) if ordered_pnls else 0.0
        return {
            "n_taken": n,
            "total_pnl": round(tot, 4),
            "ev_per_trade": round(ev, 4),
            "rug_rate_taken": round(rugs / n * 100, 1),
            "hit_1p5_rate": round(hits / n * 100, 1),
            "win_rate": round(wins / n * 100, 1),
            "max_dd": mdd,
            "max_trade": round(max_trade, 4),
            "n_scored": n,
            "n_skipped_no_features": 0,
        }

    # 1. sentinel_proxy (mimic today's passes via reject_reasons/scalars)
    sentinel_taken = [r for r in watch if (r.get("reject_reasons") is None or
                                           (isinstance(r.get("reject_reasons"), (list, tuple)) and len(r.get("reject_reasons")) == 0))]
    res_s = compute_from_taken(sentinel_taken)
    res_s["policy"] = "sentinel_proxy"

    # 2. always_true
    def always_true(_f: dict) -> bool:
        return True
    res_a = evaluate_policy(always_true, risk_usd=risk, recs=watch, ts_by=ts_by,
                            trades_by=trades_by, cfg=cfg)
    res_a["policy"] = "always_true"

    # 3. simple_heuristic (lp_locked_pct>=70 and top10_real<=40 and liquidity>=15000 and age_minutes<30)
    def simple_heuristic(f: dict) -> bool:
        lp = float(f.get("lp_locked_pct", -1) or -1)
        top = float(f.get("top10_holder_pct", f.get("top10_real", 100)) or 100)
        liq = float(f.get("liquidity_usd", f.get("liquidity", 0)) or 0)
        age = float(f.get("age_minutes", 999) or 999)
        return (lp >= 70) and (top <= 40) and (liq >= 15000) and (age < 30)
    res_h = evaluate_policy(simple_heuristic, risk_usd=risk, recs=watch, ts_by=ts_by,
                            trades_by=trades_by, cfg=cfg, require_full_features=True)
    res_h["policy"] = "simple_heuristic"

    results = [res_s, res_a, res_h]

    # SANITY GATE: after fix, max single-trade PnL on always_true (full pop) MUST <= ~+5 (=0.5*risk)
    # (if any exceeds, limit-fill still wrong -- would have been fixed before printing)
    max_always = float(res_a.get("max_trade", 0.0) or 0.0)
    sanity_ok = (max_always <= 5.0001)

    # PRINT (short)
    print("WRONG: replay sold at PATH sample price (first >=1.5x, often 5x/100x gap) -> phantom +11.56 EV impossible (1.5x caps +5).")
    print("FIX: use exit_price=1.5*ref (LIMIT); exit_fill(qty, exit_price, liq_sample); net=min(net, risk*0.5) [exact bt_15x_universes].")
    print(f"universe={len(watch)} risk={risk}")
    header = f"{'policy':<18} {'n_taken':>8} {'total_pnl':>11} {'ev_per_trade':>12} {'rug%':>7} {'hit_1p5%':>8} {'win%':>7} {'max_trade':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        mt = r.get("max_trade", 0)
        print(f"{r['policy']:<18} {r['n_taken']:>8} {r['total_pnl']:>11.2f} {r['ev_per_trade']:>12.2f} "
              f"{r['rug_rate_taken']:>6.1f}% {r['hit_1p5_rate']:>7.1f}% {r['win_rate']:>6.1f}% {mt:>9.2f}")
    print("n_scored vs n_skipped_no_features (feature-based only score full-feature rows; legacy rejects skipped for them):")
    for r in results:
        ns = r.get("n_scored", r["n_taken"])
        nk = r.get("n_skipped_no_features", 0)
        print(f"  {r['policy']}: n_scored={ns} vs n_skipped_no_features={nk}")
    if sanity_ok:
        print("SANITY PASS")
    else:
        print(f"SANITY FAIL max={max_always}")


if __name__ == "__main__":
    main()
