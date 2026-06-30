"""EXECUTION — mô hình slippage / price-impact CPMM (thuần hàm, tất định).

Hiện thực spec `research/slippage_model.md`. Mọi hàm ở đây là PURE FUNCTION:
cùng input -> cùng output, không I/O, không trạng thái -> dễ unit-test.

Mô hình CPMM (constant-product x*y=k), xấp xỉ quote-side `y ≈ L/2`:

  slip_frac(S, L) = S / (L/2 + S)        # bounded [0,1), monotone tăng theo S, giảm theo L

ENTRY (mua): giá hiệu dụng CAO hơn mid (impact + swap fee), trừ fixed fee USD/lệnh.
EXIT  (bán): proceeds THẤP hơn mid (impact + swap fee), trừ fixed fee, và
             KHÔNG BAO GIỜ rút ra nhiều hơn pool chứa (chặn trần theo thanh khoản) —
             đây là cái giết PnL triệu-đô của winner pump ảo.

PAPER dùng xấp xỉ L/2. LIVE thay bằng Jupiter Quote API (priceImpactPct thật) — interface
`entry_fill/exit_fill` giữ nguyên để tái dùng.
"""
from __future__ import annotations
from typing import Any, Dict, Tuple


# --------------------------------------------------------------------------
# Tham số mặc định (nếu config thiếu khối execution). Khớp spec mục 4.
# --------------------------------------------------------------------------
_DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "pool_fee_pct_default": 0.30,
    "pool_fee_pct_by_dex": {
        "raydium": 0.25,
        "pumpfun": 1.00,
        "pumpswap": 1.00,
        "meteora": 0.30,
        "unknown": 0.50,
    },
    "sol_price_usd": 150,
    "base_fee_sol": 0.000005,
    "priority_fee_sol": 0.0008,
    "priority_fee_sol_congested": 0.01,
    "liquidity_half_factor": 0.5,
    "max_entry_slippage_pct": 4.0,
    "max_roundtrip_cost_pct": 12.0,
    "min_trade_usd": 5.0,
    "liquidity_aware_sizing": True,
    "tail_pool_fraction_warn": 0.5,
    # === C3: slip-BÁN ước lượng ĐỘC LẬP trong viability filter ===
    # Lúc EXIT pool thường CẠN hơn lúc entry (giá bơm -> nhiều người thoát, LP có thể
    # bị rút bớt). Viability filter giả định thanh khoản lúc bán = L * exit_liq_factor
    # (<1 => bảo thủ) và bán toàn bộ vị thế notional ~ size_usd. Slip-bán tính trên
    # nửa-pool cạn hơn này => round-trip cost phản ánh đúng kịch bản exit xấu.
    "exit_liq_factor": 0.6,
}


def get_exec_cfg(cfg: Dict[str, Any] | None) -> Dict[str, Any]:
    """Trộn khối `execution` của config với mặc định (mặc định bù field thiếu)."""
    ex = dict(_DEFAULTS)
    if cfg:
        user = cfg.get("execution") if isinstance(cfg, dict) else None
        if isinstance(user, dict):
            for k, v in user.items():
                if k == "_comment":
                    continue
                ex[k] = v
    return ex


def pool_fee_pct(dex: str, ex: Dict[str, Any]) -> float:
    """Phí swap (%) theo DEX. Mặc định -> pool_fee_pct_default."""
    table = ex.get("pool_fee_pct_by_dex") or {}
    key = (dex or "unknown").strip().lower()
    if key in table:
        return float(table[key])
    return float(ex.get("pool_fee_pct_default", 0.50))


def fixed_fee_usd(ex: Dict[str, Any], congested: bool = False) -> float:
    """Phí cố định USD/lệnh = (base + priority) * giá SOL. KHÔNG phụ thuộc size.

    Với size nhỏ ($20) khi mạng nghẽn, đây là chi phí lớn nhất (spec mục 1.3)."""
    base = float(ex.get("base_fee_sol", 0.000005))
    prio_key = "priority_fee_sol_congested" if congested else "priority_fee_sol"
    prio = float(ex.get(prio_key, 0.0008))
    return (base + prio) * float(ex.get("sol_price_usd", 150))


def slippage_frac(size_usd: float, liquidity_usd: float, ex: Dict[str, Any] | None = None) -> float:
    """slip = S / (half + S), half = liquidity_half_factor * L. Bounded [0,1), monotone.

    - tăng theo size_usd, giảm theo liquidity_usd.
    - S=0  -> 0 ; S>>half -> ->1 (an toàn số học, không vượt 100%).
    """
    hf = 0.5
    if ex is not None:
        hf = float(ex.get("liquidity_half_factor", 0.5))
    half = max(liquidity_usd * hf, 1e-9)
    s = max(size_usd, 0.0)
    return s / (half + s)


# --------------------------------------------------------------------------
# ENTRY fill — spec mục 1.4
# --------------------------------------------------------------------------
def entry_fill(size_usd: float, price_mid: float, liquidity_usd: float,
               dex: str, cfg: Dict[str, Any] | None,
               congested: bool = False) -> Dict[str, Any]:
    """Mua `size_usd` USD ở mid `price_mid` trên pool `liquidity_usd`.

    Trả dict: entry_price (giá vốn thực/token, ĐÃ gồm impact+fee), qty (token nhận),
    slip_frac, fee_swap_frac, fee_fixed_usd, effective_price (giá mỗi token trước fixed-fee).

    qty bị fixed-fee bào -> entry_price (= size/qty) cao hơn effective_price.
    """
    ex = get_exec_cfg(cfg)
    if price_mid <= 0 or size_usd <= 0:
        return {"entry_price": price_mid, "qty": 0.0, "slip_frac": 0.0,
                "fee_swap_frac": 0.0, "fee_fixed_usd": 0.0,
                "effective_price": price_mid}

    slip = slippage_frac(size_usd, liquidity_usd, ex)
    fee_swap = pool_fee_pct(dex, ex) / 100.0
    fee_fixed = fixed_fee_usd(ex, congested)

    # giá hiệu dụng mỗi token (cao hơn mid vì impact + swap fee)
    p_eff = price_mid * (1.0 + slip) * (1.0 + fee_swap)
    # USD thực vào pool sau khi trừ phí mạng cố định
    usd_in = max(size_usd - fee_fixed, 0.0)
    qty = usd_in / p_eff if p_eff > 0 else 0.0
    # giá vốn booked = tổng chi (size) / token nhận => gồm MỌI cost
    entry_price = (size_usd / qty) if qty > 0 else p_eff

    return {
        "entry_price": entry_price,
        "qty": qty,
        "slip_frac": slip,
        "fee_swap_frac": fee_swap,
        "fee_fixed_usd": fee_fixed,
        "effective_price": p_eff,
    }


# --------------------------------------------------------------------------
# EXIT fill — spec mục 1.5 + mục 2 (rug/honeypot)
# --------------------------------------------------------------------------
def exit_fill(qty: float, price_mid: float, liquidity_usd: float,
              dex: str, cfg: Dict[str, Any] | None,
              can_sell: bool = True, congested: bool = False,
              already_drained_usd: float = 0.0) -> Dict[str, Any]:
    """Bán `qty` token ở mid `price_mid` trên pool `liquidity_usd` HIỆN TẠI.

    Trả dict: proceeds, slip_frac, exit_price, drained_usd (USD rút khỏi pool lệnh này).

    Chốt vật lý quan trọng:
      - can_sell=False  -> proceeds=0 (honeypot, không thoát được) [spec 2.3].
      - proceeds CHẶN TRẦN theo phần pool CÒN LẠI = (half - already_drained_usd).
        `already_drained_usd` là tổng USD các lệnh SELL trước trong CÙNG vị thế đã rút.
        => TỔNG proceeds vòng đời ≤ half (không phải N×half). Vá R1 (risk-auditor VETO).
      - slip tính trên RESERVE CÒN LẠI (half - drained): pool cạn dần -> slip tăng
        -> proceeds các lệnh sau ->0 (đúng vật lý CPMM drain: bạn là người bán cuối).
      - pool rỗng / giá None -> slip~100% -> proceeds~0 tự nhiên [spec 2.1/2.2].
    """
    ex = get_exec_cfg(cfg)
    if not can_sell:
        return {"proceeds": 0.0, "slip_frac": 1.0, "exit_price": 0.0,
                "drained_usd": 0.0, "reason": "honeypot_cannot_exit"}
    if qty <= 0 or price_mid <= 0:
        return {"proceeds": 0.0, "slip_frac": 0.0, "exit_price": 0.0,
                "drained_usd": 0.0}

    hf = float(ex.get("liquidity_half_factor", 0.5))
    half = max(liquidity_usd * hf, 0.0)
    # quote-side CÒN LẠI sau các lệnh bán trước của cùng vị thế (>=0)
    half_remaining = max(half - max(already_drained_usd, 0.0), 0.0)
    fee_fixed = fixed_fee_usd(ex, congested)

    # pool đã cạn -> không còn ai mua -> proceeds 0 (vật lý: người bán cuối)
    if half_remaining <= 0.0:
        return {"proceeds": 0.0, "slip_frac": 1.0, "exit_price": 0.0,
                "drained_usd": 0.0, "reason": "pool_drained"}

    s_notional = qty * price_mid                 # notional muốn bán (ở mid)
    # slip tính trên RESERVE CÒN LẠI (drain-aware), không phải pool nguyên thuỷ.
    # slip = S / (half_remaining + S) — dùng trực tiếp half_remaining làm "nửa pool".
    slip = s_notional / (half_remaining + s_notional)
    fee_swap = pool_fee_pct(dex, ex) / 100.0

    p_exit = price_mid * (1.0 - slip) * (1.0 - fee_swap)
    proceeds = qty * p_exit - fee_fixed

    # === CHẶN TRẦN THEO PHẦN POOL CÒN LẠI ===
    # Không thể rút ra nhiều hơn quote-side CÒN LẠI. Lệnh notional vượt phần còn lại
    # chỉ fill tới gần cạn. Tổng các lệnh trong vòng đời <= half (vá R1).
    cap = max(half_remaining - fee_fixed, 0.0)
    proceeds = min(proceeds, cap)
    proceeds = max(proceeds, 0.0)

    # USD thực rút khỏi pool lệnh này (để cộng dồn vào drained của vị thế).
    # = proceeds + fee_fixed (phí mạng không rút khỏi reserve nhưng để bảo thủ ta
    #   chỉ tính phần thực ra khỏi pool = proceeds + fee_swap-portion; lấy proceeds
    #   + fee_fixed là cận trên an toàn cho drain — không bao giờ under-count).
    drained = proceeds + fee_fixed
    return {"proceeds": proceeds, "slip_frac": slip, "exit_price": p_exit,
            "drained_usd": drained}


# --------------------------------------------------------------------------
# Bộ lọc execution-viability — spec mục 3
# --------------------------------------------------------------------------
def execution_ok(size_usd: float, liquidity_usd: float, dex: str,
                 cfg: Dict[str, Any] | None,
                 congested: bool = False) -> Tuple[float, str]:
    """Ước lượng round-trip cost cho size dự kiến; reject / downsize nếu vượt ngưỡng.

    Trả (size_dùng, reason):
      - (S,     "ok")                         -> vào full size
      - (S_max, "downsized_to_slippage_cap")  -> giảm size theo trần slippage
      - (0.0,   "pool_too_thin")              -> bỏ kèo (pool quá mỏng)
      - (0.0,   "roundtrip_cost_too_high")    -> bỏ kèo (cost ăn quá biên)
    """
    ex = get_exec_cfg(cfg)
    if not ex.get("enabled", True):
        return size_usd, "ok"

    hf = float(ex.get("liquidity_half_factor", 0.5))
    half = max(liquidity_usd * hf, 1e-9)
    S = max(size_usd, 0.0)

    # slip MUA: trên nửa-pool HIỆN TẠI (lúc entry).
    slip_in = S / (half + S)
    fee_swap = pool_fee_pct(dex, ex) / 100.0
    fee_fix = fixed_fee_usd(ex, congested)

    max_slip = float(ex.get("max_entry_slippage_pct", 4.0)) / 100.0
    min_trade = float(ex.get("min_trade_usd", 5.0))

    # === C3: slip BÁN tính ĐỘC LẬP, KHÔNG giả định = slip mua (×2) ===
    # Kịch bản exit xấu: pool cạn hơn lúc bán (exit_liq_factor<1). Bán toàn bộ vị thế
    # ~ notional S trên nửa-pool đã cạn => slip-bán cao hơn slip-mua. round-trip cost =
    # slip_in + slip_out + 2*fee_swap + phí cố định 2 lệnh. Mục tiêu: KHÔNG cho qua kèo
    # mà exit ăn hết biên trên pool mỏng, mà vẫn KHÔNG quá chặt với kèo pool dày.
    exit_f = float(ex.get("exit_liq_factor", 0.6))
    half_exit = max(half * exit_f, 1e-9)
    slip_out = S / (half_exit + S)

    rt_cost_frac = (slip_in + slip_out) + 2.0 * fee_swap + (2.0 * fee_fix) / max(S, 1e-9)

    # 1) pool quá mỏng so với size -> giảm size về mức slip = ngưỡng.
    #    Trần áp cho slip BÁN (chặt hơn) vì exit là cái giết PnL. S* để slip_out = m:
    #    S*/(half_exit + S*) = m  =>  S* = half_exit * m / (1 - m).
    binding_slip = max(slip_in, slip_out)
    if binding_slip > max_slip:
        if not ex.get("liquidity_aware_sizing", True):
            return 0.0, "pool_too_thin"
        m = max_slip
        # downsize theo cạnh chặt nhất (half_exit) để cả mua lẫn bán đều <= ngưỡng
        s_max = half_exit * m / (1.0 - m) if m < 1.0 else S
        if s_max < min_trade:
            return 0.0, "pool_too_thin"
        # sau khi downsize, kiểm lại round-trip cost ở size mới
        s2 = s_max
        si = s2 / (half + s2)
        so = s2 / (half_exit + s2)
        rt2 = (si + so) + 2.0 * fee_swap + (2.0 * fee_fix) / max(s2, 1e-9)
        if rt2 > float(ex.get("max_roundtrip_cost_pct", 12.0)) / 100.0:
            return 0.0, "roundtrip_cost_too_high"
        return s_max, "downsized_to_slippage_cap"

    # 2) round-trip cost ăn quá nhiều biên -> bỏ kèo
    if rt_cost_frac > float(ex.get("max_roundtrip_cost_pct", 12.0)) / 100.0:
        return 0.0, "roundtrip_cost_too_high"

    return S, "ok"
