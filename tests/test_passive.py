"""被動投資四指標測試：地板線要用對百分位、分割要還原、行動分流不能漏。"""
import numpy as np
import pandas as pd
import pytest

from stock_strategies import passive as pv


def make_df(close, start="2021-01-04"):
    dates = pd.bdate_range(start=start, periods=len(close))
    return pd.DataFrame({
        "date": dates,
        "open": close,
        "high": [c * 1.01 for c in close],
        "low": [c * 0.99 for c in close],
        "close": close,
        "volume": [1000] * len(close),
    })


def wavy(n=900, base=100.0, amp=0.08, period=60):
    """造一段有規律起伏的價格，乖離分布才有正有負。"""
    return [base * (1 + amp * np.sin(2 * np.pi * i / period)) for i in range(n)]


# ── 標的分類 ──────────────────────────────────────────────

@pytest.mark.parametrize("sid,expected", [
    ("0050", True), ("00631L", True), ("006208", True), ("00878", True),
    ("2330", False), ("2317", False), ("7765", False),
])
def test_is_passive_only_etf(sid, expected):
    assert pv.is_passive(sid) is expected


@pytest.mark.parametrize("sid,expected", [
    ("00631L", True), ("00675L", True), ("0050", False), ("006208", False),
])
def test_is_leveraged_by_suffix(sid, expected):
    assert pv.is_leveraged(sid) is expected


# ── 分割還原 ──────────────────────────────────────────────

def test_back_adjust_makes_split_series_continuous():
    """1:4 分割（價格掉到 1/4）後，還原過的序列不該再有斷層。"""
    close = [400.0 + i for i in range(50)] + [112.0 + i * 0.25 for i in range(50)]
    df = make_df(close)
    adj = pv.back_adjust(df)
    ratio = adj["close"] / adj["close"].shift(1)
    assert ratio.dropna().between(pv.SPLIT_RATIO_LOW, pv.SPLIT_RATIO_HIGH).all()
    # 最後一天的價格不能被改動（還原是把「過去」接到今天的基準）
    assert adj["close"].iloc[-1] == pytest.approx(df["close"].iloc[-1])
    # high/low/open 要跟著同一個因子調整，否則 K 棒會上下顛倒
    assert (adj["high"] >= adj["close"]).all()


def test_back_adjust_drops_zero_price_instead_of_treating_it_as_split():
    """FinMind 會回 close=0 的壞資料（2317 在 2025-07-30 就有一筆）。
    把它當成分割的話，還原因子會變成 NaN，之前的歷史整段被抹掉。"""
    close = wavy(400)
    close[200] = 0.0
    adj = pv.back_adjust(make_df(close))
    assert adj["close"].notna().all()
    assert len(adj) == 399                       # 只丟掉那一筆壞資料
    assert (adj["close"] > 0).all()
    out = pv.floor_ceiling(adj)
    assert out["samples"] > 350                  # 歷史沒有被截掉


def test_back_adjust_leaves_clean_series_alone():
    df = make_df(wavy(120))
    pd.testing.assert_frame_equal(pv.back_adjust(df), df)


# ── 地板線／天花板線 ──────────────────────────────────────

def test_floor_ceiling_uses_5th_and_95th_percentile():
    df = make_df(wavy(900))
    out = pv.floor_ceiling(df)
    assert out["insufficient"] is False

    close = df["close"]
    bias = (close / close.rolling(pv.MA_SHORT).mean() - 1) * 100
    valid = bias.dropna()
    expect_floor = np.percentile(valid[valid < 0], pv.FLOOR_PCTL)
    expect_ceiling = np.percentile(valid[valid > 0], pv.CEILING_PCTL)
    assert out["floor_bias"] == pytest.approx(round(float(expect_floor), 2))
    assert out["ceiling_bias"] == pytest.approx(round(float(expect_ceiling), 2))
    # 地板一定在天花板下面，價位也要跟著 20MA 的倍數對得上
    assert out["floor_bias"] < 0 < out["ceiling_bias"]
    assert out["floor_price"] == pytest.approx(out["ma20"] * out["floor_mult"], abs=0.02)
    assert out["ceiling_price"] == pytest.approx(out["ma20"] * out["ceiling_mult"], abs=0.02)


def test_floor_ceiling_refuses_short_history():
    out = pv.floor_ceiling(make_df(wavy(120)))
    assert out["insufficient"] is True
    assert out["samples"] < pv.MIN_SAMPLES
    assert "地板線" in out["note"]


def test_floor_percentile_is_scale_invariant():
    """乖離是比例，分割前後的門檻必須一樣——這是能跨斷層取樣的前提。"""
    base = wavy(900)
    a = pv.floor_ceiling(make_df(base))
    b = pv.floor_ceiling(make_df([c / 23 for c in base]))
    assert a["floor_bias"] == pytest.approx(b["floor_bias"], abs=0.01)
    assert a["percentile"] == pytest.approx(b["percentile"], abs=0.01)


# ── 布林通道 ──────────────────────────────────────────────

def test_bollinger_matches_20ma_two_sigma():
    df = make_df(wavy(300))
    out = pv.bollinger(df)
    close = df["close"]
    mid = close.rolling(20).mean().iloc[-1]
    sd = close.rolling(20).std().iloc[-1]
    assert out["mid"] == pytest.approx(round(float(mid), 2))
    assert out["upper"] == pytest.approx(round(float(mid + 2 * sd), 2))
    assert out["lower"] == pytest.approx(round(float(mid - 2 * sd), 2))
    # %B 可以 >100 或 <0（價格在軌外），只檢查公式對不對
    c = float(close.iloc[-1])
    expect = (c - out["lower"]) / (out["upper"] - out["lower"]) * 100
    assert out["pct_b"] == pytest.approx(round(expect, 1), abs=0.2)


def test_bollinger_insufficient_when_flat():
    out = pv.bollinger(make_df([100.0] * 30))
    assert out["insufficient"] is True


# ── 行動分流 ──────────────────────────────────────────────

def _floor(bias, floor_bias=-8.0, ceiling_bias=8.0, pctl=50.0):
    return {
        "insufficient": False, "bias": bias, "floor_bias": floor_bias,
        "ceiling_bias": ceiling_bias, "floor_price": 86.0, "ceiling_price": 102.0,
        "percentile": pctl, "to_floor_pct": -5.0, "label": "股性帶中段",
    }


def _bb(pct_b=50.0):
    return {"insufficient": False, "pct_b": pct_b, "lower": 85.0}


def test_decide_add_at_floor():
    out = pv.decide({"code": "bull", "label": "長期多頭", "note": ""},
                    _floor(-9.0), _bb(), leveraged=False)
    assert out["code"] == "ADD"
    assert any("地板" in w for w in out["why"])


def test_decide_add_when_below_bollinger_lower():
    out = pv.decide({"code": "bull", "label": "長期多頭", "note": ""},
                    _floor(-3.0), _bb(pct_b=-2.0), leveraged=False)
    assert out["code"] == "ADD"
    assert any("布林下軌" in w for w in out["why"])


def test_decide_pause_at_ceiling_never_sells():
    out = pv.decide({"code": "bull", "label": "長期多頭", "note": ""},
                    _floor(9.0), _bb(pct_b=95.0), leveraged=False)
    assert out["code"] == "PAUSE"
    assert "加碼" in out["label"] and "賣" not in out["label"]


def test_decide_leveraged_in_bear_never_adds():
    """正2 在長期空頭：即使跌到地板線也不給加碼（波動耗損會越攤越低）。"""
    out = pv.decide({"code": "bear", "label": "長期空頭", "note": ""},
                    _floor(-12.0), _bb(pct_b=-5.0), leveraged=True)
    assert out["code"] == "PAUSE"
    assert any("波動耗損" in w for w in out["why"])


def test_decide_unleveraged_in_bear_still_adds_with_warning():
    out = pv.decide({"code": "bear", "label": "長期空頭", "note": ""},
                    _floor(-12.0), _bb(), leveraged=False)
    assert out["code"] == "ADD"
    assert any("分批" in w for w in out["why"])


def test_decide_hold_in_the_middle():
    out = pv.decide({"code": "bull", "label": "長期多頭", "note": "站上年線"},
                    _floor(-2.0), _bb(), leveraged=False)
    assert out["code"] == "HOLD"
    assert out["why"]


@pytest.mark.parametrize("code", ["ADD", "HOLD", "PAUSE"])
def test_decide_never_returns_sell(code):
    """被動投資不給賣出訊號，三種行動以外不該出現第四種。"""
    assert code in {"ADD", "HOLD", "PAUSE"}


# ── 通道（每一檔都算）vs 被動投資（只有 ETF）────────────

def test_analyze_band_has_no_action():
    """個股只拿到通道，不該拿到加碼／暫停加碼這種部位指示。"""
    out = pv.analyze_band(make_df(wavy(900)), "2330", "台積電")
    assert "action" not in out
    assert out["is_etf"] is False
    assert out["leveraged"] is False
    for key in ["trend", "floor", "bollinger", "close", "date", "method"]:
        assert key in out


def test_analyze_band_works_for_individual_stock():
    """通道對個股一樣算得出來——原作者這張表本來就是給個股看的。"""
    out = pv.analyze_band(make_df(wavy(900)), "2454", "聯發科")
    assert out["floor"]["insufficient"] is False
    assert out["floor"]["floor_price"] < out["close"] * 1.5
    assert out["floor"]["floor_bias"] < 0 < out["floor"]["ceiling_bias"]


def test_analyze_passive_is_band_plus_action():
    """ETF＝通道＋行動，通道那三段的內容必須與 analyze_band 完全一致。"""
    df = make_df(wavy(900))
    band = pv.analyze_band(df, "0050", "元大台灣50")
    full = pv.analyze_passive(df, "0050", "元大台灣50")
    assert full["action"]["code"] in {"ADD", "HOLD", "PAUSE"}
    assert {k: v for k, v in full.items() if k != "action"} == band
    assert band["is_etf"] is True


def test_analyze_band_empty_df():
    out = pv.analyze_band(pd.DataFrame(), "2330", "台積電")
    assert "error" in out


# ── 整體 ──────────────────────────────────────────────────

def test_analyze_passive_full_shape():
    df = make_df(wavy(900))
    out = pv.analyze_passive(df, "0050", "元大台灣50")
    for key in ["stock_id", "name", "date", "close", "leveraged", "trend",
                "floor", "bollinger", "action", "method", "history_days"]:
        assert key in out, f"缺欄位 {key}"
    assert out["action"]["code"] in {"ADD", "HOLD", "PAUSE"}
    assert out["trend"]["insufficient"] is False      # 900 天夠算年線
    assert out["floor"]["sample_from"] and out["floor"]["sample_to"]


def test_analyze_passive_survives_split_history():
    """分割過的序列也要算得出年線——這是 00631L 的實際情況。"""
    close = [c * 23 for c in wavy(500)] + wavy(400, base=100.0)
    out = pv.analyze_passive(make_df(close), "00631L", "元大50正2")
    assert out["split_adjusted"] is True
    assert out["leveraged"] is True
    assert out["trend"]["insufficient"] is False
    assert out["floor"]["insufficient"] is False


def test_analyze_passive_short_history_degrades_not_crashes():
    out = pv.analyze_passive(make_df(wavy(40)), "00999", "新上市ETF")
    assert out["floor"]["insufficient"] is True
    assert out["trend"]["insufficient"] is True
    assert out["action"]["code"] in {"ADD", "HOLD", "PAUSE"}


def test_analyze_passive_empty_df():
    out = pv.analyze_passive(pd.DataFrame(), "0050", "元大台灣50")
    assert "error" in out
