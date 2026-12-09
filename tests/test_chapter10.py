"""第十章（參數規格章）回歸測試。

鎖定手冊 10-6 的案例：台達電(2308) 2026-09-01。這一天人工判讀與舊程式邏輯
結論相反——舊邏輯輸出「拉回買點成立，可考慮進場」，隔日 9/02 收黑 −7.24%。
第十章就是為了消滅這個歧異而寫的，所以它必須被測試釘住。
"""

from pathlib import Path

import pandas as pd
import pytest

from stock_strategies import kline_report as kr
from stock_strategies.kline_report import analyze

CACHE_FILE = (
    Path(__file__).resolve().parent.parent / ".cache" / "finmind" / "TaiwanStockPrice__2308.parquet"
)

pytestmark = pytest.mark.skipif(not CACHE_FILE.exists(), reason="缺 2308 本機快取")


@pytest.fixture(scope="module")
def df():
    d = pd.read_parquet(CACHE_FILE)
    d = d.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume"})
    for col in ["open", "high", "low", "close", "volume"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["date"] = pd.to_datetime(d["date"])
    # 與 data.get_price_history 相同：FinMind 會對同一天回傳兩筆，重複會讓均線位移
    d = d.drop_duplicates(subset="date", keep="last")
    return d.sort_values("date").reset_index(drop=True)


@pytest.fixture(scope="module")
def r0901(df):
    return analyze(df, "2308", "台達電", idx=int(df.index[df["date"] == "2026-09-01"][0]))


def test_no_duplicate_dates(df):
    assert int(df["date"].duplicated().sum()) == 0


def test_signal_is_valid(r0901):
    """10-5 做多訊號＝收盤突破 MA5 且 突破前一日最高點。"""
    assert r0901["chapter10"]["signal"]["long"] is True


def test_structure_is_not_bullish(r0901):
    """10-1／10-2：60 日窗口要看得到 8/17 的 2005，否則頭頭低會被誤判成頭頭高。"""
    ch = r0901["chapter10"]["structure"]
    assert ch["qualified"] == "收斂／未表態"
    assert ch["can_long"] is False
    assert 2005.0 in [h["price"] for h in ch["highs"]]
    assert ch["major"]["pass"] is False          # 月線 2585→2520→2135→2005 一路墊低


def test_all_four_filters_fail(r0901):
    """10-6 表：四項濾網全數不通過。"""
    ch = r0901["chapter10"]
    assert ch["passed"] == 0
    assert ch["total"] == 4


def test_risk_reward_uses_swing_target(r0901):
    """12-1（波段節奏）：風報比改用波段目標算，不是用近在眼前的第一道壓力。

    2308 上方 60 日窗口內沒有落在 +25%～+50% 的前波高，故目標取 +25% 推估 2331.25，
    風報比 (2331.25−1865)÷(1865−1753.48)＝4.18 看似良好；但第一道壓力（季線 1879）
    只差 14 元、不到 1R（111.52 元），走不到波段目標就先撞牆，因此這關仍不通過——
    手冊 10-6 的「四項濾網全不通過」結論不變。
    """
    ch = r0901["chapter10"]
    assert ch["resistance"] == {"price": 1879.0, "label": "季線"}
    assert ch["swing_target"]["estimated"] is True
    assert ch["swing_target"]["price"] == pytest.approx(2331.25, abs=0.01)
    rr = next(f for f in ch["filters"] if f["name"] == "風報比")
    assert rr["value"] == pytest.approx(4.18, abs=0.02)
    assert rr["pass"] is False


def test_initial_stop_widened_by_daily_range(r0901):
    """10-3①＋12-2：起點仍是訊號K最低點，但距離不得小於 1.5×日均振幅（兩者取寬）。

    2308 訊號K最低點 1810 只離收盤 2.95%，近 5 日均振幅 3.99% → 下限 5.98%，
    停損放寬到 1753.48。放寬後部位要縮（12-3），係數 5%÷5.98%＝0.84。
    """
    stop = r0901["chapter10"]["stop"]
    assert stop["bar_low"] == 1810.0             # 10-3① 的起點沒有被換掉
    assert stop["widened"] is True
    assert stop["atr_pct"] == pytest.approx(3.99, abs=0.05)
    assert stop["price"] == pytest.approx(1753.48, abs=0.05)
    assert stop["risk_pct"] == pytest.approx(5.98, abs=0.05)
    assert stop["position_factor"] == pytest.approx(0.84, abs=0.02)
    assert stop["void"] is False                 # 5.62% 未超過 15% 上限


def test_stop_cap_is_15_pct():
    """12-1：波段欄的停損上限是 15%，不是短線的 5%。"""
    from stock_strategies.kline_report import CH10_STOP_MAX_PCT
    assert CH10_STOP_MAX_PCT == 0.15


def test_swing_target_prefers_real_prior_high():
    """12-1：波段目標 25%～50%，區間內有前波高就用它，沒有才用 +25% 推估。"""
    from stock_strategies.kline_report import _swing_target
    highs = [(10, pd.Timestamp("2026-07-01"), 130.0), (20, pd.Timestamp("2026-08-01"), 160.0)]
    t = _swing_target(100.0, highs)
    assert t == {"price": 130.0, "label": "07/01 前波高", "estimated": False}
    t2 = _swing_target(100.0, [(10, pd.Timestamp("2026-07-01"), 110.0)])   # 只有 +10%，不在區間
    assert t2["estimated"] is True and t2["price"] == pytest.approx(125.0)


def test_daily_range_pct():
    """12-2：日均振幅＝近 10 日（最高−最低）÷收盤 的平均。"""
    from stock_strategies.kline_report import _daily_range_pct
    df = pd.DataFrame({"high": [110.0] * 10, "low": [90.0] * 10, "close": [100.0] * 10})
    assert _daily_range_pct(df, 9) == pytest.approx(0.20)


def test_daily_range_window_follows_manual_case():
    """12-2 案例：國巨 2327 於 2026-12-07 近 5 日均振幅約 8%，1.5 倍即手冊寫的「至少 12%」。"""
    from stock_strategies.kline_report import SWING_ATR_DAYS, SWING_STOP_ATR_MULT
    assert SWING_ATR_DAYS == 5
    assert SWING_STOP_ATR_MULT == 1.5


def test_conclusion_matches_manual(r0901):
    """10-5 措辭禁令：濾網未全過，不得輸出「可考慮進場」。"""
    ch = r0901["chapter10"]
    assert ch["conclusion"] == "訊號成立但不進場，等收盤站上季線 1879"
    assert r0901["plan"]["stance"] == ch["conclusion"]
    assert "可考慮進場" not in r0901["verdict"]


def test_next_day_has_no_signal(df):
    """10-6 B：9/02 長黑跌破 MA5／MA10／MA20，訊號不成立。"""
    r = analyze(df, "2308", "台達電", idx=int(df.index[df["date"] == "2026-09-02"][0]))
    assert r["price"]["close"] == 1730.0
    assert r["chapter10"]["signal"]["long"] is False
    assert r["chapter10"]["conclusion"] == "無進場訊號"


def test_holding_stop_gates_trailing_until_1r():
    """10-3②：持股浮動獲利未達 1R 前，7-5 移動停利不啟用，守 12-2 口徑的初始停損。

    國巨 2026-12-07：成本 388、現價 360.5、日均振幅 8.08%
    → 1R＝1.5×8.08%×388＝47.03，初始停損 340.97，要站上 435.03 才輪到 7-5。
    """
    h = kr.holding_stop(360.5, 388.0, 8.08)
    assert h["r_value"] == 47.03
    assert h["initial_stop"] == 340.97
    assert h["trail_trigger"] == 435.03
    assert h["trail_enabled"] is False
    assert h["unrealized_r"] == -0.58


def test_holding_stop_enables_trailing_at_1r():
    h = kr.holding_stop(435.03, 388.0, 8.08)
    assert h["trail_enabled"] is True
    assert h["unrealized_r"] == 1.0
    # 剛好差一跳就還不算
    assert kr.holding_stop(435.02, 388.0, 8.08)["trail_enabled"] is False
