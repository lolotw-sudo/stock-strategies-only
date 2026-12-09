"""價格通道：年線趨勢＋地板線／天花板線＋布林通道，外加 ETF 的被動投資行動。

兩個入口，差別只在最後一步：

- `analyze_band()`  —— **每一檔股票都算**。三個指標，純資訊、不給行動建議：
  ① 年線趨勢（長期方向）② 地板線／天花板線（這檔自己的股性帶）③ 布林通道（20MA ±2σ）
- `analyze_passive()` —— ETF 長抱再多一個 ④ 行動（加碼／照原計畫／暫停加碼）。
  個股不給這一段：個股的進出場走《K線訊號判讀手冊》那一套，兩套混用會互相打架。

地板線／天花板線沿用權證小哥「地板天花板反轉價位監控表」的作法：
以 20 日均線乖離率的歷史分布定義股性帶——正乖離取第 95 百分位＝天花板，
負乖離取第 5 百分位＝地板，再乘回當天的 20 日均線得到價位。
小哥本人的說法是這組線用來掌握「短線波動特性」、不是長線趨勢判斷，所以這裡
只拿它決定「什麼時候加碼」，不拿它決定賣出——被動投資的部位不因為碰到天花板
就出清，長期方向交給年線。

槓桿 ETF（代號尾碼 L，例如 00631L 元大50正2）另有每日重設的波動耗損，長期
空頭中加碼會被複利往下吃，因此在長期空頭時一律不給加碼訊號。
"""

import numpy as np
import pandas as pd

MA_SHORT = 20          # 乖離與布林的基準均線（小哥的監控表用 20 日）
MA_LONG = 240          # 年線，被動投資的長期方向
BB_SIGMA = 2.0
CEILING_PCTL = 95      # 正乖離第 95 百分位＝天花板
FLOOR_PCTL = 5         # 負乖離第 5 百分位＝地板
MIN_SAMPLES = 250      # 乖離樣本不足一年就不給線（百分位會被少數極端值綁架）
SLOPE_LOOKBACK = 20    # 年線斜率：跟 20 個交易日前比

# 台股有 10% 漲跌停，單日收盤不可能倍增或腰斬；超出必是分割／減資的價格斷層
SPLIT_RATIO_LOW = 0.5
SPLIT_RATIO_HIGH = 2.0

ETF_PREFIX = "00"      # 台股 ETF 代號一律 00 開頭（0050、006208、00631L…）

# 原作者設計這張監控表就是給個股看短線反轉用的，所以通道本身每檔都適用；
# 只有「加碼／暫停加碼」這種部位指示才限定 ETF 長抱。


def is_passive(stock_id: str) -> bool:
    """是不是被動投資標的（ETF）。代號 00 開頭就算，不必另外設定。"""
    return str(stock_id).strip().startswith(ETF_PREFIX)


def is_leveraged(stock_id: str) -> bool:
    """槓桿型 ETF（正2 類），代號尾碼 L。"""
    return str(stock_id).strip().upper().endswith("L")


def back_adjust(df: pd.DataFrame) -> pd.DataFrame:
    """把分割／減資前的價格接回今天的基準，讓長均線與乖離可以跨過斷層計算。

    data.drop_pre_split 是直接截掉斷層前的資料（K線判讀只看得懂連續序列），但
    00631L 在 2026-03-31 才 1:23 分割，截掉之後剩不到一年，算不出年線、也算不出
    五年的股性帶。這裡改成還原：斷層之前的價格乘上斷層當天的比例，序列就連續了。
    """
    # 0 價或缺值是資料錯誤，不是分割：留著會讓比例變成 0 或 inf，
    # 還原因子跟著變成 NaN，斷層之前的歷史就全被抹掉。
    df = df[df["close"] > 0].reset_index(drop=True)
    if len(df) < 2:
        return df
    ratio = df["close"] / df["close"].shift(1)
    breaks = df.index[(ratio < SPLIT_RATIO_LOW) | (ratio > SPLIT_RATIO_HIGH)]
    if len(breaks) == 0:
        return df
    factor = pd.Series(1.0, index=df.index)
    for i in breaks:
        factor.loc[: i - 1] *= float(ratio.loc[i])
    out = df.copy()
    for col in ["open", "high", "low", "close"]:
        if col in out.columns:
            out[col] = out[col] * factor
    return out


def _pctl_rank(series: pd.Series, value: float) -> float:
    """value 落在 series 的第幾百分位（0=最低、100=最高）。"""
    clean = series.dropna()
    if clean.empty:
        return float("nan")
    return float((clean <= value).mean() * 100)


def floor_ceiling(df: pd.DataFrame) -> dict:
    """算地板線／天花板線。df 需為已還原分割的連續序列。"""
    close = df["close"]
    ma20 = close.rolling(MA_SHORT).mean()
    bias = (close / ma20 - 1) * 100

    valid = bias.dropna()
    dates = df.loc[valid.index, "date"] if "date" in df.columns else None
    pos = valid[valid > 0]
    neg = valid[valid < 0]
    if len(valid) < MIN_SAMPLES or pos.empty or neg.empty:
        return {
            "insufficient": True,
            "samples": int(len(valid)),
            "note": f"乖離樣本只有 {len(valid)} 天（需要 {MIN_SAMPLES} 天），"
                    "股性帶尚未成形，先不給地板線。",
        }

    ceiling_bias = float(np.percentile(pos, CEILING_PCTL))
    floor_bias = float(np.percentile(neg, FLOOR_PCTL))
    ma20_now = float(ma20.iloc[-1])
    close_now = float(close.iloc[-1])
    bias_now = float(bias.iloc[-1])

    floor_price = ma20_now * (1 + floor_bias / 100)
    ceiling_price = ma20_now * (1 + ceiling_bias / 100)
    pctl = _pctl_rank(bias, bias_now)

    if bias_now <= floor_bias:
        label = "已跌到地板線"
    elif pctl <= 20:
        label = "偏低、接近地板"
    elif bias_now >= ceiling_bias:
        label = "已漲到天花板線"
    elif pctl >= 80:
        label = "偏高、接近天花板"
    else:
        label = "股性帶中段"

    return {
        "insufficient": False,
        "samples": int(len(valid)),
        "sample_from": str(dates.iloc[0])[:10] if dates is not None and len(dates) else "",
        "sample_to": str(dates.iloc[-1])[:10] if dates is not None and len(dates) else "",
        "ma20": round(ma20_now, 2),
        "bias": round(bias_now, 2),
        "floor_bias": round(floor_bias, 2),
        "ceiling_bias": round(ceiling_bias, 2),
        "floor_price": round(floor_price, 2),
        "ceiling_price": round(ceiling_price, 2),
        # 前端用「當天 20MA × 倍數」就能把整條地板線畫出來（線會跟著均線走）
        "floor_mult": round(1 + floor_bias / 100, 4),
        "ceiling_mult": round(1 + ceiling_bias / 100, 4),
        # 從現價到該條線還要漲／跌幾 %（to_floor_pct 正常為負值）
        "to_floor_pct": round((floor_price / close_now - 1) * 100, 2),
        "to_ceiling_pct": round((ceiling_price / close_now - 1) * 100, 2),
        "percentile": round(pctl, 1),
        "label": label,
    }


def bollinger(df: pd.DataFrame) -> dict:
    """布林通道（20MA ±2σ）與 %B 位置。"""
    close = df["close"]
    mid = close.rolling(MA_SHORT).mean()
    sd = close.rolling(MA_SHORT).std()
    upper = mid + BB_SIGMA * sd
    lower = mid - BB_SIGMA * sd
    if pd.isna(mid.iloc[-1]) or pd.isna(sd.iloc[-1]) or sd.iloc[-1] == 0:
        return {"insufficient": True, "note": "資料不足 20 天，布林通道算不出來。"}

    c = float(close.iloc[-1])
    up, lo, md = float(upper.iloc[-1]), float(lower.iloc[-1]), float(mid.iloc[-1])
    pct_b = (c - lo) / (up - lo) * 100
    if c <= lo:
        label = "跌破下軌（短期超賣）"
    elif pct_b < 20:
        label = "貼近下軌"
    elif c >= up:
        label = "突破上軌（短期過熱）"
    elif pct_b > 80:
        label = "貼近上軌"
    else:
        label = "通道中段"

    return {
        "insufficient": False,
        "mid": round(md, 2),
        "upper": round(up, 2),
        "lower": round(lo, 2),
        "pct_b": round(pct_b, 1),
        "bandwidth": round((up - lo) / md * 100, 2),
        "sigma": BB_SIGMA,
        "label": label,
    }


def long_trend(df: pd.DataFrame) -> dict:
    """年線趨勢：收盤在年線上下、年線自己在上彎還是下彎。"""
    close = df["close"]
    ma = close.rolling(MA_LONG).mean()
    if pd.isna(ma.iloc[-1]):
        return {
            "insufficient": True,
            "note": f"連續資料不足 {MA_LONG} 天，年線算不出來。",
        }
    now = float(ma.iloc[-1])
    c = float(close.iloc[-1])
    prev = ma.iloc[-1 - SLOPE_LOOKBACK] if len(ma) > SLOPE_LOOKBACK else np.nan
    slope_up = bool(pd.notna(prev) and now > float(prev))
    above = c > now

    if above and slope_up:
        code, label = "bull", "長期多頭"
    elif not above and not slope_up:
        code, label = "bear", "長期空頭"
    else:
        code, label = "neutral", "長期盤整"

    return {
        "insufficient": False,
        "code": code,
        "label": label,
        "ma240": round(now, 2),
        "bias_ma240": round((c / now - 1) * 100, 2),
        "slope_up": slope_up,
        "note": ("站在年線上、年線上彎" if code == "bull"
                 else "跌破年線、年線下彎" if code == "bear"
                 else ("站在年線上但年線還沒上彎" if above else "跌破年線但年線還沒下彎")),
    }


def decide(trend: dict, floor: dict, bb: dict, leveraged: bool) -> dict:
    """三種行動：加碼 / 照原計畫 / 暫停加碼。被動投資不給賣出訊號。"""
    why: list[str] = []

    at_floor = not floor.get("insufficient") and floor["bias"] <= floor["floor_bias"]
    at_ceiling = not floor.get("insufficient") and floor["bias"] >= floor["ceiling_bias"]
    below_bb = not bb.get("insufficient") and bb["pct_b"] <= 0
    bear = trend.get("code") == "bear"

    if bear and leveraged:
        why.append("槓桿 ETF 碰上長期空頭：每日重設的波動耗損會讓下跌中的加碼越攤越低")
        if at_floor:
            why.append(f"雖然已跌到地板線 {floor['floor_price']}，但年線下彎前先不加碼")
        return {"code": "PAUSE", "label": "暫停加碼", "why": why}

    if at_floor or below_bb:
        if at_floor:
            why.append(f"乖離 {floor['bias']}% 已達地板門檻 {floor['floor_bias']}%"
                       f"（地板線 {floor['floor_price']}），歷史上只有 5% 的時間比這更便宜")
        if below_bb:
            why.append(f"收盤跌破布林下軌 {bb['lower']}，短期超賣")
        if bear:
            why.append("但年線下彎，分批進、不要一次打完")
        return {"code": "ADD", "label": "加碼", "why": why}

    if at_ceiling:
        why.append(f"乖離 {floor['bias']}% 已達天花板門檻 {floor['ceiling_bias']}%"
                   f"（天花板線 {floor['ceiling_price']}）：暫停加碼，手上部位不動")
        return {"code": "PAUSE", "label": "暫停加碼", "why": why}

    if not floor.get("insufficient"):
        why.append(f"乖離 {floor['bias']}%，在股性帶的第 {floor['percentile']} 百分位"
                   f"（{floor['label']}）；再跌 {abs(floor['to_floor_pct'])}% "
                   f"碰到地板線 {floor['floor_price']}")
    if trend.get("label"):
        why.append(trend["label"] + "：" + trend.get("note", ""))
    return {"code": "HOLD", "label": "照原計畫定期定額", "why": why}


def analyze_band(df: pd.DataFrame, stock_id: str, name: str = "") -> dict:
    """價格通道三指標（每一檔股票都算）。df 為日線，可含分割斷層，內部會還原。

    只回事實，不回行動：這條通道對個股是「短線漲多跌深的參考刻度」，
    進出場仍由各自的策略決定。
    """
    if df is None or df.empty:
        return {"stock_id": stock_id, "name": name, "error": "找不到價格資料"}

    ordered = df.sort_values("date").reset_index(drop=True)
    adj = back_adjust(ordered)
    split_adjusted = not adj["close"].equals(ordered["close"])

    return {
        "stock_id": str(stock_id),
        "name": name,
        "date": str(ordered["date"].iloc[-1])[:10],
        "close": round(float(ordered["close"].iloc[-1]), 2),
        "is_etf": is_passive(stock_id),
        "leveraged": is_leveraged(stock_id),
        "split_adjusted": split_adjusted,
        "history_days": int(len(adj)),
        "trend": long_trend(adj),
        "floor": floor_ceiling(adj),
        "bollinger": bollinger(adj),
        "method": "地板線／天花板線＝20日均線乖離率的歷史分布（負乖離第 5 / "
                  "正乖離第 95 百分位），作法出自權證小哥「地板天花板反轉價位監控表」。"
                  "原作者說明這組線看的是短線波動特性，不是長線趨勢判斷。",
    }


def analyze_passive(df: pd.DataFrame, stock_id: str, name: str = "") -> dict:
    """被動投資四指標＝通道三指標＋行動建議。只給 ETF 長抱用。"""
    out = analyze_band(df, stock_id, name)
    if "error" in out:
        return out
    out["action"] = decide(
        out["trend"], out["floor"], out["bollinger"], out["leveraged"])
    return out
