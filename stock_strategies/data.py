import os
import time
from datetime import datetime, timedelta

import requests
import pandas as pd

from .config import FINMIND_URL
from .cache import fetch_finmind_cached


def fetch_finmind(
    dataset: str,
    stock_id: str,
    start_date: str,
    timeout: int = 30,
    max_retries: int = 2,
) -> pd.DataFrame:
    """FinMind GET with retry + timeout 30s.
    對 timeout / connection error 自動 retry，間隔 exponential backoff (1s, 2s)。
    """
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
        "token": os.environ["FINMIND_TOKEN"],
    }
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=timeout)
            r.raise_for_status()
            return pd.DataFrame(r.json().get("data", []))
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            last_err = e
            if attempt < max_retries:
                wait = 1.0 * (2 ** attempt)
                print(
                    f"[finmind] {dataset}/{stock_id} {type(e).__name__}, "
                    f"retry {attempt + 1}/{max_retries} after {wait:.1f}s"
                )
                time.sleep(wait)
                continue
            raise
    if last_err:
        raise last_err
    return pd.DataFrame()


# 台股有 10% 漲跌停，正常單日收盤不可能倍增或腰斬；超出這個範圍必是
# 分割／減資／大額除權造成的價格斷層（FinMind TaiwanStockPrice 未還原權值）。
SPLIT_RATIO_LOW = 0.5
SPLIT_RATIO_HIGH = 2.0


def drop_pre_split(df: pd.DataFrame) -> pd.DataFrame:
    """截掉最後一次價格斷層之前的資料。

    例：00631L 於 2026-03-31 由 443.15 跳到 19.26（約 1:23 分割）。斷層前後的
    價格不在同一個基準上，若一併餵進均線、乖離、波浪與回撤位計算，結果全是錯的。
    技術分析只看得懂連續的價格序列，因此一律只保留最近一段。
    """
    if len(df) < 2:
        return df
    ratio = df["close"] / df["close"].shift(1)
    breaks = df.index[(ratio < SPLIT_RATIO_LOW) | (ratio > SPLIT_RATIO_HIGH)]
    if len(breaks) == 0:
        return df
    return df.iloc[int(breaks[-1]):].reset_index(drop=True)


def get_price_history(
    stock_id: str, years: int = 3, keep_pre_split: bool = False
) -> pd.DataFrame:
    """日線歷史。預設截掉最後一次分割／減資斷層之前的資料（見 drop_pre_split）。

    keep_pre_split=True 時保留全段——給「對價格基準免疫」或「自行還原權值」的
    計算用（passive.back_adjust 需要跨過斷層才算得出年線與五年股性帶）。
    """
    start = (datetime.now() - timedelta(days=365 * years + 60)).strftime("%Y-%m-%d")
    df = fetch_finmind_cached("TaiwanStockPrice", stock_id, start)
    if df.empty:
        return df
    df = df.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume"})
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # FinMind 偶爾回傳 close=0 的壞資料（2317 在 2025-07-30 就有一筆）。留著的話
    # drop_pre_split 會把它當成價格斷層，斷層之前的歷史整段被截掉，均線與乖離全錯。
    # 價格為 0 的交易日不存在，直接丟掉這一列。
    if "close" in df.columns:
        df = df[df["close"] > 0]
    # FinMind 偶爾對同一天回傳兩筆（量不同）。重複的列會讓 MA 與擺動點取樣整個位移——
    # 2308 的季線就因此從 1879 變成 1864，第十章的風報比與壓力判定會全錯。
    df = df.drop_duplicates(subset="date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df if keep_pre_split else drop_pre_split(df)


def get_fundamental(stock_id: str) -> dict:
    """近 3 完整年度 EPS、ROE。

    EPS = 該年單季 EPS 加總（年度）。
    ROE = 年度淨利 / 年底歸屬母公司權益 × 100——FinMind 財報無 ROE 欄，故自算。
    """
    start = f"{datetime.now().year - 4}-01-01"
    fs = fetch_finmind_cached("TaiwanStockFinancialStatements", stock_id, start)
    if fs.empty:
        return {"eps": {}, "roe": {}}

    fs = fs.copy()
    fs["date"] = pd.to_datetime(fs["date"])
    fs["year"] = fs["date"].dt.year
    fs["value"] = pd.to_numeric(fs["value"], errors="coerce")

    eps = fs[fs["type"] == "EPS"].groupby("year")["value"].sum().to_dict()
    roe = _compute_roe(fs, stock_id, start)

    cy = datetime.now().year
    return {
        "eps": {y: round(v, 2) for y, v in eps.items() if cy - 3 <= y < cy},
        "roe": {y: round(v, 2) for y, v in roe.items() if cy - 3 <= y < cy},
    }


def _compute_roe(fs: pd.DataFrame, stock_id: str, start: str) -> dict:
    """ROE = 年度淨利 / 年底歸屬母公司權益 × 100。
    FinMind TaiwanStockFinancialStatements 無 ROE 欄，故以損益表淨利
    (TotalConsolidatedProfitForThePeriod) + 資產負債表權益
    (EquityAttributableToOwnersOfParent) 自算。只對「該年 4 季淨利齊全」的
    年度計算，避免年度淨利不完整造成低估誤判。
    """
    ni = fs[fs["type"] == "TotalConsolidatedProfitForThePeriod"]
    if ni.empty:
        return {}
    bs = fetch_finmind_cached("TaiwanStockBalanceSheet", stock_id, start)
    if bs.empty or "type" not in bs.columns:
        return {}
    bs = bs.copy()
    bs["date"] = pd.to_datetime(bs["date"])
    bs["year"] = bs["date"].dt.year
    bs["value"] = pd.to_numeric(bs["value"], errors="coerce")
    eq = bs[bs["type"] == "EquityAttributableToOwnersOfParent"].sort_values("date")
    if eq.empty:
        return {}

    ni_sum = ni.groupby("year")["value"].sum()
    ni_cnt = ni.groupby("year")["value"].count()
    eq_year_end = eq.groupby("year")["value"].last()   # 該年最後一筆＝年底權益

    roe = {}
    for y, profit in ni_sum.items():
        eq_y = eq_year_end.get(y)
        if ni_cnt.get(y, 0) >= 4 and eq_y and eq_y > 0:
            roe[int(y)] = profit / eq_y * 100
    return roe
