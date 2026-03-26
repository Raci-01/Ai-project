"""
AI Hedge Fund Assistant and paper-trading sandbox (console UI).

Features:
- Learn hedge fund basics from a built-in mini handbook.
- Ask Q&A over the handbook (keyword retrieval).
- Analyze tickers with quick technical signals on simulated price data.
- Paper trade with a cash balance and see portfolio metrics.

No external APIs are required; market data is simulated for offline use.
Run: python "hedge fund.py"
"""

from __future__ import annotations

import random
import statistics
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Tuple


# --------------------------- Knowledge --------------------------- #

HANDBOOK = {
    "What is a hedge fund?": """
    A hedge fund is a pooled investment vehicle for accredited investors that
    uses flexible strategies (long/short, leverage, derivatives) with the goal
    of delivering absolute returns. Funds charge management and performance
    fees (commonly 2% and 20%) and operate under lighter regulation than mutual
    funds, trading less liquid or complex assets when permitted by their
    offering documents.
    """,
    "Typical strategies": """
    Equity long/short: Buy undervalued stocks and short overvalued ones.
    Global macro: Thematic bets across rates, FX, equity index futures, and
    commodities often driven by top-down macro views.
    Event-driven: Trade around mergers, spin-offs, restructurings, and credit
    events; merger arbitrage is a core subset.
    Relative value: Exploit pricing gaps between related securities (e.g.,
    convertible bond arb, fixed-income RV).
    Quantitative: Systematic models that trade signals such as momentum,
    value, quality, sentiment, or statistical arbitrage patterns.
    """,
    "Risk management": """
    Core tools: gross/net exposure limits, factor exposure targets, stop
    losses, scenario and stress tests, VAR/expected shortfall, and liquidity
    budgets. Portfolio construction focuses on diversification across factors,
    sizing by risk not notional, and monitoring slippage/impact costs.
    """,
    "Fund lifecycle": """
    1) Launch vehicle and docs (PPM, LPA), pick prime broker, admin, auditor.
    2) Raise capital from accredited/qualified investors; set lockups/gates.
    3) Execute strategy with compliance, best-execution, and risk oversight.
    4) Report performance, AUM, exposures; manage redemptions and capital calls.
    """,
    "Fees and terms": """
    Typical fee stack: management fee on committed or invested capital plus
    performance fee above a high-water mark and sometimes a hurdle rate.
    Liquidity: monthly or quarterly dealing with notice periods, gates, and
    side pockets for illiquid assets.
    """,
}


def format_paragraph(text: str) -> str:
    return textwrap.dedent(text).strip()


def search_handbook(query: str) -> Tuple[str, List[str]]:
    query_lower = query.lower()
    best_key = None
    score = -1
    for key in HANDBOOK:
        key_words = key.lower().split()
        hit = sum(1 for w in key_words if w in query_lower)
        if hit > score:
            score = hit
            best_key = key
    if not best_key:
        return "No matching topic found.", list(HANDBOOK.keys())
    return format_paragraph(HANDBOOK[best_key]), list(HANDBOOK.keys())


# --------------------------- Market sim --------------------------- #


def seeded_random_walk(ticker: str, days: int = 60, start_price: float = 100.0) -> List[float]:
    random.seed(hash(ticker) % 10_000)
    price = start_price
    series = []
    for _ in range(days):
        drift = random.uniform(-0.02, 0.025)
        price *= 1 + drift
        price = max(price, 2.0)
        series.append(round(price, 2))
    return series


def sma(values: List[float], window: int) -> float:
    if len(values) < window:
        return statistics.mean(values)
    return statistics.mean(values[-window:])


def rsi(values: List[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    gains = []
    losses = []
    for i in range(1, period + 1):
        change = values[-i] - values[-i - 1]
        if change >= 0:
            gains.append(change)
        else:
            losses.append(-change)
    avg_gain = statistics.mean(gains) if gains else 0.0001
    avg_loss = statistics.mean(losses) if losses else 0.0001
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def analyze_ticker(ticker: str) -> Dict[str, float]:
    series = seeded_random_walk(ticker, 90, start_price=100)
    price = series[-1]
    short = sma(series, 10)
    long = sma(series, 30)
    momentum = price / series[-20] - 1 if len(series) >= 21 else 0.0
    indicator = {
        "price": price,
        "sma10": short,
        "sma30": long,
        "rsi14": rsi(series, 14),
        "momentum20": momentum * 100,
    }
    return indicator


# --------------------------- Trading --------------------------- #


@dataclass
class Position:
    qty: float
    cost_basis: float


@dataclass
class Portfolio:
    cash: float = 100_000.0
    positions: Dict[str, Position] = field(default_factory=dict)

    def value(self, quotes: Dict[str, float]) -> float:
        total = self.cash
        for ticker, pos in self.positions.items():
            total += pos.qty * quotes.get(ticker, pos.cost_basis)
        return total

    def buy(self, ticker: str, qty: float, price: float) -> str:
        cost = qty * price
        if cost > self.cash:
            return "Insufficient cash."
        self.cash -= cost
        pos = self.positions.get(ticker, Position(0, 0))
        new_qty = pos.qty + qty
        pos.cost_basis = (pos.cost_basis * pos.qty + cost) / new_qty
        pos.qty = new_qty
        self.positions[ticker] = pos
        return f"Bought {qty:.2f} {ticker} @ {price:.2f}"

    def sell(self, ticker: str, qty: float, price: float) -> str:
        if ticker not in self.positions or self.positions[ticker].qty < qty:
            return "Not enough shares."
        pos = self.positions[ticker]
        self.cash += qty * price
        pos.qty -= qty
        if pos.qty == 0:
            del self.positions[ticker]
        else:
            self.positions[ticker] = pos
        return f"Sold {qty:.2f} {ticker} @ {price:.2f}"


# --------------------------- Console UI --------------------------- #


def print_banner() -> None:
    print("=" * 64)
    print("AI Hedge Fund Assistant (offline demo)")
    print("Learn | Ask | Analyze | Paper Trade")
    print("=" * 64)


def show_help() -> None:
    print(
        textwrap.dedent(
            """
        Commands:
          help                       Show this help.
          learn                      List handbook topics.
          ask <question>             Q&A over the handbook.
          analyze <ticker>           Quick indicators on simulated data.
          buy <ticker> <qty>         Paper-buy shares at current sim price.
          sell <ticker> <qty>        Paper-sell shares.
          portfolio                  Show positions and PnL.
          exit                       Quit.
        """
        ).strip()
    )


def cmd_learn() -> None:
    print("Topics:")
    for key in HANDBOOK:
        print(f"- {key}")


def cmd_ask(question: str) -> None:
    answer, topics = search_handbook(question)
    print("\nAnswer:")
    print(format_paragraph(answer))
    print("\nYou can also ask about:")
    print(", ".join(topics))


def cmd_analyze(ticker: str) -> Dict[str, float]:
    data = analyze_ticker(ticker.upper())
    print(f"\n{ticker.upper()} snapshot ({datetime.utcnow().strftime('%Y-%m-%d')}):")
    print(f"  Price: {data['price']:.2f}")
    print(f"  SMA10 / SMA30: {data['sma10']:.2f} / {data['sma30']:.2f}")
    print(f"  RSI14: {data['rsi14']:.1f}")
    print(f"  20-day momentum: {data['momentum20']:.1f}%")
    bias = "Bullish" if data["sma10"] > data["sma30"] and data["rsi14"] < 70 else "Neutral"
    if data["rsi14"] < 35:
        bias = "Potential rebound"
    print(f"  Bias: {bias}")
    return data


def cmd_portfolio(port: Portfolio, quotes: Dict[str, float]) -> None:
    total_value = port.value(quotes)
    print("\nPortfolio")
    print(f"  Cash: {port.cash:,.2f}")
    if not port.positions:
        print("  No positions.")
    else:
        for tkr, pos in port.positions.items():
            px = quotes.get(tkr, pos.cost_basis)
            pnl = (px - pos.cost_basis) * pos.qty
            print(f"  {tkr}: {pos.qty:.2f} @ {pos.cost_basis:.2f} | Px {px:.2f} | PnL {pnl:,.2f}")
    print(f"  Total equity: {total_value:,.2f}")


def main() -> None:
    print_banner()
    show_help()
    port = Portfolio()
    cached_quotes: Dict[str, float] = {}

    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd == "help":
            show_help()
        elif cmd == "exit" or cmd == "quit":
            print("Goodbye.")
            break
        elif cmd == "learn":
            cmd_learn()
        elif cmd == "ask":
            question = " ".join(parts[1:]) if len(parts) > 1 else ""
            if not question:
                print("Ask needs a question, e.g., ask what is a hedge fund?")
                continue
            cmd_ask(question)
        elif cmd == "analyze":
            if len(parts) < 2:
                print("Usage: analyze <ticker>")
                continue
            tkr = parts[1]
            quotes = cmd_analyze(tkr)
            cached_quotes[tkr.upper()] = quotes["price"]
        elif cmd == "buy":
            if len(parts) < 3:
                print("Usage: buy <ticker> <qty>")
                continue
            tkr, qty = parts[1], float(parts[2])
            price = analyze_ticker(tkr)["price"]
            cached_quotes[tkr.upper()] = price
            print(port.buy(tkr.upper(), qty, price))
        elif cmd == "sell":
            if len(parts) < 3:
                print("Usage: sell <ticker> <qty>")
                continue
            tkr, qty = parts[1], float(parts[2])
            price = analyze_ticker(tkr)["price"]
            cached_quotes[tkr.upper()] = price
            print(port.sell(tkr.upper(), qty, price))
        elif cmd == "portfolio":
            cmd_portfolio(port, cached_quotes)
        else:
            print("Unknown command. Type help for options.")


if __name__ == "__main__":
    main()
