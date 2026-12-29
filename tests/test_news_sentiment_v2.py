"""Regression suite for Roast 5: context-aware financial headline sentiment,
asset relevance tightening, and real RSS pubDate preservation."""
from __future__ import annotations

import time
from email.utils import format_datetime
from datetime import datetime, timezone, timedelta

import pytest

from app import news


# 44 realistic crypto/macro/regulatory/reversal/noise headlines
# (headline, expected_sign: -1 bear, +1 bull, 0 neutral/ambiguous)
LABELED_HEADLINES: list[tuple[str, int]] = [
    # Reversal & contrast clauses (the exact failure mode from Roast 5!)
    ("Bitcoin Surrenders Part of Tuesday's Rally Past $48,000 After Hot November PCE Report", -1),
    ("BTC gives back gains after hawkish Fed minutes rattle markets", -1),
    ("Ether pares early surge as inflation surprise lifts Treasury yields", -1),
    ("Crypto market erases rally following hotter-than-expected CPI print", -1),
    ("Bitcoin reverses rally after hot PCE inflation report", -1),
    ("Bitcoin profit turns into loss as sellers push price below support", -1),
    ("Short-lived rally fades after SEC delays spot ETF ruling", -1),
    ("BTC climbs early but plunges after hot inflation report", -1),
    # Clear bullish crypto/macro headlines
    ("Bitcoin Christmas rebound above $50,000 brings $56,500 into focus", +1),
    ("Strategy Triples Weekly Bitcoin Buy With $1.5B Purchase", +1),
    ("Spot Bitcoin ETF sees record $950M daily inflow", +1),
    ("Ethereum upgrade launches smoothly on mainnet with strong adoption", +1),
    ("Fed signals rate cut as cooling inflation boosts risk assets", +1),
    ("Institutional fund managers boost BTC allocation amid inflows", +1),
    ("Major bank partnership launches crypto custody platform", +1),
    ("Bitcoin breakout sparks bullish accumulation across spot markets", +1),
    ("SEC approves spot Ethereum ETF filing in landmark ruling", +1),
    ("De-escalation ceasefire agreement lifts global risk markets", +1),
    ("Solana TVL hits record high on surge in DEX volume and adoption", +1),
    ("Binance announces BNB token burn ahead of schedule", +1),
    # Clear bearish crypto/macro/regulatory headlines
    ("China Proposes Wider Mining Definition in Fresh Crypto Crackdown", -1),
    ("DOJ Seizes 48 Domains Linked to Crypto Fraud Ring", -1),
    ("Exchange reports $120M hack and halts all withdrawals", -1),
    ("SEC lawsuit accuses crypto exchange of unregistered securities", -1),
    ("Stablecoin depeg triggers massive liquidation cascade", -1),
    ("Bankrupt lender files for collapse amid fraud investigation", -1),
    ("Hot CPI inflation sparks rate hike fears and crypto selloff", -1),
    ("New tariffs escalate trade war and hit risk assets", -1),
    ("ETF suffers third straight day of heavy outflows", -1),
    ("Critical smart contract exploit drains $40M from protocol", -1),
    ("Exchange outage halts BTC futures trading during crash", -1),
    ("Bitcoin fails to rally as bearish momentum deepens", -1),
    ("Regulator rejects spot altcoin ETF application", -1),
    ("SEC denies custody waiver for crypto broker", -1),
    # Negation cases
    ("Analyst says Bitcoin crash is not likely this quarter", +1),
    ("Exchange denies hack rumors after brief latency spike", +1),
    ("Bitcoin rally never materialized despite hype", -1),
    # Neutral / non-directional / HTML entities
    ("Weekly Bitcoin network difficulty adjustment scheduled for Sunday", 0),
    ("Conference panel discusses blockchain standards in Singapore", 0),
    ("What to know about crypto tax reporting deadlines in 2027", 0),
    ("Gold miner publishes quarterly geological survey report", 0),
    ("Bitcoin &#39;Christmas rebound&#39; brings $56,500 into focus", +1),
    ("BTC &amp; ETH ETF record inflows continue for fifth day", +1),
    ("SEC files lawsuit &amp; freezes assets after fraud probe", -1),
]


def test_sentiment_score_44_labeled_headlines():
    errors = []
    for hl, sign in LABELED_HEADLINES:
        s = news.sentiment_score(hl)
        assert -1.0 <= s <= 1.0, f"out of range: {s} for {hl}"
        if sign > 0 and s <= 0.0:
            errors.append((hl, sign, s))
        elif sign < 0 and s >= 0.0:
            errors.append((hl, sign, s))
        elif sign == 0 and abs(s) > 0.25:
            errors.append((hl, sign, s))
    # Require >= 95% exact polarity agreement (allows <=2 edge phrasings if any)
    acc = 1.0 - len(errors) / len(LABELED_HEADLINES)
    assert not errors, f"Sentiment failures ({acc:.1%}): {errors}"


def test_hot_pce_reversal_headline_strictly_negative():
    hl = "Bitcoin Surrenders Part of Tuesday's Rally Past $48,000 After Hot November PCE Report"
    s = news.sentiment_score(hl)
    assert s < -0.15, f"Expected clearly negative score for reversal+PCE, got {s}"


def test_bnb_relevance_no_generic_chain_token_noise():
    assert news.relevance("BNB", "New blockchain token launches on Sui") == 0.0
    assert news.relevance("BNB", "Supply chain logistics update in Asia") == 0.0
    assert news.relevance("BNB", "BNB Chain announces validator upgrade") == 1.0
    assert news.relevance("BNB", "Binance lists new spot pair") == 1.0


def test_rss_preserves_real_pubdate_and_flags_missing():
    old_dt = datetime.now(timezone.utc) - timedelta(hours=5)
    old_rfc = format_datetime(old_dt)
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test</title>
      <item>
        <title>Bitcoin &#39;Christmas rebound&#39; boosts BTC above $50,000</title>
        <pubDate>{old_rfc}</pubDate>
      </item>
      <item>
        <title>Ether ETF sees record inflow today</title>
      </item>
    </channel></rss>""".encode("utf-8")

    full = news.NewsSystem()
    before = time.time()
    # Only feed our XML to the first feed; return empty valid RSS for others
    empty_xml = b"<rss><channel></channel></rss>"
    calls = {"n": 0}

    def _opener(url, timeout):
        calls["n"] += 1
        return rss_xml if calls["n"] == 1 else empty_xml

    res = full.fetch_rss_feeds(opener=_opener)
    assert res["added"] >= 2
    by_hl = {it["headline"]: it for it in full.items if not it.get("synthetic")}
    btc_item = next(v for k, v in by_hl.items() if "Christmas rebound" in k)
    eth_item = next(v for k, v in by_hl.items() if "Ether ETF" in k)
    assert "&#39;" not in btc_item["headline"]
    assert btc_item["pub_time_missing"] is False
    assert abs(btc_item["ts"] - old_dt.timestamp()) < 5.0
    assert eth_item["pub_time_missing"] is True
    assert eth_item["ts"] >= before - 2.0
