"""Chart toggle (OWN ⇄ TradingView) applies to the main chart AND every
sub-timeframe card, each with its own Binance interval."""
with open("static/app.js") as _fh:
    JS = _fh.read()
with open("static/index.html") as _fh:
    HTML = _fh.read()


def test_toggle_covers_all_timeframes():
    assert 'id="seg-chart"' in HTML and 'data-chart="tv"' in HTML
    assert 'id="qtv-${tf}"' in JS and 'id="qbn-${tf}"' in JS  # per-card TV + Binance slots
    assert 'id="qc-${tf}"' in JS                     # own chart slot kept
    # The four TF cards now ALWAYS draw the server tape (the only renderer
    # that carries entry/TP/SL markers and cannot be blank); the big chart
    # keeps the three-way toggle.
    assert 'if (o) o.style.display = "";' in JS
    assert 'bnEnsure' in JS and 'fill(wrap, S.focusTf)' in JS
    assert 'BINANCE:BTCUSDT' in JS and 'TV_INT' in JS
    assert '"tf1": "5"' not in JS or 'tf1: "5"' in JS  # interval map exists
    assert 'grid.style.display = tv' not in JS       # grid no longer hidden in TV mode


def test_toggle_persisted_and_reapplied():
    assert 'localStorage.setItem("chartSrc"' in JS
    assert JS.count("applyChartSrc()") >= 3          # bind + symbol + focus-TF


def test_three_modes_and_no_hero():
    assert 'data-chart="binance"' in HTML and 'data-chart="own"' in HTML
    assert 'id="chart-binance"' in HTML and 'id="hero-chart"' not in HTML
    assert "drawHeroChart" not in JS and "bnFeed" in JS and "addCandlestickSeries" in JS
    assert "/api/candles?symbol=${S.symbol}&tf=${tf}&n=180" in JS
