# Step 1A/1B purge ledger — deleted vs upgraded

Generated: 2026-12-07 13:16:39 UTC
Protocol: rules: OOS_EV<=0 | collinear |r|>0.70 | lagging

- Candidates ablated: **97** (82 shipped formulas + 15 upgraded estimators, 20 cells each = 4 assets x 5 TFs)
- Retained by absolute rule: **0**
- Deleted: **97**

## Deletion reasons (contract rules)

| rule | count |
|---|---|
| OOS_EV<=0 | 92 |
| silent | 5 |

## Per-module outcome

| module | candidates | retained | deleted | best pooled OOS EV |
|---|---|---|---|---|
| EMO | 21 | 0 | 21 | -0.2041 |
| EST | 15 | 0 | 15 | -0.2031 |
| HEDGE | 5 | 0 | 5 | -0.2122 |
| MATH | 34 | 0 | 34 | -0.2051 |
| PHYS | 22 | 0 | 22 | -0.2030 |

## Full deletion table (sorted by pooled OOS EV)

| key | IS EV | OOS EV | pos cells | reason |
|---|---|---|---|---|
| PHYS:P19 | -0.1866 | -0.2030 | 0/20 | OOS_EV<=0 (pooled -0.20299 over 13976 trades, 0/20 cells positive) |
| EST:kalman | -0.2017 | -0.2031 | 0/20 | OOS_EV<=0 (pooled -0.20309 over 13976 trades, 0/20 cells positive) |
| EMO:E3 | -0.1905 | -0.2041 | 0/20 | OOS_EV<=0 (pooled -0.20410 over 13976 trades, 0/20 cells positive) |
| MATH:F43 | -0.1963 | -0.2051 | 0/20 | OOS_EV<=0 (pooled -0.20514 over 13976 trades, 0/20 cells positive) |
| MATH:F24 | -0.1908 | -0.2057 | 0/20 | OOS_EV<=0 (pooled -0.20566 over 13976 trades, 0/20 cells positive) |
| MATH:F23 | -0.2006 | -0.2057 | 0/20 | OOS_EV<=0 (pooled -0.20571 over 13976 trades, 0/20 cells positive) |
| EMO:E2 | -0.2014 | -0.2060 | 0/20 | OOS_EV<=0 (pooled -0.20596 over 13976 trades, 0/20 cells positive) |
| EMO:E18 | -0.1943 | -0.2066 | 0/20 | OOS_EV<=0 (pooled -0.20658 over 13976 trades, 0/20 cells positive) |
| MATH:F25 | -0.1962 | -0.2068 | 0/20 | OOS_EV<=0 (pooled -0.20683 over 13976 trades, 0/20 cells positive) |
| MATH:F44 | -0.1860 | -0.2074 | 0/20 | OOS_EV<=0 (pooled -0.20739 over 13976 trades, 0/20 cells positive) |
| MATH:F12 | -0.2038 | -0.2080 | 0/20 | OOS_EV<=0 (pooled -0.20798 over 13976 trades, 0/20 cells positive) |
| MATH:F40 | -0.2041 | -0.2086 | 0/20 | OOS_EV<=0 (pooled -0.20856 over 13976 trades, 0/20 cells positive) |
| EST:fpd | -0.2044 | -0.2087 | 0/20 | OOS_EV<=0 (pooled -0.20870 over 13976 trades, 0/20 cells positive) |
| EST:mom | -0.2046 | -0.2089 | 0/20 | OOS_EV<=0 (pooled -0.20890 over 13976 trades, 0/20 cells positive) |
| EST:vwap_dev | -0.2053 | -0.2097 | 0/20 | OOS_EV<=0 (pooled -0.20965 over 13976 trades, 0/20 cells positive) |
| MATH:F42 | -0.1914 | -0.2097 | 0/20 | OOS_EV<=0 (pooled -0.20972 over 13976 trades, 0/20 cells positive) |
| MATH:F1 | -0.2040 | -0.2098 | 0/20 | OOS_EV<=0 (pooled -0.20983 over 13976 trades, 0/20 cells positive) |
| EST:donchian | -0.2077 | -0.2102 | 0/20 | OOS_EV<=0 (pooled -0.21016 over 13976 trades, 0/20 cells positive) |
| PHYS:P20 | -0.1909 | -0.2104 | 0/20 | OOS_EV<=0 (pooled -0.21045 over 13976 trades, 0/20 cells positive) |
| PHYS:P12 | -0.1994 | -0.2106 | 0/20 | OOS_EV<=0 (pooled -0.21057 over 13976 trades, 0/20 cells positive) |
| MATH:F37 | -0.2016 | -0.2106 | 0/20 | OOS_EV<=0 (pooled -0.21061 over 13976 trades, 0/20 cells positive) |
| EST:tod | -0.1936 | -0.2109 | 0/20 | OOS_EV<=0 (pooled -0.21086 over 13976 trades, 0/20 cells positive) |
| MATH:F36 | -0.2017 | -0.2109 | 0/20 | silent (never varies — no information) |
| PHYS:P17 | -0.1927 | -0.2109 | 0/20 | OOS_EV<=0 (pooled -0.21092 over 13976 trades, 0/20 cells positive) |
| PHYS:P13 | -0.1949 | -0.2109 | 0/20 | OOS_EV<=0 (pooled -0.21095 over 13976 trades, 0/20 cells positive) |
| MATH:F31 | -0.1916 | -0.2110 | 0/20 | OOS_EV<=0 (pooled -0.21096 over 13976 trades, 0/20 cells positive) |
| MATH:F5 | -0.1917 | -0.2110 | 0/20 | OOS_EV<=0 (pooled -0.21103 over 13976 trades, 0/20 cells positive) |
| EST:lead | -0.2003 | -0.2111 | 0/20 | OOS_EV<=0 (pooled -0.21111 over 13976 trades, 0/20 cells positive) |
| EST:streak | -0.1917 | -0.2114 | 0/20 | OOS_EV<=0 (pooled -0.21138 over 13976 trades, 0/20 cells positive) |
| PHYS:P7 | -0.1910 | -0.2114 | 0/20 | OOS_EV<=0 (pooled -0.21145 over 13976 trades, 0/20 cells positive) |
| MATH:F19 | -0.1956 | -0.2115 | 0/20 | OOS_EV<=0 (pooled -0.21153 over 13976 trades, 0/20 cells positive) |
| MATH:F26 | -0.1962 | -0.2116 | 0/20 | OOS_EV<=0 (pooled -0.21157 over 13976 trades, 0/20 cells positive) |
| MATH:F15 | -0.1921 | -0.2118 | 0/20 | OOS_EV<=0 (pooled -0.21180 over 13976 trades, 0/20 cells positive) |
| PHYS:P15 | -0.1962 | -0.2119 | 0/20 | OOS_EV<=0 (pooled -0.21189 over 13976 trades, 0/20 cells positive) |
| HEDGE:TRACER | -0.1996 | -0.2122 | 0/20 | OOS_EV<=0 (pooled -0.21217 over 13976 trades, 0/20 cells positive) |
| MATH:F38 | -0.1980 | -0.2123 | 0/20 | OOS_EV<=0 (pooled -0.21230 over 13976 trades, 0/20 cells positive) |
| MATH:F9 | -0.1989 | -0.2134 | 0/20 | OOS_EV<=0 (pooled -0.21341 over 13976 trades, 0/20 cells positive) |
| PHYS:P5 | -0.1907 | -0.2135 | 0/20 | OOS_EV<=0 (pooled -0.21351 over 13976 trades, 0/20 cells positive) |
| EMO:E15 | -0.2044 | -0.2135 | 0/20 | OOS_EV<=0 (pooled -0.21354 over 13976 trades, 0/20 cells positive) |
| MATH:F3 | -0.1957 | -0.2135 | 0/20 | OOS_EV<=0 (pooled -0.21354 over 13976 trades, 0/20 cells positive) |
| MATH:F39 | -0.2057 | -0.2137 | 0/20 | OOS_EV<=0 (pooled -0.21367 over 13976 trades, 0/20 cells positive) |
| MATH:F6 | -0.1930 | -0.2137 | 0/20 | OOS_EV<=0 (pooled -0.21370 over 13976 trades, 0/20 cells positive) |
| EST:ou_z | -0.1850 | -0.2138 | 0/20 | OOS_EV<=0 (pooled -0.21379 over 13976 trades, 0/20 cells positive) |
| MATH:F22 | -0.1858 | -0.2140 | 0/20 | OOS_EV<=0 (pooled -0.21395 over 13976 trades, 0/20 cells positive) |
| PHYS:P8 | -0.1907 | -0.2140 | 0/20 | OOS_EV<=0 (pooled -0.21395 over 13976 trades, 0/20 cells positive) |
| PHYS:P9 | -0.1980 | -0.2145 | 0/20 | OOS_EV<=0 (pooled -0.21446 over 13976 trades, 0/20 cells positive) |
| MATH:F2 | -0.1943 | -0.2148 | 0/20 | OOS_EV<=0 (pooled -0.21481 over 13976 trades, 0/20 cells positive) |
| MATH:F16 | -0.1956 | -0.2150 | 0/20 | OOS_EV<=0 (pooled -0.21500 over 13976 trades, 0/20 cells positive) |
| PHYS:P16 | -0.1928 | -0.2150 | 0/20 | OOS_EV<=0 (pooled -0.21505 over 13976 trades, 0/20 cells positive) |
| PHYS:P1 | -0.1993 | -0.2153 | 0/20 | OOS_EV<=0 (pooled -0.21534 over 13976 trades, 0/20 cells positive) |
| EST:resmom | -0.2024 | -0.2155 | 0/20 | silent (never varies — no information) |
| PHYS:P4 | -0.1987 | -0.2157 | 0/20 | OOS_EV<=0 (pooled -0.21565 over 13976 trades, 0/20 cells positive) |
| PHYS:P14 | -0.1971 | -0.2157 | 0/20 | OOS_EV<=0 (pooled -0.21569 over 13976 trades, 0/20 cells positive) |
| EST:obi | -0.2038 | -0.2159 | 0/20 | OOS_EV<=0 (pooled -0.21588 over 13976 trades, 0/20 cells positive) |
| MATH:F4 | -0.1853 | -0.2162 | 0/20 | OOS_EV<=0 (pooled -0.21618 over 13976 trades, 0/20 cells positive) |
| PHYS:P11 | -0.2052 | -0.2163 | 0/20 | OOS_EV<=0 (pooled -0.21627 over 13976 trades, 0/20 cells positive) |
| EST:rsi | -0.1827 | -0.2164 | 0/20 | OOS_EV<=0 (pooled -0.21639 over 13976 trades, 0/20 cells positive) |
| PHYS:UFP | -0.1963 | -0.2164 | 0/20 | OOS_EV<=0 (pooled -0.21644 over 13976 trades, 0/20 cells positive) |
| MATH:F13 | -0.1851 | -0.2165 | 0/20 | OOS_EV<=0 (pooled -0.21655 over 13976 trades, 0/20 cells positive) |
| PHYS:P3 | -0.1958 | -0.2166 | 0/20 | OOS_EV<=0 (pooled -0.21660 over 13976 trades, 0/20 cells positive) |
| MATH:F14 | -0.1997 | -0.2175 | 0/20 | OOS_EV<=0 (pooled -0.21746 over 13976 trades, 0/20 cells positive) |
| MATH:F18 | -0.2011 | -0.2175 | 0/20 | OOS_EV<=0 (pooled -0.21751 over 13976 trades, 0/20 cells positive) |
| MATH:F27 | -0.1897 | -0.2177 | 0/20 | OOS_EV<=0 (pooled -0.21768 over 13976 trades, 0/20 cells positive) |
| MATH:F7 | -0.1903 | -0.2178 | 0/20 | OOS_EV<=0 (pooled -0.21784 over 13976 trades, 0/20 cells positive) |
| MATH:F17 | -0.1899 | -0.2180 | 0/20 | OOS_EV<=0 (pooled -0.21802 over 13976 trades, 0/20 cells positive) |
| HEDGE:IFR | -0.1987 | -0.2182 | 0/20 | OOS_EV<=0 (pooled -0.21820 over 13976 trades, 0/20 cells positive) |
| HEDGE:SMDI | -0.1987 | -0.2182 | 0/20 | OOS_EV<=0 (pooled -0.21820 over 13976 trades, 0/20 cells positive) |
| MATH:F8 | -0.2069 | -0.2184 | 0/20 | OOS_EV<=0 (pooled -0.21837 over 13976 trades, 0/20 cells positive) |
| HEDGE:DPAD | -0.2014 | -0.2188 | 0/20 | OOS_EV<=0 (pooled -0.21883 over 13976 trades, 0/20 cells positive) |
| HEDGE:COMBINED | -0.1979 | -0.2190 | 0/20 | OOS_EV<=0 (pooled -0.21905 over 13976 trades, 0/20 cells positive) |
| MATH:F11 | -0.2018 | -0.2196 | 0/20 | OOS_EV<=0 (pooled -0.21962 over 13976 trades, 0/20 cells positive) |
| MATH:F10 | -0.1992 | -0.2197 | 0/20 | OOS_EV<=0 (pooled -0.21973 over 13976 trades, 0/20 cells positive) |
| PHYS:P18 | -0.1999 | -0.2199 | 0/20 | OOS_EV<=0 (pooled -0.21989 over 13976 trades, 0/20 cells positive) |
| EST:wick | -0.2017 | -0.2200 | 0/20 | OOS_EV<=0 (pooled -0.21997 over 13976 trades, 0/20 cells positive) |
| EMO:E13 | -0.2014 | -0.2202 | 0/20 | OOS_EV<=0 (pooled -0.22022 over 13976 trades, 0/20 cells positive) |
| EST:vpd | -0.1941 | -0.2208 | 0/20 | OOS_EV<=0 (pooled -0.22083 over 13976 trades, 0/20 cells positive) |
| PHYS:P6 | -0.2024 | -0.2212 | 0/20 | OOS_EV<=0 (pooled -0.22116 over 13976 trades, 0/20 cells positive) |
| EMO:E17 | -0.2020 | -0.2220 | 0/20 | OOS_EV<=0 (pooled -0.22196 over 13976 trades, 0/20 cells positive) |
| EMO:E6 | -0.2027 | -0.2220 | 0/20 | OOS_EV<=0 (pooled -0.22199 over 13976 trades, 0/20 cells positive) |
| EMO:E1 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E10 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E11 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E12 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E14 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E16 | -0.2026 | -0.2221 | 0/20 | silent (never varies — no information) |
| EMO:E19 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E20 | -0.2026 | -0.2221 | 0/20 | silent (never varies — no information) |
| EMO:E4 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E5 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E7 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E8 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EMO:E9 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| EST:ffd | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| PHYS:P10 | -0.2005 | -0.2221 | 0/20 | silent (never varies — no information) |
| PHYS:P2 | -0.2026 | -0.2221 | 0/20 | OOS_EV<=0 (pooled -0.22208 over 13976 trades, 0/20 cells positive) |
| PHYS:P21 | -0.2006 | -0.2223 | 0/20 | OOS_EV<=0 (pooled -0.22226 over 13976 trades, 0/20 cells positive) |
| EMO:E21 | -0.2007 | -0.2232 | 0/20 | OOS_EV<=0 (pooled -0.22323 over 13976 trades, 0/20 cells positive) |

## Disclosed fallback (engine features only — does NOT pass GATE 2)

Reason: absolute rule (OOS_EV>0) deleted all 97 candidates; fallback = top-8 upgraded estimators by pooled IS EV (OOS never used to select), |corr|>0.70 purged — GATE 2 still evaluated against the absolute rule and FAILS for these members

| feature | IS EV | OOS EV |
|---|---|---|
| EST:kalman | -0.2017 | -0.2031 |
| EST:lead | -0.2003 | -0.2111 |
| EST:ou_z | -0.1850 | -0.2138 |
| EST:rsi | -0.1827 | -0.2164 |
| EST:streak | -0.1917 | -0.2114 |
| EST:tod | -0.1936 | -0.2109 |
| EST:vpd | -0.1941 | -0.2208 |
| EST:wick | -0.2017 | -0.2200 |

## Upgraded estimator block (what was added in Step 1B)

Directional (ablated): mom, ffd, ou_z, kalman, obi, wick, vpd, resmom, fpd, donchian, rsi, vwap_dev, streak, tod, lead.

Regime keys (filters/R:R regime — never forced into a direction): hurst, entropy, kurt, corr_break, kinetic.