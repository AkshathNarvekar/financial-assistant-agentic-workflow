# Price refresh report

Generated 2026-12-04 15:43 by `scripts/refresh_prices.py` (yfinance, public Yahoo data, no key). The original archive is untouched.

## Folder layout and splice rule

- Archive (unchanged): `C:\Users\aarya\mirofish_data\history`, `<SYMBOL>.NS.csv` plus `_NSEI.parquet`, ends 2024-02-23.
- Extension (new): `C:\Users\aarya\mirofish_data\history_ext` (env hint `LOCAL_HISTORY_EXT_PATH`), same file naming and columns (`Date,Open,High,Low,Close,Adj Close,Volume`), one CSV per symbol, plus `_NSEI.csv` (Nifty 50 index, the session calendar) and `_manifest.json` (per-symbol first/last date, rows, overlap result).
- `Close` is Yahoo's raw close (split-adjusted, dividends not applied), the same basis as the archive `Close` column.
- **Rule: extension rows replace archive rows on overlapping dates.** Merge by (symbol, date), extension first, archive fills earlier dates.
- Where the overlap check shows a basis shift (level ratio not 1, see below), the archive rows must be multiplied by `level_ratio` from `_manifest.json` before merging, otherwise the splice has a level jump. Returns agree either way.
- Symbols with no archive file under their own name (JIOFIN, ETERNAL, TMPV, extras) hold full history in the extension; the old-name archive files (ZOMATO, TATAMOTORS) are separate series and are not merged here.

## Counts

| Group | Requested | Written | Failed |
|---|---:|---:|---:|
| Full history (new/renamed Nifty 50 and extras) | 358 | 358 | 0 |
| Archive stocks from 2024-02-01 | 502 | 482 | 20 |
| **Total** | 860 | 840 | 20 |

Optional third group (top 800 by traded value not otherwise covered): done, 355 symbols requested.

## Last date available

| Last date | Symbols |
|---|---:|
| 2026-12-04 | 836 |
| 2026-12-03 | 2 |
| 2026-07-16 | 1 |
| 2026-05-11 | 1 |

Stale symbols (last bar more than 10 days before the run, likely delisted, merged or suspended): 2.

GSPL.NS (2026-05-11), JBCHEPHARM.NS (2026-07-16)

## Nifty 50

| Symbol | Archive history | Archive last | Extension history | Ext first | Ext last |
|---|---|---|---|---|---|
| HDFCBANK.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ICICIBANK.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| RELIANCE.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BHARTIARTL.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| LT.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| SBIN.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| INFY.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| AXISBANK.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| KOTAKBANK.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BAJFINANCE.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| M&M.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ITC.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ETERNAL.NS | alias ZOMATO.NS | 2024-02-23 | yes | 2021-07-23 | 2026-12-04 |
| TCS.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| SUNPHARMA.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| TITAN.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| HINDUNILVR.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| TATASTEEL.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| MARUTI.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| NTPC.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ADANIPORTS.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BEL.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| HINDALCO.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| SHRIRAMFIN.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BSE.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| HCLTECH.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ULTRACEMCO.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| JSWSTEEL.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| POWERGRID.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BAJAJ-AUTO.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| GRASIM.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| INDIGO.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ASIANPAINT.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| COALINDIA.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| BAJAJFINSV.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ADANIENT.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| EICHERMOT.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| NESTLEIND.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| TECHM.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| ONGC.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| APOLLOHOSP.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| TRENT.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| SBILIFE.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| CIPLA.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| DRREDDY.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| MAXHEALTH.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| JIOFIN.NS | no | - | yes | 2023-08-21 | 2026-12-04 |
| TATACONSUM.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |
| TMPV.NS | alias TATAMOTORS.NS | 2024-02-23 | yes | 1991-01-02 | 2026-12-04 |
| HDFCLIFE.NS | yes | 2024-02-23 | yes | 2024-02-01 | 2026-12-04 |

Nifty 50 with extension history: 50/50. With any history (archive, alias or extension): 50/50.

## Splice check (2024-02-01 to 2024-02-23)

Symbols checked: 479 (archive and extension both have bars in the window). No overlap: 4. Return agreement: 479 ok, 0 flagged (a daily return differing by more than 0.5%). Basis shift (level ratio off 1 by more than 0.5%, a split or bonus after the archive was cut): 64.

### Basis shifts (rescale archive by the ratio before merging)

| Symbol | Level ratio (ext / archive) |
|---|---:|
| ADANIPOWER.NS | 0.2000 |
| ANGELONE.NS | 0.1000 |
| ASHOKLEY.NS | 0.5000 |
| BAJFINANCE.NS | 0.1000 |
| BDL.NS | 0.5000 |
| BEML.NS | 0.5000 |
| BPCL.NS | 0.5000 |
| BRIGADE.NS | 0.7500 |
| BSE.NS | 0.3333 |
| CAMS.NS | 0.2000 |
| CANBK.NS | 0.2000 |
| CDSL.NS | 0.5000 |
| CGCL.NS | 0.2500 |
| COFORGE.NS | 0.2000 |
| CONCORDBIO.NS | 0.5000 |
| CUB.NS | 0.7500 |
| DRREDDY.NS | 0.2000 |
| EASEMYTRIP.NS | 0.5000 |
| ECLERX.NS | 0.5000 |
| GAEL.NS | 0.5000 |
| GODFRYPHLP.NS | 0.3333 |
| GPIL.NS | 0.2000 |
| HDFCAMC.NS | 0.5000 |
| HDFCBANK.NS | 0.5000 |
| HINDPETRO.NS | 0.6667 |
| IGL.NS | 0.5000 |
| IRB.NS | 0.5000 |
| ITC.NS | 0.9629 |
| JBMA.NS | 0.5000 |
| JINDALSAW.NS | 0.5000 |
| KARURVYSYA.NS | 0.8333 |
| KIMS.NS | 0.2000 |
| KOTAKBANK.NS | 0.2000 |
| KSB.NS | 0.2000 |
| LALPATHLAB.NS | 0.5000 |
| LICI.NS | 0.5000 |
| MAZDOCK.NS | 0.5000 |
| MCX.NS | 0.2000 |
| METROPOLIS.NS | 0.2500 |
| MOTHERSON.NS | 0.6667 |
| MOTILALOFS.NS | 0.2500 |
| MSUMI.NS | 0.6667 |
| NAUKRI.NS | 0.2000 |
| NAZARA.NS | 0.2500 |
| NBCC.NS | 0.6667 |
| NESTLEIND.NS | 0.5000 |
| NMDC.NS | 0.3333 |
| OIL.NS | 0.6667 |
| PATANJALI.NS | 0.3333 |
| PERSISTENT.NS | 0.5000 |
| PHOENIXLTD.NS | 0.5000 |
| PIDILITIND.NS | 0.5000 |
| RELIANCE.NS | 0.5000 |
| RITES.NS | 0.5000 |
| SAPPHIRE.NS | 0.2000 |
| SHRIRAMFIN.NS | 0.2000 |
| SIEMENS.NS | 0.5870 |
| TATAINVEST.NS | 0.1000 |
| TECHM.NS | 0.5000 |
| VBL.NS | 0.4000 |
| VMART.NS | 0.2500 |
| WIPRO.NS | 0.5000 |
| ZFCVINDIA.NS | 0.1667 |
| ZYDUSWELL.NS | 0.2000 |

## Failures and what remains uncovered

Failed symbols: 20. These returned no data (typically delisted, merged or renamed) or kept erroring after retries.

AEGISCHEM.NS, CENTURYTEX.NS, GLS.NS, GMRINFRA.NS, GUJGASLTD.NS, IBULHSGFIN.NS, IDFC.NS, INFIBEAM.NS, ISEC.NS, L&TFH.NS, LAXMIMACH.NS, LTIM.NS, MCDOWELL-N.NS, PEL.NS, SUVENPHAR.NS, SWANENERGY.NS, TATAMOTORS.NS, TATAMTRDVR.NS, TV18BRDCST.NS, ZOMATO.NS

Still without prices after this refresh:

- 20 archive stocks got no extension data (history ends 2024-02-23 unless the panel cache has them): AEGISCHEM.NS, CENTURYTEX.NS, GLS.NS, GMRINFRA.NS, GUJGASLTD.NS, IBULHSGFIN.NS, IDFC.NS, INFIBEAM.NS, ISEC.NS, L&TFH.NS, LAXMIMACH.NS, LTIM.NS, MCDOWELL-N.NS, PEL.NS, SUVENPHAR.NS, SWANENERGY.NS, TATAMOTORS.NS, TATAMTRDVR.NS, TV18BRDCST.NS, ZOMATO.NS.
- Nifty 50 without extension data: none.
- 1126 of 2225 classified stocks in latest.csv still have no price file anywhere (archive, panel cache or extension); those outside the top 800 by traded value were not requested.
- Delisted and merged names are absent from Yahoo as well: survivorship bias remains.

