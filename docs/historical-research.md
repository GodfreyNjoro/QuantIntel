# Historical market research

Twelve Data is the only market-price source. Acquire historical and live
five-minute candles using the shared-budget collector. See
[Phase 7](phase7-history.md) and the [rate-limit guide](rate-limits.md).

```powershell
python -m quantintel.collect backfill --symbols USD/CAD --start 2023-12-22 --end 2026-12-22 --wait-for-budget
python -m quantintel.phase7 audit --symbols USD/CAD --start 2023-12-22 --end 2026-12-22 --features
```

The old external downloader and arbitrary-source CSV ingestion commands are
retired. Training, walk-forward evaluation, forward drift and prediction use
the stored Twelve Data rows, with no alternate-provider or raw CSV input.
Generic descriptive CSV analysis utilities remain for trusted exports from
the same feed; they neither write market prices nor train production research
bundles.

UTC timestamps denote candle opens; aggregate features become available at
interval end. Distinguish conventional FX open-session missing intervals
from holidays and provider-specific sessions. Do not fill missing prices.
