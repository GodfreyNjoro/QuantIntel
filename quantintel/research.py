import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate(candles, minutes=15):
    if minutes <= 0:
        raise ValueError('Timeframe must be positive')
    frame = candles.copy()
    frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True, errors='raise')
    cols = ['open', 'high', 'low', 'close']
    frame[cols] = frame[cols].apply(pd.to_numeric, errors='raise')
    if frame.empty or frame.timestamp.isna().any() or not np.isfinite(frame[cols]).all().all():
        raise ValueError('Missing or nonfinite candle values')
    if frame.timestamp.duplicated().any():
        raise ValueError('Duplicate timestamps')
    if (frame[cols] <= 0).any().any() or (frame.high < frame[cols].max(axis=1)).any() or (frame.low > frame[cols].min(axis=1)).any():
        raise ValueError('Invalid OHLC values')
    if (frame.timestamp != frame.timestamp.dt.floor(f'{minutes}min')).any():
        raise ValueError('Off-grid timestamps')
    return frame.sort_values('timestamp').reset_index(drop=True)


def aggregate(frame, minutes, base=15):
    if minutes < base or minutes % base:
        raise ValueError('Target must be a multiple of base timeframe')
    frame = validate(frame, base).set_index('timestamp')
    groups = frame.resample(f'{minutes}min', label='left', closed='left')
    result = groups.agg({'open':'first','high':'max','low':'min','close':'last'})
    return result.loc[groups.close.count() == minutes // base].reset_index()


def analyze(frame, minutes=15):
    frame = validate(frame, minutes)
    step = pd.Timedelta(minutes=minutes)
    gaps = frame.timestamp.diff()
    returns = np.log(frame.close).diff().where(gaps == step)
    hour = frame.timestamp.dt.hour
    session = pd.cut(hour, [-1, 6, 12, 16, 23], labels=['00-06','07-12','13-16','17-23'])
    width = (frame.high.rolling(20).max() - frame.low.rolling(20).min()) / frame.close
    threshold = width.shift(1).rolling(100, min_periods=100).quantile(.2)
    compressed = (width <= threshold).where(threshold.notna())
    def number(value):
        return float(value) if pd.notna(value) and np.isfinite(value) else None
    return {'candles':len(frame), 'start':frame.timestamp.iloc[0].isoformat(), 'end':frame.timestamp.iloc[-1].isoformat(),
            'gap_events':int((gaps > step).sum()), 'unobserved_grid_slots':int(((gaps.dropna()/step)-1).clip(lower=0).sum()),
            'return_mean':number(returns.mean()), 'return_std':number(returns.std()),
            'compression_fraction':number(compressed.mean()),
            'utc_hour_buckets':{str(k):{'count':int(v.count()),'return_std':number(v.std())} for k,v in returns.groupby(session, observed=True)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frame = validate(pd.read_csv(args.csv))
    args.output.mkdir(parents=True, exist_ok=True)
    for minutes in (60, 240):
        aggregate(frame, minutes).to_csv(args.output / f'candles_{minutes}m.csv', index=False)
    (args.output / 'quality_report.json').write_text(json.dumps(analyze(frame), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
