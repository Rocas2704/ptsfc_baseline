"""Fixed-run Open-Meteo forecasts, cached with request/retrieval provenance."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

STATION = (50.0261, 8.5431)
# A fixed regional grid, not power-capacity weights or generation forecasts.
GERMANY = [(54., 9.), (53., 12.), (51.5, 7.5), (51.5, 12.), (49., 8.), (48.5, 11.5)]
VARIABLES = ['temperature_2m', 'wind_speed_10m', 'wind_speed_100m', 'shortwave_radiation']
SINGLE = 'https://single-runs-api.open-meteo.com/v1/forecast'
ENSEMBLE = 'https://ensemble-api.open-meteo.com/v1/ensemble'


class ForecastUnavailable(RuntimeError):
    pass


class NWPClient:
    def __init__(self, cache_dir, offline=False, model='ecmwf_ifs'):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.offline, self.model = offline, model
        self.session = requests.Session()
        self.requests = []

    def request(self, url, params, refresh=False, cached_only=False):
        key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
        path = self.cache / f'{key}.json'
        if path.exists() and not refresh:
            record = json.loads(path.read_text(encoding='utf-8'))
            self.requests.append({k: record[k] for k in ('url', 'params', 'retrieved_at', 'sha256')})
            return record
        if self.offline or cached_only:
            raise ForecastUnavailable(f'No cached forecast for {params.get("run", "ensemble snapshot")}')
        last = None
        for attempt in range(3):
            try:
                response = self.session.get(url, params=params, timeout=(10, 60))
                if response.status_code in (400, 401, 403, 404):
                    raise ForecastUnavailable(f'HTTP {response.status_code}: {response.text[:500]}')
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and data.get('error'):
                    raise ForecastUnavailable(str(data.get('reason')))
                record = dict(url=url, params=params, retrieved_at=pd.Timestamp.now(tz='UTC').isoformat(),
                              sha256=hashlib.sha256(response.content).hexdigest(), data=data)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(record), encoding='utf-8')
                tmp.replace(path)
                if url == ENSEMBLE:
                    snapshots = self.cache / 'ensemble_snapshots'
                    snapshots.mkdir(exist_ok=True)
                    stamp = pd.Timestamp(record['retrieved_at']).strftime('%Y%m%dT%H%M%S%fZ')
                    (snapshots / f'{key}_{stamp}.json').write_text(json.dumps(record), encoding='utf-8')
                self.requests.append({k: record[k] for k in ('url', 'params', 'retrieved_at', 'sha256')})
                time.sleep(.15)
                return record
            except (requests.RequestException, ValueError, ForecastUnavailable) as exc:
                last = exc
                if isinstance(exc, ForecastUnavailable):
                    break
                time.sleep(1 + attempt)
        raise ForecastUnavailable(str(last))

    def fixed_run(self, origin):
        origin = pd.Timestamp(origin).normalize()
        # Tuesday 00UTC + a conservative 12h publication allowance.
        run = origin.tz_localize('UTC') - pd.Timedelta(days=1)
        if run + pd.Timedelta(hours=12) > pd.Timestamp.now(tz='UTC'):
            raise ForecastUnavailable(f'Run {run} not yet available under the 12h publication rule')
        sites = [STATION] + GERMANY
        params = dict(latitude=','.join(str(p[0]) for p in sites),
                      longitude=','.join(str(p[1]) for p in sites),
                      hourly=','.join(VARIABLES), models=self.model,
                      run=run.strftime('%Y-%m-%dT%H:%M'),
                      forecast_days=7,
                      timezone='UTC', wind_speed_unit='ms', temperature_unit='celsius')
        record = self.request(SINGLE, params)
        data = record['data']
        if not isinstance(data, list) or len(data) != len(sites):
            raise ForecastUnavailable('Expected seven forecast locations')
        frames = []
        for location in data:
            if location.get('hourly_units', {}).get('wind_speed_10m') != 'm/s':
                raise ForecastUnavailable('Wind units are not m/s')
            frame = pd.DataFrame(location['hourly'])
            frame['time'] = pd.to_datetime(frame.time, utc=True)
            frame[VARIABLES] = frame[VARIABLES].apply(pd.to_numeric, errors='coerce').astype(float)
            frames.append(frame.set_index('time'))
        return run, record, frames

    def ensemble_snapshot(self, origin, refresh=False, cached_only=False):
        """Archive current members. Historical replay requires retrieval before cutoff.

        The public member endpoint has no documented fixed-run parameter. It is
        deliberately never used to manufacture historical ensemble forecasts.
        """
        origin = pd.Timestamp(origin).normalize()
        params = dict(latitude=STATION[0], longitude=STATION[1],
                      hourly='temperature_2m,wind_speed_10m', models='ecmwf_ifs025',
                      start_date=origin.strftime('%Y-%m-%d'),
                      end_date=(origin + pd.Timedelta(days=3)).strftime('%Y-%m-%d'),
                      timezone='UTC', wind_speed_unit='ms')
        record = self.request(ENSEMBLE, params, refresh=refresh, cached_only=cached_only)
        cutoff = origin.tz_localize('UTC')
        if pd.Timestamp(record['retrieved_at']) > cutoff:
            key = hashlib.sha256(json.dumps([ENSEMBLE, params], sort_keys=True).encode()).hexdigest()
            for archived in sorted((self.cache / 'ensemble_snapshots').glob(f'{key}_*.json'), reverse=True):
                old = json.loads(archived.read_text(encoding='utf-8'))
                if pd.Timestamp(old['retrieved_at']) <= cutoff:
                    record = old
                    break
            else:
                raise ForecastUnavailable('No ensemble snapshot acquired before forecast cutoff')
        if record['data'].get('hourly_units', {}).get('wind_speed_10m') != 'm/s':
            raise ForecastUnavailable('Ensemble wind units are not m/s')
        self.requests[-1] = {k: record[k] for k in ('url', 'params', 'retrieved_at', 'sha256')}
        frame = pd.DataFrame(record['data']['hourly'])
        frame['time'] = pd.to_datetime(frame.time, utc=True)
        for col in frame.columns.drop('time'):
            frame[col] = pd.to_numeric(frame[col], errors='coerce').astype(float)
        frame = frame.set_index('time')
        return record, frame


def weather_features(frames, valid_time):
    row = frames[0].reindex([valid_time]).iloc[0]
    return float(row.temperature_2m), float(row.wind_speed_10m)


def energy_features(frames, valid_time):
    regional = pd.DataFrame([f.reindex([valid_time]).iloc[0] for f in frames[1:]])
    if regional[VARIABLES].isna().any().any():
        return dict(national_temperature=np.nan, national_wind_proxy=np.nan, national_solar=np.nan)
    return dict(national_temperature=float(regional.temperature_2m.mean()),
                national_wind_proxy=float((regional.wind_speed_100m.clip(0, 25) ** 3).mean()),
                national_solar=float(regional.shortwave_radiation.mean()))
