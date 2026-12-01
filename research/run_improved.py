"""Walk-forward calibration/NWP experiments and a checked Wednesday submission.

Run from any directory. Network requests are cached; --offline replays caches.
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG, QCOLS, QUANTILES, TARGETS, HORIZONS
from check_submission import check_df
from run_pipeline import build_submission, run_r_check
from ptsfc.models import forecast_all, ENERGY_SLOTS
from ptsfc.data_energy import load_energy_data
from ptsfc.data_weather import load_weather_data
from ptsfc.utils import resolve_forecast_date, mean_qs
from calibration import past_rows, calibrated_quantiles, empirical_nwp, emos_quantiles, ridge_energy_quantiles
from nwp import NWPClient, ForecastUnavailable, weather_features, energy_features

ROOT = Path(__file__).resolve().parents[1]   # project root; this script lives in research/
FEATURES = ['national_temperature', 'national_wind_proxy', 'national_solar']


def valid_time(row, origin):
    if row['target'] in ('temperature', 'wind'):
        return origin.tz_localize('UTC') + pd.Timedelta(hours=24 + int(row['horizon']))
    days, hour = ENERGY_SLOTS[int(row['horizon'])]
    return (origin + pd.Timedelta(days=days, hours=hour)).tz_localize('Europe/Berlin').tz_convert('UTC')


def attach_times(frame):
    frame = frame.copy()
    frame['origin'] = pd.to_datetime(frame.origin)
    frame['valid_time'] = [valid_time(r, r['origin']) for r in frame.to_dict('records')]
    frame['available_at'] = frame.valid_time + pd.Timedelta(hours=24)
    return frame


def score(frame):
    frame = frame.loc[frame.obs.notna()].copy()
    frame['qs'] = mean_qs(frame[QCOLS].to_numpy(float), frame.obs.to_numpy(float))
    frame['in50'] = frame.obs.between(frame['q0.25'], frame['q0.75'])
    frame['in95'] = frame.obs.between(frame['q0.025'], frame['q0.975'])
    return frame


def candidate(row, model, q, training, fallback=False, **extra):
    r = dict(row, model=model, fallback=fallback, n_calibration=len(training), **extra)
    if q is not None:
        r.update(zip(QCOLS, np.sort(np.asarray(q, float))))
    r['calibration_latest_available'] = training.available_at.max() if len(training) else pd.NaT
    return r


def build_candidates(base, nwp, cutoff_for_current, ensembles=None):
    """Generate every historical prediction with only previously released outcomes."""
    rows = []
    for origin, group in base.groupby('origin', sort=True):
        cutoff = min(origin.tz_localize('UTC'), cutoff_for_current)
        for row in group.to_dict('records'):
            if row['model'] != 'model':
                rows.append(candidate(row, row['model'], None, base.iloc[:0]))
                continue
            rows.append(candidate(row, 'baseline', None, base.iloc[:0]))
            hist = past_rows(base.loc[base.model.eq('model')], row['target'], cutoff)
            for method in ('bias', 'quantile'):
                q, fallback = calibrated_quantiles(row, hist, method)
                rows.append(candidate(row, f'rolling_{method}', q, hist, fallback))
            if ensembles is not None and len(ensembles):
                es = ensembles.loc[ensembles.origin.eq(origin) & ensembles.target.eq(row['target'])
                                   & ensembles.horizon.eq(row['horizon'])]
                if len(es):
                    erow = es.iloc[0].to_dict()
                    rows.append(candidate(erow, 'ensemble_raw', None, base.iloc[:0]))
                    ehist = past_rows(ensembles, row['target'], cutoff)
                    distributions = ['normal'] if row['target'] == 'temperature' else ['truncnorm', 'lognormal']
                    for dist in distributions:
                        q = emos_quantiles(erow, ehist, dist)
                        if q is not None:
                            rows.append(candidate(erow, f'ensemble_{dist}', q, ehist))
            x = nwp.loc[(nwp.origin == origin) & nwp.target.eq(row['target']) & (nwp.horizon == row['horizon'])]
            if x.empty:
                continue
            nrow = dict(row, **{k: v for k, v in x.iloc[0].to_dict().items() if k not in QCOLS + ['obs', 'model']})
            nhist = past_rows(nwp, row['target'], cutoff).dropna(subset=['nwp_mean'])
            if row['target'] in ('temperature', 'wind'):
                q = empirical_nwp(nrow, nhist)
                if q is not None:
                    rows.append(candidate(nrow, 'nwp_errors', q, nhist))
                distributions = ['normal'] if row['target'] == 'temperature' else ['truncnorm', 'lognormal']
                for dist in distributions:
                    q = emos_quantiles(nrow, nhist, dist)
                    if q is not None:
                        rows.append(candidate(nrow, f'nwp_{dist}', q, nhist))
            else:
                nhist = past_rows(nwp, row['target'], cutoff)
                # Pool normalized corrections across horizons; target-specific fit.
                q = ridge_energy_quantiles(nrow, nhist, FEATURES)
                if q is not None:
                    rows.append(candidate(nrow, 'energy_weather', q, nhist))
    return pd.DataFrame(rows)


def bootstrap_gain(gains, seed=20261110):
    gains = np.asarray(gains, float)
    if len(gains) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    block = min(4, len(gains))
    starts = rng.integers(len(gains), size=(3000, int(np.ceil(len(gains) / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % len(gains)).reshape(3000, -1)[:, :len(gains)]
    return np.quantile(gains[idx].mean(axis=1), [.025, .975])


def comparisons(scored):
    keys = ['origin', 'target', 'horizon']
    ref = scored.loc[scored.model.eq('baseline'), keys + ['qs', 'obs', 'in95']].rename(
        columns={'qs': 'baseline_qs', 'obs': 'baseline_obs', 'in95': 'baseline_in95'})
    out = []
    for (target, model, split), group in scored.groupby(['target', 'model', 'split']):
        if model in ('baseline', 'benchmark', 'climatology'):
            continue
        pair = group.merge(ref, on=keys, validate='one_to_one')
        if not np.allclose(pair.obs, pair.baseline_obs):
            raise ValueError('Paired observations disagree')
        weekly = pair.assign(gain=pair.baseline_qs - pair.qs).groupby('origin')[['gain', 'baseline_qs', 'qs']].mean()
        lo, hi = bootstrap_gain(weekly.gain)
        out.append(dict(target=target, model=model, split=split, n_cases=len(pair), n_weeks=len(weekly),
                        baseline_QS=weekly.baseline_qs.mean(), candidate_QS=weekly.qs.mean(),
                        gain_percent=100 * weekly.gain.mean() / weekly.baseline_qs.mean(),
                        gain_CI_low=lo, gain_CI_high=hi, cov50=pair.in50.mean(), cov95=pair.in95.mean(),
                        bias=(pair.obs - pair['q0.5']).mean(), fallback_count=int(pair.fallback.sum()),
                        baseline_cov95=pair.baseline_in95.mean() if 'baseline_in95' in pair else np.nan))
    return pd.DataFrame(out)


def choose_models(paired):
    """Predeclared conservative adoption gate; never choose on full-year ranking."""
    choices, records = {}, []
    for target in TARGETS:
        dev = paired.loc[paired.target.eq(target) & paired.split.eq('development')].copy()
        # Do not adopt large deterioration in interval coverage for a small QS gain.
        baseline_coverage = dev.get('baseline_cov95', pd.Series(.95, index=dev.index))
        coverage_ok = (dev.cov95 >= .90) & ((dev.cov95 - .95).abs() <= (baseline_coverage - .95).abs() + .03)
        eligible = dev.loc[(dev.n_weeks >= 24) & (dev.gain_percent >= 2)
                           & (dev.gain_CI_low > 0) & coverage_ok & (dev.fallback_count == 0)]
        chosen, reason = 'baseline', 'No candidate passed development gate'
        if not eligible.empty:
            best = eligible.sort_values('gain_percent', ascending=False).iloc[0]
            test = paired.loc[paired.target.eq(target) & paired.model.eq(best.model) & paired.split.eq('validation')]
            coverage_ok = (len(test) and test.iloc[0].cov95 >= .90
                           and abs(test.iloc[0].cov95 - .95) <= abs(test.iloc[0].get('baseline_cov95', .95) - .95) + .03)
            if (len(test) and test.iloc[0].n_weeks >= 8 and test.iloc[0].gain_CI_low > 0
                    and test.iloc[0].gain_percent > 0 and coverage_ok):
                chosen, reason = best.model, 'Development gate and subsequent validation passed'
            else:
                reason = f'{best.model} failed subsequent validation gate'
        choices[target] = chosen
        records.append(dict(target=target, selected=chosen, reason=reason))
    return choices, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', help='Wednesday forecast date')
    parser.add_argument('--team', default=CFG['team_name'])
    parser.add_argument('--weeks', type=int, default=52)
    parser.add_argument('--warmup-weeks', type=int, default=26)
    parser.add_argument('--offline', action='store_true', help='Use observation and NWP caches only')
    parser.add_argument('--cached-observations', action='store_true', help='Keep observation caches; allow new NWP requests')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-nwp', action='store_true', help='Observation-only variant if external predictors are disallowed')
    args = parser.parse_args(argv)
    if args.weeks < 16 or args.warmup_weeks < 8:
        parser.error('Use at least 16 evaluation weeks and 8 warmup weeks')
    if not args.team or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.team):
        parser.error('--team must contain only letters, digits, underscore or hyphen')
    cfg = dict(CFG, forecast_date=args.date or CFG['forecast_date'], team_name=args.team,
               offline=args.offline or args.cached_observations, dir_data=str(ROOT / CFG['dir_data']))
    fd = resolve_forecast_date(cfg)
    if fd.day_of_week != 2:
        parser.error('--date must be a Wednesday')
    now = pd.Timestamp.now(tz='UTC')
    if fd.tz_localize('UTC') < now.normalize():
        parser.error('For live submissions choose today or a future Wednesday')
    cutoff = min(fd.tz_localize('UTC'), now)
    output = args.output or ROOT / 'reports/week3/output/improved' / fd.strftime('%Y%m%d')
    output.mkdir(parents=True, exist_ok=True)
    print(f'Preparing {fd.date()} | cutoff {cutoff} | output {output}', flush=True)
    energy, weather = load_energy_data(cfg), load_weather_data(cfg)
    origins = [fd - pd.Timedelta(weeks=k) for k in range(args.weeks + args.warmup_weeks, -1, -1)]
    # Cache expensive baseline fits against the exact config and observation bytes.
    fit_cfg = {k: v for k, v in cfg.items() if k not in
               ('offline', 'team_name', 'dir_data', 'dir_output', 'dir_archive', 'make_plots', 'run_backtest')}
    fingerprint = hashlib.sha256(json.dumps(fit_cfg, sort_keys=True).encode())
    data_hashes = {}
    for name in ['dwd_01420_weather.pkl', 'smard_410_hour.pkl', 'smard_4359_hour.pkl']:
        path = Path(cfg['dir_data']) / name
        data_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        fingerprint.update(data_hashes[name].encode())
    for source in ['ptsfc/models.py', 'ptsfc/utils.py', 'ptsfc/data_energy.py', 'ptsfc/data_weather.py']:
        fingerprint.update((ROOT / source).read_bytes())
    fingerprint.update(str((args.weeks, args.warmup_weeks)).encode())
    base_cache = ROOT / 'reports/week3/data/improved' / f'baseline_{fingerprint.hexdigest()[:20]}.csv'
    base_cache.parent.mkdir(parents=True, exist_ok=True)
    if base_cache.exists():
        base = attach_times(pd.read_csv(base_cache))
    else:
        parts = []
        for i, origin in enumerate(origins):
            parts.append(forecast_all(energy, weather, cfg, origin).assign(origin=origin))
            if i % 8 == 0:
                print(f'Baseline fits {i + 1}/{len(origins)}', flush=True)
        base = attach_times(pd.concat(parts, ignore_index=True))
        base.to_csv(base_cache, index=False)
    client = NWPClient(ROOT / 'reports/week3/data/nwp', offline=args.offline)
    unavailable, nwp_rows = [], []
    if not args.no_nwp:
        for i, origin in enumerate(origins):
            try:
                run, record, frames = client.fixed_run(origin)
                group = base.loc[base.origin.eq(origin) & base.model.eq('model')]
                for row in group.to_dict('records'):
                    r = dict(row, nwp_run=run, nwp_available_assumed=run + pd.Timedelta(hours=12),
                             nwp_retrieved_at=record['retrieved_at'], nwp_spread=np.nan,
                             archive_kind='hindcast_or_operational' if run < pd.Timestamp('2026-05-12', tz='UTC') else 'operational_archive')
                    if row['target'] in ('temperature', 'wind'):
                        temp, wind = weather_features(frames, row['valid_time'])
                        r['nwp_mean'] = temp if row['target'] == 'temperature' else wind
                        if not np.isfinite(r['nwp_mean']):
                            unavailable.append(dict(origin=str(origin.date()), component='fixed_run_case',
                                                    reason=f'Missing {row["target"]} horizon {row["horizon"]}'))
                            continue
                    else:
                        r.update(energy_features(frames, row['valid_time']))
                        r['nwp_mean'] = np.nan
                    nwp_rows.append(r)
            except ForecastUnavailable as exc:
                unavailable.append(dict(origin=str(origin.date()), component='fixed_run', reason=str(exc)))
            if i % 8 == 0:
                print(f'NWP runs {i + 1}/{len(origins)}; unavailable {len(unavailable)}', flush=True)
    nwp = attach_times(pd.DataFrame(nwp_rows)) if nwp_rows else base.iloc[:0].assign(nwp_mean=np.nan, nwp_spread=np.nan)
    nwp.to_csv(output / 'nwp_features.csv', index=False)
    # Archive raw ensemble members for future calibration, without backfilling
    # historical origins from today's endpoint.
    ensemble_rows = []
    if not args.no_nwp:
        for origin in origins:
            try:
                record, members = client.ensemble_snapshot(origin, refresh=origin == fd and not args.offline,
                                                           cached_only=origin != fd)
                if origin == fd:
                    cutoff = max(cutoff, pd.Timestamp(record['retrieved_at']))
                    members.to_csv(output / 'ensemble_members.csv')
                group = base.loc[base.origin.eq(origin) & base.model.eq('model') & base.target.isin(['temperature', 'wind'])]
                snapshot_rows = []
                for row in group.to_dict('records'):
                    prefix = 'temperature_2m' if row['target'] == 'temperature' else 'wind_speed_10m'
                    cols = [c for c in members if c == prefix or c.startswith(prefix + '_member')]
                    values = members.reindex([row['valid_time']])[cols].to_numpy(float).ravel()
                    if len(values) < 10 or not np.isfinite(values).all():
                        raise ForecastUnavailable('Incomplete ensemble members for target time')
                    r = dict(row, ensemble_retrieved_at=record['retrieved_at'], ensemble_members=len(values),
                             ensemble_response_sha256=record['sha256'],
                             nwp_mean=values.mean(), nwp_spread=values.std(ddof=1))
                    r.update(zip(QCOLS, np.quantile(values, QUANTILES)))
                    snapshot_rows.append(r)
                ensemble_rows.extend(snapshot_rows)
            except ForecastUnavailable as exc:
                unavailable.append(dict(origin=str(origin.date()), component='ensemble', reason=str(exc)))
    ensembles = attach_times(pd.DataFrame(ensemble_rows)) if ensemble_rows else None
    all_predictions = build_candidates(base, nwp, cutoff, ensembles)
    audit = all_predictions[['origin', 'target', 'horizon', 'model']].copy()
    audit['cutoff'] = pd.to_datetime(audit.origin, utc=True).clip(upper=cutoff)
    latest = pd.to_datetime(all_predictions.calibration_latest_available, utc=True)
    audit['calibration_after_cutoff'] = latest > audit.cutoff
    if 'nwp_available_assumed' in all_predictions:
        audit['nwp_after_cutoff'] = pd.to_datetime(all_predictions.nwp_available_assumed, utc=True) > audit.cutoff
    if 'ensemble_retrieved_at' in all_predictions:
        audit['ensemble_after_cutoff'] = pd.to_datetime(all_predictions.ensemble_retrieved_at, utc=True) > audit.cutoff
    flags = [c for c in audit if c.endswith('_after_cutoff')]
    audit.to_csv(output / 'timing_audit.csv', index=False)
    if audit[flags].any().any():
        raise ValueError('Forecast/calibration information after cutoff; inspect timing_audit.csv')
    current = all_predictions.loc[all_predictions.origin.eq(fd)].copy()
    evaluation = all_predictions.loc[(all_predictions.origin < fd)
                                     & (all_predictions.origin >= fd - pd.Timedelta(weeks=args.weeks))].copy()
    scored = score(evaluation)
    validation_weeks = max(8, args.weeks // 4)
    split_date = fd - pd.Timedelta(weeks=validation_weeks)
    scored['split'] = np.where(scored.origin >= split_date, 'validation', 'development')
    scored.to_csv(output / 'backtest_predictions.csv', index=False)
    current.to_csv(output / 'current_predictions.csv', index=False)
    paired = comparisons(scored)
    paired.to_csv(output / 'paired_comparison.csv', index=False)
    operational = scored.loc[scored.origin >= pd.Timestamp('2026-05-20')]
    comparisons(operational).to_csv(output / 'paired_comparison_operational_period.csv', index=False)
    choices, selection = choose_models(paired)
    selected = []
    for target in TARGETS:
        model = choices[target]
        group = current.loc[current.target.eq(target) & current.model.eq(model)].copy()
        if len(group) != len(HORIZONS) or not np.isfinite(group[QCOLS].to_numpy(float)).all() or group.fallback.any():
            model = 'baseline'
            group = current.loc[current.target.eq(target) & current.model.eq(model)].copy()
            selection[TARGETS.index(target)].update(selected=model, reason='Selected candidate unavailable live; baseline fallback')
        if len(group) != 6:
            raise ValueError(f'Incomplete live predictions for {target}')
        group['source_model'] = model
        group['model'] = 'model'
        selected.append(group)
    selected = pd.concat(selected, ignore_index=True)
    selected.to_csv(output / 'selected_predictions.csv', index=False)
    submission = build_submission(selected, fd)
    if len(submission) != 24:
        raise ValueError('Submission must have exactly 24 rows')
    path = output / f'{fd:%Y%m%d}_{args.team}.csv'
    submission.to_csv(path, index=False)
    if not check_df(str(path)):
        raise ValueError('Submission failed the course format checker')
    run_r_check(dict(cfg, r_check_script=str(ROOT / 'check_submission.R')), str(path))
    # Preserve a distinct record rather than overwriting a previous baseline submission.
    archive = ROOT / 'reports/week3/archive/improved' / fd.strftime('%Y%m%d')
    archive.mkdir(parents=True, exist_ok=True)
    archived = archive / f'{now:%Y%m%dT%H%M%SZ}_{path.name}'
    shutil.copy2(path, archived)
    pd.DataFrame(selection).to_csv(output / 'selection.csv', index=False)
    pd.DataFrame(unavailable, columns=['origin', 'component', 'reason']).to_csv(output / 'unavailable.csv', index=False)
    import diagnostics
    diagnostics.create_diagnostics(scored, output / 'diagnostics', reference='baseline')
    diagnostics.plot_current(current, selected, output / 'diagnostics')
    import subprocess
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sources = ['run_improved.py', 'diagnostics.py', 'config.py', 'ptsfc/models.py',
               'research/nwp.py', 'research/calibration.py', 'ptsfc/data_weather.py', 'ptsfc/data_energy.py', 'ptsfc/utils.py']
    source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    import sys
    import scipy
    metadata = dict(created_utc=now.isoformat(), completed_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                    forecast_date=str(fd.date()), information_cutoff=str(cutoff),
                    preview=now < fd.tz_localize('UTC'), configuration=cfg, git_revision=revision,
                    data_hashes=data_hashes, source_hashes=source_hashes,
                    versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                    selection=selection, validation_start=str(split_date.date()),
                    nwp_requests=client.requests, observation_release_assumption_hours=24,
                    nwp_publication_assumption_hours=12, external_predictors=not args.no_nwp,
                    limitations=['Historical observation revisions and exact release times are not archived; the 24h allowance applies to calibration outcomes',
                                 'Native ECMWF early archive may include hindcasts; see provider documentation',
                                 'Regional weather proxies are not operator load or generation forecasts',
                                 'No long historical member archive: raw ensemble is live research; calibrated ensemble activates after 48 past outcomes',
                                 'Prior year was already inspected; validation is chronological, not an untouched research holdout'])
    (output / 'run.json').write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
    shutil.copy2(output / 'run.json', archived.with_suffix('.json'))
    write_results(output, paired, selection, path, metadata)
    diagnostics.create_comparison_plots(output)
    print(pd.DataFrame(selection).to_string(index=False), flush=True)
    print(f'Checked submission: {path}', flush=True)
    print(f'Archived: {archived}', flush=True)


def write_results(output, paired, selection, submission, metadata):
    """Write a self-contained result index alongside the submission."""
    lines = [f'# Forecast results: {metadata["forecast_date"]}', '',
             f'Submission: `{submission.name}` (24 rows; Python course format check passed).', '',
             f'Information cutoff: {metadata["information_cutoff"]}.',
             'This is a Tuesday preview. Refresh on Wednesday before submitting.' if metadata['preview'] else
             'Generated on the forecast date using the fixed UTC information cutoff.', '',
             '## Models selected', '', '| Target | Selected model | Reason |', '|---|---|---|']
    for r in selection:
        lines.append(f'| {r["target"]} | {r["selected"]} | {r["reason"]} |')
    lines += ['', '## Subsequent chronological validation', '',
              'The development year was already explored earlier. These results are not a pristine research holdout.', '',
              '| Target | Candidate | Weeks | QS gain (%) | 95% coverage | Weekly gain CI |', '|---|---|---:|---:|---:|---|']
    for r in paired.loc[paired.split.eq('validation')].itertuples():
        lines.append(f'| {r.target} | {r.model} | {r.n_weeks} | {r.gain_percent:+.2f} | {100*r.cov95:.1f}% | [{r.gain_CI_low:+.3f}, {r.gain_CI_high:+.3f}] |')
    lines += ['', '## Files', '',
              '- `backtest_predictions.csv`: all scored candidates, observations, quantiles and scores.',
              '- `current_predictions.csv`: all available live candidate quantiles.',
              '- `selected_predictions.csv`: selected live rows with source model labels.',
              '- `paired_comparison.csv`: matched development and validation comparisons.',
              '- `paired_comparison_operational_period.csv`: comparisons restricted to the later operational-archive period.',
              '- `timing_audit.csv`: prediction and calibration cutoff checks.',
              '- `nwp_features.csv`: fixed-run station and regional predictors.',
              '- `ensemble_members.csv`: current member snapshot when available.',
              '- `unavailable.csv`: missing forecasts and historical ensemble archive gaps.',
              '- `run.json`: configuration, cache hashes, requests and limitations.',
              '- `diagnostics/backtest_diagnostics.pdf`: six pages of backtest plots.',
              '- `diagnostics/current_forecast.pdf`: selected intervals and candidate medians.', '',
              f'- `plots_{pd.Timestamp(metadata["forecast_date"]):%Y%m%d}.pdf`: original-style baseline/selected comparisons.', '',
              '## Limits', ''] + [f'- {s}.' for s in metadata['limitations']]
    (output / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
