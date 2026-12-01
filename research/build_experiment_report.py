"""Build the PTSFC energy and weather experiment report from saved results.

From repository root:
    python experiment_weather.py
    python audit_weather.py
    python build_experiment_report.py

Does not alter forecasts or the official submission.
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]   # project root; this script lives in research/
AUDIT = ROOT / 'reports/week2/output' / 'weather_audit'
WEATHER = ROOT / 'reports/week2/output' / 'weather_experiment' / 'predictions.csv'
MODELS = ['W0', 'W1', 'W2a', 'W2b', 'W2c']
QCOLS = ['q0.025', 'q0.25', 'q0.5', 'q0.75', 'q0.975']
TAUS = [0.025, 0.25, 0.5, 0.75, 0.975]



def build_report(predictions=WEATHER, audit_dir=AUDIT, destination=None, energy_path=None):
    """Build from explicit saved inputs; energy history remains labelled separately."""
    WEATHER, AUDIT = Path(predictions), Path(audit_dir)
    DEST = Path(destination) if destination else AUDIT / 'PTSFC_energy_weather_experiment_report.pdf'
    DEST.parent.mkdir(parents=True, exist_ok=True)

    def p(txt, style='BodyText'):
        return Paragraph(str(txt), styles[style])


    def tab(rows, widths):
        t = Table([[str(z) for z in row] for row in rows], colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eef4')),
            ('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#172b4d')),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
            ('FONTSIZE',(0,0),(-1,-1),8),
            ('LEADING',(0,0),(-1,-1),11),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),
            ('TOPPADDING',(0,0),(-1,-1),6),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fc')]),
            ('LINEBELOW',(0,-1),(-1,-1),0.5,colors.HexColor('#d8e1eb')),
        ]))
        return t


    def fig(path, width=495):
        from PIL import Image as PILImage
        with PILImage.open(path) as img:
            w, h = img.size
        return Image(str(path), width=width, height=width*h/w)


    def footer(c, doc):
        c.setFont('Helvetica', 8)
        c.setFillColor(colors.HexColor('#63758c'))
        c.drawRightString(555, 26, f'PTSFC | page {doc.page}')


    if not WEATHER.exists():
        raise FileNotFoundError(f'Missing {WEATHER}; run experiment_weather.py first')
    if not (AUDIT / 'training_audit.csv').exists():
        raise FileNotFoundError('Missing training_audit.csv; run audit_weather.py first')

    AUDIT.mkdir(parents=True, exist_ok=True)
    B = pd.read_csv(WEATHER)
    A = pd.read_csv(AUDIT / 'training_audit.csv')
    if not {'W0','W1','W2a','W2b','W2c'}.issubset(set(A['model'])):
        raise ValueError('training_audit.csv is outdated; run the complete five-model audit before generating a report')


    # Recompute the paired comparisons from the forecast CSV itself, so stale
    # audit CSVs cannot cause an AttributeError or silently contaminate the report.
    required = ['target', 'origin', 'horizon', 'model', 'obs'] + QCOLS
    missing = set(required) - set(B.columns)
    if missing:
        raise ValueError(f'Forecast CSV missing columns: {sorted(missing)}')
    if set(B['model']) != set(MODELS):
        raise ValueError('Report requires all five weather specifications')
    if set(B['target']) != {'temperature', 'wind'}:
        raise ValueError('Report requires temperature and wind')
    if B[required].isna().any().any():
        raise ValueError('Missing forecast identifiers, quantiles or observations')
    if (np.diff(B[QCOLS].to_numpy(float), axis=1) < -1e-9).any():
        raise ValueError('Crossing forecast quantiles')
    B['origin'] = pd.to_datetime(B['origin'])
    audit_keys = ['origin', 'target', 'horizon', 'model']
    A['origin'] = pd.to_datetime(A['origin'])
    if A.duplicated(audit_keys).any() or set(map(tuple, A[audit_keys].to_numpy())) != set(map(tuple, B[audit_keys].to_numpy())):
        raise ValueError('Training audit does not match predictions; rerun audit_weather.py')
    if not B['horizon'].isin([36, 40, 44, 60, 64, 68]).all():
        raise ValueError('Unexpected forecast horizon')
    keys = ['origin', 'target', 'horizon']
    if B.duplicated(keys + ['model']).any():
        raise ValueError('Duplicate forecasts in predictions.csv')
    if not B.groupby(keys)['model'].nunique().eq(5).all():
        raise ValueError('Some historical cases do not have all five models')
    if B.groupby(keys)['obs'].agg(lambda x: x.max() - x.min()).gt(1e-9).any():
        raise ValueError('Realizations differ among models for a shared case')

    # Calculate exactly the scoring rule used by the baseline pipeline.
    def forecast_qs(frame):
        Q = frame[QCOLS].to_numpy(float)
        y = frame['obs'].to_numpy(float)
        if not np.isfinite(Q).all() or not np.isfinite(y).all():
            raise ValueError('Missing/nonfinite predictions or observations')
        return np.mean([
            np.where(Q[:, j] > y, 2 * (1 - t) * (Q[:, j] - y),
                     2 * t * (y - Q[:, j]))
            for j, t in enumerate(TAUS)
        ], axis=0)

    B['qs_paired'] = forecast_qs(B)
    wide = B.pivot(index=keys, columns='model', values='qs_paired').reset_index()
    comparisons = [('W0', m) for m in MODELS[1:]] + [
        ('W1', 'W2a'), ('W2a', 'W2b'), ('W2c', 'W2b')
    ]
    controlled = [
        ('W0', 'W1', 'Second lag'),
        ('W1', 'W2a', 'Full history'),
        ('W2a', 'W2b', 'Fourier terms'),
        ('W2c', 'W2b', 'Second lag with Fourier'),
    ]
    results = []
    rng = np.random.default_rng(20261108)
    for target in ['temperature', 'wind']:
        weekly = (wide.loc[wide.target.eq(target)]
                  .groupby('origin')[MODELS].mean().sort_index())
        weekly.to_csv(AUDIT / f'{target}_weekly_QS.csv')
        for suffix, pairs in [
            ('all_models_vs_W0', [("W0", m, f'{m} vs W0') for m in MODELS[1:]]),
            ('controlled_comparisons', controlled),
        ]:
            fig_, ax_ = plt.subplots(figsize=(11, 5))
            for ref, cand, label in pairs:
                ax_.plot(weekly.index, (weekly[ref] - weekly[cand]).cumsum(),
                         label=f'{cand} vs {ref}: {label}' if suffix == 'controlled_comparisons' else label)
            ax_.axhline(0, color='black', linestyle='--', linewidth=1)
            ax_.set(title=f'{target.capitalize()}: {suffix.replace("_", " ")}',
                    xlabel='Forecast Wednesday',
                    ylabel='Cumulative QS advantage (positive = candidate better)')
            ax_.grid(alpha=0.25)
            ax_.legend(fontsize=8, ncol=2)
            fig_.autofmt_xdate()
            fig_.tight_layout()
            fig_.savefig(AUDIT / f'{target}_{suffix}.png', dpi=170)
            plt.close(fig_)
        for ref, cand in comparisons:
            gain = (weekly[ref] - weekly[cand]).to_numpy(float)
            n = len(gain)
            block = min(4, n)
            starts = rng.integers(0, n, size=(3000, int(np.ceil(n / block))))
            idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(3000, -1)[:, :n]
            low, high = np.quantile(gain[idx].mean(axis=1), [.025, .975])
            results.append(dict(target=target, reference=ref, candidate=cand,
                                n_weeks=n, reference_QS=weekly[ref].mean(),
                                candidate_QS=weekly[cand].mean(), mean_gain=gain.mean(),
                                gain_percent=100 * gain.mean()/weekly[ref].mean(),
                                weeks_better=int((gain > 0).sum()), CI_low=low, CI_high=high))
    R = pd.DataFrame(results)
    R.to_csv(AUDIT / 'paired_comparison.csv', index=False)
    print('Verified: all five models; rebuilt paired comparisons and four plots.')

    B['QS_report'] = B['qs_paired']
    B['bias'] = B['obs'] - B['q0.5']
    B['cov50'] = ((B['obs'] >= B['q0.25']) & (B['obs'] <= B['q0.75'])).astype(float)
    B['cov95'] = ((B['obs'] >= B['q0.025']) & (B['obs'] <= B['q0.975'])).astype(float)
    S = B.groupby(['target','model']).agg(QS=('QS_report','mean'), bias=('bias','mean'),
                                       cov50=('cov50','mean'),cov95=('cov95','mean'),n=('QS_report','size')).reset_index()
    S.to_csv(AUDIT / 'weather_summary_for_report.csv', index=False)

    # Summary plots: results from the exact report input CSV.
    for target in ['temperature','wind']:
        d = S[S.target == target].set_index('model').loc[MODELS]
        f, ax = plt.subplots(figsize=(9,3.8))
        ax.bar(d.index, d.QS)
        ax.set(ylabel='Mean quantile score (lower is better)', title=f'{target.capitalize()} — model scores')
        ax.grid(axis='y', alpha=.2)
        f.tight_layout()
        f.savefig(AUDIT / f'{target}_qs_comparison.png', dpi=160)
        plt.close(f)

    # Optional energy paired data: use only existing auditable rows and label other results reported.
    energy_file = Path(energy_path) if energy_path is not None else None
    energy = pd.read_csv(energy_file) if energy_file is not None else None
    energy_summary = None
    if energy is not None and {'target','model','qs'}.issubset(energy.columns):
        energy_summary = energy[energy.target.isin(['demand','res_demand'])].groupby(['target','model']).agg(
            QS=('qs','mean'),n=('qs','size')).reset_index()

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle', parent=styles['Title'], fontSize=19, leading=24,
                              textColor=colors.HexColor('#14283e'),spaceAfter=16))
    styles.add(ParagraphStyle(name='SmallNote', parent=styles['BodyText'], fontSize=8, leading=11,
                              textColor=colors.HexColor('#5a6c80')))
    styles['Heading1'].textColor = colors.HexColor('#14283e')
    styles['Heading1'].spaceBefore = 12
    styles['Heading2'].textColor = colors.HexColor('#285278')
    body=[]


    def heading(text):
        body.append(p(text,'Heading1'))

    def para(text):
        body.append(p(text))
        body.append(Spacer(1,8))

    def image_section(image_path, caption):
        if image_path.exists():
            body.append(p(caption,'SmallNote'))
            body.append(Spacer(1,5))
            body.append(fig(image_path))
            body.append(Spacer(1,14))

    body.append(p('PTSFC: Energy and Weather Forecasting Experiments','ReportTitle'))
    para(f'Methodological report | {B.origin.nunique()} forecast Wednesdays: {B.origin.min():%d %B %Y} to {B.origin.max():%d %B %Y} |'
         ' six horizons per target | five quantiles (2.5%, 25%, 50%, 75%, 97.5%).')
    para('<b>Historical interpretation (original evaluation).</b> We tested additional autoregressive lags, different historical training windows and annual Fourier regressors for both Frankfurt weather targets. The baseline weather method remains a credible default: no enhanced weather model has demonstrated robust superiority against W0 in the exploratory evaluation. Energy improvements are modest and must also be assessed against calibration and matched samples.')
    heading('1. Research design and model specifications')
    para('Every model forecasts the same six horizons for each Wednesday. Forecast quantiles use the OLS conditional mean plus empirical quantiles of in-sample residuals, with the same target-specific spread parameter. The Fourier regressors are sin(2 pi d/365.25) and cos(2 pi d/365.25), where d is day of year. They represent annual seasonality; they do not automatically remove trend or ensure stationarity.')
    body.append(tab([['Model','Estimation window','Lag regressors','Annual seasonality'],
                     ['W0','10 y; +/-30-day window','One','Seasonal sample restriction'],
                     ['W1','10 y; +/-30-day window','Two','Seasonal sample restriction'],
                     ['W2a','Full 10 years','Two','None'],
                     ['W2b','Full 10 years','Two','Sine + cosine'],
                     ['W2c','Full 10 years','One','Sine + cosine']],[57,155,105,183]))
    body.append(Spacer(1,14))
    para('<b>Controlled comparisons:</b> W0 vs W1 isolates the extra lag in a seasonal sample; W1 vs W2a isolates use of the full historical sample; W2a vs W2b isolates Fourier terms; W2c vs W2b isolates the additional lag under Fourier seasonality. W0 is the common baseline for overall forecast-quality comparison.')
    heading('2. Weather results: accuracy and calibration')
    body.append(tab([['Target','Model','Mean QS','Mean bias','50% cov.','95% cov.','N']]+[
        [r.target, r.model, f'{r.QS:.3f}', f'{r.bias:+.3f}',f'{100*r.cov50:.1f}%',f'{100*r.cov95:.1f}%',int(r.n)]
        for r in S.itertuples(index=False)
    ],[91,52,70,78,73,73,63]))
    body.append(Spacer(1,12))
    image_section(AUDIT/'temperature_qs_comparison.png','Temperature: mean quantile score. Lower is better.')
    image_section(AUDIT/'wind_qs_comparison.png','Wind: mean quantile score. Lower is better.')
    body.append(PageBreak())
    heading('3. Time consistency: all alternatives against W0')
    para('Each plotted point is the cumulative difference between W0 and the alternative in the average QS across available horizons for that Wednesday. Positive = alternative is better over the period so far. These plots expose periods of changing relative performance that are hidden by annual averages.')
    image_section(AUDIT/'temperature_all_models_vs_W0.png','Figure 1. Temperature: W1, W2a, W2b and W2c against W0.')
    image_section(AUDIT/'wind_all_models_vs_W0.png','Figure 2. Wind: W1, W2a, W2b and W2c against W0.')
    body.append(PageBreak())
    heading('4. Isolating lag, training-window and Fourier effects')
    para('These comparisons change one specification element at a time. Lines report the accumulated paired QS advantage of the second model over the first. Paired uncertainty calculations treat each Wednesday as one score-difference observation, after averaging across horizons.')
    image_section(AUDIT/'temperature_controlled_comparisons.png','Figure 3. Temperature: four controlled changes.')
    image_section(AUDIT/'wind_controlled_comparisons.png','Figure 4. Wind: four controlled changes.')
    heading('5. Paired weekly block-bootstrap comparisons')
    para('QS gain = reference QS minus candidate QS. Positive gain favours the candidate. Reported intervals are exploratory 95% circular moving-block bootstrap confidence intervals (four-week blocks); they are not adjusted for multiple testing or specification search.')
    for target in ['temperature','wind']:
        d = R[R.target == target]
        body.append(p(target.capitalize(),'Heading2'))
        body.append(tab([['Reference','Candidate','QS gain','Gain (%)','Weeks won','95% CI']]+[
            [r.reference,r.candidate,f'{r.mean_gain:+.4f}',f'{r.gain_percent:+.2f}%',f'{int(r.weeks_better)}/{int(r.n_weeks)}',f'[{r.CI_low:+.4f}, {r.CI_high:+.4f}]']
            for r in d.itertuples(index=False)
        ],[70,75,75,70,75,145]))
        body.append(Spacer(1,14))
    body.append(PageBreak())
    heading('6. Energy demand and residual demand: enhanced regression')
    para('The original electricity models use two available historical lags for their respective target hour, estimated from a 104-week weekday-matched window. The enhanced experiment additionally includes recent weekly lags (7, 14, 21 days) and annual Fourier features. The probabilistic layer remains empirical residual quantiles and target-specific spread scaling.')
    para('The earlier reported 52-week backtest gave mean QS 1.501 for original demand and 1.482 for enhanced demand (about 1.3% lower). For residual demand, the reported scores were 5.958 and 5.774 (about 3.1% lower). These scores are historical reported results, not recalculated from the current five-model weather CSV.')
    body.append(tab([['Target','Baseline QS','Enhanced QS','95% coverage: base','95% coverage: enhanced'],
                     ['Demand','1.501','1.482','90.4%','88.1%'],
                     ['Residual demand','5.958','5.774','95.8%','91.0%']],
                    [115,96,96,101,102]))
    body.append(Spacer(1,10))
    if energy_summary is not None:
        body.append(p(f'Energy backtest: {energy_file.name} (summarized directly from CSV):','Heading2'))
        body.append(tab([['Target','Model','Mean QS','N']]+[
            [r.target,r.model,f'{r.QS:.3f}',int(r.n)]
            for r in energy_summary.itertuples(index=False)
        ],[155,145,115,105]))
        body.append(Spacer(1,10))
    para('The enhanced energy regression shows small QS gains but lower 95% coverage. Those changes cannot be treated as robust improvements without paired inference on matched historical origins, especially if the input CSVs differ by one realized observation. The unchanged baseline remains the production reference.')
    heading('7. Audit and limitations')
    count_summary = A.groupby(['target','model']).agg(median_train=('n_train','median'),fallback=('fallback','sum')).reset_index()
    body.append(tab([['Target','Model','Median usable training rows','Fallback count']]+[
        [r.target,r.model,int(r.median_train),int(r.fallback)] for r in count_summary.itertuples(index=False)
    ],[135,100,170,115]))
    body.append(Spacer(1,11))
    para('The independent audit reconstructs timestamp restrictions for training outcomes and lag predictors and validates matched targets, horizons, observations and noncrossing quantiles. It does not prove absence of publication delays, historical DWD revisions, or bugs outside the reconstructed checks. Fallback counts for the current input are listed in the table above.')
    para('The sample includes only a limited number of forecast-origin weeks. The six horizons are correlated and model configurations were selected after inspecting results from this same year. Therefore bootstrap confidence intervals are exploratory rather than confirmatory; a held-out period or future real-time submissions are needed for credible model selection.')
    heading('8. Historical decisions and next experiments')
    para('Retain the original weather W0 baseline for submissions while archiving alternative specifications and the paired comparison outputs. Fourier terms are especially valuable as a seasonal adjustment relative to an otherwise seasonally unadjusted full-history temperature model, but the data do not establish reliable superiority over W0. Record Git commit, configuration and acquisition dates alongside each forecast. Subsequent bias correction or out-of-sample residual-quantile calibration should be tested as separate, preregistered modifications on fresh forecast weeks.')

    SimpleDocTemplate(str(DEST),pagesize=(595,842),leftMargin=38,rightMargin=38,
                      topMargin=43,bottomMargin=44,title='PTSFC Energy and Weather Experiments').build(
        body,onFirstPage=footer,onLaterPages=footer)
    print('Created:', DEST)
    return DEST


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=WEATHER)
    parser.add_argument('--audit-dir', type=Path, default=AUDIT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--energy', type=Path, help='Optional explicit energy backtest CSV')
    args = parser.parse_args(argv)
    build_report(args.predictions, args.audit_dir, args.output, args.energy)


if __name__ == '__main__':
    main()
