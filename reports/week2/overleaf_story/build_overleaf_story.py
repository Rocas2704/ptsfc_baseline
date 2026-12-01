"""Build the Week 2 evidence, figures, and standalone Overleaf source bundle.

Run from the repository root: python week2/build_overleaf_story.py
"""
from pathlib import Path
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'week2/overleaf_story'
FIG = OUT / 'figures'
DATA = OUT / 'data'
for directory in (FIG, DATA):
    directory.mkdir(parents=True, exist_ok=True)
Q = ['q0.025', 'q0.25', 'q0.5', 'q0.75', 'q0.975']
TAU = np.array([.025, .25, .5, .75, .975])
KEY = ['origin', 'target', 'horizon']
BLUE, TEAL, RED, GOLD = '#315a85', '#23867b', '#bc5057', '#ba8b32'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': 'white',
                     'axes.labelcolor': '#263448', 'text.color': '#263448',
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def load(relative):
    frame = pd.read_csv(ROOT / relative)
    frame['origin'] = pd.to_datetime(frame.origin)
    assert not frame.duplicated(KEY + ['model']).any()
    values = frame[Q].to_numpy(float)
    assert np.isfinite(values).all() and (np.diff(values, axis=1) >= -1e-10).all()
    error = frame.obs.to_numpy()[:, None] - values
    frame['qs'] = (2 * np.maximum(TAU * error, (TAU - 1) * error)).mean(axis=1)
    frame['in50'] = frame.obs.between(frame[Q[1]], frame[Q[3]])
    frame['in95'] = frame.obs.between(frame[Q[0]], frame[Q[4]])
    frame['bias'] = frame.obs - frame[Q[2]]
    return frame


def matched(frame, models):
    frame = frame.loc[frame.model.isin(models) & frame.obs.notna()].copy()
    groups = frame.groupby(KEY)
    assert groups.obs.nunique().eq(1).all(), 'Mismatched observations'
    complete = groups.model.nunique().eq(len(models))
    keys = complete[complete].reset_index()[KEY]
    return frame.merge(keys, on=KEY, validate='many_to_one')


def summary(frame):
    return frame.groupby(['target', 'model']).agg(
        mean_QS=('qs', 'mean'), coverage50=('in50', 'mean'),
        coverage95=('in95', 'mean'), median_bias=('bias', 'mean'), n=('qs', 'size')).reset_index()


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=190)
    plt.close(fig)


def paired(frame, reference, candidates):
    rows = []
    for target, group in frame.groupby('target'):
        weekly = group.groupby(['origin', 'model']).qs.mean().unstack()
        for candidate in candidates:
            x = (weekly[reference] - weekly[candidate]).dropna().to_numpy()
            # A paired week is the resampling unit; six horizons stay together.
            rng = np.random.default_rng(20261117)
            boot = x[rng.integers(0, len(x), (12000, len(x)))].mean(axis=1)
            low, high = np.quantile(boot, [.025, .975])
            rows.append(dict(target=target, reference=reference, candidate=candidate,
                             gain=x.mean(), low=low, high=high, n_weeks=len(x),
                             gain_percent=100*x.mean()/weekly[reference].mean()))
    return pd.DataFrame(rows)


sources = ['week1/output/backtest_20261104.csv',
           'week2/output/backtest_20261111.csv',
           'week2/output/weather_experiment/predictions.csv',
           'week2/output/workspace_validation/full_audit/training_audit.csv',
           'week2/docs/WORKSPACE_REVIEW.md', 'ptsfc/models.py', 'config.py']
initial = load(sources[0])
energy = matched(load(sources[1]), ['model', 'enhanced'])
weather = matched(load(sources[2]), ['W0', 'W1', 'W2a', 'W2b', 'W2c'])
baseline_summary = summary(initial)
energy_summary, weather_summary = summary(energy), summary(weather)
ep, wp = paired(energy, 'model', ['enhanced']), paired(weather, 'W0', ['W1', 'W2a', 'W2b', 'W2c'])
controlled = pd.concat([paired(weather, 'W1', ['W2a']), paired(weather, 'W2a', ['W2b']), paired(weather, 'W2c', ['W2b'])])
audit = pd.read_csv(ROOT / sources[3])
audit['origin'] = pd.to_datetime(audit.origin)
assert not audit.duplicated(KEY + ['model']).any()
assert set(map(tuple, weather[KEY + ['model']].to_numpy())).issubset(set(map(tuple, audit[KEY + ['model']].to_numpy())))
for flag in ['train_y_after_cutoff', 'train_x_after_cutoff', 'forecast_x_after_cutoff']:
    assert not audit[flag].any(), flag
fallbacks = audit.groupby(['target', 'model']).fallback.sum().rename('fallbacks').reset_index()
for name, frame in [('week1_summary', baseline_summary), ('energy_summary', energy_summary),
                    ('weather_summary', weather_summary), ('energy_paired', ep),
                    ('weather_paired', wp), ('controlled_comparisons', controlled), ('fallbacks', fallbacks)]:
    frame.to_csv(DATA / f'{name}.csv', index=False)
weather.to_csv(DATA / 'weather_predictions.csv', index=False)
energy.to_csv(DATA / 'energy_predictions.csv', index=False)

# 1: The starting point, scaled within targets rather than pooling units.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
targets = ['demand', 'res_demand', 'temperature', 'wind']
labels = ['Demand', 'Residual\ndemand', 'Temperature', 'Wind']
gains, c50, c95 = [], [], []
for target in targets:
    group = baseline_summary.loc[baseline_summary.target.eq(target)].set_index('model')
    ref = 'benchmark' if target in targets[:2] else 'climatology'
    gains.append(100*(1-group.loc['model', 'mean_QS']/group.loc[ref, 'mean_QS']))
    c50.append(100*group.loc['model', 'coverage50'])
    c95.append(100*group.loc['model', 'coverage95'])
axes[0].bar(labels, gains, color=[BLUE, BLUE, TEAL, TEAL])
axes[0].set(ylabel='Score reduction versus reference (%)', title='Week 1: useful structure, uneven skill')
for i, v in enumerate(gains): axes[0].text(i, v+.8, f'{v:.1f}%', ha='center')
x = np.arange(4)
axes[1].bar(x-.16, c50, .3, color=BLUE, label='50% interval')
axes[1].bar(x+.16, c95, .3, color=TEAL, label='95% interval')
axes[1].axhline(50, color=BLUE, ls='--', lw=1)
axes[1].axhline(95, color=TEAL, ls='--', lw=1)
axes[1].set(xticks=x, xticklabels=labels, ylim=(0, 105), ylabel='Observed coverage (%)', title='Calibration left room to improve')
axes[1].legend(loc='lower right', frameon=False)
fig.tight_layout(); save(fig, '01_week1_starting_point')

# 2: Controlled weather changes.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
models = ['W0', 'W1', 'W2a', 'W2b', 'W2c']
for ax, target in zip(axes, ['temperature', 'wind']):
    s = weather_summary.loc[weather_summary.target.eq(target)].set_index('model').loc[models]
    ax.bar(models, s.mean_QS, color=[BLUE, '#8198b0', RED, TEAL, GOLD])
    ax.axhline(s.loc['W0', 'mean_QS'], color=BLUE, ls='--', lw=1)
    for i, v in enumerate(s.mean_QS): ax.text(i, v+.012, f'{v:.3f}', ha='center', fontsize=9)
    ax.set(title=target.title(), ylabel='Mean quantile score (lower is better)', ylim=(0, s.mean_QS.max()*1.16))
fig.tight_layout(); save(fig, '02_weather_scores')

# 3: Paired uncertainty.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, target in zip(axes, ['temperature', 'wind']):
    s = wp.loc[wp.target.eq(target)].set_index('candidate').loc[models[1:]]
    ax.errorbar(s.gain, np.arange(4), xerr=np.vstack([s.gain-s.low, s.high-s.gain]), fmt='o', color=BLUE, capsize=4)
    ax.axvline(0, color=RED, ls='--', lw=1)
    ax.set(yticks=np.arange(4), yticklabels=models[1:], title=target.title(), xlabel='W0 score minus candidate score\nPositive favours the candidate')
    ax.invert_yaxis(); ax.grid(axis='x', alpha=.15)
fig.tight_layout(); save(fig, '03_weather_uncertainty')

# 4: Check persistence through the year, not only an overall mean.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, target in zip(axes, ['temperature', 'wind']):
    weekly = weather.loc[weather.target.eq(target)].groupby(['origin', 'model']).qs.mean().unstack().sort_index()
    for model, color in [('W1', '#8198b0'), ('W2a', RED), ('W2b', TEAL), ('W2c', GOLD)]:
        ax.plot(weekly.index, (weekly.W0-weekly[model]).cumsum(), label=model, color=color)
    ax.axhline(0, color='#888888', lw=.8)
    ax.set(title=target.title(), ylabel='Cumulative paired weekly score gain')
    ax.tick_params(axis='x', labelrotation=25)
axes[1].legend(frameon=False, ncol=2)
fig.tight_layout(); save(fig, '04_weather_path')

# 5: Energy horizon tradeoffs in target-specific percent units.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, target in zip(axes, targets[:2]):
    s = energy.loc[energy.target.eq(target)].groupby(['horizon', 'model']).qs.mean().unstack()
    gain = 100*(s['model']-s.enhanced)/s['model']
    ax.bar(gain.index.astype(str), gain, color=[TEAL if v >= 0 else RED for v in gain])
    ax.axhline(0, color='#888888', lw=.8)
    ax.set(title={'demand': 'Demand', 'res_demand': 'Residual demand'}[target], xlabel='Forecast horizon (hours)', ylabel='Score reduction versus baseline (%)')
    for i,v in enumerate(gain): ax.text(i, v+(.5 if v>=0 else -.5), f'{v:+.1f}', ha='center', va='bottom' if v>=0 else 'top', fontsize=9)
    ax.margins(y=.2)
fig.tight_layout(); save(fig, '05_energy_horizons')

# 6: Score improvements cannot be assessed without coverage.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
for ax, target in zip(axes, targets[:2]):
    s = energy_summary.loc[energy_summary.target.eq(target)].set_index('model')
    for j,(model,label,color) in enumerate([('model','Baseline',BLUE),('enhanced','Enhanced',TEAL)]):
        vals = s.loc[model, ['coverage50','coverage95']].to_numpy(float)*100
        ax.bar(np.arange(2)+(j-.5)*.32, vals, .3, label=label, color=color)
        for i,v in enumerate(vals): ax.text(i+(j-.5)*.32,v+1,f'{v:.1f}',ha='center',fontsize=9)
    ax.axhline(50, color='#777777', ls='--', lw=.8)
    ax.axhline(95, color='#777777', ls='--', lw=.8)
    ax.set(xticks=[0,1], xticklabels=['50% interval','95% interval'], ylim=(0,106), ylabel='Observed coverage (%)', title={'demand': 'Demand', 'res_demand': 'Residual demand'}[target])
axes[0].legend(frameon=False, loc='lower right')
fig.tight_layout(); save(fig, '06_energy_coverage')


def metric(table, target, model, column):
    return table.set_index(['target','model']).loc[(target,model),column]


def tabular(table):
    lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Target & Model & Mean QS & Cov. 50\% & Cov. 95\% & $n$ \\', r'\midrule']
    for r in table.itertuples():
        target = r.target.replace('_', r'\_')
        model = {'model':'Baseline', 'enhanced':'Enhanced'}.get(r.model,r.model)
        lines.append(f'{target} & {model} & {r.mean_QS:.3f} & {100*r.coverage50:.1f} & {100*r.coverage95:.1f} & {r.n} '+r'\\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])


def figure(name, caption, label):
    return '\n'.join([r'\begin{figure}[htbp]', r'\centering',
                      rf'\includegraphics[width=\linewidth]{{figures/{name}.pdf}}',
                      r'\caption{'+caption+'}', r'\label{fig:'+label+'}', r'\end{figure}'])


start = initial.origin.min().strftime('%d %B %Y')
end = initial.origin.max().strftime('%d %B %Y')
wstart, wend = weather.origin.min().strftime('%d %B %Y'), weather.origin.max().strftime('%d %B %Y')
estart, eend = energy.origin.min().strftime('%d %B %Y'), energy.origin.max().strftime('%d %B %Y')
tex = r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=23mm]{geometry}
\usepackage{graphicx,amsmath,xcolor}
\newcommand{\toprule}{\hline}
\newcommand{\midrule}{\hline}
\newcommand{\bottomrule}{\hline}
\newcommand{\FloatBarrier}{\clearpage}
\setlength{\emergencystretch}{2em}
\definecolor{ink}{HTML}{263448}
\title{Week 2: More structure,\newline but not yet a stronger forecast}
\author{MonteCarloMafia \\ PTSFC 2026/27}
\date{Week 2 research narrative}
\begin{document}
\maketitle
\begin{abstract}
Week 1 established a useful regression baseline, but left weak wind skill and imperfect interval coverage. Week 2 tested whether additional lag information and explicit annual seasonality could improve it without introducing external forecast data. The results were mixed: Fourier terms repaired a temperature model that had lost its seasonal training restriction, but delivered only a small and uncertain gain over the original baseline. Enhanced energy regressions improved average scores while weakening some interval coverage. The outcome was a decision to retain the submission baseline, rather than evidence that every extension failed.
\end{abstract}

\section{Where Week 1 left us}
The starting model was deliberately economical. For energy, separate regressions used the latest complete day's observation at the target hour and the previous week's matching slot, with a rolling sample of matching weekdays. For weather, one available same-hour daily lag was fitted using a seasonal window around the target day of year. Forecast quantiles were constructed by adding empirical regression-residual quantiles to the point forecast, with the configured spread multipliers.

This already captured substantial predictable structure in demand and residual demand. Weather was less convincing: temperature improved on seasonal climatology, while wind was close to its climatological reference. Coverage also exposed a distinction between a useful central forecast and a dependable predictive distribution. These observations motivate looking for more information in the existing series; they do not identify a unique cause of the remaining errors.
'''
tex += figure('01_week1_starting_point', 'The Week 1 starting point. Left: percentage score reduction relative to the target-specific benchmark; higher is better. Energy references are empirical matching-slot quantiles, while weather references are seasonal climatology. Right: empirical central-interval coverage, with dashed lines at the nominal 50\% and 95\% levels. Scores are scaled within each target because raw scores have different units. Strong energy gains coexist with limited wind skill and imperfect coverage.', 'start')
tex += r'''
\section{Why the Week 2 changes were plausible}
\subsection{Energy: a longer memory and a seasonal calendar}
The enhanced energy model retained the original recent-day and weekly predictors, then added observations from two and three weeks earlier. The rationale was that one unusual week should not be the only guide to recurring weekly behaviour. Annual sine and cosine terms supplied a smooth calendar signal that lagged observations might only partially encode:
\[
\widehat y_t=\beta_0+\beta_1 y_{t-r}+\beta_2 y_{t-7}
+\beta_3 y_{t-14}+\beta_4 y_{t-21}
+\gamma_s\sin(2\pi d_t/365.25)+\gamma_c\cos(2\pi d_t/365.25).
\]
Here $r$ is the distance from the target day to the last complete observed day, and $d_t$ is its day of year; all lags refer to the same target hour. The nominal training window remained 104 matching weekdays, with holiday-related exclusions. That kept the comparison close to the baseline, although additional exclusions and missing predictors could change the effective sample. Lag and Fourier additions were introduced together, so this experiment cannot isolate their individual energy contributions.

\subsection{Weather: separate persistence from seasonality}
A second available daily lag could carry information about the recent trajectory rather than just the latest level. Using the full historical sample could increase the number of training cases, but also mix different seasons. Annual Fourier terms offered a compact way to restore a changing seasonal mean when fitting over the full year.

The weather experiment therefore used five specifications:
\begin{center}
\begin{tabular}{lll}
\toprule
Model & Training window & Predictors \\
\midrule
W0 & Seasonal & One available daily lag \\
W1 & Seasonal & Two available daily lags \\
W2a & Full history & Two available daily lags \\
W2b & Full history & Two lags + annual sine/cosine \\
W2c & Full history & One lag + annual sine/cosine \\
\bottomrule
\end{tabular}
\end{center}
W0 versus W1 tests the extra lag under the seasonal restriction. W1 versus W2a changes the training window. W2a versus W2b adds Fourier terms to a full-history model. W2c versus W2b tests the second lag when both models already include Fourier seasonality. These comparisons explain more than selecting the smallest score from a leaderboard.

\section{What the weather results actually showed}
'''
tex += figure('02_weather_scores', 'Average weather scores on matched observations. Lower is better; the dashed line marks W0. Temperature becomes substantially worse when the seasonal restriction is removed without an explicit seasonal term (W2a). Fourier terms recover that loss (W2b), but the resulting score is only slightly below the original baseline. Wind shows no comparable benefit from Fourier terms. The panels retain separate target-specific scales.', 'weather')
tex += r'''
For temperature, W2a worsened the weekly mean score by about 12.0\% relative to W0. Adding Fourier terms improved W2b by about 11.6\% relative to W2a, yet left only about a 1.0\% gain over W0. That is the central lesson: recovering seasonality after removing a seasonal training restriction is a useful correction, but it is not automatically a material advance over a baseline that already handled seasonality.

The extra lag was also a weak source of incremental improvement. W1 improved temperature by about 0.6\% relative to W0, while W2b and W2c were almost indistinguishable. For wind, W1 was essentially unchanged; W2b and W2c were slightly worse than W0. The full-history model without Fourier terms, W2a, gave a small wind gain, but that gain was uncertain.
'''
tex += figure('03_weather_uncertainty', 'Paired weather gains with exploratory 95\% bootstrap intervals. Each point is the average weekly W0 score minus candidate score; values to the right of zero favour the candidate. Resampling whole weeks preserves the grouping of horizons. Temperature W2a is clearly worse in this exploratory comparison; the intervals for the apparent improvements over W0 include zero. These are descriptive intervals after inspecting several specifications, without a multiple-comparison correction or adjustment for serial dependence across weeks.', 'uncertainty')
tex += figure('04_weather_path', 'How weather gains accumulated across the evaluation year. Curves sum weekly baseline-minus-candidate scores, giving each forecast origin equal weight. A rising curve means that the candidate is gaining on W0; a falling curve means it is losing ground. The endpoints agree with the paired mean comparisons, while the paths show that gains and losses vary through time. These are cumulative sums of scores, not financial returns or independent evidence from a new test period.', 'path')
tex += r'''
The distributional results did not provide a decisive rescue. Temperature's 95\% coverage was about 90.7\% for W0 and 91.7\% for W2b, still below nominal. Its mean observation-minus-median error increased from about 0.98 to 1.21, indicating that the remaining low-median bias was not removed by Fourier seasonality. Wind coverage moved somewhat above nominal in the fuller models without a corresponding score gain. A wider or better-covered interval alone is not enough; the quantile score also rewards sharpness and penalizes misplaced quantiles.

\begin{table}[htbp]\centering\small
'''
tex += tabular(weather_summary)
tex += r'''
\caption{Weather metrics recomputed from saved predictions on common observed cases. Coverage is a percentage; $n$ counts target--horizon cases. Raw scores are comparable within a target.}
\end{table}
\FloatBarrier

\section{Energy improved, but the tradeoff mattered}
The energy result should not be described as a blanket failure. On matched observations the enhanced model improved average quantile scores for both demand and residual demand. However, the gains varied by horizon and did not consistently improve interval calibration.
'''
for r in ep.itertuples():
    title = r.target.replace('_', ' ')
    tex += f'For {title}, the paired weekly score gain was {r.gain_percent:.2f}\\%, with an exploratory 95\\% interval of [{r.low:.3f}, {r.high:.3f}] in score units. '
tex += '\n'
tex += figure('05_energy_horizons', 'Enhanced energy score changes by forecast horizon. Positive bars indicate lower scores than the baseline. Demand loses ground at earlier horizons but benefits at later horizons; residual demand improves at most horizons. The aggregate score can therefore hide a useful but uneven change. Percentages use each horizon\textquotesingle s own baseline score; they are not averaged to calculate the overall gain.', 'energy')
tex += figure('06_energy_coverage', 'The energy calibration tradeoff. Bars show observed coverage of the nominal 50\% and 95\% central intervals on the same cases for both models. Dashed lines mark nominal coverage. Residual-demand coverage falls with the enhanced specification, including a pronounced drop in 95\% coverage. Demand\textquotesingle s outer-interval coverage also deteriorates, despite some score gains. Coverage is a diagnostic alongside the proper score, rather than a substitute for it.', 'coverage')
tex += r'''
\begin{table}[htbp]\centering\small
'''
tex += tabular(energy_summary)
tex += r'''
\caption{Energy metrics on common observed baseline/enhanced cases. These estimates use the November 11 saved backtest and are not directly interpreted as changes from the earlier Week 1 evaluation period.}
\end{table}

The plausible explanation is a tradeoff between a more flexible conditional mean and the residual-based uncertainty estimate. Extra, correlated lags can add estimation variability; more regressors can reduce in-sample residual dispersion without guaranteeing well-calibrated out-of-sample intervals. Residual demand also depends on weather-driven renewable generation, which calendar terms and past demand cannot fully anticipate. These are hypotheses consistent with the outcome, not mechanisms isolated by this experiment. Effective sample changes, the fixed spread multipliers and joint feature additions also prevent a clean causal attribution.
\FloatBarrier

\section{Why we retained the Week 1 submission model}
Week 2 did not establish a sufficiently consistent replacement across scores, horizons and calibration. Weather's apparent gains over W0 were small and uncertain. Energy offered real exploratory score improvements, but its calibration tradeoff required separate work before adoption. The maintained submission code therefore continued selecting baseline \texttt{model} rows, while enhanced energy predictions and weather variants remained research comparisons. This describes the code's behaviour; the motivations above reconstruct a research rationale from the saved models and diagnostics, rather than claiming to quote a contemporaneous decision log.

The lesson was to ask whether a feature supplies new forecast information, rather than only a richer description of the historical seasonal pattern. Fourier terms can summarize the calendar, and extra lags can summarize persistence; neither observes the approaching weather system or forthcoming renewable production. That provided a reason to explore forecast weather inputs in Week 3. The Week 2 evidence motivates that next experiment but does not prove that external forecasts will succeed.

\section{Evidence, reproducibility and limits}
'''
tex += f'The Week 1 context uses saved forecast origins from {start} to {end}. The five-model weather experiment uses 52 origins from {wstart} to {wend}: 312 observed temperature cases and 311 observed wind cases per model. The energy comparison uses 52 origins from {estart} to {eend}, with 311 observed cases per energy target and model. These periods overlap substantially; they are not independent before/after experiments.\n\n'
tex += r'''
All metrics and figures were recomputed from row-level saved predictions. The quantile score for observation $y$, predicted quantile $q_\tau$ and level $\tau$ is
\[
QS_\tau(q_\tau,y)=2\bigl(\mathbf{1}\{y\leq q_\tau\}-\tau\bigr)(q_\tau-y),
\]
averaged across the five levels 0.025, 0.25, 0.5, 0.75 and 0.975. Summary tables pool observed target--horizon cases. Paired gains first average horizons within each week and then weight weeks equally; therefore tiny differences from pooled scores are possible when a realization is missing. Bootstrap intervals use 12,000 paired week resamples with seed 20261117. They do not establish prospective superiority after model selection.

The full validation audit, rather than the older audit in the original report directory, covers the scored weather identifiers and has no recorded training-target, training-predictor or forecast-predictor cutoff flags. It records four wind fallbacks each for W1, W2a and W2b and two for W2c; temperature has none. Those fallback predictions remain in the comparisons. The audit independently reconstructs timing restrictions; it does not certify historical observation publication delays, revisions or every implementation detail.

The workspace review also warns that the older report contains historical narrative and energy numbers that are not automatically updated with new inputs. This report avoids inheriting those values. Original acquisition metadata cannot be recovered with certainty from the saved CSVs, and the year used to inspect these specifications is not an untouched holdout. A sensible next step is to freeze a candidate, calibrate its intervals using only prior outcomes, and test on fresh forecast weeks before promoting it.

\paragraph{Bundle contents.}
\texttt{main.tex} is the Overleaf entry point. Vector PDFs and PNG previews are in \texttt{figures/}; derived tables and matched predictions are in \texttt{data/}. Source paths and SHA-256 hashes are recorded in \texttt{provenance.json}. The generating script and workspace review are included for traceability. This is a self-contained report bundle: it does not need the wider project to compile.
\end{document}
'''
(OUT/'main.tex').write_text(tex, encoding='utf-8')
(OUT/'README.md').write_text('# Week 2 Overleaf report\n\nUpload the ZIP to Overleaf, select main.tex and compile with pdfLaTeX.\n\nThe report reconstructs the research rationale and recomputes results from saved predictions. It distinguishes uncertain weather gains from energy score/calibration tradeoffs. Six vector PDF figures have matching PNG previews and explanatory captions in main.tex.\n\nData tables and matched predictions are included. The generator requires the original project layout and its Python dependencies; compilation needs only this bundle. Historical saved files were not overwritten.\n', encoding='utf-8')
(OUT/'WORKSPACE_REVIEW.md').write_bytes((ROOT/sources[4]).read_bytes())
(OUT/'build_overleaf_story.py').write_bytes(Path(__file__).read_bytes())
(OUT/'provenance.json').write_text(json.dumps({
    'sources': [{'path':p, 'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in sources],
    'bootstrap':{'seed':20261117,'resamples':12000,'unit':'forecast origin / week','interval':'percentile 95%, exploratory'},
    'note':'Narrative motivations are reconstructed, not a contemporaneous decision record.'}, indent=2)+'\n',encoding='utf-8')
archive = ROOT/'week2/Week2_Overleaf_Story.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.suffix not in ('.aux','.log','.out'):
            z.write(path,path.relative_to(OUT))
print(energy_summary.to_string(index=False))
print(ep.to_string(index=False))
print(f'Created {archive}')
