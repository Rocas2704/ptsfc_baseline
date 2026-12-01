"""Export a self-contained Markdown/LaTeX research report and its figure/data bundle."""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TARGETS
from diagnostics import prepare, summary

ROOT = Path(__file__).resolve().parents[1]   # project root; this script lives in research/
NAMES = {'demand': 'Demand', 'res_demand': 'Residual demand', 'temperature': 'Temperature', 'wind': 'Wind'}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def escaped(text):
    substitutions = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
                     '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(substitutions.get(c, c) for c in text)


def inline(text):
    # Preserve inline mathematical notation while escaping ordinary report prose.
    tokens = []
    def protect(match):
        tokens.append(match.group())
        return f'ZZTOKEN{len(tokens)-1}ZZ'
    text = re.sub(r'\\\(.*?\\\)', protect, text)
    def protect_url(match):
        tokens.append(r'\url{' + match.group().rstrip('.') + '}')
        return f'ZZTOKEN{len(tokens)-1}ZZ'
    text = re.sub(r'https://[^\s]+', protect_url, text)
    text = escaped(text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', text)
    text = re.sub(r'`([^`]+)`', r'\\texttt{\1}', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'\\emph{\1}', text)
    for i, token in enumerate(tokens):
        text = text.replace(f'ZZTOKEN{i}ZZ', token)
    return text


def latex(markdown):
    preamble = r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=22mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,xcolor,fancyhdr}
\usepackage[hidelinks]{hyperref}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small PTSFC 2026/27 | Research log}
\fancyhead[R]{\small Version 2.0 | MonteCarloMafia}
\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\begin{document}
'''
    out, lines, i = [preamble], markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i].strip()
        if line == '$$':
            math = []
            i += 1
            while i < len(lines) and lines[i].strip() != '$$':
                math.append(lines[i])
                i += 1
            out.extend([r'\[', *math, r'\]'])
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+', c) for c in cells):
                    rows.append(cells)
                i += 1
            cols = len(rows[0])
            out.extend([r'\begin{center}\small', r'\resizebox{\linewidth}{!}{%',
                        r'\begin{tabular}{' + 'l' * cols + '}', r'\hline'])
            for j, row in enumerate(rows):
                cells = [inline(c) for c in row]
                if j == 0:
                    cells = [r'\textbf{' + c + '}' for c in cells]
                out.append(' & '.join(cells) + r' \\')
                if j == 0:
                    out.append(r'\hline')
            out.extend([r'\hline', r'\end{tabular}}', r'\end{center}'])
            continue
        elif line.startswith('!['):
            match = re.fullmatch(r'!\[(.*)\]\(([^)]+)\)', line)
            if not match:
                raise ValueError(f'Invalid figure reference: {line}')
            caption, path = match.groups()
            label = Path(path).stem.replace('_', '-')
            out.extend([r'\begin{figure}[htbp]', r'\centering',
                        r'\includegraphics[width=\linewidth,height=0.65\textheight,keepaspectratio]{' + path + '}',
                        r'\caption{' + inline(caption) + '}', r'\label{fig:' + label + '}', r'\end{figure}'])
        elif line.startswith('### '):
            out.append(r'\subsection*{' + inline(line[4:]) + '}')
        elif line.startswith('## '):
            title = re.sub(r'^\d+\s+', '', line[3:])
            if title == 'References and source artifacts':
                out.extend([r'\clearpage', r'\section*{' + title + '}'])
            else:
                out.append(r'\section{' + inline(title) + '}')
        elif line.startswith('# '):
            out.append(r'{\LARGE\bfseries ' + inline(line[2:]) + r'\par}\vspace{4mm}')
        elif re.match(r'^(?:\d+\.|-)\s', line):
            out.append(r'\noindent ' + inline(line) + r'\par')
        elif line:
            out.append(inline(line))
        else:
            out.append('')
        i += 1
    out.extend([r'\clearpage', r'\end{document}'])
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'reports/week3/output/improved/20261111')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/week3/reports/research_log_v2')
    args = parser.parse_args(argv)
    run, out = args.run.resolve(), args.output.resolve()
    for name in ['figures', 'data']:
        (out / name).mkdir(parents=True, exist_ok=True)
    copied = []
    def copy(source, relative, role):
        source = Path(source)
        dest = out / relative
        shutil.copy2(source, dest)
        copied.append(dict(file=relative, source=str(source.relative_to(ROOT)), role=role,
                           sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    metadata = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    fd = pd.Timestamp(metadata['forecast_date'])
    initial_path = ROOT / 'reports/week1/output/backtest_20261104.csv'
    initial = prepare(pd.read_csv(initial_path))
    paired = pd.read_csv(run / 'paired_comparison.csv')
    predictions = prepare(pd.read_csv(run / 'backtest_predictions.csv'))
    lag_path = ROOT / 'reports/week2/output/workspace_validation/full_audit/paired_comparison.csv'
    if not lag_path.exists():
        raise FileNotFoundError('The verified earlier five-model comparison is required for the historical log')
    lag = pd.read_csv(lag_path)
    lag_predictions = pd.read_csv(ROOT / 'reports/week2/output/weather_experiment/predictions.csv')
    comparison_dir = run / f'plots_{fd:%Y%m%d}'
    full = pd.read_csv(comparison_dir / 'comparison_scores.csv')
    selected = pd.read_csv(run / 'selection.csv')
    audit = pd.read_csv(run / 'timing_audit.csv')
    flagcols = [c for c in audit if c.endswith('_after_cutoff')]
    if audit[flagcols].any().any():
        raise ValueError('Cannot report a passed timing audit with flagged violations')

    initial_rows = []
    for target in TARGETS:
        g = initial.loc[initial.target.eq(target)]
        model = g.loc[g.model.eq('model')]
        refname = 'benchmark' if target in ['demand', 'res_demand'] else 'climatology'
        ref = g.loc[g.model.eq(refname)]
        mqs, rqs = model.qs.mean(), ref.qs.mean()
        initial_rows.append([NAMES[target], f'{mqs:.3f}', f'{rqs:.3f}', f'{100*(1-mqs/rqs):.1f}%',
                             f'{model.error.mean():+.3f}', f'{100*model.in50.mean():.1f}%',
                             f'{100*model.in95.mean():.1f}%', len(model)])
    initial_table = table(['Target', 'Model QS', 'Ref. QS', 'Gain', 'Bias', 'Cov. 50%', 'Cov. 95%', 'N/model'], initial_rows)
    lag_rows = [[NAMES[r.target], r.candidate, f'{r.reference_QS:.3f}', f'{r.candidate_QS:.3f}',
                 f'{r.gain_percent:+.2f}%', f'[{r.CI_low:+.3f}, {r.CI_high:+.3f}]']
                for r in lag.loc[lag.reference.eq('W0')].itertuples()]
    lag_table = table(['Target', 'Model', 'W0 QS', 'Candidate QS', 'Gain', 'Weekly gain 95% CI'], lag_rows)
    val = paired.loc[paired.split.eq('validation')]
    chosen_weather = [('temperature', 'nwp_normal'), ('wind', 'nwp_truncnorm')]
    val_rows, cal_rows = [], []
    for target, model in chosen_weather:
        r = val.loc[val.target.eq(target) & val.model.eq(model)].iloc[0]
        val_rows.append([NAMES[target], f'{r.baseline_QS:.4f}', f'{r.candidate_QS:.4f}', f'{r.gain_percent:.2f}%',
                         int(r.n_cases), f'[{r.gain_CI_low:+.3f}, {r.gain_CI_high:+.3f}]'])
        for name, label in [('baseline', 'Baseline'), (model, 'Calibrated ECMWF')]:
            group = predictions.loc[predictions.target.eq(target) & predictions.model.eq(name)
                                    & predictions['split'].eq('validation')]
            cal_rows.append([NAMES[target], label, f'{group.error.mean():+.3f}',
                             f'{100*group.in50.mean():.1f}%', f'{100*group.in95.mean():.1f}%'])
    full_rows = []
    for target in TARGETS:
        g = full.loc[full.target.eq(target)]
        base = g.loc[g.model.eq('baseline')].iloc[0].mean_QS
        for r in g.itertuples():
            full_rows.append([NAMES[target], r.model, f'{r.mean_QS:.4f}', f'{100*(1-r.mean_QS/base):.2f}%',
                              f'{r.bias:+.3f}', f'{100*r.cov50:.1f}%', f'{100*r.cov95:.1f}%', int(r.n)])
    alternatives = []
    for (target, model), group in paired.groupby(['target', 'model'], sort=False):
        dev, valid = [group.loc[group.split.eq(split)].iloc[0] for split in ['development', 'validation']]
        alternatives.append([NAMES[target], model, f'{dev.gain_percent:+.2f}%', f'{valid.gain_percent:+.2f}%',
                             f'{100*valid.cov95:.1f}%', f'[{valid.gain_CI_low:+.3f}, {valid.gain_CI_high:+.3f}]'])
    period = lambda values: f'{pd.to_datetime(values).min():%d %B %Y}--{pd.to_datetime(values).max():%d %B %Y}'
    substitutions = dict(REPORT_DATE='10 November 2026', FORECAST_DATE=fd.strftime('%d %B %Y'),
        CREATED=metadata['created_utc'], CUTOFF=metadata['information_cutoff'],
        SUBMISSION=f'{fd:%Y%m%d}_{metadata["configuration"]["team_name"]}.csv',
        INITIAL_PERIOD=period(initial.origin), INITIAL_ROWS=f'{len(initial):,}',
        EVALUATION_PERIOD=period(predictions.origin), LAG_PERIOD=period(lag_predictions.origin),
        VALIDATION_PERIOD=period(predictions.loc[predictions['split'].eq('validation'), 'origin']),
        INITIAL_TABLE=initial_table, LAG_TABLE=lag_table,
        VALIDATION_TABLE=table(['Target', 'Baseline QS', 'Calibrated QS', 'Gain', 'N/model', 'Weekly gain 95% CI'], val_rows),
        VALIDATION_CALIBRATION_TABLE=table(['Target', 'Model', 'Bias', 'Cov. 50%', 'Cov. 95%'], cal_rows),
        FULL_TABLE=table(['Target', 'Model', 'QS', 'Gain', 'Bias', 'Cov. 50%', 'Cov. 95%', 'N/model'], full_rows),
        ALTERNATIVES_TABLE=table(['Target', 'Candidate', 'Dev. gain', 'Val. gain', 'Val. 95% cov.', 'Val. weekly gain CI'], alternatives),
        TIMING_ROWS=f'{len(audit):,}',
        LOG_TABLE=table(['Stage', 'Change', 'Finding', 'Decision'], [
            ['1.0', 'Initial lag baseline', 'Strong energy; weaker weather', 'Establish references'],
            ['1.1', 'More lags / Fourier', 'Small uncertain gains vs W0', 'Do not promote weather variants'],
            ['1.2', 'Rolling calibration', 'Unstable validation gains', 'Keep comparison candidates'],
            ['2.0', 'Fixed-run ECMWF calibration', 'Large weather QS reductions', 'Select normal / truncated normal'],
            ['2.0', 'Regional energy weather', 'Residual-load calibration weak', 'Retain both energy baselines'],
            ['Next', 'Prospective / ensemble archive', 'Long real-time evidence pending', 'Freeze and monitor']]))
    markdown = (ROOT / 'reports/week3/docs/research_log_v2_template.md').read_text(encoding='utf-8')
    for key, value in substitutions.items():
        markdown = markdown.replace(f'@@{key}@@', str(value))
    if re.search(r'@@[A-Z_]+@@', markdown):
        raise ValueError('Unresolved report placeholders')

    figures = [
        (ROOT / 'reports/week1/output/plots_20261104/cal_03_quantile_score.png', 'initial_quantile_score.png', 'Archived initial model/reference score plot'),
        (ROOT / 'reports/week2/output/workspace_validation/full_audit/temperature_all_models_vs_W0.png', 'lag_temperature_comparison.png', 'Earlier paired observation-only weather experiment'),
        (comparison_dir / 'cal_03_quantile_score.png', 'comparison_quantile_score.png', 'Full-period matched score by horizon'),
        (comparison_dir / 'cal_01_coverage.png', 'comparison_coverage.png', 'Full-period matched interval coverage'),
        (comparison_dir / 'cal_02_reliability.png', 'comparison_reliability.png', 'Full-period matched quantile reliability'),
        (comparison_dir / 'cal_05_backtest_36h_comparison.png', 'interval_comparison.png', 'Matched horizon-36 intervals with shared scales'),
        (comparison_dir / 'fc_01_current_forecast.png', 'current_forecast.png', 'Prepared current forecast; Tuesday preview')]
    for source, name, role in figures:
        copy(source, f'figures/{name}', role)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (target, model) in zip(axes, chosen_weather):
        r = val.loc[val.target.eq(target) & val.model.eq(model)].iloc[0]
        bars = ax.bar(['Lag baseline', 'Calibrated ECMWF'], [r.baseline_QS, r.candidate_QS], color=['tab:blue', 'tab:purple'])
        ax.bar_label(bars, fmt='%.3f', padding=3)
        ax.set_ylim(0, r.baseline_QS * 1.2)
        ax.set_title(f'{NAMES[target]}: {r.gain_percent:.1f}% lower QS')
        ax.set_ylabel('Mean weekly quantile score')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Final 13 chronological validation weeks (78 matched cases/model)')
    fig.tight_layout()
    fig.savefig(out / 'figures/validation_scores.pdf', bbox_inches='tight')
    fig.savefig(out / 'figures/validation_scores.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    copied.append(dict(file='figures/validation_scores.pdf', source='data/paired_comparison.csv',
                       role='Validation-only score plot generated from saved paired comparisons',
                       sha256=hashlib.sha256((out / 'figures/validation_scores.pdf').read_bytes()).hexdigest()))
    for source, name in [
        (initial_path, 'initial_backtest.csv'), (lag_path, 'five_model_paired_comparison.csv'),
        (run / 'paired_comparison.csv', 'paired_comparison.csv'),
        (run / 'paired_comparison_operational_period.csv', 'paired_comparison_operational_period.csv'),
        (comparison_dir / 'comparison_scores.csv', 'full_period_comparison_scores.csv'),
        (comparison_dir / 'comparison_backtest.csv', 'matched_backtest.csv'),
        (run / 'selection.csv', 'selection.csv'), (run / 'run.json', 'forecast_run.json'),
        (run / 'timing_audit.csv', 'timing_audit.csv'), (run / 'unavailable.csv', 'unavailable.csv'),
        (run / substitutions['SUBMISSION'], substitutions['SUBMISSION'])]:
        copy(source, f'data/{name}', 'Frozen input or forecast artifact')
    (out / 'report.md').write_text(markdown, encoding='utf-8')
    (out / 'main.tex').write_text(latex(markdown), encoding='utf-8')
    pd.DataFrame([r for r in copied if r['file'].startswith('figures/')]).to_csv(out / 'figure_index.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps(dict(report_version='2.0', sources=copied,
        generated_at=pd.Timestamp.now(tz='UTC').isoformat(), forecast_run=str(run.relative_to(ROOT)),
        report_sha256=hashlib.sha256(markdown.encode()).hexdigest()), indent=2), encoding='utf-8')
    (out / 'README.md').write_text(
        '# Overleaf project\n\nUpload the ZIP as a new Overleaf project, then choose main.tex and pdfLaTeX. '
        'All figure/data paths are relative; no bibliography tool or Python execution is needed in Overleaf.\n\n'
        'main.tex is the editable report; report.md is a copyable prose draft. Figures have captions and LaTeX labels '
        '(for example fig:validation-scores and fig:interval-comparison). Cite them with \\ref{fig:validation-scores}.\n\n'
        'The results are a November 10 snapshot for the November 11 preview. No competition submission or '
        'independent holdout performance is claimed. Source tables and provenance are included in data/.\n\n'
        'Regenerate from the repository with python build_research_log.py. Regeneration overwrites generated main.tex '
        'and report.md; keep manual edits in a separate Overleaf copy.\n', encoding='utf-8')
    bundle(out)
    print(f'Report source: {out / "main.tex"}\nCopyable draft: {out / "report.md"}', flush=True)


def bundle(directory):
    path = directory.parent / 'PTSFC_research_log_v2_overleaf.zip'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(directory.rglob('*')):
            if file.is_file() and file.suffix not in ('.aux', '.log', '.out', '.toc'):
                archive.write(file, file.relative_to(directory))
    print(f'Overleaf ZIP: {path}', flush=True)
    return path


if __name__ == '__main__':
    main()
