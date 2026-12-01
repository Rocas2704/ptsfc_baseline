# Overleaf project

Upload the ZIP as a new Overleaf project, then choose main.tex and pdfLaTeX. All figure/data paths are relative; no bibliography tool or Python execution is needed in Overleaf.

main.tex is the editable report; report.md is a copyable prose draft. Figures have captions and LaTeX labels (for example fig:validation-scores and fig:interval-comparison). Cite them with \ref{fig:validation-scores}.

The results are a November 10 snapshot for the November 11 preview. No competition submission or independent holdout performance is claimed. Source tables and provenance are included in data/.

Regenerate from the repository with python build_research_log.py. Regeneration overwrites generated main.tex and report.md; keep manual edits in a separate Overleaf copy.
