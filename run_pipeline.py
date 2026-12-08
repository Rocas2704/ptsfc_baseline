"""
PTSFC 2026/27 - WEEKLY PIPELINE

    python run_pipeline.py                      preview for the next Wednesday (runs/ only)
    python run_pipeline.py --final              the run that is uploaded (also writes submissions/<date>/)
    python run_pipeline.py --date 2026-11-25 --offline --no-backtest      quick re-run on cached data

Every run writes to its own folder runs/<date>/<UTC time>_<user>/ (never overwritten) with a
manifest.json (git commit, config, data hashes, information cutoff, versions).
--final additionally copies the submission + manifest + scores into submissions/<date>/. It refuses to
run with uncommitted code changes (--allow-dirty overrides, and is recorded) and refuses to overwrite
an existing final submission (--force moves the old one to superseded/).

Models: see ptsfc/models.py (energy: OLS on lags + ECMWF regressors; weather: multi-model EMOS with
MOS -> enhanced -> lagreg fallbacks). Workflow for the team: CONTRIBUTING.md.
"""
import argparse
import datetime as dt
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

from check_submission import check_df
from config import CFG, QCOLS, TARGETS
from ptsfc import manifest as mf
from ptsfc.backtest import compare, run_backtest, summarise
from ptsfc.data_energy import load_energy_data
from ptsfc.data_nwp import load_nwp
from ptsfc.data_weather import load_weather_data
from ptsfc.models import forecast_all
from ptsfc.utils import msg, resolve_forecast_date, wday_u

pd.set_option("display.width", 140)


def build_submission(FC, fd):
    sub = FC[FC.model == "model"].copy()
    sub[QCOLS] = np.sort(sub[QCOLS].to_numpy(float), axis=1).round(3)
    sub["forecast_date"] = f"{fd:%Y-%m-%d}"
    sub["target"] = pd.Categorical(sub["target"], categories=TARGETS, ordered=True)
    sub = sub.sort_values(["target", "horizon"])
    sub["target"] = sub["target"].astype(str)
    sub["horizon"] = sub["horizon"].astype(str) + " hour"
    return sub[["forecast_date", "target", "horizon"] + QCOLS].reset_index(drop=True)


def run_r_check(cfg, path):
    rscript = shutil.which("Rscript")
    if rscript and os.path.exists(cfg["r_check_script"]):
        out = subprocess.run([rscript, cfg["r_check_script"], path], capture_output=True, text=True)
        print(out.stdout.strip())
        if "Looks good!" not in out.stdout:
            raise SystemExit("The file did NOT pass the R check.")


def ensemble_weights(K):
    """Mean combination weight of every weather centre (lead days k and k+1 summed), per target."""
    if K.empty or "term" not in K:
        return None
    w = K[(K.model == "model") & K.term.astype(str).str.startswith("w_")]
    if w.empty:
        return None
    w = w.assign(source=w.term.str[2:].str.split("|").str[0])
    return (w.groupby(["target", "origin", "horizon", "source"]).beta.sum()
             .groupby(["target", "source"]).mean().unstack(0).round(3))


def weather_used(FC):
    """Which weather model was submitted for each variable (column "method" of the submitted rows)."""
    M = FC[(FC.model == "model") & FC.target.isin(["temperature", "wind"])]
    return {v: "/".join(sorted(set(g["method"].dropna()))) for v, g in M.groupby("target")} if "method" in M else {}


def latest_observations(ED, W):
    """Information actually available to the run (last non-missing observation per series, UTC)."""
    out = {c: ED.E.loc[ED.E[c].notna(), "time_utc"].max() for c in ("demand", "res_demand")}
    out.update({c: W[c].last_valid_index() for c in ("temperature", "wind")})
    return {k: (v.isoformat() if v is not None and not pd.isna(v) else None) for k, v in out.items()}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PTSFC weekly forecast pipeline", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--date", help="forecast date YYYY-MM-DD (a Wednesday; default: config or next Wednesday)")
    p.add_argument("--final", action="store_true", help="this is the run that is uploaded -> also write submissions/<date>/")
    p.add_argument("--force", action="store_true", help="with --final: replace an existing final submission (old one kept)")
    p.add_argument("--allow-dirty", action="store_true", help="with --final: allow uncommitted code changes (recorded)")
    p.add_argument("--offline", action="store_true", help="use only the cached data in data/")
    p.add_argument("--ens-sd", action="store_true", help="experiment: add row ens_sd (ECMWF-ENS spread in the variance); not submitted")
    p.add_argument("--ens-w", action="store_true", help="experiment: rows ens_w_* (weighted training rows); not submitted")
    p.add_argument("--ens-cov", action="store_true", help="experiment: rows ens_mmsd / ens_cloud_m / ens_cloud_v; not submitted")
    p.add_argument("--no-backtest", action="store_true", help="skip the backtest (faster)")
    p.add_argument("--no-plots", action="store_true", help="skip the plots")
    p.add_argument("--backtest-weeks", type=int, help="override cfg['backtest_weeks']")
    p.add_argument("--note", default="", help="free text stored in the manifest (what is being tested)")
    return p.parse_args(argv)


def main(argv=None, cfg=CFG):
    args = parse_args(argv)
    os.chdir(mf.ROOT)                                           # relative paths in config are project-root based
    cfg = dict(cfg)
    if args.date:
        cfg["forecast_date"] = args.date
    if args.offline:
        cfg["offline"] = True
    if args.ens_sd:
        cfg["ens_compare_sd"] = dict(cfg["ens_compare_sd"], vars=["temperature", "wind"])
        msg("EXPERIMENT --ens-sd ON: extra row ens_sd (not submitted)")
    if args.ens_w:
        cfg["ens_compare_w"] = dict(cfg["ens_compare_w"], vars=["temperature", "wind"])
        msg("EXPERIMENT --ens-w ON: extra rows ens_w_* and ens_so* (not submitted)")
    if args.ens_cov:
        cfg["ens_compare_cov"] = dict(cfg["ens_compare_cov"], vars=["temperature", "wind"])
        msg("EXPERIMENT --ens-cov ON: extra rows ens_mmsd / ens_cloud_m / ens_cloud_v (not submitted)")
    if args.no_backtest:
        cfg["run_backtest"] = False
    if args.no_plots:
        cfg["make_plots"] = False
    if args.backtest_weeks:
        cfg["backtest_weeks"] = args.backtest_weeks

    fd = resolve_forecast_date(cfg)
    git = mf.git_info()
    mode = "final" if args.final else "preview"
    if args.final:
        if wday_u(fd) != 3:
            raise SystemExit(f"--final needs a Wednesday forecast date, got {fd.date()}.")
        if git["dirty_files"] and not args.allow_dirty:
            raise SystemExit("--final refuses to run with uncommitted changes to tracked files:\n  "
                             + "\n  ".join(git["dirty_files"])
                             + "\nCommit them (the manifest stores the commit) or pass --allow-dirty.")
        if pd.Timestamp(dt.date.today()) != fd:
            msg("WARNING: final run for %s made on %s (the submission is due on the Wednesday itself).",
                fd.date(), dt.date.today())
    for d in (cfg["dir_data"], cfg["dir_output"], cfg["dir_archive"]):
        os.makedirs(d, exist_ok=True)
    run_dir = mf.new_run_dir(cfg["dir_output"], fd, git["user"])
    out = lambda name: os.path.join(run_dir, name)              # noqa: E731
    cutoff = pd.Timestamp.now(tz="UTC")
    msg("==== PTSFC | forecast_date = %s | %s run | team = %s | %s ====", fd.date(), mode, cfg["team_name"], run_dir)

    # 1) Data (the cache is updated unless --offline)
    ED = load_energy_data(cfg)
    W = load_weather_data(cfg)
    NWP = load_nwp(cfg, fd)                                  # ECMWF (+ ensemble) forecasts; None -> fallback models

    # 2) Forecast + submission file + official check
    coefs = []                                               # coefficient tables of every regression
    FC = forecast_all(ED, W, cfg, fd, NWP, live=True, coefs=coefs)
    FC.to_csv(out("all_models.csv"), index=False)
    K = pd.DataFrame(coefs)
    K.round(4).to_csv(out("coefficients.csv"), index=False)
    print("\n==== Submitted model: impact = beta * sd(x), per horizon (t-values in coefficients.csv) ====")
    print(K[(K.model == "model") & (K.term != "intercept")]
          .pivot_table(index=["target", "term"], columns="horizon", values="impact", sort=False).round(2).to_string())
    Wt = ensemble_weights(K)
    if Wt is not None:
        print("\n==== Ensemble: weight of each weather centre in this forecast (mean over horizons) ====")
        print(Wt.to_string())
    sub = build_submission(FC, fd)
    sub_name = f"{fd:%Y%m%d}_{cfg['team_name']}.csv"
    sub.to_csv(out(sub_name), index=False)
    print(sub.to_string())
    if not check_df(out(sub_name)):
        raise SystemExit("The file did NOT pass the check.")
    run_r_check(cfg, out(sub_name))

    info = dict(
        forecast_date=fd, mode=mode, note=args.note, team=cfg["team_name"],
        information_cutoff_utc=cutoff, latest_observation_utc=latest_observations(ED, W),
        nwp_available={k: v is not None for k, v in (NWP or {}).items()},
        weather_model_used=weather_used(FC),
        energy_model_used="lags + weather forecast" if "lagonly" in set(FC.model) else "lags only (v1)",
        git=git, command_line=argv, config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]), versions=mf.versions(),
        submission_sha256=mf.sha256(out(sub_name)), run_dir=run_dir.replace(os.sep, "/"))
    mf.write_manifest(out("manifest.json"), **info)

    # 3) Backtest + plots
    if cfg["run_backtest"]:
        msg("Backtest over the last %d weeks (weather origins: %s)...", cfg["backtest_weeks"],
            "daily" if cfg["backtest_weather_daily"] else "Wednesdays")
        coefs_bt = []
        B = run_backtest(ED, W, cfg, fd, NWP, coefs_bt)
        KB = pd.DataFrame(coefs_bt)
        KB.round(4).to_csv(out("coefficients_backtest.csv"), index=False)
        B.to_csv(out("backtest.csv"), index=False)
        print("\n==== Backtest summary ====")
        print(summarise(B).to_string())
        summarise(B, ("target", "horizon", "model")).to_csv(out("backtest_scores.csv"), index=False)
        if "method" in B:
            M = B[(B.model == "model") & B.target.isin(["temperature", "wind"])]
            print("\n==== Weather: share of backtest cases per submitted model (fallbacks) ====")
            print(M.groupby("target")["method"].value_counts(normalize=True).round(3).unstack(fill_value=0).to_string())
        C = compare(B, cfg)
        if C is not None:
            print("\n==== Paired comparisons (gain > 0 favours the candidate) ====")
            print(C.to_string())
            C.to_csv(out("comparisons.csv"), index=False)
        Wt = ensemble_weights(KB)
        if Wt is not None:
            print("\n==== Ensemble: mean weight of each weather centre over the backtest ====")
            print(Wt.to_string())
    if cfg["make_plots"]:
        from ptsfc import plots
        P = dict(plots.plots_preprocessing(ED, W))
        P["fc_01_current_forecast"] = plots.plot_current_forecast(FC, fd)
        if cfg["run_backtest"]:
            P.update(plots.plots_calibration(B))
            P["coef_01_impact_over_time"] = plots.plot_coefficients(KB)
        plots.save_plots(P, out("plots"), out("plots.pdf"))

    # 4) Final: copy the auditable record into submissions/<date>/ (tracked in git)
    if args.final:
        # course weather benchmark (raw ECMWF-ENS): only downloadable on the Wednesday itself
        from ptsfc.ecmwf_ens import archive_members
        bench = archive_members(cfg, fd)
        if bench is None:
            msg("WARNING: ECMWF-ENS benchmark NOT archived -> run `python archive_ecmwf_ens.py` this afternoon.")
        target = mf.guard_final(cfg["dir_archive"], fd, sub_name, force=args.force)
        for name in (sub_name, "manifest.json", "all_models.csv", "coefficients.csv", "backtest_scores.csv", "comparisons.csv"):
            if os.path.exists(out(name)):
                shutil.copy(out(name), os.path.join(target, name))
        msg("FINAL submission recorded in %s -> upload %s and commit that folder%s.", target,
            os.path.join(target, sub_name), f" and {bench}" if bench else "")
    msg("Energy: %s | Weather submitted: %s", info["energy_model_used"],
        ", ".join(f"{v} = {m}" for v, m in info["weather_model_used"].items()))
    msg("Done (%s run). Files in %s", mode, run_dir)
    return run_dir


if __name__ == "__main__":
    main()
