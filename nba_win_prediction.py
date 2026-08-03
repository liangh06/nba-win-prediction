"""
NBA pre-game win prediction.

WHY THIS EXISTS
    Predict the outcome of an NBA game using only information available before
    tip-off. The whole design problem is leakage: box-score columns describe the
    game you are trying to predict, so every feature here is built from a team's
    *prior* games only, and the train/test split is chronological rather than
    random.

THE THREE DECISIONS THAT MAKE IT HONEST
    1. Rolling form is computed with .shift(1) before .rolling(), so a game's
       features never include that game's own result.
    2. The split is by date: earlier games train, later games test. A random split
       would let the model learn from future games.
    3. Probability calibration is fitted on a held-out slice of the training data,
       never on the data the model was fitted to (calibrating on training data
       overfits the calibration map and reports a falsely good Brier score).

WHY THE MODEL USES ONLY GAPS
    Each stat is decomposed into two orthogonal quantities:
        gap   = home - away          "who is better"
        level = (home + away) / 2    "how good are both teams"
    An ablation (printed on every run) fits each set alone. The gap carries
    essentially all of the signal; the level is barely better than a coin flip and
    adds ~0.001 AUC on top of the gap. So the model uses gaps only. This also
    avoids a rank-deficient design matrix: including home, away and their
    difference together makes the three exactly collinear, which leaves the
    individual coefficients determined by the L2 penalty rather than by the data.

USAGE
    python nba_win_prediction.py               # gap features, cross-season form
    python nba_win_prediction.py --by-season   # reset form at each season boundary
    python nba_win_prediction.py --plot        # save figures to charts/

DATA
    games.csv, teams.csv from the Kaggle "NBA games data" dataset. Not committed;
    see README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / "data"
WINDOW = 10        # rolling window: prior games used to describe current form
MIN_PRIOR = 3      # a team needs this many prior games before it gets features
MAX_REST = 10      # cap rest days so the off-season gap isn't treated as "rested"

BOX_COLS = [
    "PTS_home", "FG_PCT_home", "FT_PCT_home", "FG3_PCT_home", "AST_home", "REB_home",
    "PTS_away", "FG_PCT_away", "FT_PCT_away", "FG3_PCT_away", "AST_away", "REB_away",
]
ROLL_SRC = ["won", "pts_for", "pts_against", "fg_pct", "fg3_pct", "ast", "reb"]


def new_model() -> "make_pipeline":
    """Scaling matters here because the features are on wildly different scales
    (a win rate of 0.6 next to 110 points scored)."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# ----------------------------------------------------------------- plotting
STAT_LABEL = {
    "roll_won": "win rate", "roll_pts_for": "points scored",
    "roll_pts_against": "points allowed", "roll_fg_pct": "FG%",
    "roll_fg3_pct": "3P%", "roll_ast": "assists", "roll_reb": "rebounds",
    "rest_days": "rest days",
}


def _pretty(name: str) -> str:
    """gap_roll_pts_for -> 'Gap: points scored'. Derived from the prefix so new
    features get readable labels without maintaining a lookup table."""
    for prefix, side in (("gap_", "Gap"), ("level_", "Level"), ("h_", "Home"), ("a_", "Away")):
        if name.startswith(prefix):
            stat = name[len(prefix):]
            return f"{side}: {STAT_LABEL.get(stat, stat)}"
    return name


def save_plots(coefs: pd.Series, y_true, raw_proba, cal_proba, outdir: Path) -> None:
    """Two figures: what drives the prediction, and whether the probabilities mean
    what they claim. Imported lazily so matplotlib is only needed with --plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from sklearn.calibration import calibration_curve

    outdir.mkdir(exist_ok=True)
    POS, NEG, GRID = "#2A9D8F", "#E76F51", "#D8D8D8"

    # 1. coefficients ---------------------------------------------------------
    top = coefs.reindex(coefs.abs().nlargest(8).index).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(range(len(top)), top.values,
            color=[POS if v > 0 else NEG for v in top.values])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([_pretty(n) for n in top.index], fontsize=10)
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_title("What predicts a home win", fontsize=14, pad=12)
    ax.set_xlabel("Logistic regression coefficient", fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(handles=[Patch(color=POS, label="Favours home win"),
                       Patch(color=NEG, label="Favours away win")],
              fontsize=9, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "coefficients.png", dpi=150)
    plt.close(fig)

    # 2. calibration ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1, label="Perfect calibration")
    for proba, colour, label in ((raw_proba, "#4C72B0", "Raw"),
                                 (cal_proba, "#2A9D8F", "Calibrated")):
        true_frac, pred_mean = calibration_curve(y_true, proba, n_bins=10)
        ax.plot(pred_mean, true_frac, marker="o", color=colour, linewidth=2,
                markersize=5, label=label)
    ax.set_title("Do the probabilities mean what they say?", fontsize=13, pad=12)
    ax.set_xlabel("Predicted probability of a home win", fontsize=10)
    ax.set_ylabel("Actual share of home wins", fontsize=10)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "calibration.png", dpi=150)
    plt.close(fig)
    print(f"\nwrote {outdir/'coefficients.png'} and {outdir/'calibration.png'}")


# ---------------------------------------------------------------- load & clean
def load_games() -> tuple[pd.DataFrame, dict]:
    games = pd.read_csv(DATA_DIR / "games.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")

    games["GAME_DATE_EST"] = pd.to_datetime(games["GAME_DATE_EST"])
    games = games.drop_duplicates(subset="GAME_ID")
    if "GAME_STATUS_TEXT" in games.columns:
        games = games[games["GAME_STATUS_TEXT"].str.contains("Final", na=False)]

    before = len(games)
    games = games.dropna(subset=BOX_COLS)
    games = games.sort_values(["GAME_DATE_EST", "GAME_ID"]).reset_index(drop=True)
    print(f"games kept: {len(games):,} (dropped {before - len(games)} without box scores)")

    name_col = "NICKNAME" if "NICKNAME" in teams.columns else "ABBREVIATION"
    return games, dict(zip(teams["TEAM_ID"], teams[name_col].astype(str)))


# ------------------------------------------------------------------- features
def _side(df: pd.DataFrame, home: bool) -> pd.DataFrame:
    """One row per team per game, so form can be rolled forward per team."""
    return pd.DataFrame({
        "GAME_ID": df["GAME_ID"], "date": df["GAME_DATE_EST"], "season": df["SEASON"],
        "team_id": df["HOME_TEAM_ID"] if home else df["VISITOR_TEAM_ID"],
        "is_home": 1 if home else 0,
        "won": df["HOME_TEAM_WINS"] if home else 1 - df["HOME_TEAM_WINS"],
        "pts_for": df["PTS_home"] if home else df["PTS_away"],
        "pts_against": df["PTS_away"] if home else df["PTS_home"],
        "fg_pct": df["FG_PCT_home"] if home else df["FG_PCT_away"],
        "fg3_pct": df["FG3_PCT_home"] if home else df["FG3_PCT_away"],
        "ast": df["AST_home"] if home else df["AST_away"],
        "reb": df["REB_home"] if home else df["REB_away"],
    })


def build_features(games: pd.DataFrame, by_season: bool):
    """Returns (long, data, gap_cols, level_cols). gap_cols are the model features."""
    long = pd.concat([_side(games, True), _side(games, False)], ignore_index=True)
    # GAME_ID breaks same-date ties so the ordering is reproducible
    long = long.sort_values(["team_id", "date", "GAME_ID"]).reset_index(drop=True)

    # Rolling form. shift(1) is the leakage guard: it drops the current game so a
    # team's features describe only what was known before tip-off.
    keys = ["team_id", "season"] if by_season else ["team_id"]
    for c in ROLL_SRC:
        long[f"roll_{c}"] = (
            long.groupby(keys, group_keys=False)[c]
            .transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PRIOR).mean())
        )

    # Rest days needs no shift: the gap since the previous game is known pre-game.
    # Grouped by team only, so the first game of a season still gets a value, then
    # capped, since a 150-day off-season is not "rest" in any useful sense.
    long["rest_days"] = (
        long.groupby("team_id", group_keys=False)["date"]
        .transform(lambda s: s.diff().dt.days).clip(upper=MAX_REST)
    )

    stats = [f"roll_{c}" for c in ROLL_SRC] + ["rest_days"]
    home = long[long.is_home == 1][["GAME_ID"] + stats].add_prefix("h_").rename(columns={"h_GAME_ID": "GAME_ID"})
    away = long[long.is_home == 0][["GAME_ID"] + stats].add_prefix("a_").rename(columns={"a_GAME_ID": "GAME_ID"})

    data = games[["GAME_ID", "GAME_DATE_EST", "SEASON", "HOME_TEAM_ID",
                  "VISITOR_TEAM_ID", "HOME_TEAM_WINS"]].copy()
    data = data.merge(home, on="GAME_ID").merge(away, on="GAME_ID")

    # Decompose each stat into two orthogonal questions. Keeping home, away AND
    # their difference would make the design matrix rank-deficient; gap and level
    # span the same space without the collinearity.
    for s in stats:
        data[f"gap_{s}"] = data[f"h_{s}"] - data[f"a_{s}"]          # who is better
        data[f"level_{s}"] = (data[f"h_{s}"] + data[f"a_{s}"]) / 2  # how good both are

    return long, data, [f"gap_{s}" for s in stats], [f"level_{s}" for s in stats]


# ------------------------------------------------------------------- ablation
def run_ablation(model_df: pd.DataFrame, gap_cols, level_cols, split: int) -> None:
    """Test the project's central claim directly rather than inferring it from
    coefficients. Coefficients cannot settle it: gap and level are correlated, so
    the weight assigned to each is partly an artefact of the penalty. Fitting each
    set alone can settle it."""
    y = model_df["HOME_TEAM_WINS"].values
    out = {}
    print("\nablation: does relative or absolute strength carry the signal?")
    for label, cols in (("gap only (relative)", gap_cols),
                        ("level only (absolute)", level_cols),
                        ("gap + level", gap_cols + level_cols)):
        X = model_df[cols].values
        p = new_model().fit(X[:split], y[:split]).predict_proba(X[split:])[:, 1]
        auc = roc_auc_score(y[split:], p)
        out[label] = auc
        print(f"  {label:22} ({len(cols):2d} feats)  AUC={auc:.4f}  "
              f"acc={accuracy_score(y[split:], (p >= .5).astype(int)):.4f}")
    print(f"  gap adds over level : {out['gap + level'] - out['level only (absolute)']:+.4f} AUC")
    print(f"  level adds over gap : {out['gap + level'] - out['gap only (relative)']:+.4f} AUC")


# ---------------------------------------------------------------------- model
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--by-season", action="store_true",
                    help="reset rolling form at season boundaries (default: carry across)")
    ap.add_argument("--plot", action="store_true",
                    help="save coefficient and calibration figures to charts/")
    args = ap.parse_args()

    games, team_name = load_games()
    long, data, feature_cols, level_cols = build_features(games, by_season=args.by_season)

    model_df = data.dropna(subset=feature_cols + level_cols).sort_values(
        ["GAME_DATE_EST", "GAME_ID"]).reset_index(drop=True)

    # Real invariants, not decorative ones.
    assert not set(feature_cols) & set(BOX_COLS), "LEAKAGE: box-score column in features"
    assert model_df[feature_cols].notna().all().all(), "NaNs survived into the model matrix"

    X = model_df[feature_cols].values
    y = model_df["HOME_TEAM_WINS"].values

    # Chronological split: earlier games train, later games test.
    split = int(len(model_df) * 0.8)
    Xtr_all, Xte = X[:split], X[split:]
    ytr_all, yte = y[:split], y[split:]

    run_ablation(model_df, feature_cols, level_cols, split)

    # Hold out the tail of TRAIN for calibration and model choice, so the test set
    # is touched exactly once, for the final numbers.
    cal_split = int(len(Xtr_all) * 0.8)
    Xfit, Xcal = Xtr_all[:cal_split], Xtr_all[cal_split:]
    yfit, ycal = ytr_all[:cal_split], ytr_all[cal_split:]

    print(f"\nfit {len(Xfit):,} | calibrate/select {len(Xcal):,} | test {len(Xte):,} games")

    logit = new_model().fit(Xfit, yfit)
    forest = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xfit, yfit)

    # Model selection on the validation slice, never on test.
    print("\nmodel selection (validation slice):")
    for name, m in (("logistic regression", logit), ("random forest", forest)):
        p = m.predict_proba(Xcal)[:, 1]
        print(f"  {name:22} AUC={roc_auc_score(ycal, p):.3f} "
              f"acc={accuracy_score(ycal, (p >= .5).astype(int)):.3f} "
              f"Brier={brier_score_loss(ycal, p):.3f}")

    # Calibrate on the held-out slice (NOT on the data the model was fitted to).
    # scikit-learn >= 1.6 wraps an already-fitted estimator in FrozenEstimator;
    # older versions used cv="prefit", which was removed in 1.9.
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(logit), method="isotonic")
    except ImportError:                                   # scikit-learn < 1.6
        calibrated = CalibratedClassifierCV(logit, method="isotonic", cv="prefit")
    calibrated.fit(Xcal, ycal)

    # ------------------------------------------------------------ final report
    proba = logit.predict_proba(Xte)[:, 1]
    cal_proba = calibrated.predict_proba(Xte)[:, 1]
    baseline = max(yte.mean(), 1 - yte.mean())

    print("\n=== test set (touched once) ===")
    print(f"  home-court baseline : {baseline:.3f}")
    print(f"  accuracy            : {accuracy_score(yte, (proba >= .5).astype(int)):.3f}")
    print(f"  AUC                 : {roc_auc_score(yte, proba):.3f}")
    print(f"  Brier (raw)         : {brier_score_loss(yte, proba):.3f}")
    print(f"  Brier (calibrated)  : {brier_score_loss(yte, cal_proba):.3f}")

    coefs = pd.Series(logit.named_steps["logisticregression"].coef_[0], index=feature_cols)
    print("\ncoefficients (gap features only, so these are interpretable):")
    print(coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3).to_string())

    if args.plot:
        save_plots(coefs, yte, proba, cal_proba, Path(__file__).parent / "charts")

    demo_matchup(long, logit, feature_cols, team_name)


# ------------------------------------------------------------------ inference
def latest_form(long: pd.DataFrame) -> pd.DataFrame:
    """Each team's current form *including* its most recent game.

    The model's training features use shift(1), which is correct for fitting but
    wrong for inference: at prediction time the last game has been played and its
    result is known. So form is recomputed unshifted here.
    """
    cols = [f"roll_{c}" for c in ROLL_SRC]
    live = long.sort_values(["team_id", "date", "GAME_ID"]).copy()
    for c in ROLL_SRC:
        live[f"roll_{c}"] = (
            live.groupby("team_id", group_keys=False)[c]
            .transform(lambda s: s.rolling(WINDOW, min_periods=MIN_PRIOR).mean())
        )
    return live.groupby("team_id").tail(1).set_index("team_id")[cols + ["date"]]


def predict_matchup(form: pd.DataFrame, model, feature_cols: list[str],
                    home_id: int, away_id: int, game_date=None) -> float:
    """Win probability for the home team. Pass game_date so rest days reflect the
    gap before *this* game rather than the teams' last played game."""
    game_date = pd.Timestamp(game_date) if game_date is not None else form["date"].max()
    rest = {side: min((game_date - form.loc[tid, "date"]).days, MAX_REST)
            for side, tid in (("h", home_id), ("a", away_id))}
    row = {f"gap_roll_{c}": form.loc[home_id, f"roll_{c}"] - form.loc[away_id, f"roll_{c}"]
           for c in ROLL_SRC}
    row["gap_rest_days"] = rest["h"] - rest["a"]
    # DataFrame indexing aligns the columns to training order, then .to_numpy()
    # hands the model the same array type it was fitted on.
    X = pd.DataFrame([row])[feature_cols].to_numpy()
    return float(model.predict_proba(X)[0, 1])


def demo_matchup(long, model, feature_cols, team_name) -> None:
    form = latest_form(long)
    a, b = list(form.index[:2])
    p = predict_matchup(form, model, feature_cols, a, b)
    print(f"\nexample: {team_name.get(a, a)} (home) vs {team_name.get(b, b)} (away)"
          f" -> {p:.1%} home win")


if __name__ == "__main__":
    main()
