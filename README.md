# NBA Pre-Game Win Prediction

Predicting NBA game outcomes from pre-game information only. The interesting part
of this problem is not the model, it is the leakage: box-score columns describe the
game you are trying to predict, so every feature has to be built from prior games
and the split has to respect time.

**Goal:** Predict the home team's win probability before tip-off, and beat the
home-court baseline (simply always picking the home team).

**Data:** ~26,500 NBA games (Kaggle "NBA games data"), reshaped to one row per team
per game so form can be rolled forward.

**Approach:** Each team's rolling 10-game form (win rate, points for/against, FG%,
3P%, assists, rebounds) plus rest days, reduced to 8 home-minus-away gaps after an
ablation showed absolute team quality adds nothing. Logistic regression benchmarked
against a random forest, with probability calibration fitted on held-out data.

**Technology:** Python, pandas, scikit-learn

**Skills:** feature engineering, leakage-safe validation, chronological
train/test splitting, model selection, probability calibration

## How leakage is prevented

Three decisions carry the result:

1. **`.shift(1)` before `.rolling()`** — a game's features are computed from the
   team's prior games only, never including the game being predicted.
2. **Chronological split** — earlier games train, later games test. A random split
   would let the model learn from future games.
3. **Calibration on held-out data** — the isotonic calibrator is fitted on a slice
   of training data the model never saw. Calibrating on the fitting data overfits
   the calibration map and reports a falsely good Brier score.

The test set is scored exactly once, at the end; model selection happens on a
separate validation slice.

## Results

Held-out chronological test set (5,295 games, scored once):

| Metric | Value |
|---|---|
| Home-court baseline | 0.556 |
| **Accuracy** | **0.609** (+5.3pp over baseline) |
| AUC | 0.648 |
| Brier (calibrated) | 0.232 |

Logistic regression was selected over a random forest on the validation slice
(AUC 0.667 vs 0.640).

### Headline finding: only the gap between teams matters

Each stat is split into two orthogonal quantities: the **gap** (`home - away`,
who is better) and the **level** (`(home + away) / 2`, how good both teams are).
Fitting each set alone separates them cleanly:

| Feature set | Features | AUC | Accuracy |
|---|---|---|---|
| **Gap only (relative)** | 8 | **0.6486** | 0.6096 |
| Level only (absolute) | 8 | 0.5209 | 0.5564 |
| Gap + level | 16 | 0.6498 | 0.6132 |

**Absolute team quality is barely better than a coin flip (AUC 0.521).** Relative
matchup strength carries essentially the whole signal: adding the level on top of
the gap is worth +0.0013 AUC, while adding the gap on top of the level is worth
+0.1290. The model therefore uses gaps only.

This is tested by ablation rather than read off the coefficients, deliberately.
Coefficients cannot settle the question: gap and level are correlated, so the
weight assigned to each is partly an artefact of the regularisation penalty. An
earlier version of this model included home, away *and* their difference together,
which made the design matrix rank-deficient (24 columns, rank 16) and left the
coefficient split determined by the L2 penalty rather than the data.

With only gap features the coefficients are identifiable and can be read directly:

![What predicts a home win](charts/coefficients.png)

Scoring and defensive gaps dominate. Win-rate gap looks small here despite being
the *strongest single predictor* on its own (AUC 0.631 alone) because a team's win
rate is largely a consequence of its point differential, so the points features
absorb the shared signal. Coefficient size measures marginal contribution, not
predictive power.

Probabilities are close to honest, and isotonic calibration fitted on held-out data
keeps them there:

![Calibration](charts/calibration.png)

**Season handling made almost no difference.** Resetting rolling form at season
boundaries (`--by-season`) trades a little AUC for a little accuracy against
carrying form across the off-season, so the default carries it across rather than
discarding the first games of every season.

An accuracy of 0.609 against a 0.556 baseline is a modest but real edge, and about
what pre-game team form alone should be expected to deliver: it has no visibility
into injuries, rest decisions, or lineup changes.

## Reproduce

1. Download `games.csv` and `teams.csv` from the Kaggle NBA games dataset and place
   both in `data/`.
2. `pip install -r requirements.txt`
3. `python nba_win_prediction.py`

Optional: `--by-season` resets rolling form at season boundaries instead of
carrying it across the off-season. Rosters turn over between seasons, so this is a
genuine modelling choice rather than a detail; the flag exists so both can be
measured rather than assumed.

## Limitations

- **No roster or injury data.** A team's form is a proxy for the players actually
  available, which is why a star injury the model cannot see will beat it.
- **Rest days are capped at 10** so the off-season gap is not treated as rest.
- **Form carries across seasons by default**, over rosters that may have changed
  substantially. Use `--by-season` to test the alternative.
