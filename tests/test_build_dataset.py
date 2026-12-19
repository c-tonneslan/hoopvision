"""Unit tests for shot feature engineering on a tiny inline fixture.

These run in CI without downloading any play-by-play data.
"""

import numpy as np
import pandas as pd
import pytest

import build_dataset
from build_dataset import shot_type_from_text

HOOP_X = 41.75


def _shot(x, y, made, type_text="Jump Shot", score_value=None, team_id=1, **kw):
    row = dict(
        season=2024, game_id=1, qtr=1, period_number=1,
        type_text=type_text, shooting_play=True, scoring_play=made,
        score_value=(score_value if score_value is not None else (2 if made else 0)),
        coordinate_x=x, coordinate_y=y,
        home_score=50, away_score=45, team_id=team_id, home_team_id=1,
        start_game_seconds_remaining=600.0,
    )
    row.update(kw)
    return row


@pytest.fixture
def shots(tmp_path):
    rows = [
        _shot(HOOP_X - 1.0, 0.0, True, "Driving Dunk Shot"),          # 0: dunk at the rim
        _shot(HOOP_X - 23.0, 0.0, False, score_value=0),             # 1: 23 ft straight on -> 2
        _shot(HOOP_X - 25.0, 0.0, False, score_value=0),             # 2: 25 ft straight on -> 3
        _shot(HOOP_X - 3.0, 22.5, False, score_value=0),             # 3: corner, ~22.7 ft -> 3
        _shot(-(HOOP_X - 25.0), 0.0, True, score_value=3, team_id=2),  # 4: other half, mirrored
        _shot(HOOP_X - 1.0, 0.0, True, "Free Throw - 1 of 2"),       # free throw -> dropped
        _shot(None, None, False),                                    # no coords -> dropped
        _shot(HOOP_X - 1.0, 0.0, False, shooting_play=False),        # not a shot -> dropped
        _shot(HOOP_X - 40.0, 0.0, False),                            # 40 ft heave -> dropped
    ]
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame(rows).to_parquet(d / "pbp_2024.parquet", index=False)
    out = tmp_path / "shots.parquet"
    build_dataset.build(str(d), str(out))
    return pd.read_parquet(out)


def test_filters_to_half_court_field_goals(shots):
    assert len(shots) == 5
    assert not shots["type_text"].str.contains("Free Throw").any()
    assert shots["distance"].between(0.5, 35).all()


def test_geometry_mirrors_both_halves(shots):
    assert shots.loc[0, "distance"] == pytest.approx(1.0)
    assert shots.loc[2, "distance"] == pytest.approx(25.0)
    # a shot at the other hoop lands in the same spot after mirroring
    assert shots.loc[4, "distance"] == pytest.approx(shots.loc[2, "distance"])
    assert shots.loc[4, "angle"] == pytest.approx(shots.loc[2, "angle"])


def test_is_three_comes_from_geometry_not_score_value(shots):
    # Missed threes have score_value == 0; the flag must still be 1,
    # otherwise the feature leaks the outcome.
    assert shots["is_three"].tolist() == [0, 0, 1, 1, 1]
    missed_threes = shots[(shots["is_three"] == 1) & (shots["made"] == 0)]
    assert len(missed_threes) == 2
    assert (missed_threes["score_value"] == 0).all()


def test_margin_is_from_shooting_team_pov(shots):
    assert shots.loc[0, "margin"] == 5   # home team shooting, up 5
    assert shots.loc[4, "margin"] == -5  # away team shooting, down 5


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Driving Dunk Shot", "dunk"),
        ("Alley Oop Layup Shot", "layup"),
        ("Alley Oop Shot", "dunk"),
        ("Driving Finger Roll Layup", "layup"),
        ("Tip Shot", "tip"),
        ("Turnaround Hook Shot", "hook"),
        ("Pullup Jump Shot", "jumper"),
        (None, "other"),
        (np.nan, "other"),
    ],
)
def test_shot_type_buckets(text, expected):
    assert shot_type_from_text(text) == expected


def test_featurize_one_hot_matches_predict_order():
    train = pytest.importorskip("train")
    df = pd.DataFrame({"shot_type": ["dunk", "jumper", "other"]})
    out = train.featurize(df)
    cols = [f"is_{st}" for st in train.SHOT_TYPES]
    assert out[cols].sum(axis=1).tolist() == [1, 1, 0]
    assert out.loc[0, "is_dunk"] == 1 and out.loc[1, "is_jumper"] == 1
