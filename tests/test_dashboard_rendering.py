"""Tests for dashboard rendering helpers."""

import pandas as pd

from src.dashboard import rendering, rendering_html, rendering_qualifying, rendering_race


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _stub_streamlit(patcher):
    calls: list[tuple[str, str]] = []

    patcher.setattr(
        rendering_html.st, "subheader", lambda msg: calls.append(("subheader", str(msg)))
    )
    patcher.setattr(rendering_html.st, "caption", lambda msg: calls.append(("caption", str(msg))))
    patcher.setattr(rendering_html.st, "info", lambda msg: calls.append(("info", str(msg))))
    patcher.setattr(rendering_html.st, "warning", lambda msg: calls.append(("warning", str(msg))))
    patcher.setattr(rendering_html.st, "success", lambda msg: calls.append(("success", str(msg))))
    patcher.setattr(rendering_html.st, "header", lambda msg: calls.append(("header", str(msg))))
    patcher.setattr(
        rendering_html.st, "markdown", lambda msg, **_kwargs: calls.append(("markdown", str(msg)))
    )
    patcher.setattr(
        rendering_html.st,
        "metric",
        lambda *args, **kwargs: calls.append(
            ("metric", str(kwargs.get("label", args[0] if args else "")))
        ),
    )
    patcher.setattr(rendering_html.st, "progress", lambda *_args, **_kwargs: None)
    patcher.setattr(rendering_html.st, "write", lambda msg: calls.append(("write", str(msg))))
    patcher.setattr(rendering_html.st, "dataframe", lambda *_args, **_kwargs: None)
    patcher.setattr(rendering_html.st, "container", lambda **_kwargs: _Ctx())
    patcher.setattr(
        rendering_html.st,
        "plotly_chart",
        lambda _fig, **_kwargs: calls.append(("plotly_chart", "rendered")),
    )
    patcher.setattr(rendering_html.st, "columns", lambda n, **_kwargs: [_Ctx() for _ in range(n)])

    def _expander(label, *_, **__):
        calls.append(("expander", str(label)))
        return _Ctx()

    patcher.setattr(rendering_html.st, "expander", _expander)

    return calls


def test_render_compound_strategies_shows_top_entries(patcher):
    calls = _stub_streamlit(patcher)

    rendering_race._render_compound_strategies(
        {
            "SOFT->MEDIUM": 0.42,
            "MEDIUM->HARD": 0.35,
            "SOFT->HARD": 0.15,
            "HARD->MEDIUM": 0.08,
        }
    )

    assert ("subheader", "Tire Compound Strategies") in calls
    metric_labels = [value for kind, value in calls if kind == "metric"]
    assert metric_labels[:3] == ["SOFT->MEDIUM", "MEDIUM->HARD", "SOFT->HARD"]


def test_render_pit_lap_distribution_builds_summary(patcher):
    calls = _stub_streamlit(patcher)

    rendering_race._render_pit_lap_distribution({"lap_10-15": 10, "lap_20-25": 30, "lap_15-20": 20})

    assert ("subheader", "Pit Stop Windows") in calls
    info_messages = [value for kind, value in calls if kind == "info"]
    assert any("Most likely pit window" in msg for msg in info_messages)


def test_render_track_temperature_context_shows_blend_details(patcher):
    calls = _stub_streamlit(patcher)

    rendering_race._render_track_temperature_context(
        {
            "track_temperature_context": {
                "track_temperature_c": 31.4,
                "source": "session_weather_blend",
                "session_name": "Q",
                "session_temperature_source": "track_temp",
                "session_weight": 0.70,
                "forecast_weight": 0.30,
            }
        }
    )

    info_messages = [value for kind, value in calls if kind == "info"]
    assert any(
        "Track temperature input: 31.4C (70% Q weather + 30% race-weather baseline)" == message
        for message in info_messages
    )


def test_render_weather_feature_context_shows_practice_source(patcher):
    calls = _stub_streamlit(patcher)

    rendering_race._render_weather_feature_context(
        {
            "weather_feature_context": {
                "available": True,
                "source_session": "FP3",
                "selected_weather": "dry",
                "practice_weather_bucket": "dry",
                "chaos_multiplier": 1.04,
            }
        }
    )

    info_messages = [value for kind, value in calls if kind == "info"]
    assert any(
        "Weather feature input: FP3 practice weather (dry). Scenario selected: dry. Uncertainty adjustment active (chaos x1.04)."
        == message
        for message in info_messages
    )


def test_render_race_result_hides_dnf_surfaces_while_disabled(patcher):
    """DNF risk is not shown at all while SHOW_DNF_RISK is off, warning included."""
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "confidence": 65.2,
                "podium_probability": 70.1,
                "dnf_probability": 0.05,
            },
            {
                "position": 2,
                "driver": "NOR",
                "team": "McLaren",
                "confidence": 61.4,
                "podium_probability": 58.2,
                "dnf_probability": 0.30,
            },
            {
                "position": 3,
                "driver": "LEC",
                "team": "Ferrari",
                "confidence": 59.8,
                "podium_probability": 54.4,
                "dnf_probability": 0.15,
            },
        ]
    )

    assert rendering_race.SHOW_DNF_RISK is False
    rendering_race._render_race_result(df)

    rendered = [str(value) for _, value in calls]
    assert not any("DNF" in text for text in rendered)


def test_highlight_cards_drop_dnf_watch_while_disabled():
    from src.dashboard import rendering_html

    df = pd.DataFrame(
        [
            {"position": 1, "driver": "VER", "team": "Red Bull Racing", "dnf_probability": 0.05},
            {"position": 2, "driver": "NOR", "team": "McLaren", "dnf_probability": 0.30},
        ]
    )
    cards = rendering_html._build_prediction_highlight_cards(df, {}, is_race=True)

    assert rendering_html.SHOW_DNF_RISK is False
    assert not any("DNF" in card["label"] for card in cards)


def test_elevated_dnf_ignores_calibrated_band():
    """The shipped calibration reports 15.0-23.8%; none of that is elevated vs the field."""
    df = pd.DataFrame(
        {"driver": ["VER", "NOR", "LEC", "HAM"], "dnf_probability": [0.150, 0.180, 0.210, 0.238]}
    )
    assert rendering_race._elevated_dnf_drivers(df) == []


def test_elevated_dnf_flags_driver_well_above_field():
    df = pd.DataFrame(
        {"driver": ["VER", "NOR", "LEC", "HAM"], "dnf_probability": [0.05, 0.05, 0.05, 0.30]}
    )
    assert rendering_race._elevated_dnf_drivers(df) == ["HAM"]


def test_dnf_risk_styles_rank_within_race():
    styles = rendering_race._dnf_risk_styles(pd.Series([15.0, 18.0, 21.0, None]))
    assert styles[0] == rendering_race._DNF_STYLE_LOW
    assert styles[1] == rendering_race._DNF_STYLE_MID
    assert styles[2] == rendering_race._DNF_STYLE_HIGH
    assert styles[3] == ""


def test_dnf_risk_styles_uniform_field_stays_neutral():
    styles = rendering_race._dnf_risk_styles(pd.Series([20.0] * 5))
    assert styles == [rendering_race._DNF_STYLE_MID] * 5


def test_render_race_result_handles_saved_checkpoint_payload_without_optional_columns(patcher):
    """Saved checkpoint race rows should render even without live-only simulation fields."""
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "confidence": 63.4,
                "dnf_risk": 0.04,
            },
            {
                "position": 2,
                "driver": "NOR",
                "team": "McLaren",
                "confidence": 60.2,
                "dnf_risk": 0.07,
            },
            {
                "position": 3,
                "driver": "LEC",
                "team": "Ferrari",
                "confidence": 58.0,
                "dnf_risk": 0.10,
            },
        ]
    )

    rendering_race._render_race_result(df)

    captions = [value for kind, value in calls if kind == "caption"]
    markdown_blocks = [value for kind, value in calls if kind == "markdown" and "<table" in value]
    assert any("Rows are sorted by projected finishing order" in text for text in captions)
    assert markdown_blocks


def test_render_race_result_explains_sorting_and_interval(patcher):
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "position_blend_score": 1.82,
                "confidence": 58.0,
                "podium_probability": 64.2,
                "dnf_probability": 0.04,
                "p5": 1,
                "p95": 4,
            }
        ]
    )

    rendering_race._render_race_result(df)

    captions = [value for kind, value in calls if kind == "caption"]
    table_html_blocks = [value for kind, value in calls if kind == "markdown" and "<table" in value]
    assert any("sorted by each driver's middle simulated place" in text for text in captions)
    assert any("90% Pos Range" in text for text in captions)
    assert table_html_blocks
    assert all(">Status<" not in html for html in table_html_blocks)


def test_render_race_result_shows_likely_range_when_present(patcher):
    """`Likely range` uses likely_lo/likely_hi when the columns exist."""
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "position_blend_score": 1.2,
                "confidence": 58.0,
                "dnf_probability": 0.04,
                "p5": 1,
                "p95": 4,
                "likely_lo": 1,
                "likely_hi": 2,
            }
        ]
    )

    rendering_race._render_race_result(df)

    captions = [value for kind, value in calls if kind == "caption"]
    table_html_blocks = [value for kind, value in calls if kind == "markdown" and "<table" in value]
    assert any("Likely range" in text for text in captions)
    assert any("built to hold half" in text and "replay it held" in text for text in captions)
    assert any("P1 - P2" in html for html in table_html_blocks)
    assert not any("90% Pos Range" in text for text in captions)


def test_render_race_result_falls_back_to_90pct_range_without_likely_columns(patcher):
    """Cached checkpoints saved before likely_lo/likely_hi existed keep the old label."""
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "position_blend_score": 1.82,
                "confidence": 58.0,
                "dnf_probability": 0.04,
                "p5": 1,
                "p95": 4,
            }
        ]
    )

    rendering_race._render_race_result(df)

    captions = [value for kind, value in calls if kind == "caption"]
    table_html_blocks = [value for kind, value in calls if kind == "markdown" and "<table" in value]
    assert any("90% Pos Range" in text for text in captions)
    assert any("P1 - P4" in html for html in table_html_blocks)


def test_render_race_result_warns_on_low_confidence_signals(patcher):
    calls = _stub_streamlit(patcher)

    df = pd.DataFrame(
        [
            {
                "position": 1,
                "driver": "VER",
                "team": "Red Bull Racing",
                "position_blend_score": 2.10,
                "confidence": 49.0,
                "podium_probability": 41.0,
                "dnf_probability": 0.08,
                "p5": 1,
                "p95": 11,
            },
            {
                "position": 2,
                "driver": "NOR",
                "team": "McLaren",
                "position_blend_score": 2.44,
                "confidence": 50.0,
                "podium_probability": 40.0,
                "dnf_probability": 0.09,
                "p5": 1,
                "p95": 10,
            },
        ]
    )
    df.attrs["input_confidence"] = 0.42

    rendering_race._render_race_result(df)

    details = [value for kind, value in calls if kind == "markdown"]
    assert any("Tightly-packed field" in text for text in details)
    assert any("(+1 more)" in text for text in details)
    assert any("mean order confidence" in text for text in details)
    assert any("Low input-data confidence" in text for text in details)


def test_render_qualifying_result_splits_grid_columns(patcher):
    calls = _stub_streamlit(patcher)
    df = pd.DataFrame(
        [{"position": idx, "driver": f"D{idx:02d}", "team": "Team"} for idx in range(1, 23)]
    )

    rendering_qualifying._render_qualifying_result(df)

    markdown_blocks = [value for kind, value in calls if kind == "markdown"]
    assert any("Q1 Eliminated (Final Grid P17-P22)" in block for block in markdown_blocks)
    assert any("Q2 Eliminated (Final Grid P11-P16)" in block for block in markdown_blocks)
    assert any("Q3 Shootout (Final Grid P1-P10)" in block for block in markdown_blocks)


def test_render_position_change_chart_shows_plot_for_starting_grid(patcher):
    calls = _stub_streamlit(patcher)
    finish_df = pd.DataFrame(
        [
            {"position": 1, "driver": "NOR", "team": "McLaren"},
            {"position": 2, "driver": "VER", "team": "Red Bull Racing"},
            {"position": 3, "driver": "LEC", "team": "Ferrari"},
        ]
    )

    rendering_race._render_position_change_chart(
        finish_df,
        result={
            "starting_grid": [
                {"position": 3, "driver": "NOR", "team": "McLaren"},
                {"position": 1, "driver": "VER", "team": "Red Bull Racing"},
                {"position": 2, "driver": "LEC", "team": "Ferrari"},
            ],
            "starting_session_name": "Q",
        },
        prediction_name="Race Prediction",
    )

    assert calls.count(("plotly_chart", "rendered")) == 1
    captions = [value for kind, value in calls if kind == "caption"]
    assert any("Movement ladder shows projected position changes only" in text for text in captions)
    assert any("Biggest projected gainers: NOR +2" in text for text in captions)
    markdown_blocks = [value for kind, value in calls if kind == "markdown"]
    assert any("Biggest Movers" in block for block in markdown_blocks)
    assert any("Biggest gainer" in block and "NOR +2" in block for block in markdown_blocks)


def test_render_position_change_chart_keys_are_unique_per_section(patcher):
    """Sprint weekends render this chart twice (sprint race + main race) in one script
    run; a shared hardcoded key trips StreamlitDuplicateElementKey."""
    container_keys: list[str] = []
    chart_keys: list[str] = []
    _stub_streamlit(patcher)
    patcher.setattr(
        rendering_html.st,
        "container",
        lambda **kwargs: (container_keys.append(kwargs.get("key")), _Ctx())[1],
    )
    patcher.setattr(
        rendering_html.st,
        "plotly_chart",
        lambda _fig, **kwargs: chart_keys.append(kwargs.get("key")),
    )

    starting_grid = [
        {"position": 3, "driver": "NOR", "team": "McLaren"},
        {"position": 1, "driver": "VER", "team": "Red Bull Racing"},
        {"position": 2, "driver": "LEC", "team": "Ferrari"},
    ]
    finish_df = pd.DataFrame(
        [
            {"position": 1, "driver": "NOR", "team": "McLaren"},
            {"position": 2, "driver": "VER", "team": "Red Bull Racing"},
            {"position": 3, "driver": "LEC", "team": "Ferrari"},
        ]
    )

    for prediction_name in ("Sprint Race Prediction", "Main Race Prediction"):
        rendering_race._render_position_change_chart(
            finish_df,
            result={"starting_grid": starting_grid, "starting_session_name": "Q"},
            prediction_name=prediction_name,
        )

    assert len(set(container_keys)) == 2
    assert len(set(chart_keys)) == 2


def test_render_prediction_hero_deck_uses_fixed_meta_grid(patcher):
    calls = _stub_streamlit(patcher)

    rendering_html.render_prediction_hero_deck(
        title="Race Weekend Prediction",
        summary="Practice-aware forecasts.",
        eyebrow="Weekend forecast",
        cards=[
            {"label": "Model", "value": "v1.3", "meta": "Current dashboard release."},
            {"label": "Updated", "value": "2026-03-04", "meta": "Latest refresh stamp."},
            {"label": "Logging", "value": "ON", "meta": "Saved after completed sessions."},
            {"label": "Refresh", "value": "Automatic", "meta": "Checks rerun each prediction."},
        ],
    )

    markdown_blocks = [value for kind, value in calls if kind == "markdown"]
    assert any("ts-hero-deck" in block for block in markdown_blocks)
    assert any("ts-stat-grid--hero" in block for block in markdown_blocks)


def test_display_prediction_result_routes_race_sections(patcher):
    calls = _stub_streamlit(patcher)
    routed: list[str] = []

    patcher.setattr(
        rendering_race,
        "_render_compound_strategies",
        lambda _strategies: routed.append("compound"),
    )
    patcher.setattr(
        rendering_race,
        "_render_pit_lap_distribution",
        lambda _distribution: routed.append("pit"),
    )
    patcher.setattr(rendering_race, "_render_race_result", lambda _df: routed.append("race"))

    rendering.display_prediction_result(
        result={
            "grid_source": "ACTUAL",
            "finish_order": [
                {
                    "position": 1,
                    "driver": "VER",
                    "team": "Red Bull Racing",
                    "confidence": 62.0,
                    "podium_probability": 68.0,
                    "dnf_probability": 0.07,
                }
            ],
            "compound_strategies": {"SOFT->MEDIUM": 1.0},
            "pit_lap_distribution": {"lap_15-20": 20},
            "characteristics_profile_used": "long_run",
            "teams_with_characteristics_profile": 11,
            "track_temperature_context": {
                "track_temperature_c": 31.4,
                "source": "session_weather_blend",
                "session_name": "Q",
                "session_temperature_source": "track_temp",
                "session_weight": 0.70,
                "forecast_weight": 0.30,
            },
            "weather_feature_context": {
                "available": True,
                "source_session": "FP3",
                "selected_weather": "dry",
                "practice_weather_bucket": "dry",
                "wind_speed_kph": 18.0,
                "chaos_multiplier": 1.04,
            },
            "starting_grid": [
                {"position": 3, "driver": "VER", "team": "Red Bull Racing"},
            ],
            "starting_session_name": "Q",
        },
        prediction_name="Race Prediction",
        is_race=True,
    )

    assert routed == ["compound", "pit", "race"]
    markdown_messages = [value for kind, value in calls if kind == "markdown"]
    assert any("Grid source" in text and "Actual" in text for text in markdown_messages)
    assert ("plotly_chart", "rendered") in calls


def test_display_prediction_result_routes_qualifying_sections(patcher):
    calls = _stub_streamlit(patcher)
    routed: list[str] = []

    patcher.setattr(
        rendering_qualifying, "_render_qualifying_result", lambda _df: routed.append("quali")
    )

    rendering.display_prediction_result(
        result={
            "grid_source": "PREDICTED",
            "data_source": "Short-stint blend (FP3 + FP2 + FP1)",
            "blend_used": True,
            "grid": [{"position": 1, "driver": "VER", "team": "Red Bull Racing"}],
        },
        prediction_name="Qualifying Prediction",
        is_race=False,
    )

    assert routed == ["quali"]
    details = [value for kind, value in calls if kind == "markdown"]
    assert any("Grid source" in text and "Predicted" in text for text in details)
    assert any(
        "Data source: Short-stint blend (FP3 + FP2 + FP1) (70% practice data + 30% model)." in text
        for text in details
    )


def test_display_prediction_result_explains_low_qualifying_order_confidence(patcher):
    """Qualifying warnings should not imply order confidence rises with race count alone."""
    calls = _stub_streamlit(patcher)
    patcher.setattr(rendering_qualifying, "_render_qualifying_result", lambda _df: None)

    rendering.display_prediction_result(
        result={
            "grid_source": "PREDICTED",
            "data_source": "PRE checkpoint profile blend",
            "blend_used": True,
            "grid": [
                {
                    "position": 1,
                    "driver": "LEC",
                    "team": "Ferrari",
                    "confidence": 48.0,
                }
            ],
        },
        prediction_name="Qualifying Prediction",
        is_race=False,
    )

    details = [value for kind, value in calls if kind == "markdown"]
    assert any("Tightly-packed grid" in text for text in details)
    assert any("not just how many weekends" in text for text in details)


def test_display_prediction_result_routes_actual_qualifying_classification(patcher):
    calls = _stub_streamlit(patcher)
    routed: list[str] = []

    patcher.setattr(
        rendering_qualifying,
        "_render_actual_classification",
        lambda _df, caption: routed.append(str(caption)),
    )

    rendering.display_prediction_result(
        result={
            "result_mode": "ACTUAL",
            "classification_note": "Showing ACTUAL qualifying classification from the completed session.",
            "classification_caption": "No grid penalties are applied here.",
            "grid": [{"position": 1, "driver": "RUS", "team": "Mercedes"}],
        },
        prediction_name="Qualifying Result",
        is_race=False,
    )

    assert routed == ["No grid penalties are applied here."]
    markdown_messages = [value for kind, value in calls if kind == "markdown"]
    assert any(
        "Showing ACTUAL qualifying classification from the completed session." in text
        for text in markdown_messages
    )


def test_display_prediction_result_renders_teammate_head_to_head_probabilities(patcher):
    calls = _stub_streamlit(patcher)
    routed: list[str] = []

    patcher.setattr(
        rendering_qualifying, "_render_qualifying_result", lambda _df: routed.append("quali")
    )

    rendering.display_prediction_result(
        result={
            "grid_source": "PREDICTED",
            "data_source": "Testing short-run profile blend (no weekend practice data)",
            "blend_used": False,
            "grid": [{"position": 1, "driver": "VER", "team": "Red Bull Racing"}],
            "teammate_head_to_head": [
                {
                    "team": "Red Bull Racing",
                    "driver_a": "VER",
                    "driver_b": "HAD",
                    "p_driver_a_ahead": 0.803,
                    "n_samples": 3000,
                }
            ],
        },
        prediction_name="Qualifying Prediction",
        is_race=False,
    )

    assert routed == ["quali"]
    expander_labels = [value for kind, value in calls if kind == "expander"]
    assert any("Teammate Matchups" in text for text in expander_labels)
    markdown_blocks = [value for kind, value in calls if kind == "markdown"]
    assert any("Sorted by the biggest teammate edge" in text for text in markdown_blocks)
    assert any("VER over HAD" in text for text in markdown_blocks)
    assert any("80.3%" in text for text in markdown_blocks)
    assert any("+30.3 pp toward VER" in text for text in markdown_blocks)
    assert any("50/50" in text and "HAD" in text for text in markdown_blocks)


def _field(first_rows: list[dict]) -> list[dict]:
    """Pad rows to a full 22-car field so the band is not clipped by field size."""
    taken = {row["position"] for row in first_rows}
    filler = [
        {"position": pos, "driver": f"D{pos:02d}", "team": "Team"}
        for pos in range(1, 23)
        if pos not in taken
    ]
    return sorted(first_rows + filler, key=lambda row: row["position"])


def _capture_df(patcher, module, name):
    captured: list[pd.DataFrame] = []
    patcher.setattr(module, name, lambda df: captured.append(df))
    return captured


def test_display_prediction_result_adds_likely_range_to_old_race_payload(patcher):
    """A payload saved before the band existed still gets it, around the shown place."""
    _stub_streamlit(patcher)
    captured = _capture_df(patcher, rendering_race, "_render_race_result")
    patcher.setattr(rendering_race, "_render_position_change_chart", lambda *_a, **_k: None)

    rendering.display_prediction_result(
        result={
            "finish_order": _field(
                [
                    {
                        "position": 1,
                        "driver": "RUS",
                        "team": "Mercedes",
                        "position_blend_score": 3.9,
                    },
                    {
                        "position": 8,
                        "driver": "PIA",
                        "team": "McLaren",
                        "position_blend_score": 7.1,
                    },
                ]
            ),
            "starting_session_name": "Q",
        },
        prediction_name="Race Prediction",
        is_race=True,
    )

    df = captured[0].set_index("driver")
    # Shipped race table: 1-5 is q25 -1 / q75 +2, 6-10 is -3 / +1.
    assert (df.loc["RUS", "likely_lo"], df.loc["RUS", "likely_hi"]) == (1, 3)
    assert (df.loc["PIA", "likely_lo"], df.loc["PIA", "likely_hi"]) == (5, 9)


def test_display_prediction_result_uses_sprint_table_for_sprint_race(patcher):
    _stub_streamlit(patcher)
    captured = _capture_df(patcher, rendering_race, "_render_race_result")
    patcher.setattr(rendering_race, "_render_position_change_chart", lambda *_a, **_k: None)

    rendering.display_prediction_result(
        result={
            "finish_order": _field([{"position": 8, "driver": "PIA", "team": "McLaren"}]),
            "starting_session_name": "SQ",
        },
        prediction_name="Sprint Race Prediction",
        is_race=True,
    )

    # Shipped sprint table 6-10 is q25 -2 / q75 +1.
    df = captured[0].set_index("driver")
    assert (df.loc["PIA", "likely_lo"], df.loc["PIA", "likely_hi"]) == (6, 9)


def test_qualifying_table_shows_likely_range_not_90pct(patcher):
    calls = _stub_streamlit(patcher)

    rendering.display_prediction_result(
        result={
            "grid": _field(
                [{"position": 1, "driver": "RUS", "team": "Mercedes", "p5": 1, "p95": 6}]
            ),
        },
        prediction_name="Qualifying Prediction",
        is_race=False,
    )

    text = " ".join(value for _kind, value in calls)
    assert "Likely range" in text
    assert "P1-P4" in text  # shipped qualifying table 1-5 is q25 -0.25 / q75 +3
    assert "90%" not in text


def test_render_race_result_shows_win_probability(patcher):
    calls = _stub_streamlit(patcher)
    df = pd.DataFrame(
        [
            {"position": 1, "driver": "RUS", "team": "Mercedes", "win_probability": 24.0},
            {"position": 2, "driver": "VER", "team": "Red Bull Racing", "win_probability": 31.4},
        ]
    )

    rendering_race._render_race_result(df)

    html = " ".join(value for kind, value in calls if kind == "markdown" and "<table" in value)
    assert "Win %" in html
    assert ">31<" in html  # whole percent: 300 draws cannot support a decimal
    assert "31.4" not in html


def test_race_table_escapes_names_from_feeds_and_the_admin_editor() -> None:
    """Styler.to_html does not escape by default; a name must never render as markup."""
    import pandas as pd

    from src.dashboard.rendering_race import _style_race_table

    table = pd.DataFrame(
        {
            "Pos": [1, 2],
            "Driver": ["<img src=x onerror=alert(1)>", "NOR"],
            "Team": ["A & B", "McLaren"],
            "Expected Pos": [1.234, 2.0],
        }
    )

    html = _style_race_table(table).to_html()

    assert "<img src=x" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "A &amp; B" in html
    assert "1.23" in html
