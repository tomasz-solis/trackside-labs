"""The penalty editor is operator-only on a public dashboard."""

from typing import Any

from src.dashboard.grid_penalty_admin import render_grid_penalty_editor


class _St:
    """Streamlit stub exposing only what the gate reads."""

    def __init__(self, params: dict[str, Any] | None = None):
        self.query_params = params or {}
        self.rendered = False

    def expander(self, *_args, **_kwargs):
        self.rendered = True
        raise AssertionError("the editor must not render without a sign-in")


def test_an_ordinary_visitor_renders_nothing():
    st_module = _St({"admin": "guess"})

    render_grid_penalty_editor(
        race_name="Italian Grand Prix",
        year=2026,
        st_module=st_module,
        env={"TL_ADMIN_EMAILS": "owner@example.com"},
    )

    assert st_module.rendered is False
