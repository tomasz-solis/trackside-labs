"""Forecast orchestration and serving: warmup, checkpoints, precomputed storage.

The cron, the replay and the web read forecasts through this package. It renders no UI.
Streamlit loads lazily, only in `cache.get_predictor` and `update_flow.auto_update_if_needed`.
"""
