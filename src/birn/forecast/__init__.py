"""Forecasting battery ageing on a PyBaMM fleet with hybrid and exotic architectures.

Protocol: ``docs/FORECAST_PROTOCOL.md``. ``truth`` needs PyBaMM and runs in its own
environment; the model modules use JAX/scikit-learn and never import PyBaMM.
"""
