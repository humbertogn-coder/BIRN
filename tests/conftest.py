"""Test configuration: all verification tests run in float64 on CPU."""

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
