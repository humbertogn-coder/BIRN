# Troubleshooting

| What you see | Cause and remedy |
|---|---|
| `invalid architecture (n problems)` | Each line gives the path, your value, the accepted values and often a suggestion. Fix them all at once: the validator does not stop at the first. |
| `a graph without loops` | Signal feedback is not supported. Two vessels exchanging matter belong in a physical graph. |
| `one source per input port` | Join the sources with `mix` or `concat`. |
| `warning: float32 precision` | Add `jax.config.update("jax_enable_x64", True)` right after `import jax`, before any other JAX call. |
| `status="failed"`, "did not reach t" | The solver used all its steps, usually on a stiff reaction. Try `birn.SolverConfig(method="kvaerno5")`, then raise `max_steps`. Do not use the trajectory. |
| `negative concentration` warning | The error of the solver is visible next to zero. Lower `rtol` and `atol`. BIRN does not clip. |
| `non-finite values: a state overflowed` | Check the size of inputs and weights. |
| `accepts nonnegative input only` | `batch_map` models a concentration. Shift the signal or use `birn.encoding.split_signed`. |
| The first run is slow, the next one fast | JAX compiles each new structure once. Changing numbers in a signal graph reuses the compiled code; changing stages, lags or connections does not. Physical graphs compile on every call, about one or two seconds. |
| `FileExistsError` on export | The folder holds earlier results. Choose another or pass `overwrite=True`. |
| `does not match the hash` | The exported model was edited or damaged. Export it again. |
| Results differ in the last digits between machines | Normal round-off. Compare with a tolerance. |
| `ModuleNotFoundError: birn` | The environment is not active, or the package was installed in another one: `python -c "import birn; print(birn.__file__)"`. |
| `conda env create` fails because the name exists | Use another name after `-n`. |
