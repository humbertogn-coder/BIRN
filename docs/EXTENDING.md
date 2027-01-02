# Adding a signal unit

Use an existing, tested operation if there is one. A unit needs a question it helps to answer. New
physical chemistry usually needs no new unit: write the reactions.

1. **Write the operator** in `src/birn/lab/kinds.py`:

   ```python
   def _leaky_sum(params, initial, inputs, dt):
       (u,) = inputs                     # shape (T, width)
       ...
       return output, states             # shapes (T, width) and (T, state_size)
   ```

   Row `j` may use input rows `0..j` only. `dt` is a scalar or an array of `T` lengths: support both, or
   state the limit. Use JAX functions so that gradients work.

2. **Register it** in `SIGNAL_KINDS`: equation, parameters with their limits (`Param`), ports, state size,
   domain, solver and the test file. `Param(trainable=...)` lists the transforms that training may use. Parameters of type `int` are structural and cause a new
   compilation. Start with `status="experimental"`.

3. **Test it** in `tests/library/`, with the constants of `tests/tolerances.py`:
   - an analytical or independently coded reference;
   - limiting cases (zero rate, one stage, zero delay);
   - causality: changing later inputs leaves earlier outputs identical;
   - gradients against central differences of the same map;
   - invalid parameters, and the message they produce.

4. **Show it** in a lesson or in [Architectures](ARCHITECTURES.md), with a control that could do the same
   job and a sentence on what it does not prove.

A unit is `core` when all of this passes. If it claims a material balance it is not a signal unit.

Changing the JSON format requires a new `SCHEMA_VERSION` and a way to read the previous one. Changing
a tolerance requires a numerical reason in `docs/DECISIONS.md`.
