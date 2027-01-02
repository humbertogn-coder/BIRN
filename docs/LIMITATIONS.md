# Limitations of 0.1.0rc1

**Scope**

- Graph parameters are not trained. `trainable` entries are validated and displayed only.
- Learning works on signal graphs. Physical graphs can be simulated, exported and compared by hand.
- Signal loops are rejected. Physical exchange may form cycles.
- Feeds are constant, volumes are fixed and vessels are isothermal. Rates follow mass action.
- One physical unit set: s, L, mol.
- No plug-flow equation, axial dispersion, electrochemistry or Physarum unit in `birn.lab`. Research
  modules contain some of these, without the guarantees of the library.

**Numbers**

- JAX uses float32 unless you enable float64. BIRN warns and does not change the setting.
- Signal updates are exact for inputs held constant over each interval. For a signal that varies
  inside the interval they are an approximation that improves with a smaller `dt`.
- Delays count samples, also when the intervals have unequal lengths.
- Explicit solvers are slow on stiff reactions. Choose `method="kvaerno5"` and check the result.
- The stored-state count adds the buffers of separate delay units even if they overlap.

**Evidence**

- Passing tests show that a defined operation is computed correctly. They say nothing about batteries
  or biology.
- The bundled data set has a built-in answer that favors the matching tanks. It cannot rank models.
- No study in this repository shows a general predictive advantage of reactor networks
  ([evidence](EVIDENCE.md)).

**Platforms**

- Tested on Linux x86_64 (Python 3.12 and 3.13) and on Windows (Python 3.12). On Windows the library tests
  and the lessons were run from a checkout; the full research suite and the built wheel were not. See
  [validation](VALIDATION.md). macOS was never tried.
