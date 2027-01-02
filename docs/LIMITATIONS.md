# Limitations of 0.1.0rc2

**Scope**

- Training covers signal graphs. Rate constants and conductances of physical graphs are not fitted.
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

**Intervals of trained parameters**

- They assume that the graph is right and that errors are independent with one constant size. A wrong
  graph can give narrow intervals around meaningless values (lesson 8).
- They cover the connected range around the reported fit. Other local optima are announced, not covered.
- Starts that agree do not prove that the best fit was found.
- With several targets and no `noise`, one relative error level is assumed for all of them. Give `noise`, or
  fit each target alone.
- A strong ridge penalty biases the parameters. Use a small `alpha` when the value of a parameter matters.

**Evidence**

- Passing tests show that a defined operation is computed correctly. They say nothing about batteries
  or biology.
- The bundled data set has a built-in answer that favors the matching tanks. It cannot rank models.
- No study in this repository shows a general predictive advantage of reactor networks
  ([evidence](EVIDENCE.md)).

**Platforms**

- 0.1.0rc2 was tested on Linux x86_64 (Python 3.12 and 3.13). On Windows (Python 3.12) the tests and lessons of
  the previous state passed, lesson 7 included; the training code has not been run there. See
  [validation](VALIDATION.md). macOS was never tried.
