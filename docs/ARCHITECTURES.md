# Architectures

A graph is a dictionary, or the same content in a JSON file. `lab.from_dict` and `lab.load` validate
it. `lab.examples()` lists the bundled ones. `lab.catalogue()` returns the table below as records.

## Signal units

| Kind | Parameters | Output | Stored numbers (width 1) |
|---|---|---|---|
| `tank` | `rate >= 0` | first-order memory; `rate = 0` is frozen | 1 |
| `cascade` | `stages >= 1`, `tau > 0` (total) | last of `stages` tanks in series | `stages` |
| `delay` | `lag >= 0` samples, `padding` | the input `lag` samples earlier | `lag` |
| `batch_map` | `kappa >= 0` | `u / (1 + kappa u)`, input must be `>= 0` | 0 |
| `mix` | `weights`, one per port | weighted sum, signed weights allowed | 0 |
| `concat` | none | sources side by side | 0 |

```json
{
  "schema_version": 1,
  "mode": "signal",
  "inputs": {"pulse": {"width": 1}},
  "nodes": {
    "fast": {"kind": "tank", "params": {"rate": 1.0}, "initial": [0.0]},
    "lag3": {"kind": "delay", "params": {"lag": 3, "padding": 0.0}},
    "blend": {"kind": "mix", "params": {"weights": [0.5, 0.5]}}
  },
  "edges": [
    {"from": "input.pulse", "to": "fast.in"},
    {"from": "input.pulse", "to": "lag3.in"},
    {"from": "fast.out", "to": "blend.in1"},
    {"from": "lag3.out", "to": "blend.in2"}
  ],
  "outputs": {"answer": ["blend.out"]}
}
```

- One source per input port. An output may feed many ports. To join signals use `mix` or `concat`, whose
  ports are `in1`, `in2`, ... The port number sets the order.
- `initial` is a flat list with one number per stored state (stage by stage for a cascade). It
  defaults to zeros.
- Loops are rejected, and the message prints the cycle.
- A tank that feeds a tank receives the end-of-interval value and holds it. That is not a continuous
  series of tanks; `describe()` warns about it. Use one `cascade`.
- `units.time` may be `dimensionless` (default), `sample`, `s`, `min` or `h`. It is a label.

## Physical vessels

| Kind | Feed |
|---|---|
| `compartment` | optional |
| `batch` | not accepted |
| `cstr` | required |

```json
{
  "schema_version": 1,
  "mode": "physical",
  "units": {"time": "s", "volume": "L", "amount": "mol"},
  "species": ["A", "B"],
  "reactions": [{"id": "conversion", "reactants": {"A": 1}, "products": {"B": 1}}],
  "nodes": {
    "tank": {
      "kind": "cstr", "volume": 2.0, "initial_c": [0.0, 0.0], "k": [0.3],
      "feed": {"flow_rate": 0.4, "concentration": [1.0, 0.0]}
    }
  },
  "edges": [],
  "outputs": {"outlet": ["tank.A", "tank.B"]}
}
```

- `initial_c` and `concentration` follow the order of `species`; `k` follows the order of `reactions`.
- Rates follow mass action. A catalyst appears on both sides.
- A `passive` edge exchanges in both directions, `J = g (c_from − c_to)`, and is entered once. A
  `directed` edge moves solute one way, `J = g c_from`. `conductance` has one value per species, in L/s.
- Edges carry solute only. They do not pump liquid, and volumes stay constant.
- This unit set is the only one accepted. Convert your values first.
- Changing a volume at fixed `initial_c` changes the moles in the vessel. `describe()` shows both.

## Editing

| Edit | How |
|---|---|
| One value | `spec.replace("nodes.slow.params.rate", 1.0)` |
| One entry of a list | `spec.replace("nodes.right.k[0]", 0.2)` |
| A whole unit | `spec.replace("nodes.slow", {...})` |
| Add, remove or reconnect | change `spec.to_dict()`, then `lab.from_dict(...)` |

Every edit returns a new validated spec. Two specs are equal when they describe the same graph; the
order of dictionary keys does not matter and the order of lists does.

`spec.describe()` prints equations, sizes and warnings. `spec.to_mermaid()` returns the drawing as text.

## Routing physical streams

Mixers, splitters and separators for volumetric flows exist as functions, `birn.plant.mix_streams`,
`split_stream` and `separate_species`. They are not graph nodes in this release.

## Trainable entries

`trainable` lists the parameters that `lab.fit(..., training=lab.Training())` may change. Without `training`
they keep their values.

```json
[
  {"path": "nodes.slow.params.rate", "transform": "softplus"},
  {"path": "nodes.line.params.tau", "transform": "bounded", "bounds": [0.5, 20.0], "init": 4.0}
]
```

| Parameter | Transforms | Interval |
|---|---|---|
| `tank` `rate`, `cascade` `tau`, `batch_map` `kappa` | `softplus` (positive) or `bounded` | yes |
| `mix` `weights` | `identity` | yes, one per weight |
| `mix` `weights` | `softmax` (positive, add up to 1) | no |
| physical `k[i]`, `conductance[i]` | accepted in the file | not fitted in this release |

`init` is the first starting point and defaults to the current value. Numbers of stages, lags, connections
and initial states are never trained: compare several graphs instead. Two tanks in parallel are
interchangeable, so sort their rates before reading them.
