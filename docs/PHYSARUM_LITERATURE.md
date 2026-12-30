# BIRN-Physarum — literature and overlap

**Status: unverified.** On 2026-12-30 this environment had no web search, and arXiv and Crossref
were blocked. Everything below is recalled from memory by the AI assistant, except the items
marked "given by Carlos", which were copied from his specification and not opened. Titles,
years and claims **must be checked at the source** before any use in a manuscript.

## 1. References given by Carlos

| Reference | Status | Relevance |
|---|---|---|
| Tero, Kobayashi, Nakagaki (2007), J. Theor. Biol. | consistent with memory | The adaptation law used here (`dD/dt = f(|Q|) - r D` with a Kirchhoff solve). Optimization/path finding, not learning. |
| Tero et al. (2010), Science, 10.1126/science.1177894 | consistent with memory | Adaptive network design with fluctuating sources (Tokyo rail example). |
| Kramar and Alim (2021), PNAS, 10.1073/pnas.2007815118 | consistent with memory | Memory of a nutrient location in the tube-diameter hierarchy of the living organism. |
| Mycelium chips (2026), Sci. Rep., 10.1038/s41598-026-55550-5 | **not known, not verified** | Physical reservoir; closest to P1. |
| Miconi et al. (2018), arXiv 1804.02464 | consistent with memory | Differentiable plasticity: the `hebbian` control. |

## 2. Optimization algorithms versus internal memory mechanisms

- **Physarum as an optimizer** (solves one problem by relaxing to a steady network):
  Tero et al.; Bonifaci, Mehlhorn, Varma (Physarum computes shortest paths, about 2012);
  Hu and Cai (adaptation and optimization of transport networks, PRL 2013); Katifori,
  Szollosi, Magnasco (damage and fluctuations induce loops, PRL 2010).
- **Adaptive conductances as learning or memory** (closest prior work, to be read first):
  - Stern, Hexner, Rocks, Liu: supervised learning in physical networks / coupled learning
    (PRX 2021), and later self-learning resistor networks built in the laboratory
    (Dillavou et al.). Conductances learn by local rules.
  - Bhattacharyya, Zwicker, Alim: memory formation in adaptive networks (PRL 2022). Directly
    the question of how flow networks retain a stimulus.
  - Memristive networks and memristor reservoirs (Caravelli and others; Du et al. 2017). A
    memristive edge is a flux-dependent conductance with decay.

## 3. Machine-learning mechanisms that overlap

| Topic | Leads (from memory) | Overlap |
|---|---|---|
| Fast weights | Schmidhuber (1992); Ba et al. (2016) | State-dependent weights changed during inference: the same class as this proposal (mathematics §4). |
| Linear attention as fast-weight programmers | Schlag, Irie, Schmidhuber (2021) | The `fwp` control. |
| Associative memories | Kohonen (1972), Anderson (1972), Hopfield (1982) | The weak-adaptation limit of the network is a correlation-matrix memory. |
| Liquid networks | Hasani et al., LTC (2021), CfC (2022) | Input-dependent time constants. |
| Selective state-space models | Gu and Dao, Mamba (2023) | Input-dependent linear dynamics. |
| Graph diffusion | GRAND (Chamberlain et al. 2021) | Diffusion on graphs with attention-computed conductances. |
| Reservoirs with plasticity | intrinsic plasticity and Hebbian reservoirs (Steil, about 2007) | P1. |

## 4. Position

No originality is claimed. The components are known separately, and the mechanism belongs to
the fast-weight class by construction. What could be specific, if the search confirms it, is
the empirical comparison of flux-magnitude reinforcement against matched Hebbian and
fast-weight controls, with state-reset interventions.

Searches to run: "Physarum recurrent neural network", "adaptive flow network associative
memory", "flow network memory formation", "learnable conductance dynamics recurrent",
"memristive network differentiable training", "Laplacian fast weights".
