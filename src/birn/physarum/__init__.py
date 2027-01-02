"""BIRN-Physarum: transport networks whose conductances adapt to the flux they carry.

``transport``  potentials and node balances for given conductances
``adaptation`` flux-driven conductance laws and their frozen-flux exact update
``network``    trainable sequence models (P0 fixed, P1 reservoir, P2 differentiable) and controls
``tasks``      in-context association and switching-regression generators
``training``   one shared training loop

Mathematics: docs/PHYSARUM_MATHEMATICS.md. Protocol: docs/PHYSARUM_PROTOCOL.md.
"""
