"""Electrochemical reactor models for measured lithium cells (experiment electrochem-v1).

``data``     tables, audits, padded batches and rolling capacity windows
``states``   charge balance, reactor states, polarisation losses
``voltage``  feature models with a closed-form linear head, MLP and GRU controls
``capacity`` cycle-domain reactor bank and controls for the +25 cycle forecast

Mathematics: docs/ELECTROCHEM_MODELS.md. Protocol: docs/ELECTROCHEM_PROTOCOL.md.
"""
