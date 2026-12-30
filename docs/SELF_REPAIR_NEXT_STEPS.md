# self-repair-v1 — next steps and reproduction

## Recommendation

Do not continue autonomous repair of the generic Physarum network. Local rules cannot add
information, and the access problem they could fix is solved better by node dropout, or by fwp.

If one question is kept, it should be the positive finding: **after losing 38 % of the
connections, 90 % of the associations remain decodable.** A useful test would be a mask-aware
readout, trained once over many masks, compared with the same readout on fwp. The
prior expectation is parity, since fwp shows the same 90 % and needs no special decoder. Ask first
whether an application needs it.

## Reproduction (Anaconda Prompt)

The physarum-v1 checkpoints must be in `artifacts\physarum\physarum-v1` (from
`BIRN_artifacts_physarum.zip`).

```
cd /d C:\Users\humbe\OneDrive\Documents\Claude\BIRN
git switch feat/physarum-self-repair
python -m pip install -e ".[dev]"
python -m pytest -q tests/recovery tests/test_physarum.py
python benchmarks/recovery/stage1.py
python benchmarks/recovery/calibrate.py
python benchmarks/recovery/train.py lstm standard
python benchmarks/recovery/main_test.py C,cost
python benchmarks/recovery/analyze_c.py
python benchmarks/recovery/main_test.py B,target,D,E,A
python benchmarks/recovery/train.py P2_x node
python benchmarks/recovery/train.py P2_x reset
for %m in (fwp hebbian gru_params gru_states) do python benchmarks/recovery/train.py %m node
python benchmarks/recovery/confirm.py F
for %m in (P2_x fwp hebbian) do python benchmarks/recovery/train.py %m standard 100,101,102,103,104,105,106,107,108,109
python benchmarks/recovery/confirm.py confirm
python benchmarks/recovery/regenerate.py
python benchmarks/recovery/train.py modular standard
python benchmarks/recovery/topology.py
python benchmarks/recovery/figures.py
```

Prefix any command with `python benchmarks/recovery/budget.py LABEL --` on Linux to count CPU time
(the ledger uses the POSIX `resource` module and does not run on Windows).
