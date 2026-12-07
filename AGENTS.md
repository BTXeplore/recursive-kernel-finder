# Continuing an RKF experiment

The CPU research controller runs from `outputs/KernelFinder`. A state directory belongs to one study. Read `python finder.py --state <directory> next` to recover its budget, nominations and next executable argument list. `scout show <id>` retrieves that case’s program fingerprint, observations and held-back audit. A new controller process can resume the same SQLite database.

The [research handoff](docs/research-loop.md) gives the public dataset, the experiment commands and the current hardware question. The [search contracts](outputs/KernelFinder/instruction_lab/MATH-SEARCH-AUDIT.md) specify which transformations enter each backend. A proposal needs an observable output contract and comparator. Give a result its actual evidence level, including the chip, timing boundary, inputs and independent checks if measured.

For the public scout release, run `python -m instruction_lab.scout_evidence` and `python -m unittest instruction_lab.test_scout` in that directory. The [CPU workflow](.github/workflows/scout-evidence.yml) also replays the complete six-hour table from raw records.
