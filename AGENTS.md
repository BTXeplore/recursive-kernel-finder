# Working on RKF

Start at the repository root with `python -m rkf`, or call `rkf_guide` with an empty object. Search by intent, symbol or topic id. For example, `python -m rkf guide communication --json` returns source entries, constraints, a sample request and relevant tests. `python -m rkf demo communication` runs that case offline. The 40 ns timing in this example is synthetic.

Follow the [task map](README.md) to the implementation. Formula analysis, tensor algebra, rewrite discovery, precision, communication, scheduling, CANN, code generation, hardware feedback, memory, dispatch, model tests, experiment recovery, proofs and the AI interface have distinct scopes. See the [maintenance guide](CONTRIBUTING.md) for changes to public entry points. Run `python -m rkf check` after editing the task map or moving a module.

## Evidence

Preserve all observable outputs, consumers and the arithmetic domain. Specify a comparator. The [search contracts](outputs/KernelFinder/instruction_lab/MATH-SEARCH-AUDIT.md) identify which transformations reach each backend. Use [the compiler tools](outputs/KernelFinder/cerebellum/README.md) to inspect the exact device entry and replay paired measurements. Static metrics can order experiments. They do not certify latency, justify pruning or authorize dispatch. Give each measured result its chip, timing boundary, inputs and independent checks.

## Continuing an experiment

A state directory belongs to one study. From `outputs/KernelFinder`, use `python finder.py --state <directory> next` to recover the budget, nominations and next executable argument list. `scout show <id>` retrieves the program fingerprint, observations and held-back audit. The same SQLite database can resume in a new process.

The [research handoff](docs/research-loop.md) gives the public dataset, experiment commands and hardware question. For the public scout release, run `python -m instruction_lab.scout_evidence` and `python -m unittest instruction_lab.test_scout` in that directory. The [CPU workflow](.github/workflows/scout-evidence.yml) replays the complete six-hour table from raw records.
