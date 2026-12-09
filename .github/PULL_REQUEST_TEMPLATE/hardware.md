## What ran?

Name the operator or formula, shapes, dtypes, input ranges and every required output. Give the RKF commit, device model and count, driver, runtime and compiler versions. Include a command and public inputs or seeds so someone with the same hardware can repeat the run.

## What was the baseline?

Name and version the strongest implementation you tested. Describe tuning for each side, the shared output contract (including order, ties and tolerances where relevant) and how you checked each output on inputs held out from tuning.

## What was timed?

Name the timer, synchronization points, warm-up and sampling order. Say whether the measured interval includes dispatch, copies, communication, compilation or decoding. Attach both arms’ raw samples with units and input identifiers, or link an immutable artifact and give its SHA-256.

## What happened?

Report comparable latency statistics and correctness for both sides. State where the result holds. A loss, tie or reproducible mismatch is welcome. For a mismatch, include the smallest input that reproduces it.

[Example with four interleaved launches, raw samples and a CPU verifier](https://github.com/BTXeplore/recursive-kernel-finder/tree/main/outputs/KernelFinder/instruction_lab/evidence/ascend-910b3-topk-133285)
