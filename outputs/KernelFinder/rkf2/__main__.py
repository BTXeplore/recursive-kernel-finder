"""Run one offline calculation on synthetic examples or a JSON object on stdin."""
import argparse
import json
import sys


def run(command, problem=None):
    if command == "slot":
        from . import representation
        if problem is None:
            return representation.demo()
        result = representation.synthesize(**problem)
        representation.verify(**problem, certificate=result)
        return result
    if command == "plan":
        from . import planner
        return planner.propose(**(planner.example() if problem is None else problem))
    if command == "design":
        from .experiment import design
        if problem is None:
            problem = dict(rows=[[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 1]],
                           costs=[1, 2, 2])
        return design(**problem)
    if command == "adapt":
        from .adaptive import Learner
        if problem is None:
            problem = dict(tau=1, radius=5, rounds=[
                [[[10, 10, 10]], [[7, 13, 10]]],
                [[[7, 13, 10]], [[10, 10, 10]]],
            ])
        if set(problem) != {"rounds", "tau", "radius"}:
            raise ValueError("expected rounds, tau and radius")
        rounds = problem["rounds"]
        width = len(rounds[0][0][0])
        if not 1 <= width <= 12:
            raise ValueError("expected 1 to 12 contexts")
        learner = Learner(len(rounds[0][0]), width, tau=problem["tau"], radius=problem["radius"])
        return dict(updates=[learner.observe(pair) for pair in rounds])
    if command == "gate":
        from .gate import compile_report
        if problem is None:
            problem = dict(remaining=6, rows=[
                dict(gain=-2, signals=["low"], fees=[1]),
                dict(gain=2, signals=["high"], fees=[1]),
            ])
        return compile_report(**problem)
    if command == "cover":
        from .probe_cover import solve
        if problem is None:
            problem = dict(centers=[[20, 10, 10], [10, 20, 10]], gaps=[-3, 3],
                           costs=[3, 5, 1], errors=[1, 1, 1], tau=2)
        return solve(**problem)
    raise ValueError("unknown command")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("slot", "plan", "design", "adapt", "gate", "cover"),
                        nargs="?", default="slot")
    parser.add_argument("--stdin", action="store_true", help="read one JSON object")
    args = parser.parse_args()
    try:
        problem = json.load(sys.stdin) if args.stdin else None
        if args.stdin and type(problem) is not dict:
            raise ValueError("expected a JSON object")
        output = dict(synthetic=not args.stdin, device_access=False, result=run(args.command, problem))
        print(json.dumps(output, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
