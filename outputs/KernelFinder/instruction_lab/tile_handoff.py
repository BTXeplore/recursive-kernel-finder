"""Generate concrete one-slot and two-slot schedules for Lean replay."""
import argparse
import json
from pathlib import Path

from .lean_export import check_lean, lean_list


def schedule(tiles, slots):
    # Cube holds its engine for two ticks. AIV 0 finishes one tick earlier than AIV 1.
    duration = (2, 1, 2)
    period = max(duration) if slots == 2 else duration[0] + max(duration[1:])
    actions = []
    events = []
    for tile in range(tiles):
        slot = tile % slots
        epoch = tile // slots
        value = 3 * tile
        start = period * tile
        publish = start + duration[0]
        retire = publish + max(duration[1:])
        events.append((start, "reserve", tile, slot, epoch, value))
        events.append((publish, "read_aiv0", tile, slot, epoch, value + 1))
        events.append((publish, "read_aiv1", tile, slot, epoch, value + 2))
        events.append((retire, "recycle", tile, slot, epoch, value))
        actions.append({"id": value, "engine": "mat", "ticks": duration[0],
                        "inputs": [], "location": slot})
        for lane in range(2):
            actions.append({"id": value + lane + 1, "engine": "vec", "ticks": duration[lane + 1],
                            "inputs": [value], "location": slots + 2 * tile + lane})

    order = {"recycle": 0, "reserve": 1, "read_aiv0": 2, "read_aiv1": 3}
    events.sort(key=lambda event: (event[0], order[event[1]], event[2]))
    commands = []
    now = 0
    for tick, event, tile, _, _, identifier in events:
        commands.extend([".tick1"] * (tick - now))
        now = tick
        action = actions[identifier]
        if event == "recycle":
            commands.append(f".free (.prod {identifier} 0)")
        else:
            bindings = lean_list(f".prod {i} 0" for i in action["inputs"])
            commands.append(f".launch {identifier} {bindings} [⟨0, {action['location']}, 1⟩] []")
    return {"slots": slots, "ticks": now, "actions": actions, "commands": commands,
            "events": [{"tick": t, "operation": e, "tile": i, "slot": s, "epoch": g}
                       for t, e, i, s, g, _ in events],
            "ascend_mode2_flags": [{"slot": s, "ready_after_fixpipe": 8 + s,
                                   "recycle_after_both_mte3": 4 + s} for s in range(slots)]}


def replay(events, capacity, tiles):
    """Check the slot/epoch protocol without relying on a Lean installation."""
    live = {}
    completed = set()
    started = set()
    cube_busy = 0
    vector_busy = [0, 0]
    clock = 0
    for event in events:
        tick, operation, tile, slot, epoch = (event[name] for name in
                                              ("tick", "operation", "tile", "slot", "epoch"))
        if not (0 <= tile < tiles and clock <= tick and slot == tile % capacity):
            raise ValueError("nonmonotone trace or invalid tile/slot")
        clock = tick
        if operation == "reserve":
            if slot in live or tile in started or tick < cube_busy or epoch != tile // capacity:
                raise ValueError("Cube attempted to reserve an unavailable slot")
            cube_busy = tick + 2
            live[slot] = (tile, epoch, cube_busy, {})
            started.add(tile)
            continue
        if slot not in live or live[slot][:2] != (tile, epoch):
            raise ValueError("stale slot or wrong epoch")
        _, _, ready, readers = live[slot]
        if operation == "recycle":
            if len(readers) != 2 or tick < max(readers.values()):
                raise ValueError("slot returned before both readers finished")
            completed.add(tile)
            del live[slot]
            continue
        lane = {"read_aiv0": 0, "read_aiv1": 1}[operation]
        if tick < ready or tick < vector_busy[lane] or lane in readers:
            raise ValueError("reader accessed an unpublished tile or unavailable engine")
        vector_busy[lane] = tick + lane + 1
        readers[lane] = vector_busy[lane]
    if live or completed != set(range(tiles)):
        raise ValueError("some tiles did not complete and retire")


def corruption_examples(item, tiles):
    events = item["events"]
    result = {}
    for wrong, target in (("recycle_before_aiv1", "recycle"), ("wrong_epoch", "read_aiv0")):
        altered = [event.copy() for event in events]
        first = next(event for event in altered if event["tile"] == 0 and event["operation"] == target)
        if wrong == "recycle_before_aiv1":
            first["tick"] -= 1
        else:
            first["epoch"] += 1
        try:
            replay(altered, item["slots"], tiles)
        except ValueError as exc:
            result[wrong] = str(exc)
        else:
            raise AssertionError(f"accepted a corrupt trace: {wrong}")
    return result


def lean_source(schedules, tiles):
    lines = [
        "import RecursiveFuser.ExecModel", "", "open RecursiveFuser", "",
        "set_option maxRecDepth 4096", "set_option maxHeartbeats 3000000", "",
        "-- Concrete schedules with one Cube and two Vector lanes.",
        "-- Both readers pin the same physical slot. A tick is a model unit.",
        "def hardware (capacity : Nat) : Hardware where",
        "  cap := fun | .vec => 2 | _ => 1",
        "  cap_pos := by intro e; cases e <;> decide",
        "  numSpaces := 1",
        "  memKind := fun _ => .contiguous capacity",
        "",
        "def makeVariant (capacity : Nat) (actions : Array ActSpec)",
        "    (outputs : List (Nat × Nat)) : Variant (hardware capacity) where",
        "  numActs := actions.size",
        "  acts := fun i => actions[i]",
        "  initCopies := []",
        "  requiredOutputs := outputs",
    ]
    for item in schedules:
        slots = item["slots"]
        capacity = slots + tiles * 2
        outputs = lean_list(f"({a['id']}, 0)" for a in item["actions"] if a["engine"] == "vec")
        lines.append(f"\ndef variant{slots} := makeVariant {capacity} #[")
        actions = []
        for a in item["actions"]:
            inputs = lean_list(f"({i}, 0)" for i in a["inputs"])
            preds = lean_list(a["inputs"])
            actions.append(f"  {{ eng := .{a['engine']}, dur := {a['ticks']}, dur_pos := by decide, "
                           f"ctrlPreds := {preds}, inputs := {inputs}, "
                           f"outputs := [({a['id']}, 0, 1)], scratch := [] }}")
        lines += [",\n".join(actions) + f"] {outputs}",
                  f"def trace{slots} : List Cmd := {lean_list(item['commands'])}",
                  f"example : checkLegalPlan (hardware {capacity}) variant{slots} trace{slots}"
                  " = true := by decide",
                  f"example : deltaTime trace{slots} = {item['ticks']} := by decide"]

    capacity = 1 + tiles * 2
    lines += [
        "",
        "-- After AIV 0 finishes, the other AIV still pins the copy.",
        "def release_after_only_aiv0 : List Cmd :=",
        "  [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1,",
        "   .launch 1 [.prod 0 0] [⟨0, 1, 1⟩] [], .launch 2 [.prod 0 0] [⟨0, 2, 1⟩] [],",
        "   .tick1, .free (.prod 0 0)]",
        f"example : exec (hardware {capacity}) variant1 (initState variant1)",
        "    release_after_only_aiv0 = none := by decide",
    ]
    if tiles > 1:
        lines += [
            "",
            "-- Publishing a new tile to the same physical slot is illegal until reuse.",
            "def overwrite_live_slot : List Cmd :=",
            "  [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 3 [] [⟨0, 0, 1⟩] []]",
            f"example : exec (hardware {capacity}) variant1 (initState variant1)",
            "    overwrite_live_slot = none := by decide",
        ]
    return "\n".join(lines) + "\n"


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, default=6)
    parser.add_argument("--lean", type=Path, help="optional path to Lean 4.36.0")
    parser.add_argument("--out", type=Path, default=here / "lean" / "SlotHandoff.lean")
    parser.add_argument("--report", type=Path, default=Path("replay") / "slot-handoff.json")
    args = parser.parse_args()
    if not 1 <= args.tiles <= 12:
        parser.error("use 1–12 tiles for the concrete Lean replay")
    schedules = [schedule(args.tiles, slots) for slots in (1, 2)]
    for item in schedules:
        replay(item["events"], item["slots"], args.tiles)
        item["protocol_replay"] = "passed"
        item["rejected_corruptions"] = corruption_examples(item, args.tiles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(lean_source(schedules, args.tiles), encoding="utf-8")
    report = {"tiles": args.tiles, "schedules": schedules, "lean_checked": False,
              "scope": "abstract ticks, not an Ascend or CUDA performance measurement"}
    if args.lean:
        report["lean_version"] = check_lean(args.lean.resolve(), here / "lean", args.out.resolve())
        report["lean_checked"] = True
        report["proof_mode"] = "Lean kernel reduction via decide, no native code generation for the model"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tiles": args.tiles, "ticks": [s["ticks"] for s in schedules],
                      "lean_checked": report["lean_checked"]}))


if __name__ == "__main__":
    main()
