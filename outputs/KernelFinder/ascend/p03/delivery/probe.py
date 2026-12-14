"""Appended only to a disposable async_llm module by instrument.py.

No token IDs, prompt text, request identifiers, or absolute timestamps leave this
process. Sequence numbers are assigned in order of first observation.
"""
import json as _delivery_json
import os as _delivery_os
import time as _delivery_time


class _Delivery:
    def __init__(self, stream):
        self.stream = stream
        self.active = {}
        self.seen = 0
        self.serial = 0
        self.start = None

    def record(self, outputs, iteration):
        now = _delivery_time.monotonic_ns()
        stamp = round(outputs.timestamp * 1_000_000_000)
        if self.start is None:
            self.start = now, stamp
        if iteration is None:
            return
        current = []
        for eco in outputs.outputs:
            req = eco.request_id
            if req not in self.active:
                self.active[req] = self.seen
                self.seen += 1
            current.append((self.active[req], len(eco.new_token_ids), int(eco.finish_reason is not None)))
            if eco.finish_reason is not None:
                del self.active[req]
        stats = outputs.scheduler_stats
        spec = stats.spec_decoding_stats if stats is not None else None
        self.serial += 1
        record = [self.serial, outputs.engine_index, now-self.start[0], stamp-self.start[1],
                  iteration.num_generation_tokens, iteration.prompt_token_stats.computed,
                  spec.num_drafts if spec else 0, spec.num_accepted_tokens if spec else 0,
                  spec.num_draft_tokens if spec else 0,
                  stats.num_running_reqs if stats else None,
                  stats.num_waiting_reqs if stats else None, current]
        self.stream.write(_delivery_json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()


_delivery_sink = None
_delivery_failed = False


def _delivery_observe(outputs, iteration):
    global _delivery_sink, _delivery_failed
    if _delivery_failed:
        return
    try:
        if _delivery_sink is None:
            fd = _delivery_os.open("/tmp/rkf-delivery.jsonl",
                                   _delivery_os.O_WRONLY | _delivery_os.O_CREAT | _delivery_os.O_EXCL,
                                   0o600)
            _delivery_sink = _Delivery(_delivery_os.fdopen(fd, "w"))
        _delivery_sink.record(outputs, iteration)
    except Exception as exc:
        # Do not interrupt inference if collection fails. Reject the entire study.
        _delivery_failed = True
        print("RKF_delivery_failed", type(exc).__name__, flush=True)
