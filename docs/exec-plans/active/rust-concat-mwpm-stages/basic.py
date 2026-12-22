"""Benchmark only the standard decoder, one warmup and nine timed calls."""

import gc
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns
import numpy as np
import color_code_stim as ccs

DATA = Path(__file__).resolve().parent.parent / "rust-concat-mwpm-results"
sys.path.insert(0, str(DATA))
from replay import settings  # noqa: E402

KEYS = (
    "first",
    "match1",
    "second",
    "match2",
    "select_map",
    "observable",
    "cache",
    "calls1",
    "calls2",
)


def measure(case: str, backend: str, profile: bool) -> None:
    """Measure warm calls on the saved physical shots and emit raw nanoseconds.

    Parameters
    ----------
    case, backend : str
        Name of the circuit and implementation.
    profile : bool
        Read the instrumented decoder counters after each call.

    Returns
    -------
    None
        Print one JSON record per call, with repetition zero denoting warmup.
    """
    with np.load(DATA / "inputs" / f"{case}.npz") as f:
        det = f["det"]
    with np.load(DATA / "reference" / f"{case}-basic.npz") as f:
        expected = f["pred"]
    if backend == "python":
        import pymatching
        from color_code_stim.decoders import concat_matching_decoder as module

        assert pymatching.__version__ == "2.4.0"
        assert hasattr(module, "_timing") == profile
    else:
        from color_code_stim import _native

        assert hasattr(_native, "take_timings") == profile
    inputs = hashlib.sha256(det.tobytes()).hexdigest()
    args, options = settings(case, "basic")
    assert not any(options.values()) and not args["comparative_decoding"]
    gc.collect()
    code = ccs.ColorCode(**args)
    for i in range(10):
        cpu = process_time_ns()
        t = perf_counter_ns()
        pred = code.decode(det)
        total = perf_counter_ns() - t
        cpu = process_time_ns() - cpu
        details = {}
        if profile:
            if backend == "rust":
                details = dict(zip(KEYS, _native.take_timings(), strict=True))
                assert details["calls1"] == details["calls2"] == len(det) * 3
                details["second"] -= details["select_map"]
            else:
                details = dict(module._timing)
                module._timing.clear()
                details["select_map"] = sum(
                    details[name] for name in ("map", "save", "select")
                )
            for j, stage in enumerate(("first", "second"), 1):
                details[f"prep{j}"] = (
                    details[stage] - details[f"match{j}"] - details.get(f"build{j}", 0)
                )
            details["rest"] = total - sum(
                details.get(name, 0)
                for name in ("first", "second", "cache", "select_map", "observable")
            )
            assert min(details.values()) >= 0, details
        np.testing.assert_array_equal(pred, expected)
        print(
            json.dumps(
                dict(
                    case=case,
                    backend=backend,
                    profile=profile,
                    rep=i,
                    shots=len(det),
                    total=total,
                    cpu=cpu,
                    stages=details,
                    input_sha256=inputs,
                    output_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),
                    maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    print(ccs.__file__, file=sys.stderr)
    for name in sys.argv[3:]:
        measure(name, sys.argv[1], sys.argv[2] == "profile")
