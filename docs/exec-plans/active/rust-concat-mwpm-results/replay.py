"""Check one importable decoder build against the paired experiment's frozen data."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import stim

from color_code_stim import ColorCode, NoiseModel

ROOT = Path(__file__).resolve().parent
MODES = (
    "basic",
    "comp",
    "comp-era",
    "comp-era-partial",
    "bp",
    "comp-bp",
    "comp-bp-era",
    "comp-bp-era-partial",
)
CASES = ("main3", "main5", "sd5", "sd7", "all7")


def settings(case: str, mode: str) -> tuple[dict, dict]:
    """Construct the benchmark circuit and decode options.

    Parameters
    ----------
    case, mode : str
        Circuit and decoder identifiers from results.json.

    Returns
    -------
    tuple
        Constructor and decode keyword arguments.
    """
    options = dict(d=int(case[-1]), comparative_decoding="comp" in mode)
    if case.startswith("main"):
        options.update(rounds=10, noise_model=NoiseModel.uniform_circuit_noise(0.003))
    else:
        noise = NoiseModel(
            cnot=0.001,
            meas=0.001,
            reset=0.001,
            idle=0.001,
            shuttling_seg_init=0.0001,
            shuttling_non_seg_init=0.0002,
            shuttling_seg_final=0.0003,
            shuttling_non_seg_final=0.0004,
            depol1_on_anc_before_cnot=1e-5,
        )
        options.update(
            rounds=3,
            circuit_type="sdqc_memory",
            superdense_circuit=True,
            set_all_faces_segmented=case == "all7",
            noise_model=noise,
        )
    return options, dict(
        bp_predecoding="bp" in mode,
        erasure_matcher_predecoding="era" in mode,
        partial_correction_by_predecoding="partial" in mode,
    )


def replay(case: str, mode: str, validate: bool) -> dict:
    """Time a new object and optionally check all fields against the Python reference.

    Parameters
    ----------
    case, mode : str
        A single benchmark pair.
    validate : bool
        Check detailed output separately after timing.

    Returns
    -------
    dict
        Durations in milliseconds, error count and input and prediction hashes.
    """
    args, kwargs = settings(case, mode)
    with np.load(ROOT / "inputs" / (case + ".npz")) as data:
        n = 64 if kwargs["bp_predecoding"] else len(data["det"])
        det, actual = data["det"][:n], data["truth"][:n]
    physical = det.shape[1]
    if args["comparative_decoding"]:
        det = np.column_stack((det, np.zeros(n, dtype=bool)))
    gc.collect()
    t = time.perf_counter_ns()
    code = ColorCode(**args)
    init = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    pred = code.decode(det, **kwargs)
    first = time.perf_counter_ns() - t
    t = time.perf_counter_ns()
    repeat = code.decode(det, **kwargs)
    hot = time.perf_counter_ns() - t
    np.testing.assert_array_equal(repeat, pred)
    circuit = stim.Circuit.from_file(ROOT / "inputs" / (case + ".stim"))
    if args["comparative_decoding"]:
        assert (
            code.circuit[:-1] == circuit
            and code.circuit[-1].targets_copy() == circuit[-1].targets_copy()
        )
    else:
        assert code.circuit == circuit
    with np.load(ROOT / "reference" / f"{case}-{mode}.npz") as expected:
        np.testing.assert_array_equal(pred, expected["pred"])
        if validate:
            obs, info = code.decode(
                det, full_output=True, check_validity=True, **kwargs
            )
            np.testing.assert_array_equal(obs, pred)
            errors = info["error_preds"].astype(np.uint8)
            np.testing.assert_array_equal(
                (errors @ code.H.T % 2)[:, :physical], det[:, :physical]
            )
            np.testing.assert_array_equal(
                (errors @ code.obs_matrix.T % 2).ravel(), pred
            )
            assert set(info) == set(expected.files) - {"pred"}
            for key, value in info.items():
                if key in ("error_preds", "predecoding_error_preds"):
                    value = np.packbits(value, axis=1)
                np.testing.assert_array_equal(value, expected[key], err_msg=key)
    return dict(
        case=case,
        mode=mode,
        shots=n,
        init_ms=init / 1e6,
        first_ms=first / 1e6,
        repeat_ms=hot / 1e6,
        errors=int((pred != actual).sum()),
        input_sha256=hashlib.sha256(det.tobytes()).hexdigest(),
        pred_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--timing-only", action="store_true")
    config = parser.parse_args()
    for name in [config.mode] if config.mode else MODES:
        print(json.dumps(replay(config.case, name, not config.timing_only)), flush=True)
