"""Cross-check the native batch decoder and its Python-facing contracts."""

from pathlib import Path

import numpy as np
import pytest
import stim

from color_code_stim import ColorCode, NoiseModel
from color_code_stim.stim_utils import separate_depolarizing_errors


def test_both_stages_against_pymatching() -> None:
    """Recover every first-stage edge from the second-stage virtual checks."""
    pymatching = pytest.importorskip("pymatching")
    code = ColorCode(
        d=3,
        rounds=4,
        comparative_decoding=True,
        noise_model=NoiseModel.uniform_circuit_noise(0.004),
    )
    det, _ = code.sample(256, seed=13)
    for color, dec in code.dems_decomposed.items():
        h1, h2 = dec.Hs
        p1, p2 = dec.probs
        keep = h1.getnnz(axis=1) > 0
        first = pymatching.Matching.from_check_matrix(
            h1[keep], weights=np.log((1 - p1) / p1)
        )
        second = pymatching.Matching.from_check_matrix(
            h2, weights=np.log((1 - p2) / p2)
        )
        for value in (False, True):
            det[:, -1] = value
            edges = first.decode_batch(det[:, keep])
            local = np.zeros_like(det)
            ids = code.detector_ids_by_color[color]
            local[:, ids] = det[:, ids]
            correction, weight = second.decode_batch(
                np.column_stack([local, edges]), return_weights=True
            )
            obs, info = code.decode(
                det,
                colors=color,
                logical_value=value,
                full_output=True,
                check_validity=True,
            )
            assert info["validity"].all() and (obs == value).all()
            np.testing.assert_array_equal(info["weights"], weight)
            np.testing.assert_array_equal(
                info["error_preds"], dec.map_errors_to_org_dem(correction, stage=2)
            )
            restored = (
                info["error_preds"].astype(np.uint8) @ dec.error_map_matrices[1].T
            )
            np.testing.assert_array_equal(restored @ h2[det.shape[1] :].T % 2, edges)


@pytest.mark.parametrize(
    "method,schedule",
    [
        ("product_sum", "parallel"),
        ("minimum_sum", "serial"),
        ("minimum_sum", "serial_relative"),
    ],
)
def test_native_bp_against_ldpc(method: str, schedule: str) -> None:
    """Check fresh and reused BP state, including a zero syndrome between shots."""
    ldpc = pytest.importorskip("ldpc")
    code = ColorCode(d=3, rounds=3, noise_model=NoiseModel.uniform_circuit_noise(0.003))
    det, _ = code.sample(12, seed=155)
    det[1] = False
    opts = dict(max_iter=4, bp_method=method, schedule=schedule, ms_scaling_factor=0.85)
    pred, llrs, conv = code.decode_bp(det, **opts)
    h, p = code.bp_decoder._prepare_bp_inputs()
    for i, row in enumerate(det):
        single = ldpc.BpDecoder(h, error_channel=p, **opts)
        np.testing.assert_array_equal(pred[i], single.decode(row))
        np.testing.assert_allclose(
            llrs[i], single.log_prob_ratios, rtol=1e-13, atol=1e-14
        )
        assert conv[i] == single.converge
    one, _, _ = code.decode_bp(det[0].astype(np.uint8), **opts)
    assert one.dtype == np.uint8
    np.testing.assert_array_equal(one, pred[0])


def test_logical_classes_cache_and_roundtrip(tmp_path: Path) -> None:
    """Check tie order, two observables, detector strides and saved decoder state."""
    code = ColorCode(
        d=2,
        d2=4,
        circuit_type="rec",
        rounds=3,
        comparative_decoding=True,
        noise_model=NoiseModel.uniform_circuit_noise(0.003),
    )
    det, _ = code.sample(96, seed=28)
    det[0] = False
    initial = det.copy()
    colors = ["b", "r", "g"]
    pred = code.decode(det, colors=colors)
    obs, info = code.decode(det, colors=colors, full_output=True, check_validity=True)
    assert obs.shape == (len(det), 2) and info["validity"].all()
    assert info["best_colors"][0] == 2
    np.testing.assert_array_equal(pred, obs)
    by_class = np.stack(
        [
            code.decode(det, colors=colors, logical_value=value, full_output=True)[1][
                "weights"
            ]
            for value in info["logical_values"]
        ]
    )
    np.testing.assert_array_equal(obs, info["logical_values"][by_class.argmin(axis=0)])
    np.testing.assert_array_equal(
        info["logical_gaps"], np.diff(np.sort(by_class, axis=0)[:2], axis=0)[0]
    )
    np.testing.assert_array_equal(det, initial)
    np.testing.assert_array_equal(code.decode(det[::-2], colors=colors), pred[::-2])
    np.testing.assert_array_equal(code.decode(det[1], colors=colors), pred[1:2])
    saved = str(tmp_path / "code.pkl")
    code.save(saved)
    np.testing.assert_array_equal(
        ColorCode.load(saved).decode(det, colors=colors), pred
    )


def test_custom_weights_do_not_change_cached_graphs() -> None:
    """Use a separate model when a caller overrides nominal weights."""
    code = ColorCode(d=3, rounds=3, noise_model=NoiseModel.uniform_circuit_noise(0.003))
    decoder = code.concat_matching_decoder
    det, _ = code.sample(96, seed=19)
    det[0] = False
    det[1] = code.H[:, 0].toarray().ravel()
    _, before = decoder.decode(det, colors="g", full_output=True)
    dec = code.dems_decomposed["g"]
    data = {"g": tuple(zip(dec.Hs, dec.probs))}
    _, same = decoder.decode(det, colors="g", full_output=True, custom_dem_data=data)
    np.testing.assert_array_equal(before["weights"], same["weights"])
    h1, h2 = dec.Hs
    p1, p2 = dec.probs
    data["g"] = ((h1, p1), (h2, p2 * 0.1))
    _, changed = decoder.decode(det, colors="g", full_output=True, custom_dem_data=data)
    assert np.any(before["weights"] != changed["weights"])
    _, after = decoder.decode(det, colors="g", full_output=True)
    np.testing.assert_array_equal(before["weights"], after["weights"])


def test_postselection_and_simulation() -> None:
    """Retain the original selection mask and simulation correspondence."""
    noise = NoiseModel.uniform_circuit_noise(0.001)
    cult = ColorCode(
        d=3, d2=5, circuit_type="cult+growing", rounds=3, noise_model=noise
    )
    det, _ = cult.sample(32, seed=22)
    pred, info = cult.decode(det, full_output=True)
    ids = cult.cult_detector_ids + cult.interface_detector_ids
    np.testing.assert_array_equal(info["cult_success"], ~det[:, ids].any(axis=1))
    assert len(pred) == info["cult_success"].sum()
    code = ColorCode(d=3, rounds=3, noise_model=noise)
    det, actual = code.sample(128, seed=12)
    fails, info = code.simulate(128, seed=12, full_output=True)
    np.testing.assert_array_equal(info["fails"], code.decode(det) ^ actual)
    assert info["fails"].sum() == fails


def test_noise_expansion_retains_gate_order_and_probabilities() -> None:
    """Check that the grouped Stim parser retains full binary64 precision."""
    c = stim.Circuit("REPEAT 2 {\nDEPOLARIZE1(0.003) 0 1\nDEPOLARIZE2(0.003) 1 2\n}")
    q1 = (1 - (1 - 4 * 0.003 / 3) ** 0.5) / 2
    q2 = (1 - (1 - 16 * 0.003 / 15) ** 0.125) / 2
    p = 4 * q2 * (1 - q2) ** 3 + 4 * q2**3 * (1 - q2)
    expected = stim.Circuit()
    for pair, prob in [((0, 1), 2 * q1 * (1 - q1)), ((1, 2), p)]:
        for target in pair:
            for label in ("X_ERROR", "Z_ERROR"):
                expected.append(label, [target], prob)
    for pauli in (stim.target_x, stim.target_z):
        expected.append("E", [pauli(1), pauli(2)], p)
    assert separate_depolarizing_errors(c) == expected * 2
