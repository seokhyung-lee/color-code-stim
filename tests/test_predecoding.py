"""Regression cases for the correspondence between errors and detector shots."""

import numpy as np
import pytest

from color_code_stim import ColorCode, NoiseModel


@pytest.mark.parametrize("comparative", [False, True])
def test_bp_recovers_physical_syndromes(comparative: bool) -> None:
    """Check shot-dependent permutations without changing the shared DEM."""
    code = ColorCode(
        d=3,
        rounds=10,
        noise_model=NoiseModel.uniform_circuit_noise(0.003),
        comparative_decoding=comparative,
    )
    det = np.zeros((3, code.circuit.num_detectors), dtype=bool)
    det[0, [12, 35, 40, 41, 46]] = True
    det[1, [11, 13, 14, 19, 23, 26, 49, 54]] = True
    before = code.decode(det)
    predicted, info = code.decode(
        det, bp_predecoding=True, full_output=True, check_validity=True
    )
    err = info["error_preds"].astype(np.uint8)
    np.testing.assert_array_equal((err @ code.H.T % 2)[:, :60], det[:, :60])
    np.testing.assert_array_equal((err @ code.obs_matrix.T % 2).ravel(), predicted)
    assert info["validity"].all()
    np.testing.assert_array_equal(code.decode(det), before)


def test_partial_correction_is_independent_of_other_shots() -> None:
    """Compare all-failed, mixed and all-successful erasure batches."""
    code = ColorCode(
        d=5,
        rounds=10,
        noise_model=NoiseModel.uniform_circuit_noise(0.003),
        comparative_decoding=True,
    )
    det = np.zeros((4, code.circuit.num_detectors), dtype=bool)
    det[0, [9, 12, 13, 116]] = True
    det[1, [2, 11, 18]] = True
    det[2, [82, 83, 84, 91, 102, 117, 119, 121, 130, 132, 147, 176]] = True
    opts = dict(
        erasure_matcher_predecoding=True, partial_correction_by_predecoding=True
    )
    obs, extra = code.decode(det, **opts, full_output=True)
    np.testing.assert_array_equal(
        extra["erasure_matcher_success"], [False, False, False, True]
    )
    for selection in (slice(0, 3), slice(3, 4), [3, 2, 0, 1]):
        sub = det[selection]
        pred, info = code.decode(sub, **opts, full_output=True, check_validity=True)
        np.testing.assert_array_equal(pred, obs[selection])
        np.testing.assert_array_equal(code.decode(sub, **opts), pred)
        np.testing.assert_array_equal(
            info["error_preds"], extra["error_preds"][selection]
        )
        np.testing.assert_allclose(
            info["logical_gaps"], extra["logical_gaps"][selection]
        )
        assert info["validity"].all()
        err = info["error_preds"].astype(np.uint8)
        np.testing.assert_array_equal((err @ code.H.T % 2)[:, :-1], sub[:, :-1])
        np.testing.assert_array_equal((err @ code.obs_matrix.T % 2).ravel(), pred)


def test_erasure_weight_matches_numpy_reduction_order() -> None:
    """Compare the same successful shot in contiguous and strided reductions."""
    code = ColorCode(
        d=3,
        rounds=10,
        noise_model=NoiseModel.uniform_circuit_noise(0.003),
        comparative_decoding=True,
    )
    det = np.zeros((2, code.circuit.num_detectors), dtype=bool)
    det[0, [19, 26, 33, 35, 36, 38]] = True
    for batch in (det[:1], det):
        _, info = code.decode(batch, erasure_matcher_predecoding=True, full_output=True)
        assert info["erasure_matcher_success"].all()
        selected = info["error_preds"].astype(bool)
        llr = np.log((1 - code.probs_xz) / code.probs_xz)
        expected = np.asfortranarray(np.where(selected, llr, 0.0)).sum(axis=1)
        np.testing.assert_array_equal(info["weights"], expected)
