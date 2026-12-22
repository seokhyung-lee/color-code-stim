"""
Concatenated Matching Decoder for Color Code

This module implements the concatenated minimum-weight perfect matching (MWPM) decoder
for color codes. It performs two-stage decoding with color-based decomposition,
supporting comparative decoding and advanced pre-decoding strategies.
"""

import itertools
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.sparse import spmatrix

from .. import _native

from .base import BaseDecoder
from ..config import color_to_color_val
from ..dem_utils.dem_manager import DemManager


def _sparse(matrix: spmatrix) -> tuple[list[int], list[int]]:
    """Export compressed sparse storage with indices sorted within each row or column.

    Parameters
    ----------
    matrix : spmatrix
        A CSR or CSC matrix.

    Returns
    -------
    tuple
        Offsets and indices owned by the native model after conversion.
    """
    if not matrix.has_sorted_indices:
        matrix = matrix.sorted_indices()
    return matrix.indptr.tolist(), matrix.indices.tolist()


class ConcatMatchingDecoder(BaseDecoder):
    """
    Concatenated minimum-weight perfect matching decoder for color codes.

    This decoder implements the sophisticated concatenated decoding strategy where
    each color is decoded in two stages, and the results are combined to find the
    minimum-weight error correction. It supports comparative decoding for magic
    state distillation and various pre-decoding strategies.

    Key Features:
    - Two-stage MWPM decoding per color (stage 1: local errors, stage 2: global errors)
    - Comparative decoding: test all logical classes, return minimum weight
    - Logical gap calculation for post-selection in magic state distillation
    - Erasure matcher pre-decoding for improved performance
    - BP pre-decoding integration (when available)
    - Color-specific decoding with flexible color selection

    Attributes
    ----------
    dem_manager : DEMManager
        Manager for detector error models and decompositions
    circuit_type : str
        Type of circuit being decoded
    num_obs : int
        Number of observables
    comparative_decoding : bool
        Whether comparative decoding is enabled
    """

    def __init__(
        self,
        dem_manager: DemManager,
    ):
        """
        Initialize the concatenated matching decoder.

        Parameters
        ----------
        dem_manager : DEMManager
            Manager providing access to decomposed DEMs and matrices
        """
        self.dem_manager = dem_manager
        self.circuit_type = dem_manager.circuit_type
        self.num_obs = dem_manager.circuit.num_observables
        self.comparative_decoding = dem_manager.comparative_decoding
        self._model = None

    def _make_model(self, custom: dict | None) -> _native.BatchDecoder:
        """Prepare the immutable color projections for a native decoder.

        Parameters
        ----------
        custom : dict or None
            Optional check matrices in the original decomposition column order.

        Returns
        -------
        BatchDecoder
            Native model with private graph caches and no borrowed array storage.
        """
        dm = self.dem_manager
        common = (
            dm.H.shape[0],
            self.num_obs,
            self.comparative_decoding,
            _sparse(dm.H.tocsc()),
            _sparse(dm.obs_matrix.tocsc()),
            np.log((1 - dm.probs_xz) / dm.probs_xz).tolist(),
        )

        if not custom:
            coords = dm.dem_xz.get_detector_coordinates()
            labels = [
                (int(coords[i][3]), int(coords[i][4])) for i in range(dm.H.shape[0])
            ]
            local = [list(dm.detector_ids_by_color[c]) for c in "rgb"]
            return _native.BatchDecoder.from_dem(
                *common,
                dm.probs_xz.tolist(),
                (labels, local, dm.remove_non_edge_like_errors),
            )
        projections = []
        for color in "rgb":
            dec = dm.dems_decomposed[color]
            stages = []
            for stage, mapping in enumerate(dec.error_map_matrices):
                if custom and color in custom:
                    h, prob = custom[color][stage]
                    if h.shape != dec.Hs[stage].shape or len(prob) != h.shape[1]:
                        raise ValueError("Inconsistent custom DEM dimensions")
                else:
                    h, prob = dec.Hs[stage], dec.probs[stage]
                weights = np.log((1 - prob) / prob)
                stages.append((_sparse(h.tocsc()), weights.tolist(), _sparse(mapping)))
            projections.append(
                (
                    *stages,
                    list(dm.detector_ids_by_color[color]),
                    dec.stage2_order.tolist(),
                )
            )
        return _native.BatchDecoder(*common, projections)

    def supports_comparative_decoding(self) -> bool:
        """Return True - this decoder supports comparative decoding."""
        return True

    def supports_predecoding(self) -> bool:
        """Return True - this decoder supports pre-decoding strategies."""
        return True

    def decode(
        self,
        detector_outcomes: np.ndarray,
        colors: Union[str, List[str]] = "all",
        logical_value: Union[bool, Sequence[bool], None] = None,
        erasure_matcher_predecoding: bool = False,
        partial_correction_by_predecoding: bool = False,
        full_output: bool = False,
        check_validity: bool = False,
        verbose: bool = False,
        custom_dem_data: Optional[Dict[str, Tuple[Tuple, Tuple]]] = None,
        **kwargs,
    ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        """
        Decode detector outcomes using concatenated MWPM decoding.

        Parameters
        ----------
        detector_outcomes : np.ndarray
            1D or 2D array of detector measurement outcomes.
            If 1D, interpreted as a single sample.
            If 2D, each row is a sample, each column a detector.
        colors : str or list of str, default 'all'
            Colors to use for decoding. Can be 'all', one of {'r', 'g', 'b'},
            or a list containing any combination of {'r', 'g', 'b'}.
        logical_value : bool or sequence of bool, optional
            Logical value(s) to use for decoding. If None and comparative_decoding
            is True, all possible logical value combinations will be tested.
        erasure_matcher_predecoding : bool, default False
            Whether to use erasure matcher as a pre-decoding step.
        partial_correction_by_predecoding : bool, default False
            Whether to apply partial correction from erasure matcher predecoding.
        full_output : bool, default False
            Whether to return extra information about the decoding process.
        check_validity : bool, default False
            Whether to check the validity of predicted error patterns.
        verbose : bool, default False
            Whether to print additional information during decoding.
        custom_dem_data : dict, optional
            Custom DEM matrices and probabilities for BP predecoding.
            Format: {color: ((H1, p1), (H2, p2))} where H1,H2 are parity check
            matrices and p1,p2 are probability arrays for stages 1 and 2.
        **kwargs
            Additional parameters (for compatibility).

        Returns
        -------
        np.ndarray or tuple
            If full_output is False: predicted observables as bool array.
            If full_output is True: tuple of (predictions, extra_outputs_dict).
        """
        dm = self.dem_manager
        det = np.asarray(detector_outcomes, dtype=bool)
        if det.ndim == 1:
            det = det.reshape(1, -1)
        if det.ndim != 2 or det.shape[1] != dm.H.shape[0]:
            raise ValueError(f"Each shot must have {dm.H.shape[0]} detectors")
        if isinstance(colors, str):
            colors = list("rgb") if colors == "all" else [colors]
        if not colors or any(c not in ("r", "g", "b") for c in colors):
            raise ValueError("Expected one or more colors from r, g, b")
        color_ids = [color_to_color_val(c) for c in colors]

        if logical_value is not None:
            logical_value = np.asarray(logical_value, dtype=bool).ravel()
            if len(logical_value) != self.num_obs:
                raise ValueError(f"logical_value must have length {self.num_obs}")
        if not self.comparative_decoding:
            classes = np.zeros((1, self.num_obs), dtype=bool)
        elif logical_value is not None:
            classes = logical_value[None, :]
        else:
            classes = np.array(
                list(itertools.product([False, True], repeat=self.num_obs))
            )
        if erasure_matcher_predecoding:
            if not self.comparative_decoding:
                raise ValueError(
                    "Erasure matcher predecoding requires comparative_decoding=True"
                )
            if len(classes) <= 1:
                raise ValueError(
                    "Erasure matcher predecoding requires multiple logical classes"
                )
            if set(colors) != set("rgb"):
                raise ValueError(
                    "Erasure matcher predecoding requires all three colors"
                )

        if self.circuit_type == "cult+growing":
            selected = dm.cult_detector_ids + dm.interface_detector_ids
            cult_success = ~np.any(det[:, selected], axis=1)
            det = det[cult_success]

        # Custom weights never enter the fixed-graph cache.
        if custom_dem_data:
            model = self._make_model(custom_dem_data)
        else:
            if self._model is None:
                self._model = self._make_model(None)
            model = self._model

        bp = kwargs.get("_bp")
        if verbose:
            print(
                f"Decoding {len(det)} shots, {len(classes)} logical classes, colors {colors}"
            )
        result = model.decode(
            det.tobytes(),
            color_ids,
            classes.astype(np.uint8).tolist(),
            erasure_matcher_predecoding,
            partial_correction_by_predecoding,
            full_output,
            check_validity,
            bp,
        )
        obs = result.pop("predictions").view(bool).reshape(len(det), self.num_obs)
        if self.num_obs == 1:
            obs = obs.ravel()
        if check_validity:
            result["validity"] = result["validity"].view(bool)
            if verbose:
                print(f"{np.count_nonzero(~result['validity'])} invalid predictions")
        if not full_output:
            return obs

        if self.circuit_type == "cult+growing":
            result["cult_success"] = cult_success
        if len(classes) > 1:
            # Preserve the concatenated per-shot metadata of the BP interface.
            result["logical_values"] = (
                classes if bp is None else np.tile(classes, (len(det), 1))
            )
        error_shape = (len(det), dm.H.shape[1])
        errors = result["error_preds"].reshape(error_shape)
        result["error_preds"] = errors.view(bool)
        if erasure_matcher_predecoding:
            success = result["erasure_matcher_success"].view(bool)
            result["erasure_matcher_success"] = success
            result["predecoding_error_preds"] = result[
                "predecoding_error_preds"
            ].reshape(error_shape)
            result["predecoding_obs_preds"] = (
                result["predecoding_obs_preds"]
                .view(bool)
                .reshape(len(det), self.num_obs)
            )
            if np.any(success):
                dtype = "U21" if bp is not None and not success.all() else "U1"
                result["best_colors"] = np.array(["0", "1", "2", "P"], dtype=dtype)[
                    result["best_colors"]
                ]
                result["error_preds"] = errors
        return obs, result
