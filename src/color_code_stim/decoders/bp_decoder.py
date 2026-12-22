"""
Belief Propagation Decoder for Color Code

This module implements belief propagation decoding for color codes using the
native ldpc solver. It provides an alternative decoding strategy that can
be used independently or as pre-decoding for the concatenated matching decoder.
"""

from typing import Dict, Tuple, Union
import numpy as np

from .. import _native
from .base import BaseDecoder
from ..dem_utils.dem_manager import DemManager
from ..stim_utils import dem_to_parity_check, remove_obs_from_dem


class BPDecoder(BaseDecoder):
    """
    Belief propagation decoder for color codes.

    This decoder uses the LDPC belief propagation algorithm to decode detector
    outcomes. It uses the native ldpc solver and provides an alternative
    to the concatenated matching decoder, particularly useful for pre-decoding
    in hybrid strategies.

    Key Features:
    - LDPC belief propagation with configurable iterations
    - Support for both 1D and 2D detector outcome arrays
    - Optional DEM observable removal for comparative decoding
    - Returns predictions, log-likelihood ratios, and convergence information

    Attributes
    ----------
    dem_manager : DEMManager
        Manager for detector error models and matrices
    comparative_decoding : bool
        Whether to remove observables from DEM before decoding
    _cached_inputs : dict or None
        Cached parity check matrix and probabilities for efficiency
    """

    def __init__(
        self,
        dem_manager: DemManager,
        cache_inputs: bool = True,
    ):
        """
        Initialize the belief propagation decoder.

        Parameters
        ----------
        dem_manager : DEMManager
            Manager providing access to detector error models
        cache_inputs : bool, default True
            Whether to cache the parity check matrix and probabilities
        """
        self.dem_manager = dem_manager
        self.comparative_decoding = dem_manager.comparative_decoding
        self.cache_inputs = cache_inputs
        self._cached_inputs: dict | None = None

    def supports_comparative_decoding(self) -> bool:
        """Return True - this decoder can work with comparative decoding."""
        return True

    def supports_predecoding(self) -> bool:
        """Return False - this decoder is typically used as pre-decoding itself."""
        return False

    def decode(
        self, detector_outcomes: np.ndarray, max_iter: int = 10, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, Union[bool, np.ndarray]]:
        """
        Decode detector outcomes using belief propagation.

        This method uses the LDPC belief propagation decoder to decode detector
        outcomes. It handles both single samples (1D) and multiple samples (2D).

        Parameters
        ----------
        detector_outcomes : np.ndarray
            1D or 2D array of detector measurement outcomes to decode.
            For 1D: single sample with detector outcomes.
            For 2D: multiple samples, each row is a sample.
        max_iter : int, default 10
            Maximum number of belief propagation iterations to perform.
        **kwargs
            Additional keyword arguments to pass to the BpDecoder constructor.

        Returns
        -------
        tuple
            (pred, llrs, converge) where:
            - pred: Predicted error pattern (same dimensionality as input)
            - llrs: Log probability ratios for each bit
            - converge: Convergence status (bool for 1D, array for 2D)

        Raises
        ------
        ValueError
            If detector_outcomes has invalid dimensions.
        """
        channel, options = self._parameters(max_iter, **kwargs)
        n, _, p = channel
        det = np.asarray(detector_outcomes)
        if det.ndim not in (1, 2):
            raise ValueError(
                f"detector_outcomes must be 1D or 2D, got shape {det.shape}"
            )
        if self.comparative_decoding:
            det = det[..., :n]
        if det.shape[-1] != n:
            raise ValueError(f"Each shot must have {n} BP checks")
        out = _native.bp_batch(det.astype(bool, copy=False).tobytes(), channel, options)
        shape = (*det.shape[:-1], len(p))
        pred = out["errors"].reshape(shape).astype(det.dtype, copy=False)
        llrs = out["llrs"].reshape(shape)
        converged = out["converged"].view(bool)
        return pred, llrs, bool(converged[0]) if det.ndim == 1 else converged

    def _parameters(self, max_iter: int = 10, **kwargs) -> tuple[tuple, tuple]:
        """Pack the physical parity checks and BP parameters once per batch.

        Parameters
        ----------
        max_iter : int
            Maximum BP iteration count.
        **kwargs
            Optional BP method, schedule and scaling factor.

        Returns
        -------
        tuple
            Channel and solver options for the native solver.
        """
        if "bp_method_type" in kwargs:
            raise ValueError(
                "Unknown parameter 'bp_method_type' passed to the BpDecoder constructor."
            )
        if self.cache_inputs and self._cached_inputs is not None:
            channel = self._cached_inputs["channel"]
        else:
            h, p = self._prepare_bp_inputs()
            csr = h.tocsr()
            channel = (
                h.shape[0],
                (csr.indptr.tolist(), csr.indices.tolist()),
                p.tolist(),
            )
            if self.cache_inputs:
                self._cached_inputs = {"H": h, "p": p, "channel": channel}
        return channel, (
            max_iter,
            kwargs.get("bp_method", "product_sum"),
            kwargs.get("schedule", "parallel"),
            kwargs.get("ms_scaling_factor", 1.0),
        )

    def _prepare_bp_inputs(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare parity check matrix and probabilities for BP decoding.

        Returns
        -------
        tuple
            (H, p) where H is the parity check matrix and p is the error probabilities
        """
        dem = self.dem_manager.dem_xz

        if self.comparative_decoding:
            # Remove observables from DEM for comparative decoding
            dem = remove_obs_from_dem(dem)

        # Convert DEM to parity check matrix and probabilities
        H, _, p = dem_to_parity_check(dem)

        # Convert H to uint8 as required by ldpc.BpDecoder
        H = H.astype("uint8")

        return H, p

    def clear_cache(self):
        """Clear cached inputs to force recomputation on next decode."""
        self._cached_inputs = None

    def get_parity_check_info(self) -> Dict[str, Union[int, float]]:
        """
        Get information about the parity check matrix.

        Returns
        -------
        dict
            Dictionary containing matrix dimensions, density, and statistics
        """
        if self._cached_inputs is None:
            H, p = self._prepare_bp_inputs()
        else:
            H = self._cached_inputs["H"]
            p = self._cached_inputs["p"]

        return {
            "matrix_shape": H.shape,
            "num_checks": H.shape[0],
            "num_variables": H.shape[1],
            "density": H.nnz / (H.shape[0] * H.shape[1]),
            "avg_check_degree": H.sum(axis=1).mean(),
            "avg_variable_degree": H.sum(axis=0).mean(),
            "min_probability": p.min(),
            "max_probability": p.max(),
            "avg_probability": p.mean(),
        }
