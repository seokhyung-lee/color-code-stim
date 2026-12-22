"""
Belief Propagation + Concatenated Matching Decoder for Color Code

This module implements a composite decoder that combines belief propagation
pre-decoding with concatenated matching decoding. It moves the BP predecoding
logic from ColorCode into a dedicated decoder class for better modularity.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .base import BaseDecoder
from .bp_decoder import BPDecoder
from .concat_matching_decoder import ConcatMatchingDecoder
from ..dem_utils.dem_manager import DemManager


class BeliefConcatMatchingDecoder(BaseDecoder):
    """
    Composite decoder combining belief propagation pre-decoding with concatenated matching.

    This decoder implements the sophisticated workflow where belief propagation is used
    as a pre-decoding step to update DEM probabilities, followed by concatenated matching
    decoding using the updated probabilities. This approach can improve decoding performance
    by incorporating soft information from BP.

    Key Features:
    - BP pre-decoding with probability updates
    - Seamless integration with ConcatMatchingDecoder
    - Batch processing support
    - Full backward compatibility with existing parameters
    - Numerical stability with probability clipping

    Attributes
    ----------
    dem_manager : DemManager
        Manager for detector error models and decompositions
    circuit_type : str
        Type of circuit being decoded
    num_obs : int
        Number of observables
    comparative_decoding : bool
        Whether comparative decoding is enabled
    bp_decoder : BPDecoder
        Internal belief propagation decoder instance
    concat_decoder : ConcatMatchingDecoder
        Internal concatenated matching decoder instance
    """

    def __init__(
        self,
        dem_manager: DemManager,
        bp_cache_inputs: bool = True,
    ):
        """
        Initialize the belief concatenated matching decoder.

        Parameters
        ----------
        dem_manager : DemManager
            Manager providing access to decomposed DEMs and matrices
        bp_cache_inputs : bool, default True
            Whether to cache BP inputs for efficiency
        """
        self.dem_manager = dem_manager

        # Create internal decoder instances
        self.bp_decoder = BPDecoder(
            dem_manager=dem_manager,
            cache_inputs=bp_cache_inputs,
        )

        self.concat_decoder = ConcatMatchingDecoder(
            dem_manager=dem_manager,
        )

        self.circuit_type = dem_manager.circuit_type
        self.num_obs = dem_manager.circuit.num_observables
        self.comparative_decoding = dem_manager.comparative_decoding

        # Cache for BP inputs (for compatibility with existing code)
        self._bp_inputs: Dict[str, np.ndarray] = {}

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
        bp_prms: Optional[Dict] = None,
        erasure_matcher_predecoding: bool = False,
        partial_correction_by_predecoding: bool = False,
        full_output: bool = False,
        check_validity: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        """
        Decode detector outcomes using BP pre-decoding + concatenated MWPM decoding.

        This method first runs belief propagation to obtain soft information (log-likelihood
        ratios), converts these to probabilities, updates the DEM probabilities accordingly,
        and then runs concatenated matching decoding with the updated DEMs.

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
        bp_prms : dict, optional
            Parameters for the belief propagation decoder (e.g., max_iter).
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
        **kwargs
            Additional parameters for compatibility.

        Returns
        -------
        np.ndarray or tuple
            If full_output is False: predicted observables as bool array.
            If full_output is True: tuple of (predictions, extra_outputs_dict).
        """
        bp = self.bp_decoder._parameters(**(bp_prms or {}))
        self._bp_inputs = self.bp_decoder._cached_inputs or {}
        result = self.concat_decoder.decode(
            detector_outcomes,
            colors=colors,
            logical_value=logical_value,
            erasure_matcher_predecoding=erasure_matcher_predecoding,
            partial_correction_by_predecoding=partial_correction_by_predecoding,
            full_output=full_output,
            check_validity=check_validity,
            verbose=verbose,
            _bp=bp,
        )
        if np.ndim(detector_outcomes) == 1 and self.num_obs > 1:
            if full_output:
                return result[0].ravel(), result[1]
            return result.ravel()
        return result

    def get_bp_decoder(self) -> BPDecoder:
        """Get access to the internal BP decoder."""
        return self.bp_decoder

    def get_concat_decoder(self) -> ConcatMatchingDecoder:
        """Get access to the internal concatenated matching decoder."""
        return self.concat_decoder
