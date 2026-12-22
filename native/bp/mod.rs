//! Single-owner wrapper around the ldpc 2.4.1 syndrome decoder.

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

unsafe extern "C" {
    fn ccs_bp_new(
        checks: c_int,
        bits: c_int,
        indptr: *const usize,
        indices: *const usize,
        probabilities: *const f64,
        iterations: c_int,
        method: c_int,
        schedule: c_int,
        scale: f64,
    ) -> *mut c_void;
    fn ccs_bp_decode(
        handle: *mut c_void,
        input: *const u8,
        prediction: *mut u8,
        llrs: *mut f64,
    ) -> c_int;
    fn ccs_bp_free(handle: *mut c_void);
}

/// Owns the sparse parity-check matrix, decoder and per-shot scratch space.
pub struct Bp {
    handle: NonNull<c_void>,
    checks: usize,
    bits: usize,
}

// SAFETY: No borrowed data or thread-affine resources, and decode requires &mut self.
unsafe impl Send for Bp {}

impl Drop for Bp {
    fn drop(&mut self) {
        // SAFETY: The handle returned by ccs_bp_new has exactly one owner.
        unsafe { ccs_bp_free(self.handle.as_ptr()) }
    }
}

impl Bp {
    /// Construct from binary CSR coordinates and the error probability of each bit.
    /// The project defaults are 10 iterations, product_sum, parallel and scale 1.0.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_checks: usize,
        indptr: &[usize],
        indices: &[usize],
        probabilities: &[f64],
        max_iter: usize,
        method: &str,
        schedule: &str,
        scale: f64,
    ) -> Result<Self, String> {
        let bits = probabilities.len();
        // ldpc uses signed int for the storage pool and stores degrees as -100 - d.
        let storage = n_checks.saturating_add(bits).saturating_add(indices.len());
        if storage > c_int::MAX as usize - 100 || max_iter >= c_int::MAX as usize {
            return Err("BP matrix or iteration count exceeds ldpc's signed int limits".into());
        }
        if indptr.len() != n_checks + 1
            || indptr[0] != 0
            || indptr[n_checks] != indices.len()
            || indptr.windows(2).any(|w| w[0] > w[1])
            || indices.iter().any(|&col| col >= bits)
        {
            return Err("Invalid BP parity-check CSR coordinates".into());
        }
        if probabilities.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err("BP channel probabilities must be in [0, 1]".into());
        }
        // BpDecoder defaults to automatic input type, ambiguous for a square matrix.
        if n_checks == bits {
            return Err("Please specify the input vector type for a square BP matrix".into());
        }
        let iterations = if max_iter == 0 { bits } else { max_iter };
        let method = match method.to_ascii_lowercase().as_str() {
            "prod_sum" | "product_sum" | "ps" | "0" | "prod sum" => 0,
            "min_sum" | "minimum_sum" | "ms" | "1" | "minimum sum" | "min sum" => 1,
            _ => return Err(format!("BP method '{method}' is invalid.")),
        };
        // The Python schedule numbers for parallel and serial are reversed in C++.
        let schedule = match schedule.to_ascii_lowercase().as_str() {
            "parallel" | "p" | "0" => 1,
            "serial" | "s" | "1" => 0,
            "serial_relative" | "sr" | "2" => 2,
            _ => return Err(format!("The BP schedule method '{schedule}' is invalid.")),
        };

        // SAFETY: Dimensions and CSR bounds were checked. The constructor copies
        // the input data synchronously and returns null on any C++ exception.
        let handle = unsafe {
            ccs_bp_new(
                n_checks as c_int,
                bits as c_int,
                indptr.as_ptr(),
                indices.as_ptr(),
                probabilities.as_ptr(),
                iterations as c_int,
                method,
                schedule,
                scale,
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or("Failed to construct the ldpc BP decoder")?,
            checks: n_checks,
            bits,
        })
    }

    /// Decode one syndrome as a fresh BpDecoder would, returning its convergence flag.
    pub fn decode(
        &mut self,
        syndrome: &[u8],
        prediction: &mut [u8],
        llrs: &mut [f64],
    ) -> Result<bool, String> {
        if syndrome.len() != self.checks || prediction.len() != self.bits || llrs.len() != self.bits
        {
            return Err(format!(
                "BP expects {} syndrome entries and {} predictions and LLRs",
                self.checks, self.bits
            ));
        }
        if syndrome.iter().any(|&x| x > 1) {
            return Err("BP syndrome must be binary".into());
        }
        if syndrome.iter().all(|&x| x == 0) {
            // Cython skips BP entirely here, leaving a new decoder's LLRs at zero.
            prediction.fill(0);
            llrs.fill(0.0);
            return Ok(true);
        }
        // SAFETY: Exclusive handle, checked dimensions, disjoint buffers, no
        // pointers retained after the call. The bridge catches C++ exceptions.
        match unsafe {
            ccs_bp_decode(
                self.handle.as_ptr(),
                syndrome.as_ptr(),
                prediction.as_mut_ptr(),
                llrs.as_mut_ptr(),
            )
        } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("ldpc BP decoding failed".into()),
        }
    }
}

#[cfg(test)]
mod tests;
