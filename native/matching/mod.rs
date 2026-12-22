//! Owned, reusable sparse-blossom graph with PyMatching's check-matrix conventions.

use std::ffi::{c_char, c_void, CStr};
use std::ptr::NonNull;

unsafe extern "C" {
    fn ccs_matching_new(
        nodes: usize,
        count: usize,
        columns: *const [i32; 2],
        weights: *const f64,
        track: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn ccs_matching_decode(
        solver: *mut c_void,
        events: *const u64,
        count: usize,
        out: *mut u8,
        weight: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn ccs_matching_free(solver: *mut c_void);
}

fn message(error: &[u8]) -> String {
    CStr::from_bytes_until_nul(error)
        .expect("C++ error buffer must be null-terminated")
        .to_string_lossy()
        .into_owned()
}

fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

#[derive(Debug)]
pub struct Graph {
    solver: NonNull<c_void>,
    component: Vec<usize>,
    parity: Vec<u8>,
    output_len: usize,
}

// SAFETY: Each graph owns its solver and scratch space. No thread-local state
// or Python objects are used, and decoding requires exclusive access.
unsafe impl Send for Graph {}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: Only new() creates this handle, which is never cloned.
        unsafe { ccs_matching_free(self.solver.as_ptr()) };
    }
}

impl Graph {
    /// Use `[a, b]` for an edge (a < b), `[a, -1]` for a boundary, `[-1, -1]` for an empty column.
    pub fn new(
        n_nodes: usize,
        columns: &[[i32; 2]],
        weights: &[f64],
        track: bool,
    ) -> Result<Self, String> {
        if columns.len() != weights.len() {
            return Err("Expected one weight per matching column".into());
        }
        if n_nodes > i32::MAX as usize {
            return Err("Too many matching nodes".into());
        }
        // PyMatching 2.4.0's no-solution reset explicitly destroys two arenas.
        // Keep impossible shots out of this path so the solver remains reusable.
        let mut component: Vec<_> = (0..=n_nodes).collect();
        for &[a, b] in columns {
            if [a, b] == [-1, -1] {
                continue;
            }
            if a < 0 || a as usize >= n_nodes || (b != -1 && (b <= a || b as usize >= n_nodes)) {
                return Err(format!(
                    "Invalid matching column [{a}, {b}] for {n_nodes} nodes"
                ));
            }
            let left = root(&mut component, a as usize);
            let right = root(&mut component, if b == -1 { n_nodes } else { b as usize });
            // The highest index is the boundary, so its component always keeps that ID.
            component[left.min(right)] = left.max(right);
        }
        for i in (0..n_nodes).rev() {
            component[i] = component[component[i]];
        }
        component.pop();
        let parity = vec![0; n_nodes];
        let mut error = [0u8; 256];
        // SAFETY: The two equal-length arrays are borrowed only during construction.
        // The C++ constructor copies their contents and returns sole ownership.
        let ptr = unsafe {
            ccs_matching_new(
                n_nodes,
                columns.len(),
                columns.as_ptr(),
                weights.as_ptr(),
                track,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        Ok(Self {
            solver: NonNull::new(ptr).ok_or_else(|| message(&error))?,
            component,
            parity,
            output_len: if track { columns.len() } else { 0 },
        })
    }

    /// Return the normalized weight and replace out with one bit per tracked column.
    pub fn decode(&mut self, events: &[u64], out: &mut [u8]) -> Result<f64, String> {
        if out.len() != self.output_len {
            return Err(format!(
                "Expected {} matching output bytes",
                self.output_len
            ));
        }
        // Count odd components without a boundary, touching only the active nodes.
        let mut odd = 0;
        for &node in events {
            if node >= self.component.len() as u64 {
                self.parity.fill(0);
                return Err("Detection event outside matching graph".into());
            }
            let id = self.component[node as usize];
            if id < self.parity.len() {
                self.parity[id] ^= 1;
                odd += if self.parity[id] == 1 { 1 } else { -1 };
            }
        }
        if odd != 0 {
            self.parity.fill(0);
            return Err(
                "No perfect matching could be found. Odd parity in a component without a boundary."
                    .into(),
            );
        }
        out.fill(0);
        let mut weight = 0.0;
        let mut error = [0u8; 256];
        // SAFETY: The solver is exclusively borrowed. C++ copies the events and
        // XORs at most output_len bytes, skipping output entirely for zero IDs.
        let ok = unsafe {
            ccs_matching_decode(
                self.solver.as_ptr(),
                events.as_ptr(),
                events.len(),
                out.as_mut_ptr(),
                &mut weight,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if ok {
            Ok(weight)
        } else {
            Err(message(&error))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Graph;

    #[test]
    fn boundary_parallel_columns_and_reused_output() {
        let columns = [[0, 1], [0, 1], [0, 1], [0, -1], [1, -1], [-1, -1]];
        let mut graph = Graph::new(2, &columns, &[3., 1., 1., 2., 4., -5.], true).unwrap();
        let mut out = [255; 6];
        assert_eq!(graph.decode(&[1, 0], &mut out).unwrap(), 1.);
        assert_eq!(out, [0, 1, 0, 0, 0, 0]);
        assert_eq!(graph.decode(&[1], &mut out).unwrap(), 3.);
        assert_eq!(out, [0, 1, 0, 1, 0, 0]);
        assert_eq!(graph.decode(&[], &mut out).unwrap(), 0.);
        assert_eq!(out, [0; 6]);
    }

    #[test]
    fn negative_weight_above_mask_limit_and_weight_only() {
        for m in [64, 65] {
            let mut columns = vec![[-1, -1]; m];
            let mut weights = vec![0.; m];
            columns[0] = [0, -1];
            columns[m - 1] = [1, -1];
            weights[0] = 0.75;
            weights[m - 1] = -1.5;
            let mut graph = Graph::new(2, &columns, &weights, true).unwrap();
            let mut fast = Graph::new(2, &columns, &weights, false).unwrap();
            let mut out = vec![255; m];
            let weight = graph.decode(&[1], &mut out).unwrap();
            assert_eq!(weight, -1.5);
            assert_eq!(out[m - 1], 1);
            assert!(out[..m - 1].iter().all(|&b| b == 0));
            assert_eq!(fast.decode(&[1], &mut []).unwrap(), weight);
            assert_eq!(graph.decode(&[], &mut out).unwrap(), 0.);
            assert_eq!(out, vec![0; m]);
        }
    }

    #[test]
    fn failed_shots_do_not_corrupt_other_components_or_later_shots() {
        let mut graph = Graph::new(5, &[[0, 1], [2, 3], [4, -1]], &[1.; 3], true).unwrap();
        let mut out = [0; 3];
        assert!(graph.decode(&[0, 2], &mut out).is_err());
        assert!(graph.decode(&[0, 5], &mut out).is_err());
        assert!(graph.decode(&[4, 4], &mut out).is_err());
        assert!(graph.decode(&[0, 1], &mut []).is_err());
        assert_eq!(graph.decode(&[0, 1, 4], &mut out).unwrap(), 2.);
        assert_eq!(out, [1, 0, 1]);
    }

    #[test]
    fn invalid_graph_inputs_are_rejected() {
        assert!(Graph::new(1, &[[0, 1]], &[1.], true).is_err());
        assert!(Graph::new(1, &[[0, -1]], &[], true).is_err());
        for w in [f64::NAN, f64::INFINITY, 16777216., 1e-310] {
            assert!(Graph::new(1, &[[0, -1]], &[w], true).is_err());
        }
    }
}
