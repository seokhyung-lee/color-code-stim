//! Sparse, shot-independent projections and their matching graphs.
use crate::matching::Graph;

pub type Compressed = (Vec<usize>, Vec<usize>);
// Check matrix in CSC order, log odds, and original error IDs per column (CSR).
pub type StageInput = (Compressed, Vec<f64>, Compressed);
pub type ColorInput = (StageInput, StageInput, Vec<usize>, Vec<usize>);

pub struct Rows {
    offsets: Vec<usize>,
    indices: Vec<usize>,
}

impl Rows {
    pub fn new((offsets, indices): Compressed, count: usize, bound: usize) -> Result<Self, String> {
        if offsets.len() != count + 1
            || offsets[0] != 0
            || offsets[count] != indices.len()
            || offsets.windows(2).any(|p| p[0] > p[1])
            || indices.iter().any(|&i| i >= bound)
        {
            return Err("Invalid compressed matrix dimensions or indices".into());
        }
        Ok(Self { offsets, indices })
    }
    pub fn row(&self, i: usize) -> &[usize] {
        &self.indices[self.offsets[i]..self.offsets[i + 1]]
    }
    pub fn toggle(&self, i: usize, values: &mut [u8]) {
        for &j in self.row(i) {
            values[j] ^= 1;
        }
    }
}

pub struct Topology {
    nodes: usize,
    columns: Vec<[i32; 2]>,
    weights: Vec<f64>,
    pub errors: Rows,
}

impl Topology {
    fn new(
        (matrix, weights, map): StageInput,
        n: usize,
        n_errors: usize,
        compress: bool,
    ) -> Result<(Self, Vec<usize>), String> {
        let m = weights.len();
        let h = Rows::new(matrix, m, n)?;
        let errors = Rows::new(map, m, n_errors)?;
        let mut keep = vec![!compress; n];
        for &j in &h.indices {
            keep[j] = true;
        }
        let rows: Vec<_> = (0..n).filter(|&i| keep[i]).collect();
        let mut ids = vec![-1; n];
        for (i, &j) in rows.iter().enumerate() {
            ids[j] = i.try_into().map_err(|_| "Too many checks")?;
        }
        let mut columns = vec![[-1, -1]; m];
        for (i, col) in columns.iter_mut().enumerate() {
            if h.row(i).len() > 2 {
                return Err("Matching requires at most two checks per column".into());
            }
            for (slot, &j) in col.iter_mut().zip(h.row(i)) {
                *slot = ids[j];
            }
        }
        Ok((
            Self {
                nodes: rows.len(),
                columns,
                weights,
                errors,
            },
            rows,
        ))
    }

    fn graph(&self, track: bool) -> Result<Graph, String> {
        Graph::new(self.nodes, &self.columns, &self.weights, track)
    }

    // DemDecomp partitions original error IDs. A restricted edge fires for
    // odd parity of its sources; every monochromatic edge has a single source.
    fn probabilities(&self, posterior: &[f64]) -> Vec<f64> {
        (0..self.columns.len())
            .map(|j| {
                let parity = self
                    .errors
                    .row(j)
                    .iter()
                    .fold(1.0, |a, &i| a * (1.0 - 2.0 * posterior[i]));
                (1.0 - parity) * 0.5
            })
            .collect()
    }
}

pub struct Graphs {
    pub first: Graph,
    pub second: Option<Graph>,
    pub track: bool,
    // The identity permutation is represented by an empty vector.
    order: Vec<usize>,
}

impl Graphs {
    pub fn column(&self, i: usize) -> usize {
        if self.order.is_empty() {
            i
        } else {
            self.order[i]
        }
    }
}

pub struct Projection {
    pub first: Topology,
    pub second: Topology,
    pub active: Vec<usize>,
    pub local: Vec<usize>,
    pub fixed: Option<Graphs>,
    symbolic_order: Vec<usize>,
}

fn log_odds(p: f64) -> f64 {
    ((1.0 - p) / p).ln()
}

impl Projection {
    pub fn new(
        (first, second, mut local, symbolic_order): ColorInput,
        n: usize,
        m: usize,
    ) -> Result<Self, String> {
        let (first, active) = Topology::new(first, n, m, true)?;
        let (second, _) = Topology::new(second, n + first.columns.len(), m, false)?;
        if symbolic_order.len() != second.columns.len() || local.iter().any(|&i| i >= n) {
            return Err("Inconsistent detector or column mapping".into());
        }
        local.sort_unstable();
        local.dedup();
        Ok(Self {
            first,
            second,
            local,
            active,
            symbolic_order,
            fixed: None,
        })
    }

    pub fn sizes(&self) -> (usize, usize) {
        (self.first.columns.len(), self.second.columns.len())
    }

    pub fn prepare(&mut self, track: bool) -> Result<(), String> {
        if self.fixed.is_none() {
            self.fixed = Some(Graphs {
                first: self.first.graph(true)?,
                second: None,
                track,
                order: vec![],
            });
        }
        let g = self.fixed.as_mut().unwrap();
        if g.second.is_none() || (track && !g.track) {
            g.second = Some(self.second.graph(track)?);
            g.track = track;
        }
        Ok(())
    }

    pub fn reweight(
        &self,
        posterior: &[f64],
        track: bool,
        need_second: bool,
    ) -> Result<Graphs, String> {
        let mut weights = self.first.probabilities(posterior);
        for w in &mut weights {
            *w = log_odds(*w);
        }
        let first = Graph::new(self.first.nodes, &self.first.columns, &weights, true)?;
        let mut g = Graphs {
            first,
            second: None,
            track,
            order: Vec::new(),
        };
        if need_second {
            let p = self.second.probabilities(posterior);
            g.order = (0..p.len()).collect();
            // Reverse stable argsort, with ties in reverse *symbolic* order.
            g.order.sort_unstable_by(|&i, &j| {
                p[j].total_cmp(&p[i])
                    .then_with(|| self.symbolic_order[j].cmp(&self.symbolic_order[i]))
            });
            let columns: Vec<_> = g.order.iter().map(|&i| self.second.columns[i]).collect();
            let weights: Vec<_> = g.order.iter().map(|&i| log_odds(p[i])).collect();
            g.second = Some(Graph::new(self.second.nodes, &columns, &weights, track)?);
        }
        Ok(g)
    }
}
