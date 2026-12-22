//! Batch execution: the only per-shot solver calls are native.
use crate::bp::Bp;
use crate::model::{ColorInput, Compressed, Graphs, Projection, Rows};

pub struct Decoder {
    pub detectors: usize,
    pub observables: usize,
    pub comparative: bool,
    checks: Rows,
    logical: Rows,
    odds: Vec<f64>,
    projections: Vec<Projection>,
}

pub struct Options {
    pub colors: Vec<usize>,
    pub classes: Vec<Vec<u8>>,
    pub erasure: bool,
    pub partial: bool,
    pub detailed: bool,
    pub validate: bool,
}

#[derive(Default)]
pub struct Output {
    pub predictions: Vec<u8>,
    pub colors: Vec<i64>,
    pub weights: Vec<f64>,
    pub gaps: Vec<f64>,
    pub errors: Vec<u8>,
    pub valid: Vec<u8>,
    pub successes: Vec<u8>,
    pub pre_errors: Vec<u8>,
    pub pre_obs: Vec<u8>,
}

struct Candidate {
    ids: Vec<usize>,
    class: usize,
    color: usize,
    weight: f64,
    gap: f64,
}

impl Candidate {
    fn empty() -> Self {
        Self {
            ids: Vec::new(),
            class: 0,
            color: 0,
            weight: f64::INFINITY,
            gap: -1.0,
        }
    }
}

struct Scratch {
    stage1: Vec<Vec<u8>>,
    stage2: Vec<Vec<u8>>,
    events: Vec<u64>,
    syndrome: Vec<u8>,
    logical: Vec<u8>,
    counts: Vec<u8>,
    intersection: Vec<usize>,
    winner: Candidate,
    pre: Candidate,
}

impl Decoder {
    pub fn new(
        n: usize,
        o: usize,
        comparative: bool,
        checks: Compressed,
        logical: Compressed,
        odds: Vec<f64>,
        colors: Vec<ColorInput>,
    ) -> Result<Self, String> {
        if n == 0 || o == 0 || (comparative && o > n) || colors.len() != 3 {
            return Err("Invalid decoder dimensions".into());
        }
        let m = odds.len();
        let projections = colors
            .into_iter()
            .map(|c| Projection::new(c, n, m))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            detectors: n,
            observables: o,
            comparative,
            checks: Rows::new(checks, m, n)?,
            logical: Rows::new(logical, m, o)?,
            odds,
            projections,
        })
    }

    fn physical(&self) -> usize {
        self.detectors
            - if self.comparative {
                self.observables
            } else {
                0
            }
    }

    fn workspace(&self, opts: &Options) -> Scratch {
        let mut stage1 = Vec::new();
        for _ in &opts.classes {
            for &c in &opts.colors {
                stage1.push(vec![0; self.projections[c].sizes().0]);
            }
        }
        Scratch {
            stage1,
            stage2: self
                .projections
                .iter()
                .map(|p| vec![0; p.sizes().1])
                .collect(),
            events: Vec::with_capacity(self.detectors),
            syndrome: vec![0; self.detectors],
            logical: vec![0; self.observables],
            counts: vec![0; self.odds.len()],
            intersection: Vec::new(),
            winner: Candidate::empty(),
            pre: Candidate::empty(),
        }
    }

    fn parity(&self, ids: &[usize], syndrome: &mut [u8], obs: &mut [u8]) {
        syndrome.fill(0);
        obs.fill(0);
        for &i in ids {
            self.checks.toggle(i, syndrome);
            self.logical.toggle(i, obs);
        }
    }

    fn first(
        &mut self,
        opts: &Options,
        det: &[u8],
        work: &mut Scratch,
        dynamic: &mut [Graphs],
    ) -> Result<(), String> {
        let physical = self.physical();
        work.syndrome.copy_from_slice(det);
        for (k, class) in opts.classes.iter().enumerate() {
            if self.comparative {
                work.syndrome[self.physical()..].copy_from_slice(class);
            }
            for (j, &c) in opts.colors.iter().enumerate() {
                let p = &mut self.projections[c];
                // If the restricted graph drops every class bit its solution is shared.
                if k > 0 && p.active.last().is_none_or(|&i| i < physical) {
                    let (initial, current) = work.stage1.split_at_mut(k * opts.colors.len());
                    current[j].copy_from_slice(&initial[j]);
                    continue;
                }
                let g = if dynamic.is_empty() {
                    p.fixed.as_mut().unwrap()
                } else {
                    &mut dynamic[j]
                };
                work.events.clear();
                work.events.extend(
                    p.active
                        .iter()
                        .enumerate()
                        .filter(|(_, i)| work.syndrome[**i] != 0)
                        .map(|(i, _)| i as u64),
                );
                let edges = &mut work.stage1[k * opts.colors.len() + j];
                g.first.decode(&work.events, edges)?;
            }
        }
        Ok(())
    }

    fn erasure(&self, opts: &Options, det: &[u8], work: &mut Scratch, contiguous: bool) -> bool {
        let mut success = false;
        work.pre.weight = f64::INFINITY;
        for (k, class) in opts.classes.iter().enumerate() {
            work.counts.fill(0);
            work.intersection.clear();
            for (j, &c) in opts.colors.iter().enumerate() {
                let edges = &work.stage1[k * opts.colors.len() + j];
                let errors = &self.projections[c].first.errors;
                for (i, &picked) in edges.iter().enumerate() {
                    if picked != 0 {
                        for &id in errors.row(i) {
                            if work.counts[id] != 7 {
                                work.counts[id] |= 1 << c;
                                if work.counts[id] == 7 {
                                    work.intersection.push(id);
                                }
                            }
                        }
                    }
                }
            }
            work.intersection.sort_unstable();
            self.parity(&work.intersection, &mut work.syndrome, &mut work.logical);
            // Keep the original erasure acceptance rule including the class bits.
            let valid = work.syndrome == det && &work.logical == class;
            // The sparse-to-dense reference is column-major. Only a single
            // row has a contiguous reduction axis (BP invokes one row at a time).
            let weight = if contiguous {
                erasure_weight(&self.odds, &work.intersection, 0, self.odds.len())
            } else {
                work.intersection.iter().map(|&i| self.odds[i]).sum()
            };
            if (valid && !success) || (valid == success && (k == 0 || weight < work.pre.weight)) {
                work.pre.ids.clone_from(&work.intersection);
                work.pre.weight = weight;
                work.pre.class = k;
                success = valid;
            }
        }
        success
    }

    fn second(
        &mut self,
        opts: &Options,
        det: &[u8],
        work: &mut Scratch,
        dynamic: &mut [Graphs],
    ) -> Result<(), String> {
        let best = &mut work.winner;
        best.ids.clear();
        best.weight = f64::INFINITY;
        let mut next = f64::INFINITY;
        work.syndrome.copy_from_slice(det);
        for (k, class) in opts.classes.iter().enumerate() {
            if self.comparative {
                work.syndrome[self.physical()..].copy_from_slice(class);
            }
            let mut class_min = f64::INFINITY;
            for (j, &c) in opts.colors.iter().enumerate() {
                let p = &mut self.projections[c];
                let g = if dynamic.is_empty() {
                    p.fixed.as_mut().unwrap()
                } else {
                    &mut dynamic[j]
                };
                let stage1 = &work.stage1[k * opts.colors.len() + j];
                work.events.clear();
                work.events.extend(
                    p.local
                        .iter()
                        .filter(|&&i| work.syndrome[i] != 0)
                        .map(|&i| i as u64),
                );
                work.events.extend(
                    stage1
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v != 0)
                        .map(|(i, _)| (self.detectors + i) as u64),
                );
                let edges: &mut [u8] = if g.track {
                    &mut work.stage2[c]
                } else {
                    &mut []
                };
                let weight = g.second.as_mut().unwrap().decode(&work.events, edges)?;
                class_min = class_min.min(weight);
                // Strict comparison preserves class-major, caller-color tie order.
                if weight < best.weight {
                    if k != best.class {
                        next = best.weight;
                    }
                    best.class = k;
                    best.color = c;
                    best.weight = weight;
                    best.ids.clear();
                    if !self.comparative || opts.detailed || opts.validate {
                        for (i, &picked) in edges.iter().enumerate() {
                            if picked != 0 {
                                best.ids.extend_from_slice(p.second.errors.row(g.column(i)));
                            }
                        }
                    }
                }
            }
            if best.class != k {
                next = next.min(class_min);
            }
        }
        if opts.classes.len() > 1 {
            best.gap = next - best.weight;
        }
        Ok(())
    }

    pub fn run(
        &mut self,
        input: &[u8],
        opts: &Options,
        mut bp: Option<Bp>,
    ) -> Result<Output, String> {
        if input.len() % self.detectors != 0
            || opts.colors.is_empty()
            || opts.colors.iter().any(|&c| c >= 3)
            || opts.classes.is_empty()
            || opts.classes.iter().any(|c| c.len() != self.observables)
            || (opts.erasure
                && (!self.comparative
                    || opts.classes.len() < 2
                    || !(0..3).all(|c| opts.colors.contains(&c))))
        {
            return Err("Invalid detector batch, color selection or logical classes".into());
        }
        let track = !self.comparative || opts.detailed || opts.validate;
        if bp.is_none() || opts.partial {
            for &c in &opts.colors {
                self.projections[c].prepare(track)?;
            }
        }
        let m = self.odds.len();
        let shots = input.len() / self.detectors;
        let mut out = Output {
            predictions: Vec::with_capacity(shots * self.observables),
            ..Output::default()
        };
        if opts.detailed {
            out.errors = vec![0; shots * m];
            if opts.erasure {
                out.pre_errors = vec![0; shots * m];
            }
        }
        let mut work = self.workspace(opts);
        let mut posterior = vec![0.; m];
        let mut bits = vec![0; m];
        let mut residual = vec![0; self.detectors];
        let mut obs_delta = vec![0; self.observables];
        let mut dynamic = Vec::new();
        for (shot, det) in input.chunks_exact(self.detectors).enumerate() {
            if let Some(b) = &mut bp {
                b.decode(&det[..self.physical()], &mut bits, &mut posterior)?;
                for p in &mut posterior {
                    *p = (1.0 / (1.0 + p.exp())).clamp(1e-14, 1.0 - 1e-14);
                }
                dynamic.clear();
                for &c in &opts.colors {
                    dynamic.push(self.projections[c].reweight(&posterior, track, !opts.partial)?);
                }
            }
            self.first(opts, det, &mut work, &mut dynamic)?;
            let success =
                opts.erasure && self.erasure(opts, det, &mut work, bp.is_some() || shots == 1);
            if opts.erasure && opts.detailed {
                out.successes.push(u8::from(success));
                out.pre_obs.extend_from_slice(&opts.classes[work.pre.class]);
                for &i in &work.pre.ids {
                    out.pre_errors[shot * m + i] = 1;
                }
            }
            let restore = !success && opts.partial;
            if restore {
                self.parity(&work.pre.ids, &mut residual, &mut obs_delta);
                for (x, &y) in residual.iter_mut().zip(det) {
                    *x ^= y;
                }
                // The Python reference decodes the residual with nominal weights.
                self.first(opts, &residual, &mut work, &mut [])?;
                self.second(opts, &residual, &mut work, &mut [])?;
            } else if !success {
                self.second(opts, det, &mut work, &mut dynamic)?;
            }
            let winner = if success { &work.pre } else { &work.winner };
            if self.comparative {
                work.logical.copy_from_slice(&opts.classes[winner.class]);
            } else {
                work.logical.fill(0);
                for &i in &winner.ids {
                    self.logical.toggle(i, &mut work.logical);
                }
            }
            if restore {
                for (v, &x) in work.logical.iter_mut().zip(&obs_delta) {
                    *v ^= x;
                }
            }
            out.predictions.extend_from_slice(&work.logical);
            if opts.detailed {
                out.colors
                    .push(if success { -1 } else { winner.color as i64 });
                out.weights.push(winner.weight);
                out.gaps.push(winner.gap);
                for &i in &winner.ids {
                    out.errors[shot * m + i] ^= 1;
                }
                if restore {
                    for &i in &work.pre.ids {
                        out.errors[shot * m + i] ^= 1;
                    }
                }
            }
            if opts.validate {
                self.parity(&winner.ids, &mut work.syndrome, &mut work.logical);
                if restore {
                    for &i in &work.pre.ids {
                        self.checks.toggle(i, &mut work.syndrome);
                        self.logical.toggle(i, &mut work.logical);
                    }
                }
                let valid = work.syndrome[..self.physical()] == det[..self.physical()]
                    && work.logical == out.predictions[shot * self.observables..];
                out.valid.push(u8::from(valid));
            }
        }
        Ok(out)
    }
}

// The reference sums a dense float64 row with zeros at unselected positions.
// Follow its pairwise partitions and eight accumulation lanes, skipping empty
// subtrees. A one-ulp change can break a tie between two erasure candidates.
fn erasure_weight(odds: &[f64], selected: &[usize], start: usize, len: usize) -> f64 {
    if selected.len() <= 2 || len < 8 {
        return selected.iter().map(|&i| odds[i]).sum();
    }
    if len > 128 {
        let left = (len / 2) & !7;
        let mid = selected.partition_point(|&i| i < start + left);
        return erasure_weight(odds, &selected[..mid], start, left)
            + erasure_weight(odds, &selected[mid..], start + left, len - left);
    }
    let mut lanes = [0.0; 8];
    let limit = start + (len & !7);
    let split = selected.partition_point(|&i| i < limit);
    for &i in &selected[..split] {
        lanes[(i - start) % 8] += odds[i];
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let total = ((a + b) + (c + d)) + ((e + f) + (g + h));
    selected[split..].iter().fold(total, |w, &i| w + odds[i])
}

#[cfg(test)]
mod tests {
    use super::erasure_weight;

    #[test]
    fn erasure_sum_keeps_zero_positions_in_the_reduction_order() {
        let mut weights = vec![0.0; 855];
        let ids = [280, 391, 473, 479];
        weights[280] = 1.0;
        weights[391] = 1.0;
        weights[473] = f64::EPSILON;
        weights[479] = f64::EPSILON;
        assert_eq!(
            erasure_weight(&weights, &ids, 0, weights.len()),
            2.0 + 2.0 * f64::EPSILON
        );
    }
}
