//! Build the two matching stages from the original CSC matrices, without
//! serializing six intermediate Stim detector error models on the decode path.
use crate::model::{ColorInput, Compressed, Rows, StageInput};
use std::collections::HashMap;

pub type Geometry = (Vec<(i32, i32)>, Vec<Vec<usize>>, bool);

fn compressed(rows: impl Iterator<Item = Vec<usize>>) -> Compressed {
    let mut ptr = vec![0];
    let mut indices = Vec::new();
    for row in rows {
        indices.extend(row);
        ptr.push(indices.len());
    }
    (ptr, indices)
}

fn stage(
    edges: Vec<Vec<usize>>,
    sources: Vec<Vec<usize>>,
    probabilities: &[f64],
    order: &[usize],
) -> StageInput {
    let weights = order
        .iter()
        .map(|&i| ((1.0 - probabilities[i]) / probabilities[i]).ln())
        .collect();
    (
        compressed(order.iter().map(|&i| edges[i].clone())),
        weights,
        compressed(order.iter().map(|&i| sources[i].clone())),
    )
}

// As in DemDecomp, split mixed Pauli targets before removing a color.
// For coinciding target sets the last source wins in the first insertion slot.
fn mechanisms(h: &Rows, l: &Rows, coords: &[(i32, i32)], m: usize) -> Vec<(Vec<usize>, usize)> {
    let mut positions = HashMap::new();
    let mut result: Vec<(Vec<usize>, usize)> = vec![];
    for i in 0..m {
        let det = h.row(i);
        let mut add = |checks: Vec<usize>, obs: &[usize]| {
            let key = (checks.clone(), obs.to_vec());
            let pos = *positions.entry(key).or_insert_with(|| {
                result.push((checks, i));
                result.len() - 1
            });
            result[pos].1 = i;
        };
        if det.iter().any(|&j| coords[j].0 == 0) && det.iter().any(|&j| coords[j].0 == 2) {
            let (x, z) = det.iter().copied().partition(|&j| coords[j].0 == 0);
            add(x, &[]);
            add(z, l.row(i));
        } else {
            add(det.to_vec(), l.row(i));
        }
    }
    result
}

pub fn project(
    n: usize,
    o: usize,
    h: &Compressed,
    l: &Compressed,
    p: &[f64],
    (coords, local, remove): Geometry,
) -> Result<Vec<ColorInput>, String> {
    if coords.len() != n || local.len() != 3 {
        return Err("Missing detector coordinates".into());
    }
    let h = Rows::new(h.clone(), p.len(), n)?;
    let l = Rows::new(l.clone(), p.len(), o)?;
    let sources = mechanisms(&h, &l, &coords, p.len());
    let mut colors = Vec::new();
    for (color, detectors) in local.into_iter().enumerate() {
        let mut ids = HashMap::new();
        let mut first = Vec::new();
        let mut first_map: Vec<Vec<usize>> = Vec::new();
        let mut second = Vec::new();
        let mut second_map = Vec::new();
        let mut seen = vec![false; p.len()];
        for &(ref checks, source) in &sources {
            let (mut edge, restricted): (Vec<_>, Vec<_>) = checks
                .iter()
                .copied()
                .partition(|&i| coords[i].1 == color as i32);
            if remove
                && (restricted.len() > 2 || edge.len() + usize::from(!restricted.is_empty()) > 2)
            {
                continue;
            }
            if seen[source] {
                return Err("Multiple stage 2 columns for one original error".into());
            }
            seen[source] = true;
            if !restricted.is_empty() {
                let id = *ids.entry(restricted.clone()).or_insert_with(|| {
                    first.push(restricted);
                    first_map.push(Vec::new());
                    first.len() - 1
                });
                first_map[id].push(source);
                edge.push(n + id);
            }
            second.push(edge);
            second_map.push(vec![source]);
        }
        let probabilities = |map: &[Vec<usize>]| -> Vec<f64> {
            map.iter()
                .map(|vars| (1.0 - vars.iter().fold(1.0, |a, &i| a * (1.0 - 2.0 * p[i]))) * 0.5)
                .collect()
        };
        let p1 = probabilities(&first_map);
        let p2 = probabilities(&second_map);
        let natural: Vec<_> = (0..first.len()).collect();
        let mut order: Vec<_> = (0..second.len()).collect();
        order.sort_unstable_by(|&i, &j| p2[j].total_cmp(&p2[i]).then(j.cmp(&i)));
        colors.push((
            stage(first, first_map, &p1, &natural),
            stage(second, second_map, &p2, &order),
            detectors,
            order,
        ));
    }
    Ok(colors)
}
