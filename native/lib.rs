//! The Python boundary owns arrays and solver lifetimes. No Python calls in a shot loop.
mod bp;
mod decoder;
mod matching;
mod model;
mod project;

use bp::Bp;
use decoder::{Decoder, Options};
use model::{ColorInput, Compressed};
use numpy::IntoPyArray;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::sync::Mutex;

type Channel = (usize, Compressed, Vec<f64>);
type Settings = (usize, String, String, f64);

fn decoder_bp(
    (checks, (ptr, idx), p): &Channel,
    (limit, method, schedule, scale): Settings,
) -> Result<Bp, String> {
    Bp::new(*checks, ptr, idx, p, limit, &method, &schedule, scale)
}

#[pyfunction]
fn bp_batch<'py>(
    py: Python<'py>,
    input: &[u8],
    channel: Channel,
    settings: Settings,
) -> PyResult<Bound<'py, PyDict>> {
    let n = channel.0;
    if n == 0 || input.len() % n != 0 {
        return Err(PyValueError::new_err("Invalid BP detector count"));
    }
    let m = channel.2.len();
    let count = input.len() / n;
    let mut bp = decoder_bp(&channel, settings).map_err(PyValueError::new_err)?;
    let mut errors = vec![0; count * m];
    let mut llrs = vec![0.; count * m];
    let mut converged = Vec::with_capacity(count);
    py.detach(|| -> Result<(), String> {
        for (i, row) in input.chunks_exact(n).enumerate() {
            let range = i * m..(i + 1) * m;
            converged.push(u8::from(bp.decode(
                row,
                &mut errors[range.clone()],
                &mut llrs[range],
            )?));
        }
        Ok(())
    })
    .map_err(PyValueError::new_err)?;
    let ret = PyDict::new(py);
    ret.set_item("errors", errors.into_pyarray(py))?;
    ret.set_item("llrs", llrs.into_pyarray(py))?;
    ret.set_item("converged", converged.into_pyarray(py))?;
    Ok(ret)
}

#[pyclass(frozen, module = "color_code_stim._native")]
struct BatchDecoder {
    inner: Mutex<Decoder>,
}

#[pymethods]
impl BatchDecoder {
    #[new]
    fn new(
        n: usize,
        o: usize,
        comparative: bool,
        checks: Compressed,
        logical: Compressed,
        odds: Vec<f64>,
        colors: Vec<ColorInput>,
    ) -> PyResult<Self> {
        let model = Decoder::new(n, o, comparative, checks, logical, odds, colors)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_dem(
        n: usize,
        o: usize,
        comparative: bool,
        checks: Compressed,
        logical: Compressed,
        odds: Vec<f64>,
        probabilities: Vec<f64>,
        geometry: project::Geometry,
    ) -> PyResult<Self> {
        let colors = project::project(n, o, &checks, &logical, &probabilities, geometry)
            .map_err(PyValueError::new_err)?;
        Self::new(n, o, comparative, checks, logical, odds, colors)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        input: &[u8],
        colors: Vec<usize>,
        classes: Vec<Vec<u8>>,
        erasure: bool,
        partial: bool,
        detailed: bool,
        validate: bool,
        bp: Option<(Channel, Settings)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = Options {
            colors,
            classes,
            erasure,
            partial: erasure && partial,
            detailed,
            validate,
        };
        let result = py.detach(|| {
            let bp = bp
                .map(|(data, settings)| decoder_bp(&data, settings))
                .transpose()
                .map_err(PyValueError::new_err)?;
            let mut model = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Decoder lock poisoned"))?;
            model.run(input, &opts, bp).map_err(PyValueError::new_err)
        })?;
        let ret = PyDict::new(py);
        ret.set_item("predictions", result.predictions.into_pyarray(py))?;
        if detailed {
            ret.set_item("best_colors", result.colors.into_pyarray(py))?;
            ret.set_item("error_preds", result.errors.into_pyarray(py))?;
            ret.set_item("weights", result.weights.into_pyarray(py))?;
            if opts.classes.len() > 1 {
                ret.set_item("logical_gaps", result.gaps.into_pyarray(py))?;
            }
            if erasure {
                ret.set_item("erasure_matcher_success", result.successes.into_pyarray(py))?;
                ret.set_item(
                    "predecoding_error_preds",
                    result.pre_errors.into_pyarray(py),
                )?;
                ret.set_item("predecoding_obs_preds", result.pre_obs.into_pyarray(py))?;
            }
        }
        if validate {
            ret.set_item("validity", result.valid.into_pyarray(py))?;
        }
        Ok(ret)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BatchDecoder>()?;
    module.add_function(wrap_pyfunction!(bp_batch, module)?)?;
    Ok(())
}
