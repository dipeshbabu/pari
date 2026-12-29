#![forbid(unsafe_code)]
//! `PyO3` bindings for Pari's stable Rust APIs.

use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{
        mpsc::{self, Receiver},
        Arc, Mutex, TryLockError,
    },
};

use pari_core::{BatchThreads, MinHash32, MinHash64, MinHashError};
use pari_index::{
    plan_lsh, DuplicateGroup, LshError, LshIndex32, LshPlan, LshPlanError, LshPlanOptions,
    StorageMode,
};
use pari_store::{
    PersistentIndex32, PersistentIndex64, PersistentIndexOptions, ScoreFilter, ScoredCandidate,
    StoreError, StoreStats,
};
use pari_store_build::BuildError;
use pari_store_lazy::LazyStoreError;
use pyo3::{
    create_exception,
    exceptions::{PyException, PyTypeError},
    prelude::*,
    types::{PyAny, PyByteArray, PyBytes, PyIterator, PyList, PyMemoryView, PyModule, PyTuple},
};

mod build;
mod read_only;

create_exception!(_native, PariError, PyException);
create_exception!(_native, ConfigurationError, PariError);
create_exception!(_native, CompatibilityError, PariError);
create_exception!(_native, DuplicateKeyError, PariError);
create_exception!(_native, StorageError, PariError);
create_exception!(_native, ClosedIndexError, PariError);

#[derive(Debug, Clone, Copy)]
enum BindingErrorKind {
    Closed,
    Configuration,
    Compatibility,
    DuplicateKey,
    Storage,
}

#[derive(Debug)]
enum BindingError {
    Busy,
    Closed,
    Poisoned,
    Index(LshError),
    Plan(LshPlanError),
    MinHash(MinHashError),
    Store(StoreError),
    LazyStore(LazyStoreError),
    Build(BuildError),
}

impl BindingError {
    fn kind(&self) -> BindingErrorKind {
        match self {
            Self::Closed => BindingErrorKind::Closed,
            Self::MinHash(MinHashError::InvalidPermutationCount { .. }) => {
                BindingErrorKind::Configuration
            }
            Self::MinHash(
                MinHashError::IncompatibleSeed { .. }
                | MinHashError::IncompatiblePermutationCount { .. },
            )
            | Self::Index(
                LshError::IncompatibleSeed { .. } | LshError::IncompatiblePermutationCount { .. },
            )
            | Self::Store(
                StoreError::IncompatibleSeed { .. }
                | StoreError::IncompatiblePermutationCount { .. }
                | StoreError::InvalidSnapshot {
                    reason: "snapshot signature scheme does not match the persistent index type",
                },
            )
            | Self::LazyStore(
                LazyStoreError::IncompatibleSeed { .. }
                | LazyStoreError::IncompatiblePermutationCount { .. },
            ) => BindingErrorKind::Compatibility,
            Self::Index(LshError::DuplicateKey { .. })
            | Self::Store(StoreError::DuplicateKey { .. }) => BindingErrorKind::DuplicateKey,
            Self::Index(
                LshError::InvalidThreshold { .. }
                | LshError::InvalidPermutationCount { .. }
                | LshError::AutomaticTuningTooLarge { .. }
                | LshError::InvalidParams { .. },
            )
            | Self::Store(
                StoreError::Index(
                    LshError::InvalidThreshold { .. }
                    | LshError::InvalidPermutationCount { .. }
                    | LshError::AutomaticTuningTooLarge { .. }
                    | LshError::InvalidParams { .. },
                )
                | StoreError::SignaturesUnavailable
                | StoreError::InvalidScoreFilter { .. },
            )
            | Self::LazyStore(
                LazyStoreError::SignaturesUnavailable | LazyStoreError::InvalidScoreFilter { .. },
            )
            | Self::Build(BuildError::InvalidOptions { .. })
            | Self::Plan(_) => BindingErrorKind::Configuration,
            Self::Busy
            | Self::Poisoned
            | Self::MinHash(MinHashError::BatchPoolUnavailable { .. })
            | Self::Index(_)
            | Self::Store(_)
            | Self::LazyStore(_)
            | Self::Build(_) => BindingErrorKind::Storage,
        }
    }

    fn into_message(self) -> String {
        match self {
            Self::Busy => "index is busy running a callback".into(),
            Self::Closed => "index is closed".into(),
            Self::Poisoned => "index state lock is poisoned".into(),
            Self::Index(error) => error.to_string(),
            Self::Plan(error) => error.to_string(),
            Self::MinHash(error) => error.to_string(),
            Self::Store(error) => error.to_string(),
            Self::LazyStore(error) => error.to_string(),
            Self::Build(error) => error.to_string(),
        }
    }
}

impl<T> From<TryLockError<T>> for BindingError {
    fn from(error: TryLockError<T>) -> Self {
        match error {
            TryLockError::Poisoned(_) => Self::Poisoned,
            TryLockError::WouldBlock => Self::Busy,
        }
    }
}

impl From<MinHashError> for BindingError {
    fn from(error: MinHashError) -> Self {
        Self::MinHash(error)
    }
}

impl From<LshError> for BindingError {
    fn from(error: LshError) -> Self {
        Self::Index(error)
    }
}

impl From<LshPlanError> for BindingError {
    fn from(error: LshPlanError) -> Self {
        Self::Plan(error)
    }
}

impl From<StoreError> for BindingError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

fn binding_error(error: BindingError) -> PyErr {
    let kind = error.kind();
    let message = error.into_message();
    match kind {
        BindingErrorKind::Closed => ClosedIndexError::new_err(message),
        BindingErrorKind::Configuration => ConfigurationError::new_err(message),
        BindingErrorKind::Compatibility => CompatibilityError::new_err(message),
        BindingErrorKind::DuplicateKey => DuplicateKeyError::new_err(message),
        BindingErrorKind::Storage => StorageError::new_err(message),
    }
}

fn owned_bytes(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(bytes) = value.cast::<PyBytes>() {
        return Ok(bytes.as_bytes().to_vec());
    }
    if let Ok(bytes) = value.cast::<PyByteArray>() {
        return Ok(bytes.to_vec());
    }

    // `PyO3`'s low-level buffer module is not exposed by abi3-py310. A Python
    // memoryview validates the buffer protocol through the stable ABI. Prefer
    // raw buffer bytes over sequence extraction, which narrows wider elements.
    let view = match PyMemoryView::from(value) {
        Ok(view) => view,
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            // Preserve existing integer-sequence inputs that export no buffer.
            return value.extract::<Vec<u8>>().or(Err(error));
        }
        Err(error) => return Err(error),
    };
    let bytes = view.call_method0("tobytes")?;
    Ok(bytes.cast::<PyBytes>()?.as_bytes().to_vec())
}

fn collect_byte_values(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u8>>> {
    values
        .try_iter()?
        .map(|item| owned_bytes(py, &item?))
        .collect()
}

/// Feature rows copied from Python into one contiguous buffer, so a row of
/// many small features costs no allocation per feature.
#[derive(Debug, Default)]
struct FeatureRows {
    bytes: Vec<u8>,
    /// End offset in `bytes` of each feature.
    feature_ends: Vec<usize>,
    /// End index in `feature_ends` of each row.
    row_ends: Vec<usize>,
}

impl FeatureRows {
    fn with_capacity(rows: usize) -> Self {
        Self {
            bytes: Vec::new(),
            feature_ends: Vec::new(),
            row_ends: Vec::with_capacity(rows),
        }
    }

    fn len(&self) -> usize {
        self.row_ends.len()
    }

    fn is_empty(&self) -> bool {
        self.row_ends.is_empty()
    }

    fn push_feature(&mut self, feature: &[u8]) {
        self.bytes.extend_from_slice(feature);
        self.feature_ends.push(self.bytes.len());
    }

    fn end_row(&mut self) {
        self.row_ends.push(self.feature_ends.len());
        if self.row_ends.len() == 1 {
            // A one-row iterator can have the same chunk limit as a full
            // batch. Bound speculative growth even for a large first row.
            const MAX_RESERVE_BYTES: usize = 8 * 1024 * 1024;
            let row_bytes = self.bytes.len().saturating_add(
                self.feature_ends
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            );
            let rows = self
                .row_ends
                .capacity()
                .min(MAX_RESERVE_BYTES / row_bytes.max(1))
                .saturating_sub(1);
            self.bytes.reserve(self.bytes.len() * rows);
            self.feature_ends.reserve(self.feature_ends.len() * rows);
        }
    }

    /// The features of row `index`, in input order.
    fn row(&self, index: usize) -> impl Iterator<Item = &[u8]> {
        let first = index
            .checked_sub(1)
            .map_or(0, |previous| self.row_ends[previous]);
        (first..self.row_ends[index]).map(move |feature| {
            let start = feature
                .checked_sub(1)
                .map_or(0, |previous| self.feature_ends[previous]);
            &self.bytes[start..self.feature_ends[feature]]
        })
    }
}

/// Append one feature value, copying `bytes` without an intermediate buffer.
fn push_feature_value(
    py: Python<'_>,
    rows: &mut FeatureRows,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if let Ok(bytes) = value.cast::<PyBytes>() {
        rows.push_feature(bytes.as_bytes());
    } else {
        rows.push_feature(&owned_bytes(py, value)?);
    }
    Ok(())
}

/// Append one row of feature values. Exact lists and tuples are read in
/// place; any other iterable is iterated.
fn push_feature_row(
    py: Python<'_>,
    rows: &mut FeatureRows,
    values: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if let Ok(list) = values.cast_exact::<PyList>() {
        for value in list.iter() {
            push_feature_value(py, rows, &value)?;
        }
    } else if let Ok(tuple) = values.cast_exact::<PyTuple>() {
        for value in tuple.iter() {
            push_feature_value(py, rows, &value)?;
        }
    } else {
        for value in values.try_iter()? {
            push_feature_value(py, rows, &value?)?;
        }
    }
    rows.end_row();
    Ok(())
}

/// Copy up to `limit` more feature rows from `source` into `rows`, consuming
/// no row beyond them.
fn collect_feature_rows_into(
    py: Python<'_>,
    source: &mut Bound<'_, PyIterator>,
    rows: &mut FeatureRows,
    limit: usize,
) -> PyResult<()> {
    for row in source.by_ref().take(limit) {
        push_feature_row(py, rows, &row?)?;
    }
    Ok(())
}

fn collect_feature_rows(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<FeatureRows> {
    collect_feature_chunk(py, &mut rows.try_iter()?, usize::MAX)
}

/// Copy up to `limit` feature rows from `source`, consuming no row beyond them.
fn collect_feature_chunk(
    py: Python<'_>,
    source: &mut Bound<'_, PyIterator>,
    limit: usize,
) -> PyResult<FeatureRows> {
    let mut rows = FeatureRows::with_capacity(limit.min(INGEST_CHUNK_ROWS));
    collect_feature_rows_into(py, source, &mut rows, limit)?;
    Ok(rows)
}

fn indexed_signature_error(py: Python<'_>, error: &PyErr, index: usize) -> PyErr {
    let message = error.value(py).str().map_or_else(
        |_| error.to_string(),
        |message| message.to_string_lossy().into_owned(),
    );
    PyErr::from_type(error.get_type(py), format!("signature[{index}]: {message}"))
}

fn collect_signature<T>(py: Python<'_>, signature: &Bound<'_, PyAny>) -> PyResult<Vec<T>>
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>,
{
    signature
        .try_iter()?
        .enumerate()
        .map(|(index, value)| {
            value
                .map_err(|error| indexed_signature_error(py, &error, index))?
                .extract::<T>()
                .map_err(|error| indexed_signature_error(py, &error, index))
        })
        .collect()
}

fn build_sketches(
    rows: &FeatureRows,
    num_perm: usize,
    seed: u64,
    threads: BatchThreads,
) -> Result<Vec<MinHash32>, BindingError> {
    let indexes: Vec<usize> = (0..rows.len()).collect();
    MinHash32::from_batch_with(&indexes, num_perm, seed, threads, |sketch, &row| {
        sketch.update_many(rows.row(row));
    })
    .map_err(BindingError::from)
}

fn build_sketches64(
    rows: &FeatureRows,
    num_perm: usize,
    seed: u64,
    threads: BatchThreads,
) -> Result<Vec<MinHash64>, BindingError> {
    let indexes: Vec<usize> = (0..rows.len()).collect();
    MinHash64::from_batch_with(&indexes, num_perm, seed, threads, |sketch, &row| {
        sketch.update_many(rows.row(row));
    })
    .map_err(BindingError::from)
}

fn batch_threads(threads: Option<usize>) -> PyResult<BatchThreads> {
    match threads {
        None => Ok(BatchThreads::Auto),
        Some(1) => Ok(BatchThreads::Sequential),
        Some(threads) => NonZeroUsize::new(threads)
            .map(BatchThreads::max)
            .ok_or_else(|| ConfigurationError::new_err("threads must be a positive integer")),
    }
}

fn owned_groups(groups: Vec<DuplicateGroup>) -> Vec<(u64, Vec<u64>)> {
    groups
        .into_iter()
        .map(|group| (group.representative(), group.members().to_vec()))
        .collect()
}

/// Pari's 32-bit affine `MinHash` sketch.
#[pyclass(module = "pari._native", name = "MinHash", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyMinHash {
    inner: MinHash32,
}

#[pymethods]
impl PyMinHash {
    #[new]
    #[pyo3(signature = (num_perm = 128, seed = 1))]
    fn new(num_perm: usize, seed: u64) -> PyResult<Self> {
        MinHash32::new(num_perm, seed)
            .map(|inner| Self { inner })
            .map_err(|error| binding_error(error.into()))
    }

    /// Construct a sketch from an iterable of byte-like values.
    #[staticmethod]
    #[pyo3(signature = (values, *, num_perm = 128, seed = 1))]
    fn from_values(
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        num_perm: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let values = collect_byte_values(py, values)?;
        let result = py.detach(move || {
            let mut sketch = MinHash32::new(num_perm, seed).map_err(BindingError::from)?;
            sketch.update_many(values);
            Ok::<_, BindingError>(sketch)
        });
        result.map(|inner| Self { inner }).map_err(binding_error)
    }

    /// Construct a batch of sketches after copying all Python feature buffers.
    #[staticmethod]
    #[pyo3(signature = (rows, *, num_perm = 128, seed = 1, threads = None))]
    fn from_batch(
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        num_perm: usize,
        seed: u64,
        threads: Option<usize>,
    ) -> PyResult<Vec<Py<Self>>> {
        let rows = collect_feature_rows(py, rows)?;
        let threads = batch_threads(threads)?;
        let sketches = py
            .detach(move || build_sketches(&rows, num_perm, seed, threads))
            .map_err(binding_error)?;
        sketches
            .into_iter()
            .map(|inner| Py::new(py, Self { inner }))
            .collect()
    }

    /// Reconstruct a Pari affine32 sketch from a compatible signature.
    #[staticmethod]
    #[pyo3(signature = (signature, *, seed = 1))]
    fn from_signature(py: Python<'_>, signature: &Bound<'_, PyAny>, seed: u64) -> PyResult<Self> {
        let signature = collect_signature(py, signature)?;
        MinHash32::from_signature(signature, seed)
            .map(|inner| Self { inner })
            .map_err(|error| binding_error(error.into()))
    }

    /// Update from one bytes or byte-buffer value.
    fn update(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(bytes) = value.cast::<PyBytes>() {
            self.inner.update(bytes.as_bytes());
            return Ok(());
        }
        let value = owned_bytes(py, value)?;
        let mut sketch = self.inner.clone();
        self.inner = py.detach(move || {
            sketch.update(&value);
            sketch
        });
        Ok(())
    }

    /// Batch update while releasing the Python GIL for hashing and permutations.
    fn update_many(&mut self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = collect_byte_values(py, values)?;
        let mut sketch = self.inner.clone();
        self.inner = py.detach(move || {
            sketch.update_many(values);
            sketch
        });
        Ok(())
    }

    fn jaccard(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = clone_minhash32(other)?;
        self.inner
            .jaccard(&other)
            .map_err(|error| binding_error(error.into()))
    }

    fn merge(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if slf.as_ptr() == other.as_ptr() {
            return Ok(());
        }
        let other = clone_minhash32(other)?;
        slf.inner
            .merge(&other)
            .map_err(|error| binding_error(error.into()))
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn num_perm(&self) -> usize {
        self.inner.num_perm()
    }

    #[getter]
    fn scheme(&self) -> &'static str {
        self.inner.scheme()
    }

    #[getter]
    fn signature(&self) -> Vec<u32> {
        self.inner.signature().to_vec()
    }

    #[getter]
    fn permutations(&self) -> (Vec<u32>, Vec<u32>) {
        let (multipliers, offsets) = self.inner.permutations();
        (multipliers.to_vec(), offsets.to_vec())
    }

    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.num_perm()
    }

    fn __repr__(&self) -> String {
        format!(
            "MinHash(num_perm={}, seed={}, scheme='{}')",
            self.inner.num_perm(),
            self.inner.seed(),
            self.inner.scheme()
        )
    }
}

/// Pari's full-width 64-bit affine `MinHash` sketch.
#[pyclass(module = "pari._native", name = "MinHash64", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyMinHash64 {
    inner: MinHash64,
}

#[pymethods]
impl PyMinHash64 {
    #[new]
    #[pyo3(signature = (num_perm = 128, seed = 1))]
    fn new(num_perm: usize, seed: u64) -> PyResult<Self> {
        MinHash64::new(num_perm, seed)
            .map(|inner| Self { inner })
            .map_err(|error| binding_error(error.into()))
    }

    /// Construct a sketch from an iterable of byte-like values.
    #[staticmethod]
    #[pyo3(signature = (values, *, num_perm = 128, seed = 1))]
    fn from_values(
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        num_perm: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let values = collect_byte_values(py, values)?;
        let result = py.detach(move || {
            let mut sketch = MinHash64::new(num_perm, seed).map_err(BindingError::from)?;
            sketch.update_many(values);
            Ok::<_, BindingError>(sketch)
        });
        result.map(|inner| Self { inner }).map_err(binding_error)
    }

    /// Construct a bounded ordered batch after copying Python feature buffers.
    #[staticmethod]
    #[pyo3(signature = (rows, *, num_perm = 128, seed = 1, threads = None))]
    fn from_batch(
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        num_perm: usize,
        seed: u64,
        threads: Option<usize>,
    ) -> PyResult<Vec<Py<Self>>> {
        let rows = collect_feature_rows(py, rows)?;
        let threads = batch_threads(threads)?;
        let sketches = py
            .detach(move || build_sketches64(&rows, num_perm, seed, threads))
            .map_err(binding_error)?;
        sketches
            .into_iter()
            .map(|inner| Py::new(py, Self { inner }))
            .collect()
    }

    /// Reconstruct a Pari affine64 sketch without narrowing upper signature bits.
    #[staticmethod]
    #[pyo3(signature = (signature, *, seed = 1))]
    fn from_signature(py: Python<'_>, signature: &Bound<'_, PyAny>, seed: u64) -> PyResult<Self> {
        let signature = collect_signature(py, signature)?;
        MinHash64::from_signature(signature, seed)
            .map(|inner| Self { inner })
            .map_err(|error| binding_error(error.into()))
    }

    fn update(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(bytes) = value.cast::<PyBytes>() {
            self.inner.update(bytes.as_bytes());
            return Ok(());
        }
        let value = owned_bytes(py, value)?;
        let mut sketch = self.inner.clone();
        self.inner = py.detach(move || {
            sketch.update(&value);
            sketch
        });
        Ok(())
    }

    fn update_many(&mut self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = collect_byte_values(py, values)?;
        let mut sketch = self.inner.clone();
        self.inner = py.detach(move || {
            sketch.update_many(values);
            sketch
        });
        Ok(())
    }

    fn jaccard(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = clone_minhash64(other)?;
        self.inner
            .jaccard(&other)
            .map_err(|error| binding_error(error.into()))
    }

    fn merge(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if slf.as_ptr() == other.as_ptr() {
            return Ok(());
        }
        let other = clone_minhash64(other)?;
        slf.inner
            .merge(&other)
            .map_err(|error| binding_error(error.into()))
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn num_perm(&self) -> usize {
        self.inner.num_perm()
    }

    #[getter]
    fn scheme(&self) -> &'static str {
        self.inner.scheme()
    }

    #[getter]
    fn signature(&self) -> Vec<u64> {
        self.inner.signature().to_vec()
    }

    #[getter]
    fn permutations(&self) -> (Vec<u64>, Vec<u64>) {
        let (multipliers, offsets) = self.inner.permutations();
        (multipliers.to_vec(), offsets.to_vec())
    }

    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.num_perm()
    }

    fn __repr__(&self) -> String {
        format!(
            "MinHash64(num_perm={}, seed={}, scheme='{}')",
            self.inner.num_perm(),
            self.inner.seed(),
            self.inner.scheme()
        )
    }
}

fn cross_width_error(expected: &str, actual: &str) -> PyErr {
    CompatibilityError::new_err(format!(
        "incompatible MinHash width: {expected} requires {expected} sketches, got {actual}"
    ))
}

fn clone_minhash32(value: &Bound<'_, PyAny>) -> PyResult<MinHash32> {
    if let Ok(sketch) = value.extract::<PyRef<'_, PyMinHash>>() {
        return Ok(sketch.inner.clone());
    }
    if value.extract::<PyRef<'_, PyMinHash64>>().is_ok() {
        return Err(cross_width_error("affine32", "affine64"));
    }
    Ok(value
        .extract::<PyRef<'_, PyMinHash>>()
        .map(|sketch| sketch.inner.clone())?)
}

fn clone_minhash64(value: &Bound<'_, PyAny>) -> PyResult<MinHash64> {
    if let Ok(sketch) = value.extract::<PyRef<'_, PyMinHash64>>() {
        return Ok(sketch.inner.clone());
    }
    if value.extract::<PyRef<'_, PyMinHash>>().is_ok() {
        return Err(cross_width_error("affine64", "affine32"));
    }
    Ok(value
        .extract::<PyRef<'_, PyMinHash64>>()
        .map(|sketch| sketch.inner.clone())?)
}

/// Stable snapshot of local-index statistics.
#[pyclass(
    frozen,
    module = "pari._native",
    name = "IndexStats",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
struct PyIndexStats {
    #[pyo3(get)]
    items: usize,
    #[pyo3(get)]
    file_bytes: u64,
    #[pyo3(get)]
    dirty: bool,
    #[pyo3(get)]
    bands: usize,
    #[pyo3(get)]
    rows: usize,
    #[pyo3(get)]
    committed_buckets: usize,
    #[pyo3(get)]
    overlay_buckets: usize,
    #[pyo3(get)]
    suppressed_base_keys: usize,
    #[pyo3(get)]
    delta_generations: usize,
    #[pyo3(get)]
    delta_bytes: u64,
    #[pyo3(get)]
    committed_memberships: u64,
    #[pyo3(get)]
    committed_bucket_minimum: u64,
    #[pyo3(get)]
    committed_bucket_p50: u64,
    #[pyo3(get)]
    committed_bucket_p95: u64,
    #[pyo3(get)]
    committed_bucket_p99: u64,
    #[pyo3(get)]
    committed_bucket_maximum: u64,
    #[pyo3(get)]
    committed_bucket_average: f64,
    #[pyo3(get)]
    overlay_memberships: u64,
    #[pyo3(get)]
    query_operations: Option<u64>,
    #[pyo3(get)]
    query_count: Option<u64>,
    #[pyo3(get)]
    candidate_count: Option<u64>,
    #[pyo3(get)]
    candidate_rate: Option<f64>,
    #[pyo3(get)]
    average_query_ms: Option<f64>,
    #[pyo3(get)]
    max_query_ms: Option<f64>,
    #[pyo3(get)]
    stores_signatures: bool,
}

impl From<StoreStats> for PyIndexStats {
    fn from(stats: StoreStats) -> Self {
        Self {
            items: stats.items,
            file_bytes: stats.file_bytes,
            dirty: stats.dirty,
            bands: stats.bands,
            rows: stats.rows,
            committed_buckets: stats.committed_buckets,
            overlay_buckets: stats.overlay_buckets,
            suppressed_base_keys: stats.suppressed_base_keys,
            delta_generations: stats.delta_generations,
            delta_bytes: stats.delta_bytes,
            committed_memberships: stats.committed_distribution.memberships,
            committed_bucket_minimum: stats.committed_distribution.minimum,
            committed_bucket_p50: stats.committed_distribution.p50,
            committed_bucket_p95: stats.committed_distribution.p95,
            committed_bucket_p99: stats.committed_distribution.p99,
            committed_bucket_maximum: stats.committed_distribution.maximum,
            committed_bucket_average: stats.committed_distribution.average_members(),
            overlay_memberships: stats.overlay_distribution.memberships,
            query_operations: stats.queries.map(|metrics| metrics.operations),
            query_count: stats.queries.map(|metrics| metrics.queries),
            candidate_count: stats.queries.map(|metrics| metrics.candidates),
            candidate_rate: stats.queries.map(|metrics| metrics.candidate_rate()),
            average_query_ms: stats.queries.map(|metrics| metrics.average_operation_ms()),
            max_query_ms: stats.queries.map(|metrics| {
                std::time::Duration::from_nanos(metrics.max_latency_ns).as_secs_f64() * 1_000.0
            }),
            stores_signatures: stats.stores_signatures,
        }
    }
}

#[pymethods]
impl PyIndexStats {
    fn __repr__(&self) -> String {
        format!(
            "IndexStats(items={}, file_bytes={}, dirty={}, bands={}, rows={})",
            self.items, self.file_bytes, self.dirty, self.bands, self.rows
        )
    }
}

/// Model-labeled LSH plan or explanation from Pari's canonical Rust planner.
#[pyclass(frozen, module = "pari._native", name = "LshPlan", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyLshPlan {
    inner: LshPlan,
}

impl From<LshPlan> for PyLshPlan {
    fn from(inner: LshPlan) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLshPlan {
    #[getter]
    fn model(&self) -> &'static str {
        self.inner.model
    }

    #[getter]
    #[allow(clippy::unused_self)]
    fn estimate_semantics(&self) -> &'static str {
        "analytical/model-based, not a measured guarantee"
    }

    #[getter]
    fn expected_items(&self) -> u64 {
        self.inner.expected_items
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    #[getter]
    fn num_perm(&self) -> usize {
        self.inner.num_perm
    }

    #[getter]
    fn bands(&self) -> usize {
        self.inner.params.bands
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.params.rows
    }

    #[getter]
    fn parameter_source(&self) -> &'static str {
        self.inner.parameter_source.as_str()
    }

    #[getter]
    fn used_permutations(&self) -> usize {
        self.inner.used_permutations
    }

    #[getter]
    fn unused_permutations(&self) -> usize {
        self.inner.unused_permutations
    }

    #[getter]
    fn candidate_probability_at_threshold(&self) -> f64 {
        self.inner.candidate_probability_at_threshold
    }

    #[getter]
    fn similarity_at_50_percent_candidates(&self) -> f64 {
        self.inner.similarity_at_50_percent_candidates
    }

    #[getter]
    fn false_positive_area(&self) -> f64 {
        self.inner.false_positive_area
    }

    #[getter]
    fn false_negative_area(&self) -> f64 {
        self.inner.false_negative_area
    }

    #[getter]
    fn bucket_memberships_per_item(&self) -> u64 {
        self.inner.bucket_memberships_per_item
    }

    #[getter]
    fn signature_bytes_per_item(&self) -> u64 {
        self.inner.sizes.signature_bytes_per_item
    }

    #[getter]
    fn signature_bytes(&self) -> u64 {
        self.inner.sizes.signature_bytes
    }

    #[getter]
    fn index_metadata_bytes_per_item(&self) -> u64 {
        self.inner.sizes.index_metadata_bytes_per_item
    }

    #[getter]
    fn index_metadata_bytes(&self) -> u64 {
        self.inner.sizes.index_metadata_bytes
    }

    #[getter]
    fn in_memory_index_bytes_per_item(&self) -> u64 {
        self.inner.sizes.in_memory_index_bytes_per_item
    }

    #[getter]
    fn in_memory_index_bytes(&self) -> u64 {
        self.inner.sizes.in_memory_index_bytes
    }

    #[getter]
    fn persistent_index_bytes_per_item(&self) -> u64 {
        self.inner.sizes.persistent_index_bytes_per_item
    }

    #[getter]
    fn persistent_index_bytes(&self) -> u64 {
        self.inner.sizes.persistent_index_bytes
    }

    #[getter]
    fn lazy_resident_bytes_per_item(&self) -> u64 {
        self.inner.sizes.lazy_resident_bytes_per_item
    }

    #[getter]
    fn lazy_resident_bytes(&self) -> u64 {
        self.inner.sizes.lazy_resident_bytes
    }

    #[getter]
    fn in_memory_with_headroom_bytes(&self) -> u64 {
        self.inner.sizes.in_memory_with_headroom_bytes
    }

    #[getter]
    fn lazy_with_headroom_bytes(&self) -> u64 {
        self.inner.sizes.lazy_with_headroom_bytes
    }

    #[getter]
    fn memory_budget_bytes(&self) -> Option<u64> {
        self.inner.memory_budget_bytes
    }

    #[getter]
    fn in_memory_fits_budget(&self) -> Option<bool> {
        self.inner.in_memory_fits_budget
    }

    #[getter]
    fn persistent_fits_budget(&self) -> Option<bool> {
        self.inner.persistent_fits_budget
    }

    #[getter]
    fn requested_storage(&self) -> &'static str {
        self.inner.requested_storage.as_str()
    }

    #[getter]
    fn recommended_storage(&self) -> &'static str {
        self.inner.recommended_storage.as_str()
    }

    #[getter]
    fn recommendation_reason(&self) -> &'static str {
        self.inner.recommendation_reason.as_str()
    }

    #[getter]
    fn recommendation(&self) -> &'static str {
        self.inner.recommendation_guidance()
    }

    fn candidate_probability(&self, similarity: f64) -> PyResult<f64> {
        self.inner.candidate_probability(similarity).ok_or_else(|| {
            ConfigurationError::new_err(format!(
                "similarity must be finite and in [0, 1], got {similarity}"
            ))
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "LshPlan(items={}, threshold={}, bands={}, rows={}, recommended_storage='{}')",
            self.inner.expected_items,
            self.inner.threshold,
            self.inner.params.bands,
            self.inner.params.rows,
            self.inner.recommended_storage
        )
    }
}

fn score_filter(min_similarity: Option<f64>, top_k: Option<usize>) -> ScoreFilter {
    let mut filter = ScoreFilter::new();
    if let Some(threshold) = min_similarity {
        filter = filter.min_similarity(threshold);
    }
    if let Some(count) = top_k {
        filter = filter.top_k(count);
    }
    filter
}

fn scored_pairs(scored: Vec<ScoredCandidate>) -> Vec<(u64, f64)> {
    scored
        .into_iter()
        .map(|candidate| (candidate.key, candidate.similarity))
        .collect()
}

type SharedIndex = Arc<Mutex<Option<PersistentIndex32>>>;

/// High-level persistent `MinHash` LSH index.
#[pyclass(module = "pari._native", name = "Index", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyIndex {
    inner: SharedIndex,
}

impl PyIndex {
    fn from_store(mut store: PersistentIndex32, observability: bool) -> Self {
        store.set_observability(observability);
        Self {
            inner: Arc::new(Mutex::new(Some(store))),
        }
    }

    fn run_read<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&PersistentIndex32) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let store = guard.as_ref().ok_or(BindingError::Closed)?;
            operation(store)
        })
        .map_err(binding_error)
    }

    fn run_write<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut PersistentIndex32) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let store = guard.as_mut().ok_or(BindingError::Closed)?;
            operation(store)
        })
        .map_err(binding_error)
    }
}

#[pymethods]
impl PyIndex {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        threshold = 0.8,
        num_perm = 128,
        seed = 1,
        observability = false,
        store_signatures = false,
    ))]
    fn create(
        py: Python<'_>,
        path: PathBuf,
        threshold: f64,
        num_perm: usize,
        seed: u64,
        observability: bool,
        store_signatures: bool,
    ) -> PyResult<Self> {
        py.detach(move || {
            PersistentIndex32::create_with_options(
                path,
                threshold,
                num_perm,
                seed,
                PersistentIndexOptions::new().store_signatures(store_signatures),
            )
            .map_err(BindingError::from)
        })
        .map(|store| Self::from_store(store, observability))
        .map_err(binding_error)
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, observability = false))]
    fn open(py: Python<'_>, path: PathBuf, observability: bool) -> PyResult<Self> {
        py.detach(move || PersistentIndex32::open(path).map_err(BindingError::from))
            .map(|store| Self::from_store(store, observability))
            .map_err(binding_error)
    }

    /// Insert one key and compatible `MinHash` sketch.
    fn add(&self, py: Python<'_>, key: u64, sketch: &Bound<'_, PyAny>) -> PyResult<()> {
        let sketch = clone_minhash32(sketch)?;
        self.run_write(py, move |store| {
            store.insert(key, &sketch).map_err(BindingError::from)
        })
    }

    /// Insert a batch atomically after Rust-side validation.
    fn add_many(&self, py: Python<'_>, items: Vec<(u64, Py<PyAny>)>) -> PyResult<()> {
        let items = items
            .into_iter()
            .map(|(key, sketch)| clone_minhash32(sketch.bind(py)).map(|sketch| (key, sketch)))
            .collect::<PyResult<Vec<_>>>()?;
        self.run_write(py, move |store| {
            store
                .insert_many(items.iter().map(|(key, sketch)| (*key, sketch)))
                .map_err(BindingError::from)
        })
    }

    /// Return sorted approximate candidate keys for one sketch.
    fn search(&self, py: Python<'_>, sketch: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        let sketch = clone_minhash32(sketch)?;
        self.run_read(py, move |store| {
            store.query(&sketch).map_err(BindingError::from)
        })
    }

    /// Batch query while releasing the GIL for all Rust storage and LSH work.
    fn search_many(&self, py: Python<'_>, sketches: Vec<Py<PyAny>>) -> PyResult<Vec<Vec<u64>>> {
        let sketches = sketches
            .into_iter()
            .map(|sketch| clone_minhash32(sketch.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        self.run_read(py, move |store| {
            store
                .query_many(sketches.iter())
                .map_err(BindingError::from)
        })
    }

    /// Return `(key, similarity)` pairs for LSH candidates, most similar first.
    #[pyo3(signature = (sketch, *, min_similarity = None, top_k = None))]
    fn search_scored(
        &self,
        py: Python<'_>,
        sketch: &Bound<'_, PyAny>,
        min_similarity: Option<f64>,
        top_k: Option<usize>,
    ) -> PyResult<Vec<(u64, f64)>> {
        let sketch = clone_minhash32(sketch)?;
        let filter = score_filter(min_similarity, top_k);
        self.run_read(py, move |store| {
            store
                .query_scored(&sketch, filter)
                .map(scored_pairs)
                .map_err(BindingError::from)
        })
    }

    /// Batch form of `search_scored` with one filter for every query.
    #[pyo3(signature = (sketches, *, min_similarity = None, top_k = None))]
    fn search_scored_many(
        &self,
        py: Python<'_>,
        sketches: Vec<Py<PyAny>>,
        min_similarity: Option<f64>,
        top_k: Option<usize>,
    ) -> PyResult<Vec<Vec<(u64, f64)>>> {
        let sketches = sketches
            .into_iter()
            .map(|sketch| clone_minhash32(sketch.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        let filter = score_filter(min_similarity, top_k);
        self.run_read(py, move |store| {
            store
                .query_scored_many(sketches.iter(), filter)
                .map(|results| results.into_iter().map(scored_pairs).collect())
                .map_err(BindingError::from)
        })
    }

    /// Return the stored sketch for `key`, or `None` when unavailable.
    fn signature(&self, py: Python<'_>, key: u64) -> PyResult<Option<PyMinHash>> {
        self.run_read(py, move |store| {
            store
                .signature(key)
                .map(|sketch| sketch.map(|inner| PyMinHash { inner }))
                .map_err(BindingError::from)
        })
    }

    #[getter]
    fn stores_signatures(&self, py: Python<'_>) -> PyResult<bool> {
        self.run_read(py, |store| Ok(store.stores_signatures()))
    }

    /// Remove a key, returning whether it existed.
    fn remove(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.run_write(py, move |store| Ok(store.remove(key)))
    }

    fn contains(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.run_read(py, move |store| Ok(store.contains(key)))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<PyIndexStats> {
        self.run_read(py, |store| {
            store
                .stats()
                .map(PyIndexStats::from)
                .map_err(BindingError::from)
        })
    }

    /// Explain stored LSH parameters without reading bucket memberships.
    fn explain(&self, py: Python<'_>) -> PyResult<PyLshPlan> {
        self.run_read(py, |store| {
            store
                .explain()
                .map(PyLshPlan::from)
                .map_err(BindingError::from)
        })
    }

    #[pyo3(signature = (enabled = true))]
    fn set_observability(&self, py: Python<'_>, enabled: bool) -> PyResult<()> {
        self.run_write(py, move |store| {
            store.set_observability(enabled);
            Ok(())
        })
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.flush().map_err(BindingError::from))
    }

    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.sync().map_err(BindingError::from))
    }

    /// Commit pending changes and rewrite the file as one snapshot.
    fn compact(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.compact().map_err(BindingError::from))
    }

    /// Sync pending changes and close only after a successful commit.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let Some(store) = guard.as_mut() else {
                return Ok(());
            };
            store.sync().map_err(BindingError::from)?;
            *guard = None;
            Ok(())
        })
        .map_err(binding_error)
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        self.inner
            .lock()
            .map(|guard| guard.is_none())
            .map_err(|_| binding_error(BindingError::Poisoned))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.run_read(py, |store| Ok(store.len()))
    }

    fn __contains__(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.contains(py, key)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.closed()? {
            return Err(binding_error(BindingError::Closed));
        }
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }

    fn __repr__(&self) -> PyResult<String> {
        let closed = self.closed()?;
        Ok(format!("Index(closed={closed})"))
    }
}

type SharedIndex64 = Arc<Mutex<Option<PersistentIndex64>>>;

/// High-level persistent affine64 `MinHash64` LSH index.
#[pyclass(module = "pari._native", name = "Index64", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyIndex64 {
    inner: SharedIndex64,
}

impl PyIndex64 {
    fn from_store(mut store: PersistentIndex64, observability: bool) -> Self {
        store.set_observability(observability);
        Self {
            inner: Arc::new(Mutex::new(Some(store))),
        }
    }

    fn run_read<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&PersistentIndex64) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let store = guard.as_ref().ok_or(BindingError::Closed)?;
            operation(store)
        })
        .map_err(binding_error)
    }

    fn run_write<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut PersistentIndex64) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let store = guard.as_mut().ok_or(BindingError::Closed)?;
            operation(store)
        })
        .map_err(binding_error)
    }
}

#[pymethods]
impl PyIndex64 {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        *,
        threshold = 0.8,
        num_perm = 128,
        seed = 1,
        observability = false,
        store_signatures = false,
    ))]
    fn create(
        py: Python<'_>,
        path: PathBuf,
        threshold: f64,
        num_perm: usize,
        seed: u64,
        observability: bool,
        store_signatures: bool,
    ) -> PyResult<Self> {
        py.detach(move || {
            PersistentIndex64::create_with_options(
                path,
                threshold,
                num_perm,
                seed,
                PersistentIndexOptions::new().store_signatures(store_signatures),
            )
            .map_err(BindingError::from)
        })
        .map(|store| Self::from_store(store, observability))
        .map_err(binding_error)
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, observability = false))]
    fn open(py: Python<'_>, path: PathBuf, observability: bool) -> PyResult<Self> {
        py.detach(move || PersistentIndex64::open(path).map_err(BindingError::from))
            .map(|store| Self::from_store(store, observability))
            .map_err(binding_error)
    }

    /// Insert one key and compatible `MinHash64` sketch.
    fn add(&self, py: Python<'_>, key: u64, sketch: &Bound<'_, PyAny>) -> PyResult<()> {
        let sketch = clone_minhash64(sketch)?;
        self.run_write(py, move |store| {
            store.insert(key, &sketch).map_err(BindingError::from)
        })
    }

    /// Insert a batch atomically after Rust-side validation.
    fn add_many(&self, py: Python<'_>, items: Vec<(u64, Py<PyAny>)>) -> PyResult<()> {
        let items = items
            .into_iter()
            .map(|(key, sketch)| clone_minhash64(sketch.bind(py)).map(|sketch| (key, sketch)))
            .collect::<PyResult<Vec<_>>>()?;
        self.run_write(py, move |store| {
            store
                .insert_many(items.iter().map(|(key, sketch)| (*key, sketch)))
                .map_err(BindingError::from)
        })
    }

    /// Return sorted approximate candidate keys for one affine64 sketch.
    fn search(&self, py: Python<'_>, sketch: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        let sketch = clone_minhash64(sketch)?;
        self.run_read(py, move |store| {
            store.query(&sketch).map_err(BindingError::from)
        })
    }

    /// Batch query while releasing the GIL for all Rust storage and LSH work.
    fn search_many(&self, py: Python<'_>, sketches: Vec<Py<PyAny>>) -> PyResult<Vec<Vec<u64>>> {
        let sketches = sketches
            .into_iter()
            .map(|sketch| clone_minhash64(sketch.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        self.run_read(py, move |store| {
            store
                .query_many(sketches.iter())
                .map_err(BindingError::from)
        })
    }

    /// Return `(key, similarity)` pairs for LSH candidates, most similar first.
    #[pyo3(signature = (sketch, *, min_similarity = None, top_k = None))]
    fn search_scored(
        &self,
        py: Python<'_>,
        sketch: &Bound<'_, PyAny>,
        min_similarity: Option<f64>,
        top_k: Option<usize>,
    ) -> PyResult<Vec<(u64, f64)>> {
        let sketch = clone_minhash64(sketch)?;
        let filter = score_filter(min_similarity, top_k);
        self.run_read(py, move |store| {
            store
                .query_scored(&sketch, filter)
                .map(scored_pairs)
                .map_err(BindingError::from)
        })
    }

    /// Batch form of `search_scored` with one filter for every query.
    #[pyo3(signature = (sketches, *, min_similarity = None, top_k = None))]
    fn search_scored_many(
        &self,
        py: Python<'_>,
        sketches: Vec<Py<PyAny>>,
        min_similarity: Option<f64>,
        top_k: Option<usize>,
    ) -> PyResult<Vec<Vec<(u64, f64)>>> {
        let sketches = sketches
            .into_iter()
            .map(|sketch| clone_minhash64(sketch.bind(py)))
            .collect::<PyResult<Vec<_>>>()?;
        let filter = score_filter(min_similarity, top_k);
        self.run_read(py, move |store| {
            store
                .query_scored_many(sketches.iter(), filter)
                .map(|results| results.into_iter().map(scored_pairs).collect())
                .map_err(BindingError::from)
        })
    }

    /// Return the stored sketch for `key`, or `None` when unavailable.
    fn signature(&self, py: Python<'_>, key: u64) -> PyResult<Option<PyMinHash64>> {
        self.run_read(py, move |store| {
            store
                .signature(key)
                .map(|sketch| sketch.map(|inner| PyMinHash64 { inner }))
                .map_err(BindingError::from)
        })
    }

    #[getter]
    fn stores_signatures(&self, py: Python<'_>) -> PyResult<bool> {
        self.run_read(py, |store| Ok(store.stores_signatures()))
    }

    fn remove(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.run_write(py, move |store| Ok(store.remove(key)))
    }

    fn contains(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.run_read(py, move |store| Ok(store.contains(key)))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<PyIndexStats> {
        self.run_read(py, |store| {
            store
                .stats()
                .map(PyIndexStats::from)
                .map_err(BindingError::from)
        })
    }

    fn explain(&self, py: Python<'_>) -> PyResult<PyLshPlan> {
        self.run_read(py, |store| {
            store
                .explain()
                .map(PyLshPlan::from)
                .map_err(BindingError::from)
        })
    }

    #[pyo3(signature = (enabled = true))]
    fn set_observability(&self, py: Python<'_>, enabled: bool) -> PyResult<()> {
        self.run_write(py, move |store| {
            store.set_observability(enabled);
            Ok(())
        })
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.flush().map_err(BindingError::from))
    }

    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.sync().map_err(BindingError::from))
    }

    /// Commit pending changes and rewrite the file as one snapshot.
    fn compact(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |store| store.compact().map_err(BindingError::from))
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.lock().map_err(|_| BindingError::Poisoned)?;
            let Some(store) = guard.as_mut() else {
                return Ok(());
            };
            store.sync().map_err(BindingError::from)?;
            *guard = None;
            Ok(())
        })
        .map_err(binding_error)
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        self.inner
            .lock()
            .map(|guard| guard.is_none())
            .map_err(|_| binding_error(BindingError::Poisoned))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.run_read(py, |store| Ok(store.len()))
    }

    fn __contains__(&self, py: Python<'_>, key: u64) -> PyResult<bool> {
        self.contains(py, key)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.closed()? {
            return Err(binding_error(BindingError::Closed));
        }
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }

    fn __repr__(&self) -> PyResult<String> {
        let closed = self.closed()?;
        Ok(format!("Index64(closed={closed})"))
    }
}

/// Uncommitted local-mirror keys that make the next ingest batch commit them
/// first, as one appended delta generation.
const MIRROR_COMMIT_KEYS: usize = 1 << 16;

#[derive(Debug)]
struct DedupeState {
    index: LshIndex32,
    store: Option<PersistentIndex32>,
    /// Keys inserted into the local mirror since its last commit.
    mirror_pending: usize,
    /// Signatures by ingestion key, kept only for `min_similarity` checks.
    signatures: Option<Vec<Box<[u32]>>>,
}

impl DedupeState {
    #[allow(clippy::cast_precision_loss)]
    fn similarity(&self, left: u64, right: u64) -> f64 {
        let Some(signatures) = &self.signatures else {
            return 0.0;
        };
        let lookup = |key: u64| {
            usize::try_from(key)
                .ok()
                .and_then(|index| signatures.get(index))
        };
        match (lookup(left), lookup(right)) {
            (Some(left), Some(right)) if !left.is_empty() && left.len() == right.len() => {
                let matches = left
                    .iter()
                    .zip(right.iter())
                    .filter(|(a, b)| a == b)
                    .count();
                matches as f64 / left.len() as f64
            }
            _ => 0.0,
        }
    }
}

type SharedDedupe = Arc<Mutex<Option<DedupeState>>>;

/// Records collected, sketched and handed to the insert worker at a time.
const INGEST_CHUNK_ROWS: usize = 8_192;

/// Smallest chunk a batch is split into, so sketching a chunk still uses
/// several cores.
const MIN_INGEST_CHUNK_ROWS: usize = 256;

/// Chunk size for batches of about `batch_size` records: about a quarter of
/// the batch, so even small batches overlap collecting, sketching and
/// inserting, within [`MIN_INGEST_CHUNK_ROWS`] and [`INGEST_CHUNK_ROWS`].
fn ingest_chunk_rows(batch_size: Option<usize>) -> usize {
    batch_size.map_or(INGEST_CHUNK_ROWS, |rows| {
        rows.div_ceil(4)
            .clamp(MIN_INGEST_CHUNK_ROWS, INGEST_CHUNK_ROWS)
    })
}

/// One ingest batch applied to a dedupe state under its lock.
///
/// Chunks are inserted as they arrive. Until [`Self::finish`], the batch can
/// be rolled back, so a failed call leaves no record behind.
struct BatchIngest<'a> {
    state: &'a mut DedupeState,
    start_key: u64,
    inserted: u64,
    /// Commit earlier batches to the local mirror before its first chunk.
    commit_first: bool,
}

impl<'a> BatchIngest<'a> {
    /// Start a batch at `start_key`. If enough earlier records are pending in
    /// the local mirror, they are committed before this batch's first chunk.
    fn begin(state: &'a mut DedupeState, start_key: u64) -> Result<Self, BindingError> {
        if let Some(signatures) = &state.signatures {
            if u64::try_from(signatures.len()).ok() != Some(start_key) {
                return Err(BindingError::Store(StoreError::InvalidSnapshot {
                    reason: "dedupe keys must be contiguous ingestion indexes",
                }));
            }
        }
        let commit_first = state.store.is_some() && state.mirror_pending >= MIRROR_COMMIT_KEYS;
        Ok(Self {
            state,
            start_key,
            inserted: 0,
            commit_first,
        })
    }

    /// Insert the next chunk; on error the chunk leaves no trace, and the
    /// caller rolls back the earlier chunks.
    fn insert(&mut self, keys: &[u64], sketches: &[MinHash32]) -> Result<(), BindingError> {
        let commit_first = std::mem::take(&mut self.commit_first);
        let DedupeState {
            index,
            store,
            mirror_pending,
            signatures,
        } = &mut *self.state;
        let items = || {
            keys.iter()
                .zip(sketches)
                .map(|(key, sketch)| (*key, sketch))
        };
        let insert_index =
            |index: &mut LshIndex32| index.insert_many(items()).map_err(BindingError::from);
        let insert_store = |store: &mut PersistentIndex32, pending: &mut usize| {
            if commit_first {
                // Commit earlier batches before inserting this one, so a
                // failed commit leaves the whole call without effect. Each
                // commit appends a delta; `close` compacts the file once.
                store.flush_delta()?;
                *pending = 0;
            }
            store.insert_many(items()).map_err(BindingError::from)
        };

        let (indexed, stored) = match store {
            None => (insert_index(index), Ok(())),
            Some(store) => {
                let stored = insert_store(store, mirror_pending);
                let indexed = if stored.is_ok() {
                    insert_index(index)
                } else {
                    Ok(())
                };
                (indexed, stored)
            }
        };
        match (indexed, stored) {
            (Ok(()), Ok(())) => {}
            (Err(error), Ok(())) => {
                // The index rejected the chunk; take it out of the mirror.
                if let Some(store) = store {
                    for key in keys {
                        store.remove(*key);
                    }
                }
                return Err(error);
            }
            (Ok(()), Err(error)) => {
                for key in keys {
                    index.remove(*key);
                }
                return Err(error);
            }
            (Err(error), Err(_)) => return Err(error),
        }
        if let Some(signatures) = signatures {
            signatures.extend(
                sketches
                    .iter()
                    .map(|sketch| sketch.signature().to_vec().into_boxed_slice()),
            );
        }
        self.inserted += u64::try_from(keys.len())
            .map_err(|_| BindingError::Store(StoreError::LengthOverflow))?;
        Ok(())
    }

    fn finish(self) {
        if self.state.store.is_some() {
            let inserted = usize::try_from(self.inserted).unwrap_or(usize::MAX);
            self.state.mirror_pending = self.state.mirror_pending.saturating_add(inserted);
        }
    }

    /// Remove every record this batch inserted.
    fn rollback(self) {
        let state = self.state;
        for key in self.start_key..self.start_key.saturating_add(self.inserted) {
            state.index.remove(key);
            if let Some(store) = &mut state.store {
                store.remove(key);
            }
        }
        if let Some(signatures) = &mut state.signatures {
            signatures.truncate(usize::try_from(self.start_key).unwrap_or(usize::MAX));
        }
    }
}

/// A message from the collecting thread to the insert worker.
enum IngestMessage {
    Chunk(Vec<u64>, Vec<MinHash32>),
    /// The open batch is complete: keep it and start the next one.
    EndBatch,
    /// Every chunk was sent: keep the last batch.
    Finish,
}

/// Lock the engine, then insert chunks as they arrive, keeping each batch
/// when its `EndBatch` (or the final `Finish`) arrives.
///
/// An error rolls back only the open batch; earlier batches stay. If the
/// sender goes away without `Finish`, an earlier stage failed and reports
/// its own error, and the open batch is rolled back.
fn ingest_worker(
    inner: &SharedDedupe,
    start_key: u64,
    chunks: &Receiver<IngestMessage>,
    chunk_rows: usize,
) -> Result<(), BindingError> {
    let mut guard = inner.try_lock().map_err(BindingError::from)?;
    let state = guard.as_mut().ok_or(BindingError::Closed)?;
    if state.store.is_some() {
        let lag = MIRROR_LAG_RECORDS.div_ceil(chunk_rows.max(1));
        return ingest_with_mirror(state, start_key, chunks, lag);
    }
    let mut batch_start = start_key;
    loop {
        let mut batch = BatchIngest::begin(&mut *state, batch_start)?;
        loop {
            match chunks.recv() {
                Ok(IngestMessage::Chunk(keys, sketches)) => {
                    if let Err(error) = batch.insert(&keys, &sketches) {
                        batch.rollback();
                        return Err(error);
                    }
                }
                Ok(IngestMessage::EndBatch) => {
                    batch_start = batch_start.saturating_add(batch.inserted);
                    batch.finish();
                    break;
                }
                Ok(IngestMessage::Finish) => {
                    batch.finish();
                    return Ok(());
                }
                Err(_) => {
                    batch.rollback();
                    return Ok(());
                }
            }
        }
    }
}

/// Records the local mirror may fall behind the index: as many as it commits
/// at once, so the index keeps going while the mirror commits.
const MIRROR_LAG_RECORDS: usize = MIRROR_COMMIT_KEYS;

/// One chunk shared by the index and the local mirror.
type SharedChunk = Arc<(Vec<u64>, Vec<MinHash32>)>;

/// A message from the insert worker to the local-mirror thread.
enum MirrorMessage {
    Chunk(SharedChunk),
    /// The open batch is complete on the index side.
    EndBatch,
    /// Every chunk was sent: keep the last batch.
    Finish,
}

/// What the local-mirror thread did.
struct MirrorOutcome {
    result: Result<(), BindingError>,
    /// Records inserted into the mirror, from the first key of the call.
    mirrored: u64,
    /// End of the batches kept on both sides: the first key of the mirror's
    /// open batch.
    kept_end: u64,
}

/// Insert chunks into the index on this thread while a second thread inserts
/// them into the local mirror, each at its own pace.
///
/// The mirror may fall up to `lag_chunks` chunks behind. It reaches a
/// batch's end only after the index has inserted the whole batch, so every
/// batch before the mirror's open batch is complete on both sides. If anything
/// fails, each side removes what it inserted from the start of that open
/// batch, and the first error (the index's, then the mirror's) is returned.
/// If the sender goes away without `Finish`, an earlier stage failed and
/// reports its own error.
fn ingest_with_mirror(
    state: &mut DedupeState,
    start_key: u64,
    chunks: &Receiver<IngestMessage>,
    lag_chunks: usize,
) -> Result<(), BindingError> {
    if let Some(signatures) = &state.signatures {
        if u64::try_from(signatures.len()).ok() != Some(start_key) {
            return Err(BindingError::Store(StoreError::InvalidSnapshot {
                reason: "dedupe keys must be contiguous ingestion indexes",
            }));
        }
    }
    let DedupeState {
        index,
        store,
        mirror_pending,
        signatures,
    } = state;
    let Some(store) = store else {
        return Err(BindingError::Closed);
    };

    let (finished, indexed, index_error, mirror) = std::thread::scope(|scope| {
        let (to_mirror, mirror_chunks) = mpsc::sync_channel(lag_chunks.max(1));
        let mirror_store = &mut *store;
        let pending = &mut *mirror_pending;
        let mirror =
            scope.spawn(move || mirror_worker(mirror_store, pending, start_key, &mirror_chunks));
        let mut indexed = 0_u64;
        let mut index_error = None;
        let mut finished = false;
        loop {
            match chunks.recv() {
                Ok(IngestMessage::Chunk(keys, sketches)) => {
                    let chunk: SharedChunk = Arc::new((keys, sketches));
                    if to_mirror
                        .send(MirrorMessage::Chunk(Arc::clone(&chunk)))
                        .is_err()
                    {
                        // The mirror stopped with an error, reported below.
                        break;
                    }
                    let (keys, sketches) = &*chunk;
                    if let Err(error) = index.insert_many(
                        keys.iter()
                            .zip(sketches)
                            .map(|(key, sketch)| (*key, sketch)),
                    ) {
                        index_error = Some(BindingError::from(error));
                        break;
                    }
                    if let Some(signatures) = signatures.as_mut() {
                        signatures.extend(
                            sketches
                                .iter()
                                .map(|sketch| sketch.signature().to_vec().into_boxed_slice()),
                        );
                    }
                    indexed += u64::try_from(keys.len()).unwrap_or(u64::MAX);
                }
                Ok(IngestMessage::EndBatch) => {
                    if to_mirror.send(MirrorMessage::EndBatch).is_err() {
                        break;
                    }
                }
                Ok(IngestMessage::Finish) => {
                    finished = to_mirror.send(MirrorMessage::Finish).is_ok();
                    break;
                }
                Err(_) => break,
            }
        }
        drop(to_mirror);
        let mirror = mirror
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (finished, indexed, index_error, mirror)
    });

    let MirrorOutcome {
        result: mirror_result,
        mirrored,
        kept_end,
    } = mirror;
    if finished && index_error.is_none() && mirror_result.is_ok() {
        return Ok(());
    }
    for key in kept_end..start_key.saturating_add(indexed) {
        index.remove(key);
    }
    for key in kept_end..start_key.saturating_add(mirrored) {
        store.remove(key);
    }
    if let Some(signatures) = signatures {
        signatures.truncate(usize::try_from(kept_end).unwrap_or(usize::MAX));
    }
    match (index_error, mirror_result) {
        (Some(error), _) | (None, Err(error)) => Err(error),
        (None, Ok(())) => Ok(()),
    }
}

/// Insert chunks into the local mirror until `Finish` or until the index side
/// stops. Before each batch's first chunk, earlier batches are committed if
/// enough records are pending, so a failed commit leaves that batch without
/// effect. Each commit appends a delta; `close` compacts the file once. A
/// failed chunk leaves no trace.
fn mirror_worker(
    store: &mut PersistentIndex32,
    pending: &mut usize,
    start_key: u64,
    chunks: &Receiver<MirrorMessage>,
) -> MirrorOutcome {
    let mut mirrored = 0_u64;
    let mut kept_end = start_key;
    let mut batch_started = false;
    let outcome = |result, mirrored, kept_end| MirrorOutcome {
        result,
        mirrored,
        kept_end,
    };
    loop {
        match chunks.recv() {
            Ok(MirrorMessage::Chunk(chunk)) => {
                if !std::mem::replace(&mut batch_started, true) && *pending >= MIRROR_COMMIT_KEYS {
                    if let Err(error) = store.flush_delta() {
                        return outcome(Err(BindingError::from(error)), mirrored, kept_end);
                    }
                    *pending = 0;
                }
                let (keys, sketches) = &*chunk;
                if let Err(error) = store.insert_many(
                    keys.iter()
                        .zip(sketches)
                        .map(|(key, sketch)| (*key, sketch)),
                ) {
                    return outcome(Err(BindingError::from(error)), mirrored, kept_end);
                }
                mirrored += u64::try_from(keys.len()).unwrap_or(u64::MAX);
            }
            Ok(message @ (MirrorMessage::EndBatch | MirrorMessage::Finish)) => {
                let end = start_key.saturating_add(mirrored);
                *pending =
                    pending.saturating_add(usize::try_from(end - kept_end).unwrap_or(usize::MAX));
                kept_end = end;
                batch_started = false;
                if matches!(message, MirrorMessage::Finish) {
                    return outcome(Ok(()), mirrored, kept_end);
                }
            }
            Err(_) => return outcome(Ok(()), mirrored, kept_end),
        }
    }
}

/// A message from the collecting thread to the sketch stage.
enum RowsMessage {
    Rows(Vec<u64>, FeatureRows),
    /// The open batch is complete.
    EndBatch,
    /// Every chunk was sent: keep the last batch.
    Finish,
}

/// Sketch each chunk of rows in order and pass it on to the insert worker,
/// forwarding batch ends.
///
/// A sketch error is returned, and dropping `chunks` without `Finish` makes
/// the insert worker roll the open batch back. If the collecting thread goes
/// away without `Finish`, or the insert worker stops, this stage stops
/// quietly: the other thread reports its own error.
fn sketch_worker(
    rows: &Receiver<RowsMessage>,
    chunks: &mpsc::SyncSender<IngestMessage>,
    num_perm: usize,
    seed: u64,
    threads: BatchThreads,
) -> Result<(), BindingError> {
    loop {
        let message = match rows.recv() {
            Ok(RowsMessage::Rows(keys, chunk)) => {
                let sketches = build_sketches(&chunk, num_perm, seed, threads)?;
                // Free the copied rows here, off the collecting thread.
                drop(chunk);
                IngestMessage::Chunk(keys, sketches)
            }
            Ok(RowsMessage::EndBatch) => IngestMessage::EndBatch,
            Ok(RowsMessage::Finish) => {
                let _ = chunks.send(IngestMessage::Finish);
                return Ok(());
            }
            Err(_) => return Ok(()),
        };
        if chunks.send(message).is_err() {
            return Ok(());
        }
    }
}

/// Ingestion keys `start_key + offset ..` for `len` records.
fn chunk_keys(start_key: u64, offset: u64, len: usize) -> PyResult<Vec<u64>> {
    (0..len)
        .map(|index| {
            u64::try_from(index)
                .ok()
                .and_then(|index| offset.checked_add(index))
                .and_then(|offset| start_key.checked_add(offset))
                .ok_or_else(|| ConfigurationError::new_err("ingestion key exceeds u64 range"))
        })
        .collect()
}

/// Drop `value` on a short-lived background thread, or here if no thread
/// can be started.
fn drop_in_background<T: Send + 'static>(value: T) {
    // A failed spawn drops the closure, and with it `value`, on this thread.
    let _ = std::thread::Builder::new()
        .name("pari-release".to_owned())
        .spawn(move || drop(value));
}

/// Native batch and grouping engine behind the Python usability layer.
#[pyclass(module = "pari._native", name = "_DedupeEngine", skip_from_py_object)]
#[derive(Debug, Clone)]
struct PyDedupeEngine {
    inner: SharedDedupe,
    num_perm: usize,
    seed: u64,
    threads: BatchThreads,
    min_similarity: Option<f64>,
}

impl PyDedupeEngine {
    fn run_read<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&DedupeState) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let guard = inner.try_lock().map_err(BindingError::from)?;
            let state = guard.as_ref().ok_or(BindingError::Closed)?;
            operation(state)
        })
        .map_err(binding_error)
    }

    fn run_write<T, F>(&self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut DedupeState) -> Result<T, BindingError> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.try_lock().map_err(BindingError::from)?;
            let state = guard.as_mut().ok_or(BindingError::Closed)?;
            operation(state)
        })
        .map_err(binding_error)
    }

    /// Run direct native grouping, optionally invoking a Python pair verifier.
    ///
    /// With `apply_checks=True`, pairs below the engine's `min_similarity` are
    /// rejected natively before the Python verifier is consulted.
    fn collect_groups(
        &self,
        py: Python<'_>,
        verifier: Option<Py<PyAny>>,
        apply_checks: bool,
    ) -> PyResult<Vec<(u64, Vec<u64>)>> {
        let minimum = if apply_checks {
            self.min_similarity
        } else {
            None
        };
        let verifier = if apply_checks { verifier } else { None };
        let Some(verifier) = verifier else {
            return self.run_read(py, move |state| {
                Ok(owned_groups(match minimum {
                    None => state.index.duplicate_groups(),
                    Some(minimum) => state.index.duplicate_groups_with(2, |left, right| {
                        state.similarity(left, right) >= minimum
                    }),
                }))
            });
        };

        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let guard = inner
                .try_lock()
                .map_err(BindingError::from)
                .map_err(binding_error)?;
            let state = guard
                .as_ref()
                .ok_or_else(|| binding_error(BindingError::Closed))?;
            let mut callback_error = None;
            let groups = state.index.duplicate_groups_with(2, |left, right| {
                if callback_error.is_some() {
                    return false;
                }
                if minimum.is_some_and(|minimum| state.similarity(left, right) < minimum) {
                    return false;
                }
                match Python::attach(|py| verifier.bind(py).call1((left, right))?.extract::<bool>())
                {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        callback_error = Some(error);
                        false
                    }
                }
            });
            if let Some(error) = callback_error {
                return Err(error);
            }
            Ok(owned_groups(groups))
        })
    }
}

#[pymethods]
impl PyDedupeEngine {
    #[new]
    #[pyo3(signature = (
        *,
        threshold = 0.8,
        num_perm = 128,
        seed = 1,
        threads = None,
        path = None,
        min_similarity = None,
    ))]
    fn new(
        py: Python<'_>,
        threshold: f64,
        num_perm: usize,
        seed: u64,
        threads: Option<usize>,
        path: Option<PathBuf>,
        min_similarity: Option<f64>,
    ) -> PyResult<Self> {
        let threads = batch_threads(threads)?;
        if let Some(minimum) = min_similarity {
            if !minimum.is_finite() || !(0.0..=1.0).contains(&minimum) {
                return Err(ConfigurationError::new_err(
                    "min_similarity must be a finite number in [0, 1] or None",
                ));
            }
        }
        let state = py
            .detach(move || {
                let index =
                    LshIndex32::new(threshold, num_perm, seed).map_err(BindingError::from)?;
                let store = path
                    .map(|path| {
                        PersistentIndex32::create(path, threshold, num_perm, seed)
                            .map_err(BindingError::from)
                    })
                    .transpose()?;
                Ok::<_, BindingError>(DedupeState {
                    index,
                    store,
                    mirror_pending: 0,
                    signatures: min_similarity.map(|_| Vec::new()),
                })
            })
            .map_err(binding_error)?;

        Ok(Self {
            inner: Arc::new(Mutex::new(Some(state))),
            num_perm,
            seed,
            threads,
            min_similarity,
        })
    }

    /// Build and insert bounded batches after copying Python buffers.
    ///
    /// Rows are collected and sketched in chunks; `batch_size`, the caller's
    /// batch size, sets the chunk size so small batches overlap too. Every
    /// `atomic_rows` records form one all-or-nothing batch (by default the
    /// whole call is one batch): if a row, sketch or insert fails, the
    /// failing batch is removed again, earlier batches stay, and the error is
    /// raised. Unless `threads=1`, the stages run at once and across batch
    /// boundaries: this thread collects while a sketch thread sketches and
    /// the insert worker inserts.
    #[pyo3(signature = (start_key, feature_rows, batch_size = None, atomic_rows = None))]
    fn add_many(
        &self,
        py: Python<'_>,
        start_key: u64,
        feature_rows: &Bound<'_, PyAny>,
        batch_size: Option<usize>,
        atomic_rows: Option<usize>,
    ) -> PyResult<()> {
        let atomic = atomic_rows.filter(|&rows| rows > 0).unwrap_or(usize::MAX);
        let chunk_rows = ingest_chunk_rows(batch_size).min(atomic);
        let mut rows = feature_rows.try_iter()?;
        let first = collect_feature_chunk(py, &mut rows, chunk_rows)?;
        if first.is_empty() {
            return Ok(());
        }
        let num_perm = self.num_perm;
        let seed = self.seed;
        let threads = self.threads;

        if threads == BatchThreads::Sequential {
            let mut batch_start = start_key;
            let mut batch_rows = first;
            loop {
                let remaining = atomic.saturating_sub(batch_rows.len());
                collect_feature_rows_into(py, &mut rows, &mut batch_rows, remaining)?;
                let keys = chunk_keys(batch_start, 0, batch_rows.len())?;
                let count = u64::try_from(keys.len()).unwrap_or(u64::MAX);
                let sketches = py
                    .detach(move || build_sketches(&batch_rows, num_perm, seed, threads))
                    .map_err(binding_error)?;
                self.run_write(py, move |state| {
                    let mut batch = BatchIngest::begin(state, batch_start)?;
                    batch.insert(&keys, &sketches)?;
                    batch.finish();
                    Ok(())
                })?;
                batch_start = batch_start.saturating_add(count);
                batch_rows = collect_feature_chunk(py, &mut rows, chunk_rows)?;
                if batch_rows.is_empty() {
                    return Ok(());
                }
            }
        }

        // Three stages run at once: this thread collects chunk k + 2 while a
        // sketch thread sketches chunk k + 1 and the insert worker inserts
        // chunk k. Each channel holds at most one waiting chunk.
        let (rows_sender, rows_receiver) = mpsc::sync_channel(1);
        let (chunk_sender, chunk_receiver) = mpsc::sync_channel(1);
        let inner = Arc::clone(&self.inner);
        let spawn_error = |error| binding_error(BindingError::Store(StoreError::Io(error)));
        std::thread::scope(|scope| {
            let insert_stage = std::thread::Builder::new()
                .name("pari-ingest".to_owned())
                .spawn_scoped(scope, move || {
                    ingest_worker(&inner, start_key, &chunk_receiver, chunk_rows)
                })
                .map_err(spawn_error)?;
            let sketch_stage = std::thread::Builder::new()
                .name("pari-sketch".to_owned())
                .spawn_scoped(scope, move || {
                    sketch_worker(&rows_receiver, &chunk_sender, num_perm, seed, threads)
                })
                .map_err(spawn_error)?;

            let mut produced: PyResult<()> = Ok(());
            let mut chunk = first;
            let mut offset = 0_u64;
            // Records of the open batch sent so far.
            let mut in_batch = 0_usize;
            loop {
                let keys = match chunk_keys(start_key, offset, chunk.len()) {
                    Ok(keys) => keys,
                    Err(error) => {
                        produced = Err(error);
                        break;
                    }
                };
                offset = offset.saturating_add(u64::try_from(keys.len()).unwrap_or(u64::MAX));
                in_batch += keys.len();
                // Wait for room without holding the GIL.
                let sent = py.detach(|| rows_sender.send(RowsMessage::Rows(keys, chunk)));
                if sent.is_err() {
                    // A later stage stopped with an error, reported below.
                    break;
                }
                if in_batch >= atomic {
                    in_batch = 0;
                    if py
                        .detach(|| rows_sender.send(RowsMessage::EndBatch))
                        .is_err()
                    {
                        break;
                    }
                }
                let limit = chunk_rows.min(atomic - in_batch);
                chunk = match collect_feature_chunk(py, &mut rows, limit) {
                    Ok(chunk) => chunk,
                    Err(error) => {
                        produced = Err(error);
                        break;
                    }
                };
                if chunk.is_empty() {
                    // A failed send means a later stage already stopped with
                    // an error, which its result reports.
                    let _ = py.detach(|| rows_sender.send(RowsMessage::Finish));
                    break;
                }
            }
            drop(rows_sender);
            let (sketched, inserted) =
                py.detach(move || (sketch_stage.join(), insert_stage.join()));
            let sketched = sketched.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            let inserted = inserted.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            inserted.map_err(binding_error)?;
            sketched.map_err(binding_error)?;
            produced
        })
    }

    /// Run direct native grouping, optionally invoking a Python pair verifier.
    ///
    /// Returns `(representative, members)` per group, with members as a
    /// tuple. With `apply_checks=True`, pairs below the engine's
    /// `min_similarity` are rejected natively before the Python verifier is
    /// consulted.
    #[pyo3(signature = (*, verifier = None, apply_checks = true))]
    fn groups(
        &self,
        py: Python<'_>,
        verifier: Option<Py<PyAny>>,
        apply_checks: bool,
    ) -> PyResult<Vec<(u64, Py<PyTuple>)>> {
        self.collect_groups(py, verifier, apply_checks)?
            .into_iter()
            .map(|(representative, members)| {
                Ok((representative, PyTuple::new(py, members)?.unbind()))
            })
            .collect()
    }

    /// Return unique normalized candidate pairs from LSH bucket collisions.
    fn pairs(&self, py: Python<'_>) -> PyResult<Vec<(u64, u64)>> {
        self.run_read(py, |state| Ok(state.index.candidate_pairs().collect()))
    }

    /// Estimated Jaccard similarity of two ingested records.
    ///
    /// Requires an engine created with `min_similarity`; otherwise the
    /// signatures are not retained.
    fn similarity(&self, py: Python<'_>, left: u64, right: u64) -> PyResult<f64> {
        self.run_read(py, move |state| {
            if state.signatures.is_none() {
                return Err(BindingError::Store(StoreError::SignaturesUnavailable));
            }
            Ok(state.similarity(left, right))
        })
    }

    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        self.run_write(py, |state| {
            if let Some(store) = &mut state.store {
                store.sync().map_err(BindingError::from)?;
                state.mirror_pending = 0;
            }
            Ok(())
        })
    }

    /// Commit the local mirror, compact it, then release the in-memory index.
    ///
    /// If the commit fails the handle stays open with every record. Once it
    /// succeeds every record is on disk, so the handle closes: the mirror is
    /// rewritten as one snapshot, a failed rewrite leaves the committed
    /// generations readable and raises the error, and either way the
    /// in-memory index is then freed on a background thread.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            let mut guard = inner.try_lock().map_err(BindingError::from)?;
            let Some(state) = guard.as_mut() else {
                return Ok(());
            };
            if let Some(store) = &mut state.store {
                store.flush_delta().map_err(BindingError::from)?;
            }
            let Some(state) = guard.take() else {
                return Ok(());
            };
            drop(guard);
            let DedupeState {
                index,
                store,
                signatures,
                ..
            } = state;
            let compacted = store.map_or(Ok(()), PersistentIndex32::compact_and_close);
            // Freeing millions of small allocations takes seconds and nothing
            // waits on it. It starts after the rewrite: freeing concurrently
            // returns memory to the system while the rewrite faults in its
            // buffers, which slowed a 10M-record rewrite from 8 s to 39 s.
            drop_in_background((index, signatures));
            compacted.map_err(BindingError::from)?;
            Ok(())
        })
        .map_err(binding_error)
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        self.inner
            .try_lock()
            .map(|guard| guard.is_none())
            .map_err(BindingError::from)
            .map_err(binding_error)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.run_read(py, |state| Ok(state.index.len()))
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!("_DedupeEngine(closed={})", self.closed()?))
    }
}

#[pyfunction(name = "plan_lsh")]
#[pyo3(signature = (expected_items, *, threshold = 0.8, num_perm = 128, memory_budget_bytes = None, storage = "auto"))]
fn py_plan_lsh(
    expected_items: u64,
    threshold: f64,
    num_perm: usize,
    memory_budget_bytes: Option<u64>,
    storage: &str,
) -> PyResult<PyLshPlan> {
    let storage = storage
        .parse::<StorageMode>()
        .map_err(BindingError::from)
        .map_err(binding_error)?;
    let mut options =
        LshPlanOptions::new(expected_items, threshold, num_perm).storage_mode(storage);
    if let Some(bytes) = memory_budget_bytes {
        options = options.memory_budget_bytes(bytes);
    }
    plan_lsh(options)
        .map(PyLshPlan::from)
        .map_err(BindingError::from)
        .map_err(binding_error)
}

#[pymodule]
fn _native(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMinHash>()?;
    module.add_class::<PyMinHash64>()?;
    module.add_class::<PyIndex>()?;
    module.add_class::<PyIndex64>()?;
    module.add_class::<read_only::PyReadOnlyIndex>()?;
    module.add_class::<PyIndexStats>()?;
    module.add_class::<PyLshPlan>()?;
    module.add_class::<build::PyBuildStats>()?;
    module.add_function(wrap_pyfunction!(build::py_build_read_only_index, module)?)?;
    module.add_class::<PyDedupeEngine>()?;
    module.add_function(wrap_pyfunction!(py_plan_lsh, module)?)?;
    module.add("PariError", py.get_type::<PariError>())?;
    module.add("ConfigurationError", py.get_type::<ConfigurationError>())?;
    module.add("CompatibilityError", py.get_type::<CompatibilityError>())?;
    module.add("DuplicateKeyError", py.get_type::<DuplicateKeyError>())?;
    module.add("StorageError", py.get_type::<StorageError>())?;
    module.add("ClosedIndexError", py.get_type::<ClosedIndexError>())?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ingest_chunk_rows, FeatureRows, INGEST_CHUNK_ROWS, MIN_INGEST_CHUNK_ROWS};

    #[test]
    fn an_outlier_first_row_does_not_reserve_a_chunk_of_outliers() {
        let mut rows = FeatureRows::with_capacity(INGEST_CHUNK_ROWS);
        for _ in 0..1_024 {
            rows.push_feature(b"abcdefgh");
        }
        rows.end_row();
        let reserved =
            rows.bytes.capacity() + rows.feature_ends.capacity() * std::mem::size_of::<usize>();
        assert!(
            reserved <= 16 * 1024 * 1024,
            "reserved {reserved} bytes for one row"
        );
        rows.push_feature(b"next");
        rows.end_row();
        assert_eq!(rows.row(0).count(), 1_024);
        assert_eq!(rows.row(1).collect::<Vec<_>>(), [b"next".as_slice()]);
    }

    #[test]
    fn small_batches_split_into_about_four_chunks() {
        assert_eq!(ingest_chunk_rows(None), INGEST_CHUNK_ROWS);
        for (batch_size, chunk_rows) in [
            (1, MIN_INGEST_CHUNK_ROWS),
            (1_000, MIN_INGEST_CHUNK_ROWS),
            (1_024, 256),
            (2_048, 512),
            (10_000, 2_500),
            (65_536, INGEST_CHUNK_ROWS),
            (1 << 20, INGEST_CHUNK_ROWS),
        ] {
            assert_eq!(
                ingest_chunk_rows(Some(batch_size)),
                chunk_rows,
                "{batch_size}"
            );
        }
    }
}
