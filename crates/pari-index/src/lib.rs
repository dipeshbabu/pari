#![forbid(unsafe_code)]
//! Batch-first locality-sensitive hashing indexes for Pari.
//!
//! The in-memory indexes target [`pari_core::MinHash32`] and
//! [`pari_core::MinHash64`]. They return approximate candidates rather than
//! pretending LSH band collisions are exact similarity verification.
//! Application-specific verification can be layered on later.

use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
    error::Error,
    fmt,
    sync::atomic::{AtomicU64, Ordering as AtomicOrdering},
    time::{Duration, Instant},
};

use pari_core::{MinHash32, MinHash64};

mod grouping;
mod planner;
mod scoring;

pub use grouping::{
    group_pairs, group_pairs_with_representative, CandidatePairs, DuplicateGroup, GroupError,
};
pub use planner::{
    explain_lsh, explain_lsh64, plan_lsh, LshPlan, LshPlanError, LshPlanOptions, LshSizeEstimates,
    ParameterSource, RecommendationReason, StorageMode, LSH_PLANNER_MODEL,
};
pub use scoring::{signature_similarity, ScoreFilter, ScoreFilterError, ScoredCandidate};

const AUTO_TUNE_INTEGRATION_SEGMENTS: u32 = 64;
const MAX_AUTO_TUNE_PERMUTATIONS: usize = 4_096;
const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// The number of LSH bands and rows used from each `MinHash` signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LshParams {
    /// Number of independent hash tables.
    pub bands: usize,
    /// Number of consecutive signature values in each band.
    pub rows: usize,
}

impl LshParams {
    /// Construct explicit LSH parameters.
    #[must_use]
    pub const fn new(bands: usize, rows: usize) -> Self {
        Self { bands, rows }
    }

    /// Return the number of signature values consumed by the index.
    #[must_use]
    pub const fn used_permutations(self) -> Option<usize> {
        self.bands.checked_mul(self.rows)
    }

    /// Validate explicit parameters without allocating index hash tables.
    pub fn validate(self, threshold: f64, num_perm: usize) -> Result<(), LshError> {
        validate_threshold(threshold)?;
        validate_num_perm(num_perm)?;
        validate_params(self, num_perm)
    }

    /// Choose bands and rows with Pari's canonical threshold optimizer.
    ///
    /// This is the same tuning path used by [`LshIndex32::new`],
    /// [`LshIndex64::new`], and the public planner, so callers never need to
    /// reproduce Pari's probability model.
    pub fn tune(threshold: f64, num_perm: usize) -> Result<Self, LshError> {
        validate_threshold(threshold)?;
        validate_num_perm(num_perm)?;
        if num_perm > MAX_AUTO_TUNE_PERMUTATIONS {
            return Err(LshError::AutomaticTuningTooLarge {
                requested: num_perm,
                max: MAX_AUTO_TUNE_PERMUTATIONS,
            });
        }
        Ok(optimize_params(threshold, num_perm))
    }
}

/// Exact on-demand summary of stored LSH bucket sizes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BucketDistribution {
    /// Number of non-empty buckets.
    pub buckets: u64,
    /// Total `(bucket, key)` memberships.
    pub memberships: u64,
    /// Smallest non-empty bucket size.
    pub minimum: u64,
    /// Nearest-rank median bucket size.
    pub p50: u64,
    /// Nearest-rank 95th-percentile bucket size.
    pub p95: u64,
    /// Nearest-rank 99th-percentile bucket size.
    pub p99: u64,
    /// Largest bucket size.
    pub maximum: u64,
}

impl BucketDistribution {
    /// Summarize exact bucket sizes supplied by an index implementation.
    #[must_use]
    pub fn from_sizes(sizes: impl IntoIterator<Item = usize>) -> Self {
        let mut sizes = sizes
            .into_iter()
            .map(|size| u64::try_from(size).unwrap_or(u64::MAX))
            .filter(|size| *size > 0)
            .collect::<Vec<_>>();
        if sizes.is_empty() {
            return Self::default();
        }
        sizes.sort_unstable();
        Self {
            buckets: u64::try_from(sizes.len()).unwrap_or(u64::MAX),
            memberships: sizes.iter().copied().fold(0_u64, u64::saturating_add),
            minimum: sizes.first().copied().unwrap_or(0),
            p50: nearest_rank(&sizes, 50),
            p95: nearest_rank(&sizes, 95),
            p99: nearest_rank(&sizes, 99),
            maximum: sizes.last().copied().unwrap_or(0),
        }
    }

    /// Summarize `(bucket size, number of buckets with that size)` pairs.
    ///
    /// The result equals [`Self::from_sizes`] over the expanded sizes, without
    /// materializing one entry per bucket. Pairs may repeat and arrive in any
    /// order; zero sizes and zero counts are ignored.
    #[must_use]
    pub fn from_size_counts(counts: impl IntoIterator<Item = (u64, u64)>) -> Self {
        let mut merged = std::collections::BTreeMap::<u64, u64>::new();
        for (size, count) in counts {
            if size > 0 && count > 0 {
                let total = merged.entry(size).or_insert(0);
                *total = total.saturating_add(count);
            }
        }
        let buckets = merged.values().copied().fold(0_u64, u64::saturating_add);
        if buckets == 0 {
            return Self::default();
        }
        let rank_value = |percentile: u64| {
            // ceil(buckets * percentile / 100) without overflow, as nearest_rank.
            let rank = (buckets / 100) * percentile + ((buckets % 100) * percentile).div_ceil(100);
            let mut seen = 0_u64;
            for (size, count) in &merged {
                seen = seen.saturating_add(*count);
                if seen >= rank {
                    return *size;
                }
            }
            merged.keys().next_back().copied().unwrap_or(0)
        };
        Self {
            buckets,
            memberships: merged.iter().fold(0_u64, |total, (size, count)| {
                total.saturating_add(size.saturating_mul(*count))
            }),
            minimum: merged.keys().next().copied().unwrap_or(0),
            p50: rank_value(50),
            p95: rank_value(95),
            p99: rank_value(99),
            maximum: merged.keys().next_back().copied().unwrap_or(0),
        }
    }

    /// Exact membership count divided by the exact non-empty bucket count.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn average_members(&self) -> f64 {
        if self.buckets == 0 {
            0.0
        } else {
            self.memberships as f64 / self.buckets as f64
        }
    }
}

/// Opt-in process-local query counters and wall-clock latency observations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryMetrics {
    /// Scalar or batch query calls.
    pub operations: u64,
    /// Individual query signatures processed.
    pub queries: u64,
    /// Candidate keys returned across all queries.
    pub candidates: u64,
    /// Live item opportunities across all queries.
    pub possible_candidates: u64,
    /// Summed observed operation latency in nanoseconds.
    pub total_latency_ns: u64,
    /// Largest observed operation latency in nanoseconds.
    pub max_latency_ns: u64,
}

impl QueryMetrics {
    /// Record one scalar or batch query operation.
    pub fn record(
        &mut self,
        queries: usize,
        candidates: usize,
        possible_candidates: usize,
        elapsed: Duration,
    ) {
        self.operations = self.operations.saturating_add(1);
        self.queries = self
            .queries
            .saturating_add(u64::try_from(queries).unwrap_or(u64::MAX));
        self.candidates = self
            .candidates
            .saturating_add(u64::try_from(candidates).unwrap_or(u64::MAX));
        self.possible_candidates = self
            .possible_candidates
            .saturating_add(u64::try_from(possible_candidates).unwrap_or(u64::MAX));
        let elapsed = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.total_latency_ns = self.total_latency_ns.saturating_add(elapsed);
        self.max_latency_ns = self.max_latency_ns.max(elapsed);
    }

    /// Exact aggregate candidate rate for the observed queries.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn candidate_rate(&self) -> f64 {
        if self.possible_candidates == 0 {
            0.0
        } else {
            self.candidates as f64 / self.possible_candidates as f64
        }
    }

    /// Mean observed latency per scalar or batch operation in milliseconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn average_operation_ms(&self) -> f64 {
        if self.operations == 0 {
            0.0
        } else {
            self.total_latency_ns as f64 / self.operations as f64 / 1_000_000.0
        }
    }
}

/// On-demand in-memory index diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LshStats {
    /// Number of live external keys.
    pub items: usize,
    /// Number of configured bands.
    pub bands: usize,
    /// Number of signature rows per band.
    pub rows: usize,
    /// Exact non-empty bucket distribution at observation time.
    pub buckets: BucketDistribution,
    /// Process-local query metrics when observability is enabled.
    pub queries: Option<QueryMetrics>,
}

#[derive(Debug, Default)]
struct QueryObserver {
    operations: AtomicU64,
    queries: AtomicU64,
    candidates: AtomicU64,
    possible_candidates: AtomicU64,
    total_latency_ns: AtomicU64,
    max_latency_ns: AtomicU64,
}

impl QueryObserver {
    fn record(
        &self,
        queries: usize,
        candidates: usize,
        possible_candidates: usize,
        elapsed: Duration,
    ) {
        self.operations.fetch_add(1, AtomicOrdering::Relaxed);
        self.queries.fetch_add(
            u64::try_from(queries).unwrap_or(u64::MAX),
            AtomicOrdering::Relaxed,
        );
        self.candidates.fetch_add(
            u64::try_from(candidates).unwrap_or(u64::MAX),
            AtomicOrdering::Relaxed,
        );
        self.possible_candidates.fetch_add(
            u64::try_from(possible_candidates).unwrap_or(u64::MAX),
            AtomicOrdering::Relaxed,
        );
        let elapsed = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.total_latency_ns
            .fetch_add(elapsed, AtomicOrdering::Relaxed);
        self.max_latency_ns
            .fetch_max(elapsed, AtomicOrdering::Relaxed);
    }

    fn snapshot(&self) -> QueryMetrics {
        QueryMetrics {
            operations: self.operations.load(AtomicOrdering::Relaxed),
            queries: self.queries.load(AtomicOrdering::Relaxed),
            candidates: self.candidates.load(AtomicOrdering::Relaxed),
            possible_candidates: self.possible_candidates.load(AtomicOrdering::Relaxed),
            total_latency_ns: self.total_latency_ns.load(AtomicOrdering::Relaxed),
            max_latency_ns: self.max_latency_ns.load(AtomicOrdering::Relaxed),
        }
    }
}

fn nearest_rank(sorted: &[u64], percentile: usize) -> u64 {
    // Split the product to compute ceil(n * percentile / 100) without overflow.
    let rank =
        (sorted.len() / 100) * percentile + ((sorted.len() % 100) * percentile).div_ceil(100);
    sorted[rank - 1]
}

/// Errors returned by the in-memory LSH index.
#[derive(Debug, Clone)]
pub enum LshError {
    /// The requested similarity threshold is not finite or is outside `(0, 1]`.
    InvalidThreshold { threshold: f64 },
    /// The requested signature length is not representable by Pari's current
    /// compatibility metadata.
    InvalidPermutationCount { requested: usize },
    /// Automatic parameter tuning is intentionally bounded; callers with very
    /// large signatures should supply explicit [`LshParams`].
    AutomaticTuningTooLarge { requested: usize, max: usize },
    /// Bands and rows are zero, overflow, or consume more values than the
    /// configured signature length.
    InvalidParams {
        bands: usize,
        rows: usize,
        num_perm: usize,
    },
    /// A supplied sketch was built from a different permutation seed.
    IncompatibleSeed { expected: u64, actual: u64 },
    /// A supplied sketch has a different signature length.
    IncompatiblePermutationCount { expected: usize, actual: usize },
    /// The external key already exists in the index or appears twice in one
    /// insertion batch.
    DuplicateKey { key: u64 },
    /// The append-only internal identifier space would be exhausted.
    TooManyItems,
    /// A scored query needs signatures the index did not store.
    SignaturesUnavailable,
    /// A scored-query filter is out of range.
    InvalidScoreFilter(ScoreFilterError),
}

impl fmt::Display for LshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidThreshold { threshold } => write!(
                formatter,
                "threshold must be finite and in (0, 1], got {threshold}"
            ),
            Self::InvalidPermutationCount { requested } => write!(
                formatter,
                "num_perm must be in 1..={}, got {requested}",
                u32::MAX
            ),
            Self::AutomaticTuningTooLarge { requested, max } => write!(
                formatter,
                "automatic LSH tuning supports at most {max} permutations, got {requested}; use explicit LshParams"
            ),
            Self::InvalidParams {
                bands,
                rows,
                num_perm,
            } => write!(
                formatter,
                "invalid LSH parameters: bands={bands}, rows={rows}, num_perm={num_perm}"
            ),
            Self::IncompatibleSeed { expected, actual } => write!(
                formatter,
                "incompatible MinHash seed: expected {expected}, got {actual}"
            ),
            Self::IncompatiblePermutationCount { expected, actual } => write!(
                formatter,
                "incompatible MinHash permutation count: expected {expected}, got {actual}"
            ),
            Self::DuplicateKey { key } => write!(formatter, "key {key} already exists in the index"),
            Self::TooManyItems => formatter.write_str("internal LSH item identifier space exhausted"),
            Self::SignaturesUnavailable => formatter.write_str(
                "this index does not store signatures for every candidate; build it with with_signature_storage()",
            ),
            Self::InvalidScoreFilter(error) => error.fmt(formatter),
        }
    }
}

impl Error for LshError {}

#[derive(Debug)]
struct IndexData {
    buckets: Vec<HashMap<u64, Bucket>>,
    key_to_id: HashMap<u64, u32>,
    id_to_key: Vec<Option<u64>>,
    band_hashes: Vec<Option<Vec<u64>>>,
    query_observer: Option<Box<QueryObserver>>,
    /// Signatures by internal id, widened to `u64`, when storage is enabled.
    signatures: Option<Vec<Option<Box<[u64]>>>>,
}

impl IndexData {
    fn new(bands: usize) -> Self {
        let buckets = std::iter::repeat_with(HashMap::new).take(bands).collect();
        Self {
            buckets,
            key_to_id: HashMap::new(),
            id_to_key: Vec::new(),
            band_hashes: Vec::new(),
            query_observer: None,
            signatures: None,
        }
    }

    fn remove(&mut self, key: u64) -> bool {
        let Some(&id) = self.key_to_id.get(&key) else {
            return false;
        };
        let Ok(index) = usize::try_from(id) else {
            return false;
        };
        if self.id_to_key.get(index).and_then(|slot| *slot) != Some(key) {
            return false;
        }
        let Some(hashes) = self.band_hashes.get_mut(index).and_then(Option::take) else {
            return false;
        };

        self.key_to_id.remove(&key);
        for (table, hash) in self.buckets.iter_mut().zip(hashes) {
            if table.get_mut(&hash).is_some_and(|ids| ids.remove(id)) {
                table.remove(&hash);
            }
        }
        if let Some(slot) = self.id_to_key.get_mut(index) {
            *slot = None;
        }
        if let Some(slot) = self
            .signatures
            .as_mut()
            .and_then(|signatures| signatures.get_mut(index))
        {
            *slot = None;
        }
        true
    }

    fn contains(&self, key: u64) -> bool {
        self.key_to_id.contains_key(&key)
    }

    fn len(&self) -> usize {
        self.key_to_id.len()
    }

    fn is_empty(&self) -> bool {
        self.key_to_id.is_empty()
    }

    fn set_observability(&mut self, enabled: bool) {
        self.query_observer = enabled.then(|| Box::new(QueryObserver::default()));
    }

    fn stats(&self, params: LshParams) -> LshStats {
        LshStats {
            items: self.len(),
            bands: params.bands,
            rows: params.rows,
            buckets: BucketDistribution::from_sizes(
                self.buckets
                    .iter()
                    .flat_map(|table| table.values().map(|ids| ids.len())),
            ),
            queries: self
                .query_observer
                .as_ref()
                .map(|observer| observer.snapshot()),
        }
    }

    fn ensure_capacity(&self, additional: usize) -> Result<(), LshError> {
        let projected = self
            .id_to_key
            .len()
            .checked_add(additional)
            .ok_or(LshError::TooManyItems)?;
        let max_items = usize::try_from(u32::MAX).unwrap_or(usize::MAX);
        if projected > max_items {
            return Err(LshError::TooManyItems);
        }
        Ok(())
    }

    /// Insert validated items, assigning internal ids in order.
    ///
    /// Each band table is independent, so for large batches the tables are
    /// filled on several threads, a group of bands each, while this thread
    /// records keys and band hashes. Every table receives its ids in the
    /// same order either way, so the index is the same.
    fn insert_validated(&mut self, items: Vec<ValidatedItem>) {
        let first = self.id_to_key.len();
        let id_of = |offset: usize| {
            u32::try_from(first + offset).expect("capacity validated before insertion")
        };
        let fill = |band: usize, table: &mut HashMap<u64, Bucket>| {
            for (offset, (_, hashes, _)) in items.iter().enumerate() {
                let id = id_of(offset);
                match table.entry(hashes[band]) {
                    std::collections::hash_map::Entry::Occupied(bucket) => {
                        bucket.into_mut().push(id);
                    }
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(Bucket::One(id));
                    }
                }
            }
        };
        // Asking for the CPU count reads the cgroup limits on Linux, which
        // costs more than a small insert: ask only for batches worth splitting.
        let threads = if items.len() < PARALLEL_INSERT_MIN_ITEMS {
            1
        } else {
            available_threads().min(self.buckets.len())
        };

        let Self {
            buckets,
            key_to_id,
            id_to_key,
            ..
        } = self;
        let record_keys = |key_to_id: &mut HashMap<u64, u32>, id_to_key: &mut Vec<Option<u64>>| {
            key_to_id.reserve(items.len());
            id_to_key.reserve(items.len());
            for (offset, (key, _, _)) in items.iter().enumerate() {
                key_to_id.insert(*key, id_of(offset));
                id_to_key.push(Some(*key));
            }
        };
        if threads < 2 {
            for (band, table) in buckets.iter_mut().enumerate() {
                fill(band, table);
            }
            record_keys(key_to_id, id_to_key);
        } else {
            let bands_per_thread = buckets.len().div_ceil(threads);
            std::thread::scope(|scope| {
                for (group, tables) in buckets.chunks_mut(bands_per_thread).enumerate() {
                    let fill = &fill;
                    scope.spawn(move || {
                        for (offset, table) in tables.iter_mut().enumerate() {
                            fill(group * bands_per_thread + offset, table);
                        }
                    });
                }
                record_keys(key_to_id, id_to_key);
            });
        }

        self.band_hashes.reserve(items.len());
        for (_, hashes, signature) in items {
            if let Some(signatures) = &mut self.signatures {
                signatures.push(signature);
            }
            self.band_hashes.push(Some(hashes));
        }
    }

    fn collect_candidate_ids(&self, hashes: &[u64], output: &mut HashSet<u32>) {
        for (table, hash) in self.buckets.iter().zip(hashes) {
            if let Some(ids) = table.get(hash) {
                output.extend(ids.iter().copied());
            }
        }
    }

    fn score_candidates(
        &self,
        candidates: &HashSet<u32>,
        query: &[u64],
        filter: ScoreFilter,
    ) -> Result<Vec<ScoredCandidate>, LshError> {
        let signatures = self
            .signatures
            .as_ref()
            .ok_or(LshError::SignaturesUnavailable)?;
        let mut scored = Vec::with_capacity(candidates.len());
        for id in candidates {
            let index =
                usize::try_from(*id).expect("u32 identifier fits usize on supported targets");
            let Some(Some(key)) = self.id_to_key.get(index) else {
                continue;
            };
            let signature = signatures
                .get(index)
                .and_then(Option::as_deref)
                .ok_or(LshError::SignaturesUnavailable)?;
            scored.push(ScoredCandidate {
                key: *key,
                similarity: signature_similarity(query, signature),
            });
        }
        Ok(filter.apply(scored))
    }

    fn keys_for_candidates(&self, candidates: &HashSet<u32>) -> Vec<u64> {
        let mut keys = Vec::with_capacity(candidates.len());
        for id in candidates {
            let index =
                usize::try_from(*id).expect("u32 identifier fits usize on supported targets");
            if let Some(Some(key)) = self.id_to_key.get(index) {
                keys.push(*key);
            }
        }
        keys.sort_unstable();
        keys
    }
}

/// An in-memory threshold LSH index for [`MinHash32`].
///
/// The index stores compact `u32` identifiers in hash buckets and keeps user
/// keys outside the hot bucket path. Query results are approximate LSH
/// candidates, sorted by external key for deterministic output; they are not
/// exact Jaccard verification results.
#[derive(Debug)]
pub struct LshIndex32 {
    threshold: f64,
    num_perm: usize,
    seed: u64,
    params: LshParams,
    data: IndexData,
}

/// An in-memory threshold LSH index for [`MinHash64`].
///
/// This is an explicit affine64 index: signature values are hashed at their
/// full `u64` width and are never narrowed to the affine32 domain. Query
/// results are approximate LSH candidates, sorted by external key for
/// deterministic output; they are not exact Jaccard verification results.
#[derive(Debug)]
pub struct LshIndex64 {
    threshold: f64,
    num_perm: usize,
    seed: u64,
    params: LshParams,
    data: IndexData,
}

macro_rules! impl_lsh_index {
    ($index:ident, $sketch:ty, $value:ty, $value_bytes:literal, $hash_band:ident) => {
        impl $index {
            /// Create an index and automatically choose bands and rows for `threshold`.
            ///
            /// Automatic tuning numerically minimizes equal-weight false-positive and
            /// false-negative probability area, following the same objective used by
            /// datasketch's `MinHash` LSH optimizer without requiring `SciPy` at runtime.
            pub fn new(threshold: f64, num_perm: usize, seed: u64) -> Result<Self, LshError> {
                let params = LshParams::tune(threshold, num_perm)?;
                Self::with_params(threshold, num_perm, seed, params)
            }

            /// Explain the configured LSH curve and modeled storage implications.
            ///
            /// This only uses configuration and the current item count. It does not
            /// scan bucket memberships.
            pub fn explain(&self) -> Result<LshPlan, LshPlanError> {
                planner::explain_lsh_with_value_bytes(
                    LshPlanOptions::new(
                        u64::try_from(self.len()).unwrap_or(u64::MAX),
                        self.threshold,
                        self.num_perm,
                    )
                    .storage_mode(StorageMode::Memory),
                    self.params,
                    $value_bytes,
                )
            }

            /// Create an index with explicit banding parameters.
            pub fn with_params(
                threshold: f64,
                num_perm: usize,
                seed: u64,
                params: LshParams,
            ) -> Result<Self, LshError> {
                params.validate(threshold, num_perm)?;
                Ok(Self {
                    threshold,
                    num_perm,
                    seed,
                    params,
                    data: IndexData::new(params.bands),
                })
            }

            /// Insert one key and signature.
            pub fn insert(&mut self, key: u64, sketch: &$sketch) -> Result<(), LshError> {
                self.insert_many(std::iter::once((key, sketch)))
            }

            /// Insert a batch atomically with respect to validation failures.
            ///
            /// The entire batch is checked for duplicate keys, incompatible signatures,
            /// and internal capacity before the first bucket is mutated.
            pub fn insert_many<'a>(
                &mut self,
                items: impl IntoIterator<Item = (u64, &'a $sketch)>,
            ) -> Result<(), LshError> {
                let items: Vec<_> = items.into_iter().collect();
                let mut batch_keys = HashSet::with_capacity(items.len());
                for (key, sketch) in &items {
                    if self.data.key_to_id.contains_key(key) || !batch_keys.insert(*key) {
                        return Err(LshError::DuplicateKey { key: *key });
                    }
                    self.ensure_compatible(sketch)?;
                }
                self.data.ensure_capacity(items.len())?;
                let store_signatures = self.data.signatures.is_some();
                let items = items
                    .into_iter()
                    .map(|(key, sketch)| {
                        let hashes = self.compute_band_hashes(sketch.signature());
                        let signature = store_signatures.then(|| widen(sketch.signature()));
                        (key, hashes, signature)
                    })
                    .collect();
                self.data.insert_validated(items);
                Ok(())
            }

            /// Keep each inserted item's full signature so queries can be scored.
            ///
            /// Call this before inserting: items inserted earlier have no stored
            /// signature, and a scored query that reaches one of them returns
            /// [`LshError::SignaturesUnavailable`]. Storage costs `num_perm`
            /// `u64` values per item.
            #[must_use]
            pub fn with_signature_storage(mut self) -> Self {
                if self.data.signatures.is_none() {
                    self.data.signatures = Some(vec![None; self.data.id_to_key.len()]);
                }
                self
            }

            /// Return whether this index stores signatures for scored queries.
            #[must_use]
            pub const fn stores_signatures(&self) -> bool {
                self.data.signatures.is_some()
            }

            /// Return the band hashes this index would bucket `sketch` under,
            /// one per band, without inserting it.
            ///
            /// Two sketches are candidates of each other exactly when they
            /// share a hash in the same band. This lets external tools, such
            /// as bounded-memory deduplication, bucket items the way the index
            /// does.
            pub fn band_hashes(&self, sketch: &$sketch) -> Result<Vec<u64>, LshError> {
                self.ensure_compatible(sketch)?;
                Ok(self.compute_band_hashes(sketch.signature()))
            }

            /// Query candidates with their estimated Jaccard similarity.
            ///
            /// Results are sorted by similarity, highest first, then by key.
            pub fn query_scored(
                &self,
                sketch: &$sketch,
                filter: ScoreFilter,
            ) -> Result<Vec<ScoredCandidate>, LshError> {
                let started = self.data.query_observer.as_ref().map(|_| Instant::now());
                filter.validate().map_err(LshError::InvalidScoreFilter)?;
                self.ensure_compatible(sketch)?;
                let hashes = self.compute_band_hashes(sketch.signature());
                let mut candidates = HashSet::new();
                self.data.collect_candidate_ids(&hashes, &mut candidates);
                let scored =
                    self.data
                        .score_candidates(&candidates, &widen(sketch.signature()), filter)?;
                if let (Some(observer), Some(started)) = (&self.data.query_observer, started) {
                    observer.record(1, scored.len(), self.len(), started.elapsed());
                }
                Ok(scored)
            }

            /// Query many signatures with similarity scores and one filter.
            pub fn query_scored_many<'a>(
                &self,
                sketches: impl IntoIterator<Item = &'a $sketch>,
                filter: ScoreFilter,
            ) -> Result<Vec<Vec<ScoredCandidate>>, LshError> {
                let started = self.data.query_observer.as_ref().map(|_| Instant::now());
                filter.validate().map_err(LshError::InvalidScoreFilter)?;
                if !self.stores_signatures() {
                    return Err(LshError::SignaturesUnavailable);
                }
                let mut output = Vec::new();
                let mut candidates = HashSet::new();
                let mut candidate_count = 0_usize;
                for sketch in sketches {
                    self.ensure_compatible(sketch)?;
                    let hashes = self.compute_band_hashes(sketch.signature());
                    candidates.clear();
                    self.data.collect_candidate_ids(&hashes, &mut candidates);
                    let scored = self.data.score_candidates(
                        &candidates,
                        &widen(sketch.signature()),
                        filter,
                    )?;
                    candidate_count = candidate_count.saturating_add(scored.len());
                    output.push(scored);
                }
                if let (Some(observer), Some(started)) = (&self.data.query_observer, started) {
                    observer.record(
                        output.len(),
                        candidate_count,
                        output.len().saturating_mul(self.len()),
                        started.elapsed(),
                    );
                }
                Ok(output)
            }

            /// Query approximate candidates for one signature.
            pub fn query(&self, sketch: &$sketch) -> Result<Vec<u64>, LshError> {
                let started = self.data.query_observer.as_ref().map(|_| Instant::now());
                self.ensure_compatible(sketch)?;
                let hashes = self.compute_band_hashes(sketch.signature());
                let mut candidates = HashSet::new();
                self.data.collect_candidate_ids(&hashes, &mut candidates);
                let output = self.data.keys_for_candidates(&candidates);
                if let (Some(observer), Some(started)) = (&self.data.query_observer, started) {
                    observer.record(1, output.len(), self.len(), started.elapsed());
                }
                Ok(output)
            }

            /// Query many signatures while reusing the candidate scratch set.
            pub fn query_many<'a>(
                &self,
                sketches: impl IntoIterator<Item = &'a $sketch>,
            ) -> Result<Vec<Vec<u64>>, LshError> {
                let started = self.data.query_observer.as_ref().map(|_| Instant::now());
                let mut output = Vec::new();
                let mut candidates = HashSet::new();
                let mut candidate_count = 0_usize;
                for sketch in sketches {
                    self.ensure_compatible(sketch)?;
                    let hashes = self.compute_band_hashes(sketch.signature());
                    candidates.clear();
                    self.data.collect_candidate_ids(&hashes, &mut candidates);
                    let keys = self.data.keys_for_candidates(&candidates);
                    candidate_count = candidate_count.saturating_add(keys.len());
                    output.push(keys);
                }
                if let (Some(observer), Some(started)) = (&self.data.query_observer, started) {
                    observer.record(
                        output.len(),
                        candidate_count,
                        output.len().saturating_mul(self.len()),
                        started.elapsed(),
                    );
                }
                Ok(output)
            }

            /// Remove a key if it exists, returning whether anything changed.
            pub fn remove(&mut self, key: u64) -> bool {
                self.data.remove(key)
            }

            /// Return whether an external key is currently indexed.
            #[must_use]
            pub fn contains(&self, key: u64) -> bool {
                self.data.contains(key)
            }

            /// Return the number of live keys.
            #[must_use]
            pub fn len(&self) -> usize {
                self.data.len()
            }

            /// Return whether the index contains no live keys.
            #[must_use]
            pub fn is_empty(&self) -> bool {
                self.data.is_empty()
            }

            /// Return the configured target threshold.
            #[must_use]
            pub const fn threshold(&self) -> f64 {
                self.threshold
            }

            /// Return the configured signature length.
            #[must_use]
            pub const fn num_perm(&self) -> usize {
                self.num_perm
            }

            /// Return the required `MinHash` seed.
            #[must_use]
            pub const fn seed(&self) -> u64 {
                self.seed
            }

            /// Return the selected banding parameters.
            #[must_use]
            pub const fn params(&self) -> LshParams {
                self.params
            }

            /// Enable or disable process-local query observation.
            pub fn set_observability(&mut self, enabled: bool) {
                self.data.set_observability(enabled);
            }

            /// Return exact on-demand bucket diagnostics and optional query metrics.
            #[must_use]
            pub fn stats(&self) -> LshStats {
                self.data.stats(self.params)
            }

            fn ensure_compatible(&self, sketch: &$sketch) -> Result<(), LshError> {
                if sketch.seed() != self.seed {
                    return Err(LshError::IncompatibleSeed {
                        expected: self.seed,
                        actual: sketch.seed(),
                    });
                }
                if sketch.num_perm() != self.num_perm {
                    return Err(LshError::IncompatiblePermutationCount {
                        expected: self.num_perm,
                        actual: sketch.num_perm(),
                    });
                }
                Ok(())
            }

            fn compute_band_hashes(&self, signature: &[$value]) -> Vec<u64> {
                let used = self
                    .params
                    .used_permutations()
                    .expect("validated LSH parameters cannot overflow");
                signature[..used]
                    .chunks_exact(self.params.rows)
                    .map($hash_band)
                    .collect()
            }
        }
    };
}

impl_lsh_index!(LshIndex32, MinHash32, u32, 4, hash_band32);
impl_lsh_index!(LshIndex64, MinHash64, u64, 8, hash_band64);

/// Internal ids of the items in one LSH bucket, in insertion order.
///
/// Most buckets of a large index hold one item, so one id is stored inline
/// and a vector is allocated only once a second id arrives. The enum is the
/// size of the vector alone.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Bucket {
    One(u32),
    Many(Vec<u32>),
}

impl Bucket {
    fn push(&mut self, id: u32) {
        match self {
            Self::One(first) => *self = Self::Many(vec![*first, id]),
            Self::Many(ids) => ids.push(id),
        }
    }

    /// Remove `id`; return whether the bucket is now empty.
    fn remove(&mut self, id: u32) -> bool {
        match self {
            Self::One(only) => *only == id,
            Self::Many(ids) => {
                ids.retain(|candidate| *candidate != id);
                match ids.as_slice() {
                    [] => true,
                    [only] => {
                        *self = Self::One(*only);
                        false
                    }
                    _ => false,
                }
            }
        }
    }
}

impl std::ops::Deref for Bucket {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        match self {
            Self::One(id) => std::slice::from_ref(id),
            Self::Many(ids) => ids,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Bucket>() == std::mem::size_of::<Vec<u32>>());

/// A validated item to insert: key, band hashes and optional stored signature.
type ValidatedItem = (u64, Vec<u64>, Option<Box<[u64]>>);

/// Threads the system makes available to this process.
fn available_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// Items per insert below which band tables are filled on the calling thread.
const PARALLEL_INSERT_MIN_ITEMS: usize = 1_024;

fn widen<T: Copy + Into<u64>>(values: &[T]) -> Box<[u64]> {
    values.iter().map(|value| (*value).into()).collect()
}

fn validate_threshold(threshold: f64) -> Result<(), LshError> {
    if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
        return Err(LshError::InvalidThreshold { threshold });
    }
    Ok(())
}

fn validate_num_perm(num_perm: usize) -> Result<(), LshError> {
    if num_perm == 0 || u32::try_from(num_perm).is_err() {
        return Err(LshError::InvalidPermutationCount {
            requested: num_perm,
        });
    }
    Ok(())
}

fn validate_params(params: LshParams, num_perm: usize) -> Result<(), LshError> {
    let Some(used) = params.used_permutations() else {
        return Err(LshError::InvalidParams {
            bands: params.bands,
            rows: params.rows,
            num_perm,
        });
    };
    if params.bands == 0 || params.rows == 0 || used > num_perm {
        return Err(LshError::InvalidParams {
            bands: params.bands,
            rows: params.rows,
            num_perm,
        });
    }
    Ok(())
}

fn optimize_params(threshold: f64, num_perm: usize) -> LshParams {
    let mut best_params = LshParams::new(1, 1);
    let mut best_error = f64::INFINITY;
    let mut best_used = 1;

    for bands in 1..=num_perm {
        for rows in 1..=(num_perm / bands) {
            let false_positive = simpson_integral(
                |similarity| candidate_probability(similarity, bands, rows),
                0.0,
                threshold,
            );
            let false_negative = simpson_integral(
                |similarity| 1.0 - candidate_probability(similarity, bands, rows),
                threshold,
                1.0,
            );
            let error = 0.5 * (false_positive + false_negative);
            let used = bands * rows;
            let better = match error.total_cmp(&best_error) {
                Ordering::Less => true,
                Ordering::Equal => used > best_used,
                Ordering::Greater => false,
            };
            if better {
                best_error = error;
                best_used = used;
                best_params = LshParams::new(bands, rows);
            }
        }
    }
    best_params
}

fn candidate_probability(similarity: f64, bands: usize, rows: usize) -> f64 {
    let bands = u32::try_from(bands).expect("validated permutation count bounds bands");
    let rows = u32::try_from(rows).expect("validated permutation count bounds rows");
    1.0 - (1.0 - similarity.powf(f64::from(rows))).powf(f64::from(bands))
}

fn simpson_integral(function: impl Fn(f64) -> f64, start: f64, end: f64) -> f64 {
    if start.total_cmp(&end) == Ordering::Equal {
        return 0.0;
    }
    debug_assert_eq!(AUTO_TUNE_INTEGRATION_SEGMENTS % 2, 0);
    let step = (end - start) / f64::from(AUTO_TUNE_INTEGRATION_SEGMENTS);
    let mut total = function(start) + function(end);
    for segment in 1..AUTO_TUNE_INTEGRATION_SEGMENTS {
        let x = start + f64::from(segment) * step;
        let weight = if segment % 2 == 0 { 2.0 } else { 4.0 };
        total += weight * function(x);
    }
    total * step / 3.0
}

fn hash_band32(values: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for value in values {
        hash ^= u64::from(*value);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= u64::try_from(values.len()).expect("band length is bounded by num_perm");
    avalanche64(hash)
}

fn hash_band64(values: &[u64]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for value in values {
        hash ^= *value;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= u64::try_from(values.len()).expect("band length is bounded by num_perm");
    avalanche64(hash)
}

fn avalanche64(mut value: u64) -> u64 {
    value ^= value >> 33;
    value = value.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    value ^= value >> 33;
    value = value.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    value ^ (value >> 33)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use pari_core::{MinHash32, MinHash64};

    use std::collections::HashMap;

    use super::{
        hash_band64, Bucket, BucketDistribution, LshError, LshIndex32, LshIndex64, LshParams,
        StorageMode,
    };

    #[test]
    fn band_hashes_decide_candidates_like_the_index() {
        let sketch = |values: std::ops::Range<u32>| {
            let mut sketch = MinHash32::new(64, 3).expect("sketch");
            for value in values {
                sketch.update(&value.to_le_bytes());
            }
            sketch
        };
        let mut index = LshIndex32::new(0.5, 64, 3).expect("index");
        let items: Vec<_> = (0..40_u32)
            .map(|item| sketch(item * 7..item * 7 + 30))
            .collect();
        for (key, item) in (0_u64..).zip(&items) {
            index.insert(key, item).expect("insert");
        }
        let hashes: Vec<_> = items
            .iter()
            .map(|item| index.band_hashes(item).expect("band hashes"))
            .collect();
        assert!(hashes.iter().all(|row| row.len() == index.params().bands));
        for (left, query) in items.iter().enumerate() {
            let candidates = index.query(query).expect("query");
            for right in 0..items.len() {
                let shares = hashes[left].iter().zip(&hashes[right]).any(|(a, b)| a == b);
                let key = u64::try_from(right).expect("key");
                assert_eq!(candidates.contains(&key), shares, "{left} {right}");
            }
        }
        let other = MinHash32::new(64, 4).expect("sketch");
        assert!(index.band_hashes(&other).is_err());
    }

    #[test]
    fn buckets_store_one_id_inline_and_keep_insertion_order() {
        let mut bucket = Bucket::One(7);
        assert_eq!(&*bucket, &[7]);
        bucket.push(3);
        bucket.push(9);
        assert_eq!(bucket, Bucket::Many(vec![7, 3, 9]));
        assert!(!bucket.remove(42), "absent ids leave the bucket alone");
        assert_eq!(&*bucket, &[7, 3, 9]);
        assert!(!bucket.remove(3));
        assert_eq!(&*bucket, &[7, 9]);
        assert!(!bucket.remove(7));
        assert_eq!(bucket, Bucket::One(9), "one remaining id moves back inline");
        assert!(!bucket.remove(1));
        assert!(bucket.remove(9), "removing the last id empties the bucket");

        // Removing keys from a shared bucket keeps queries consistent.
        let shared = sketch(0..50, 128, 4);
        let mut index =
            LshIndex32::with_params(0.5, 128, 4, LshParams::new(16, 8)).expect("valid index");
        index
            .insert_many([(1, &shared), (2, &shared), (3, &shared)])
            .expect("insert");
        assert!(index.remove(2));
        assert_eq!(index.query(&shared).expect("query"), vec![1, 3]);
        assert!(index.remove(1));
        // Buckets hold internal ids; key 3 has id 2.
        assert!(index
            .data
            .buckets
            .iter()
            .all(|table| table.values().all(|ids| matches!(ids, Bucket::One(2)))));
        assert!(index.remove(3));
        assert!(index.data.buckets.iter().all(HashMap::is_empty));
        assert!(index.query(&shared).expect("query").is_empty());
    }

    #[test]
    fn parallel_batch_insert_builds_the_same_index_as_single_inserts() {
        let items: Vec<(u64, MinHash32)> = (0..5_000_u64)
            .map(|key| {
                // Families of four keys share most values, so buckets fill.
                let base = (key / 4) * 100;
                (
                    key * 7 + 3,
                    sketch((base..base + 30).chain([base + 90 + key % 4]), 128, 9),
                )
            })
            .collect();
        let empty = || {
            LshIndex32::with_params(0.5, 128, 9, LshParams::new(16, 8))
                .expect("valid index")
                .with_signature_storage()
        };
        let mut batch = empty();
        batch
            .insert_many(items.iter().map(|(key, sketch)| (*key, sketch)))
            .expect("batch insert");
        let mut single = empty();
        for (key, sketch) in &items {
            single.insert(*key, sketch).expect("single insert");
        }

        assert_eq!(batch.data.buckets, single.data.buckets);
        assert_eq!(batch.data.key_to_id, single.data.key_to_id);
        assert_eq!(batch.data.id_to_key, single.data.id_to_key);
        assert_eq!(batch.data.band_hashes, single.data.band_hashes);
        assert_eq!(batch.data.signatures, single.data.signatures);
        assert!(batch
            .data
            .buckets
            .iter()
            .any(|table| table.values().any(|ids| ids.len() > 1)));
        for (_, sketch) in items.iter().step_by(97) {
            assert_eq!(
                batch.query(sketch).expect("query"),
                single.query(sketch).expect("query")
            );
        }
    }

    #[test]
    fn bucket_distribution_uses_exact_nearest_rank_summaries() {
        let distribution = BucketDistribution::from_sizes([1, 2, 3, 4, 100]);
        assert_eq!(distribution.buckets, 5);
        assert_eq!(distribution.memberships, 110);
        assert_eq!(distribution.minimum, 1);
        assert_eq!(distribution.p50, 3);
        assert_eq!(distribution.p95, 100);
        assert_eq!(distribution.p99, 100);
        assert_eq!(distribution.maximum, 100);
        assert!((distribution.average_members() - 22.0).abs() < f64::EPSILON);
        assert_eq!(BucketDistribution::from_sizes([]).buckets, 0);
    }

    #[test]
    fn size_count_distributions_match_expanded_sizes() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for length in [0_usize, 1, 2, 7, 99, 100, 101, 1_000, 5_003] {
            let sizes: Vec<usize> = (0..length)
                .map(|_| usize::try_from(next() % 40).expect("small"))
                .collect();
            let mut counts = std::collections::HashMap::<u64, u64>::new();
            for size in &sizes {
                *counts
                    .entry(u64::try_from(*size).expect("small"))
                    .or_default() += 1;
            }
            // Split each size's count across two pairs to exercise merging.
            let pairs = counts
                .into_iter()
                .flat_map(|(size, count)| [(size, count / 2), (size, count - count / 2)]);
            assert_eq!(
                BucketDistribution::from_size_counts(pairs),
                BucketDistribution::from_sizes(sizes),
                "{length} sizes"
            );
        }
        assert_eq!(
            BucketDistribution::from_size_counts([(0, 5), (3, 0)]),
            BucketDistribution::default()
        );
    }

    #[test]
    fn bucket_percentiles_use_one_based_nearest_ranks() {
        for (count, expected) in [
            (1, (1, 1, 1)),
            (2, (1, 2, 2)),
            (20, (10, 19, 20)),
            (100, (50, 95, 99)),
            (101, (51, 96, 100)),
        ] {
            let distribution = BucketDistribution::from_sizes((0..=count).rev());
            assert_eq!(
                (distribution.p50, distribution.p95, distribution.p99),
                expected,
                "percentiles for {count} non-empty buckets"
            );
        }
        assert_eq!(
            BucketDistribution::from_sizes([0, 0]),
            BucketDistribution::default()
        );
    }

    #[test]
    fn query_observation_is_opt_in_and_batch_aggregated() {
        let first = sketch(0..40, 64, 7);
        let near = sketch(0..35, 64, 7);
        let far = sketch(100..140, 64, 7);
        let mut index = LshIndex32::new(0.8, 64, 7).expect("index");
        index
            .insert_many([(1, &first), (2, &near), (3, &far)])
            .expect("insert");
        assert!(index.stats().queries.is_none());

        index.set_observability(true);
        let scalar = index.query(&first).expect("scalar query");
        let batch = index.query_many([&first, &far]).expect("batch query");
        let stats = index.stats();
        let queries = stats.queries.expect("observability enabled");
        assert_eq!(queries.operations, 2);
        assert_eq!(queries.queries, 3);
        assert_eq!(
            queries.candidates,
            u64::try_from(scalar.len() + batch.iter().map(Vec::len).sum::<usize>())
                .expect("small count")
        );
        assert_eq!(queries.possible_candidates, 9);
        assert!(queries.candidate_rate() > 0.0);
        assert!(queries.total_latency_ns > 0);
        assert_eq!(
            stats.buckets.memberships,
            3 * u64::try_from(index.params().bands).expect("small band count")
        );

        index.set_observability(false);
        assert!(index.stats().queries.is_none());
    }

    fn sketch(values: impl IntoIterator<Item = u64>, num_perm: usize, seed: u64) -> MinHash32 {
        let mut sketch = MinHash32::new(num_perm, seed).expect("valid test sketch");
        for value in values {
            sketch.update(&value.to_le_bytes());
        }
        sketch
    }

    fn sketch64(values: impl IntoIterator<Item = u64>, num_perm: usize, seed: u64) -> MinHash64 {
        let mut sketch = MinHash64::new(num_perm, seed).expect("valid test sketch");
        for value in values {
            sketch.update(&value.to_le_bytes());
        }
        sketch
    }

    #[test]
    fn automatic_tuning_is_stable() {
        let index = LshIndex32::new(0.8, 128, 7).expect("valid index");
        assert_eq!(index.params(), LshParams::new(9, 13));
        assert_eq!(index.params().used_permutations(), Some(117));
    }

    #[test]
    fn invalid_threshold_and_params_fail_cleanly() {
        assert!(matches!(
            LshIndex32::new(f64::NAN, 128, 1),
            Err(LshError::InvalidThreshold { .. })
        ));
        assert!(matches!(
            LshIndex32::with_params(0.8, 128, 1, LshParams::new(33, 4)),
            Err(LshError::InvalidParams { .. })
        ));
    }

    #[test]
    fn query_finds_near_candidate_and_rejects_distant_item() {
        let query = sketch(0..100, 128, 7);
        let similar = sketch((0..90).chain(100..110), 128, 7);
        let distant = sketch(1_000..1_100, 128, 7);
        let mut index =
            LshIndex32::with_params(0.8, 128, 7, LshParams::new(32, 4)).expect("valid index");
        index
            .insert_many([(20, &similar), (30, &distant)])
            .expect("valid batch");

        assert_eq!(index.query(&query).expect("compatible query"), vec![20]);
    }

    #[test]
    fn remove_cleans_membership_and_buckets() {
        let signature = sketch(0..100, 128, 3);
        let mut index =
            LshIndex32::with_params(0.8, 128, 3, LshParams::new(32, 4)).expect("valid index");
        index.insert(7, &signature).expect("valid insert");
        assert!(index.contains(7));
        assert_eq!(index.query(&signature).expect("compatible query"), vec![7]);

        assert!(index.remove(7));
        assert!(!index.contains(7));
        assert!(index
            .query(&signature)
            .expect("compatible query")
            .is_empty());
        assert!(!index.remove(7));
        assert!(index.is_empty());
    }

    #[test]
    fn scalar_and_batch_paths_are_equivalent() {
        let first = sketch(0..100, 128, 9);
        let second = sketch(50..150, 128, 9);
        let third = sketch(1_000..1_100, 128, 9);
        let params = LshParams::new(32, 4);
        let mut scalar = LshIndex32::with_params(0.8, 128, 9, params).expect("valid index");
        let mut batch = LshIndex32::with_params(0.8, 128, 9, params).expect("valid index");

        scalar.insert(1, &first).expect("valid insert");
        scalar.insert(2, &second).expect("valid insert");
        scalar.insert(3, &third).expect("valid insert");
        batch
            .insert_many([(1, &first), (2, &second), (3, &third)])
            .expect("valid batch");

        let queries = [&first, &second, &third];
        assert_eq!(
            scalar.query_many(queries).expect("compatible queries"),
            batch.query_many(queries).expect("compatible queries")
        );
    }

    #[test]
    fn batch_validation_is_atomic() {
        let first = sketch(0..100, 128, 5);
        let second = sketch(50..150, 128, 5);
        let mut index =
            LshIndex32::with_params(0.8, 128, 5, LshParams::new(32, 4)).expect("valid index");
        index.insert(1, &first).expect("valid insert");

        assert!(matches!(
            index.insert_many([(2, &second), (1, &first)]),
            Err(LshError::DuplicateKey { key: 1 })
        ));
        assert_eq!(index.len(), 1);
        assert!(!index.contains(2));

        let mut empty =
            LshIndex32::with_params(0.8, 128, 5, LshParams::new(32, 4)).expect("valid index");
        assert!(matches!(
            empty.insert_many([(2, &first), (2, &second)]),
            Err(LshError::DuplicateKey { key: 2 })
        ));
        assert!(empty.is_empty());
    }

    #[test]
    fn incompatible_signatures_fail_before_mutation_or_query() {
        let expected = sketch(0..100, 128, 5);
        let wrong_seed = sketch(0..100, 128, 6);
        let wrong_length = sketch(0..100, 64, 5);
        let mut index =
            LshIndex32::with_params(0.8, 128, 5, LshParams::new(32, 4)).expect("valid index");
        index.insert(1, &expected).expect("valid insert");

        assert!(matches!(
            index.query(&wrong_seed),
            Err(LshError::IncompatibleSeed {
                expected: 5,
                actual: 6
            })
        ));
        assert!(matches!(
            index.insert(2, &wrong_length),
            Err(LshError::IncompatiblePermutationCount {
                expected: 128,
                actual: 64
            })
        ));
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn query_output_is_sorted_by_external_key() {
        let signature = sketch(0..100, 128, 4);
        let mut index =
            LshIndex32::with_params(0.8, 128, 4, LshParams::new(32, 4)).expect("valid index");
        index
            .insert_many([(9, &signature), (1, &signature), (5, &signature)])
            .expect("valid batch");
        assert_eq!(
            index.query(&signature).expect("compatible query"),
            vec![1, 5, 9]
        );
    }

    #[test]
    fn immutable_queries_can_run_concurrently() {
        let signature = sketch(0..100, 128, 12);
        let mut index =
            LshIndex32::with_params(0.8, 128, 12, LshParams::new(32, 4)).expect("valid index");
        index.insert(42, &signature).expect("valid insert");

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let index_ref = &index;
                let query_ref = &signature;
                handles.push(scope.spawn(move || index_ref.query(query_ref).expect("valid query")));
            }
            for handle in handles {
                assert_eq!(
                    handle.join().expect("query thread should not panic"),
                    vec![42]
                );
            }
        });
    }

    #[test]
    fn affine64_band_hash_is_stable_and_uses_upper_bits() {
        let values = [0x0000_0001_0000_0002, 0xFEDC_BA98_7654_3210];
        assert_eq!(hash_band64(&values), 0x7798_AC83_D0A3_B103);
        assert_ne!(
            hash_band64(&values),
            hash_band64(&[0x0000_0000_0000_0002, 0x0000_0000_7654_3210])
        );
    }

    #[test]
    fn index64_finds_controlled_affine64_candidates() {
        let query = sketch64(0..100, 128, 7);
        let near = sketch64((0..90).chain(100..110), 128, 7);
        let far = sketch64(1_000..1_100, 128, 7);
        let mut index = LshIndex64::with_params(0.8, 128, 7, LshParams::new(32, 4)).expect("index");
        index
            .insert_many([(20, &near), (30, &far)])
            .expect("valid batch");

        assert_eq!(index.query(&query).expect("compatible query"), vec![20]);
        assert_eq!(
            index.query_many([&query, &far]).expect("query batch"),
            vec![vec![20], vec![30]]
        );
    }

    #[test]
    fn index64_scalar_batch_and_sorted_result_parity() {
        let first = sketch64(0..100, 128, 9);
        let second = sketch64(50..150, 128, 9);
        let third = sketch64(1_000..1_100, 128, 9);
        let params = LshParams::new(32, 4);
        let mut scalar = LshIndex64::with_params(0.8, 128, 9, params).expect("index");
        let mut batch = LshIndex64::with_params(0.8, 128, 9, params).expect("index");

        scalar.insert(9, &first).expect("insert");
        scalar.insert(1, &first).expect("insert");
        scalar.insert(5, &second).expect("insert");
        scalar.insert(30, &third).expect("insert");
        batch
            .insert_many([(9, &first), (1, &first), (5, &second), (30, &third)])
            .expect("batch");

        let queries = [&first, &second, &third];
        assert_eq!(
            scalar.query_many(queries).expect("queries"),
            batch.query_many(queries).expect("queries")
        );
        assert_eq!(batch.query(&first).expect("query"), vec![1, 5, 9]);
    }

    #[test]
    fn index64_batch_validation_is_atomic() {
        let expected = sketch64(0..100, 128, 5);
        let second = sketch64(50..150, 128, 5);
        let wrong_seed = sketch64(0..100, 128, 6);
        let wrong_length = sketch64(0..100, 64, 5);
        let mut index = LshIndex64::with_params(0.8, 128, 5, LshParams::new(32, 4)).expect("index");
        index.insert(1, &expected).expect("insert");

        assert!(matches!(
            index.insert_many([(2, &second), (1, &expected)]),
            Err(LshError::DuplicateKey { key: 1 })
        ));
        assert!(!index.contains(2));
        assert!(matches!(
            index.insert_many([(2, &second), (3, &wrong_seed)]),
            Err(LshError::IncompatibleSeed {
                expected: 5,
                actual: 6
            })
        ));
        assert!(!index.contains(2));
        assert!(!index.contains(3));
        assert!(matches!(
            index.query(&wrong_length),
            Err(LshError::IncompatiblePermutationCount {
                expected: 128,
                actual: 64
            })
        ));
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn index64_removal_stats_observability_and_explain_match_contract() {
        let first = sketch64(0..100, 128, 12);
        let second = sketch64(0..100, 128, 12);
        let mut index = LshIndex64::new(0.8, 128, 12).expect("index");
        assert!((index.threshold() - 0.8).abs() < f64::EPSILON);
        assert_eq!(index.num_perm(), 128);
        assert_eq!(index.seed(), 12);
        assert_eq!(index.params(), LshParams::new(9, 13));
        assert!(index.is_empty());
        index
            .insert_many([(2, &first), (1, &second)])
            .expect("insert");
        assert!(index.contains(2));
        assert!(index.stats().queries.is_none());

        index.set_observability(true);
        assert_eq!(index.query(&first).expect("query"), vec![1, 2]);
        let stats = index.stats();
        assert_eq!(stats.items, 2);
        assert_eq!(stats.bands, index.params().bands);
        assert_eq!(stats.rows, index.params().rows);
        assert_eq!(stats.buckets.memberships, 18);
        let queries = stats.queries.expect("observability");
        assert_eq!(queries.operations, 1);
        assert_eq!(queries.queries, 1);
        assert_eq!(queries.candidates, 2);
        assert_eq!(queries.possible_candidates, 2);
        assert!(queries.total_latency_ns > 0);

        let plan = index.explain().expect("explain");
        assert_eq!(plan.expected_items, 2);
        assert_eq!(plan.params, index.params());
        assert_eq!(plan.sizes.signature_bytes_per_item, 1_024);
        assert_eq!(plan.requested_storage, StorageMode::Memory);

        assert!(index.remove(2));
        assert!(!index.remove(2));
        assert!(!index.contains(2));
        assert_eq!(index.query(&first).expect("query"), vec![1]);
    }

    #[test]
    fn index64_immutable_queries_can_run_concurrently() {
        let signature = sketch64(0..100, 128, 21);
        let mut index =
            LshIndex64::with_params(0.8, 128, 21, LshParams::new(32, 4)).expect("index");
        index.insert(42, &signature).expect("insert");

        thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| index.query(&signature).expect("query")))
                .collect();
            for handle in handles {
                assert_eq!(handle.join().expect("query thread"), vec![42]);
            }
        });
    }
}
