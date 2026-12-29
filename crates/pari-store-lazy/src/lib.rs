#![forbid(unsafe_code)]
//! Read-only affine32 and affine64 paged bucket storage for Pari similarity indexes.
//!
//! Lazy indexes use the canonical bucket-segment codec from `pari-format`.
//! Reopening validates every bucket directory but keeps only a compact
//! [`pari_format::BucketDirectory`] in memory, about 4.6 bytes per bucket.
//! Directory entries and membership vectors stay on disk until a query
//! touches the corresponding bucket. The same persisted files retain
//! `BandHashes`, so mutable store implementations can reopen and compact them
//! without format conversion.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    error::Error,
    ffi::OsString,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use crc32fast::Hasher;
use pari_core::{MinHash32, MinHash64};
use pari_format::{
    bucket_record_size, encode_bucket_segment, read_bucket_members, Algorithm, BucketDirectory,
    BucketError, BucketKey, BucketRecord, CodecId, FileLayout, FormatError, IndexFile,
    IndexMetadata, LayoutError, Section, SectionDescriptor, SectionKind, SignatureScheme,
    BUCKET_SEGMENT_HEADER_BYTES, BUCKET_SEGMENT_TARGET_BYTES,
};
use pari_format::{
    decode_signature_segment, read_signature_row, validate_signature_coverage, SignatureError,
    SignatureSegment,
};
use pari_index::{
    explain_lsh, explain_lsh64, signature_similarity, BucketDistribution, LshError, LshParams,
    LshPlan, LshPlanError, LshPlanOptions, QueryMetrics, ScoreFilter, ScoredCandidate, StorageMode,
};
use same_file::Handle;

const U64_BYTES: usize = 8;
const CHECKSUM_BUFFER_BYTES: usize = 64 * 1024;
const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
const TEMPORARY_CREATE_ATTEMPTS: usize = 128;

static NEXT_TEMPORARY_ID: AtomicU64 = AtomicU64::new(0);

/// Errors returned by the lazy local store.
#[derive(Debug)]
pub enum LazyStoreError {
    /// Filesystem I/O failed.
    Io(io::Error),
    /// The lazy file-layout reader rejected the outer container.
    Layout(LayoutError),
    /// Encoding a versioned Pari container failed.
    Format(FormatError),
    /// The canonical bucket-segment codec rejected persisted bucket data.
    Bucket(BucketError),
    /// LSH metadata is invalid or incompatible.
    Index(LshError),
    /// Storage-specific payload invariants were violated.
    InvalidSnapshot { reason: &'static str },
    /// Integer conversion or checked layout arithmetic overflowed.
    LengthOverflow,
    /// The destination already exists and is not overwritten implicitly.
    AlreadyExists(PathBuf),
    /// Cleanup failed while handling an earlier publication error.
    Cleanup {
        original: Box<LazyStoreError>,
        cleanup: Box<LazyStoreError>,
    },
    /// A supplied sketch uses a different `MinHash` seed.
    IncompatibleSeed { expected: u64, actual: u64 },
    /// A supplied sketch uses a different signature length.
    IncompatiblePermutationCount { expected: usize, actual: usize },
    /// Persisted signature sections are malformed.
    Signature(SignatureError),
    /// Scored queries need a file written with stored signatures.
    SignaturesUnavailable,
    /// A scored-query filter is out of range.
    InvalidScoreFilter { reason: &'static str },
}

impl fmt::Display for LazyStoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "lazy Pari store I/O failed: {error}"),
            Self::Layout(error) => error.fmt(formatter),
            Self::Format(error) => error.fmt(formatter),
            Self::Bucket(error) => error.fmt(formatter),
            Self::Index(error) => error.fmt(formatter),
            Self::InvalidSnapshot { reason } => {
                write!(formatter, "invalid lazy Pari snapshot: {reason}")
            }
            Self::LengthOverflow => formatter.write_str("lazy store layout arithmetic overflowed"),
            Self::AlreadyExists(path) => write!(
                formatter,
                "lazy store destination already exists: {}",
                path.display()
            ),
            Self::Cleanup { original, cleanup } => {
                write!(formatter, "{original}; cleanup also failed: {cleanup}")
            }
            Self::IncompatibleSeed { expected, actual } => write!(
                formatter,
                "incompatible MinHash seed: expected {expected}, got {actual}"
            ),
            Self::IncompatiblePermutationCount { expected, actual } => write!(
                formatter,
                "incompatible MinHash permutation count: expected {expected}, got {actual}"
            ),
            Self::Signature(error) => write!(formatter, "invalid stored signatures: {error}"),
            Self::SignaturesUnavailable => formatter.write_str(
                "this index file does not store signatures; build it with stored signatures to get similarity scores",
            ),
            Self::InvalidScoreFilter { reason } => {
                write!(formatter, "invalid similarity filter: {reason}")
            }
        }
    }
}

impl Error for LazyStoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Layout(error) => Some(error),
            Self::Format(error) => Some(error),
            Self::Bucket(error) => Some(error),
            Self::Index(error) => Some(error),
            Self::Cleanup { original, .. } => Some(original.as_ref()),
            Self::Signature(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for LazyStoreError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<LayoutError> for LazyStoreError {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

impl From<FormatError> for LazyStoreError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<BucketError> for LazyStoreError {
    fn from(error: BucketError) -> Self {
        Self::Bucket(error)
    }
}

impl From<SignatureError> for LazyStoreError {
    fn from(error: SignatureError) -> Self {
        Self::Signature(error)
    }
}

impl From<LshError> for LazyStoreError {
    fn from(error: LshError) -> Self {
        Self::Index(error)
    }
}

/// Observable lazy-open state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LazyStats {
    /// Number of live keys encoded by the source snapshot.
    pub items: usize,
    /// Number of distinct buckets in the snapshot.
    pub buckets: usize,
    /// Number of LSH bands.
    pub bands: usize,
    /// Number of rows per band.
    pub rows: usize,
    /// Committed file bytes: the snapshot and its delta generations.
    pub file_bytes: u64,
    /// Number of delta generations appended after the snapshot.
    pub delta_generations: usize,
    /// Exact stored bucket membership distribution.
    pub distribution: BucketDistribution,
    /// Process-local query metrics when observability is enabled.
    pub queries: Option<QueryMetrics>,
}

#[derive(Debug)]
struct LazyIndexCore {
    file: File,
    layout: FileLayout,
    /// The base snapshot (index 0) and each appended delta generation.
    generations: Vec<LazyGeneration>,
    /// Base-snapshot keys, sorted.
    keys: Vec<u64>,
    /// Base keys whose base memberships are not live: removed, or stored
    /// again by a later generation.
    suppressed: HashSet<u64>,
    /// Generation index of each live key that a delta generation stores.
    homes: HashMap<u64, u32>,
    item_count: usize,
    num_perm: usize,
    seed: u64,
    params: LshParams,
    query_metrics: Option<QueryMetrics>,
    stores_signatures: bool,
}

/// One committed generation's bucket directory and stored signatures.
#[derive(Debug)]
struct LazyGeneration {
    bucket_sections: Vec<SectionDescriptor>,
    directory: BucketDirectory,
    signatures: Option<LazySignatures>,
}

/// Stored signature rows located through the file's key order.
#[derive(Debug)]
struct LazySignatures {
    /// `(key, row)` pairs sorted by key; rows follow the keys sections.
    rows: Vec<(u64, u64)>,
    segments: Vec<SignatureSegment>,
}

impl LazySignatures {
    fn locate(&self, key: u64) -> Option<(SignatureSegment, u64)> {
        let row = self
            .rows
            .binary_search_by_key(&key, |(candidate, _)| *candidate)
            .ok()
            .map(|index| self.rows[index].1)?;
        let index = self
            .segments
            .partition_point(|segment| segment.first_row() <= row);
        let segment = self.segments.get(index.checked_sub(1)?)?;
        segment.contains_row(row).then_some((*segment, row))
    }
}

impl LazyIndexCore {
    fn open(
        path: impl AsRef<Path>,
        expected_scheme: Option<SignatureScheme>,
    ) -> Result<Self, LazyStoreError> {
        let mut file = File::open(path)?;
        let layout = FileLayout::read_with_generations(&mut file)?;
        validate_metadata(layout.metadata(), expected_scheme)?;
        let keys_sections = key_sections(layout.sections())?;
        let bucket_sections = collect_bucket_sections(layout.sections(), false)?;
        if bucket_sections.is_empty() {
            return Err(LazyStoreError::InvalidSnapshot {
                reason: "missing required bucket sections; open and sync an older snapshot with a writable index to upgrade it",
            });
        }

        let mut keys = Vec::new();
        for descriptor in keys_sections {
            keys.extend(read_source_keys_in_file_order(
                &layout, &mut file, descriptor,
            )?);
        }
        let signatures = read_lazy_signatures(&layout, layout.sections(), &mut file, &keys)?;
        keys.sort_unstable();
        if keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(LazyStoreError::InvalidSnapshot {
                reason: "duplicate key in persisted keys section",
            });
        }
        let item_count = keys.len();
        let num_perm = usize::try_from(layout.metadata().num_perm())
            .map_err(|_| LazyStoreError::LengthOverflow)?;
        let bands = usize::try_from(layout.metadata().bands())
            .map_err(|_| LazyStoreError::LengthOverflow)?;
        let rows = usize::try_from(layout.metadata().rows())
            .map_err(|_| LazyStoreError::LengthOverflow)?;
        let seed = layout.metadata().seed();
        let threshold = layout.metadata().threshold();
        let params = LshParams::new(bands, rows);
        validate_lsh_configuration(
            layout.metadata().signature_scheme(),
            threshold,
            num_perm,
            seed,
            params,
        )?;

        let directory = BucketDirectory::read(&layout, &mut file, &bucket_sections, bands)?;
        let stores_signatures = signatures.is_some();

        let mut index = Self {
            file,
            layout,
            generations: vec![LazyGeneration {
                bucket_sections,
                directory,
                signatures,
            }],
            keys,
            suppressed: HashSet::new(),
            homes: HashMap::new(),
            item_count,
            num_perm,
            seed,
            params,
            query_metrics: None,
            stores_signatures,
        };
        index.replay_deltas()?;
        Ok(index)
    }

    /// Load each committed delta generation and apply its changes in order.
    fn replay_deltas(&mut self) -> Result<(), LazyStoreError> {
        let bands = self.params.bands;
        for index in 1..=self.layout.deltas().len() {
            let sections = self.layout.deltas()[index - 1].sections().to_vec();
            let home = u32::try_from(index).map_err(|_| LazyStoreError::LengthOverflow)?;
            let mut tombstone_sections = sections
                .iter()
                .filter(|descriptor| descriptor.kind() == SectionKind::Tombstones);
            let (Some(tombstones), None) = (tombstone_sections.next(), tombstone_sections.next())
            else {
                return Err(LazyStoreError::InvalidSnapshot {
                    reason: "delta must have exactly one tombstone section",
                });
            };
            let tombstones = read_keys(&self.layout, &mut self.file, *tombstones)?;
            if tombstones.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(LazyStoreError::InvalidSnapshot {
                    reason: "delta tombstones are not strictly ascending",
                });
            }
            for key in tombstones {
                if self.homes.remove(&key).is_none() {
                    if !self.is_live_in(0, key) {
                        return Err(LazyStoreError::InvalidSnapshot {
                            reason: "delta removes a key that is not live",
                        });
                    }
                    self.suppressed.insert(key);
                }
            }
            let mut keys = Vec::new();
            for descriptor in key_sections(&sections)? {
                keys.extend(read_keys(&self.layout, &mut self.file, descriptor)?);
            }
            for key in &keys {
                if self.homes.contains_key(key) || self.is_live_in(0, *key) {
                    return Err(LazyStoreError::InvalidSnapshot {
                        reason: "delta inserts a key that is already live",
                    });
                }
                if self.keys.binary_search(key).is_ok() {
                    self.suppressed.insert(*key);
                }
                self.homes.insert(*key, home);
            }
            let signatures = read_lazy_signatures(&self.layout, &sections, &mut self.file, &keys)?;
            if signatures.is_some() != self.stores_signatures {
                return Err(LazyStoreError::InvalidSnapshot {
                    reason: "delta signature sections do not match the snapshot",
                });
            }
            let bucket_sections = collect_bucket_sections(&sections, true)?;
            let directory =
                BucketDirectory::read(&self.layout, &mut self.file, &bucket_sections, bands)?;
            if keys.is_empty() != directory.is_empty() {
                return Err(LazyStoreError::InvalidSnapshot {
                    reason: "delta bucket memberships do not match its keys",
                });
            }
            self.generations.push(LazyGeneration {
                bucket_sections,
                directory,
                signatures,
            });
        }
        self.item_count = self
            .keys
            .len()
            .checked_sub(self.suppressed.len())
            .and_then(|count| count.checked_add(self.homes.len()))
            .ok_or(LazyStoreError::LengthOverflow)?;
        Ok(())
    }

    /// Return whether `key`'s live memberships are stored by generation `index`.
    fn is_live_in(&self, index: usize, key: u64) -> bool {
        if index == 0 {
            self.keys.binary_search(&key).is_ok() && !self.suppressed.contains(&key)
        } else {
            self.homes
                .get(&key)
                .is_some_and(|home| usize::try_from(*home).is_ok_and(|home| home == index))
        }
    }

    /// Return the generation that stores `key`'s live memberships.
    fn home_of(&self, key: u64) -> Option<usize> {
        match self.homes.get(&key) {
            Some(home) => usize::try_from(*home).ok(),
            None => self.is_live_in(0, key).then_some(0),
        }
    }

    fn validate_scoring(&self, filter: ScoreFilter) -> Result<(), LazyStoreError> {
        filter
            .validate()
            .map_err(|error| LazyStoreError::InvalidScoreFilter {
                reason: error.reason(),
            })?;
        if !self.stores_signatures {
            return Err(LazyStoreError::SignaturesUnavailable);
        }
        Ok(())
    }

    fn query_scored(
        &mut self,
        hashes: &[u64],
        query: &[u64],
        filter: ScoreFilter,
    ) -> Result<Vec<ScoredCandidate>, LazyStoreError> {
        let mut candidates = HashSet::new();
        self.collect_candidates(hashes, &mut candidates)?;
        let mut keys: Vec<_> = candidates.into_iter().collect();
        keys.sort_unstable();
        let mut scored = Vec::with_capacity(keys.len());
        for key in keys {
            let (segment, row) = self
                .home_of(key)
                .and_then(|home| self.generations.get(home)?.signatures.as_ref()?.locate(key))
                .ok_or(LazyStoreError::InvalidSnapshot {
                    reason: "live key has no stored signature",
                })?;
            let row_values = read_signature_row(&self.layout, &mut self.file, segment, row)?;
            scored.push(ScoredCandidate {
                key,
                similarity: signature_similarity(query, &row_values),
            });
        }
        Ok(filter.apply(scored))
    }

    fn query_hashes(
        &mut self,
        hashes: &[u64],
        started: Option<Instant>,
    ) -> Result<Vec<u64>, LazyStoreError> {
        let mut candidates = HashSet::new();
        self.collect_candidates(hashes, &mut candidates)?;
        let mut output: Vec<_> = candidates.into_iter().collect();
        output.sort_unstable();
        if let (Some(metrics), Some(started)) = (&mut self.query_metrics, started) {
            metrics.record(1, output.len(), self.item_count, started.elapsed());
        }
        Ok(output)
    }

    fn query_hashes_many(
        &mut self,
        hashes_by_query: impl IntoIterator<Item = Vec<u64>>,
        started: Option<Instant>,
    ) -> Result<Vec<Vec<u64>>, LazyStoreError> {
        let mut results = Vec::new();
        let mut candidates = HashSet::new();
        let mut candidate_count = 0_usize;
        for hashes in hashes_by_query {
            candidates.clear();
            self.collect_candidates(&hashes, &mut candidates)?;
            let mut output: Vec<_> = candidates.iter().copied().collect();
            output.sort_unstable();
            candidate_count = candidate_count.saturating_add(output.len());
            results.push(output);
        }
        if let (Some(metrics), Some(started)) = (&mut self.query_metrics, started) {
            metrics.record(
                results.len(),
                candidate_count,
                results.len().saturating_mul(self.item_count),
                started.elapsed(),
            );
        }
        Ok(results)
    }

    fn set_observability(&mut self, enabled: bool) {
        self.query_metrics = enabled.then(QueryMetrics::default);
    }

    fn explain(&self) -> Result<LshPlan, LshPlanError> {
        let options = LshPlanOptions::new(
            u64::try_from(self.item_count).unwrap_or(u64::MAX),
            self.layout.metadata().threshold(),
            self.num_perm,
        )
        .storage_mode(StorageMode::Lazy);
        match self.layout.metadata().signature_scheme() {
            SignatureScheme::PariAffine32V1 => explain_lsh(options, self.params),
            SignatureScheme::PariAffine64V1 => explain_lsh64(options, self.params),
        }
    }

    fn stats(&self) -> LazyStats {
        LazyStats {
            items: self.item_count,
            buckets: self.generations.iter().fold(0_usize, |total, generation| {
                total.saturating_add(
                    usize::try_from(generation.directory.len()).unwrap_or(usize::MAX),
                )
            }),
            bands: self.params.bands,
            rows: self.params.rows,
            file_bytes: self.layout.file_length(),
            delta_generations: self.generations.len().saturating_sub(1),
            distribution: BucketDistribution::from_size_counts(self.generations.iter().flat_map(
                |generation| {
                    generation
                        .directory
                        .size_counts()
                        .map(|(size, count)| (u64::from(size), count))
                },
            )),
            queries: self.query_metrics,
        }
    }

    fn verify(&mut self) -> Result<(), LazyStoreError> {
        for generation in &self.generations {
            for descriptor in &generation.bucket_sections {
                verify_section_checksum(&mut self.file, *descriptor)?;
            }
        }
        Ok(())
    }

    fn collect_candidates(
        &mut self,
        hashes: &[u64],
        output: &mut HashSet<u64>,
    ) -> Result<(), LazyStoreError> {
        for (band, hash) in hashes.iter().copied().enumerate() {
            let key = BucketKey::new(
                u32::try_from(band).map_err(|_| LazyStoreError::LengthOverflow)?,
                hash,
            );
            for index in 0..self.generations.len() {
                let Some(location) =
                    self.generations[index]
                        .directory
                        .find(&self.layout, &mut self.file, key)?
                else {
                    continue;
                };
                for member in read_bucket_members(&self.layout, &mut self.file, location)? {
                    if !output.contains(&member) && self.is_live_in(index, member) {
                        output.insert(member);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Read-only lazy affine32 LSH index backed by checksummed bucket segments.
#[derive(Debug)]
pub struct LazyIndex32 {
    inner: LazyIndexCore,
}

/// Read-only lazy affine64 LSH index backed by checksummed bucket segments.
///
/// This type rejects affine32 files instead of reinterpreting their persisted
/// band hashes under 64-bit signature semantics.
#[derive(Debug)]
pub struct LazyIndex64 {
    inner: LazyIndexCore,
}

/// Read-only index whose signature family is selected from the snapshot.
#[derive(Debug)]
pub enum LazyIndex {
    /// Affine32 snapshot.
    Affine32(LazyIndex32),
    /// Affine64 snapshot.
    Affine64(LazyIndex64),
}

impl LazyIndex {
    /// Validate and open a snapshot using one file handle.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LazyStoreError> {
        let inner = LazyIndexCore::open(path, None)?;
        Ok(match inner.layout.metadata().signature_scheme() {
            SignatureScheme::PariAffine32V1 => Self::Affine32(LazyIndex32 { inner }),
            SignatureScheme::PariAffine64V1 => Self::Affine64(LazyIndex64 { inner }),
        })
    }
}

macro_rules! impl_lazy_index {
    ($index:ident, $sketch:ty, $scheme:expr, $hash_band:ident) => {
        impl $index {
            /// Open a lazy index without materializing bucket memberships.
            pub fn open(path: impl AsRef<Path>) -> Result<Self, LazyStoreError> {
                Ok(Self {
                    inner: LazyIndexCore::open(path, Some($scheme))?,
                })
            }

            /// Query approximate candidates while paging only matching member ranges.
            pub fn query(&mut self, sketch: &$sketch) -> Result<Vec<u64>, LazyStoreError> {
                let started = self.inner.query_metrics.as_ref().map(|_| Instant::now());
                let hashes = self.band_hashes(sketch)?;
                self.inner.query_hashes(&hashes, started)
            }

            /// Query a batch while reusing candidate scratch storage.
            pub fn query_many<'a>(
                &mut self,
                sketches: impl IntoIterator<Item = &'a $sketch>,
            ) -> Result<Vec<Vec<u64>>, LazyStoreError> {
                let started = self.inner.query_metrics.as_ref().map(|_| Instant::now());
                let hashes = sketches
                    .into_iter()
                    .map(|sketch| self.band_hashes(sketch))
                    .collect::<Result<Vec<_>, LazyStoreError>>()?;
                self.inner.query_hashes_many(hashes, started)
            }

            /// Query candidates with their estimated Jaccard similarity.
            ///
            /// Requires a file written with stored signatures. Results are
            /// sorted by similarity, highest first, then by key.
            pub fn query_scored(
                &mut self,
                sketch: &$sketch,
                filter: ScoreFilter,
            ) -> Result<Vec<ScoredCandidate>, LazyStoreError> {
                let started = self.inner.query_metrics.as_ref().map(|_| Instant::now());
                let hashes = self.band_hashes(sketch)?;
                self.inner.validate_scoring(filter)?;
                let query = widen(sketch.signature());
                let scored = self.inner.query_scored(&hashes, &query, filter)?;
                if let (Some(metrics), Some(started)) = (&mut self.inner.query_metrics, started) {
                    metrics.record(1, scored.len(), self.inner.item_count, started.elapsed());
                }
                Ok(scored)
            }

            /// Query many signatures with similarity scores and one filter.
            pub fn query_scored_many<'a>(
                &mut self,
                sketches: impl IntoIterator<Item = &'a $sketch>,
                filter: ScoreFilter,
            ) -> Result<Vec<Vec<ScoredCandidate>>, LazyStoreError> {
                let started = self.inner.query_metrics.as_ref().map(|_| Instant::now());
                self.inner.validate_scoring(filter)?;
                let mut output = Vec::new();
                let mut candidates = 0_usize;
                for sketch in sketches {
                    let hashes = self.band_hashes(sketch)?;
                    let query = widen(sketch.signature());
                    let scored = self.inner.query_scored(&hashes, &query, filter)?;
                    candidates = candidates.saturating_add(scored.len());
                    output.push(scored);
                }
                if let (Some(metrics), Some(started)) = (&mut self.inner.query_metrics, started) {
                    metrics.record(
                        output.len(),
                        candidates,
                        output.len().saturating_mul(self.inner.item_count),
                        started.elapsed(),
                    );
                }
                Ok(output)
            }

            /// Return whether the file stores signatures for scored queries.
            #[must_use]
            pub const fn stores_signatures(&self) -> bool {
                self.inner.stores_signatures
            }

            /// Number of live keys in the snapshot.
            #[must_use]
            pub const fn len(&self) -> usize {
                self.inner.item_count
            }

            /// Whether the snapshot contains no live keys.
            #[must_use]
            pub const fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// Permutation count required for queries.
            #[must_use]
            pub const fn num_perm(&self) -> usize {
                self.inner.num_perm
            }

            /// `MinHash` seed required for queries.
            #[must_use]
            pub const fn seed(&self) -> u64 {
                self.inner.seed
            }

            /// Enable or disable process-local query observation.
            pub fn set_observability(&mut self, enabled: bool) {
                self.inner.set_observability(enabled);
            }

            /// Explain this index's persisted configuration without scanning buckets.
            pub fn explain(&self) -> Result<LshPlan, LshPlanError> {
                self.inner.explain()
            }

            /// Return compact in-memory directory and file statistics.
            #[must_use]
            pub fn stats(&self) -> LazyStats {
                self.inner.stats()
            }

            /// Verify the outer checksums of every bucket section.
            ///
            /// Directory structure is validated during open and each member range is
            /// independently verified when queried.
            pub fn verify(&mut self) -> Result<(), LazyStoreError> {
                self.inner.verify()
            }

            fn band_hashes(&self, sketch: &$sketch) -> Result<Vec<u64>, LazyStoreError> {
                if sketch.seed() != self.inner.seed {
                    return Err(LazyStoreError::IncompatibleSeed {
                        expected: self.inner.seed,
                        actual: sketch.seed(),
                    });
                }
                if sketch.num_perm() != self.inner.num_perm {
                    return Err(LazyStoreError::IncompatiblePermutationCount {
                        expected: self.inner.num_perm,
                        actual: sketch.num_perm(),
                    });
                }
                let used = self
                    .inner
                    .params
                    .used_permutations()
                    .ok_or(LazyStoreError::LengthOverflow)?;
                Ok(sketch.signature()[..used]
                    .chunks_exact(self.inner.params.rows)
                    .map($hash_band)
                    .collect())
            }
        }
    };
}

impl_lazy_index!(
    LazyIndex32,
    MinHash32,
    SignatureScheme::PariAffine32V1,
    hash_band32
);
impl_lazy_index!(
    LazyIndex64,
    MinHash64,
    SignatureScheme::PariAffine64V1,
    hash_band64
);

/// Convert one committed affine32 or affine64 snapshot into the canonical lazy format.
///
/// This reference builder materializes the bucket map in memory. Large builds
/// should use `pari-store-build`, which produces byte-compatible segments using
/// bounded spill buffers and external merge. The source signature scheme and
/// width are preserved exactly, including any stored signature rows.
pub fn build_from_snapshot(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
) -> Result<(), LazyStoreError> {
    let destination = destination.as_ref();
    if destination.exists() {
        return Err(LazyStoreError::AlreadyExists(destination.to_path_buf()));
    }

    let mut source_file = File::open(source)?;
    let source_layout = FileLayout::read_from(&mut source_file)?;
    validate_metadata(source_layout.metadata(), None)?;
    reject_required_tombstones(&source_layout)?;
    let keys_descriptor = required_unique_section(&source_layout, SectionKind::Keys)?;
    let hashes_descriptor = required_unique_section(&source_layout, SectionKind::BandHashes)?;
    let keys_payload = source_layout.read_section(&mut source_file, keys_descriptor)?;
    let hashes_payload = source_layout.read_section(&mut source_file, hashes_descriptor)?;

    let keys = decode_phase1_keys(&keys_payload)?;
    let bands = usize::try_from(source_layout.metadata().bands())
        .map_err(|_| LazyStoreError::LengthOverflow)?;
    let rows = decode_phase1_band_hashes(&hashes_payload, bands)?;
    if keys.len() != rows.len() {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "phase-1 key and band-hash counts differ",
        });
    }

    let mut buckets: BTreeMap<BucketKey, Vec<u64>> = BTreeMap::new();
    for (key, hashes) in keys.iter().copied().zip(&rows) {
        for (band, hash) in hashes.iter().copied().enumerate() {
            buckets
                .entry(BucketKey::new(
                    u32::try_from(band).map_err(|_| LazyStoreError::LengthOverflow)?,
                    hash,
                ))
                .or_default()
                .push(key);
        }
    }

    for members in buckets.values_mut() {
        members.sort_unstable();
    }

    let metadata = clone_metadata(source_layout.metadata())?;
    let mut sections = vec![
        Section::new(SectionKind::Keys, true, keys_payload)?,
        Section::new(SectionKind::BandHashes, true, hashes_payload)?,
    ];
    // The output retains file key order, so positional signature rows can
    // be copied verbatim, including the zero-row marker on empty indexes.
    for segment in signature_segments(
        &source_layout,
        source_layout.sections(),
        &mut source_file,
        keys.len(),
    )? {
        let payload = source_layout.read_section(&mut source_file, segment.section())?;
        sections.push(Section::new(SectionKind::Signatures, false, payload)?);
    }
    append_bucket_sections(&mut sections, &buckets)?;
    let output = IndexFile::new(metadata, sections)?.encode()?;
    atomic_create(destination, &output)
}

fn append_bucket_sections(
    sections: &mut Vec<Section>,
    buckets: &BTreeMap<BucketKey, Vec<u64>>,
) -> Result<(), LazyStoreError> {
    if buckets.is_empty() {
        sections.push(Section::new(
            SectionKind::Buckets,
            true,
            encode_bucket_segment(&[])?,
        )?);
        return Ok(());
    }

    let mut current: Vec<(BucketKey, &[u64])> = Vec::new();
    let mut estimated = BUCKET_SEGMENT_HEADER_BYTES;
    for (key, members) in buckets {
        let contribution = bucket_record_size(members.len())?;
        if !current.is_empty()
            && estimated
                .checked_add(contribution)
                .ok_or(LazyStoreError::LengthOverflow)?
                > BUCKET_SEGMENT_TARGET_BYTES
        {
            push_bucket_section(sections, &current)?;
            current.clear();
            estimated = BUCKET_SEGMENT_HEADER_BYTES;
        }
        estimated = estimated
            .checked_add(contribution)
            .ok_or(LazyStoreError::LengthOverflow)?;
        current.push((*key, members));
    }
    if !current.is_empty() {
        push_bucket_section(sections, &current)?;
    }
    Ok(())
}

fn push_bucket_section(
    sections: &mut Vec<Section>,
    records: &[(BucketKey, &[u64])],
) -> Result<(), LazyStoreError> {
    let records: Vec<_> = records
        .iter()
        .map(|(key, members)| BucketRecord::new(*key, members))
        .collect();
    sections.push(Section::new(
        SectionKind::Buckets,
        true,
        encode_bucket_segment(&records)?,
    )?);
    Ok(())
}

fn validate_metadata(
    metadata: &IndexMetadata,
    expected_scheme: Option<SignatureScheme>,
) -> Result<(), LazyStoreError> {
    if metadata.algorithm() != Algorithm::MinHashLsh {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "algorithm is not MinHash LSH",
        });
    }
    match metadata.signature_scheme() {
        SignatureScheme::PariAffine32V1 | SignatureScheme::PariAffine64V1 => {}
    }
    if expected_scheme.is_some_and(|scheme| metadata.signature_scheme() != scheme) {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "signature scheme does not match the lazy index type",
        });
    }
    if metadata.key_codec() != CodecId::U64 {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "lazy v1 store requires u64 keys",
        });
    }
    if metadata.feature_flags() != 0 {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "lazy v1 store does not support feature flags",
        });
    }
    Ok(())
}

fn validate_lsh_configuration(
    _scheme: SignatureScheme,
    threshold: f64,
    num_perm: usize,
    _seed: u64,
    params: LshParams,
) -> Result<(), LazyStoreError> {
    params.validate(threshold, num_perm)?;
    Ok(())
}

fn clone_metadata(metadata: &IndexMetadata) -> Result<IndexMetadata, LazyStoreError> {
    IndexMetadata::new(
        metadata.algorithm(),
        metadata.signature_scheme(),
        metadata.key_codec(),
        metadata.num_perm(),
        metadata.seed(),
        metadata.threshold(),
        metadata.bands(),
        metadata.rows(),
        metadata.feature_flags(),
    )
    .map_err(LazyStoreError::Format)
}

/// Return the required `Keys` sections in file order.
///
/// Large catalogs are split into row-aligned `Keys`/`BandHashes` pairs, so the
/// number of `Keys` sections must match the number of `BandHashes` sections.
fn key_sections(sections: &[SectionDescriptor]) -> Result<Vec<SectionDescriptor>, LazyStoreError> {
    let of_kind = |kind| -> Vec<SectionDescriptor> {
        sections
            .iter()
            .copied()
            .filter(|descriptor| descriptor.kind() == kind)
            .collect()
    };
    let keys = of_kind(SectionKind::Keys);
    let hashes = of_kind(SectionKind::BandHashes);
    if keys.is_empty() {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: missing_section_reason(SectionKind::Keys),
        });
    }
    if keys
        .iter()
        .chain(&hashes)
        .any(|descriptor| !descriptor.required())
    {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "required metadata section is marked optional",
        });
    }
    if keys.len() != hashes.len() {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "keys and band-hash sections are not paired",
        });
    }
    Ok(keys)
}

fn required_unique_section(
    layout: &FileLayout,
    kind: SectionKind,
) -> Result<SectionDescriptor, LazyStoreError> {
    let mut matches = layout
        .sections()
        .iter()
        .copied()
        .filter(|descriptor| descriptor.kind() == kind);
    let descriptor = matches.next().ok_or(LazyStoreError::InvalidSnapshot {
        reason: missing_section_reason(kind),
    })?;
    if matches.next().is_some() {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: duplicate_section_reason(kind),
        });
    }
    if !descriptor.required() {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "required metadata section is marked optional",
        });
    }
    Ok(descriptor)
}

/// Return the bucket sections of a base snapshot, or of a delta record when
/// `delta` is set; only delta records carry (required) tombstone sections.
fn collect_bucket_sections(
    descriptors: &[SectionDescriptor],
    delta: bool,
) -> Result<Vec<SectionDescriptor>, LazyStoreError> {
    let mut sections = Vec::new();
    for descriptor in descriptors {
        match descriptor.kind() {
            SectionKind::Buckets => {
                if !descriptor.required() {
                    return Err(LazyStoreError::InvalidSnapshot {
                        reason: "bucket sections must be required",
                    });
                }
                sections.push(*descriptor);
            }
            SectionKind::Tombstones if descriptor.required() != delta => {
                return Err(LazyStoreError::InvalidSnapshot {
                    reason: if delta {
                        "delta tombstone sections must be required"
                    } else {
                        "required tombstone sections are not supported"
                    },
                });
            }
            SectionKind::Keys
            | SectionKind::BandHashes
            | SectionKind::Tombstones
            | SectionKind::Signatures => {}
        }
    }
    Ok(sections)
}

const fn missing_section_reason(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Keys => "missing required keys section",
        SectionKind::BandHashes => "missing required band-hash section",
        SectionKind::Buckets => "missing required bucket section",
        SectionKind::Tombstones => "missing required tombstone section",
        SectionKind::Signatures => "missing required signature section",
    }
}

const fn duplicate_section_reason(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Keys => "duplicate keys section",
        SectionKind::BandHashes => "duplicate band-hash section",
        SectionKind::Buckets => "duplicate singleton bucket section",
        SectionKind::Tombstones => "duplicate tombstone section",
        SectionKind::Signatures => "duplicate signature section",
    }
}

fn widen<T: Copy + Into<u64>>(values: &[T]) -> Vec<u64> {
    values.iter().map(|value| (*value).into()).collect()
}

/// Validate optional signature sections and index their rows by key.
///
/// `file_keys` must be in `Keys`-section order, which signature rows follow.
fn read_lazy_signatures(
    layout: &FileLayout,
    sections: &[SectionDescriptor],
    file: &mut File,
    file_keys: &[u64],
) -> Result<Option<LazySignatures>, LazyStoreError> {
    let segments = signature_segments(layout, sections, file, file_keys.len())?;
    if segments.is_empty() {
        return Ok(None);
    }
    let mut rows: Vec<(u64, u64)> = file_keys.iter().copied().zip(0_u64..).collect();
    rows.sort_unstable_by_key(|(key, _)| *key);
    Ok(Some(LazySignatures { rows, segments }))
}

fn signature_segments(
    layout: &FileLayout,
    sections: &[SectionDescriptor],
    file: &mut File,
    key_count: usize,
) -> Result<Vec<SignatureSegment>, LazyStoreError> {
    let mut segments = Vec::new();
    for descriptor in sections {
        if descriptor.kind() != SectionKind::Signatures {
            continue;
        }
        if descriptor.required() {
            return Err(LazyStoreError::InvalidSnapshot {
                reason: "signature sections must be optional",
            });
        }
        segments.push(decode_signature_segment(layout, file, *descriptor)?);
    }
    if !segments.is_empty() {
        let rows = u64::try_from(key_count).map_err(|_| LazyStoreError::LengthOverflow)?;
        validate_signature_coverage(&segments, rows)?;
    }
    Ok(segments)
}

/// Read a keys section in file order, validating its length and checksum.
fn read_source_keys_in_file_order(
    layout: &FileLayout,
    file: &mut File,
    descriptor: SectionDescriptor,
) -> Result<Vec<u64>, LazyStoreError> {
    read_keys(layout, file, descriptor)
}

fn read_keys(
    layout: &FileLayout,
    file: &mut File,
    descriptor: SectionDescriptor,
) -> Result<Vec<u64>, LazyStoreError> {
    let bytes = layout.read_section_range(file, descriptor, 0, U64_BYTES)?;
    let count = read_u64_exact(&bytes)?;
    let expected = count
        .checked_mul(8)
        .and_then(|value| value.checked_add(8))
        .ok_or(LazyStoreError::LengthOverflow)?;
    if descriptor.payload_length() != expected {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "keys section length does not match its record count",
        });
    }
    let count = usize::try_from(count).map_err(|_| LazyStoreError::LengthOverflow)?;
    let mut keys = Vec::with_capacity(count);
    let mut hasher = Hasher::new();
    hasher.update(&bytes);
    let mut buffer = vec![0_u8; CHECKSUM_BUFFER_BYTES];
    let mut remaining = expected - 8;
    while remaining > 0 {
        let length =
            usize::try_from(remaining.min(65_536)).map_err(|_| LazyStoreError::LengthOverflow)?;
        file.read_exact(&mut buffer[..length])?;
        hasher.update(&buffer[..length]);
        for raw in buffer[..length].chunks_exact(U64_BYTES) {
            keys.push(read_u64_exact(raw)?);
        }
        remaining -= u64::try_from(length).map_err(|_| LazyStoreError::LengthOverflow)?;
    }
    check_checksum(descriptor.checksum(), hasher.finalize())?;
    Ok(keys)
}

fn check_checksum(expected: u32, actual: u32) -> Result<(), LazyStoreError> {
    if expected != actual {
        return Err(FormatError::SectionChecksumMismatch { expected, actual }.into());
    }
    Ok(())
}

fn verify_section_checksum(
    file: &mut File,
    descriptor: SectionDescriptor,
) -> Result<(), LazyStoreError> {
    file.seek(SeekFrom::Start(descriptor.payload_offset()))?;
    let mut remaining = descriptor.payload_length();
    let mut buffer = vec![0_u8; CHECKSUM_BUFFER_BYTES];
    let mut hasher = Hasher::new();
    while remaining > 0 {
        let length =
            usize::try_from(remaining.min(65_536)).map_err(|_| LazyStoreError::LengthOverflow)?;
        file.read_exact(&mut buffer[..length])?;
        hasher.update(&buffer[..length]);
        remaining -= u64::try_from(length).map_err(|_| LazyStoreError::LengthOverflow)?;
    }
    check_checksum(descriptor.checksum(), hasher.finalize())
}

fn reject_required_tombstones(layout: &FileLayout) -> Result<(), LazyStoreError> {
    if layout
        .sections()
        .iter()
        .any(|section| section.kind() == SectionKind::Tombstones && section.required())
    {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "required tombstone sections are not supported",
        });
    }
    Ok(())
}

fn decode_phase1_keys(payload: &[u8]) -> Result<Vec<u64>, LazyStoreError> {
    let count = phase1_count(payload)?;
    let expected = U64_BYTES
        .checked_add(
            count
                .checked_mul(U64_BYTES)
                .ok_or(LazyStoreError::LengthOverflow)?,
        )
        .ok_or(LazyStoreError::LengthOverflow)?;
    if payload.len() != expected {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "phase-1 keys payload length is invalid",
        });
    }
    let keys = payload[U64_BYTES..]
        .chunks_exact(U64_BYTES)
        .map(read_u64_exact)
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = HashSet::new();
    if keys.iter().any(|key| !seen.insert(*key)) {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "duplicate key in persisted keys section",
        });
    }
    Ok(keys)
}

fn decode_phase1_band_hashes(
    payload: &[u8],
    bands: usize,
) -> Result<Vec<Vec<u64>>, LazyStoreError> {
    let count = phase1_count(payload)?;
    let row_bytes = bands
        .checked_mul(U64_BYTES)
        .ok_or(LazyStoreError::LengthOverflow)?;
    let expected = U64_BYTES
        .checked_add(
            count
                .checked_mul(row_bytes)
                .ok_or(LazyStoreError::LengthOverflow)?,
        )
        .ok_or(LazyStoreError::LengthOverflow)?;
    if payload.len() != expected {
        return Err(LazyStoreError::InvalidSnapshot {
            reason: "phase-1 band-hash payload length is invalid",
        });
    }
    let mut rows = Vec::with_capacity(count);
    for row in payload[U64_BYTES..].chunks_exact(row_bytes) {
        rows.push(
            row.chunks_exact(U64_BYTES)
                .map(read_u64_exact)
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok(rows)
}

fn phase1_count(payload: &[u8]) -> Result<usize, LazyStoreError> {
    let bytes = payload
        .get(..U64_BYTES)
        .ok_or(LazyStoreError::InvalidSnapshot {
            reason: "phase-1 section is missing its record count",
        })?;
    usize::try_from(read_u64_exact(bytes)?).map_err(|_| LazyStoreError::LengthOverflow)
}

fn atomic_create(path: &Path, bytes: &[u8]) -> Result<(), LazyStoreError> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let (temporary, mut file) = create_temporary(path)?;
    let result = (|| -> Result<(), LazyStoreError> {
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        let identity = Handle::from_file(file)?;
        publish_temporary(&temporary, path, &identity)
    })();
    match result {
        Ok(()) => Ok(()),
        Err(original) => Err(cleanup_owned_path(&temporary, original)),
    }
}

fn publish_temporary(
    temporary: &Path,
    destination: &Path,
    identity: &Handle,
) -> Result<(), LazyStoreError> {
    match fs::hard_link(temporary, destination) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            return Err(LazyStoreError::AlreadyExists(destination.to_path_buf()));
        }
        Err(error) => return Err(error.into()),
    }
    if let Err(error) = fs::remove_file(temporary) {
        return Err(rollback_published(
            destination,
            identity,
            LazyStoreError::Io(error),
        ));
    }
    if let Err(error) = sync_parent(destination) {
        return Err(rollback_published(destination, identity, error));
    }
    Ok(())
}

fn rollback_published(
    destination: &Path,
    identity: &Handle,
    original: LazyStoreError,
) -> LazyStoreError {
    let current = match Handle::from_path(destination) {
        Ok(current) => current,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return original,
        Err(cleanup) => return cleanup_error(original, LazyStoreError::Io(cleanup)),
    };
    if !current.eq(identity) {
        return original;
    }
    if let Err(cleanup) = fs::remove_file(destination) {
        return cleanup_error(original, LazyStoreError::Io(cleanup));
    }
    if let Err(cleanup) = sync_parent(destination) {
        return cleanup_error(original, cleanup);
    }
    original
}

fn cleanup_owned_path(path: &Path, original: LazyStoreError) -> LazyStoreError {
    match fs::remove_file(path) {
        Ok(()) => match sync_parent(path) {
            Ok(()) => original,
            Err(cleanup) => cleanup_error(original, cleanup),
        },
        Err(error) if error.kind() == io::ErrorKind::NotFound => original,
        Err(cleanup) => cleanup_error(original, LazyStoreError::Io(cleanup)),
    }
}

fn cleanup_error(original: LazyStoreError, cleanup: LazyStoreError) -> LazyStoreError {
    LazyStoreError::Cleanup {
        original: Box::new(original),
        cleanup: Box::new(cleanup),
    }
}

fn create_temporary(path: &Path) -> Result<(PathBuf, File), LazyStoreError> {
    for _ in 0..TEMPORARY_CREATE_ATTEMPTS {
        let id = NEXT_TEMPORARY_ID.fetch_add(1, Ordering::Relaxed);
        let temporary = temporary_path(path, id)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(LazyStoreError::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique lazy-store temporary file",
    )))
}

fn temporary_path(path: &Path, id: u64) -> Result<PathBuf, LazyStoreError> {
    let file_name = path.file_name().ok_or(LazyStoreError::InvalidSnapshot {
        reason: "destination path must identify a file",
    })?;
    let mut temporary_name = OsString::from(".");
    temporary_name.push(file_name);
    temporary_name.push(format!(".pari-lazy-{}-{id}.tmp", process::id()));
    Ok(path.with_file_name(temporary_name))
}

#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
fn sync_parent(path: &Path) -> Result<(), LazyStoreError> {
    #[cfg(windows)]
    {
        let _ = path;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        File::open(parent)?.sync_all()?;
        Ok(())
    }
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

fn read_u64_exact(bytes: &[u8]) -> Result<u64, LazyStoreError> {
    let raw: [u8; U64_BYTES] = bytes
        .try_into()
        .map_err(|_| LazyStoreError::InvalidSnapshot {
            reason: "truncated fixed-width u64",
        })?;
    Ok(u64::from_le_bytes(raw))
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        fs::OpenOptions,
        io::{Seek, SeekFrom, Write},
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    use pari_core::{MinHash32, MinHash64};
    use pari_format::{FileLayout, SectionKind, SignatureScheme};
    use pari_index::{LshIndex32, LshIndex64};
    use pari_store::{PersistentIndex32, PersistentIndex64};
    use same_file::Handle;

    use super::{
        atomic_create, build_from_snapshot, create_temporary, rollback_published, LazyIndex32,
        LazyIndex64, LazyStoreError,
    };

    static NEXT_TEST_PATH: AtomicU64 = AtomicU64::new(0);

    fn test_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pari-lazy-{name}-{}-{}.idx",
            std::process::id(),
            NEXT_TEST_PATH.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn cleanup(path: &PathBuf) {
        let _ = fs::remove_file(path);
    }

    fn temporary_paths(destination: &Path) -> Vec<PathBuf> {
        let parent = destination.parent().expect("destination parent");
        let file_name = destination
            .file_name()
            .expect("destination file name")
            .to_string_lossy();
        let prefix = format!(".{file_name}.pari-lazy-");
        fs::read_dir(parent)
            .expect("read destination parent")
            .map(|entry| entry.expect("directory entry").path())
            .filter(|path| {
                path.file_name().is_some_and(|name| {
                    let name = name.to_string_lossy();
                    name.starts_with(&prefix) && name.ends_with(".tmp")
                })
            })
            .collect()
    }

    #[test]
    fn atomic_create_preserves_publication_time_destination() {
        let destination = test_path("atomic-existing");
        cleanup(&destination);
        fs::write(&destination, b"concurrent owner").expect("competing destination");

        let error = atomic_create(&destination, b"pari output").expect_err("collision");
        assert!(matches!(
            error,
            LazyStoreError::AlreadyExists(ref path) if path == &destination
        ));
        assert_eq!(
            fs::read(&destination).expect("read competing destination"),
            b"concurrent owner"
        );
        assert!(
            temporary_paths(&destination).is_empty(),
            "transaction retained its temporary file"
        );
        cleanup(&destination);
    }

    #[test]
    fn temporary_files_are_uniquely_owned() {
        let destination = test_path("unique-temporary");
        cleanup(&destination);
        let (first_path, first_file) = create_temporary(&destination).expect("first temporary");
        let (second_path, second_file) = create_temporary(&destination).expect("second temporary");
        assert_ne!(first_path, second_path);
        drop(first_file);
        drop(second_file);
        cleanup(&first_path);
        cleanup(&second_path);
    }

    #[test]
    fn rollback_removes_only_the_transaction_owned_destination() {
        let staged = test_path("rollback-stage");
        let destination = test_path("rollback-destination");
        cleanup(&staged);
        cleanup(&destination);
        fs::write(&staged, b"pari output").expect("staged file");
        let identity = Handle::from_path(&staged).expect("staged identity");
        fs::hard_link(&staged, &destination).expect("publish staged file");

        let original = LazyStoreError::InvalidSnapshot {
            reason: "publication failed",
        };
        let returned = rollback_published(&destination, &identity, original);
        assert!(matches!(
            returned,
            LazyStoreError::InvalidSnapshot {
                reason: "publication failed"
            }
        ));
        assert!(
            !destination.exists(),
            "owned destination was not rolled back"
        );

        fs::hard_link(&staged, &destination).expect("republish staged file");
        fs::remove_file(&destination).expect("remove owned destination");
        fs::write(&destination, b"replacement owner").expect("replacement destination");
        let original = LazyStoreError::InvalidSnapshot {
            reason: "publication failed again",
        };
        let returned = rollback_published(&destination, &identity, original);
        assert!(matches!(
            returned,
            LazyStoreError::InvalidSnapshot {
                reason: "publication failed again"
            }
        ));
        assert_eq!(
            fs::read(&destination).expect("read replacement destination"),
            b"replacement owner"
        );
        cleanup(&staged);
        cleanup(&destination);
    }

    fn sketch(base: u64) -> MinHash32 {
        let mut sketch = MinHash32::new(128, 7).expect("valid sketch");
        for value in base..base + 40 {
            sketch.update(&value.to_le_bytes());
        }
        sketch
    }

    fn sketch64(base: u64) -> MinHash64 {
        let mut sketch = MinHash64::new(128, 7).expect("valid affine64 sketch");
        for value in base..base + 40 {
            sketch.update(&value.to_le_bytes());
        }
        sketch
    }

    fn build_fixture(name: &str) -> (PathBuf, PathBuf, Vec<MinHash32>) {
        let source = test_path(&format!("{name}-source"));
        let lazy = test_path(&format!("{name}-lazy"));
        cleanup(&source);
        cleanup(&lazy);
        let sketches = vec![sketch(0), sketch(5), sketch(1_000), sketch(2_000)];
        let mut store = PersistentIndex32::create(&source, 0.8, 128, 7).expect("create source");
        store
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, value)| (u64::try_from(key).expect("test key fits u64"), value)),
            )
            .expect("insert source");
        store.sync().expect("sync source");
        build_from_snapshot(&source, &lazy).expect("build lazy");
        (source, lazy, sketches)
    }

    fn build_fixture64(name: &str) -> (PathBuf, PathBuf, Vec<MinHash64>) {
        let source = test_path(&format!("{name}-source64"));
        let lazy = test_path(&format!("{name}-lazy64"));
        cleanup(&source);
        cleanup(&lazy);
        let sketches = vec![sketch64(0), sketch64(5), sketch64(1_000), sketch64(2_000)];
        let mut store =
            PersistentIndex64::create(&source, 0.8, 128, 7).expect("create affine64 source");
        store
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, value)| (u64::try_from(key).expect("small key"), value)),
            )
            .expect("insert affine64 source");
        store.sync().expect("sync affine64 source");
        build_from_snapshot(&source, &lazy).expect("build affine64 lazy");
        (source, lazy, sketches)
    }

    #[test]
    fn lazy_queries_match_phase1_and_memory_reference() {
        let (source, lazy_path, sketches) = build_fixture("parity");
        let phase1 = PersistentIndex32::open(&source).expect("open phase1");
        let mut memory = LshIndex32::new(0.8, 128, 7).expect("memory index");
        memory
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, value)| (u64::try_from(key).expect("test key fits u64"), value)),
            )
            .expect("insert memory");
        let mut lazy = LazyIndex32::open(&lazy_path).expect("open lazy");
        let initial = lazy.stats();
        assert!(initial.distribution.memberships > 0);
        assert!(initial.queries.is_none());
        let explanation = lazy.explain().expect("explain");
        assert_eq!(explanation.expected_items, 4);
        assert_eq!(explanation.parameter_source.as_str(), "existing");
        assert_eq!(explanation.requested_storage.as_str(), "lazy");
        lazy.set_observability(true);
        for query in &sketches {
            assert_eq!(
                lazy.query(query).expect("lazy query"),
                phase1.query(query).expect("phase1 query")
            );
            assert_eq!(
                lazy.query(query).expect("lazy query"),
                memory.query(query).expect("memory query")
            );
        }
        let observed = lazy.stats().queries.expect("query metrics");
        assert_eq!(observed.operations, 8);
        assert_eq!(observed.queries, 8);
        assert!(observed.candidates > 0);
        lazy.verify().expect("verify");
        cleanup(&source);
        cleanup(&lazy_path);
    }

    #[test]
    fn converted_snapshot_preserves_band_hash_metadata() {
        let (source, lazy_path, _) = build_fixture("metadata");
        let mut file = fs::File::open(&lazy_path).expect("open lazy file");
        let layout = FileLayout::read_from(&mut file).expect("layout");
        assert!(layout.section(SectionKind::Keys).is_some());
        assert!(layout.section(SectionKind::BandHashes).is_some());
        assert!(layout
            .sections()
            .iter()
            .any(|section| section.kind() == SectionKind::Buckets));
        cleanup(&source);
        cleanup(&lazy_path);
    }

    #[test]
    fn corrupt_bucket_payload_fails_verification() {
        let (source, lazy_path, _) = build_fixture("corrupt");
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lazy_path)
            .expect("open file");
        let layout = FileLayout::read_from(&mut file).expect("layout");
        let bucket = layout
            .sections()
            .iter()
            .copied()
            .find(|section| section.kind() == SectionKind::Buckets)
            .expect("bucket section");
        let position = bucket
            .payload_offset()
            .checked_add(bucket.payload_length().saturating_sub(1))
            .expect("position");
        file.seek(SeekFrom::Start(position)).expect("seek");
        file.write_all(&[0xA5]).expect("corrupt");
        file.sync_all().expect("sync");
        drop(file);

        let mut lazy = LazyIndex32::open(&lazy_path).expect("directory still opens");
        assert!(lazy.verify().is_err());
        cleanup(&source);
        cleanup(&lazy_path);
    }

    #[test]
    fn affine64_conversion_queries_and_verification_match_references() {
        let (source, lazy_path, sketches) = build_fixture64("parity");
        let phase1 = PersistentIndex64::open(&source).expect("open affine64 source");
        let mut memory = LshIndex64::new(0.8, 128, 7).expect("affine64 memory index");
        memory
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, value)| (u64::try_from(key).expect("small key"), value)),
            )
            .expect("insert affine64 memory");
        let mut lazy = LazyIndex64::open(&lazy_path).expect("open affine64 lazy");
        assert_eq!(lazy.stats().items, sketches.len());
        assert_eq!(
            lazy.explain()
                .expect("explain")
                .sizes
                .signature_bytes_per_item,
            1_024
        );
        assert_eq!(
            lazy.query_many(sketches.iter()).expect("lazy batch query"),
            memory
                .query_many(sketches.iter())
                .expect("memory batch query")
        );
        for query in &sketches {
            assert_eq!(
                lazy.query(query).expect("lazy affine64 query"),
                phase1.query(query).expect("persistent affine64 query")
            );
        }
        lazy.verify().expect("verify affine64 lazy snapshot");

        let mut file = fs::File::open(&lazy_path).expect("open lazy metadata");
        let layout = FileLayout::read_from(&mut file).expect("read lazy metadata");
        assert_eq!(
            layout.metadata().signature_scheme(),
            SignatureScheme::PariAffine64V1
        );
        assert!(matches!(
            LazyIndex32::open(&lazy_path),
            Err(LazyStoreError::InvalidSnapshot { .. })
        ));
        cleanup(&source);
        cleanup(&lazy_path);
    }

    #[test]
    fn affine64_corrupt_bucket_payload_fails_verification() {
        let (source, lazy_path, _) = build_fixture64("corrupt");
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lazy_path)
            .expect("open affine64 lazy file");
        let layout = FileLayout::read_from(&mut file).expect("layout");
        let bucket = layout
            .sections()
            .iter()
            .copied()
            .find(|section| section.kind() == SectionKind::Buckets)
            .expect("bucket section");
        let position = bucket
            .payload_offset()
            .checked_add(bucket.payload_length().saturating_sub(1))
            .expect("position");
        file.seek(SeekFrom::Start(position)).expect("seek");
        file.write_all(&[0x5A]).expect("corrupt");
        file.sync_all().expect("sync");
        drop(file);

        let mut lazy = LazyIndex64::open(&lazy_path).expect("directory remains readable");
        assert!(lazy.verify().is_err());
        cleanup(&source);
        cleanup(&lazy_path);
    }
}
