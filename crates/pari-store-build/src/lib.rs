#![forbid(unsafe_code)]
//! Bounded-memory construction for Pari's canonical lazy index format.
//!
//! The builder consumes a committed phase-1 `pari-store` snapshot, spills
//! fixed-width `(band, hash, key)` records into bounded sorted runs, performs a
//! k-way external merge, and streams canonical bucket segments without
//! materializing total bucket membership or the final container in memory.

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    error::Error,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use crc32fast::Hasher;
use pari_format::{
    bucket_record_size, decode_signature_segment, validate_signature_coverage,
    write_bucket_segment, Algorithm, BucketError, BucketKey, BucketWriteRecord, CodecId,
    FileLayout, FormatError, IndexMetadata, LayoutError, SectionDescriptor, SectionKind,
    SignatureScheme, BUCKET_SEGMENT_HEADER_BYTES, BUCKET_SEGMENT_TARGET_BYTES,
};
use same_file::Handle;

mod fold;
mod reuse;

const FILE_MAGIC: [u8; 8] = *b"PARIIDX\0";
const FORMAT_VERSION: u16 = 1;
const HEADER_BYTES: usize = 72;
const HEADER_BYTES_U16: u16 = 72;
const SECTION_HEADER_BYTES: usize = 16;
const SECTION_REQUIRED: u16 = 1;
const SPILL_RECORD_BYTES: usize = 20;
const DESCRIPTOR_BYTES: usize = 28;
const U64_BYTES: usize = 8;
const U64_BYTES_U64: u64 = 8;
const COPY_BUFFER_BYTES: usize = 64 * 1024;
const COPY_BUFFER_BYTES_U64: u64 = 64 * 1024;
const SPILL_READ_BUFFER_BYTES: usize = 1 << 20;

/// Configuration for the bounded external builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildOptions {
    /// Maximum number of `(band, hash, key)` records held before a sorted spill.
    pub max_buffer_records: usize,
    /// Copy the source's bucket sections instead of re-sorting every record
    /// when they are exactly what the rebuild would write.
    ///
    /// A compacted `pari-store` snapshot already holds those sections. The
    /// builder checks their layout and checksums, and compares a randomly
    /// keyed hash of every `(band, hash, key)` entry against the source band
    /// hashes, all in bounded memory. If any check fails it rebuilds the
    /// buckets, so the output is the same either way. On by default, as in
    /// `pari build-read-only` and `pari.build_read_only_index`. The contents
    /// check is probabilistic, so turn this off when the full rebuild's exact
    /// re-derivation is required.
    pub reuse_source_buckets: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            max_buffer_records: 262_144,
            reuse_source_buckets: true,
        }
    }
}

/// Measured construction state useful for memory-bound tests and benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildStats {
    /// Total fixed-width records emitted from the source band hashes.
    pub records: u64,
    /// Number of sorted spill runs created.
    pub spill_runs: usize,
    /// Maximum number of records simultaneously held in the spill buffer.
    pub peak_buffered_records: usize,
    /// Number of distinct output buckets.
    pub buckets: u64,
    /// Final committed file size.
    pub output_bytes: u64,
    /// Whether the source's bucket sections were copied instead of rebuilt.
    pub reused_source_buckets: bool,
    /// Appended commit generations folded into the output.
    pub folded_generations: usize,
}

/// Errors returned by bounded lazy-index construction.
#[derive(Debug)]
pub enum BuildError {
    /// Filesystem I/O failed.
    Io(io::Error),
    /// The source layout reader rejected the v1 container.
    Layout(LayoutError),
    /// Source or output metadata violates the stable outer format.
    Format(FormatError),
    /// Canonical bucket-segment encoding failed.
    Bucket(BucketError),
    /// The source snapshot violates the phase-1 storage contract.
    InvalidSource { reason: &'static str },
    /// Builder configuration is invalid.
    InvalidOptions { reason: &'static str },
    /// The destination already exists.
    AlreadyExists(PathBuf),
    /// Checked arithmetic or platform conversion overflowed.
    LengthOverflow,
}

impl fmt::Display for BuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "bounded Pari builder I/O failed: {error}"),
            Self::Layout(error) => error.fmt(formatter),
            Self::Format(error) => error.fmt(formatter),
            Self::Bucket(error) => error.fmt(formatter),
            Self::InvalidSource { reason } => write!(formatter, "invalid phase-1 source: {reason}"),
            Self::InvalidOptions { reason } => write!(formatter, "invalid build options: {reason}"),
            Self::AlreadyExists(path) => write!(
                formatter,
                "lazy index destination already exists: {}",
                path.display()
            ),
            Self::LengthOverflow => {
                formatter.write_str("bounded builder length arithmetic overflowed")
            }
        }
    }
}

impl Error for BuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Layout(error) => Some(error),
            Self::Format(error) => Some(error),
            Self::Bucket(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for BuildError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<LayoutError> for BuildError {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

impl From<FormatError> for BuildError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<BucketError> for BuildError {
    fn from(error: BucketError) -> Self {
        Self::Bucket(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SpillRecord {
    band: u32,
    hash: u64,
    key: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HeapEntry {
    record: SpillRecord,
    run: usize,
}

#[derive(Debug, Clone, Copy)]
struct DescriptorDraft {
    key: BucketKey,
    member_count: u32,
    relative_offset: u64,
    checksum: u32,
}

#[derive(Debug, Clone)]
struct SegmentFile {
    path: PathBuf,
    bytes: u64,
    checksum: u32,
}

#[derive(Debug)]
struct TemporaryFiles {
    paths: Vec<PathBuf>,
}

impl TemporaryFiles {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) -> PathBuf {
        self.paths.push(path.clone());
        path
    }
}

impl Drop for TemporaryFiles {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = fs::remove_file(path);
        }
    }
}

/// Build a canonical lazy paged index with bounded construction memory.
///
/// The source must be a committed affine32 or affine64 snapshot containing
/// unique required `Keys` and `BandHashes` sections. The signature scheme and
/// width are preserved exactly. The destination is created atomically and is
/// never replaced if it already exists.
pub fn build_external(
    source: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    options: BuildOptions,
) -> Result<BuildStats, BuildError> {
    build_external_with_hook(source.as_ref(), destination.as_ref(), options, || Ok(()))
}

fn build_external_with_hook(
    source: &Path,
    destination: &Path,
    options: BuildOptions,
    before_publish: impl FnOnce() -> Result<(), BuildError>,
) -> Result<BuildStats, BuildError> {
    if options.max_buffer_records == 0 {
        return Err(BuildError::InvalidOptions {
            reason: "max_buffer_records must be positive",
        });
    }
    if destination.exists() {
        return Err(BuildError::AlreadyExists(destination.to_path_buf()));
    }

    build_from_file(File::open(source)?, destination, options, before_publish)
}

/// Read the entire build from one open snapshot, even if another writer
/// replaces the source path while the build is in progress.
#[allow(clippy::too_many_lines)] // One linear validate, spill, merge, publish pipeline.
fn build_from_file(
    mut source_file: File,
    destination: &Path,
    options: BuildOptions,
    before_publish: impl FnOnce() -> Result<(), BuildError>,
) -> Result<BuildStats, BuildError> {
    let layout = FileLayout::read_with_generations(&mut source_file)?;
    validate_source_metadata(&layout)?;
    if !layout.deltas().is_empty() {
        // Apply the appended commits into a temporary base-only snapshot laid
        // out as a compaction would, then build from it.
        if let Some(parent) = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let nonce = build_nonce()?;
        let mut temporary = TemporaryFiles::new();
        let folded = temporary.track(temp_path(destination, nonce, "folded"));
        fold::write_folded_snapshot(&mut source_file, &layout, &folded, nonce, &mut temporary)?;
        drop(source_file);
        let mut stats = build_external_with_hook(&folded, destination, options, before_publish)?;
        stats.folded_generations = layout.deltas().len();
        return Ok(stats);
    }
    let bands =
        usize::try_from(layout.metadata().bands()).map_err(|_| BuildError::LengthOverflow)?;
    let mut chunks = Vec::new();
    let mut item_count = 0_usize;
    for (keys, band_hashes) in key_metadata_pairs(layout.sections())? {
        verify_section_streaming(&mut source_file, keys)?;
        verify_section_streaming(&mut source_file, band_hashes)?;
        let count = read_record_count(&mut source_file, keys)?;
        if count != read_record_count(&mut source_file, band_hashes)? {
            return Err(BuildError::InvalidSource {
                reason: "key and band-hash record counts differ",
            });
        }
        validate_source_lengths(keys, band_hashes, count, bands)?;
        item_count = item_count
            .checked_add(count)
            .ok_or(BuildError::LengthOverflow)?;
        chunks.push(MetadataChunk {
            keys,
            hashes: band_hashes,
            count,
        });
    }
    let signature_sections = source_signature_sections(&layout, &mut source_file, item_count)?;

    let ordered = source_keys_are_ordered(&mut source_file, &chunks)?;
    let validation_band = if ordered {
        None
    } else {
        Some(u32::try_from(bands).map_err(|_| BuildError::LengthOverflow)?)
    };
    let records = u64::try_from(item_count)
        .map_err(|_| BuildError::LengthOverflow)?
        .checked_mul(u64::try_from(bands).map_err(|_| BuildError::LengthOverflow)?)
        .ok_or(BuildError::LengthOverflow)?;
    let spill_records = records
        .checked_add(if ordered {
            0
        } else {
            u64::try_from(item_count).map_err(|_| BuildError::LengthOverflow)?
        })
        .ok_or(BuildError::LengthOverflow)?;
    if let Some(parent) = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    let nonce = build_nonce()?;
    let mut temporary = TemporaryFiles::new();
    // Reuse needs strictly increasing keys, which also proves them unique.
    let reusable = if options.reuse_source_buckets && ordered {
        reuse::reusable_source_buckets(&source_file, &layout, &chunks, bands, records)?
    } else {
        None
    };
    if let Some(reusable) = reusable {
        let destination_temp = temporary.track(temp_path(destination, nonce, "commit"));
        write_final_container(
            &mut source_file,
            &layout,
            &chunks,
            &signature_sections,
            &BucketSections::Source(&reusable.sections),
            &destination_temp,
        )?;
        let output_bytes = fs::metadata(&destination_temp)?.len();
        before_publish()?;
        publish_no_replace(&destination_temp, destination)?;
        return Ok(BuildStats {
            records,
            spill_runs: 0,
            peak_buffered_records: 0,
            buckets: reusable.buckets,
            output_bytes,
            reused_source_buckets: true,
            folded_generations: 0,
        });
    }

    let run_paths = spill_runs(
        &source_file,
        &chunks,
        bands,
        destination,
        nonce,
        options,
        validation_band,
        spill_records,
        &mut temporary,
    )?;
    let peak_buffered_records = options
        .max_buffer_records
        .min(usize::try_from(spill_records).unwrap_or(usize::MAX));

    let descriptors = temporary.track(temp_path(destination, nonce, "descriptors"));
    let memberships = temporary.track(temp_path(destination, nonce, "memberships"));
    let buckets = merge_runs(&run_paths, &descriptors, &memberships, validation_band)?;
    let segments = assemble_segments(
        &descriptors,
        &memberships,
        destination,
        nonce,
        &mut temporary,
    )?;

    let destination_temp = temporary.track(temp_path(destination, nonce, "commit"));
    write_final_container(
        &mut source_file,
        &layout,
        &chunks,
        &signature_sections,
        &BucketSections::Built(&segments),
        &destination_temp,
    )?;
    let output_bytes = fs::metadata(&destination_temp)?.len();
    before_publish()?;
    publish_no_replace(&destination_temp, destination)?;

    Ok(BuildStats {
        records,
        spill_runs: run_paths.len(),
        peak_buffered_records,
        buckets,
        output_bytes,
        reused_source_buckets: false,
        folded_generations: 0,
    })
}

/// Validate optional signature sections so they can be copied unchanged.
///
/// Rows are positional against the keys section, which the builder copies
/// verbatim, so complete, contiguous coverage keeps them aligned.
fn source_signature_sections(
    layout: &FileLayout,
    source: &mut File,
    item_count: usize,
) -> Result<Vec<SectionDescriptor>, BuildError> {
    let invalid = |_| BuildError::InvalidSource {
        reason: "invalid signature section",
    };
    let mut descriptors = Vec::new();
    let mut segments = Vec::new();
    for descriptor in layout.sections() {
        if descriptor.kind() != SectionKind::Signatures {
            continue;
        }
        if descriptor.required() {
            return Err(BuildError::InvalidSource {
                reason: "signature sections must be optional",
            });
        }
        segments.push(decode_signature_segment(layout, source, *descriptor).map_err(invalid)?);
        descriptors.push(*descriptor);
    }
    if !segments.is_empty() {
        let rows = u64::try_from(item_count).map_err(|_| BuildError::LengthOverflow)?;
        validate_signature_coverage(&segments, rows).map_err(invalid)?;
    }
    Ok(descriptors)
}

fn validate_source_metadata(layout: &FileLayout) -> Result<(), BuildError> {
    let metadata = layout.metadata();
    if layout
        .sections()
        .iter()
        .any(|section| section.kind() == SectionKind::Tombstones && section.required())
    {
        return Err(BuildError::InvalidSource {
            reason: "required tombstone sections are not supported",
        });
    }
    if metadata.algorithm() != Algorithm::MinHashLsh {
        return Err(BuildError::InvalidSource {
            reason: "algorithm is not MinHash LSH",
        });
    }
    match metadata.signature_scheme() {
        SignatureScheme::PariAffine32V1 | SignatureScheme::PariAffine64V1 => {}
    }
    if metadata.key_codec() != CodecId::U64 {
        return Err(BuildError::InvalidSource {
            reason: "bounded builder currently requires u64 keys",
        });
    }
    if metadata.feature_flags() != 0 {
        return Err(BuildError::InvalidSource {
            reason: "bounded builder does not support feature flags",
        });
    }
    Ok(())
}

/// One row-aligned `Keys`/`BandHashes` section pair from the source snapshot.
#[derive(Debug, Clone, Copy)]
struct MetadataChunk {
    keys: SectionDescriptor,
    hashes: SectionDescriptor,
    count: usize,
}

/// Return the source's `Keys`/`BandHashes` pairs in file order.
///
/// Large catalogs are split into several pairs whose `n`-th `Keys` and `n`-th
/// `BandHashes` sections hold the same rows; small ones use a single pair.
fn key_metadata_pairs(
    sections: &[SectionDescriptor],
) -> Result<Vec<(SectionDescriptor, SectionDescriptor)>, BuildError> {
    let of_kind = |kind, missing_reason| -> Result<Vec<SectionDescriptor>, BuildError> {
        let sections: Vec<_> = sections
            .iter()
            .copied()
            .filter(|descriptor| descriptor.kind() == kind)
            .collect();
        if sections.is_empty() {
            return Err(BuildError::InvalidSource {
                reason: missing_reason,
            });
        }
        if sections.iter().any(|descriptor| !descriptor.required()) {
            return Err(BuildError::InvalidSource {
                reason: "source metadata section is marked optional",
            });
        }
        Ok(sections)
    };
    let keys = of_kind(SectionKind::Keys, "missing keys section")?;
    let hashes = of_kind(SectionKind::BandHashes, "missing band-hash section")?;
    if keys.len() != hashes.len() {
        return Err(BuildError::InvalidSource {
            reason: "keys and band-hash sections are not paired",
        });
    }
    Ok(keys.into_iter().zip(hashes).collect())
}

fn validate_source_lengths(
    keys: SectionDescriptor,
    hashes: SectionDescriptor,
    item_count: usize,
    bands: usize,
) -> Result<(), BuildError> {
    let keys_expected = U64_BYTES
        .checked_add(
            item_count
                .checked_mul(U64_BYTES)
                .ok_or(BuildError::LengthOverflow)?,
        )
        .ok_or(BuildError::LengthOverflow)?;
    let row_bytes = bands
        .checked_mul(U64_BYTES)
        .ok_or(BuildError::LengthOverflow)?;
    let hashes_expected = U64_BYTES
        .checked_add(
            item_count
                .checked_mul(row_bytes)
                .ok_or(BuildError::LengthOverflow)?,
        )
        .ok_or(BuildError::LengthOverflow)?;
    if keys.payload_length()
        != u64::try_from(keys_expected).map_err(|_| BuildError::LengthOverflow)?
    {
        return Err(BuildError::InvalidSource {
            reason: "keys section length disagrees with its record count",
        });
    }
    if hashes.payload_length()
        != u64::try_from(hashes_expected).map_err(|_| BuildError::LengthOverflow)?
    {
        return Err(BuildError::InvalidSource {
            reason: "band-hash section length disagrees with its record count",
        });
    }
    Ok(())
}

fn verify_section_streaming(
    source: &mut File,
    descriptor: SectionDescriptor,
) -> Result<(), BuildError> {
    source.seek(SeekFrom::Start(descriptor.payload_offset()))?;
    let mut remaining = descriptor.payload_length();
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    let mut hasher = Hasher::new();
    while remaining > 0 {
        let chunk = usize::try_from(remaining.min(COPY_BUFFER_BYTES_U64))
            .map_err(|_| BuildError::LengthOverflow)?;
        source.read_exact(&mut buffer[..chunk])?;
        hasher.update(&buffer[..chunk]);
        remaining -= u64::try_from(chunk).map_err(|_| BuildError::LengthOverflow)?;
    }
    let actual = hasher.finalize();
    if actual != descriptor.checksum() {
        return Err(FormatError::SectionChecksumMismatch {
            expected: descriptor.checksum(),
            actual,
        }
        .into());
    }
    Ok(())
}

fn read_record_count(
    source: &mut File,
    descriptor: SectionDescriptor,
) -> Result<usize, BuildError> {
    let mut raw = [0_u8; U64_BYTES];
    source.seek(SeekFrom::Start(descriptor.payload_offset()))?;
    source.read_exact(&mut raw)?;
    usize::try_from(u64::from_le_bytes(raw)).map_err(|_| BuildError::LengthOverflow)
}

fn source_keys_are_ordered(
    source: &mut File,
    chunks: &[MetadataChunk],
) -> Result<bool, BuildError> {
    let mut previous = None;
    let mut ordered = true;
    let mut raw = [0; U64_BYTES];
    for chunk in chunks {
        source.seek(SeekFrom::Start(chunk.keys.payload_offset() + U64_BYTES_U64))?;
        let mut reader = BufReader::with_capacity(COPY_BUFFER_BYTES, &mut *source);
        for _ in 0..chunk.count {
            reader.read_exact(&mut raw)?;
            let key = u64::from_le_bytes(raw);
            if let Some(last) = previous {
                if key == last {
                    return Err(BuildError::InvalidSource {
                        reason: "duplicate key in persisted keys section",
                    });
                }
                ordered &= key > last;
            }
            previous = Some(key);
        }
    }
    Ok(ordered)
}

/// The key and hash streams interleave reads. Cloning a File would share
/// the seek position, so each buffered reader tracks its own offset.
struct SourceCursor<'a> {
    file: &'a File,
    offset: u64,
}

impl<'a> SourceCursor<'a> {
    const fn new(file: &'a File) -> Self {
        Self { file, offset: 0 }
    }
}

impl Read for SourceCursor<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.file.seek(SeekFrom::Start(self.offset))?;
        let count = self.file.read(buf)?;
        self.offset += u64::try_from(count).map_err(io::Error::other)?;
        Ok(count)
    }
}

impl Seek for SourceCursor<'_> {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        self.offset = match target {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(delta) => self.offset.checked_add_signed(delta),
            SeekFrom::End(delta) => self.file.metadata()?.len().checked_add_signed(delta),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid source offset"))?;
        Ok(self.offset)
    }
}

#[allow(clippy::too_many_arguments)]
fn spill_runs(
    source: &File,
    chunks: &[MetadataChunk],
    bands: usize,
    destination: &Path,
    nonce: u128,
    options: BuildOptions,
    validation_band: Option<u32>,
    spill_records: u64,
    temporary: &mut TemporaryFiles,
) -> Result<Vec<PathBuf>, BuildError> {
    if chunks.iter().all(|chunk| chunk.count == 0) {
        return Ok(Vec::new());
    }
    let row_bytes = bands
        .checked_mul(U64_BYTES)
        .ok_or(BuildError::LengthOverflow)?;
    let mut hash_row = vec![0_u8; row_bytes];
    let mut key_raw = [0_u8; U64_BYTES];
    let capacity = options
        .max_buffer_records
        .min(usize::try_from(spill_records).unwrap_or(usize::MAX));
    let mut buffer = Vec::with_capacity(capacity);
    let mut runs = Vec::new();
    // Keys and band-hash rows are row-aligned, so two buffered readers walk
    // them in step instead of seeking for every item.
    let mut key_reader =
        BufReader::with_capacity(SPILL_READ_BUFFER_BYTES, SourceCursor::new(source));
    let mut row_reader =
        BufReader::with_capacity(SPILL_READ_BUFFER_BYTES, SourceCursor::new(source));

    for MetadataChunk {
        keys,
        hashes,
        count,
    } in chunks.iter().copied()
    {
        key_reader.seek(SeekFrom::Start(
            keys.payload_offset()
                .checked_add(U64_BYTES_U64)
                .ok_or(BuildError::LengthOverflow)?,
        ))?;
        row_reader.seek(SeekFrom::Start(
            hashes
                .payload_offset()
                .checked_add(U64_BYTES_U64)
                .ok_or(BuildError::LengthOverflow)?,
        ))?;
        for _ in 0..count {
            key_reader.read_exact(&mut key_raw)?;
            let key = u64::from_le_bytes(key_raw);
            row_reader.read_exact(&mut hash_row)?;
            for (band, chunk) in hash_row.chunks_exact(U64_BYTES).enumerate() {
                let raw: [u8; U64_BYTES] =
                    chunk.try_into().map_err(|_| BuildError::InvalidSource {
                        reason: "truncated fixed-width band hash",
                    })?;
                buffer.push(SpillRecord {
                    band: u32::try_from(band).map_err(|_| BuildError::LengthOverflow)?,
                    hash: u64::from_le_bytes(raw),
                    key,
                });
                if buffer.len() == options.max_buffer_records {
                    spill_one_run(
                        &mut buffer,
                        destination,
                        nonce,
                        runs.len(),
                        temporary,
                        &mut runs,
                    )?;
                }
            }
            if let Some(band) = validation_band {
                // An extra ordered stream checks legacy, unordered catalogs without
                // retaining a corpus-sized key set or publishing validation records.
                buffer.push(SpillRecord {
                    band,
                    hash: key,
                    key: 0,
                });
                if buffer.len() == options.max_buffer_records {
                    spill_one_run(
                        &mut buffer,
                        destination,
                        nonce,
                        runs.len(),
                        temporary,
                        &mut runs,
                    )?;
                }
            }
        }
    }
    if !buffer.is_empty() {
        spill_one_run(
            &mut buffer,
            destination,
            nonce,
            runs.len(),
            temporary,
            &mut runs,
        )?;
    }
    Ok(runs)
}

fn spill_one_run(
    buffer: &mut Vec<SpillRecord>,
    destination: &Path,
    nonce: u128,
    index: usize,
    temporary: &mut TemporaryFiles,
    runs: &mut Vec<PathBuf>,
) -> Result<(), BuildError> {
    buffer.sort_unstable();
    let path = temporary.track(temp_path(destination, nonce, &format!("run-{index}")));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let mut writer = BufWriter::new(file);
    for record in buffer.iter().copied() {
        write_spill_record(&mut writer, record)?;
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    buffer.clear();
    runs.push(path);
    Ok(())
}

fn merge_runs(
    run_paths: &[PathBuf],
    descriptor_path: &Path,
    membership_path: &Path,
    validation_band: Option<u32>,
) -> Result<u64, BuildError> {
    let mut readers = run_paths
        .iter()
        .map(|path| File::open(path).map(BufReader::new))
        .collect::<Result<Vec<_>, _>>()?;
    let descriptor_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(descriptor_path)?;
    let membership_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(membership_path)?;
    let mut descriptors = BufWriter::new(descriptor_file);
    let mut memberships = BufWriter::new(membership_file);
    let mut heap = BinaryHeap::new();
    for (run, reader) in readers.iter_mut().enumerate() {
        if let Some(record) = read_spill_record(reader)? {
            heap.push(Reverse(HeapEntry { record, run }));
        }
    }

    let mut current_key: Option<BucketKey> = None;
    let mut current_count = 0_u32;
    let mut current_offset = 0_u64;
    let mut current_hasher = Hasher::new();
    let mut bucket_count = 0_u64;
    let mut previous_validation_key = None;

    while let Some(Reverse(entry)) = heap.pop() {
        if validation_band == Some(entry.record.band) {
            if previous_validation_key == Some(entry.record.hash) {
                return Err(BuildError::InvalidSource {
                    reason: "duplicate key in persisted keys section",
                });
            }
            previous_validation_key = Some(entry.record.hash);
        } else {
            let group = BucketKey::new(entry.record.band, entry.record.hash);
            if current_key != Some(group) {
                if let Some(key) = current_key {
                    finish_descriptor(
                        &mut descriptors,
                        DescriptorDraft {
                            key,
                            member_count: current_count,
                            relative_offset: current_offset,
                            checksum: current_hasher.finalize(),
                        },
                    )?;
                    bucket_count = bucket_count
                        .checked_add(1)
                        .ok_or(BuildError::LengthOverflow)?;
                    current_offset = current_offset
                        .checked_add(
                            u64::from(current_count)
                                .checked_mul(U64_BYTES_U64)
                                .ok_or(BuildError::LengthOverflow)?,
                        )
                        .ok_or(BuildError::LengthOverflow)?;
                }
                current_key = Some(group);
                current_count = 0;
                current_hasher = Hasher::new();
            }

            let key_bytes = entry.record.key.to_le_bytes();
            memberships.write_all(&key_bytes)?;
            current_hasher.update(&key_bytes);
            current_count = current_count
                .checked_add(1)
                .ok_or(BuildError::LengthOverflow)?;
        }

        if let Some(next) = read_spill_record(&mut readers[entry.run])? {
            heap.push(Reverse(HeapEntry {
                record: next,
                run: entry.run,
            }));
        }
    }

    if let Some(key) = current_key {
        finish_descriptor(
            &mut descriptors,
            DescriptorDraft {
                key,
                member_count: current_count,
                relative_offset: current_offset,
                checksum: current_hasher.finalize(),
            },
        )?;
        bucket_count = bucket_count
            .checked_add(1)
            .ok_or(BuildError::LengthOverflow)?;
    }
    descriptors.flush()?;
    memberships.flush()?;
    descriptors.get_ref().sync_all()?;
    memberships.get_ref().sync_all()?;
    Ok(bucket_count)
}

fn assemble_segments(
    descriptor_path: &Path,
    membership_path: &Path,
    destination: &Path,
    nonce: u128,
    temporary: &mut TemporaryFiles,
) -> Result<Vec<SegmentFile>, BuildError> {
    let mut descriptors = BufReader::new(File::open(descriptor_path)?);
    let mut memberships = BufReader::new(File::open(membership_path)?);
    let mut pending = read_descriptor_optional(&mut descriptors)?;
    let mut segments = Vec::new();

    if pending.is_none() {
        segments.push(write_one_segment(
            &[],
            &mut memberships,
            destination,
            nonce,
            0,
            temporary,
        )?);
        return Ok(segments);
    }

    while pending.is_some() {
        let mut group = Vec::new();
        let mut estimated = BUCKET_SEGMENT_HEADER_BYTES;
        while let Some(record) = pending.take() {
            let contribution = bucket_record_size(
                usize::try_from(record.member_count).map_err(|_| BuildError::LengthOverflow)?,
            )?;
            if !group.is_empty()
                && estimated
                    .checked_add(contribution)
                    .ok_or(BuildError::LengthOverflow)?
                    > BUCKET_SEGMENT_TARGET_BYTES
            {
                pending = Some(record);
                break;
            }
            estimated = estimated
                .checked_add(contribution)
                .ok_or(BuildError::LengthOverflow)?;
            group.push(record);
            pending = read_descriptor_optional(&mut descriptors)?;
        }

        let first_offset = group
            .first()
            .ok_or(BuildError::InvalidSource {
                reason: "empty bucket segment group",
            })?
            .relative_offset;
        memberships.seek(SeekFrom::Start(first_offset))?;
        segments.push(write_one_segment(
            &group,
            &mut memberships,
            destination,
            nonce,
            segments.len(),
            temporary,
        )?);
    }
    Ok(segments)
}

fn write_one_segment(
    records: &[DescriptorDraft],
    memberships: &mut impl Read,
    destination: &Path,
    nonce: u128,
    index: usize,
    temporary: &mut TemporaryFiles,
) -> Result<SegmentFile, BuildError> {
    let path = temporary.track(temp_path(destination, nonce, &format!("bucket-{index}")));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let mut writer = BufWriter::new(file);
    let write_records: Vec<_> = records
        .iter()
        .map(|record| BucketWriteRecord::new(record.key, record.member_count, record.checksum))
        .collect();
    let result = write_bucket_segment(&mut writer, &write_records, memberships)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(SegmentFile {
        path,
        bytes: result.bytes,
        checksum: result.checksum,
    })
}

/// Where the output's bucket sections come from.
enum BucketSections<'a> {
    /// Segments the external sort wrote to temporary files.
    Built(&'a [SegmentFile]),
    /// Verified source sections, copied unchanged.
    Source(&'a [SectionDescriptor]),
}

impl BucketSections<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Built(segments) => segments.len(),
            Self::Source(sections) => sections.len(),
        }
    }
}

fn write_final_container(
    source: &mut File,
    layout: &FileLayout,
    chunks: &[MetadataChunk],
    signatures: &[SectionDescriptor],
    buckets: &BucketSections<'_>,
    destination_temp: &Path,
) -> Result<(), BuildError> {
    let section_count = chunks
        .len()
        .checked_mul(2)
        .and_then(|count| count.checked_add(signatures.len()))
        .and_then(|count| count.checked_add(buckets.len()))
        .ok_or(BuildError::LengthOverflow)?;
    let section_count = u32::try_from(section_count).map_err(|_| BuildError::LengthOverflow)?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination_temp)?;
    let mut output = BufWriter::new(file);
    output.write_all(&encode_header(layout.metadata(), section_count))?;

    // Copy every key chunk, then every band-hash chunk, preserving row pairing.
    for chunk in chunks {
        copy_framed_source_section(source, &mut output, SectionKind::Keys, chunk.keys)?;
    }
    for chunk in chunks {
        copy_framed_source_section(source, &mut output, SectionKind::BandHashes, chunk.hashes)?;
    }
    // Signature rows follow key order, which the copied keys section preserves.
    for descriptor in signatures {
        copy_framed_source_section(source, &mut output, SectionKind::Signatures, *descriptor)?;
    }
    match buckets {
        BucketSections::Built(segments) => {
            for segment in *segments {
                output.write_all(&encode_section_header(
                    SectionKind::Buckets,
                    true,
                    segment.bytes,
                    segment.checksum,
                ))?;
                let mut payload = BufReader::new(File::open(&segment.path)?);
                io::copy(&mut payload, &mut output)?;
            }
        }
        BucketSections::Source(sections) => {
            for descriptor in *sections {
                copy_framed_source_section(source, &mut output, SectionKind::Buckets, *descriptor)?;
            }
        }
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(())
}

fn copy_framed_source_section(
    source: &mut File,
    output: &mut impl Write,
    kind: SectionKind,
    descriptor: SectionDescriptor,
) -> Result<(), BuildError> {
    output.write_all(&encode_section_header(
        kind,
        descriptor.required(),
        descriptor.payload_length(),
        descriptor.checksum(),
    ))?;
    copy_file_range(
        source,
        descriptor.payload_offset(),
        descriptor.payload_length(),
        output,
    )
}

fn encode_header(metadata: &IndexMetadata, section_count: u32) -> [u8; HEADER_BYTES] {
    let mut header = [0_u8; HEADER_BYTES];
    header[0..8].copy_from_slice(&FILE_MAGIC);
    header[8..10].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&HEADER_BYTES_U16.to_le_bytes());
    header[12..14].copy_from_slice(&algorithm_raw(metadata.algorithm()).to_le_bytes());
    header[14..16].copy_from_slice(&scheme_raw(metadata.signature_scheme()).to_le_bytes());
    header[16..18].copy_from_slice(&metadata.signature_scheme().width_bits().to_le_bytes());
    header[18..20].copy_from_slice(&codec_raw(metadata.key_codec()).to_le_bytes());
    header[20..24].copy_from_slice(&metadata.num_perm().to_le_bytes());
    header[24..28].copy_from_slice(&metadata.bands().to_le_bytes());
    header[28..32].copy_from_slice(&metadata.rows().to_le_bytes());
    header[32..36].copy_from_slice(&section_count.to_le_bytes());
    header[40..48].copy_from_slice(&metadata.seed().to_le_bytes());
    header[48..56].copy_from_slice(&metadata.threshold().to_le_bytes());
    header[56..64].copy_from_slice(&metadata.feature_flags().to_le_bytes());
    let checksum = crc32fast::hash(&header[..64]);
    header[64..68].copy_from_slice(&checksum.to_le_bytes());
    header
}

fn encode_section_header(
    kind: SectionKind,
    required: bool,
    payload_length: u64,
    checksum: u32,
) -> [u8; SECTION_HEADER_BYTES] {
    let mut header = [0_u8; SECTION_HEADER_BYTES];
    let flags = if required { SECTION_REQUIRED } else { 0 };
    header[0..2].copy_from_slice(&section_kind_raw(kind).to_le_bytes());
    header[2..4].copy_from_slice(&flags.to_le_bytes());
    header[4..12].copy_from_slice(&payload_length.to_le_bytes());
    header[12..16].copy_from_slice(&checksum.to_le_bytes());
    header
}

const fn algorithm_raw(algorithm: Algorithm) -> u16 {
    match algorithm {
        Algorithm::MinHashLsh => 1,
    }
}

const fn scheme_raw(scheme: SignatureScheme) -> u16 {
    match scheme {
        SignatureScheme::PariAffine32V1 => 1,
        SignatureScheme::PariAffine64V1 => 2,
    }
}

const fn codec_raw(codec: CodecId) -> u16 {
    match codec {
        CodecId::Bytes => 1,
        CodecId::Utf8 => 2,
        CodecId::U64 => 3,
        CodecId::I64 => 4,
        CodecId::Json => 5,
    }
}

const fn section_kind_raw(kind: SectionKind) -> u16 {
    match kind {
        SectionKind::Keys => 1,
        SectionKind::BandHashes => 2,
        SectionKind::Buckets => 3,
        SectionKind::Tombstones => 4,
        SectionKind::Signatures => 5,
    }
}

fn write_spill_record(writer: &mut impl Write, record: SpillRecord) -> Result<(), BuildError> {
    writer.write_all(&record.band.to_le_bytes())?;
    writer.write_all(&record.hash.to_le_bytes())?;
    writer.write_all(&record.key.to_le_bytes())?;
    Ok(())
}

fn read_spill_record(reader: &mut impl Read) -> Result<Option<SpillRecord>, BuildError> {
    let mut raw = [0_u8; SPILL_RECORD_BYTES];
    let mut read = 0;
    while read < raw.len() {
        match reader.read(&mut raw[read..])? {
            0 if read == 0 => return Ok(None),
            0 => {
                return Err(BuildError::InvalidSource {
                    reason: "truncated spill record",
                });
            }
            count => read += count,
        }
    }
    Ok(Some(SpillRecord {
        band: u32::from_le_bytes(
            raw[0..4]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
        hash: u64::from_le_bytes(
            raw[4..12]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
        key: u64::from_le_bytes(
            raw[12..20]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
    }))
}

fn finish_descriptor(writer: &mut impl Write, draft: DescriptorDraft) -> Result<(), BuildError> {
    writer.write_all(&draft.key.band().to_le_bytes())?;
    writer.write_all(&draft.member_count.to_le_bytes())?;
    writer.write_all(&draft.key.hash().to_le_bytes())?;
    writer.write_all(&draft.relative_offset.to_le_bytes())?;
    writer.write_all(&draft.checksum.to_le_bytes())?;
    Ok(())
}

fn read_descriptor_optional(reader: &mut impl Read) -> Result<Option<DescriptorDraft>, BuildError> {
    let mut raw = [0_u8; DESCRIPTOR_BYTES];
    let mut read = 0;
    while read < raw.len() {
        match reader.read(&mut raw[read..])? {
            0 if read == 0 => return Ok(None),
            0 => {
                return Err(BuildError::InvalidSource {
                    reason: "truncated temporary descriptor",
                });
            }
            count => read += count,
        }
    }
    Ok(Some(DescriptorDraft {
        key: BucketKey::new(
            u32::from_le_bytes(
                raw[0..4]
                    .try_into()
                    .map_err(|_| BuildError::LengthOverflow)?,
            ),
            u64::from_le_bytes(
                raw[8..16]
                    .try_into()
                    .map_err(|_| BuildError::LengthOverflow)?,
            ),
        ),
        member_count: u32::from_le_bytes(
            raw[4..8]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
        relative_offset: u64::from_le_bytes(
            raw[16..24]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
        checksum: u32::from_le_bytes(
            raw[24..28]
                .try_into()
                .map_err(|_| BuildError::LengthOverflow)?,
        ),
    }))
}

fn copy_file_range(
    source: &mut File,
    offset: u64,
    length: u64,
    writer: &mut impl Write,
) -> Result<(), BuildError> {
    source.seek(SeekFrom::Start(offset))?;
    let mut remaining = length;
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    while remaining > 0 {
        let count = usize::try_from(remaining.min(COPY_BUFFER_BYTES_U64))
            .map_err(|_| BuildError::LengthOverflow)?;
        source.read_exact(&mut buffer[..count])?;
        writer.write_all(&buffer[..count])?;
        remaining -= u64::try_from(count).map_err(|_| BuildError::LengthOverflow)?;
    }
    Ok(())
}

fn build_nonce() -> Result<u128, BuildError> {
    let duration =
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| BuildError::InvalidSource {
                reason: "system clock is before UNIX epoch",
            })?;
    Ok(duration.as_nanos() ^ u128::from(std::process::id()))
}

fn temp_path(destination: &Path, nonce: u128, suffix: &str) -> PathBuf {
    let name = destination
        .file_name()
        .map_or_else(|| "pari".into(), |name| name.to_string_lossy());
    destination.with_file_name(format!(".{name}.{nonce:032x}.{suffix}.tmp"))
}

fn publish_no_replace(temporary: &Path, destination: &Path) -> Result<(), BuildError> {
    publish_no_replace_with(
        temporary,
        destination,
        |path| fs::remove_file(path),
        sync_parent,
    )
}

fn publish_no_replace_with<R, S>(
    temporary: &Path,
    destination: &Path,
    remove_temporary: R,
    sync_directory: S,
) -> Result<(), BuildError>
where
    R: FnOnce(&Path) -> io::Result<()>,
    S: FnOnce(&Path) -> io::Result<()>,
{
    let identity = Handle::from_path(temporary)?;
    // Both names are in the same directory, so a hard link atomically claims
    // the destination without exposing a partially written file or replacing
    // a destination created by another process.
    match fs::hard_link(temporary, destination) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            return Err(BuildError::AlreadyExists(destination.to_path_buf()));
        }
        Err(error) => return Err(BuildError::Io(error)),
    }

    if let Err(error) = remove_temporary(temporary) {
        return Err(recover_after_publication(
            temporary,
            destination,
            &identity,
            error,
        ));
    }
    if let Err(error) = sync_directory(destination) {
        return Err(recover_after_publication(
            temporary,
            destination,
            &identity,
            error,
        ));
    }
    Ok(())
}

fn recover_after_publication(
    temporary: &Path,
    destination: &Path,
    identity: &Handle,
    original: io::Error,
) -> BuildError {
    let kind = original.kind();
    let rollback = rollback_final(destination, identity)
        .err()
        .map(|error| error.to_string());
    let cleanup = remove_file_if_exists(temporary)
        .err()
        .map(|error| error.to_string());
    if rollback.is_none() && cleanup.is_none() {
        return BuildError::Io(original);
    }
    BuildError::Io(io::Error::new(
        kind,
        PublicationRecoveryError {
            original,
            rollback,
            cleanup,
        },
    ))
}

fn rollback_final(destination: &Path, identity: &Handle) -> io::Result<()> {
    let current = match Handle::from_path(destination) {
        Ok(current) => current,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if &current != identity {
        return Ok(());
    }
    fs::remove_file(destination)?;
    sync_parent(destination)
}

fn remove_file_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[derive(Debug)]
struct PublicationRecoveryError {
    original: io::Error,
    rollback: Option<String>,
    cleanup: Option<String>,
}

impl fmt::Display for PublicationRecoveryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.original)?;
        if let Some(rollback) = &self.rollback {
            write!(
                formatter,
                "; also failed to roll back destination: {rollback}"
            )?;
        }
        if let Some(cleanup) = &self.cleanup {
            write!(
                formatter,
                "; also failed to remove temporary file: {cleanup}"
            )?;
        }
        Ok(())
    }
}

impl Error for PublicationRecoveryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.original)
    }
}

#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
fn sync_parent(path: &Path) -> io::Result<()> {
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
        File::open(parent)?.sync_all()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs, io,
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    use pari_core::{MinHash32, MinHash64};
    use pari_store::{PersistentIndex32, PersistentIndex64};
    use pari_store_lazy::{build_from_snapshot, LazyIndex32, LazyIndex64};

    use super::{
        build_external, build_external_with_hook, publish_no_replace_with, sync_parent, BuildError,
        BuildOptions,
    };

    static NEXT_TEST_PATH: AtomicU64 = AtomicU64::new(0);

    fn test_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pari-external-{name}-{}-{}.idx",
            std::process::id(),
            NEXT_TEST_PATH.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn cleanup(path: &Path) {
        let _ = fs::remove_file(path);
    }

    fn temporary_artifacts(destination: &Path) -> Vec<PathBuf> {
        let parent = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let prefix = format!(
            ".{}.",
            destination
                .file_name()
                .expect("destination file name")
                .to_string_lossy()
        );
        fs::read_dir(parent)
            .expect("read destination parent")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                let name = path
                    .file_name()
                    .expect("temporary file name")
                    .to_string_lossy();
                name.starts_with(&prefix) && name.ends_with(".tmp")
            })
            .collect()
    }

    fn sketch(base: u64) -> MinHash32 {
        let mut sketch = MinHash32::new(128, 7).expect("valid sketch");
        for value in base..base + 40 {
            sketch.update(&value.to_le_bytes());
        }
        sketch
    }

    fn source_fixture(name: &str) -> (PathBuf, Vec<MinHash32>) {
        let source = test_path(&format!("{name}-source"));
        cleanup(&source);
        let sketches = (0_u64..32)
            .map(|item| sketch(item.saturating_mul(1_000)))
            .collect::<Vec<_>>();
        let mut store = PersistentIndex32::create(&source, 0.8, 128, 7).expect("create source");
        store
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, sketch)| (u64::try_from(key).expect("test key fits u64"), sketch)),
            )
            .expect("insert source");
        store.sync().expect("sync source");
        (source, sketches)
    }

    fn source_fixture64(name: &str) -> (PathBuf, Vec<MinHash64>) {
        let source = test_path(&format!("{name}-source64"));
        cleanup(&source);
        let sketches = (0_u64..32)
            .map(|item| {
                let mut sketch = MinHash64::new(128, 7).expect("valid affine64 sketch");
                for value in item.saturating_mul(1_000)..item.saturating_mul(1_000) + 40 {
                    sketch.update(&value.to_le_bytes());
                }
                sketch
            })
            .collect::<Vec<_>>();
        let mut store =
            PersistentIndex64::create(&source, 0.8, 128, 7).expect("create affine64 source");
        store
            .insert_many(
                sketches
                    .iter()
                    .enumerate()
                    .map(|(key, sketch)| (u64::try_from(key).expect("small key"), sketch)),
            )
            .expect("insert affine64 source");
        store.sync().expect("sync affine64 source");
        (source, sketches)
    }

    #[test]
    fn tiny_spills_are_byte_identical_to_reference_builder() {
        let (source, _) = source_fixture("identical");
        let reference = test_path("identical-reference");
        let external = test_path("identical-external");
        cleanup(&reference);
        cleanup(&external);
        build_from_snapshot(&source, &reference).expect("reference build");
        let stats = build_external(
            &source,
            &external,
            BuildOptions {
                max_buffer_records: 7,
                reuse_source_buckets: false,
            },
        )
        .expect("external build");
        assert!(stats.spill_runs > 1);
        assert!(stats.peak_buffered_records <= 7);
        assert_eq!(
            fs::read(&external).expect("external bytes"),
            fs::read(&reference).expect("reference bytes")
        );
        assert!(temporary_artifacts(&external).is_empty());
        cleanup(&source);
        cleanup(&reference);
        cleanup(&external);
    }

    #[test]
    fn externally_built_queries_match_phase1() {
        let (source, sketches) = source_fixture("query");
        let external = test_path("query-external");
        cleanup(&external);
        build_external(
            &source,
            &external,
            BuildOptions {
                max_buffer_records: 11,
                reuse_source_buckets: false,
            },
        )
        .expect("external build");
        let phase1 = PersistentIndex32::open(&source).expect("phase1");
        let mut lazy = LazyIndex32::open(&external).expect("lazy");
        for query in sketches.iter().take(8) {
            assert_eq!(
                lazy.query(query).expect("lazy query"),
                phase1.query(query).expect("phase1 query")
            );
        }
        cleanup(&source);
        cleanup(&external);
    }

    #[test]
    fn zero_buffer_is_rejected_without_destination() {
        let (source, _) = source_fixture("zero");
        let destination = test_path("zero-output");
        cleanup(&destination);
        assert!(matches!(
            build_external(
                &source,
                &destination,
                BuildOptions {
                    max_buffer_records: 0,
                    reuse_source_buckets: false,
                },
            ),
            Err(BuildError::InvalidOptions { .. })
        ));
        assert!(!destination.exists());
        cleanup(&source);
    }

    #[test]
    fn pre_existing_destination_is_preserved_without_temporary_files() {
        let (source, _) = source_fixture("pre-existing");
        let destination = test_path("pre-existing-output");
        cleanup(&destination);
        let existing = b"pre-existing destination";
        fs::write(&destination, existing).expect("write existing destination");

        let error = build_external(
            &source,
            &destination,
            BuildOptions {
                max_buffer_records: 7,
                reuse_source_buckets: false,
            },
        )
        .expect_err("existing destination must be rejected");

        assert!(matches!(
            error,
            BuildError::AlreadyExists(path) if path == destination
        ));
        assert_eq!(
            fs::read(&destination).expect("existing destination bytes"),
            existing
        );
        assert!(temporary_artifacts(&destination).is_empty());
        cleanup(&source);
        cleanup(&destination);
    }

    #[test]
    fn concurrent_source_replacement_does_not_mix_generations() {
        let (source, sketches) = source_fixture("source-race");
        let expected = test_path("source-race-expected");
        build_external(&source, &expected, BuildOptions::default()).expect("baseline");
        let original = fs::File::open(&source).expect("open source");
        // A writer replaces the file under the same name, changing key 0's buckets.
        let mut writer = PersistentIndex32::open(&source).expect("open writer");
        assert!(writer.remove(0));
        writer.insert(0, &sketches[1]).expect("replace key");
        writer.compact().expect("publish replacement");
        drop(writer);
        for reuse_source_buckets in [false, true] {
            let output = test_path("source-race-output");
            super::build_from_file(
                original.try_clone().expect("source handle"),
                &output,
                BuildOptions {
                    reuse_source_buckets,
                    ..BuildOptions::default()
                },
                || Ok(()),
            )
            .expect("build from open snapshot");
            let mut reader = LazyIndex32::open(&output).expect("open copy");
            assert_eq!(reader.query(&sketches[0]).expect("query"), vec![0]);
            assert_eq!(
                fs::read(&expected).expect("expected"),
                fs::read(&output).expect("output")
            );
            drop(reader);
            cleanup(&output);
        }
        cleanup(&expected);
        cleanup(&source);
    }

    #[test]
    fn concurrent_destination_wins_publication_and_cleans_temporary_files() {
        let (source, _) = source_fixture("publication-race");
        let destination = test_path("publication-race-output");
        cleanup(&destination);
        let competing = b"concurrently published destination";

        let error = build_external_with_hook(
            &source,
            &destination,
            BuildOptions {
                max_buffer_records: 7,
                reuse_source_buckets: false,
            },
            || {
                fs::write(&destination, competing)?;
                Ok(())
            },
        )
        .expect_err("concurrent destination must win publication");

        assert!(matches!(
            error,
            BuildError::AlreadyExists(path) if path == destination
        ));
        assert_eq!(
            fs::read(&destination).expect("competing destination bytes"),
            competing
        );
        assert!(temporary_artifacts(&destination).is_empty());
        cleanup(&source);
        cleanup(&destination);
    }

    #[test]
    fn cleanup_failure_after_link_rolls_back_owned_destination() {
        let temporary = test_path("cleanup-failure-temp");
        let destination = test_path("cleanup-failure-output");
        cleanup(&temporary);
        cleanup(&destination);
        fs::write(&temporary, b"complete external index").expect("write temporary");

        let error = publish_no_replace_with(
            &temporary,
            &destination,
            |_| Err(io::Error::other("forced temporary cleanup failure")),
            sync_parent,
        )
        .expect_err("publication must fail");

        assert!(error
            .to_string()
            .contains("forced temporary cleanup failure"));
        assert!(
            !destination.exists(),
            "owned destination was not rolled back"
        );
        assert!(!temporary.exists(), "temporary file was not cleaned");
    }

    #[test]
    fn cleanup_failure_preserves_concurrent_destination_replacement() {
        let temporary = test_path("replacement-temp");
        let destination = test_path("replacement-output");
        cleanup(&temporary);
        cleanup(&destination);
        fs::write(&temporary, b"complete external index").expect("write temporary");
        let replacement_path = destination.clone();
        let replacement = b"concurrent replacement";

        let error = publish_no_replace_with(
            &temporary,
            &destination,
            move |_| {
                fs::remove_file(&replacement_path)?;
                fs::write(&replacement_path, replacement)?;
                Err(io::Error::other("forced temporary cleanup failure"))
            },
            sync_parent,
        )
        .expect_err("publication must fail");

        assert!(error
            .to_string()
            .contains("forced temporary cleanup failure"));
        assert_eq!(
            fs::read(&destination).expect("replacement remains"),
            replacement
        );
        assert!(!temporary.exists(), "temporary file was not cleaned");
        cleanup(&destination);
    }

    #[test]
    fn directory_sync_failure_rolls_back_owned_destination() {
        let temporary = test_path("sync-failure-temp");
        let destination = test_path("sync-failure-output");
        cleanup(&temporary);
        cleanup(&destination);
        fs::write(&temporary, b"complete external index").expect("write temporary");

        let error = publish_no_replace_with(
            &temporary,
            &destination,
            |path| fs::remove_file(path),
            |_| Err(io::Error::other("forced directory sync failure")),
        )
        .expect_err("publication must fail");

        assert!(error.to_string().contains("forced directory sync failure"));
        assert!(
            !destination.exists(),
            "owned destination was not rolled back"
        );
        assert!(!temporary.exists(), "temporary file was not removed");
    }

    #[test]
    fn affine64_spill_sizes_match_reference_bytes_and_queries() {
        let (source, sketches) = source_fixture64("affine64");
        let reference = test_path("affine64-reference");
        let external_small = test_path("affine64-external-small");
        let external_large = test_path("affine64-external-large");
        for path in [&reference, &external_small, &external_large] {
            cleanup(path);
        }
        build_from_snapshot(&source, &reference).expect("build affine64 reference");
        build_external(
            &source,
            &external_small,
            BuildOptions {
                max_buffer_records: 7,
                reuse_source_buckets: false,
            },
        )
        .expect("build small affine64 spills");
        build_external(
            &source,
            &external_large,
            BuildOptions {
                max_buffer_records: 23,
                reuse_source_buckets: false,
            },
        )
        .expect("build large affine64 spills");
        let reference_bytes = fs::read(&reference).expect("reference bytes");
        assert_eq!(
            fs::read(&external_small).expect("small-spill bytes"),
            reference_bytes
        );
        assert_eq!(
            fs::read(&external_large).expect("large-spill bytes"),
            reference_bytes
        );

        let phase1 = PersistentIndex64::open(&source).expect("open affine64 source");
        let mut lazy = LazyIndex64::open(&external_small).expect("open affine64 external");
        for query in sketches.iter().take(8) {
            assert_eq!(
                lazy.query(query).expect("external affine64 query"),
                phase1.query(query).expect("source affine64 query")
            );
        }
        cleanup(&source);
        cleanup(&reference);
        cleanup(&external_small);
        cleanup(&external_large);
    }
}
