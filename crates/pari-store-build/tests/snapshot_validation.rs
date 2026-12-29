use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use pari_format::{
    decode_bucket_segment, encode_bucket_segment, read_bucket_members, Algorithm, BucketKey,
    BucketRecord, CodecId, FileLayout, IndexFile, IndexMetadata, Section, SectionKind,
    SignatureScheme,
};
use pari_store_build::{build_external, BuildOptions};
use pari_store_lazy::{build_from_snapshot, LazyIndex32, LazyIndex64, LazyStoreError};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "pari-validation-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("owned fixture directory");
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn snapshot(
    scheme: SignatureScheme,
    keys: &[u64],
    shared: bool,
    buckets: bool,
    tombstones: Option<bool>,
) -> Vec<u8> {
    let metadata = IndexMetadata::new(
        Algorithm::MinHashLsh,
        scheme,
        CodecId::U64,
        8,
        7,
        0.8,
        2,
        4,
        0,
    )
    .expect("metadata");
    let mut key_bytes = u64::try_from(keys.len())
        .expect("count")
        .to_le_bytes()
        .to_vec();
    let mut hashes = key_bytes.clone();
    for (position, key) in keys.iter().enumerate() {
        key_bytes.extend_from_slice(&key.to_le_bytes());
        let base = if shared {
            11
        } else {
            11 + u64::try_from(position).expect("position") * 2
        };
        hashes.extend_from_slice(&base.to_le_bytes());
        hashes.extend_from_slice(&(base + 1).to_le_bytes());
    }
    let mut sections = vec![
        Section::new(SectionKind::Keys, true, key_bytes).expect("keys"),
        Section::new(SectionKind::BandHashes, true, hashes).expect("hashes"),
    ];
    if buckets {
        let mut members = keys.to_vec();
        members.sort_unstable();
        members.dedup();
        let records = if members.is_empty() {
            vec![]
        } else {
            vec![
                BucketRecord::new(BucketKey::new(0, 11), &members),
                BucketRecord::new(BucketKey::new(1, 12), &members),
            ]
        };
        sections.push(
            Section::new(
                SectionKind::Buckets,
                true,
                encode_bucket_segment(&records).expect("buckets"),
            )
            .expect("section"),
        );
    }
    if let Some(required) = tombstones {
        sections
            .push(Section::new(SectionKind::Tombstones, required, vec![0; 8]).expect("extension"));
    }
    IndexFile::new(metadata, sections)
        .expect("container")
        .encode()
        .expect("encode")
}

fn lazy_count(path: &Path, scheme: SignatureScheme) -> Result<usize, LazyStoreError> {
    match scheme {
        SignatureScheme::PariAffine32V1 => LazyIndex32::open(path).map(|index| index.stats().items),
        SignatureScheme::PariAffine64V1 => LazyIndex64::open(path).map(|index| index.stats().items),
    }
}

#[test]
fn lazy_open_rejects_key_checksum_count_and_uniqueness_errors() {
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        for failure in ["checksum", "count", "overflow", "duplicate"] {
            let fixture = Fixture::new();
            let path = fixture.path("source");
            let mut bytes = snapshot(
                scheme,
                if failure == "duplicate" {
                    &[1, 9, 1]
                } else {
                    &[1, 9]
                },
                true,
                true,
                None,
            );
            if failure != "duplicate" {
                let mut cursor = Cursor::new(&bytes);
                let layout = FileLayout::read_from(&mut cursor).expect("layout");
                let descriptor = layout.section(SectionKind::Keys).expect("keys");
                let offset = usize::try_from(descriptor.payload_offset()).expect("offset");
                if failure == "checksum" {
                    bytes[offset + 8] ^= 1;
                } else {
                    let file = IndexFile::decode(&bytes).expect("file");
                    let mut sections = file.sections().to_vec();
                    let mut payload = sections[0].payload().to_vec();
                    payload[..8].copy_from_slice(
                        &(if failure == "overflow" { u64::MAX } else { 3 }).to_le_bytes(),
                    );
                    sections[0] = Section::new(SectionKind::Keys, true, payload).expect("keys");
                    bytes = IndexFile::new(file.metadata().clone(), sections)
                        .expect("file")
                        .encode()
                        .expect("encode");
                }
            }
            fs::write(&path, bytes).expect("write");
            assert!(
                lazy_count(&path, scheme).is_err(),
                "accepted {scheme:?} {failure}"
            );
        }
    }
}

#[test]
fn lazy_open_checks_band_hash_integrity_and_row_alignment() {
    let fixture = Fixture::new();
    let path = fixture.path("broken-hashes");
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        let original = snapshot(scheme, &[1, 9], true, true, None);
        let layout = FileLayout::read_from(&mut Cursor::new(&original)).expect("layout");
        let hashes = layout.section(SectionKind::BandHashes).expect("hashes");
        let mut damaged = original.clone();
        damaged[usize::try_from(hashes.payload_offset()).expect("offset") + 8] ^= 1;
        fs::write(&path, damaged).expect("write");
        assert!(
            lazy_count(&path, scheme).is_err(),
            "accepted damaged band hashes"
        );

        // Reframe the table with a valid checksum but an incorrect shape.
        let file = IndexFile::decode(&original).expect("decode");
        for (count, len) in [(1_u64, 24), (2, 24), (u64::MAX, 40)] {
            let mut sections = file.sections().to_vec();
            let mut payload = sections[1].payload()[..len].to_vec();
            payload[..8].copy_from_slice(&count.to_le_bytes());
            sections[1] = Section::new(SectionKind::BandHashes, true, payload).expect("hashes");
            let invalid = IndexFile::new(file.metadata().clone(), sections).expect("file");
            fs::write(&path, invalid.encode().expect("encode")).expect("write");
            assert!(
                lazy_count(&path, scheme).is_err(),
                "accepted {count} rows of {len} bytes"
            );
        }
    }
}

#[test]
fn converters_reject_duplicate_keys_and_required_unknown_semantics() {
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        for failure in ["adjacent", "nonadjacent", "tombstone"] {
            let tombstone = failure == "tombstone";
            let fixture = Fixture::new();
            let source = fixture.path("source");
            let keys = if tombstone {
                vec![1, 9]
            } else if failure == "nonadjacent" {
                vec![9, 1, 9]
            } else {
                vec![9, 9]
            };
            fs::write(
                &source,
                snapshot(scheme, &keys, false, false, tombstone.then_some(true)),
            )
            .expect("source");
            for external in [false, true] {
                let output = fixture.path(if external { "external" } else { "reference" });
                let rejected = if external {
                    build_external(
                        &source,
                        &output,
                        BuildOptions {
                            max_buffer_records: 1,
                            reuse_source_buckets: false,
                        },
                    )
                    .is_err()
                } else {
                    build_from_snapshot(&source, &output).is_err()
                };
                assert!(
                    rejected,
                    "accepted {scheme:?}, tombstone={tombstone}, external={external}"
                );
                assert!(!output.exists());
                assert_eq!(fs::read_dir(&fixture.0).expect("directory").count(), 1);
            }
        }
    }
}

#[test]
fn unordered_unique_legacy_keys_remain_supported_with_canonical_members() {
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        let fixture = Fixture::new();
        let source = fixture.path("source");
        let keys = [u64::MAX, 9, 0];
        fs::write(&source, snapshot(scheme, &keys, true, false, Some(false))).expect("source");
        let reference = fixture.path("reference");
        build_from_snapshot(&source, &reference).expect("valid legacy source");
        for size in [1, 3, usize::MAX] {
            let output = fixture.path(&format!("external-{size}"));
            build_external(
                &source,
                &output,
                BuildOptions {
                    max_buffer_records: size,
                    reuse_source_buckets: false,
                },
            )
            .expect("external");
            assert_eq!(
                fs::read(&output).expect("external"),
                fs::read(&reference).expect("reference")
            );
            assert_eq!(lazy_count(&output, scheme).expect("lazy open"), 3);
            let mut reader = fs::File::open(&output).expect("open");
            let layout = FileLayout::read_from(&mut reader).expect("layout");
            let descriptor = layout.section(SectionKind::Buckets).expect("buckets");
            let locations =
                decode_bucket_segment(&layout, &mut reader, descriptor, 2).expect("directory");
            for location in locations {
                assert_eq!(
                    read_bucket_members(&layout, &mut reader, location).expect("members"),
                    [0, 9, u64::MAX]
                );
            }
        }
    }
}

#[test]
fn maximum_buffer_limit_does_not_preallocate_beyond_small_input() {
    for keys in [vec![], vec![0], vec![0, u64::MAX]] {
        let fixture = Fixture::new();
        let source = fixture.path("source");
        let output = fixture.path("output");
        fs::write(
            &source,
            snapshot(SignatureScheme::PariAffine32V1, &keys, true, false, None),
        )
        .expect("source");
        let result = std::panic::catch_unwind(|| {
            build_external(
                &source,
                &output,
                BuildOptions {
                    max_buffer_records: usize::MAX,
                    reuse_source_buckets: false,
                },
            )
        });
        assert!(
            result.is_ok(),
            "large buffer limit panicked for a small source"
        );
        let stats = result.expect("no panic").expect("valid build");
        assert_eq!(
            stats.records,
            u64::try_from(keys.len() * 2).expect("records")
        );
        assert!(stats.peak_buffered_records <= keys.len() * 3);
    }
}

#[test]
fn external_builder_creates_a_missing_destination_parent() {
    let fixture = Fixture::new();
    let source = fixture.path("source");
    fs::write(
        &source,
        snapshot(SignatureScheme::PariAffine32V1, &[1, 9], true, false, None),
    )
    .expect("source");
    let output = fixture.path("new/nested/output");
    build_external(
        &source,
        &output,
        BuildOptions {
            max_buffer_records: 1,
            reuse_source_buckets: false,
        },
    )
    .expect("create parent");
    assert_eq!(
        lazy_count(&output, SignatureScheme::PariAffine32V1).expect("open"),
        2
    );
}

#[test]
fn key_validation_crosses_checksum_buffer_boundaries() {
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        let fixture = Fixture::new();
        let path = fixture.path("source");
        let mut keys = (0_u64..8193).collect::<Vec<_>>();
        fs::write(&path, snapshot(scheme, &keys, true, true, None)).expect("valid source");
        assert_eq!(
            lazy_count(&path, scheme).expect("multi-buffer catalog"),
            8193
        );
        keys[8192] = 8191;
        fs::write(&path, snapshot(scheme, &keys, true, true, None))
            .expect("duplicate across boundary");
        assert!(lazy_count(&path, scheme).is_err());
    }
}

#[test]
fn failed_build_preserves_existing_names_and_blocking_parent_files() {
    let fixture = Fixture::new();
    let source = fixture.path("source");
    fs::write(
        &source,
        snapshot(SignatureScheme::PariAffine32V1, &[9, 9], false, false, None),
    )
    .expect("source");
    let output = fixture.path("output");
    fs::write(&output, b"preserve").expect("existing");
    assert!(build_external(&source, &output, BuildOptions::default()).is_err());
    assert_eq!(fs::read(&output).expect("existing"), b"preserve");
    assert!(build_external(&source, output.join("child"), BuildOptions::default()).is_err());
    assert_eq!(fs::read(&output).expect("parent file"), b"preserve");
}

#[test]
fn empty_advanced_parameter_indexes_round_trip_without_runtime_band_tables() {
    use pari_index::LshParams;
    use pari_store::{PersistentIndex32, PersistentIndex64};
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        let fixture = Fixture::new();
        let source = fixture.path("source");
        let params = LshParams::new(16_384, 4);
        match scheme {
            SignatureScheme::PariAffine32V1 => {
                PersistentIndex32::create_with_params(&source, 0.8, 65_536, 7, params)
                    .expect("create")
                    .close()
                    .expect("close");
            }
            SignatureScheme::PariAffine64V1 => {
                PersistentIndex64::create_with_params(&source, 0.8, 65_536, 7, params)
                    .expect("create")
                    .close()
                    .expect("close");
            }
        }
        assert!(fs::metadata(&source).expect("small empty file").len() < 1024);
        assert_eq!(lazy_count(&source, scheme).expect("open"), 0);
        let output = fixture.path("converted");
        build_external(
            &source,
            &output,
            BuildOptions {
                max_buffer_records: usize::MAX,
                reuse_source_buckets: false,
            },
        )
        .expect("empty build");
        assert_eq!(lazy_count(&output, scheme).expect("converted"), 0);
    }
}

fn create_shared_source(
    source: &Path,
    scheme: SignatureScheme,
    sketch32: &pari_core::MinHash32,
    sketch64: &pari_core::MinHash64,
) {
    use pari_store::{PersistentIndex32, PersistentIndex64};
    match scheme {
        SignatureScheme::PariAffine32V1 => {
            let mut index = PersistentIndex32::create(source, 0.8, 8, 7).expect("create");
            index
                .insert_many([(0, sketch32), (u64::MAX, sketch32)])
                .expect("insert");
            index.close().expect("close");
        }
        SignatureScheme::PariAffine64V1 => {
            let mut index = PersistentIndex64::create(source, 0.8, 8, 7).expect("create");
            index
                .insert_many([(0, sketch64), (u64::MAX, sketch64)])
                .expect("insert");
            index.close().expect("close");
        }
    }
}

#[test]
fn lazy_queries_filter_stale_members_against_the_live_key_catalog() {
    use pari_core::{MinHash32, MinHash64};
    use pari_store::{PersistentIndex32, PersistentIndex64};
    for scheme in [
        SignatureScheme::PariAffine32V1,
        SignatureScheme::PariAffine64V1,
    ] {
        let fixture = Fixture::new();
        let source = fixture.path("source");
        let mut sketch32 = MinHash32::new(8, 7).expect("sketch");
        sketch32.update(b"known");
        let mut sketch64 = MinHash64::new(8, 7).expect("sketch");
        sketch64.update(b"known");
        create_shared_source(&source, scheme, &sketch32, &sketch64);
        let bytes = fs::read(&source).expect("source");
        let file = IndexFile::decode(&bytes).expect("container");
        let mut reader = Cursor::new(&bytes);
        let layout = FileLayout::read_from(&mut reader).expect("layout");
        let mut sections = file
            .sections()
            .iter()
            .filter(|s| s.kind() != SectionKind::Buckets)
            .cloned()
            .collect::<Vec<_>>();
        for descriptor in layout
            .sections()
            .iter()
            .filter(|s| s.kind() == SectionKind::Buckets)
        {
            let locations = decode_bucket_segment(
                &layout,
                &mut reader,
                *descriptor,
                usize::try_from(layout.metadata().bands()).expect("bands"),
            )
            .expect("directory");
            let rows = locations
                .into_iter()
                .map(|location| {
                    let mut members =
                        read_bucket_members(&layout, &mut reader, location).expect("members");
                    members.push(5);
                    members.sort_unstable();
                    (location.key(), members)
                })
                .collect::<Vec<_>>();
            let records = rows
                .iter()
                .map(|(key, members)| BucketRecord::new(*key, members))
                .collect::<Vec<_>>();
            sections.push(
                Section::new(
                    SectionKind::Buckets,
                    true,
                    encode_bucket_segment(&records).expect("encode"),
                )
                .expect("section"),
            );
        }
        fs::write(
            &source,
            IndexFile::new(file.metadata().clone(), sections)
                .expect("container")
                .encode()
                .expect("encode"),
        )
        .expect("source");
        match scheme {
            SignatureScheme::PariAffine32V1 => {
                let persistent = PersistentIndex32::open(&source).expect("persistent");
                let expected = persistent.query(&sketch32).expect("query");
                assert_eq!(expected, [0, u64::MAX]);
                let mut lazy = LazyIndex32::open(&source).expect("lazy");
                lazy.set_observability(true);
                assert_eq!(lazy.query(&sketch32).expect("query"), expected);
                assert_eq!(
                    lazy.query_many([&sketch32, &sketch32]).expect("batch"),
                    vec![expected.clone(), expected]
                );
                assert!(lazy.stats().queries.expect("metrics").candidate_rate() <= 1.0);
            }
            SignatureScheme::PariAffine64V1 => {
                let persistent = PersistentIndex64::open(&source).expect("persistent");
                let expected = persistent.query(&sketch64).expect("query");
                assert_eq!(expected, [0, u64::MAX]);
                let mut lazy = LazyIndex64::open(&source).expect("lazy");
                lazy.set_observability(true);
                assert_eq!(lazy.query(&sketch64).expect("query"), expected);
                assert_eq!(
                    lazy.query_many([&sketch64, &sketch64]).expect("batch"),
                    vec![expected.clone(), expected]
                );
                assert!(lazy.stats().queries.expect("metrics").candidate_rate() <= 1.0);
            }
        }
    }
}

#[test]
fn reference_builder_preserves_stored_signatures_for_both_widths() {
    use pari_core::{MinHash32, MinHash64};
    use pari_index::ScoreFilter;
    use pari_store::{PersistentIndex32, PersistentIndex64, PersistentIndexOptions};

    macro_rules! check {
        ($writer:ty, $reader:ty, $sketch:ty) => {{
            let fixture = Fixture::new();
            let source = fixture.path("source");
            let options = PersistentIndexOptions::new().store_signatures(true);
            let mut writer =
                <$writer>::create_with_options(&source, 0.6, 32, 7, options).expect("create");
            let mut query = <$sketch>::new(32, 7).expect("sketch");
            query.update(b"query");
            for name in ["empty", "populated"] {
                if name == "populated" {
                    let mut other = query.clone();
                    other.update(b"other");
                    writer
                        .insert_many([(17, &query), (2, &other)])
                        .expect("insert");
                    writer.compact().expect("compact");
                }
                let copy = fixture.path(name);
                build_from_snapshot(&source, &copy).expect("convert");
                let mut reader = <$reader>::open(&copy).expect("open");
                assert!(reader.stores_signatures());
                assert_eq!(
                    reader
                        .query_scored(&query, ScoreFilter::new())
                        .expect("score copy"),
                    writer
                        .query_scored(&query, ScoreFilter::new())
                        .expect("score source")
                );
                let external = fixture.path(&format!("{name}-external"));
                build_external(&source, &external, BuildOptions::default()).expect("external");
                assert_eq!(
                    fs::read(copy).expect("copy"),
                    fs::read(external).expect("external")
                );
            }
        }};
    }
    check!(PersistentIndex32, LazyIndex32, MinHash32);
    check!(PersistentIndex64, LazyIndex64, MinHash64);
}

#[test]
fn external_builder_carries_stored_signatures() {
    use pari_core::MinHash32;
    use pari_store::{PersistentIndex32, PersistentIndexOptions, ScoreFilter};

    let fixture = Fixture::new();
    let source = fixture.path("signed-source");
    let sketches: Vec<_> = (0..20_u64)
        .map(|item| {
            let mut sketch = MinHash32::new(64, 3).expect("sketch");
            for value in item * 100..item * 100 + 40 {
                sketch.update(&value.to_le_bytes());
            }
            sketch
        })
        .collect();
    let mut index = PersistentIndex32::create_with_options(
        &source,
        0.6,
        64,
        3,
        PersistentIndexOptions::new().store_signatures(true),
    )
    .expect("create");
    index
        .insert_many(
            sketches
                .iter()
                .zip(0_u64..)
                .map(|(sketch, key)| (key, sketch)),
        )
        .expect("insert");
    index.close().expect("close");

    let output = fixture.path("signed-output");
    build_external(
        &source,
        &output,
        BuildOptions {
            max_buffer_records: 7,
            reuse_source_buckets: false,
        },
    )
    .expect("build");
    let built = PersistentIndex32::open(&output).expect("open built");
    assert!(built.stores_signatures());
    for (key, sketch) in (0_u64..).zip(&sketches) {
        assert_eq!(
            built.signature(key).expect("signature").as_ref(),
            Some(sketch)
        );
    }
    let scored = built
        .query_scored(&sketches[5], ScoreFilter::new().top_k(1))
        .expect("scored");
    assert_eq!(scored[0].key, 5);

    // A signature table that no longer matches the key count is rejected.
    let mut file = IndexFile::decode(&fs::read(&source).expect("source bytes")).expect("decode");
    let truncated = pari_format::encode_signature_segment(
        SignatureScheme::PariAffine32V1,
        64,
        0,
        std::iter::once(
            sketches[0]
                .signature()
                .iter()
                .map(|v| u64::from(*v))
                .collect::<Vec<_>>(),
        )
        .collect::<Vec<_>>()
        .iter()
        .map(Vec::as_slice),
    )
    .expect("segment");
    let sections = file
        .sections()
        .iter()
        .filter(|section| section.kind() != SectionKind::Signatures)
        .cloned()
        .chain(std::iter::once(
            Section::new(SectionKind::Signatures, false, truncated).expect("section"),
        ))
        .collect();
    file = IndexFile::new(file.metadata().clone(), sections).expect("file");
    let mismatched = fixture.path("mismatched-source");
    fs::write(&mismatched, file.encode().expect("encode")).expect("write");
    let rejected = fixture.path("rejected-reference");
    assert!(build_from_snapshot(&mismatched, &rejected).is_err());
    assert!(!rejected.exists());
    assert!(build_external(
        &mismatched,
        fixture.path("rejected"),
        BuildOptions::default()
    )
    .is_err());
}

/// Re-encode a snapshot with its `Keys`/`BandHashes` metadata split into pairs
/// of at most `rows` rows, as large catalogs are written.
fn split_metadata(source: &Path, output: &Path, rows: usize) -> usize {
    let file = IndexFile::decode(&fs::read(source).expect("source bytes")).expect("decode");
    let bands = usize::try_from(file.metadata().bands()).expect("bands");
    let payload = |kind| {
        file.sections()
            .iter()
            .find(|section| section.kind() == kind)
            .expect("metadata section")
            .payload()
            .to_vec()
    };
    let keys = payload(SectionKind::Keys);
    let hashes = payload(SectionKind::BandHashes);
    let count = usize::try_from(u64::from_le_bytes(keys[..8].try_into().expect("count")))
        .expect("count fits");
    let encode = |body: &[u8], rows: usize| {
        let mut bytes = u64::try_from(rows).expect("rows").to_le_bytes().to_vec();
        bytes.extend_from_slice(body);
        bytes
    };
    let mut key_sections = Vec::new();
    let mut hash_sections = Vec::new();
    for start in (0..count).step_by(rows) {
        let end = (start + rows).min(count);
        key_sections.push(
            Section::new(
                SectionKind::Keys,
                true,
                encode(&keys[8 + start * 8..8 + end * 8], end - start),
            )
            .expect("keys"),
        );
        let row = bands * 8;
        hash_sections.push(
            Section::new(
                SectionKind::BandHashes,
                true,
                encode(&hashes[8 + start * row..8 + end * row], end - start),
            )
            .expect("hashes"),
        );
    }
    let pairs = key_sections.len();
    let mut sections = key_sections;
    sections.extend(hash_sections);
    sections.extend(
        file.sections()
            .iter()
            .filter(|section| {
                !matches!(section.kind(), SectionKind::Keys | SectionKind::BandHashes)
            })
            .cloned(),
    );
    fs::write(
        output,
        IndexFile::new(file.metadata().clone(), sections)
            .expect("file")
            .encode()
            .expect("encode"),
    )
    .expect("write split");
    pairs
}

#[test]
fn split_key_metadata_builds_and_opens_in_every_reader() {
    use pari_core::MinHash32;
    use pari_store::PersistentIndex32;

    let fixture = Fixture::new();
    let source = fixture.path("split-source");
    let sketches: Vec<_> = (0..40_u64)
        .map(|item| {
            let mut sketch = MinHash32::new(64, 3).expect("sketch");
            for value in (item / 2) * 100..(item / 2) * 100 + 40 {
                sketch.update(&value.to_le_bytes());
            }
            sketch
        })
        .collect();
    let mut index = PersistentIndex32::create(&source, 0.6, 64, 3).expect("create");
    index
        .insert_many(
            sketches
                .iter()
                .zip(0_u64..)
                .map(|(sketch, key)| (key, sketch)),
        )
        .expect("insert");
    index.sync().expect("sync");
    let expected: Vec<_> = sketches
        .iter()
        .map(|sketch| index.query(sketch).expect("query"))
        .collect();
    drop(index);

    let split = fixture.path("split-snapshot");
    assert_eq!(split_metadata(&source, &split, 7), 6);
    let reopened = PersistentIndex32::open(&split).expect("persistent reader opens split metadata");
    assert_eq!(reopened.len(), 40);

    let built = fixture.path("split-built");
    build_external(
        &split,
        &built,
        BuildOptions {
            max_buffer_records: 13,
            reuse_source_buckets: false,
        },
    )
    .expect("build split");
    let reference = fixture.path("split-reference");
    build_from_snapshot(&split, &reference).expect("convert split metadata");
    assert_eq!(
        fs::read(&reference).expect("reference snapshot"),
        fs::read(&built).expect("external snapshot")
    );
    let layout =
        FileLayout::read_from(&mut fs::File::open(&built).expect("built")).expect("layout");
    let count = |kind| {
        layout
            .sections()
            .iter()
            .filter(|section| section.kind() == kind)
            .count()
    };
    assert_eq!(
        (count(SectionKind::Keys), count(SectionKind::BandHashes)),
        (6, 6)
    );

    let persistent = PersistentIndex32::open(&built).expect("persistent opens built");
    let mut lazy = LazyIndex32::open(&built).expect("lazy opens built");
    assert_eq!(lazy.stats().items, 40);
    for (sketch, candidates) in sketches.iter().zip(&expected) {
        assert_eq!(&reopened.query(sketch).expect("split query"), candidates);
        assert_eq!(&persistent.query(sketch).expect("built query"), candidates);
        assert_eq!(&lazy.query(sketch).expect("lazy query"), candidates);
    }
}

#[test]
fn reference_builder_rejects_duplicate_keys_across_metadata_chunks() {
    let fixture = Fixture::new();
    let source = fixture.path("duplicate-source");
    let split = fixture.path("duplicate-split");
    let copy = fixture.path("copy");
    fs::write(
        &source,
        snapshot(
            SignatureScheme::PariAffine64V1,
            &[5, 8, 5],
            false,
            false,
            None,
        ),
    )
    .expect("source");
    assert_eq!(split_metadata(&source, &split, 2), 2);
    assert!(build_from_snapshot(&split, &copy).is_err());
    assert!(!copy.exists());
}

#[test]
fn lazy_scored_queries_match_the_persistent_index() {
    use pari_core::MinHash32;
    use pari_index::ScoreFilter;
    use pari_store::{PersistentIndex32, PersistentIndexOptions};
    use pari_store_lazy::LazyStoreError;

    let fixture = Fixture::new();
    let source = fixture.path("scored-source");
    let sketches: Vec<_> = (0..30_u64)
        .map(|item| {
            let mut sketch = MinHash32::new(64, 3).expect("sketch");
            for value in (item / 3) * 100..(item / 3) * 100 + 40 + item % 3 {
                sketch.update(&value.to_le_bytes());
            }
            sketch
        })
        .collect();
    let mut index = PersistentIndex32::create_with_options(
        &source,
        0.6,
        64,
        3,
        PersistentIndexOptions::new().store_signatures(true),
    )
    .expect("create");
    index
        .insert_many(
            sketches
                .iter()
                .zip(0_u64..)
                .map(|(sketch, key)| (key, sketch)),
        )
        .expect("insert");
    index.sync().expect("sync");
    let expected: Vec<_> = sketches
        .iter()
        .map(|sketch| {
            index
                .query_scored(sketch, ScoreFilter::new())
                .expect("scored")
        })
        .collect();
    drop(index);

    let built = fixture.path("scored-built");
    build_external(&source, &built, BuildOptions::default()).expect("build");
    for path in [&source, &built] {
        let mut lazy = LazyIndex32::open(path).expect("lazy");
        assert!(lazy.stores_signatures());
        for (sketch, scored) in sketches.iter().zip(&expected) {
            assert_eq!(
                &lazy
                    .query_scored(sketch, ScoreFilter::new())
                    .expect("lazy scored"),
                scored
            );
        }
        let batch = lazy
            .query_scored_many(sketches.iter().take(2), ScoreFilter::new().top_k(1))
            .expect("batch");
        assert_eq!(batch[0], expected[0][..1].to_vec());
        assert!(matches!(
            lazy.query_scored(&sketches[0], ScoreFilter::new().top_k(0)),
            Err(LazyStoreError::InvalidScoreFilter { .. })
        ));
    }

    let plain = fixture.path("plain-source");
    let mut index = PersistentIndex32::create(&plain, 0.6, 64, 3).expect("create");
    index.insert(1, &sketches[0]).expect("insert");
    index.close().expect("close");
    let mut lazy = LazyIndex32::open(&plain).expect("lazy");
    assert!(!lazy.stores_signatures());
    assert!(matches!(
        lazy.query_scored(&sketches[0], ScoreFilter::new()),
        Err(LazyStoreError::SignaturesUnavailable)
    ));
}
