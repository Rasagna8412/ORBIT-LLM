"""Tests for Phase 8 multilingual dataset preparation, validation, dedup, splitting, and memmap storage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from orbit.data import (
    DatasetManifest,
    DatasetSourceRecord,
    DatasetValidator,
    DocumentSplitter,
    MemmapShardWriter,
    MemmapTokenDataset,
    MemoryLimitExceededError,
    StreamingDataIngestor,
    StreamingDeduplicator,
    StreamingTextCleaner,
    analyze_language,
)
from orbit.data.pipeline import run_dataset_pipeline


def _build_fixture_manifest(tmp_path: Path) -> Path:
    raw_root = tmp_path / "data" / "raw"
    (raw_root / "en").mkdir(parents=True)
    (raw_root / "te").mkdir(parents=True)
    (raw_root / "hi").mkdir(parents=True)
    (raw_root / "ta").mkdir(parents=True)
    (raw_root / "mixed").mkdir(parents=True)

    # English TXT with exact duplicate and blank-line paragraphs
    en_docs = [
        "ORBIT-LLM builds a clean baseline decoder-only transformer architecture from scratch.",
        "ORBIT-LLM builds a clean baseline decoder-only transformer architecture from scratch.",  # exact dup
        "ORBIT-LLM builds a clean baseline decoder-only transformer architecture from scratch!",  # near dup
        "Reproducible experiments require deterministic seeds and careful data validation.",
        "PyTorch tensors and gradient clipping help stabilize neural network optimization.",
        "Short",  # should be dropped by min_chars=16
        "Language models learn statistical next-token distributions across diverse corpora.",
    ]
    (raw_root / "en" / "en_sample.txt").write_text("\n\n".join(en_docs), encoding="utf-8")

    # Telugu JSONL with malformed line, empty text, and valid UTF-8 docs
    te_lines = [
        json.dumps({"id": "te1", "text": "తెలుగు ఒక మధురమైన ద్రావిడ భాష. పరిశోధన చాలా ముఖ్యం."}, ensure_ascii=False),
        json.dumps({"id": "te2", "text": "ఆర్బిట్ ఎల్‌ఎల్‌ఎం తెలుగు డేటాసెట్ నాణ్యతను పరీక్షిస్తోంది."}, ensure_ascii=False),
        json.dumps({"id": "te3", "text": "విజ్ఞానం మరియు సాంకేతికత సమాజ అభివృద్ధికి తోడ్పడతాయి."}, ensure_ascii=False),
        json.dumps({"id": "te_empty", "text": "   "}),
        "{corrupted json line",
    ]
    (raw_root / "te" / "te_sample.jsonl").write_text("\n".join(te_lines) + "\n", encoding="utf-8")

    # Hindi TXT with UTF-8 BOM + binary corrupted line test handled in separate file
    hi_docs = [
        "हिन्दी भारत की प्रमुख भाषाओं में से एक है और इसका साहित्य समृद्ध है।",
        "ऑर्बिट एलएलएम स्वतंत्र रूप से निर्मित भाषा मॉडल अनुसंधान परियोजना है।",
        "गणित, विज्ञान और कंप्यूटर प्रोग्रामिंग में स्पष्ट डेटा पाइपलाइन आवश्यक है।",
    ]
    (raw_root / "hi" / "hi_sample.txt").write_text("\n\n".join(hi_docs), encoding="utf-8-sig")

    # Tamil CSV
    ta_csv = (
        "id,text\n"
        'ta1,"தமிழ் ஒரு தொன்மையான செம்மொழி ஆகும். இது மிகுந்த இலக்கிய வளம் கொண்டது."\n'
        'ta2,"ஆர்பிட் எல்‌எல்‌எம் தமிழ் உரைத் தரவுத்தொகுப்பை துல்லியமாகச் செயலாக்குகிறது."\n'
        'ta3,"அறிவியல் மற்றும் கணித ஆய்வுகளுக்குத் தரமான தரவு மிகவும் அவசியம்."\n'
    )
    (raw_root / "ta" / "ta_sample.csv").write_text(ta_csv, encoding="utf-8")

    # Mixed-language TXT
    mixed_docs = [
        "Mixed sample: ORBIT-LLM processes English, తెలుగు, हिन्दी, and தமிழ் together cleanly.",
        "Code and Telugu: def loss(x): return x; మరియు हिन्दी + தமிழ் 2026.",
    ]
    (raw_root / "mixed" / "mixed_sample.txt").write_text("\n\n".join(mixed_docs), encoding="utf-8")

    manifest = DatasetManifest(
        description="Unit test multilingual fixture manifest",
        sources=[
            DatasetSourceRecord(
                dataset_id="test_en",
                name="Test English",
                language="en",
                source_url_or_origin="unit-test://en",
                license="MIT",
                format="txt",
                relative_path="en/en_sample.txt",
            ),
            DatasetSourceRecord(
                dataset_id="test_te",
                name="Test Telugu",
                language="te",
                source_url_or_origin="unit-test://te",
                license="CC-BY-4.0",
                format="jsonl",
                relative_path="te/te_sample.jsonl",
            ),
            DatasetSourceRecord(
                dataset_id="test_hi",
                name="Test Hindi",
                language="hi",
                source_url_or_origin="unit-test://hi",
                license="CC0-1.0",
                format="txt",
                relative_path="hi/hi_sample.txt",
            ),
            DatasetSourceRecord(
                dataset_id="test_ta",
                name="Test Tamil",
                language="ta",
                source_url_or_origin="unit-test://ta",
                license="Apache-2.0",
                format="csv",
                relative_path="ta/ta_sample.csv",
            ),
            DatasetSourceRecord(
                dataset_id="test_mixed",
                name="Test Mixed",
                language="mixed",
                source_url_or_origin="unit-test://mixed",
                license="MIT",
                format="txt",
                relative_path="mixed/mixed_sample.txt",
            ),
        ],
    )
    manifest_path = tmp_path / "data" / "manifests" / "test_manifest.json"
    manifest.save(manifest_path)
    return manifest_path


def test_manifest_requires_source_and_license() -> None:
    with pytest.raises(ValueError):
        DatasetSourceRecord(
            dataset_id="bad_src",
            name="Bad",
            language="en",
            source_url_or_origin="",
            license="MIT",
            format="txt",
            relative_path="en/a.txt",
        )
    with pytest.raises(ValueError):
        DatasetSourceRecord(
            dataset_id="bad_lic",
            name="Bad",
            language="en",
            source_url_or_origin="https://example.org",
            license="",
            format="txt",
            relative_path="en/a.txt",
        )


def test_language_detection_en_te_hi_ta_mixed() -> None:
    assert analyze_language("Hello ORBIT transformer language model.").language == "en"
    assert analyze_language("తెలుగు భాష చాలా మధురమైనది.").language == "te"
    assert analyze_language("हिन्दी एक सुंदर भाषा है।").language == "hi"
    assert analyze_language("தமிழ் ஒரு செம்மொழி ஆகும்.").language == "ta"
    assert analyze_language("English text మరియు తెలుగు పాఠ్యం కలిసి.").language == "mixed"


def test_encoding_corruption_detection(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.txt"
    # Valid UTF-8 doc, then invalid UTF-8 bytes, then valid doc
    bad_file.write_bytes(
        b"Valid English document line one.\n\n"
        b"Bad bytes \xff\xfe\xfd inside document.\n\n"
        b"Second valid English document line.\n"
    )
    src = DatasetSourceRecord(
        dataset_id="corrupt_test",
        name="Corrupt Test",
        language="en",
        source_url_or_origin="unit-test://corrupt",
        license="MIT",
        format="txt",
        relative_path="corrupt.txt",
    )
    ingestor = StreamingDataIngestor(encoding_fallback=False)
    from orbit.data.ingestion import IngestionStats

    stats = IngestionStats()
    docs = list(ingestor.stream_file(bad_file, src, stats=stats))
    assert len(docs) == 2
    assert stats.corrupted_documents == 1
    assert len(stats.encoding_issues) == 1


def test_end_to_end_pipeline_dedup_split_validation_and_reproducibility(tmp_path: Path) -> None:
    manifest_path = _build_fixture_manifest(tmp_path)
    data_root = tmp_path / "data"

    cfg = {
        "ingestion": {"txt_split_mode": "blankline", "encoding_fallback": False},
        "cleaning": {"min_chars": 16, "max_replacement_ratio": 0.02},
        "deduplication": {
            "exact_normalize": True,
            "use_disk_index": True,
            "enable_near_dedup": True,
            "near_dedup_max_hamming": 3,
        },
        "splitting": {"seed": 42, "val_ratio": 0.30},
    }

    summary = run_dataset_pipeline(
        manifest_path=manifest_path,
        raw_root=data_root / "raw",
        cleaned_root=data_root / "cleaned",
        dedup_root=data_root / "deduplicated",
        train_dir=data_root / "training",
        val_dir=data_root / "validation",
        manifests_dir=data_root / "manifests",
        config=cfg,
    )

    assert summary.sources_processed == 5
    assert summary.ingestion["corrupted_documents"] == 1  # corrupted JSONL line caught
    assert summary.cleaning["dropped_empty_or_short"] >= 1  # "Short" dropped
    assert summary.deduplication["exact_duplicates_removed"] == 1
    assert summary.deduplication["near_duplicates_removed"] == 1
    assert summary.split["leakage_overlap_count"] == 0
    assert summary.split["train_documents"] > summary.split["val_documents"] >= 1

    # Verify zero document overlap across train & val JSONL files
    train_hashes = set()
    for tf in summary.split["train_files"]:
        for line in Path(tf).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            train_hashes.add(rec["doc_hash"])
            assert rec["license"]
            assert rec["source_origin"]

    val_hashes = set()
    for vf in summary.split["val_files"]:
        for line in Path(vf).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            val_hashes.add(rec["doc_hash"])

    assert train_hashes.isdisjoint(val_hashes)
    assert set(summary.train_quality["language_distribution"].keys()) >= {"en", "te", "hi", "ta"}

    # Reproducibility check with identical seed -> identical validation hashes
    summary2 = run_dataset_pipeline(
        manifest_path=manifest_path,
        raw_root=data_root / "raw",
        cleaned_root=tmp_path / "run2" / "cleaned",
        dedup_root=tmp_path / "run2" / "dedup",
        train_dir=tmp_path / "run2" / "train",
        val_dir=tmp_path / "run2" / "val",
        manifests_dir=tmp_path / "run2" / "manifests",
        config=cfg,
    )
    val_hashes_2 = set()
    for vf in summary2.split["val_files"]:
        for line in Path(vf).read_text(encoding="utf-8").splitlines():
            val_hashes_2.add(json.loads(line)["doc_hash"])
    assert val_hashes == val_hashes_2


def test_configurable_language_proportions_in_splitter(tmp_path: Path) -> None:
    dedup_file = tmp_path / "dedup.jsonl"
    records = []
    # 10 English docs, 4 Telugu docs, 4 Hindi docs, 4 Tamil docs
    for i in range(10):
        records.append({"doc_hash": f"en_{i}", "text": f"English {i}", "detected_language": "en", "source_id": "s_en"})
    for i in range(4):
        records.append({"doc_hash": f"te_{i}", "text": f"తెలుగు {i}", "detected_language": "te", "source_id": "s_te"})
    for i in range(4):
        records.append({"doc_hash": f"hi_{i}", "text": f"हिन्दी {i}", "detected_language": "hi", "source_id": "s_hi"})
    for i in range(4):
        records.append({"doc_hash": f"ta_{i}", "text": f"தமிழ் {i}", "detected_language": "ta", "source_id": "s_ta"})

    dedup_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    splitter = DocumentSplitter(
        seed=99,
        val_ratio=0.25,
        language_proportions={"en": 0.25, "te": 0.25, "hi": 0.25, "ta": 0.25},
    )
    rep = splitter.split_jsonl_files(
        [dedup_file],
        train_dir=tmp_path / "tr",
        val_dir=tmp_path / "va",
    )
    assert rep.leakage_overlap_count == 0
    # Equal proportions downsampled English from 10 to 4 so each language has 4 docs (3 train, 1 val)
    for lang in ("en", "te", "hi", "ta"):
        assert rep.per_language_counts[lang] == {"train": 3, "val": 1, "total": 4}


def test_memmap_shard_writer_and_dataset(tmp_path: Path) -> None:
    bin_path = tmp_path / "train_tokens.bin"
    with MemmapShardWriter(bin_path, vocab_size=8000, metadata={"split": "train"}) as writer:
        writer.append_tokens(list(range(100, 160)))
        writer.append_tokens(list(range(200, 260)))

    ds = MemmapTokenDataset(bin_path, context_length=16, stride=16)
    assert ds.total_tokens == 120
    assert len(ds) > 1
    x0, y0 = ds[0]
    assert x0.shape == (16,)
    assert y0.shape == (16,)
    assert torch.equal(x0[1:], y0[:-1])
    ds.close()
    bin_path.unlink()  # Verifies OS memmap handle is cleanly released on Windows


def test_dataset_validator_on_readonly_tokenizer_corpus() -> None:
    root = Path(__file__).resolve().parents[1]
    report = DatasetValidator().validate_path(root / "data" / "tokenizer_corpus")
    assert report.files_scanned == 2
    assert report.total_documents >= 2
    assert set(report.language_distribution.keys()) & {"en", "te", "hi", "ta", "mixed"}
    assert report.size_bytes > 0


def test_memory_guard_aborts_safely_on_excessive_rss(tmp_path: Path) -> None:
    manifest_path = _build_fixture_manifest(tmp_path)
    data_root = tmp_path / "data"
    with pytest.raises(MemoryLimitExceededError):
        run_dataset_pipeline(
            manifest_path=manifest_path,
            raw_root=data_root / "raw",
            cleaned_root=data_root / "cleaned",
            dedup_root=data_root / "deduplicated",
            train_dir=data_root / "training",
            val_dir=data_root / "validation",
            manifests_dir=data_root / "manifests",
            config={
                "memory_safety": {"max_rss_mb": 1.0, "check_every_docs": 1},
            },
        )


def test_phase10_provenance_preserved_and_conservative_near_dedup(tmp_path: Path) -> None:
    raw_root = tmp_path / "data" / "raw"
    (raw_root / "en").mkdir(parents=True)
    (raw_root / "hi").mkdir(parents=True)

    en_src1 = raw_root / "en" / "src1.jsonl"
    en_src2 = raw_root / "en" / "src2.jsonl"
    hi_src = raw_root / "hi" / "src_hi.jsonl"

    shared_article = (
        "All Elite Wrestling hosted a major championship match on Wednesday night with multiple contenders "
        "competing across three rounds. Fans praised the technical wrestling clinic and championship finish "
        "in front of a packed arena crowd. Analysts noted that several veterans delivered memorable promos "
        "ahead of the pay-per-view broadcast, while international television ratings rose sharply during "
        "the main event segment across North America and Europe throughout the thrilling spring tour."
    )
    # Near duplicate differing only by a short trailing promotional line (Jaccard >= 0.90 / high overlap)
    en_src1.write_text(
        json.dumps(
            {
                "doc_id": "orig-uuid-001",
                "text": shared_article,
                "dataset_name": "wikimedia/wikipedia",
                "original_source": "https://huggingface.co/datasets/wikimedia/wikipedia/blob/rev1/shard0.parquet",
                "dataset_revision": "rev1",
                "language": "en",
                "license": "cc-by-sa-3.0 OR gfdl",
                "source_metadata": {"url": "https://en.wikipedia.org/wiki/Wrestling", "title": "Wrestling"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    en_src2.write_text(
        "\n".join(
            [
                # Cross-source exact duplicate of en_src1 (spacing/case tweak)
                json.dumps(
                    {
                        "doc_id": "dup-uuid-999",
                        "text": shared_article.upper() + "   ",
                        "dataset_name": "ai4bharat/sangraha",
                        "original_source": "https://huggingface.co/datasets/ai4bharat/sangraha/blob/rev2/verified/eng/data-0.parquet",
                        "dataset_revision": "rev2",
                        "language": "en",
                        "license": "cc-by-4.0",
                        "source_metadata": {"type": "web"},
                    },
                    ensure_ascii=False,
                ),
                # Whitespace-separated variant of same article -> near-dup verified by word_simhash + jaccard >= 0.97
                json.dumps(
                    {
                        "doc_id": "ellipsis-var-002",
                        "text": shared_article.replace("championship finish", "championship finish... "),
                        "dataset_name": "ai4bharat/sangraha",
                        "original_source": "https://huggingface.co/datasets/ai4bharat/sangraha/blob/rev2/verified/eng/data-0.parquet",
                        "dataset_revision": "rev2",
                        "language": "en",
                        "license": "cc-by-4.0",
                        "source_metadata": {"type": "web"},
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Distinct village templates sharing boilerplate phrases -> MUST NOT be removed under jaccard>=0.97
    te_or_hi_common = "ग्राम क्रमांक तहसील जनपद अंतर्गत जनगणना विवरण एवं विद्यालय सुविधाएं उपलब्ध हैं। "
    hi_src.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc_id": "hi-5030",
                        "text": "रामपुर " + te_or_hi_common + "यहाँ कुल जनसंख्या 3260 तथा साक्षरता दर 74 प्रतिशत है।",
                        "dataset_name": "wikimedia/wikipedia",
                        "original_source": "https://huggingface.co/datasets/wikimedia/wikipedia/blob/rev1/hi.parquet",
                        "dataset_revision": "rev1",
                        "language": "hi",
                        "license": "cc-by-sa-3.0 OR gfdl",
                        "source_metadata": {"title": "रामपुर"},
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "doc_id": "hi-5031",
                        "text": "कृष्णनगर " + te_or_hi_common + "यहाँ कुल जनसंख्या 5490 तथा मुख्य फसल गेहूं और गन्ना है।",
                        "dataset_name": "wikimedia/wikipedia",
                        "original_source": "https://huggingface.co/datasets/wikimedia/wikipedia/blob/rev1/hi.parquet",
                        "dataset_revision": "rev1",
                        "language": "hi",
                        "license": "cc-by-sa-3.0 OR gfdl",
                        "source_metadata": {"title": "कृष्णनगर"},
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = DatasetManifest(
        description="Phase 11 provenance and conservative dedup test",
        sources=[
            DatasetSourceRecord(
                "s1", "wikimedia/wikipedia", "en", "https://huggingface.co/datasets/wikimedia/wikipedia@rev1",
                "cc-by-sa-3.0 OR gfdl", "jsonl", "en/src1.jsonl",
            ),
            DatasetSourceRecord(
                "s2", "ai4bharat/sangraha", "en", "https://huggingface.co/datasets/ai4bharat/sangraha@rev2",
                "cc-by-4.0", "jsonl", "en/src2.jsonl",
            ),
            DatasetSourceRecord(
                "s3", "wikimedia/wikipedia", "hi", "https://huggingface.co/datasets/wikimedia/wikipedia@rev1",
                "cc-by-sa-3.0 OR gfdl", "jsonl", "hi/src_hi.jsonl",
            ),
        ],
    )
    manifest_path = tmp_path / "data" / "manifests" / "m.json"
    manifest.save(manifest_path)

    data_root = tmp_path / "data"
    summary = run_dataset_pipeline(
        manifest_path=manifest_path,
        raw_root=raw_root,
        cleaned_root=data_root / "cleaned",
        dedup_root=data_root / "deduplicated",
        train_dir=data_root / "training",
        val_dir=data_root / "validation",
        manifests_dir=data_root / "manifests",
        config={
            "cleaning": {"min_chars": 50, "max_chars": 500000, "max_replacement_ratio": 0.0},
            "deduplication": {
                "exact_normalize": True,
                "use_disk_index": True,
                "enable_near_dedup": True,
                "near_dedup_method": "dual_simhash",
                "near_dedup_max_hamming": 3,
                "near_dedup_min_jaccard": 0.96,
                "near_dedup_min_len_ratio": 0.90,
                "near_dedup_min_chars": 100,
            },
            "splitting": {"seed": 42, "val_ratio": 0.34},
        },
    )

    assert summary.deduplication["exact_duplicates_removed"] == 1
    assert summary.deduplication["near_duplicates_removed"] == 1
    assert summary.deduplication["unique_kept"] == 3  # orig en + both distinct Hindi villages preserved

    audit = json.loads((data_root / "manifests" / "deduplication_audit.json").read_text(encoding="utf-8"))
    assert audit["exact_duplicate_count"] == 1
    assert audit["exact_duplicate_relationships"][0]["retained"]["doc_id"] == "orig-uuid-001"
    assert audit["exact_duplicate_relationships"][0]["dropped"]["doc_id"] == "dup-uuid-999"
    assert audit["near_duplicate_removed_count"] == 1
    assert audit["near_duplicate_groups"][0]["removed_members"][0]["dropped"]["doc_id"] == "ellipsis-var-002"

    # Verify original case, doc_id, dataset_name, revision, original_source shard URL, license, and source_metadata
    all_out = []
    for p in summary.split["train_files"] + summary.split["val_files"]:
        all_out.extend(json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip())

    en_recs = [r for r in all_out if r["source_id"] == "s1"]
    assert len(en_recs) == 1
    assert en_recs[0]["doc_id"] == "orig-uuid-001"
    assert en_recs[0]["text"] == shared_article  # Original casing preserved!
    assert en_recs[0]["dataset_name"] == "wikimedia/wikipedia"
    assert en_recs[0]["dataset_revision"] == "rev1"
    assert en_recs[0]["source_origin"].endswith("shard0.parquet")
    assert en_recs[0]["license"] == "cc-by-sa-3.0 OR gfdl"
    assert en_recs[0]["source_metadata"] == {"url": "https://en.wikipedia.org/wiki/Wrestling", "title": "Wrestling"}

