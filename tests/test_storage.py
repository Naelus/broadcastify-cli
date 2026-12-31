import json
import hashlib
from datetime import date, timedelta
from pathlib import Path

from broadcastify_cli.day_replica import export_day
from broadcastify_cli.storage import AnalysisStore


def make_transcript(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "model": "turbo",
                "duration": 600.0,
                "segments": [
                    {
                        "start": 10.0,
                        "end": 15.0,
                        "text": "Dispatch reports shots fired near Main and First.",
                        "speaker": "SPEAKER_00",
                    },
                    {
                        "start": 20.0,
                        "end": 24.0,
                        "text": "Units are responding to the area.",
                        "speaker": "SPEAKER_01",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def test_library_index_coverage_does_not_rescan_all_embeddings_for_each_day(tmp_path: Path) -> None:
    """Neither polling nor backing up a library should scan all vectors per day."""
    transcript, audio = tmp_path / "transcript.json", tmp_path / "audio.mp3"
    audio.write_bytes(b"retained audio")
    transcript.write_text(json.dumps({"segments": [
        {"start": index * 330, "end": index * 330 + 2, "text": f"Dispatch update {index}."}
        for index in range(8)
    ]}), encoding="utf-8")
    with AnalysisStore(tmp_path / "analysis.sqlite3") as store:
        for offset in range(120):
            day = date(2026, 1, 1) + timedelta(days=offset)
            saved = store.import_transcript("90001", day, transcript, audio)
            store.save_daily_summary(saved.day_id, "Update", [], "offline", "v1", saved.transcript_sha256)
        store.save_embeddings("passage", [
            (row["id"], hashlib.sha256(f"passage: {row['text']}".encode()).hexdigest(), 1, b"\0" * 4)
            for row in store.passages_missing_embeddings("coverage-model")
        ], "coverage-model")
        # Bound actual SQLite work, not machine speed or a particular query plan.
        # The old join revisited the whole vector index for every retained day.
        ticks = 0
        def budget() -> bool:
            nonlocal ticks
            ticks += 1
            return ticks > 200
        store.connection.set_progress_handler(budget, 1000)
        try:
            days = store.list_days(embedding_model="coverage-model")
            for row in days:
                result = export_day(store, row["feed_id"], date.fromisoformat(row["archive_date"]))
                assert result and [v[0] for v in result["vectors"]] == list(range(8))
        finally:
            store.connection.set_progress_handler(None, 0)
        assert len(days) == 120
        assert all(day["indexed_passage_count"] == day["passage_count"] == 8 for day in days)


def test_import_is_idempotent_and_searchable(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.json"
    audio = tmp_path / "audio.mp3"
    make_transcript(transcript)
    audio.write_bytes(b"audio")

    with AnalysisStore(tmp_path / "analysis.sqlite3") as store:
        first = store.import_transcript("90001", date(2026, 7, 12), transcript, audio)
        passage_id = store.get_passages(
            "90001", date(2026, 7, 12), date(2026, 7, 12)
        )[0]["id"]
        second = store.import_transcript("90001", date(2026, 7, 12), transcript, audio)

        assert first.day_id == second.day_id
        assert store.stats()["feed_days"] == 1
        assert store.stats()["transcript_segments"] == 2
        assert store.stats()["passages"] == 1
        assert store.get_passages(
            "90001", date(2026, 7, 12), date(2026, 7, 12)
        )[0]["id"] == passage_id

        results = store.search_passages(
            "90001", date(2026, 7, 12), date(2026, 7, 12), '"shots fired" (Main)?'
        )
        assert len(results) == 1
        assert "Main and First" in results[0]["text"]

        passage = results[0]
        text_hash = hashlib.sha256(f"passage: {passage['text']}".encode()).hexdigest()
        store.save_embeddings("passage", [(passage_id, text_hash, 1, b"\0\0\0\0")], "test-vector")
        store.save_daily_summary(first.day_id, "A cited retained report.", [], "test-model", "test-prompt", first.transcript_sha256)
        payload = json.loads(transcript.read_text(encoding="utf-8"))
        payload["asr_backend"] = "Updated inference runtime; same recognized words"
        transcript.write_text(json.dumps(payload), encoding="utf-8")
        metadata_only = store.import_transcript("90001", date(2026, 7, 12), transcript, audio)
        assert metadata_only.transcript_sha256 != first.transcript_sha256
        assert store.get_daily_summary(first.day_id, "test-model", "test-prompt", metadata_only.transcript_sha256) is not None
        assert store.passages_missing_embeddings("test-vector") == []
        assert store.search_passages("90001", date(2026, 7, 12), date(2026, 7, 12), "shots")

        # A real wording correction must still invalidate derived model results.
        payload["segments"][0]["text"] = "Dispatch corrected the report: fireworks, no shots fired."
        transcript.write_text(json.dumps(payload), encoding="utf-8")
        corrected = store.import_transcript("90001", date(2026, 7, 12), transcript, audio)
        assert store.get_latest_daily_summary(corrected.day_id) is None
        assert store.passages_missing_embeddings("test-vector")
        assert "fireworks" in store.search_passages("90001", date(2026, 7, 12), date(2026, 7, 12), "fireworks")[0]["text"]


def test_idempotent_import_refreshes_paths_after_library_move(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 12)
    legacy = tmp_path / "windows-export"
    old_audio = legacy / "combined_90001_20260712.mp3"
    old_transcript = legacy / "combined_90001_20260712.json"
    old_manifest = legacy / "combined_90001_20260712.manifest.json"
    old_audio.parent.mkdir(parents=True)
    old_audio.write_bytes(b"retained audio")
    make_transcript(old_transcript)
    old_manifest.write_text("{}", encoding="utf-8")

    library = tmp_path / "nas-library"
    database = library / "broadcastify-analysis.sqlite3"
    with AnalysisStore(database) as store:
        first = store.import_transcript(
            "90001",
            archive_date,
            old_transcript,
            old_audio,
            old_manifest,
        )

        day_directory = library / "90001" / "20260712"
        new_audio = day_directory / "combined_90001_20260712.mp3"
        new_transcript = (
            day_directory / "transcripts" / "combined_90001_20260712.json"
        )
        new_manifest = day_directory / "combined_90001_20260712.manifest.json"
        new_audio.parent.mkdir(parents=True)
        new_transcript.parent.mkdir(parents=True)
        new_audio.write_bytes(old_audio.read_bytes())
        new_transcript.write_bytes(old_transcript.read_bytes())
        new_manifest.write_bytes(old_manifest.read_bytes())

        second = store.import_transcript(
            "90001",
            archive_date,
            new_transcript,
            new_audio,
            new_manifest,
        )
        raw = store.connection.execute(
            """
            SELECT audio_path, transcript_path, manifest_path
            FROM feed_days WHERE id=?
            """,
            (first.day_id,),
        ).fetchone()

        assert second.day_id == first.day_id
        assert raw["audio_path"] == str(new_audio.resolve())
        assert raw["transcript_path"] == str(new_transcript.resolve())
        assert raw["manifest_path"] == str(new_manifest.resolve())
        assert store.stats()["transcript_segments"] == 2


def test_store_rebases_stale_paths_to_conventional_library_layout(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 12)
    legacy = tmp_path / "old-host"
    old_audio = legacy / "day.mp3"
    old_transcript = legacy / "day.json"
    old_audio.parent.mkdir()
    old_audio.write_bytes(b"retained audio")
    make_transcript(old_transcript)

    library = tmp_path / "portable-library"
    database = library / "broadcastify-analysis.sqlite3"
    with AnalysisStore(database) as store:
        imported = store.import_transcript(
            "90001",
            archive_date,
            old_transcript,
            old_audio,
        )
        incident_id = store.replace_incidents(
            imported.day_id,
            [
                {
                    "fingerprint": "portable-path",
                    "event_type": "shots_fired",
                    "title": "Reported shots fired",
                    "summary": "A shots-fired report was retained.",
                    "location": "Main and First",
                    "start_seconds": 10.0,
                    "end_seconds": 15.0,
                    "priority": 4,
                    "confidence": 0.9,
                    "evidence": [],
                    "attributes": {},
                }
            ],
            model="test-model",
            prompt_version="test-prompt",
        )[0]

        day_directory = library / "90001" / "20260712"
        new_audio = day_directory / "combined_90001_20260712.mp3"
        new_transcript = (
            day_directory / "transcripts" / "combined_90001_20260712.json"
        )
        new_audio.parent.mkdir(parents=True)
        new_transcript.parent.mkdir(parents=True)
        old_audio.replace(new_audio)
        old_transcript.replace(new_transcript)

        day = store.get_day("90001", archive_date)
        incident = store.get_incident(incident_id)

        assert day is not None
        assert incident is not None
        assert day["audio_path"] == str(new_audio.resolve())
        assert day["transcript_path"] == str(new_transcript.resolve())
        assert incident["audio_path"] == str(new_audio.resolve())


def test_analysis_window_checkpoint_reuses_exact_window_across_transcript_revisions(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "transcript.json"
    make_transcript(transcript)

    with AnalysisStore(tmp_path / "analysis.sqlite3") as store:
        imported = store.import_transcript(
            "90001",
            date(2026, 7, 12),
            transcript,
        )
        old_incidents = [{"title": "old exact window"}]
        store.save_analysis_window_checkpoint(
            imported.day_id,
            "local-model",
            "prompt-v1",
            "old-transcript",
            0,
            "same-window",
            old_incidents,
        )

        transcript.write_text(
            transcript.read_text(encoding="utf-8").replace(
                '"duration": 600.0',
                '"duration": 900.0',
            ),
            encoding="utf-8",
        )
        reimported = store.import_transcript(
            "90001",
            date(2026, 7, 12),
            transcript,
        )

        assert reimported.day_id == imported.day_id
        assert store.stats()["analysis_window_checkpoints"] == 1
        assert store.get_analysis_window_checkpoint(
            imported.day_id,
            "local-model",
            "prompt-v1",
            "new-transcript",
            0,
            "same-window",
        ) == old_incidents
        assert (
            store.get_analysis_window_checkpoint(
                imported.day_id,
                "local-model",
                "prompt-v1",
                "new-transcript",
                0,
                "changed-window",
            )
            is None
        )

        new_incidents = [{"title": "new exact window"}]
        store.save_analysis_window_checkpoint(
            imported.day_id,
            "local-model",
            "prompt-v1",
            "new-transcript",
            0,
            "same-window",
            new_incidents,
        )
        assert store.get_analysis_window_checkpoint(
            imported.day_id,
            "local-model",
            "prompt-v1",
            "new-transcript",
            0,
            "same-window",
        ) == new_incidents

        store.prune_analysis_window_checkpoints(
            imported.day_id,
            "local-model",
            "prompt-v1",
            "new-transcript",
        )
        assert store.stats()["analysis_window_checkpoints"] == 1


def test_area_profiles_are_persisted_and_updated(tmp_path: Path) -> None:
    with AnalysisStore(tmp_path / "analysis.sqlite3") as store:
        first = store.save_area_profile(
            "Dallas desk",
            ["75201", "75202"],
            [{"feed_id": "90001", "name": "Dallas Police"}],
        )
        updated = store.save_area_profile(
            "Dallas desk",
            ["75201"],
            [
                {"feed_id": "90001", "name": "Dallas Police"},
                {"feed_id": "5318", "name": "Dallas Central"},
            ],
        )

        assert first["feed_ids"] == ["90001"]
        assert updated["feed_ids"] == ["90001", "5318"]
        assert store.list_area_profiles()[0]["zip_codes"] == ["75201"]
        assert store.list_area_profiles()[0]["coverage"]["mode"] == "zip-list"
        assert store.stats()["area_profiles"] == 1


def test_embedding_batch_cannot_attach_old_text_to_reused_passage_id(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.json"
    make_transcript(transcript)
    archive_date = date(2026, 7, 12)
    with AnalysisStore(tmp_path / "analysis.sqlite3") as store:
        store.import_transcript("90001", archive_date, transcript)
        old = store.get_passages("90001", archive_date, archive_date)[0]
        old_hash = hashlib.sha256(f"passage: {old['text']}".encode()).hexdigest()
        transcript.write_text(transcript.read_text(encoding="utf-8").replace(
            "Dispatch reports shots fired near Main and First.", "New unrelated dispatch text."), encoding="utf-8")
        store.import_transcript("90001", archive_date, transcript)
        current = store.get_passages("90001", archive_date, archive_date)[0]
        assert current["id"] == old["id"]
        store.save_embeddings("passage", [(old["id"], old_hash, 1, b"old-vector")], "offline")
        assert store.passage_embeddings("90001", archive_date, archive_date, "offline") == []
        assert len(store.passages_missing_embeddings("offline")) == 1
        new_hash = hashlib.sha256(f"passage: {current['text']}".encode()).hexdigest()
        store.save_embeddings("passage", [(current["id"], new_hash, 1, b"new-vector")], "offline")
        assert len(store.passage_embeddings("90001", archive_date, archive_date, "offline")) == 1
        assert store.passages_missing_embeddings("offline") == []
        payload = json.loads(transcript.read_bytes())
        payload["segments"].append({"start": 8000, "end": 8002, "text": "Later dispatch."})
        transcript.write_text(json.dumps(payload), encoding="utf-8")
        store.import_transcript("90001", archive_date, transcript)
        missing = store.passages_missing_embeddings("offline")
        assert len(missing) == 1 and "Later dispatch." in missing[0]["text"]
        assert len(store.passage_embeddings("90001", archive_date, archive_date, "offline")) == 1
