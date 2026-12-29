import numpy as np

from diarrhizer import voice_profiles
from diarrhizer.adapters.ffmpeg import FFmpegAdapter
from diarrhizer.adapters.speaker_embedding import SpeakerEmbedding, _clean_sample
from diarrhizer.projects import change_participant, ensure_scope, participants
from diarrhizer.transcript import load_transcript, save_revision
from diarrhizer.utils import write_json_atomic


def _job(job, diarized, *, turns=None, settings=None):
    write_json_atomic(job / "diar/diarization.json", {"segments": diarized})
    write_json_atomic(job / "merged/segments.json", {"segments": turns or [
        {"speaker_id": "Speaker_00", "start": 0, "end": 20, "text": "Речь"},
    ]})
    write_json_atomic(job / "meta/run.json", {"pipeline_config": settings or {}})
    return job


def _record_embeddings(monkeypatch):
    calls = []

    class Encoder:
        def encode(self, path, start, duration, *, min_speech):
            assert min_speech == 3
            calls.append((path.name, start, duration))
            return [3.0, 4.0]

    monkeypatch.setattr(voice_profiles, "SpeakerEmbedding", Encoder)
    return calls


def test_mixed_voice_embedding_uses_solo_diarization_turns(tmp_path, monkeypatch):
    job = _job(tmp_path / "mixed", [
        {"speaker": "SPEAKER_00", "start": 0, "end": 20},
        {"speaker": "SPEAKER_01", "start": 8, "end": 12},
        {"speaker": "SPEAKER_01", "start": 21, "end": 22},
    ])
    media = job / "audio/normalized.wav"
    media.parent.mkdir()
    media.touch()
    calls = _record_embeddings(monkeypatch)

    assert voice_profiles.collect_voice_embeddings(job, ["Speaker_00", "Speaker_01"]) == {
        "Speaker_00": [0.6, 0.8],
    }
    assert calls == [(media.name, 0, 8), (media.name, 12, 8)]


def test_split_voice_embeddings_use_each_separate_source(tmp_path, monkeypatch):
    job = _job(tmp_path / "split", [], settings={
        "channel_mode": "me-others", "my_channel": "right", "one_on_one": True, "save_mix": False,
    }, turns=[
        {"speaker_id": "Speaker_00", "channel": "right", "start": 0, "end": 5},
        {"speaker_id": "Speaker_01", "channel": "left", "start": 1, "end": 7},
    ])
    left = job / "audio/normalized_left.wav"
    right = job / "audio/normalized_right.wav"
    left.parent.mkdir()
    left.touch()
    right.touch()
    calls = _record_embeddings(monkeypatch)

    assert set(voice_profiles.collect_voice_embeddings(job, ["Speaker_00", "Speaker_01"])) == {
        "Speaker_00", "Speaker_01",
    }
    assert calls == [(right.name, 0, 5), (left.name, 1, 6)]


def test_split_profile_uses_sparse_diar_labels_and_excludes_pauses_and_overlap(tmp_path, monkeypatch):
    job = _job(tmp_path / "tracks", [
        {"speaker": "SPEAKER_07", "start": 1, "end": 6},
        {"speaker": "Speaker_03", "start": 5, "end": 12},
        {"speaker": "Speaker_07", "start": 23, "end": 28},
    ], settings={"channel_mode": "me-others", "channel_source": "tracks", "my_channel": "right"},
        turns=[{"speaker_id": "Speaker_02", "channel": "left", "start": 0, "end": 30}])
    media = job / "audio/normalized_left.wav"
    media.parent.mkdir()
    media.touch()
    calls = _record_embeddings(monkeypatch)
    voice_profiles.collect_voice_embeddings(job, ["Speaker_02"])
    assert calls == [(media.name, 23, 5), (media.name, 1, 4)]


def test_manual_relabeling_cannot_reintroduce_gaps_or_overlap(tmp_path, monkeypatch):
    job = _job(tmp_path / "manual", [
        {"speaker": "Speaker_00", "start": 0, "end": 6},
        {"speaker": "Speaker_01", "start": 5, "end": 8},
        {"speaker": "Speaker_00", "start": 12, "end": 19},
    ])
    media = job / "audio/normalized.wav"
    media.parent.mkdir()
    media.touch()
    save_revision(job, load_transcript(job), [{"speaker_id": "Speaker_02", "start": 2, "end": 17}])
    calls = _record_embeddings(monkeypatch)
    assert set(voice_profiles.collect_voice_embeddings(job, ["Speaker_00", "Speaker_02"])) == {"Speaker_02"}
    assert calls == [(media.name, 12, 5), (media.name, 2, 3)]


def test_enrollment_replaces_unusable_candidates_without_exceeding_five_samples(tmp_path, monkeypatch):
    job = _job(tmp_path / "retry", [{"speaker": "Speaker_00", "start": 0, "end": 72}])
    media = job / "audio/normalized.wav"
    media.parent.mkdir()
    media.touch()
    calls = []

    class Encoder:
        def encode(self, path, start, duration, *, min_speech):
            calls.append(start)
            return None if start < 16 else [1, 0]

    monkeypatch.setattr(voice_profiles, "SpeakerEmbedding", Encoder)
    assert voice_profiles.collect_voice_embeddings(job, ["Speaker_00"]) == {"Speaker_00": [1, 0]}
    assert calls == [0, 8, 16, 24, 32, 40, 48]


def test_clean_sample_keeps_syllable_gaps_but_never_joins_across_a_pause():
    rate = 16000
    quiet = np.zeros(rate)
    speech = np.full(rate, 0.02)
    phrase = np.r_[speech, quiet[:1600], speech, speech]
    samples = np.r_[quiet, speech, quiet[:4800], phrase, quiet]
    np.testing.assert_array_equal(_clean_sample(samples, rate, 3), phrase)
    assert not _clean_sample(np.r_[speech, speech, quiet, speech, speech], rate, 3).size
    assert not _clean_sample(np.full(4 * rate, 0.00015), rate, 3).size
    assert not _clean_sample(np.tile(np.r_[speech[:320], quiet[:2880]], 20), rate, 3).size


def test_center_encoding_uses_actual_pcm_and_rejects_silence_or_truncation(monkeypatch, tmp_path):
    # This test supplies decoded PCM directly, including on hosts with no FFmpeg executable.
    monkeypatch.setattr(FFmpegAdapter, "_verify_ffmpeg", lambda self, path: None)
    encoder = SpeakerEmbedding()
    samples = np.linspace(0, .1, 20000, dtype="<f4")
    monkeypatch.setattr(encoder._ffmpeg, "decode_excerpt", lambda *_: samples.tobytes())
    encoder._inference = lambda batch: batch["waveform"]
    audio = tmp_path / "audio.wav"
    np.testing.assert_array_equal(encoder.encode(audio, 0, 1.25, center=True), samples[2000:18000])
    samples[2000:18000] = 0
    assert encoder.encode(audio, 0, 1.25, center=True) is None
    samples = np.ones(19990, dtype="<f4")
    assert encoder.encode(audio, 0, 1.25, center=True) is None


def test_voice_references_are_scoped_and_resaving_a_source_replaces_its_sample(tmp_path):
    team = ensure_scope(tmp_path, "Project", "Team")
    other = ensure_scope(tmp_path, "Project", "Other")
    first, second = team / "first", team / "second"
    for job, fingerprint in ((first, "first"), (second, "second")):
        write_json_atomic(job / "meta/run.json", {"source_fingerprint": {"sha256": fingerprint}})
    change_participant(team, "Борис")

    voice_profiles.save_voice_sample(team, first, "Speaker_00", "Анна", [3.0, 4.0])
    voice_profiles.save_voice_sample(team, first, "Speaker_00", "Анна", [0.0, 3.0])
    voice_profiles.save_voice_sample(team, second, "Speaker_01", "Анна", [3.0, 0.0])

    entry = voice_profiles.read_voice_profiles(team)["Анна"]
    assert list(entry["samples"].values()) == [[0.0, 1.0], [1.0, 0.0]]
    assert participants(team) == ["Анна", "Борис"]
    assert not voice_profiles.read_voice_profiles(other)
    change_participant(team, "Анна", remove=True)
    assert not voice_profiles.read_voice_profiles(team)
    assert participants(team) == ["Борис"]


def test_voice_suggestions_abstain_on_weak_or_ambiguous_matches():
    def profile(vector, model=voice_profiles.EMBEDDING_MODEL):
        return {"model": model, "samples": {"reference": vector}}

    profiles = {"Анна": profile([1, 0, 0]), "Борис": profile([0, 1, 0]),
                "Другой формат": profile([1, 0, 0], "another-model")}
    suggestions = voice_profiles.suggest_voice_names({
        "clear": [0.9, 0.1, 0], "ambiguous": [0.74, 0.73, 0], "unknown": [0, 0, 1],
    }, profiles)
    assert set(suggestions) == {"clear"}
    assert suggestions["clear"]["name"] == "Анна"
