from types import SimpleNamespace

import numpy as np
import pytest

from diarrhizer.adapters.speaker_embedding import VoiceExcerpt
from diarrhizer.pipeline import voice_refinement
from diarrhizer.pipeline.channels import remote_label_map
from diarrhizer.pipeline.runner import JobContext, PipelineConfig
from diarrhizer.pipeline.stages import diarize
from diarrhizer.pipeline.stages.merge import MergeStage
from diarrhizer.projects import change_participant, ensure_scope
from diarrhizer.utils import read_object, write_json_atomic
from diarrhizer.voice_profiles import save_voice_sample


def _job(scope, **config):
    folder = scope / "call"
    audio = folder / "audio/normalized.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    settings = PipelineConfig(job_id=folder.name, input_file=str(audio), device="cpu", **config)
    return JobContext(input_path=audio, job_dir=folder, config=settings)


def _encoder(monkeypatch, vectors, centers=None, clips=None):
    calls = []

    class Encoder:
        def excerpt(self, path, start, duration):
            return (clips or {}).get(start)

        def encode(self, path, start, duration, *, center=False):
            calls.append((path, start, duration))
            if center:
                return centers[start]
            return vectors[start]

    monkeypatch.setattr(voice_refinement, "SpeakerEmbedding", Encoder)
    return calls


def test_diarization_splits_merged_voices_and_carries_names_to_the_words(tmp_path, monkeypatch):
    team = ensure_scope(tmp_path, "Project", "Team")
    job = _job(team)
    source = [{"start": 0, "end": 12, "speaker": "Speaker_00"},
              {"start": 9, "end": 12, "speaker": "Speaker_01"}]
    adapter = SimpleNamespace(diarize=lambda **_: {"segments": source, "num_speakers": 2}, unload=lambda: None)
    monkeypatch.setattr(diarize, "WhisperXDiarizeAdapter", lambda **_: adapter)
    calls = _encoder(monkeypatch, {0: [1, 0, 0], 3: [0, 1, 0], 6: [0, 0, 1]})
    save_voice_sample(team, job.job_dir, "Speaker_00", "Анна", [1, 0, 0])
    save_voice_sample(team, job.job_dir, "Speaker_01", "Борис", [0, 1, 0])

    stage = diarize.DiarizeStage()
    stage.run(job)
    data = read_object(job.job_dir / "diar/diarization.json")
    assert calls == [(job.input_path, 0, 3), (job.input_path, 3, 3), (job.input_path, 6, 3)]
    assert data["segments"] == [
        {"start": 0, "end": 3, "speaker": "Speaker_02"},
        {"start": 3, "end": 6, "speaker": "Speaker_03"},
        {"start": 6, "end": 12, "speaker": "Speaker_00"},
        source[1],
    ]
    assert data["num_speakers"] == 4
    assert stage.is_cache_valid(job)

    words = [{"word": word, "start": start, "end": start + 0.6, "segment_index": 0}
             for start, word in ((1, "Один"), (4, "два"), (7, "три"))]
    write_json_atomic(job.job_dir / "asr/transcript.json", {
        "segments": [{"start": 0, "end": 9, "text": "Один два три"}], "words": words,
    })
    MergeStage().run(job)
    merged = read_object(job.job_dir / "merged/segments.json")
    assert [turn["speaker_id"] for turn in merged["segments"]] == ["Speaker_02", "Speaker_03", "Speaker_00"]
    assert voice_refinement.read_refined_voice_suggestions(job.job_dir) == {
        "Speaker_02": {"name": "Анна", "score": 1.0}, "Speaker_03": {"name": "Борис", "score": 1.0},
    }
    assert not (job.job_dir / "speakers.json").exists()

    change_participant(team, "Борис", remove=True)
    assert not stage.is_cache_valid(job)
    assert voice_refinement.read_refined_voice_suggestions(job.job_dir) == {}


def test_profile_refinement_splits_a_known_voice_from_an_unfamiliar_voice(tmp_path, monkeypatch):
    _encoder(monkeypatch, {0: [1, 0], 3: [0, 1]})
    original = [{"start": 0, "end": 6, "speaker": "Speaker_00"}]
    refined, suggestions = voice_refinement.refine_diarization(original, tmp_path / "audio.wav", {"Анна": [[1, 0]]})
    assert refined == [{"start": 0, "end": 3, "speaker": "Speaker_01"},
                       {"start": 3, "end": 6, "speaker": "Speaker_00"}]
    assert suggestions == {"Speaker_01": {"name": "Анна", "score": 1.0}}


def test_one_ambiguous_window_between_known_speakers_keeps_two_labels(tmp_path, monkeypatch):
    _encoder(monkeypatch, {0: [1, 0], 3: [1, 1], 6: [0, 1]})
    original = [{"start": 0, "end": 9, "speaker": "Speaker_00"}]
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "audio.wav", {"Анна": [[1, 0]], "Борис": [[0, 1]]},
    )
    assert refined == [{"start": 0, "end": 4.5, "speaker": "Speaker_00"},
                       {"start": 4.5, "end": 9, "speaker": "Speaker_01"}]
    assert {match["name"] for match in suggestions.values()} == {"Анна", "Борис"}


def test_equal_neighbors_do_not_fill_uncertain_window_even_in_a_continuous_turn(tmp_path, monkeypatch):
    a = [1, 0, 0]
    _encoder(monkeypatch, {0: a, 3: [.60, .12, .79], 6: a, 9: a, 12: [0, 0, 1]})
    original = [{"start": 0, "end": 15, "speaker": "Speaker_00"}]
    refined, names = voice_refinement.refine_diarization(original, tmp_path / "call.wav", {"A": [a]})
    assert refined[1] == {"start": 3, "end": 6, "speaker": "Speaker_00"}
    assert "Speaker_00" not in names


def test_short_turns_supply_combined_evidence_for_a_profile(tmp_path, monkeypatch):
    _encoder(monkeypatch, {0: [1, 0, 0], 2: [1, 0, 0], 4: [0, 1, 0], 6: [0, 1, 0], 8: [0, 0, 1]})
    original = [{"start": start, "end": end, "speaker": "Speaker_00"}
                for start, end in ((0, 1.6), (2, 3.6), (4, 5.6), (6, 7.6), (8, 9.5))]
    refined, suggestions = voice_refinement.refine_diarization(original, tmp_path / "audio.wav", {
        "Анна": [[1, 0, 0]], "Борис": [[0, 1, 0]], "Вера": [[0, 0, 1]],
    })
    assert [turn["speaker"] for turn in refined] == ["Speaker_01", "Speaker_01", "Speaker_02", "Speaker_02", "Speaker_00"]
    assert {match["name"] for match in suggestions.values()} == {"Анна", "Борис"}


def test_short_replies_need_both_enrolled_and_in_call_support(tmp_path, monkeypatch):
    a, b = [1, 0, 0], [0, 1, 0]
    borderline = [0.62, 0, 0.785]
    vectors = {0: a, 2: a, 4: b, 6: b, 8: borderline, 10: b, 12: borderline,
               14: [0.61, 0.55, 0.57], 16: [0, 0, 1], 18: borderline}
    calls = _encoder(monkeypatch, vectors)
    original = [{"start": start, "end": start + length, "speaker": "Speaker_00"}
                for start, length in zip(range(0, 20, 2), [1.6] * 5 + [0.8, 0.8, 1.3, 1.3, 3.0])]
    original.append({"start": 22, "end": 22.4, "speaker": "Speaker_00"})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [a], "B": [b]},
    )
    assert [suggestions.get(t["speaker"], {}).get("name") for t in refined] == [
        "A", "A", "B", "B", "A", "B", None, None, None, None, None,
    ]
    assert [start for _, start, _ in calls] == list(vectors)
    assert [(t["start"], t["end"]) for t in refined] == [(t["start"], t["end"]) for t in original]


def test_short_turns_cannot_bootstrap_a_profile_or_create_a_split(tmp_path, monkeypatch):
    a, b = [1, 0], [0, 1]
    original = [{"start": t, "end": t + length, "speaker": "Speaker_00"}
                for t, length in [(0, 2), (3, 2), (6, 2), (9, .8), (10, .8), (11, .8)]]
    _encoder(monkeypatch, {0: a, 3: a, 6: b, 9: b, 10: b, 11: b})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [a], "B": [b]},
    )
    assert refined == original
    assert not suggestions


def test_call_evidence_splits_earlier_replies_without_relabeling_unknowns_or_overlap(tmp_path, monkeypatch):
    a, b, unknown = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    original = [{"start": t, "end": t + length, "speaker": "Speaker_00"}
                for t, length in [(0, 1.5), (2, 1.2), (4, 3), (8, 2), (11, .4)]]
    original += [{"start": 8, "end": 10, "speaker": "Speaker_02"},
                 {"start": 12, "end": 18, "speaker": "Speaker_01"}]
    calls = _encoder(monkeypatch, {0: a, 2: [.62, 0, .785], 4: b, 12: a, 15: a})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [a], "B": [b], "Other": [unknown]},
    )
    assert [start for _, start, _ in calls] == [0, 2, 4, 12, 15]
    assert [suggestions.get(t["speaker"], {}).get("name") for t in refined] == [
        "A", None, "B", None, None, None, "A",
    ]
    assert [t for t in refined if 8 <= t["start"] < 12] == [original[3], original[5], original[4]]


def test_strict_windows_can_confirm_each_other_across_labels(tmp_path, monkeypatch):
    a = [1, 0]
    original = [{"start": t, "end": t + 1.5, "speaker": f"Speaker_0{i}"}
                for i, t in enumerate((0, 2))]
    _encoder(monkeypatch, {0: a, 2: a})
    refined, suggestions = voice_refinement.refine_diarization(original, tmp_path / "audio.wav", {"A": [a]})
    assert refined == original
    assert [suggestions[t["speaker"]]["name"] for t in refined] == ["A", "A"]

    original[1]["end"] = 3.4
    assert voice_refinement.refine_diarization(original, tmp_path / "audio.wav", {"A": [a]}) == (original, {})


def test_call_match_cannot_vote_for_itself(tmp_path, monkeypatch):
    original = [{"start": t, "end": t + 1.6, "speaker": f"Speaker_0{i}"}
                for i, t in enumerate((0, 2, 4))]
    # Each strict example matches the saved profile and their average, but not the other example.
    # A third borderline example cannot establish a second voice on its own.
    _encoder(monkeypatch, {0: [.8, 0, .6], 2: [.8, 0, -.6], 4: [0, .6, .8]})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "audio.wav", {"A": [[1, 0, 0]], "B": [[0, 1, 0]]},
    )
    assert refined == original
    assert not suggestions


def test_cross_label_match_keeps_a_stronger_floor_even_after_recovery(tmp_path, monkeypatch):
    a, b = [1, 0, 0], [0, 1, 0]
    original = [{"start": 0, "end": 6, "speaker": "Speaker_00"},
                {"start": 7, "end": 9, "speaker": "Speaker_00"},
                {"start": 10, "end": 12, "speaker": "Speaker_00"},
                {"start": 13, "end": 13.8, "speaker": "Speaker_00"},
                {"start": 14, "end": 14.8, "speaker": "Speaker_00"},
                {"start": 15, "end": 21, "speaker": "Speaker_01"}]
    _encoder(monkeypatch, {0: b, 3: b, 7: a, 10: [.62, 0, .785], 13: [.62, 0, .785], 14: a,
                           15: a, 18: a})
    refined, suggestions = voice_refinement.refine_diarization(original, tmp_path / "call.wav", {"A": [a], "B": [b]})
    assert [suggestions.get(t["speaker"], {}).get("name") for t in refined] == [
        "B", "A", None, None, "A", "A",
    ]
    assert refined[2:4] == original[2:4]


def test_weak_reply_needs_a_clear_call_match_and_cannot_seed_its_own_label(tmp_path, monkeypatch):
    a, b = [1, 0, 0, 0], [0, 1, 0, 0]
    # The first two replies can be checked against the later voice, even though neither
    # passes the strict profile floor. They must not count towards local confirmation.
    original = [{"start": t, "end": t + 1.6, "speaker": "Speaker_00"} for t in (0, 2, 4, 6)]
    original += [{"start": 8, "end": 14, "speaker": "Speaker_01"},
                 {"start": 15, "end": 21, "speaker": "Speaker_02"}]
    exemplar = [.8, 0, .6, 0]
    _encoder(monkeypatch, {0: [.6, 0, .8, 0], 2: [.6, 0, .8, 0], 4: [.6, 0, .24, .763],
                           6: [.7, .66, .27, 0], 8: exemplar, 11: exemplar, 15: b, 18: b})
    refined, suggestions = voice_refinement.refine_diarization(original, tmp_path / "call.wav", {"A": [a], "B": [b]})
    assert [suggestions.get(t["speaker"], {}).get("name") for t in refined] == [
        "A", "A", None, None, "A", "B",
    ]
    assert refined[3] == original[3]


def test_borderline_replies_disagreeing_with_the_local_voice_stay_unknown(tmp_path, monkeypatch):
    a, b = [1, 0, 0], [0, 1, 0]
    original = [{"start": t, "end": t + 1.6, "speaker": "Speaker_00"} for t in range(0, 10, 2)]
    _encoder(monkeypatch, {0: [.8, 0, .6], 2: [.8, 0, .6], 4: b, 6: b, 8: [.6, 0, -.8]})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [a], "B": [b]},
    )
    assert refined[-1]["speaker"] == "Speaker_00"
    assert "Speaker_00" not in suggestions


def test_single_enrolled_voice_can_recover_a_short_reply_without_claiming_an_unknown(tmp_path, monkeypatch):
    original = [{"start": t, "end": t + length, "speaker": "Speaker_00"}
                for t, length in [(0, 1.6), (2, 1.6), (4, 1.2), (6, 2.5)]]
    _encoder(monkeypatch, {0: [.8, .6, 0], 2: [.8, .6, 0], 4: [.6, .8, 0], 6: [0, 0, 1]})
    refined, suggestions = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [[1, 0, 0]]},
    )
    assert [t["speaker"] for t in refined] == ["Speaker_01"] * 3 + ["Speaker_00"]
    assert suggestions["Speaker_01"]["name"] == "A"


def test_long_recheck_needs_three_individual_strict_votes_in_one_label(tmp_path, monkeypatch):
    a = [.8, .6, 0]
    original = [{"start": i, "end": i + 3, "speaker": "Speaker_00"} for i in [0, 4, 8, 12, 16]]
    vectors = {0: a, 4: a, 8: a, 12: [.6, .8, 0], 16: [0, 0, 1]}
    _encoder(monkeypatch, vectors)
    refs = {"A": [[1, 0, 0]], "B": [[0, 0, 1]]}
    audio = tmp_path / "call.wav"
    # Two local identities are confirmed. The long miss must stay unknown.
    refined, names = voice_refinement.refine_diarization(original, audio, refs)
    assert refined[3]["speaker"] not in names
    vectors[16] = [0, 1, 0]
    refined, names = voice_refinement.refine_diarization(original, audio, refs)
    assert names[refined[3]["speaker"]]["name"] == "A"
    assert refined[4] == original[4]
    # The mean still matches, but the third example disagrees.
    vectors[8] = [1, 0, 0]
    refined, names = voice_refinement.refine_diarization(original, audio, refs)
    assert refined[3]["speaker"] not in names


def test_recheck_short_center_demands_same_winner_and_one_second(tmp_path, monkeypatch):
    a = [.8, .6, 0]
    weak = [.52, .854, 0]
    vectors = {0: a, 2: a, 4: a, 6: weak, 8: weak, 10: weak, 12: weak, 14: weak}
    calls = _encoder(monkeypatch, vectors, {6: [.58, .815, 0], 8: [0, 0, 1],
                                           10: [.60, .59, .54], 12: None})
    original = [{"start": i, "end": i + (1.25 if i != 14 else 1.24), "speaker": "Speaker_00"} for i in vectors]
    refined, names = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [[1, 0, 0]], "B": [[0, 0, 1]]},
    )
    assert [t for _, t, _ in calls] == [*vectors, 6, 8, 10, 12]
    assert [names.get(t["speaker"], {}).get("name") for t in refined] == ["A"] * 4 + [None] * 4
    assert refined[4:] == original[4:]


def test_neighbor_hints_never_assign_or_cross_an_interruption(tmp_path, monkeypatch):
    a, possible = [.8, .6, 0], [.60, .12, .79]
    vectors = {0: a, 2: a, 4: possible, 6: a, 8: possible, 10: a, 12: possible, 18: a}
    _encoder(monkeypatch, vectors)
    original = [{"start": i, "end": i + 1.1, "speaker": "Speaker_00"} for i in vectors]
    original.insert(4, {"start": 7.3, "end": 7.5, "speaker": "Speaker_01"})
    review = []
    args = (original, tmp_path / "call.wav", {"A": [[1, 0, 0]]})
    result = voice_refinement.refine_diarization(*args, review=review)
    assert result == voice_refinement.refine_diarization(*args) == (original, {})
    assert [(r["start"], r["end"], r["speaker"], r["name"]) for r in review] == [(4, 5.1, "Speaker_00", "A")]
    vectors[6] = possible
    review.clear()
    voice_refinement.refine_diarization(*args, review=review)
    assert not review


def test_refinement_cache_key_depends_on_algorithm_version(monkeypatch):
    references = {"A": [[1, 0]]}
    current = voice_refinement.voice_reference_key(references)
    monkeypatch.setattr(voice_refinement, "REFINEMENT_VERSION", 5)
    assert current != voice_refinement.voice_reference_key(references)
    assert voice_refinement.voice_reference_key({}) is None


@pytest.mark.parametrize("unstable", [None, (20, 0), (0, 20), (20, 20), (40, 40)])
def test_boundary_check_needs_the_same_voice_on_every_trim(tmp_path, monkeypatch, unstable):
    a, uncertain = [.8, .6, 0], [.52, .854, 0]
    vectors = {0: a, 2: a, 4: a, 6: uncertain}
    original = [{"start": t, "end": t + 1.15, "speaker": "Speaker_00"} for t in vectors]
    pcm = np.arange(18400, dtype=np.float32) + 1
    heard = []

    def encode(samples):
        bounds = (int(samples[0] - 1) // 16, int(len(pcm) - samples[-1]) // 16)
        heard.append(bounds)
        return [0, 0, 1] if bounds == unstable else uncertain

    clip = VoiceExcerpt(SimpleNamespace(_encode_samples=encode), pcm, 6)
    _encoder(monkeypatch, vectors, clips={6: clip})
    review, verified = [], []
    result, matches = voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [[1, 0, 0]], "B": [[0, 0, 1]]}, review=review, verified=verified,
    )
    if unstable:
        assert unstable in heard
        assert result == original and not matches and not verified
        assert [(r["start"], r["name"], r["reason"]) for r in review] == [(6, "A", "boundary")]
    else:
        assert heard == [(20, 0), (0, 20), (20, 20), (40, 40)]
        assert not review and len(verified) == 1
        assert verified[0]["reason"] == "call"
        assert result[-1]["speaker"] == verified[0]["target"] != "Speaker_00"
        assert matches[verified[0]["target"]]["name"] == "A"
        assert result[-1]["voice_base"] == original[-1]


@pytest.mark.parametrize("conflict", [False, True])
def test_mixed_label_needs_consistent_inner_views(tmp_path, monkeypatch, conflict):
    a, b, weak = [.8, .6, 0], [0, -1, 0], [.56, .26, .786]
    vectors = {0: a, 2: a, 4: a, 6: b, 8: b, 11: weak}

    def encode(samples):
        if len(samples) > 27000:
            return weak
        return b if conflict else [.58, .27, .77]

    clip = VoiceExcerpt(SimpleNamespace(_encode_samples=encode), np.ones(28800), 11)
    _encoder(monkeypatch, vectors, clips={11: clip})
    turns = [{"start": t, "end": t + 1.8, "speaker": "Speaker_00"} for t in vectors]
    verified = []
    result, names = voice_refinement.refine_diarization(
        turns, tmp_path / "call.wav", {"A": [[1, 0, 0]], "B": [b]}, verified=verified,
    )
    assert names[result[0]["speaker"]]["name"] == "A"
    assert names[result[3]["speaker"]]["name"] == "B"
    if conflict:
        assert not verified and result[-1] == turns[-1]
    else:
        assert [v["reason"] for v in verified] == ["stable"]
        assert result[-1]["speaker"] == result[0]["speaker"]


@pytest.mark.parametrize("gap, pause", [(14, False), (15, True)])
def test_pause_threshold_is_fifteen_frames(gap, pause):
    samples = np.r_[np.ones(16000), np.zeros(gap * 320), np.ones(16000)]
    clip = VoiceExcerpt(None, samples, 0)
    assert clip.has_pause is pause
    assert clip.speech().duration == (1 if pause else clip.duration)


def test_pause_verification_never_stitches_speech_or_renames_the_tail(tmp_path, monkeypatch):
    a = [.8, .6, 0]
    vectors = {0: a, 2: a, 4: a, 6: [.45, .893, 0]}
    pcm = np.r_[np.ones(25600), np.zeros(5120), np.ones(20480)]
    sizes = []

    def encode(samples):
        sizes.append(len(samples))
        return vectors[6] if len(samples) > 40000 else a

    clip = VoiceExcerpt(SimpleNamespace(_encode_samples=encode), pcm, 6)
    _encoder(monkeypatch, vectors, clips={6: clip})
    turns = [{"start": t, "end": t + 1.5, "speaker": "Speaker_00"} for t in (0, 2, 4)]
    turns.append({"start": 6, "end": 9.2, "speaker": "Speaker_00"})
    verified = []
    result, names = voice_refinement.refine_diarization(
        turns, tmp_path / "audio.wav", {"A": [[1, 0, 0]]}, verified=verified,
    )
    assert len(verified) == 1 and verified[0]["reason"] == "clean"
    assert sizes.count(16000) == 5
    assert result[-2]["start"] == 6 and result[-2]["end"] == 7.6
    assert result[-1]["start"] == 7.6 and result[-1]["end"] == 9.2
    assert names[result[-2]["speaker"]]["name"] == "A"
    assert result[-1]["speaker"] == "Speaker_00" and "Speaker_00" not in names
    assert result[-2]["voice_base"] == turns[-1] and result[-1]["voice_base"] is None


def test_acoustic_hint_without_neighbors_has_no_effect_on_labels(tmp_path, monkeypatch):
    a, possible = [.8, .6, 0], [.60, .12, .79]
    vectors = {0: a, 2: a, 4: a, 14: possible}
    pcm = np.ones(17600)
    _encoder(monkeypatch, vectors, clips={14: VoiceExcerpt(SimpleNamespace(), pcm, 14)})
    original = [{"start": t, "end": t + 1.1, "speaker": "Speaker_00"} for t in vectors]
    review = []
    assert voice_refinement.refine_diarization(
        original, tmp_path / "call.wav", {"A": [[1, 0, 0]]}, review=review,
    ) == (original, {})
    assert [(r["reason"], r["name"], r["start"]) for r in review] == [("acoustic", "A", 14)]


def test_remote_speakers_keep_their_ids_when_a_new_label_fills_a_gap():
    turns = [{"speaker": "Speaker_03", "voice_base": {"speaker": "Speaker_07"}},
             {"speaker": "Speaker_09"}]
    assert remote_label_map(turns) == {
        "Speaker_07": "Speaker_01", "Speaker_09": "Speaker_02", "Speaker_03": "Speaker_03",
    }


def test_remote_profile_matches_follow_the_merge_offset(tmp_path):
    job = _job(tmp_path, channel_mode="me-others", my_channel="left")
    save_voice_sample(tmp_path, job.job_dir, "Speaker_03", "Борис", [0, 1])
    references = voice_refinement.job_voice_references(job.job_dir)
    write_json_atomic(job.job_dir / "asr/transcript.json", {
        "metadata": {"channel_mode": "me-others"},
        "channels": {
            "left": {"segments": [{"start": 0, "end": 2, "text": "Я"}]},
            "right": {"segments": [{"start": 3, "end": 5, "text": "Гость"},
                                   {"start": 7, "end": 9, "text": "Коллега"}]},
        },
    })
    write_json_atomic(job.job_dir / "diar/diarization.json", {
        "segments": [{"start": 3, "end": 5, "speaker": "Speaker_00"},
                     {"start": 7, "end": 9, "speaker": "Speaker_03"}],
        "metadata": {"channel_mode": "me-others", "voice_refinement": {
            "reference_key": voice_refinement.voice_reference_key(references), "status": "complete",
            "matches": {"Speaker_03": {"name": "Борис", "score": 0.9}},
            "review": [{"speaker": "Speaker_00", "name": "Борис", "score": .62, "start": 3, "end": 4.2}],
        }},
    })
    MergeStage().run(job)
    assert voice_refinement.read_refined_voice_suggestions(job.job_dir) == {
        "Speaker_02": {"name": "Борис", "score": 0.9},
    }
    assert voice_refinement.read_voice_reviews(job.job_dir) == [
        {"speaker": "Speaker_01", "channel": "right", "name": "Борис", "score": .62, "start": 3, "end": 4.2},
    ]
    save_voice_sample(tmp_path, job.job_dir, "Speaker_03", "Борис", [1, 0])
    assert voice_refinement.read_voice_reviews(job.job_dir) == []


@pytest.mark.parametrize("separate", [False, True])
def test_merge_keeps_untimed_and_overlong_words_on_the_original_label(tmp_path, separate):
    job = _job(tmp_path, channel_mode="me-others" if separate else "mixed", my_channel="right")
    save_voice_sample(tmp_path, job.job_dir, "Speaker_03", "Борис", [0, 1])
    key = voice_refinement.voice_reference_key(voice_refinement.job_voice_references(job.job_dir))
    words = [{"word": text, "start": a, "end": b, "segment_index": 0}
             for a, b, text in [(0, .8, "До"), (1.1, 1.5, "да"), (1.6, 4.6, "после")]]
    transcript = {"segments": [{"start": 0, "end": 5, "text": "До да после"},
                                {"start": 6, "end": 8, "text": "Нет разметки"}], "words": words}
    metadata = {}
    if separate:
        metadata = {"channel_mode": "me-others", "my_channel": "right"}
        transcript = {"metadata": metadata, "channels": {
            "left": transcript, "right": {"segments": [{"start": 1, "end": 2, "text": "Локальный"}]},
        }}
    write_json_atomic(job.job_dir / "asr/transcript.json", transcript)
    original = {"speaker": "Speaker_00", "start": 0, "end": 8}
    verified = [{"speaker": "Speaker_00", "name": "Борис", "target": "Speaker_01",
                 "start": a, "end": b, "score": .55} for a, b in [(1, 2.2), (2.6, 3.7), (6, 8)]]
    segments = voice_refinement._verified_splits([original], verified, {}, {})
    write_json_atomic(job.job_dir / "diar/diarization.json", {
        "segments": segments, "metadata": {**metadata, "voice_refinement": {
            "status": "complete", "reference_key": key, "verified": verified,
            "matches": {"Speaker_01": {"name": "Борис", "score": .55}},
        }},
    })
    MergeStage().run(job)
    data = read_object(job.job_dir / "merged/segments.json")
    source, target = ("Speaker_01", "Speaker_02") if separate else ("Speaker_00", "Speaker_01")
    assert {s["text"]: s["speaker_id"] for s in data["segments"]} == {
        "До": source, "да": target, "после": source, "Нет разметки": source,
        **({"Локальный": "Speaker_00"} if separate else {}),
    }
    assert [w["speaker_id"] for s in data["segments"] for w in s.get("words", [])] == [source, target, source]
    proposals = data["metadata"]["voice_suggestions"]
    assert [(r["start"], r["target"]) for r in proposals["verified"]] == [(1, target)]
    assert [(r["start"], r["reason"]) for r in proposals["review"]] == [(2.6, "alignment"), (6, "alignment")]


def test_failed_profile_inference_preserves_baseline_and_can_retry(tmp_path, monkeypatch):
    job = _job(tmp_path)
    source = [{"start": 0, "end": 6, "speaker": "Speaker_00"}]
    adapter = SimpleNamespace(diarize=lambda **_: {"segments": source, "num_speakers": 1}, unload=lambda: None)
    monkeypatch.setattr(diarize, "WhisperXDiarizeAdapter", lambda **_: adapter)

    def failed(*_, **kwargs):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(diarize, "refine_diarization", failed)
    save_voice_sample(tmp_path, job.job_dir, "Speaker_00", "Анна", [1, 0])
    stage = diarize.DiarizeStage()
    stage.run(job)
    data = read_object(job.job_dir / "diar/diarization.json")
    assert data["segments"] == source
    assert data["metadata"]["voice_refinement"]["status"] == "unavailable"
    assert not stage.is_cache_valid(job)
