from types import SimpleNamespace

import pytest

from diarrhizer import members, voice_recording
from diarrhizer.members import (
    edit_member,
    library_root,
    member_scopes,
    roster,
    transfer_members,
)
from diarrhizer.projects import ensure_scope, read_config, save_scope, scope_file
from diarrhizer.utils import write_json_atomic
from diarrhizer.voice_profiles import (
    DIARIZATION,
    MAX_REFERENCES,
    read_voice_profiles,
    save_voice_sample,
    store_reference,
    voice_references,
)
from diarrhizer.voice_recording import (
    Recording,
    analyze_interval,
    compare_recording,
    job_recordings,
    save_interval,
)


def test_manage_legacy_and_current_samples_preserves_people_and_settings(tmp_path):
    save_scope(tmp_path, {"naming_template": "PROJECT-SOURCE", "participants": ["Alex"]})
    save_voice_sample(tmp_path, tmp_path / "call", "Speaker_03", "Alex", [1, 0])
    config = read_config(scope_file(tmp_path))
    del config["voice_profiles"]["Alex"]["details"]
    save_scope(tmp_path, config)
    store_reference(tmp_path, "Alex", "clip", [0, 1], {"ranges": [[1, 4]]})
    edit_member(tmp_path, "Alex", rename="Alexey")
    people, profiles = roster(tmp_path)
    assert people == ["Alexey"]
    assert len(voice_references(profiles)["Alexey"]) == 2
    assert profiles["Alexey"]["details"]["clip"]["ranges"] == [[1, 4]]
    edit_member(tmp_path, "Alexey", sample="clip")
    assert voice_references(read_voice_profiles(tmp_path)) == {"Alexey": [[1, 0]]}
    edit_member(tmp_path, "Alexey", clear=True)
    assert roster(tmp_path) == (["Alexey"], {})
    assert read_config(scope_file(tmp_path))["naming_template"] == "PROJECT-SOURCE"
    edit_member(tmp_path, "Alexey", remove=True)
    assert roster(tmp_path) == ([], {})


def test_reference_limit_and_resaving_keep_details_in_sync(tmp_path):
    for n in range(MAX_REFERENCES + 3):
        store_reference(tmp_path, "Ada", str(n), [1, 0], {"title": str(n)})
    store_reference(tmp_path, "Ada", "4", [0, 1], {"title": "updated"})
    profile = read_voice_profiles(tmp_path)["Ada"]
    assert len(profile["samples"]) == MAX_REFERENCES
    assert set(profile["details"]) == set(profile["samples"])
    assert "0" not in profile["samples"] and profile["details"]["4"]["title"] == "updated"


def test_cross_project_copy_and_move_are_explicit_and_preserve_full_references(tmp_path):
    team = ensure_scope(tmp_path, "P", "T")
    other = ensure_scope(tmp_path, "Q")
    assert library_root(team) == library_root(other) == tmp_path
    assert set(member_scopes(tmp_path)) == {tmp_path, team.parent, team, other}
    edit_member(team, "B")
    store_reference(team, "A", "x", [1, 2], {"ranges": [[3, 7]]})
    initial = roster(team)
    transfer_members(tmp_path, team, other, ["A", "B"])
    assert roster(other) == roster(team) == initial
    transfer_members(tmp_path, team, team.parent, ["A"], move=True)
    assert roster(team) == (["B"], {})
    assert roster(team.parent)[1] == initial[1]
    transfer_members(tmp_path, team.parent, team, ["A"], move=True)
    assert roster(team.parent) == ([], {}) and roster(team) == initial
    edit_member(other, "A", clear=True)
    assert roster(team) == initial


def test_no_partial_copy_or_overwrite_on_conflict_stale_or_invalid_scope(tmp_path):
    a = ensure_scope(tmp_path, "P", "X")
    b = ensure_scope(tmp_path, "P", "Y")
    store_reference(a, "B", "clip", [1, 0], {})
    store_reference(b, "B", "clip", [0, 1], {})
    edit_member(a, "A")
    before = roster(a), roster(b)
    for target in (a, b, a / "job", tmp_path.parent):
        with pytest.raises(ValueError):
            transfer_members(tmp_path, a, target, ["A", "B"], move=True)
    with pytest.raises(ValueError):
        edit_member(a, "A", rename="b")
    with pytest.raises(ValueError):
        transfer_members(tmp_path, a, b, ["A"], expected=([], {}))
    assert before == (roster(a), roster(b))


def test_failed_move_restores_destination(tmp_path, monkeypatch):
    team = ensure_scope(tmp_path, "P", "T")
    edit_member(team, "A")
    original = read_config(scope_file(team.parent))

    def fail_source(scope, data):
        if scope == team:
            raise OSError("full")
        save_scope(scope, data)

    monkeypatch.setattr(members, "save_scope", fail_source)
    with pytest.raises(OSError, match="full"):
        transfer_members(tmp_path, team, team.parent, ["A"], move=True)
    assert roster(team) == (["A"], {})
    assert read_config(scope_file(team.parent)) == original


def test_interval_uses_only_selected_track_and_safe_speech(tmp_path, monkeypatch):
    job = tmp_path / "call"
    (job / "audio").mkdir(parents=True)
    for suffix in ("left", "right"):
        (job / f"audio/normalized_{suffix}.wav").touch()
    write_json_atomic(job / "meta/run.json", {"pipeline_config": {"channel_mode": "me-others", "my_channel": "right"}})
    write_json_atomic(job / DIARIZATION, {"segments": [
        {"start": 1, "end": 10, "speaker": "Speaker_00"},
        {"start": 6, "end": 8, "speaker": "Speaker_01"},
    ]})
    remote, me = job_recordings(job)
    assert remote.channel == "left" and me.channel == "right" and me.spans() is None
    calls = []

    class Encoder:
        def __init__(self, track):
            self.track = track

        def encode(self, path, start, duration, *, min_speech):
            calls.append((path, start, duration, min_speech))
            self.last_speech = (start + .1, start + duration)
            return [0, 2]

    monkeypatch.setattr(voice_recording, "SpeakerEmbedding", Encoder)
    result = analyze_interval(remote, 2, 9)
    assert calls == [(remote.path, 2, 4, 3)]
    assert result == ([0, 1], [(2.1, 6)])
    with pytest.raises(ValueError):
        analyze_interval(remote, 5, 9)
    with pytest.raises(ValueError):
        analyze_interval(remote, 2, 4)
    with pytest.raises(ValueError):
        analyze_interval(remote, float("nan"), 4)
    for start in (2, 2, 2.1):
        save_interval(tmp_path, "A", remote, start, 9, result, remote.revision(), roster(tmp_path))
    profile = read_voice_profiles(tmp_path)["A"]
    assert len(profile["samples"]) == 2
    assert all(d["channel"] == "left" and d["ranges"] == [[2.1, 6]] for d in profile["details"].values())
    before = roster(tmp_path)
    rev = remote.revision()
    remote.path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        save_interval(tmp_path, "B", remote, 2, 9, result, rev, before)
    assert roster(tmp_path) == before


def test_timeline_one_encoding_for_all_participants_with_abstention(tmp_path, monkeypatch):
    audio = tmp_path / "file.wav"
    audio.touch()
    calls = []
    vectors = iter(([1, 0], [1, 1], None, [0, 1]))

    class Encoder:
        def __init__(self, track):
            assert track == 2

        def excerpt(self, path, start, duration):
            assert path == audio
            calls.append(start)
            return SimpleNamespace(speech=lambda: SimpleNamespace(start=start, duration=duration,
                                                                  encode=lambda: next(vectors)))

    monkeypatch.setattr(voice_recording, "SpeakerEmbedding", Encoder)
    frames = compare_recording(Recording(audio, track=2), 12, {"A": [[1, 0]], "B": [[0, 1]]})
    assert calls == [0, 3, 6, 9]
    assert [(a, b, name) for a, b, _, name in frames] == [(0, 3, "A"), (3, 6, None), (9, 12, "B")]
    assert frames[0][2] == {"A": 1, "B": 0}
    assert not scope_file(tmp_path).exists()


def test_preview_and_embedding_select_the_same_audio_stream(tmp_path, monkeypatch):
    from diarrhizer.adapters import ffmpeg

    commands = []
    monkeypatch.setattr(ffmpeg, "resolve_ffmpeg_path", lambda *args: "ffmpeg")

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=b"pcm")

    monkeypatch.setattr(ffmpeg.subprocess, "run", run)
    path = tmp_path / "recording.mkv"
    adapter = ffmpeg.FFmpegAdapter()
    assert adapter.decode_excerpt(path, 0, 5, 2) == b"pcm"
    for cmd in (commands[-1], ffmpeg.voice_envelope_command(path, 2)):
        assert cmd[cmd.index("-map") + 1] == "0:a:1"
        assert cmd[cmd.index("-i") + 1] == str(path)
    with pytest.raises(ValueError):
        ffmpeg.voice_envelope_command(path, 0)
    with pytest.raises(ValueError):
        adapter.decode_excerpt(path, 0, 5, -1)
