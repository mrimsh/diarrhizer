# Architecture

Current source version: **2.25**, shared by the CLI, desktop GUI and Windows launcher.
The [2.x roadmap](roadmap.md) describes the direction toward autonomous call logging, a separate
call agent and optional integration skills; those capabilities remain planned.

The independent [Windows launcher](launcher.md) is the first-run entry point. Its `diarrhizer_launcher`
package uses the standard library and Tk, with no imports of Qt or the processing stack in its own
process. A standalone bundle prepares one environment through checkpointed setup stages, reuses the
same dependency constraints and `doctor --profile asr`, and launches the installed main GUI in a separate
interpreter. Setup state/logs/start files are separate from job artifacts; models remain an optional
download through the main GUI.

Goal: a simple, extensible architecture for local call recording processing on Windows:  
**FFmpeg → WhisperX (ASR + alignment) → diarization (pyannote via WhisperX) → merge → export (MD/TXT/SRT/JSON).**

This document is intentionally concise. It defines the "skeleton" so the project can evolve (caching, new exports, GUI) without rewriting the core.

---

## Implementation Status

| Component | Status | Location |
|-----------|--------|----------|
| CLI entry point | ✅ Implemented | [`src/diarrhizer/cli.py`](../src/diarrhizer/cli.py) |
| `doctor` command | ✅ Implemented | [`src/diarrhizer/diagnostics/doctor.py`](../src/diarrhizer/diagnostics/doctor.py) |
| `run` command | ✅ Implemented | [`src/diarrhizer/cli.py`](../src/diarrhizer/cli.py) |
| Pipeline runner | ✅ Implemented | [`src/diarrhizer/pipeline/runner.py`](../src/diarrhizer/pipeline/runner.py) |
| Convert stage | ✅ Implemented | [`src/diarrhizer/pipeline/stages/convert.py`](../src/diarrhizer/pipeline/stages/convert.py) |
| Transcribe stage | ✅ Implemented | [`src/diarrhizer/pipeline/stages/transcribe.py`](../src/diarrhizer/pipeline/stages/transcribe.py) |
| WhisperX adapter | ✅ Implemented | [`src/diarrhizer/adapters/whisperx.py`](../src/diarrhizer/adapters/whisperx.py) |
| FFmpeg adapter | ✅ Implemented | [`src/diarrhizer/adapters/ffmpeg.py`](../src/diarrhizer/adapters/ffmpeg.py) |
| Diarize stage | ✅ Implemented | [`src/diarrhizer/pipeline/stages/diarize.py`](../src/diarrhizer/pipeline/stages/diarize.py) |
| Merge stage | ✅ Implemented | [`src/diarrhizer/pipeline/stages/merge.py`](../src/diarrhizer/pipeline/stages/merge.py) |
| Export modules | ✅ Implemented | [`src/diarrhizer/export/`](../src/diarrhizer/export/) |
| Desktop GUI | ✅ Implemented | [`src/diarrhizer_gui/`](../src/diarrhizer_gui/) — see [GUI](#gui) |
| Summaries (templates, providers, `summarize` command) | ✅ Implemented | [`src/diarrhizer/summary/`](../src/diarrhizer/summary/), [`src/diarrhizer/adapters/llm.py`](../src/diarrhizer/adapters/llm.py) — see [Summaries](#summaries) |

---

## 1. Core Principles

### 1) Stage-based pipeline

Each processing step is isolated and has clearly defined inputs and outputs (artifacts).

### 2) Disk artifacts as contract and cache

Results of heavy stages (conversion, ASR, diarization) are stored and reused.  
This ensures reproducibility and speeds up iterations.

### 3) Adapters as a boundary layer to external libraries

Calls to FFmpeg, WhisperX, and pyannote are centralized in `adapters/` rather than scattered across the codebase.  
This reduces coupling and simplifies updates or replacements.

---

## 2. Data Flow

Implemented high-level flow:

```
[Input media file]
      |
      v
(1) Convert (FFmpeg)  
    -> artifacts/audio/normalized.wav (+ archive.<ext> for non-wav storage formats)
      |
      v
(2) Transcribe (WhisperX ASR + alignment)  
    -> artifacts/asr/transcript.json
      |
      v
(3) Diarize (pyannote via WhisperX)  
    -> artifacts/diar/diarization.json
      |
      v
(4) Merge (speaker ↔ words/segments)  
    -> artifacts/merged/segments.json
      |
      v
    Active transcript (merged segments or the saved edits/transcript.json)
      |
      v
(5) Export
    -> artifacts/export/result.md + result.txt + result.srt + result.json
```

Supported inputs: various audio/video formats (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mkv`, `.webm`).  
Normalization via FFmpeg is mandatory.

---

## 3. Key Entities

### Project and team library

`diarrhizer/projects.py` is a stdlib-only shared boundary for scope settings, safe Windows names,
template expansion, explicit participant lists and portable job identities. Projects contain root jobs
and named team directories. A project's `participants` list is its root-team roster; named teams have
independent lists. `.diarrhizer-project.json` and `.diarrhizer-team.json` mark scopes, so recursive history
discovery distinguishes them from jobs. Existing direct-child legacy jobs remain readable.

```
out/
  .diarrhizer-library.json        # optional library naming/storage defaults and root roster
  MySuperProject/
    .diarrhizer-project.json      # name, default_team, root participants, optional naming/storage defaults
    <project-root job>/
    Coders/
      .diarrhizer-team.json       # name, participants, optional naming/storage overrides
      MySuperProject-2026_11_05-Coders/
        job.json                 # fixed title, creation date, template/custom value, source name, storage modes
        original/<name>.<ext>     # optional copied original
        audio/working/<name>.wav # generated lossless input; may be removed after success
        audio/archive/<name>.<ext> # optional converted archive
        export/<job title>.*     # MD/TXT/SRT/JSON, same recoverable bundle contract
        meta/, asr/, diar/, merged/, speakers.json, summary/, chat/  # existing artifact contracts
```

Naming/storage defaults inherit library → project → team. Planning a GUI run is read-only; scope and
job allocation happens when it starts. `job.json` fixes the job's identity and three independent modes
(`original`, `template`, `discard`) for original media, working WAV and archive. Directory-local settings
are edited explicitly. A project may select a default named team; an explicitly empty team selects its root.
`export_path()`/`media_path()` resolve new paths and preserve legacy `result.*`/normalized/archive paths.
The conversion stage honors independent retention only for jobs with `job.json`; legacy format keep_wav
behavior is unchanged. Working files selected for discard survive partial runs and failures; successful
completion records `media_finalized`, allowing history to distinguish intentional removal from missing conversion.

Scope renames move their directories and preserve historical job titles. All descendant writers acquire
the outer project OS lock, stored outside the project tree; a rename uses the same lock, avoiding open
Windows lock files inside the moved directory. GUI pending jobs also block renames before their workers
start. UI references to moved results are relocated. Retained paths are derived from `job.json` relative
to the job; retained originals can replace a missing external input on resume. Job deletion verifies that
the resolved target stays under the selected library root and is a discovered job, never a scope/symlink.
Writers in one project share an exclusive lock: a concurrent export or roster edit in that project
returns a busy error while another writer is active; jobs in different projects remain independent.

`projects.move_jobs()` (`LIBRARY:MOVE_JOBS`) moves a validated selection of discovered job folders within
one library. It locks all source jobs before creating scopes, then locks destination jobs/project and uses
directory renames without overwriting existing paths. Same-name folders get suffixes; identity/export/media
filenames and rosters remain unchanged. Internal paths in `meta/run.json` (`input_path`, output/archive
paths and source fingerprint path) follow moved jobs. Other artifact contents remain untouched. Failures
attempt to restore metadata and moved directories; `JobMoveError.moved` reports any directories that the
OS prevented restoring. This is rollback on ordinary errors, not a crash-atomic multi-folder transaction.

History supports extended selection in both views; selecting a tree group deduplicates its filtered job
descendants, and hidden table rows are excluded. Selection survives sorting, refresh and grouping toggles
by full path. `MoveJobsDialog` is read-only until acceptance and supports existing/new projects and teams,
including explicit empty roots without applying the project's default team. History rechecks queued/busy
jobs after the modal dialog, emits `jobs_moved` as a Python object (Path-keyed mapping), refreshes the view
and reselects moved jobs. MainWindow relocates live result/queue/monitor references; ResultScreen refreshes
team completers without rebuilding the speaker editor or losing unsaved names.

`plan_job_moves()` is a read-only preview shared with execution. Optional `rename=True` renders the
destination's inherited naming template with the original creation date (legacy timestamp/mtime fallback),
source stem and per-job CUSTOM value, or an explicit common override. The collision-resolved title is
stored in `job.json`. Managed media/export renames and identity/export-manifest rewrites join the move's
rollback; export bytes/hashes remain intact and manifest filenames follow the renamed outputs. Legacy
jobs gain portable identity/media paths. Internal cache files, conversations, summaries and user notes
retain their filenames. Working audio marked for discard remains temporary. External originals are untouched.

`JobTree` (`GUI:JOB_DRAG`) accepts internal drops on scope groups (or blank space for the library root).
The source selection is frozen at drag start; Qt never performs its default item relocation. The drop
opens the same read-only preview/confirmation dialog after the native drop handler returns. Empty scope
groups are discovered from markers and remain available as targets. Dropping onto jobs or dragging external
files into this tree is rejected. MainWindow's existing file-import drop remains available outside history.

Speaker assignments (`speakers.json`) remain per-job. The library root, a project and each of its
teams have independent rosters. Typing and exporting a speaker name never implicitly edits a roster.
`members.py` (`LIBRARY:MEMBERS`) checks the displayed roster under the scope lock. Copy and move
validate all selected names against the destination in the same library before writing. A move
writes the destination first and restores it if the source write fails. Each marker write is atomic.
An interruption between writes can leave a copy in both places. The manager never moves audio.

Explicit voice enrollment adds the participant and their WeSpeaker reference to the same scope marker
under `voice_profiles`. Each name retains up to eight references tied to the checkpoint revision.
Saving the same source recording and speaker label again replaces its reference. Removing the participant
also removes their voice references in the same scope write. Optional `details` are indexed by
the same reference keys as `samples` and pruned together. They store a source identifier, display
title, acquisition time, retained intervals and channel or stream for playback. Legacy vectors
without these details still participate in comparisons. Audio stays at its original location.

`voice_recording.py` (`VOICE:RECORDING`, `VOICE:INTERVAL`, `VOICE:TIMELINE`) accepts saved job
audio or an explicitly opened local file. A manual reference key includes the source, channel,
track and selected bounds. Enrollment clips the selection to solo speech where diarization exists
and rejects multiple speaker labels. Direct file selection relies on the user to choose a solo
voice. The manager uses a separate player and a temporary amplitude envelope for the chosen stream.
Its child process encodes each usable window once for all participants. A preview uses direct
profile scores without the call-wide recovery steps. Filtering visible rows preserves competitors.
Project profiles can be included in a team preview explicitly. This leaves the roster used for
diarization unchanged.

`VOICE:REGROUP` offers an optional correction pass on the Result screen. The comparison
worker scores solo speech on the diarized track with the job's current references. It cuts
at transcript starts when both sides retain a second and limits windows to three seconds. A name
requires at least three seconds of strict matches across the call. `VOICE:WINDOW_REVIEW`
limits candidates to aligned words from unchanged rows. Approved ranges are applied to
each row from right to left. Each profile shares one target per channel and source track,
preferring an already named label. An unnamed label can be reused if every word under it
was approved for the same voice. Before saving a manual revision and refreshing exports,
the GUI rechecks the original transcript, audio, profiles and saved names under locks.
The raw diarization and baseline merge stay available.

### Job

Recording wall time is captured separately as `job.json.recorded_at`; `created_at` continues to identify
job allocation/processing, and `meta/run.json` stage timestamps are untouched. `recording_time.py`
(`JOB:RECORDING_TIME`) validates naive local ISO values, proposes conservative filename dates and provides
legacy fallbacks. `reserve_job(recorded_at=...)` uses recording time for date/time template tokens. The
runner/CLI forward explicit values only for fresh allocation, and queued GUI jobs capture a per-file value
before their worker starts. Omitted CLI/API values preserve the current-time naming behavior.

`recording_time.py` defines the case-sensitive atomic `YYYY/YY/MM/DD/HH/mm/SS` tokens shared by
name rendering and explicit filename parsing: `MM` is month and `mm` is minute. Date/time order and
literal separators are configurable; separators are escaped when compiling input formats. Explicit
input formats require a full date, default missing time components to zero and resolve `YY` to
2000–2099. Invalid calendar/time values, conflicting repeated fields and multiple distinct matches
produce no suggestion. Name expansion inserts project/team/custom/source values once, without
interpreting token-like text inside them. Fixed `{{date}}` / `{{time}}` aliases remain supported.

The New Job editor shows per-file proposals and permits explicit edits/Now; proposals have no filesystem
effects. An optional input date/time format changes only the proposal until the user explicitly applies
it; clearing the field restores automatic detection. `plan_job_moves` and `move_jobs` accept optional
recording time and per-operation naming template overrides for existing jobs. Recording-time edits
require renaming and use the existing lock/rollback
transaction for identity, filenames and manifest paths. Processing timestamps, transcript content, fixed
pipeline cache names and project defaults are preserved. History uses explicit recording time for display
and sorting, falling back to existing legacy behavior when none exists.

"One processing run for one file."

At minimum, it contains:

- `input_path`
- `out_dir`
- `config` (language, device cpu/cuda, min/max speakers, etc.)

---

### Stage

A pipeline stage with a contract:

- `inputs`: expected artifacts
- `outputs`: produced artifacts
- `run(job, artifacts)`

A stage must be:

- **deterministic** (given identical inputs and config),
- **idempotent** (safe to re-run),
- **cache-aware** (if output exists and is valid, the stage may be skipped).

---

### Artifacts (results directory)

A disk structure associated with a job.

Planned layout:

```
out/
  <job_id>/
    meta/                 # metadata (config, versions, timestamps, ASR params)
      run.json            # written by convert; records the original input_path and the job's
                          # full settings (pipeline_config: ASR params incl. the initial prompt,
                          # speaker range, min_turn_duration, audio profile/format, stage list);
                          # a later stage that runs with other settings (--from-stage, GUI "restart
                          # stage") updates its own keys (runner.STAGE_SETTINGS) after it ran
    speakers.json         # GUI only: speaker names {Speaker_XX: name}
    audio/
      normalized.wav      # always written, regardless of audio_profile; deleted after the job
                          # completes when the storage format has keep_wav=false
      normalized_left.wav  # split-stereo or me-others: left channel, independent ASR in me-others
      normalized_right.wav # split-stereo or me-others: right channel, independent ASR in me-others
      archive.<ext>       # optional mix, alongside separated voice archives
    asr/
      transcript.json     # includes ASR config in metadata
      transcript.txt      # readable paragraphs, no speakers/timestamps (built from the same segments)
    diar/
      diarization.json
    merged/
      segments.json
    export/
      result.md           # speaker turns + speaking-time summary
      result.txt          # speaker turns, no markup
      result.srt          # subtitles, "Name: text" per cue
      result.json         # every segment and word with timings
    summary/              # on-demand, not a pipeline stage (see Summaries); never cached or invalidated
      <YYYYmmdd_HHMMSS>_<template>.md    # the model's reply, verbatim
      <YYYYmmdd_HHMMSS>_<template>.json  # template + prompt, provider (name/kind/model), duration,
                                         # transcript size, whether the reply was cut off
```

`job_id` can be generated as:

- filename + timestamp, or
- hash (input + config) — if reproducibility/deduplication is important.

`meta/run.json`'s recorded `input_path` is also what `run --job-dir <dir>` reads to make the `input` argument optional when resuming a job (see [Section 8](#8-cli-commands)). The GUI's "Продолжить" and "Перезапустить этап" (History) and "Пересчитать спикеров" (Result) rebuild the whole run from `pipeline_config` (`diarrhizer_gui/job_scan.py`, `GUI:JOB_PLANS`). Restarting a stage is `--job-dir` + `--from-stage X` + `--force-stage X`: the stage's own outputs are dropped, and the stages that consumed them (convert → transcribe, diarize; transcribe, diarize → merge; merge → export) recompute through the mtime-based cache. The History dialog (`GUI:RESTART_DIALOG`) may change the settings of exactly those recomputed stages (`runner.STAGE_SETTINGS`, filtered by `job_scan.restart_settings`); `restart_plan(..., overrides)` rejects any other setting.

Job folders are named `<input stem>_<YYYYMMDD_HHMMSS>`; callers that start several jobs in a row (GUI queue, CLI batch) use `runner.new_job_dir()`, which appends `_2`, `_3`, … rather than reuse an existing folder.

---

## 4. Data Format (Overview)

### ASR output

Contains segments and/or words with timestamps (WhisperX alignment result).

`adapters/transcript_result.py` preserves nested word ownership as `segment_index` and normalizes
unknown, non-finite or reversed word times to `null`. ASR metadata separates requested options
from `effective_settings`, and includes `alignment_status` (`aligned`, `partial`, `failed`,
`unavailable`, `not_needed` for empty ASR) and `warnings`. The pinned batched WhisperX backend takes beam size and initial
prompt at model loading; unsupported controls are reported rather than silently discarded.

`asr_settings.py` is an ML-free shared source for the opt-in `ru-call` profile, prompt composition
and VAD validation. `PipelineConfig` and `meta/run.json.pipeline_config` keep the profile name,
original custom prompt, glossary contents, VAD onset/offset and maximum chunk duration. CLI and GUI
queue/resume use those same values. The transcribe stage composes the effective prompt; metadata
stores its full SHA-256 (plus a short preview), glossary SHA-256 and requested VAD values.
`effective_settings` records the actual prompt/thresholds/chunk duration and, when a prompt is set,
the loaded tokenizer's prompt token count/budget. Overflow is warned, not silently rewritten by us.
VAD thresholds are model-loading options, so changing them reloads the adapter's model; chunk size
is a per-transcription option. ASR cache version 4 adds these controls and retains the alignment audit.
See [profiles, validation and defaults](asr-profiles.md).

`adapters/alignment.py` validates Hugging Face CTC loading using a local subclass of the pinned
Transformers 4.39.3 loader. Complete legacy weight-norm pairs are renamed before its key inventory;
converted tensors must match exactly, and missing/unexpected/mismatched weights reject alignment.
There is no warning filter, global monkeypatch or model-cache rewrite. The torchaudio registry uses
its existing strict bundle loader. `metadata.alignment_model` records backend/name, HF commit revision
and load audit; torchaudio has no HF revision. ASR cache version 4 requests this contract on recalculation.
See [checkpoint validation and measured limits](quality-baseline.md).

### Diarization output

Contains speech intervals labeled with speaker identifiers (`Speaker_00...`).  
Real names are applied through a separate mapping layer.

### Merged segments

The "stitched" result: text + timestamps + speaker at segment (and/or word) level.

Every merged segment has exactly one speaker: `speaker_id` always matches the
`speaker_id` of each entry in its `words`. Whisper cuts segments on pauses and
punctuation rather than on who is talking, so an ASR segment can span a speaker
change; the merge stage splits such a segment at the boundary between
consecutive same-speaker word runs. Merged segments can therefore outnumber the
ASR segments they came from. Word-level speaker flips shorter than
`min_turn_duration` (`--min-turn-duration`, default `0.4`s) that sit between two
runs of the same other speaker are treated as diarization jitter and folded back
in, so a stray word can't fragment a sentence. Raise it when noisy diarization
shreds sentences; `0` splits on every word-level speaker change. The value is
recorded in `metadata.min_turn_duration`, and changing it invalidates the
merge stage's cache.

If word text is incomplete or its timings are missing/unordered, the segment is kept unsplit with
its original text and a whole-segment speaker. `alignment_warning` on the segment and
`metadata.warnings` explain the fallback. SRT never reconstructs text from an incomplete word list.

If alignment produces a segment whose finite, non-negative `end` precedes `start`, merge keeps
its text unsplit and sets `end = start`. This zero-duration fallback does not claim a reliable
duration: `alignment_warning` records the original bounds, `metadata.warnings` carries it to
exports, and the stage logs a warning count. The ASR artifact is unchanged. Missing, non-finite
or negative segment bounds still raise an error naming the segment index and bounds.

### Resume and cache identity

`pipeline/settings.py` (`CONFIG:RESUME`) is the shared CLI/GUI reader. The public runner applies
explicit overrides, then recorded settings, then `PipelineConfig` defaults. Omission and explicit
`None` differ: `None` clears nullable settings; `{}` clears names. An explicit stage list wins over
the recorded list. The saved audio-format object wins over a renamed/deleted personal profile.
Names prefer `speakers.json` (including an empty map), then `export/result.json.metadata.speakers`.
The names inferred from separated sources (`Я` and, for one-on-one, `Собеседник`) fill any missing
entries in both exports and the GUI. An empty map after diarization still suppresses stale custom names.
Malformed critical metadata is an error; broken optional derived artifacts can still be rebuilt.

`meta/run.json.source_fingerprint` contains the resolved path, size, `mtime_ns` and SHA-256 of the
original bytes. Conversion checks path/size/hash, then freshness/profile/format; a relocated source
is deliberately treated as new. Legacy conversion without this identity is invalidated once.
ASR uses `metadata.cache_version = 4`, merge uses `2` to invalidate pre-fix artifacts. These checks run
only for stages within the requested range, so opening a result or export-only runs remain cheap.

Plans in `GUI:JOB_PLANS` only read files. The runner backs up `speakers.json` immediately before
actual diarization, after cache checks; pending cancellation leaves it untouched. Automatically
restored names are cleared when labels are recomputed; an explicit caller mapping remains an override.
An empty `speakers.json` prevents an interrupted run from restoring names from a stale export;
retries preserve the nonempty backup. Explicit name overrides are persisted when export is reached.
GUI load/reload/close resolves dirty name edits before replacing the screen state. JSON/schema and
filesystem failures are shown in the relevant screen/dialog; failed name saves retain edits for retry.

### Voice identification from finished jobs

The Result screen requests voice analysis through its existing child-process boundary. `VOICE:JOB_SAMPLES`
uses solo diarization spans for automatic results. For split jobs the remote label mapping is shared
with merge, including noncontiguous raw IDs. Each source uses its own audio. Manual assignments are
intersected with the diarizer's solo regions. The isolated local voice and model-free one-on-one mode
use their transcript intervals. Overlapping speech on a different physical channel is harmless.

FFmpeg decodes 16 kHz excerpts of at most eight seconds into memory. `VOICE:CLEAN_SAMPLE` measures
20 ms frame power, trims quiet edges, and separates runs at 300 ms of silence. The floor is the
higher of −66 dBFS and 32 dB below the 90th percentile. The longest eligible run must last at
least three seconds and have at least 60% active frames. Enrollment tries up to 15 candidates to get
five usable samples and averages their normalized vectors. The pinned WeSpeaker checkpoint runs on CPU and
the recording and vectors stay local. The child returns embeddings to the Result screen, which handles
profile and job writes after user actions.

`VOICE:MATCH_NAMES` scores each speaker against references in the current team or results root. A suggestion
needs a cosine similarity of at least 0.65 and a gap of at least 0.08 over the next name when there is one.
The GUI checks that the job still has the same result artifacts when presenting and applying a suggestion.
Acceptance fills the existing name field. **Сохранить имена** persists the corrected mapping and exports.

The diarize stage also runs `DIARIZE:VOICE_PROFILES` when compatible team references are available.
It scores solo windows from the same source used by pyannote. The first pass collects strict matches
in windows of at least one second. Three seconds of strict matches establish a name within a label.
Competing known profiles or a known profile alongside at least two seconds of weak matches can split that label.
Uncovered and unfamiliar intervals keep the original label. If inputs are split by channel, the
refinement uses the diarized remote source. Model-free one-on-one continues to use channel identity.
On inference failure the stage publishes the baseline with a warning and can retry the refinement.

`DIARIZE:CALL_VOICES` pools the same strict matches both per label and across the call. Each mean
requires at least two windows totaling three seconds. All means are fixed before recovery, so later
examples can support earlier replies. A strict reply below the three-second total for its own label
is compared with a call mean that excludes that reply. The algorithm reuses the original embeddings.

`DIARIZE:SHORT_TURNS` checks missed replies against the label first, then the whole call.
For a reply from one to under three seconds the enrolled profile and the mean must agree, scoring
at least 0.57 and 0.60 respectively. The mean must score at least 0.65 when only one candidate mean
exists or the voice lacks three seconds of strict evidence in the label. From 0.65 to under one
second both floors are 0.65. Both comparisons require a lead of 0.12 over any runner-up.
Call-wide recovery can split out an individual reply. It never supplies evidence for another match
or extends a match into adjacent ambiguous speech. Saved profiles stay unchanged. Suggestions use
the minimum strict score for locally established names and the minimum recovered profile score
for names proposed only through the call-wide check.

`DIARIZE:RECHECK` examines remaining misses of at least one second in a label with a single
confirmed identity and at least three strict examples. The saved references and frozen call means
must agree with that identity, each winning by at least 0.12 when another candidate exists.

- From three seconds, require 0.57 against the profile and 0.65 against both means and each
  of at least three individual strict examples from the label.
- Below three seconds, require 0.50 against the profile and 0.60 against both means. Encode the
  central 80% of the decoded PCM only if a second remains. This center needs the same winner and
  margin, a profile score of at least 0.50 and both means at 0.65 or higher. Require either 0.57
  against the profile in the center or 0.65 against both means on the complete reply.

`DIARIZE:NEIGHBOR` only produces listening hints for remaining one-to-three-second misses.
Both immediate neighbors must be strict matches of the same confirmed speaker in the same label,
with gaps of at most three seconds and no intervening overlap or other label. Require the same
winner and margins, at least 0.50 against the profile and both means, and at least 0.60 against
either the profile or both means. Hints never contribute to splits, votes or label-wide names.
Within one continuous turn, interpolation can still locate a change between **different** voices.

`DIARIZE:STABILITY` checks remaining solo windows of at least one second, excluding strict
matches, already allocated intervals and neighbor hints. It fixes one candidate from the saved
profiles and uses the original strict examples throughout. Each automatic test requires a lead
of 0.12 against competing profiles and means. The two means are the label and call means.

- If the window contains at least 300 ms of silence, including at the edges, require 0.40
  against the profile and 0.60 against both means. `VOICE:EXCERPT` keeps the longest usable
  continuous run of at least one second. Both that run and its central second need 0.57 against
  the profile and 0.65 against both means. The run must also match three strict label examples
  at 0.65. Only the run can be reassigned. Separate runs are never concatenated.
- Otherwise a reply under three seconds needs 0.50 against the profile and 0.65 against
  the call mean and the candidate's label mean when available. Require 0.65 against three
  call examples and the mean of each chronological half of the examples. A second route
  requires both means and two label examples at 0.65, plus 0.50 against the profile and
  0.60 against both means on the middle 90%.
- Without a long pause, another option at any length requires agreement of the full window,
  middle 90% and middle 80%. All three need 0.55 against the profile and 0.60 against both
  means. At least one profile score must reach 0.57. Each view must retain a second of audio.

Repeat the acoustic decision after trimming 20 ms from the left, right, both, then 40 ms
from both. All four must support the same person. When isolating speech, each run must overlap
the original selection by at least one second. Failed repeats become `boundary` hints.
An `acoustic` hint requires 0.50 against the profile (lead 0.08), 0.55 against both means
(lead 0.12) and three label examples at 0.50. Also require either a profile score of 0.55
with all leads at 0.20 or agreement on the middle 90% at 0.50/0.55 with leads of 0.12.

`DIARIZE:GUARD` stores the pre-check turn in `voice_base` on its first piece and null on
subsequent pieces. `MERGE:VOICE_PROPOSALS` restores this timeline for normal phrase alignment
and preserves existing remote speaker numbers. `VOICE:VERIFIED` then applies each new interval
only to a single unambiguous range of timed words on the original speaker and channel.
Require an exact token sequence, ordered valid timestamps, no alignment warning and at least
half of each selected word inside the interval with its midpoint in `[start, end)`.
Only applied ranges reach `voice_suggestions.verified`. An unsafe range keeps its previous
speaker and becomes an `alignment` hint.

The optional `voice_refinement.review` list becomes `voice_suggestions.review` with merged IDs
and the remote channel in separated mode. `GUI:VOICE_REVIEW` explains each hint and applies
the same word checks. A confirmation reuses a saved speaker on the same source
or creates an unused ID, writes a manual revision and refreshes exports. The screen checks
the current transcript, job names and profile references again under the job lock. Unaligned
phrases can be opened in the manual editor. Dismissing a hint leaves all artifacts untouched.

Diarization records a digest of its compatible references and the refinement version for cache checks.
Merge stores name suggestions for the actual speaker IDs it assigned to transcript words. The Result
screen offers these suggestions for confirmation when the team reference set still matches. Profile
changes can invalidate diarization when that stage is in the requested run range.

### Merged JSON example

```json
{
  "stage": "merge",
  "segments": [
    {
      "start": 0.0,
      "end": 5.0,
      "speaker_id": "Speaker_00",
      "text": "Hello world",
      "words": [
        {"start": 0.0, "end": 0.5, "word": "Hello", "speaker_id": "Speaker_00"},
        {"start": 0.5, "end": 1.0, "word": "world", "speaker_id": "Speaker_00"}
      ]
    }
  ],
  "num_segments": 1,
  "metadata": {
    "asr_params": {
      "model": "large-v3",
      "compute_type": "float16",
      "beam_size": 5,
      "temperature": 0.0
    },
    "audio_profile": "raw"
  }
}
```

**Algorithm:** Each word is assigned the diarization speaker with maximum time
overlap; the segment is then split into consecutive same-speaker word runs, one
output segment per run. A segment with no word timestamps is matched as a whole
and emitted unsplit.

**Edge cases:**
- No diarization data: defaults to "Speaker_00"
- Gaps in diarization: uses closest segment by time
- Overlapping speakers: chooses speaker with most overlap

**Important:** Speaker names are identifiers only.  
Name mapping is a separate layer on top.

---

## 5. Audio Profiles

Audio profiles apply FFmpeg filters during conversion. Every profile writes the
standard mono `audio/normalized.wav` used in the default `mixed` mode.
The explicit `me-others` mode consumes separate channel files instead; the stage sequence stays the same.

| Profile | Filters Applied | Use Case |
|---------|-----------------|----------|
| `raw` | None | Default behavior, no preprocessing |
| `voice-call` | Bandpass filter (300Hz-7kHz) + mild EQ boost at 3kHz | Phone call recordings, VoIP |
| `denoise-light` | afftdn noise reduction | Noisy recordings with background noise |
| `split-stereo` | Writes the standard mono downmix and `normalized_left.wav`/`normalized_right.wav` | Extra channel artifacts in default `mixed` mode; independent inputs when `channel_mode=me-others` |

### Me / others channel mode

`channel_mode=me-others` uses either `channel_source=stereo` (one stereo stream, local microphone
in `my_channel=left|right`) or `channel_source=tracks` (separate one-based `my_track`/`others_track`
audio-stream ordinals). Track numbers exclude video streams, and each voice track may be mono or stereo.
Convert probes the input before model work and rejects unavailable or duplicate voice selections.
Track mode maps the selected streams explicitly into the existing internal L/R artifact slots, using
`my_channel` only as a slot assignment. Each stream is independently downmixed and filtered.
`mix_track>0` explicitly selects playback audio; 0 mixes only the two selected voice tracks. Playback
never enters ASR or diarization. FFmpeg `copyts`/`start_at_zero` and `aresample=async=1:first_pts=0`
retain a shared container timeline, adding leading silence to delayed tracks. No pauses are trimmed.

Transcribe reuses one ASR adapter across two independent calls, then writes `asr/transcript.json` with
`channels.left`/`channels.right` (each original ASR result, including language, words, warnings and
input path), plus chronological combined segments carrying `channel`. Word `segment_index` values
in the combined view point at combined segments; per-channel results retain their original ownership.
Track-mode results also record `source_track` on channel results, combined segments/words and merged/
exported segments/words. `channel` remains the internal artifact slot; `source_track` is the real input ordinal.

Diarize receives only the opposite channel; speaker limits count other participants, excluding the
local voice. With `one_on_one=true`, the same stage writes an explicit `metadata.model_free=true`
marker and never checks HF credentials or creates a diarization adapter. The `asr` doctor profile
therefore covers one-on-one requirements; group mode needs the `full` profile.

Merge applies the existing text-preserving speaker assignment separately to each channel, reserves
`Speaker_00` for the local voice, and maps remote speakers to `Speaker_01` and above. It uses aligned
word timestamps to split recognition chunks across long pauses or replies starting in a gap on the
other source, then stably sorts the resulting turns by start. Chunks without reliable alignment keep
their text and bounds. One-on-one uses `Speaker_01` for all remote speech. Overlapping intervals are retained;
split SRT cues are sorted by start as well. Defaults name the local voice `Я`, and the single remote
voice `Собеседник`; user mappings can override both. A restart of a one-on-one job with unchanged
channel settings needs no HF token and retains its names. Restart from conversion to change the sources;
restart from merge to rebuild turns from existing ASR. Ordinary stereo and microphone echo are not separated.

All channel/track choices are recorded for CLI/GUI resume. Mode/channel/track changes require restarting from
convert, which can reuse unchanged WAVs and ASR while recording the new layout. Cache checks
distinguish mixed, channel diarization and model-free results. Archive lookup uses the selected
channel suffix and never falls back to the mono mix, including portable named jobs after WAV cleanup.
Track archives use the original one-based audio ordinal (`_track_1`, `_track_2`, etc.), even when
the internal L/R slots are swapped. The mapping is recorded in `meta/run.json` as
`config.archive_tracks` and survives job renames. Older track archives retain their L/R filenames
and can be reused until conversion is run again. Stereo archives use `_left` and `_right`.

In separated mode, `save_mix=false` skips the working and archive mix for both L/R and track
sources. The two voice files are sufficient for conversion to count as complete and for ASR and
remote diarization to run again. Voice retention and format still follow the job's storage settings.
The GUI restores the choice when resuming and lets users change it by restarting conversion.
Without the saved mix the combined player in the result screen is unavailable.

On **Новое задание**, the file preview reads only the current file's metadata via FFprobe, without
blocking the GUI or decoding the whole recording. Its track numbers match conversion's audio-only
ordinals. A missing or failed preview does not change the queued run.

### Audio storage formats

Profiles decide *what the pipeline processes*; storage formats
(`src/diarrhizer/audio_formats.py`, `--audio-format`) decide *what the job keeps*.
Processing always uses the lossless working WAV. A format other than `wav` makes
convert also write an archive copy, `audio/archive.<ext>` (plus
`archive_left/right.<ext>` for L/R or `archive_track_<number>.<ext>` for separate tracks;
with `save_mix=false` only the
two channel copies are written). Each copy is encoded from the
original input with the format's codec, `-q:a` or `-b:a`, sample rate, channel
count and extra args, with `-vn`, and gets the same profile filters as the WAV.
Formats with `keep_wav: false` drop the working WAV(s) once the job completes.

Lifecycle and cache rules:

* **Deletion happens in a finalize hook.** The runner calls each stage's
  optional `finalize(job)` once a run reaches the last stage.
  `ConvertStage.finalize` deletes a WAV only if its archive exists. A run cut
  short with `--to-stage` keeps the WAV for the stages still to come.
* **Downstream decoding.** Transcribe and diarize decode `find_job_audio()`: the
  WAV while it exists, otherwise the archive. Their cache staleness stays keyed
  on the WAV path, and a missing input is never "newer", so dropping the WAV
  never invalidates ASR or diarization.
* **Convert's cache** follows what `meta/run.json` recorded in
  `config.audio_format`: the archive is an expected output, and the WAV only
  while the format keeps it. A different encoding or `keep_wav` makes convert
  re-run. Jobs from before formats existed count as `wav`.
* **Changing only the storage** re-encodes the archive without touching the WAV,
  as long as the source file and `audio_profile` are unchanged. A WAV that
  exists is reused as is (same mtime). A WAV that was already dropped stays
  dropped. Either way ASR and diarization stay cached. A newer source, a
  profile change, `--force`, or restoring a dropped WAV with `keep_wav: true`
  rewrites the WAV, and the later stages re-run.
* **Cleanup of old files.** Once the new files are written, convert deletes
  `normalized*.wav` / `archive*.*` files that the new outputs no longer
  include, e.g. `archive.mp3` after switching to Opus.

User profiles and the default name are stored in `audio_formats.json` at the
repo root (`DIARRHIZER_AUDIO_FORMATS_FILE` overrides the path). CLI and GUI share
this file. Built-in names (`wav`, `flac`, `mp3-q5`, `opus-24k`) are read-only.
There is no AAC preset because diarization's torchaudio fallback (libsndfile)
cannot decode M4A on Windows. FLAC is pinned to `-sample_fmt s16`: from a
float-decoded source (mp3/aac), ffmpeg otherwise writes 24-bit FLAC, which
ended up larger than the WAV.

---

## 6. ASR Parameter Persistence

All ASR parameters are saved in `asr/transcript.json` under `metadata` to enable experiment comparison:

```json
{
  "metadata": {
    "model": "large-v3",
    "compute_type": "float16",
    "beam_size": 5,
    "temperature": 0.0,
    "condition_on_previous_text": true,
    "vad_filter": true,
    "vad_min_silence_ms": 1000
  }
}
```

---

## 7. Environment Diagnostics (`doctor`)

The Windows dependency stack is sensitive:

- torch / torchaudio version alignment (CPU vs CUDA builds),
- **cuDNN major version** — WhisperX 3.3.1 requires ctranslate2<4.5.0 (cuDNN 8), while torch >=2.4.0+cu124 ships cuDNN 9. This mismatch causes `Could not locate cudnn_ops_infer64_8.dll` at transcribe time even though `torch.cuda.is_available()` returns `True`. See [troubleshooting](troubleshooting.md#cuDNN-dll-mismatch-ctranslate2-vs-torch-cuda).
- FFmpeg availability in `PATH`,
- Hugging Face token (gated models),
- potential torchcodec ↔ FFmpeg / torch compatibility issues.

Therefore, a `doctor` command is provided to verify these conditions before running heavy processing.

### Doctor Checks (Implemented)

The [`doctor`](../src/diarrhizer/diagnostics/doctor.py) command performs these checks:

1. **Python version** — verifies Python 3.11 or 3.12 (whisperx 3.3.1 declares `Requires-Python <3.13`, torch 2.3.1 has no wheels past 3.12)
2. **FFmpeg** — checks availability via `DIARRHIZER_FFMPEG_PATH` or PATH
3. **PyTorch/Torchaudio** — verifies installation and reports version and CUDA status
4. **CUDA** — checks GPU availability via `torch.cuda.is_available()`
5. **cuDNN** — looks for cuDNN 8 DLLs required by WhisperX/CTranslate2 (skipped on CPU-only)
6. **torchcodec** — optional fast decoder; a failure is a `WARN` and does not fail the run (`OPTIONAL_CHECKS`)
7. **Critical imports** — whisperx / speechbrain / pyannote / transformers
8. **Hugging Face token** — verifies `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` (CLI and GUI load a local `.env`)
9. **Summarization** — in `OPTIONAL_CHECKS` (an add-on: a problem is a `WARN`): `summary_templates.json` / `summary_providers.json` parse, every CLI provider's command is on `PATH`, every API provider's key variable is set. Whether a CLI is signed in is not checked - that would cost a model request (the GUI's "Проверить" does it on demand).

Besides `doctor`, the pipeline itself checks the token up front: `DiarizeStage.preflight()` runs before
any stage, so a run that will have to diarize without a token fails in seconds instead of after the
transcription. Cached diarization (e.g. `--from-stage export`) needs no token.

Run with:
```powershell
python -m diarrhizer doctor
```

### Troubleshooting

#### Diarization Issues

If diarization fails with audio decoding errors (torchcodec/FFmpeg compatibility issues on Windows), the adapter will automatically attempt a **fallback approach**:

1. First, it tries the default WhisperX audio loading
2. If that fails with a decoder/audio/FFmpeg/codec error, it falls back to using `torchaudio` to load the audio file directly
3. The fallback loads the waveform into memory, converts to mono if needed, resamples to 16kHz, and passes the preloaded waveform to the diarization model

This fallback is logged with a warning message. If diarization still fails after the fallback attempt, an error is raised with details about the failure.

To avoid this issue, ensure:
- FFmpeg is properly installed and in PATH
- torch and torchaudio versions are compatible
- Consider using `--device cpu` if GPU drivers are causing issues

---

## 8. CLI Commands

### `doctor`

```powershell
python -m diarrhizer doctor
```

Runs environment diagnostics. See [Section 7](#7-environment-diagnostics-doctor) for details.

### `run`

```powershell
python -m diarrhizer run "<path>" --out "./out" --min-speakers 2 --max-speakers 6 --lang ru --device cuda
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | positional, 0..n | — | Media file(s) and/or folder(s) (a folder adds the media files directly inside it). Several inputs run as a batch: one job per file, a failed file does not stop the rest, exit code 1 if any failed. Optional when `--job-dir` resumes a job that already recorded its input (at most one input with `--job-dir`) |
| `--out` | string | `./out` | Output directory (ignored when `--job-dir` is given) |
| `--job-dir` | string | — | Resume an existing job directory instead of starting a new one, e.g. `out/meeting_20260101_120000` |
| `--min-speakers` | int | `1` | Minimum number of speakers |
| `--max-speakers` | int | `10` | Maximum number of speakers |
| `--min-turn-duration` | float | `0.4` | Shortest speaker turn (s) split out on its own |
| `--lang` | string | `"auto"` | Language code or `"auto"` for detection |
| `--device` | choice | `"cuda"` | Device: `cuda` or `cpu` |
| `--asr-model` | string | `"large-v3"` | WhisperX model (or HF repo); use a smaller size (e.g. `base`) for faster/cheaper runs |
| `--asr-compute-type` | string | auto | Compute type: `float16`, `int8_float16`, `int8` |
| `--asr-beam-size` | int | `5` | Decoding beam size |
| `--asr-temperature` | float | `0.0` | Decoding temperature |
| `--asr-condition-on-previous-text` | string | `"true"` | previous text conditioning (true/false) |
| `--asr-initial-prompt-file` | string | — | Path to prompt/glossary file |
| `--asr-hotwords-file` | string | — | Path to hotwords file (not yet implemented) |
| `--asr-vad-filter` | string | `"true"` | Enable VAD filtering (true/false) |
| `--asr-vad-min-silence-ms` | int | `1000` | VAD minimum silence (ms) |
| `--audio-profile` | choice | `"raw"` | Audio preprocessing |
| `--audio-format` | string | default profile in `audio_formats.json`, else `"wav"` | Storage format of the job's audio (see [Audio storage formats](#audio-storage-formats)) |
| `--keep-wav` | string | — (format's own setting) | Keep the working WAV after the job completes (true/false) |
| `--force-stage` | choice | — | Force recompute specific stage |
| `--from-stage` | choice | — | Start at this stage, skipping earlier ones entirely (their outputs must already be on disk) |
| `--to-stage` | choice | — | Stop after this stage, skipping later ones entirely |

> **Note:** Pipeline runs: convert → transcribe → diarize → merge → export.
> `--from-stage`/`--to-stage` select a sub-range of that order (choices: `convert`, `transcribe`, `diarize`, `merge`, `export`); stages outside the range are skipped entirely (not even cache-checked), while stages inside it keep the normal cache behavior instead of being unconditionally recomputed. Combine with `--job-dir` to resume a job partway through - e.g. `--job-dir out/meeting_20260101_120000 --from-stage export` re-exports without recomputing ASR/diarization.

**Example:**

```powershell
python -m diarrhizer run "meeting.mp4" `
  --out ".\out" `
  --min-speakers 2 --max-speakers 3 `
  --lang ru `
  --device cuda `
  --asr-model "koekaverna/faster-whisper-podlodka-turbo" `
  --asr-compute-type float16 `
  --asr-beam-size 5 `
  --asr-condition-on-previous-text false `
  --asr-initial-prompt-file ".\glossaries\default_ru.txt" `
  --audio-profile voice-call
```

### `summarize`

```powershell
python -m diarrhizer summarize "<job folder or its export/result.md>" --template "Протокол встречи" --provider ChatGPT --print
python -m diarrhizer summarize --list
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `job` | positional, optional | — | Job folder, or its `export/result.md`. Required unless `--list` |
| `--template` | string | the default template | Template name (`--list` shows them) |
| `--provider` | string | the default provider | Provider name from `summary_providers.json`; with none configured the error says where to add one |
| `--note` | string | — | Your text for this run: it goes where the template has `{{note}}`; a template without it gets the note before the transcript, with a warning. Not together with `--note-file` |
| `--note-file` | path | — | The same, read from a text file (UTF-8, or UTF-16 with a BOM) |
| `--print` | flag | off | Also print the summary (it is always stored under the job's `summary/`) |
| `--list` | flag | off | List templates and providers and exit |
| `--list-wildcards` | flag | off | List the `{{wildcards}}` a template may use, with descriptions, and exit (no job needed) |

Exit code 1 for a missing job/result or note file, an unknown template, provider or wildcard, or a provider
failure (2 for `--note` together with `--note-file`). See [Summaries](#summaries) below.

### `chat`

```powershell
python -m diarrhizer chat "<job folder>" "<question>" [--conversation ID | --last] [--print]
python -m diarrhizer chat "<job folder>" --list | --export PATH --last | --delete ID
```

| Argument | Description |
|----------|-------------|
| `job` | Job folder or its `export/result.md` |
| `question` | The question; a new dialogue may start without one (the template's instruction is carried out) |
| `--conversation ID` / `--last` | Continue that dialogue / the most recently used one (neither: start a new one) |
| `--template`, `--note`, `--note-file`, `--title` | New dialogue only; the note is fixed for the dialogue |
| `--provider`, `--model` | The provider for this turn (default: the dialogue's last one) / its model |
| `--no-session` | Do not keep a Codex CLI session; send the whole dialogue each turn |
| `--drop-turns N`, `--window START-END` | Take a way out of a "context too long" error: leave N more of the oldest turns out from now on / keep only that part of the transcript (`HH:MM:SS`, `MM:SS` or seconds) |
| `--print` | Also print the answer |
| `--list`, `--export PATH` (`-` = stdout), `--delete ID` | List / write as Markdown (after the question if one is asked) / remove |

Exit code 1 for a missing job/result/dialogue, an unknown template, provider or wildcard, a missing question or a
provider failure. See [Summaries](#summaries) below.

---

## Summaries

A summary of a finished job's transcript, written by a language model. It is an **on-demand add-on, not a
pipeline stage**: it costs money or subscription quota, may run several times per job with different
templates, and has no cache to invalidate — so it lives beside the stages (`summary/` in the job folder),
not in them.

```
export/result.md ──► SUMMARY:JOB ──► ADAPTER:LLM ──► provider (CLI or HTTPS API)
(read as it is,      render_prompt:                      │
 names included)     {{wildcards}} filled in,            ▼
                     transcript / note appended   summary/<stamp>_<template>.md + .json
                     where the template has no place
```

- **Templates** (`summary/templates.py`, `CONFIG:SUMMARY_TEMPLATES`): a named prompt. Built-ins are read-only;
  user templates and the default name are stored in `summary_templates.json` (same shape of store as
  `audio_formats.json`: missing file = empty, malformed = `ValueError` naming the file).
- **Wildcards** (`summary/wildcards.py`, `CONFIG:SUMMARY_WILDCARDS` / `SUMMARY:WILDCARDS`): a template says where
  a value goes by writing `{{name}}`. The one registry `WILDCARDS` (name → description → function of a
  `PromptContext`, plus a short Russian line for the GUI) defines them; validation (`find_wildcards`), the
  `summarize --list-wildcards` listing, the error that names the valid ones and the GUI's wildcard list all read
  it, so a new wildcard is one entry there (plus a line in the README table).

  | Wildcard | Value | Source |
  |----------|-------|--------|
  | `{{transcript}}` | the transcript in `<transcript>…</transcript>` | `export/result.md` |
  | `{{note}}` | the user's text for this run; `""` when none | `summarize_job(note=…)` |
  | `{{job_name}}` | input file name without extension | `meta/run.json` `input_path`, else the folder name |
  | `{{date}}` | `YYYY-MM-DD` of the job | folder name `<stem>_<YYYYMMDD>_<HHMMSS>`, else `meta/run.json` `start_time` |
  | `{{duration}}` | `HH:MM:SS` up to the last phrase | Active transcript segments (largest `end`) |
  | `{{speakers}}` | speakers in order of appearance, comma-separated | Active transcript segments + the names in `speakers.json` (an unnamed speaker keeps `Speaker_NN`) |
  | `{{language}}` | language code | `meta/run.json` `pipeline_config.language`; for `auto` the detected one from `asr/transcript.json` |

  Syntax: `{{name}}`, spaces and tabs (not line breaks) inside the braces allowed; single braces and `{{` + a non-name (JSON) are never
  touched; `\{{` is an escaped literal `{{`. One left-to-right pass, so a value is never scanned again. Job
  facts come from what the job already records and are `""` when it is missing or malformed - never an error.
  Rules: no `{{transcript}}` → the fenced transcript is appended (templates written before wildcards are
  unchanged); a note for a template without `{{note}}` is added after the template's text (before the appended
  transcript, else at the end) and reported as a warning (logged, and returned by `summarize_job`); an unknown
  name raises `UnknownWildcardError` (a `ValueError`) naming it, its line and the valid ones, before anything is
  sent. `{{date}}` is when the job was made: the pipeline does not record when the call took place.
- **Providers** (`summary/providers.py`, `CONFIG:SUMMARY_PROVIDERS`): `codex-cli` and `claude-cli` (the vendors'
  CLIs, i.e. the user's ChatGPT / Claude subscription), `openai-api` (any OpenAI-compatible
  chat/completions endpoint) and `anthropic-api`. Stored in `summary_providers.json`, which never contains a
  secret: an API provider names an environment variable (`api_key_env`); the GUI keeps the key in the
  repo-root `.env`, like the HF token. An API provider may carry prices per million tokens (cost estimate):
  `price_input`, `price_output` and, for the prompt cache, `price_cache_read` / `price_cache_write` (they need
  `price_input`; a cache token without a price of its own is charged at `price_input`, and cache counts the
  provider did not report change nothing - the cost is then what it was before these prices existed).
- **What a provider reports** (`summary/provider_info.py`, `CONFIG:PROVIDER_INFO`): `Account`, `ModelOption`,
  `Usage`, `Limits`/`LimitWindow` - plain dataclasses with `to_dict()`/`from_dict()` (they cross the GUI's
  process queue and are stored in a summary's `.json`). A field the provider did not report stays empty; nothing
  is defaulted on its behalf. `Usage` has `input_tokens` (all of the input), `output_tokens`, `reasoning_tokens`
  and the cache's parts of the input - `cached_tokens` (read from the cache), `cache_write_tokens`,
  `uncached_input_tokens` - each `None` when not reported (not 0: "none used" and "unknown" differ); `to_dict()`
  leaves the `None` ones out, so records written before they existed read back as they were.
- **Request adapter** (`adapters/llm.py`, `ADAPTER:LLM`): sends a conversation and returns an `LLMReply` with the
  text and what the request used. `complete_chat(provider, messages)` takes `Message`s (role `system` / `user` /
  `assistant`; content a string or a list of `Block`s, a block may carry `cache=True` - a cache breakpoint; dicts
  of the same shape are accepted too); `complete(provider, prompt)` is one user message through it. Anthropic API:
  system messages go to the top-level `system`, content given as blocks is sent as text blocks, a block flagged
  `cache` gets `cache_control: {"type": "ephemeral"}`. OpenAI-compatible APIs: plain messages (a message's blocks
  run together) and nothing about caching - they cache a repeated prefix by themselves. CLIs get the whole
  conversation as one text request every time (a lone user message verbatim; a longer one with `System:` /
  `User:` / `Assistant:` ahead of each message); Codex can keep its session (`keep_session=True`, then
  `session_id=` resumes it and sends only the new messages), Claude Code is sent the whole history. `LLMReply`
  carries `session_id`, `context_mode` (`cli-session` / `full-history`), `context_chars` and `cache_available`.
  What was tested and what is only from documentation: [cli-sessions.md](cli-sessions.md).
  CLIs get the prompt on stdin (no argv length or quoting limits) and run in an
  empty temporary folder, with the API-key variables that would switch the billing removed and with flags that
  skip the user's own tool setup (retried without them if the installed version rejects a flag); a timeout kills
  the whole process tree. Codex runs with `--json` (tokens from `turn.completed`), Claude with
  `--output-format stream-json` (the result event: reply, tokens, an estimated `total_cost_usd`; the last
  `rate_limit_event`: status, utilization, reset). APIs are one non-streaming `urllib` POST; usage comes from the
  reply - Anthropic and Claude Code report the input as three counters (uncached, cache read, cache creation: all
  input), OpenAI and Codex count the cached tokens inside the input total (the uncached part is what is left) - the
  cost from the provider (OpenRouter) or the provider's prices. The key is read at call time and
  never put into an error message. No SDK dependency.
- **Account adapter** (`adapters/llm_accounts.py`, `ADAPTER:LLM_ACCOUNTS`): signing in and out, the model list
  and the plan's limits of a subscription provider - through the vendors' own interfaces, never through tokens
  of ours. OpenAI documents `codex app-server` (JSON-RPC lines on stdio) as the way to embed Codex with ChatGPT
  sign-in: `account/read`, `account/login/start` (returns OpenAI's sign-in address; completion arrives as a
  notification), `account/login/cancel`, `account/logout`, `model/list`, `account/rateLimits/read`. Anthropic
  does not allow other applications to offer a Claude.ai sign-in or to collect, store or relay its credentials
  (*"sign-in to a Claude account must complete through Anthropic's own flow"*), so for Claude the adapter only
  starts the unmodified `claude auth login --claudeai` (it opens the browser itself), reads `claude auth status
  --json`, and gets the model list from the stream-json control protocol's `initialize` request (answered
  without a model request). Claude has no limits query: `read_limits` sends a one-word request and returns the
  status that came with the reply. API providers: `GET <endpoint>/models`.
- **Service** (`summary/service.py`, `SUMMARY:JOB`): reads `export/result.md`, builds the prompt
  (`summarize_job(…, note=None)`; the template's prompt is stored as written, with the user's fields
  `{"note": …}` and the `wildcards_used`; entries of older summaries list those two empty), asks the
  provider, and stores the reply atomically only after it arrived (a failed or cancelled request leaves
  nothing behind). Earlier summaries are never overwritten. The summary's `.json` also records the model that
  answered, the usage, the cost (with a note on where the figure comes from - an estimate is not a bill) and the
  limits; for Codex the limits are read right after the request (best effort, a failure is only logged).
- **Dialogue** (`summary/chat.py`, `SUMMARY:CHAT`; `wildcards.render_prompt_blocks`, `SUMMARY:WILDCARD_BLOCKS`):
  a summary generalised to many questions. `chat/<id>.json` in the job folder (beside `summary/`, atomic writes,
  any number per job) holds the title, template name, provider, the note (fixed at creation), the **prefix** and
  the turns. The prefix is one system message built at creation - the template's prompt with its wildcards filled
  in, cut at the transcript into blocks, the transcript block flagged as the cache breakpoint - and stored, never
  rebuilt: every turn sends *prefix, earlier turns, new question* through `complete_chat`, so the prefix is
  byte-for-byte the same on every turn of the dialogue (tested), even if the template or `result.md` changes
  later. All wildcards are resolved once at creation (nothing in the prefix changes between turns); a non-empty
  `{{note}}` ahead of the transcript is allowed but warned about: the cache then works only within this dialogue.
  A turn is `question, answer, asked_at`, the provider (name, kind, model - it may change from turn to turn), the
  model that answered, `usage` (with the cache parts), `cost_usd`, and the `context_mode` / `context_chars` /
  `cache_available` of the reply (CLI session or whole history). A Codex session is kept and resumed only while it
  has seen every turn (`session_turns`); after another provider answered, the history goes whole into a new one.
  A failed request adds no turn. A per-job OS lock spans read/request/write. **Long contexts:**
  the shared [context budget](llm-context.md) includes all rendered messages, framing and response reserve.
  Summary and chat compare it with optional `Provider.context_tokens` before sending. Unknown limits
  remain advisory. Over a configured limit, `ask` raises `ContextTooLong` (nothing sent, nothing stored) whose
  `check.options` are: `window` (the beginning of the transcript, as much as fits, cut at a timestamp), `drop_turns`
  (the fewest oldest turns that make it fit, the transcript stays) and `switch_model`; taking one is asking again
  with `window=(start, end)` / `drop_turns=n`. A window is applied to the stored prefix's transcript block (so the
  cache restarts from a new prefix), omitted turns stay stored; both are kept in the dialogue
  (`window`, `omitted_turns`), written into every later turn's `truncation` and shown in the GUI - never silent. A
  dialogue with something cut out keeps no CLI session (the session would still hold what was cut).
  `check_context` gives the verdict without sending; `conversation_totals` the dialogue's sums. Export to Markdown: `export_markdown` / `export_conversation`. `summarize_job` uses the same budget; the first turn of a dialogue with an empty question is the "summary".
- **Not implemented:** automatic chunking of oversized transcripts and streaming responses. Chat follow-ups are implemented.

GUI: the **Работа с языковой моделью** screen (`screens/summary_settings_screen.py`, `GUI:SUMMARY_SETTINGS`) edits both
stores. A subscription provider there has an account box (`screens/account_panel.py`, `GUI:ACCOUNT_PANEL`):
the signed-in account and one button that signs in, cancels a sign-in or signs out, plus the plan's limits;
the model field is a list the provider fills (`screens/model_combo.py`) that still accepts a typed id. The
Result screen's **Саммаризация…** opens `screens/summary_dialog.py` (`GUI:SUMMARY_DIALOG`), which shows what
each request used - and the note it was made with. The dialog has a multi-line **Заметка** field (empty on every
open, never remembered; passed through `run_summary_task(…, note)` to `summarize_job`) and a warning beside it
when the chosen template has no `{{note}}`. The template editor (`TemplatesTab`) builds its list of wildcard
buttons from `WILDCARDS` (the name and `description_ru` of each entry - no list of its own), tints the
wildcards of the prompt with extra selections, refuses to save an unknown one (it selects the first) and only
warns about a missing `{{transcript}}`. **Показать запрос** (dialog) / **Показать собранный запрос…** (editor)
open `screens/prompt_preview_dialog.py` (`GUI:PROMPT_PREVIEW`), which shows
`service.preview_prompt()` - the same code a run uses - for a job and a note; the editor picks the job from the
results folder of the GUI settings (`app/out_dir`). Everything that talks to a provider - a summary, a check, a
sign-in, a model query - runs in
a child process (`llm_worker.py` + `child_tasks.run_summary_task` / `run_provider_check_task` /
`run_account_task`; a sign-in reports the address to open as an event), so it can be cancelled together with
whatever the CLI started. The dialogue screen (`screens/chat_dialog.py`, `GUI:CHAT_DIALOG`, opened from the Result
screen's **Диалог с моделью…**) works on `summary/chat.py`: the job's dialogues, the turns, templates as quick questions,
the context in view (size, limit, how the provider handles it), per-turn and total statistics, and, on a context that
is too long, a panel with one button per option; `run_chat_task` runs `chat.ask` in the child process. The Russian wording
of the dialogue is `chat_text.py`. The provider form has fields for the cache prices and the context window. The Russian wording of usage, cost and limits is `provider_text.py`, that of the
wildcard checks `wildcard_text.py`.

---

## 9. Extensibility (Future Growth)

The architecture is designed to allow extensions without breaking the core:

### New stages

- volume normalization, noise reduction
- text post-processing (punctuation/formatting)
- action items extraction as a stage (summaries exist, but as an on-demand add-on — see [Summaries](#summaries))

### New export formats

- HTML, DOCX, VTT (SRT exists - see `ExportStage.EXPORTERS`)
- integration with note-taking systems

### GUI

- The GUI layer must call the same `pipeline runner` and operate on the same artifacts.
- The GUI must not contain processing logic — only UX.

How the GUI runs things (`src/diarrhizer_gui/`):

- **Child processes.** Every pipeline job runs in a spawned child process
  (`child_process.py` + `child_tasks.py`, wrapped by `pipeline_worker.py`). Progress comes back as
  the runner's log records over a multiprocessing queue. The GUI process never imports
  torch/whisperx: "Остановить" kills the job at once (stages write atomically, so finished stages
  survive and the job can be resumed), a native CUDA/cuDNN crash is reported instead of closing the
  window, and all memory/VRAM is returned after each job.
- **Environment probe.** The doctor checks also run in a child process, once at startup
  (`environment.py`); New Job/Settings/Models read CUDA availability from it, and the Doctor screen
  and its sidebar badge show the results. The window opens immediately instead of waiting for the
  ML imports.
- **Queue.** New Job emits one run per file; History ("Продолжить", "Перезапустить этап") and Result
  ("Пересчитать спикеров") emit runs for existing job folders. `main_window.py` executes them one at a time
  (`job_queue.py`); the Monitor screen ("Выполнение") is a sidebar item showing the batch.
- **In-process work** is limited to cheap, pure steps: scanning job folders and re-exporting with
  new speaker names (`ExportStage` only, milliseconds).
- **Model calls** (a summary, a provider check) and provider **account actions** (sign-in, models, limits) also
  run in a child process (`llm_worker.py`): a request takes seconds to minutes, a sign-in waits for the user,
  and cancelling must kill the subscription CLI's own processes too (which frees its local sign-in port).

---

## 10. Implicit Quality Requirements

Offline quality tooling lives in `tools/`; no product stage imports it. Duration-based DER uses raw
`diar/diarization.json` before merge, independent reference RTTM and explicit UEM. This preserves
overlapping tracks that single-speaker export segments cannot represent. The corpus runner executes
`convert → diarize` with declared speaker bounds, without ASR or reference-derived speaker counts.
See [DER protocol and overlap breakdown](diarization-quality.md); product schemas/caches are unchanged.

`benchmark_resources.py` supplies shared ASR/DER resource measurement. Its optional `bench` extra
queries process-tree native RAM/CPU and physical-device NVML memory; reported scopes distinguish
application RSS, Windows private commit, system RAM and GPU-wide occupancy. It records sampling
coverage and keeps telemetry failure separate from workload results. See [performance protocol](benchmark-performance.md).

- Every stage must log:
  - input/output artifact paths,
  - key parameters,
  - execution duration.
- Errors must be actionable and explanatory:
  - "FFmpeg not found"
  - "HF token missing"
  - "CUDA not available"
  - dependency conflicts, etc.

---

## 11. Project Structure

```
src/diarrhizer/
├── cli.py                  # CLI entry point (doctor, run, summarize, chat, recover)
├── artifacts.py            # Versioned envelopes, OS write locks and recoverable bundles
├── env_file.py             # Shared configuration paths and .env I/O
├── diagnostics/
│   └── doctor.py           # Environment diagnostics
├── summary/                # Summaries of a finished job (stdlib only)
│   ├── context_budget.py   # Full rendered request, framing and response reserve
│   ├── chat.py             # Persisted multi-turn dialogues
│   ├── wildcards.py        # Rendering shared prompt placeholders
│   ├── templates.py        # Prompt templates + their JSON store
│   ├── providers.py        # Model providers + their JSON store
│   ├── provider_info.py    # What a provider reports: account, models, usage, limits
│   ├── store_file.py       # Reading the two JSON stores
│   └── service.py          # result.md + template + provider -> summary/ files
├── pipeline/
│   ├── runner.py           # Pipeline orchestration
│   ├── settings.py         # Recorded settings, CLI/GUI resume and explicit overrides
│   └── stages/             # Individual processing stages
│       ├── convert.py      # FFmpeg normalization
│       ├── transcribe.py   # WhisperX ASR + alignment
│       ├── diarize.py      # Speaker diarization (pyannote)
│       ├── merge.py        # Merge ASR with speaker labels
│       └── export.py       # Export to MD/TXT/SRT/JSON
├── adapters/               # External library wrappers
│   ├── alignment.py        # Validated alignment checkpoint loading and model provenance
│   ├── ffmpeg.py
│   ├── llm.py              # One request to a summary provider: codex/claude CLIs, OpenAI/Anthropic HTTP APIs
│   ├── llm_accounts.py     # Sign-in, account, model list and limits of a provider (vendors' own interfaces)
│   └── whisperx.py
├── media.py                # Media extensions, folder expansion for batch input
└── export/                 # Export formatters
    ├── turns.py            # Speaker turns + speaking time (md/txt/GUI)
    ├── markdown_export.py  # Markdown exporter
    ├── text_export.py      # Plain-text exporter
    ├── srt_export.py       # SRT subtitles
    └── json_export.py      # JSON exporter

src/diarrhizer_gui/
├── app.py                  # Entry point (python -m diarrhizer_gui.app)
├── main_window.py          # Navigation + job queue execution
├── job_queue.py            # Queue bookkeeping (pure Python)
├── pipeline_worker.py      # One job in a child process -> Qt signals
├── child_process.py        # Spawned process watched by a QTimer
├── llm_worker.py           # One model call / account action in a child process -> Qt signals
├── child_tasks.py          # Child entry points (pipeline, doctor, summary, provider check, account) - Qt-free
├── provider_text.py        # Russian wording of accounts, usage, cost and limits
├── environment.py          # Background doctor checks shared by the screens
├── job_scan.py             # History scan, resume / restart-stage / re-diarize plans
└── screens/                # New Job, Monitor, History (+ restart_dialog), Result, Models, Doctor, Settings,
                            # Summarization (+ account_panel, model_combo, summary_dialog)
```

## Versioned artifacts and recovery

See [artifact contracts](artifact-contracts.md) for schema envelopes, provenance, job locks, manifests,
journals and `diarrhizer recover`. [Development](development.md) describes installed-wheel configuration,
doctor profiles and the Windows checks. [Context budgets](llm-context.md) are shared by summary/chat and UI.
