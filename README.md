# Diarrhizer 2.25

By MRIMSH

A local (on-prem) Windows tool for processing call recordings:
input audio/video file → FFmpeg → WhisperX (ASR + alignment) → speaker diarization (pyannote via WhisperX) → export (`.md/.txt/.srt/.json`).

Two front ends share one pipeline: a desktop GUI (`python -m diarrhizer_gui.app`, see [GUI](#gui))
and a CLI (`python -m diarrhizer run …`).

**2.25** is the shared application version for the CLI, desktop GUI and Windows launcher.
Check it with `python -m diarrhizer --version`; the GUI shows it in the window title and sidebar.
Click the sidebar version to browse the local release notes. The launcher checks for updates at
startup and hourly, highlights newer versions, and can show the commit message for the version on main.
The launcher downloads the current GitHub `main` application when setting up or updating an environment;
the downloaded application's version can differ from the launcher's own build version.
The standalone exe can also update itself with **Обновить лаунчер…**, using the latest stable GitHub
Release asset, verified before restart with a backup and rollback on failed startup.
Every new commit increments the minor component (`2.0 → 2.1 → 2.2`); see the
[version policy](AGENTS.md#version-policy-must-follow) and [changelog](CHANGELOG.md).
The published [2.0 release notes](CHANGELOG.md#20--2026-11-06) remain available.

The direction for 2.x is an increasingly autonomous tool for logging calls and producing useful
artifacts: transcripts, summaries, decisions and follow-up tasks. One planned direction is a separate
agent that joins calls and runs capture, transcription, diarization and summarization itself, with
optional skills for actions such as posting to a chat or preparing and executing task-tracker API
requests. These are development goals; the 2.0 application processes supplied recordings.
See the [2.x roadmap](docs/roadmap.md).

The Windows **`Diarrhizer.exe` launcher** prepares Python, one `.venv`, CPU/CUDA dependencies,
FFmpeg, model-cache and results paths through a graphical setup wizard. It runs without an existing
Python installation or `.venv`, keeps an installation log and supports retry/repair. After setup it
opens the GUI and can create a shortcut that uses the environment without activation.
See [launcher setup, distribution and recovery](docs/launcher.md). The standalone executable is built
with `tools/build_launcher.py`; `Diarrhizer.pyw` is the source entry point for developers with Python.

---

## Current Status

| Component | Status |
|-----------|--------|
| `doctor` command | ✅ Implemented |
| `run` command | ✅ Implemented |
| Pipeline stages | ✅ Implemented |
| Adapters (FFmpeg/WhisperX/diarization) | ✅ Implemented |
| Speaker name mapping | ✅ Implemented |
| Batch processing (several files / folders) | ✅ Implemented |
| Desktop GUI (PySide6) | ✅ Implemented |
| Graphical setup / launch / recovery (standalone Windows launcher) | ✅ Implemented |
| Summaries (prompt templates + model providers) | ✅ Implemented |

---

## Features

* Input: anything FFmpeg decodes — `.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`/`.oga`/`.opus`
  (messenger voice notes), `.amr`/`.3gp` (phone call recorders), `.wma`, video (`.mp4`, `.mkv`,
  `.webm`, `.mov`, `.avi`)
* One file, several files, or whole folders per run (processed one after another)
* Audio normalization via FFmpeg (WAV mono 16 kHz) with optional preprocessing profiles
* WhisperX transcription with word-level timestamps (alignment)
* Speaker diarization (`Speaker_00`, `Speaker_01`, …) with text-to-speaker assignment
* Export:
  * Human-readable `.md/.txt`: one line per speaker turn (consecutive phrases of one person are
    joined), plus a speaking-time summary per speaker in `.md`
  * `.srt` subtitles (`Name: text` cues, long phrases split at word boundaries)
  * Structured `.json` (every segment and word with timings, for further processing)
* Caching and resuming: valid finished stages are reused; an interrupted job continues from
  the first missing stage
* Summaries of a finished job by a language model, from your own prompt templates, through a
  ChatGPT or Claude subscription or any API with a key (see [Summaries](#summaries))

### Important About Speakers

Diarization returns **speaker identifiers** (`Speaker_00...`), not real names.
You can provide real names using the `--speakers` option (see below).

### Speaker Name Mapping

You can map diarization IDs to real names using a JSON file:

```json
{
    "Speaker_00": "Ivan",
    "Speaker_01": "Maria",
    "Speaker_02": "John"
}
```

Then run with `--speakers <path_to_json>`. The mapping will be applied at export time:
- `result.md`/`result.txt`/`result.srt` will show real names instead of Speaker_XX
- `result.json` will include both `speaker_id` (original) and `speaker_name` (mapped)
- Mapping two ids to the same name merges them: diarization sometimes splits one person in two

In the GUI you don't need the file: name the speakers on the result screen (with a "▶" button to
hear each one) and the exports are rewritten immediately.

---

## Requirements

* Windows 10/11
* Python **3.11 or 3.12** (3.12 recommended). **Not 3.13+**: the pinned WhisperX 3.3.1 declares `Requires-Python <3.13` and torch 2.3.1 has no wheels for newer Pythons, so `pip` fails with `No matching distribution found for whisperx==3.3.1`. Check `python --version` — a fresh Windows install often has 3.13 as the default
* FFmpeg available in `PATH` (also important for decoding via torchcodec/pyannote on Windows)
* `setuptools<81` — WhisperX 3.3.1 depends on `pkg_resources` at runtime; setuptools 81+ removed it. This is pinned automatically via `constraints-stable.txt`.
* For diarization: Hugging Face token + acceptance of gated model terms
* (Optional) NVIDIA GPU + CUDA-compatible Torch wheels

> **GPU / cuDNN note:** WhisperX 3.3.1 requires `ctranslate2<4.5.0`, which depends on **cuDNN 8**. PyTorch `>=2.4.0+cu124` ships **cuDNN 9**, causing `Could not locate cudnn_ops_infer64_8.dll` at transcribe time. The stable GPU path uses **torch 2.3.1+cu121** (cuDNN 8). See [troubleshooting](docs/troubleshooting.md) for diagnostics.

> Internet access is usually required for the initial model download; models are cached locally afterward.

---

## Installation

### 1) Create a virtual environment

PowerShell:

```powershell
py -0p                      # lists installed Pythons - you need a 3.12 (or 3.11) entry
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version            # must say 3.12.x (or 3.11.x), not 3.13
python -m pip install -U pip
```

Using `.venv` is the recommended way to isolate dependencies. If `py -0p` has no 3.12, install it first
(`winget install Python.Python.3.12`), or let [uv](https://docs.astral.sh/uv/) fetch it:
`uv venv --python 3.12 --seed .venv`. An old `.venv` created with another Python (or whose Python was
uninstalled) must be deleted and recreated - a venv cannot be switched to another Python version.

> **Always call pip as `python -m pip`.** A bare `pip` is whichever `pip.exe` comes first on `PATH`;
> a venv made without pip (e.g. `uv venv` without `--seed`) silently falls through to the global
> Python's pip - which may be 3.13 and then fails with `No matching distribution found for
> whisperx==3.3.1` although `python --version` in the venv says 3.12. `python -m pip --version`
> must print a path inside your venv.

---

### 2) Install dependencies

> **Important:** On Windows with GPU, the `torch/torchaudio` stack must be strictly aligned by version **and** cuDNN major version. `torch.cuda.is_available() == True` does **not** guarantee that WhisperX / CTranslate2 can actually use the GPU — cuDNN 8 vs 9 DLL mismatch is a silent failure that only appears during transcription.

**CPU option (simpler, recommended first):**

```powershell
python -m pip install -c requirements/constraints-stable.txt -r requirements/base.txt -r requirements/cpu.txt
python -m pip install -c requirements/constraints-stable.txt -e .[gui]
```

**CUDA option (NVIDIA GPU, CUDA 12.1 cuDNN 8 — stable supported path):**

```powershell
python -m pip install -c requirements/constraints-stable.txt -r requirements/base.txt -r requirements/cuda-cu121.txt
python -m pip install -c requirements/constraints-stable.txt -e .[gui]
```

(`[gui]` adds PySide6 for the desktop GUI; plain `pip install -e .` is enough for the CLI.)

This installs `torch==2.3.1+cu121` which bundles cuDNN 8 — compatible with `ctranslate2==4.4.0` (required by WhisperX 3.3.1).

> **Why cu121 and not cu124?** WhisperX 3.3.1 pins `ctranslate2<4.5.0`, which requires cuDNN 8. PyTorch cu124 wheels ship cuDNN 9, causing `Could not locate cudnn_ops_infer64_8.dll`. Until WhisperX lifts the ctranslate2 upper bound, the cu121 path is the only stable GPU option.

**Verify your GPU setup after install:**

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
python -m pip show whisperx faster-whisper ctranslate2 pyannote.audio torch torchaudio
dir .venv\Lib\site-packages\torch\lib\cudnn*.dll
```

You should see `cudnn_ops_infer64_8.dll` (cuDNN 8) in the last command. If you see only `cudnn*64_9.dll` (cuDNN 9), the setup is broken — see [troubleshooting](docs/troubleshooting.md).

---

### 3) Set the HF token (for diarization)

The token is **not stored in code** and must never be committed.
Use either a Windows environment variable or a local `.env` file (ignored by git).
Both `python -m diarrhizer` and the GUI load `.env` automatically (process env wins, then cwd `.env`, then the config directory's `.env`). Editable installs use the repo root; a wheel uses `%LOCALAPPDATA%\Diarrhizer`. See [configuration paths](docs/development.md#installed-wheel-and-configuration).

Example `.env`:

```env
HF_TOKEN=hf_xxx
```

In the GUI, paste it under **Настройки → HF-токен** instead (it is written to the same `.env`).
Without a token you can still use "recognition only" (GUI) / `--to-stage transcribe` (CLI); a run
that needs diarization and has no token fails within seconds, before transcription starts.

---

## GUI

```powershell
python -m diarrhizer_gui.app
```

(or `diarrhizer-gui` after `pip install -e .[gui]`). The interface is in Russian.

* **Новое задание** — add files or whole folders (buttons or drag & drop onto the window), pick the
  mode and parameters, run. Every file becomes its own job; they run one after another. The
  parameters of the last run are remembered. Select a file to see its duration, size and audio tracks
  below the list, with the codec, sample rate and channel count of each track. Track numbers start at
  1 and skip video streams, matching the **Я / остальные** settings. One stereo track is shown as
  one audio track with two channels. Drag rows to change the processing order, or use **Вверх** /
  **Вниз** / **По имени**.
* **Выполнение** — the running batch: stage progress, live log, queue, **Остановить** (stops at
  once; finished stages are kept). Jobs still waiting in the queue can be dragged into a new order or withdrawn with ✕. Reachable from the sidebar at any time; the sidebar, window title
  and a taskbar flash show progress and completion.
* **История заданий** — all jobs in the results folder with stage indicators, a filter, sorting by a click on a column header (date, file, language, speakers, model, stages; empty values last) and column widths you can drag (both are remembered), and
  **Продолжить** for unfinished jobs: it resumes from the first missing stage with the job's own
  settings (e.g. after a stop or a failed diarization, without re-transcribing).
  **Перезапустить этап** (any job) recomputes the chosen stage from scratch, plus the stages built
  on its output (restarting transcription also redoes merge and export; restarting diarization or
  conversion resets the saved speaker names, which are kept in `speakers.before-rediarize.json`).
  A stage is available once every earlier stage has its output. A dialog lists what will be redone
  (the old results of those stages are deleted) and shows the settings of those stages as the job
  ran with them - ASR model, language, compute type, prompt, speaker range, turn length, audio
  profile and storage format, device - so they can be changed before the restart (e.g. a smaller
  model for transcription). Changed settings are written back to the job, so History and later
  restarts show what the results were really made with.
* **Результат** — the transcript by speaker turns, one colour per speaker; click a timestamp to play
  the recording from there, **▶** next to a speaker plays a sample of their voice; name speakers
  and save (exports are rewritten immediately); search (Ctrl+F); copy the whole transcript;
  **Пересчитать спикеров** re-runs diarization with another speaker count (or adds speakers to a
  recognition-only job) while keeping the transcript; **Саммаризация…** makes a summary of the
  transcript (see below).
* **Работа с языковой моделью** — prompt templates and model providers for summaries (see
  [Summaries](#summaries)).
* **Модели**, **Доктор**, **Настройки** — model cache, environment checks (run in the background;
  the sidebar shows a ⚠ badge if something required is missing), defaults, HF token, FFmpeg path,
  audio storage profiles.

Processing runs in a separate process: the window stays responsive, a crash inside CUDA/cuDNN
cannot take the GUI down, and memory (including VRAM) is fully released after every job.

### Editing a transcript

On **Результат**, choose **Редактировать транскрипцию**. Select a row to edit its text or choose
its speaker. **▶ Реплика** plays that interval. To assign only a few words to someone else, put the
cursor at the boundary and choose **Разделить реплику**. The editor divides the duration in proportion
to the number of characters on each side of the cursor, including spaces. Split at the
other boundary if necessary, then change the speaker of the isolated row. **Объединить реплики**
joins the selected row with the next one and asks for the final speaker if they differ.

**Сохранить изменения** saves the manual version as `edits/transcript.json` inside the job, then
rebuilds MD, TXT, SRT and JSON. The editor keeps the draft on an error and identifies the failed step.
If only export failed, the manual file already contains the edits. Retry saving, or reopen the result
and choose **Обновить экспорты**. **Отменить изменения** returns to the last saved version.
Leaving with unsaved edits offers save, discard and stay.

The editor also opens older jobs directly from `merged/segments.json`. If a rerun changes those
segments, open the result and choose which complete version to use. Keeping the manual version
retains its edits. Choosing the new machine result archives the manual copy in `edits/transcript-<hash>.json`.
Export-only reruns, new summaries and new dialogues use the selected version. Existing summaries and
dialogue snapshots retain the text used when they were created.

### Projects, teams and source files

**Новое задание** lets you choose an existing project/team or type a new name. Leave the team empty
to put the job directly in the project; leave both empty for the library root. Scope folders are created
when processing starts. **Параметры…** explicitly creates/edits a scope, its default naming/storage
settings and known participants. A project can select a default team for future jobs.

The default job name is `PROJECT-YYYY_MM_DD-TEAM`, for example
`out/MySuperProject/Coders/MySuperProject-2026_11_05-Coders/`. Templates support `PROJECT`, `TEAM`,
the individual date/time tokens listed below, `CUSTOM` (the **Своё значение** field), and `SOURCE`
(source filename without extension), or `{{project}}`, `{{team}}`, `{{date}}`, `{{time}}`, `{{custom}}`,
`{{source}}`. Empty optional parts omit extra separators; repeated names receive `_2`, `_3`, etc.
Date/time tokens use the job's recording time, which can be edited independently of processing time.
New GUI jobs and CLI jobs using project/naming/storage options export `<job name>.md/.txt/.srt/.json`.
Older jobs keep their existing `result.*` files and remain readable.

**История заданий** defaults to a project/team tree. **По проектам** and **По командам** independently
toggle grouping; disabling both shows the flat table. Select a group and use **Параметры группы…**
to edit its settings, rename its folder or manage participants. Renaming moves the project/team folder
with all its contents; job titles and filenames keep the names assigned when they were created.
Running/queued jobs prevent renaming their scope.

To transfer existing jobs, select several rows with **Ctrl/Shift** (or **Ctrl+A** for all displayed jobs)
and click **Переместить…**. Selecting a project/team group in the tree includes its jobs; the current
search filter limits the selection. Choose an existing project/team or type new names in the dialog.
Empty team means the project root; both fields empty mean the library root. Cancelling creates no folders.
Job titles, files, speaker assignments and storage choices stay unchanged. Conflicting folder names receive
numeric suffixes without overwriting existing jobs. Source/destination team rosters remain independent;
an open result immediately uses suggestions from its new team and keeps any unsaved speaker names.
Running/queued jobs cannot be moved. Ordinary move failures roll already-moved jobs back; if the OS also
blocks that rollback, the error reports it and history refreshes to show the remaining locations.

You can also drag the selected jobs onto a project/team group in the history tree, including empty
projects/teams. Dropping opens the same destination dialog; the tree changes only after confirmation.
The toolbar button is labelled **Переместить / переименовать…**. Enable
**Переименовать задания и сохранённые файлы по шаблону назначения** to use the target project/team's
inherited naming template. The preview shows each old/new name and collision suffix before applying.
The original job date and its CUSTOM value are preserved; an optional common CUSTOM value can replace it.
Renaming updates the job folder/title, retained originals/working audio/archives, and MD/TXT/SRT/JSON
export filenames. Retention rules stay in effect; no external original is moved or renamed.
Existing jobs with legacy `result.*` exports are supported. Restart an already-open GUI after updating
the source/install so the new controls are loaded.

### Recording date and time

Recording time is independent of transcription/processing time. On **Новое задание**, select a file
and review **Дата/время записи выделенных файлов**. Recognized timestamps in its filename are proposed
automatically, for example `2026-10-02 15-04-33`, `2026_10_02_15_04_33`, `20261002_150433` or
`02.10.2026 15.04.33`. Invalid dates, ambiguous day/month formats and multiple different timestamps
are left for manual entry. A date without time is proposed at `00:00:00`; review it before starting.
**Из имени файла** restores the proposal; **Сейчас** inserts the current local clock value. Editing a
multi-selection applies that value to its selected files. Other files in the batch retain their own dates.
Unrecognized filenames default to the time they were added. No job files are created while editing.

For another input layout, enter the date/time portion's format in **Формат даты в имени**, for example
`DD_MM_YY_HH-mm-SS` for `call 02_10_26_15-04-33.wav`. It uses the same case-sensitive tokens and literal
separators as job naming and searches within the filename without its extension. A complete date
(`YYYY` or `YY`, `MM`, `DD`) is required; omitted time components default to zero. `YY` is interpreted as
2000–2099. Changing this field updates the proposal without replacing the entered date/time; click
**Из имени файла** to apply it. Clear the format to return to automatic detection.

In **История заданий**, select one job and click **Изменить дату / имя…** to set a different recording
date/time and rename it in place. The editable per-job template and preview include both date and time
for this action; saving does not change the project's defaults. The transfer dialog also offers the
explicit **Изменить дату и время записи для выбранных заданий** checkbox for a common batch override.
History displays/sorts by recording time. Existing media/export renames keep their rollback and locking
behavior; original processing time, transcript text and the external source file remain intact.

Date and time tokens can be used separately, reordered and joined with arbitrary filename-safe literal
separators, including repeated separators. They are **case-sensitive**:

| Token | Meaning | Example |
| --- | --- | --- |
| `YYYY` | Four-digit year | `2026` |
| `YY` | Last two digits of the year | `26` |
| `MM` | Month | `10` |
| `DD` | Day | `02` |
| `HH` | Hour (00–23) | `15` |
| `mm` | Minute | `04` |
| `SS` | Second | `33` |

For recording time `2026-10-02 15:04:33`, `DD.MM.YYYY_HH-mm-SS` produces `02.10.2026_15-04-33`.
`YYYY_MM_DD` is a composition of three tokens. For hours/minutes/seconds use `HH_mm_SS`;
in the former spelling `HH_MM_SS`, `MM` now means month, like everywhere else.
The `{{date}}` and `{{time}}` aliases retain their fixed `YYYY_MM_DD` and `HH_mm_SS` layouts.
The default template remains `PROJECT-YYYY_MM_DD-TEAM`.
The CLI accepts an explicit local timestamp for a new job:

```powershell
python -m diarrhizer run "call.mp4" --project "Project" --recorded-at "2026-10-02T15:04:33" --name-template "PROJECT-DD.MM.YYYY_HH-mm-SS-TEAM"
```

Times are local wall-clock values with second precision. Filename proposals do not infer a timezone.
`job.json` stores `recorded_at` separately from `created_at`; older jobs fall back to their recorded
processing time or timestamp in the job folder name until explicitly edited.

On **Результат**, speaker fields autocomplete from the current team's known participants; **Имена ▾**
also lists them and lets you delete each saved name. **Добавить в команду** explicitly saves a new name
for later calls. Simply typing/saving a speaker name only updates the current job. Project-root jobs
use the project's root participant list; jobs outside projects use the library root list.

Original media, working WAV and converted archive each have their own retention selector:
**С исходным именем**, **По шаблону задания**, **Не сохранять**. Renamed media uses the job title;
generated WAV/archive files preserve the source stem with the appropriate output extension in original-name
mode. They live in separate `original/`, `audio/working/`, `audio/archive/` folders, avoiding collisions.
The archive codec is chosen separately, including a WAV archive when that profile is selected.
The user's source is always left in place. Discarded working files remain available until successful
completion (also when processing was stopped early with `--to-stage`). With generated audio discarded,
rerunning ASR/diarization requires conversion from the source again; export and summaries still work.
Playback uses a retained or external original when available, otherwise it is unavailable.
If the external source disappears, a retained original can be used when restarting conversion.

Settings live beside the data: `.diarrhizer-library.json` at the library root,
`.diarrhizer-project.json` in each project, `.diarrhizer-team.json` in each named team. Naming/storage
defaults inherit from library to project to team; explicit job choices win and are captured in `job.json`.

```powershell
python -m diarrhizer run "D:\records\call.mp4" --out ".\out" --project "MySuperProject" --team "Coders" --name-template "PROJECT-YYYY_MM_DD-TEAM-CUSTOM" --name-value "daily" --original-storage template --working-storage discard --archive-storage template --audio-format flac
```

Omit `--team` to use a project's default team; pass `--team=` for its root. Legacy CLI calls with
none of the new options retain the previous timestamp naming and audio-profile retention behavior.

---

## Quick Start

### Environment Check

```powershell
python -m diarrhizer doctor
```

The `doctor` command performs these diagnostic checks:

1. **Python version** — verifies Python 3.11 or 3.12 (3.13+ cannot install the pinned WhisperX/torch)
2. **FFmpeg** — checks availability in PATH (or `DIARRHIZER_FFMPEG_PATH`)
3. **PyTorch/Torchaudio** — verifies installation and reports version
4. **CUDA** — checks GPU availability
5. **cuDNN** — checks cuDNN 8 DLLs needed by WhisperX/CTranslate2 (skipped on CPU-only)
6. **torchcodec** — optional fast decoder (reported as `WARN`, does not fail the run)
7. **Critical imports** — whisperx / speechbrain / pyannote / transformers
8. **Hugging Face token** — verifies `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` is set (including from a local `.env`)
9. **Summarization** — optional (a problem is a `WARN`): the template/provider files parse, every
   configured CLI provider is on `PATH`, every API provider's key is set

---

### Run Processing

Basic usage:

```powershell
python -m diarrhizer run "D:\records\meeting.mp4" --out ".\out" --min-speakers 2 --max-speakers 6 --lang ru --device cuda
```

Several files, or every recording in a folder (one job per file, run one after another; a failed
file is reported and the rest continue, the exit code is 1 if any failed):

```powershell
python -m diarrhizer run "D:\records\call1.m4a" "D:\records\call2.amr" --lang ru
python -m diarrhizer run "D:\records\2026-10" --out ".\out" --lang ru
```

With speaker name mapping:

```powershell
python -m diarrhizer run "D:\records\meeting.mp4" --out ".\out" --speakers ".\speakers.json"
```

All options:

| Option | Description | Default |
|--------|-------------|---------|
| `input` | Media file(s) and/or folder(s); a folder adds the media files directly inside it | (required, unless `--job-dir` resumes a job that already recorded it; `--job-dir` takes at most one) |
| `--out` | Output directory | `./out` (ignored when `--job-dir` is given) |
| `--job-dir` | Resume an existing job directory instead of starting a new job | none |
| `--min-speakers` | Minimum number of speakers | 1 |
| `--max-speakers` | Maximum number of speakers | 10 |
| `--min-turn-duration` | Shortest speaker turn (seconds) the `merge` stage splits out on its own; `0` splits on every word-level speaker change | 0.4 |
| `--lang` | Language code or `auto` | `auto` |
| `--device` | Device to use (`cuda` or `cpu`) | `cuda` |
| `--asr-model` | WhisperX/Whisper model size or HF repo (e.g. `base`, `small`, `medium`, `large-v3`) — bigger models are more accurate but slower and need more VRAM | `large-v3` |
| `--asr-profile` | Built-in prompt: `default` (none) or `ru-call` (Russian calls); language/model are selected separately | `default` |
| `--asr-glossary-file` | UTF-8 names/terms appended to the built-in and custom prompt; contents are saved with the job | none |
| `--asr-initial-prompt-file` | UTF-8 custom prompt, used after the built-in profile and before the glossary | none |
| `--asr-vad-onset` | Speech-start threshold, strictly between 0 and 1 | `0.5` |
| `--asr-vad-offset` | Speech-end threshold, strictly between 0 and 1 and no greater than onset | `0.363` |
| `--asr-chunk-size` | Maximum VAD/ASR fragment duration in whole seconds, 1–30 | `30` |
| `--force` | Force recompute all stages | false |
| `--force-stage` | Force recompute specific stage | none |
| `--from-stage` | Start the pipeline at this stage, skipping earlier ones (their outputs must already exist on disk) | none (starts at `convert`) |
| `--to-stage` | Stop the pipeline after this stage, skipping later ones | none (runs through `export`) |
| `--speakers` | Path to JSON speaker mapping file | none |
| `--audio-profile` | Audio preprocessing profile: `raw`, `voice-call`, `denoise-light`, `split-stereo` | `raw` |
| `--channel-mode` | `mixed` or `me-others` (independent stereo sources) | `mixed` |
| `--my-channel` | Your voice in `left` or `right`, for `me-others` | `left` |
| `--channel-source` | `stereo` for L/R, or `tracks` for separate audio streams | `stereo` |
| `--my-track` / `--others-track` | Your/others' audio track numbers, counted from 1 (video excluded) | 1 / 2 |
| `--mix-track` | Playback-only audio track; 0 mixes the two selected voice tracks | 0 |
| `--one-on-one` / `--no-one-on-one` | One other participant: assign speakers by channel without model diarization | false |
| `--audio-format` | How the job keeps its audio on disk: `wav`, `flac`, `mp3-q5`, `opus-24k` or a profile from `audio_formats.json` | the default profile in `audio_formats.json`, else `wav` |
| `--keep-wav` | Keep the working `audio/normalized.wav` after the job completes (overrides the format's setting) | as the format says |

---

### Audio Profiles

`--audio-profile` controls FFmpeg preprocessing during the `convert` stage. Every
profile writes the same `audio/normalized.wav` that the rest of the pipeline
reads, so switching profiles never changes which stages run:

* `raw` — no filtering.
* `voice-call` — bandpass filter (300Hz-7kHz) + mild EQ boost, for phone/VoIP recordings.
* `denoise-light` — light noise reduction (`afftdn`) for noisy recordings.
* `split-stereo` — in addition to the usual mono `normalized.wav`, also writes
  `normalized_left.wav`/`normalized_right.wav`. With the default `mixed` channel mode these
  are extra artifacts; processing still uses the mono mix. Select `me-others` to process them independently.

See [`docs/architecture.md`](docs/architecture.md#5-audio-profiles) for details.

### Separate channels: me / others

This mode supports **L/R of one stereo audio stream**, or **separate audio tracks in one file**.
Each chosen voice source must contain only you or only the other participants. Ordinary stereo
with both voices in both channels is unsuitable for L/R separation.

In the GUI, choose **Я / остальные**, select **Мой канал: Левый / Правый**, and enable
**Один собеседник — без диаризации** for a one-on-one call. This needs no HF token; the matching
environment check is `python -m diarrhizer doctor --profile asr`.
Replies are placed on the shared timeline. When aligned words leave room for a reply on the other
source, a long recognition chunk is split there. Simultaneous speech keeps its original timing.
To rebuild the order of replies from existing recognition, restart **Объединение** in History.
To change which sources contain the voices, restart **Конвертация** and select them again.

For a recorder producing tracks **1 = me, 2 = incoming call, 3 = joint mix**, choose
**Источники голосов → Отдельные аудиодорожки**, **Я — дорожка: 1**, **Остальные — дорожка: 2**,
and **Общий микс для плеера: 3**. Track numbers count audio streams from **1**, ignoring video streams.
Voice tracks may each be mono or stereo; each is downmixed independently. The playback track is
never transcribed or diarized. Leave playback at **Авто: смешать выбранные** to build it from the two
voice tracks when no joint mix exists. Delayed track starts are padded to retain their common timeline.

To keep only the two voices as FLAC, enable **Не сохранять общий микс** in **Я / остальные**
and select **Формат архива → FLAC**. Under **Организация задания**, keep **Архивная копия**
(**По шаблону задания** or **С исходным именем**) and set **Рабочий WAV** and **Оригинальный файл**
to **Не сохранять**. Only the two voice files remain after completion. For separate audio tracks,
their suffixes are the original audio ordinals (`_track_1.flac`, `_track_2.flac`, etc.); for
one stereo stream, the suffixes are `_left.flac` and `_right.flac`. The combined result player is
unavailable, but voice recognition can be rerun from the separate FLAC files.

```powershell
# One-on-one: your microphone is on the left; no diarization model or HF token needed.
python -m diarrhizer run "call.wav" --channel-mode me-others --my-channel left --one-on-one --lang ru

# Recorder with separate me/incoming/mix tracks (1, 2, 3).
python -m diarrhizer run "call.mkv" --channel-mode me-others --channel-source tracks --my-track 1 --others-track 2 --mix-track 3 --one-on-one --lang ru

# Group: your microphone is on the right; 2-4 OTHER participants on the left.
python -m diarrhizer run "meeting.wav" --channel-mode me-others --my-channel right --min-speakers 2 --max-speakers 4 --lang ru
```

Both full-length channels are transcribed independently. In group mode only the others' channel
is diarized (HF token required); `--min-speakers`/`--max-speakers` count **others, excluding you**.
Speaker_00 is always you (default name **Я**); other IDs start at Speaker_01 (default name
**Собеседник** for one-on-one). Turns are combined by their original start times; interruptions
and overlapping speech remain in the output. Do not independently trim silence from the source channels.
Use headphones to limit remote speech leaking into the microphone; echo suppression is not added by this mode.

Channel/track options survive CLI/GUI resume and archive-only storage. To change the mode, channel or track selection
on an existing job, restart from conversion; unchanged channel audio/transcripts can be reused.
To switch a resumed job from one-on-one to a group, pass `--no-one-on-one` and the desired other-speaker
range, or use **Пересчитать спикеров**. The mode does not capture audio itself.

---

### Audio Storage Formats (disk space vs. quality)

Transcription and diarization always run on a lossless working file,
`audio/normalized.wav` (PCM 16 kHz mono, ~115 MB per hour of audio).
`--audio-format` decides what the job **keeps** on disk:

| Format | Archive copy | Working WAV after the job | Size per hour |
|--------|--------------|---------------------------|---------------|
| `wav` (default) | none | kept (it is the only file) | ~115 MB |
| `flac` | `audio/archive.flac`, lossless | deleted | ~50-75 MB |
| `mp3-q5` | `audio/archive.mp3` (`-c:a libmp3lame -q:a 5`) | deleted | ~15-20 MB |
| `opus-24k` | `audio/archive.opus` (`-c:a libopus -b:a 24k`) | deleted | ~11 MB |

Sizes were measured at 16 kHz mono on a speech sample; VBR and lossless sizes vary with the recording.

```powershell
# Keep only a small MP3 of the call:
python -m diarrhizer run "D:\records\call.m4a" --audio-format mp3-q5

# Keep the MP3 and the WAV:
python -m diarrhizer run "D:\records\call.m4a" --audio-format mp3-q5 --keep-wav true
```

* The archive is encoded from the original input, always with `-vn` (no video),
  and gets the same `--audio-profile` filters as the WAV.
* The WAV is deleted only once the whole job has completed (a `--to-stage` run
  that stops early keeps it for the stages still to come), and only if the
  archive exists. Later re-runs of transcribe/diarize decode the archive.
* Changing the format of an existing job (`--job-dir … --audio-format opus-24k`)
  re-encodes only the archive; ASR and diarization stay cached. Files left
  behind by the previous format are removed. The exception: turning
  `--keep-wav true` back on after the WAV was deleted recreates it, and
  transcribe/diarize then run again.

**Profiles.** Your own profiles and the default one live in `audio_formats.json`
in the config directory (repo root for editable installs; set `DIARRHIZER_AUDIO_FORMATS_FILE` to
keep it elsewhere). The GUI edits it under Settings → «Хранение аудио», and the
CLI uses the same default. To write one by hand, start from
[`audio_formats.example.json`](audio_formats.example.json). Fields: `codec`
(ffmpeg `-c:a`), `extension`, `quality` (`-q:a`) or `bitrate` (`-b:a`, e.g.
`"32k"`), `sample_rate`, `channels`, `extra_args` (a list of extra ffmpeg output
options), `keep_wav`, `description`. Built-in names cannot be redefined.
`python -m diarrhizer doctor` checks that the file parses and that your FFmpeg
build has the encoder the default profile needs.

There is no AAC/M4A preset on purpose: diarization's torchaudio fallback cannot
decode it on Windows, and the archive becomes the pipeline's input once the WAV
is gone.

---

### Resuming a Job / Re-running Only Part of the Pipeline

`--job-dir` points the CLI at an existing job folder instead of starting a new one. If that job already went through `convert`, its `meta/run.json` has the original input path recorded, so `input` can be omitted entirely. Combined with `--from-stage`/`--to-stage`, this lets you re-run just a slice of the pipeline without recomputing the expensive stages (ASR, diarization):

```powershell
# Only re-export (e.g. after editing speakers.json) - no ASR/diarization recompute:
python -m diarrhizer run --job-dir ".\out\meeting_20260101_120000" --from-stage export --speakers ".\speakers.json"

# Resume a job that stopped partway through, starting at merge:
python -m diarrhizer run --job-dir ".\out\meeting_20260101_120000" --from-stage merge
```

Stages outside the `--from-stage`/`--to-stage` range are skipped entirely (not even checked); stages inside it still use the normal cache (only recomputed if their inputs changed or `--force`/`--force-stage` was passed). If the first stage in range doesn't have the artifacts it needs on disk yet, the command fails with a clear error naming the missing file instead of a confusing crash.

CLI and GUI now share the same resume settings: **explicit arguments → recorded settings → defaults**.
Omitting a flag keeps the recorded language, model, decoding options, speaker range and full audio
format, even if the personal format profile was removed. The recorded stage list keeps ASR-only jobs
ASR-only. Names come from `speakers.json`, or from the last export if that file is absent. To clear
names explicitly, pass `--speakers` with a JSON file containing `{}`; an empty
`--asr-initial-prompt-file` clears a recorded prompt. Python callers can pass `None` for either.

Conversion checks the source's resolved path, size and full SHA-256 as well as artifact freshness.
Changing bytes with an older/preserved modification time is detected; moving an identical source
to another path deliberately counts as a new input. Legacy jobs without a source fingerprint are
converted once when `convert` is in range. ASR and merge likewise invalidate results predating
their corrected contracts (`metadata.cache_version`: ASR `4`, merge `2`). Opening results or running only `export`
does not launch recognition. To repair an old transcript, start at `transcribe`; to repair only
speaker merging from an existing transcript, start at `merge`.

Queuing a speaker recalculation leaves `speakers.json` intact. Its backup
`speakers.before-rediarize.json` is made when diarization actually starts; removing a pending item
does not change names. The Result screen asks to save, discard or cancel before loading another
result, reloading the current result or closing the application with unsaved name edits.
An empty `speakers.json` is left when recalculation starts, so an interrupted run cannot restore
old labels from a stale export; retrying preserves the original nonempty backup. Explicit name
overrides are saved to the job when export is reached, including an explicit empty mapping.

### Participants and voice profiles

Open **Участники и голоса…** in History or in a call's Result screen. To jump to a saved
participant from their speaker row, use **Имена ▾ → Открыть профиль участника…**. The manager
is also available in project and team settings. Choose the project, team or **Без проекта** on the left.

- **Профиль** lists a participant's saved samples. Rename the participant, listen to a sample,
  remove individual samples or clear the voice while keeping the name. Playback needs the
  original audio. Older profiles without timestamps still work for matching. Save a fresh
  sample to enable playback.
- **Запись и совпадения** opens at the current playhead from Result. Alternatively, use
  **Звонок…** or **Файл…** and select the audio track. Drag across the waveform or enter
  exact times, listen to the selection, choose or type a name and click **Сохранить образец**.
  Include at least three continuous seconds of one voice. When opening a file directly, check
  for other voices by ear because there is no diarization to exclude overlaps. Each profile
  holds up to eight samples. The manager stores voice vectors and source details. It asks you
  to reopen external files for playback if needed.
- **Сравнить голоса** draws one row per voice. Hover for similarity scores and double-click
  to listen. Strong color marks a best score of at least 0.65 with a lead of at least 0.08.
  A score measures similarity. This preview leaves speakers and exports
  unchanged. **Только выбранные** hides other rows while keeping their scores in the comparison.
  In a team, **Голоса проекта** also compares project profiles for this preview.
- Use **Ctrl** or **Shift** to select several people. **Копировать…** and **Переместить…**
  transfer names with all their samples to an existing project or team in this library.
  Copies are independent. A conflicting profile blocks the whole selection. Moving a person
  removes them from the source roster. Existing transcripts keep their speaker names.

### Voice profiles in the Result screen

1. Open a finished call with diarization, listen to a speaker with **▶**, and enter their name.
   Choose **Имена ▾ → Сохранить голос в профиль** on that speaker's row. The profile belongs to
   the job's team, project or results root. Repeat from other confirmed calls to capture different microphones.
2. In another result for that team, click **Предложить имена**. Click a suggested name to copy it
   to the speaker's field, edit the field if needed, and click **Сохранить имена** to update the exports.
3. Use **Имена ▾ → Удалить имя из команды** to remove a participant's profile from the team.

Enrollment picks up to five continuous samples of at least three seconds. It skips detected overlaps,
trims quiet edges and splits at pauses of 0.3 seconds or longer. Split jobs use the saved individual
sources and the remote speaker's actual diarization intervals. If no usable sample is available,
try another call. To refresh a profile created with earlier sampling rules, save the same speaker
from the same call again. Existing references are never rebuilt automatically.

Analysis runs locally on CPU. The first use may download the public WeSpeaker checkpoint from
Hugging Face. Subsequent use can run from the local cache.

After profiles have been saved, diarization compares short stretches of solo speech with profiles
from the job's team. This can split one label that pyannote assigned to several voices. Diarrhizer
first checks each label separately. It then uses clear matches across the entire call to recheck
missed replies between 0.65 and 3 seconds. When a label has one confirmed voice and enough
independent examples, Diarrhizer also checks longer stretches against at least three examples.
For short replies it can listen again to the middle 80% if that leaves a full second of audio.
For a remaining uncertain reply, Diarrhizer can test the same voice four more times, moving
the start or end inward by 20–40 ms. A new automatic match must survive all four changes.
When a pause lasts at least 300 ms, this check isolates the longest usable stretch of speech
and verifies its central second. Only words in that stretch can change speaker. The recording
and word timestamps stay intact. Recovered replies never train the profile. Unfamiliar voices
keep ordinary `Speaker_NN` labels. If a team profile matches, its name appears as a suggestion
on the Result screen for review.

Use **Пересчитать спикеров…** on an existing result to run the new checks using its saved
transcription. The speaker range applies to the initial pyannote pass. **Проверить реплики**
explains each hint, including matches sensitive to small boundary changes, weaker voice
similarities and replies between two clear matches. Neighbor hints always require manual review.
Select a timestamp, listen to the reply alone or in context and check or edit the proposed name.
**Подтвердить и сохранить** updates only the displayed words in the manual transcript and
refreshes the exports. Closing the dialog leaves the suggestion pending. If the words cannot
be isolated reliably, automatic changes and one-click confirmation are disabled for the reply.
Use **Открыть в редакторе** to locate and split the phrase yourself.

### Optional speaker recheck after diarization

In a finished Result click **Перепроверить спикеров…**. This compares the saved audio with
the compatible profiles in the job's own roster. The check uses the existing diarization and
aligned words. It leaves the local track of a split recording alone. One-on-one calls with
fixed channels have no model diarization to recheck.

Review the proposed changes by time, speaker, profile, similarity and text. Double-click to
listen. Changes that contradict saved names start unchecked. Select the fragments to keep
and click **Применить выбранные**. Confirmed words from different labels for the same profile
share one speaker on that track. Unmatched words retain their existing IDs. Applying the
selection saves a manual revision and updates the exports. Cancel leaves the result unchanged.

### ASR settings and incomplete alignment

For Russian meetings, select **Русский созвон** under New Job → advanced ASR settings, add relevant
names/terms in **Глоссарий созвона**, and choose the language separately (`ru` for predominantly
Russian speech, or `auto` to compare). The existing custom prompt remains available as
**Дополнительный prompt**. Both fields and the profile are remembered; the restart-stage dialog
offers the same settings. The built-in profile is opt-in, with no change to existing job defaults.

```powershell
python -m diarrhizer run "call.mp4" --out "./out" --lang ru --asr-profile ru-call --asr-glossary-file "terms.txt" --asr-vad-onset 0.5 --asr-vad-offset 0.363 --asr-chunk-size 30
```

`terms.txt` contains relevant names and terms, one per line or comma-separated (UTF-8, optional BOM).
The prompt is assembled as **profile sample → custom prompt → glossary**, with no transcript rewriting.
The model's tokenizer measures its budget; oversized prompts produce a warning that Whisper keeps
only the tail (normally 223 tokens). Keep hints short. These are recognition hints, not guaranteed
spellings or instructions to an LLM. See [ASR profiles and VAD](docs/asr-profiles.md) for the exact
profile text, validation, metadata and a comparison procedure.

VAD onset/offset are passed to `load_model(vad_options=...)`; chunk duration is passed to
`transcribe(chunk_size=...)`. Lower thresholds can retain quiet speech but also admit more noise.
The defaults match the existing backend. Profile, glossary contents and VAD controls survive resume;
explicit flags override them. An empty glossary file clears a recorded glossary, and
`--asr-profile default` disables only the built-in sample. Changes invalidate the ASR cache when
transcription is in range; ASR artifacts predating cache version 4 are recalculated once.

The supported WhisperX 3.3.1 batched backend receives `--asr-beam-size` and the initial prompt
through `load_model(asr_options=...)`; compute type is applied at model loading too. Its batched
decoder uses temperature `0`, does not condition on previous text, and requires VAD. The legacy
temperature/previous-text/VAD switches remain accepted for compatibility, but unsupported requests
produce warnings. `vad_min_silence_ms` is unsupported and produces a warning; `--asr-hotwords-file`
is rejected with a suggestion to use an initial prompt. Requested values remain in ASR metadata;
`effective_settings`, `alignment_status` and `warnings` describe actual processing.

Alignment loading validates legacy weight-norm keys before model use. ASR metadata also records
`alignment_model` with the backend, model name, Hugging Face revision and loading audit. A genuinely
incompatible checkpoint produces `alignment_status: failed` and preserves the ASR text. Empty ASR
uses `not_needed` without loading alignment. See the [checkpoint checks and expanded quality corpus](docs/quality-baseline.md).

Words whose alignment times are missing or invalid keep `null` timestamps and their source
`segment_index`. If words cannot reproduce a whole segment in chronological order, merge keeps
the original segment text and assigns one speaker to that whole segment. It records an
`alignment_warning`; SRT also keeps the full text instead of splitting on an incomplete word list.
This preserves text, while speaker assignment is less precise for that segment.

---

### Summaries

A finished job's transcript (`export/result.md`, with the speaker names as saved) can be summarized by
a language model. A summary is an on-demand add-on, not a pipeline stage: you ask for it, as often as
you like and with different templates, and it never touches the job's cached stages. Each one is stored
in the job folder as `summary/<timestamp>_<template>.md` (the model's reply, verbatim) plus a `.json`
next to it with what produced it (template, prompt, your note and the wildcards the template uses, provider,
the model that answered, duration, tokens, cost and limits as far as the provider reports them).

**Templates.** A template is a named prompt. Three built-in templates (short summary, meeting minutes, call
review) are read-only; yours live in `summary_templates.json`. The template decides where the transcript and
other values stand in the request: write a **wildcard**, `{{name}}`, and its value is put there.

| Wildcard | Becomes |
|----------|---------|
| `{{transcript}}` | the job's transcript (`export/result.md`, speaker names as saved) inside `<transcript>…</transcript>` |
| `{{note}}` | your own text for this run (`--note` / `--note-file`); an empty string when none was given |
| `{{job_name}}` | name of the input file without its extension |
| `{{date}}` | date of the job, `YYYY-MM-DD`: when the recording was processed (the call's own date is not recorded) |
| `{{duration}}` | length of the recording, `HH:MM:SS`, up to the end of the last phrase |
| `{{speakers}}` | the speakers, comma-separated, under the names given in the job (as renamed in the GUI) |
| `{{language}}` | language of the recording: the one set for the job, else the one Whisper detected |

`python -m diarrhizer summarize --list-wildcards` prints the same list. An example template:

```
Протокол встречи «{{job_name}}» от {{date}} ({{duration}}), участники: {{speakers}}.
Обрати внимание: {{note}}

{{transcript}}
```

* **Only double braces are special.** `{ ... }` is left as it is, so a prompt may contain JSON; so is `{{`
  followed by anything that is not a name (`{{"a": 1}}`). To write a literal `{{name}}` put a backslash in
  front: `\{{name}}` gives `{{name}}` (the backslash disappears). A lone `}}` needs no escaping.
* A wildcard may stand several times. Values are not searched for wildcards again: a transcript or a note
  that contains `{{note}}` is sent as it is.
* **No `{{transcript}}` in the template:** the transcript is added after the template's text, as it always was
  — templates written before wildcards keep working unchanged.
* **A note for a template without `{{note}}` is not lost:** it is added after the template's text — before the
  appended transcript, or at the very end when the template places `{{transcript}}` itself — and a warning
  says so (the CLI prints it, `summarize_job` returns it in `warnings`).
* **A name that does not exist** (`{{cliet}}`) is an error that names it and lists the valid ones; nothing is
  sent. **A fact the job does not have** (no recorded input file, no speaker names…) is an empty string, not
  an error.
* The summary's `.json` keeps `user_fields` (`{"note": "..."}`) and `wildcards_used` next to the template's
  prompt as written; summaries stored before these existed are read as before.

**Providers.** Where the request goes. Add as many as you like and mark one as the default:

New API key variables are unique even for Cyrillic or similarly normalized provider names.
Renaming a provider preserves its existing `api_key_env`. Explicit shared variables remain allowed;
`doctor` reports them, and the GUI prevents overwriting a key referenced by another provider.
For separate keys, give each provider a separate variable in the provider form. Existing references
are never migrated automatically; a key overwritten by an older version must be entered again locally.

| Kind | How it works | You need |
|------|--------------|----------|
| ChatGPT subscription | the official Codex CLI: sign-in, models and limits through `codex app-server`, requests through `codex exec` | the **Войти через ChatGPT** button |
| Claude subscription | Claude Code: `claude auth login`, requests through `claude -p` (tools off) | the **Войти через Claude** button |
| OpenAI-compatible API | `POST <endpoint>/chat/completions` — OpenAI, OpenRouter, DeepSeek, Groq, and local Ollama, LM Studio, vLLM | endpoint, API key (not needed for a local server) |
| Anthropic API | `POST <endpoint>/v1/messages` | API key |

* **Signing in is one button, and it is the vendor's own sign-in.** In the GUI, a ChatGPT or Claude provider
  has an account box: it shows who is signed in (e-mail, plan), and one button signs in, cancels a sign-in in
  progress, or signs out. ChatGPT: the address of OpenAI's sign-in page comes from Codex's app-server and is
  opened in your browser. Claude: the unmodified `claude auth login` opens Anthropic's page itself — Anthropic
  does not allow other applications to offer a Claude.ai sign-in or to collect, store or relay its
  credentials, so Diarrhizer deliberately has no sign-in of its own. In both cases the tokens stay in the
  tool's own store; Diarrhizer never sees them. (CLI: `codex login` / `claude auth login` do the same.)
* **The provider says which models exist.** **Список моделей** fetches them from the provider (Codex
  `model/list`, Claude Code's own list with its descriptions and prices, `GET /models` for API providers; for
  subscriptions this happens by itself once you are signed in). The field is a list that also accepts a typed
  model id; for a subscription the first entry is the tool's own default.
* **Limits and cost, as far as the provider tells.** ChatGPT: the plan's usage windows (percent used, local reset time)
  and credits, read from Codex and shown in the account box and after every summary; tokens per request.
  Claude: tokens, a cost estimate from Claude Code (list prices — a subscription is not billed per token) and
  the rate-limit status that came with the reply; Claude has no limits query, so **Обновить лимиты** sends a
  one-word request and says so. API providers: tokens, and a cost — the provider's own if its reply has one
  (OpenRouter), else computed from prices you may set per provider (USD per million tokens). A figure the
  provider did not report is not shown, never guessed.
* **The prompt cache.** Where the provider says how much of the input its cache served or wrote (Anthropic, Claude
  Code, OpenAI and compatible servers, Codex report the first; Anthropic and Claude Code also the second), the token
  line shows it: `Tokens: 2,000 in (1,500 cached, 300 written to cache), 50 out`. A provider that says nothing about
  it leaves it out. For an API provider the cost can use cache prices: `price_cache_read` and `price_cache_write`
  (USD per million tokens, next to `price_input`, which they need). Cache tokens that have a price are charged at it,
  every other input token at `price_input`; without them the cost is computed as before. Providers files written
  earlier load unchanged. (The GUI's provider form has no fields for the two prices yet: set them in
  `summary_providers.json`, and note that saving that provider in the form drops them.)
* A subscription tool is started in an empty temporary folder, without your personal tool setup (hooks,
  plugins, MCP servers; for Codex also its `config.toml`, whose model or reasoning effort may not suit `exec`)
  and without `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `CODEX_API_KEY` in its environment, so a key kept for
  an API provider cannot silently switch the billing from the subscription. Extra command-line arguments
  (e.g. `-c model_reasoning_effort="low"` for Codex) can be set per provider.
* An API key never goes into `summary_providers.json`: the provider names an environment variable
  (`api_key_env`) and the key lives in `.env` (git-ignored) — the GUI writes it there for you, like the
  Hugging Face token.
* If the app says `command 'codex' not found` (or `'claude'`) although the tool is installed, it is not on
  `PATH`: [docs/troubleshooting.md](docs/troubleshooting.md) explains how to find it and either give its full
  path in the provider's **Команда** field or put its folder on `PATH`.
* Providers are stored in `summary_providers.json` — see `summary_providers.example.json`.
  `DIARRHIZER_SUMMARY_PROVIDERS_FILE` / `DIARRHIZER_SUMMARY_TEMPLATES_FILE` move the two files.

**GUI.** The **Работа с языковой моделью** screen has two tabs, "Шаблоны промптов" and "Провайдеры" (**Проверить**
sends a one-word test request with the form's current values and shows what it used). On a job's **Результат** screen,
**Саммаризация…** opens a dialog: pick a template and a provider, optionally write a **Заметка** for this
run (it goes where the template has `{{note}}`; it is empty each time the dialog opens, and a warning appears
next to it when the chosen template has no `{{note}}`), **Создать саммари**; the dialog says
exactly where the text will be sent, shows the summary as Markdown with the model, tokens, cost and limits
of the request and the note it was made with, keeps the job's earlier summaries and can copy or open them.
**Показать запрос** shows the request text as the model would get it, without sending it. Every request,
sign-in and model query runs in a separate process and can be cancelled.

**Dialogue.** The Result screen's **Диалог с моделью…** opens a conversation with the model about the job's
transcript (the same dialogues as `chat` below, stored in the job's `chat/` folder): a list of the job's
dialogues (new, delete, export to Markdown), the turns, an input for the question, a choice of template,
provider and model that may change in the middle, and a button per template that puts its instruction into
the input as a quick question. The screen says which context is used (the job, its size in characters and
estimated tokens, the provider's limit) and how this provider handles it - its prompt cache, a kept Codex CLI
session, or the whole history sent again - and after every turn shows its tokens (from the cache, written to
the cache), cost and what was sent, and the dialogue's total. The request runs in the background with a
waiting indicator and a cancel button; the answer arrives whole (no streaming). **Before** sending, the size of
the request is estimated (characters / 3, rounded up - an estimate, not a count) and compared with the
provider's **Окно контекста** (a provider setting, empty = not checked: no provider reports it, Codex's model
list has no such field). Over the limit nothing is sent, and a panel offers buttons: cut the transcript to a
time window (its beginning, as much as fits), leave out the oldest turns (the transcript stays), or change the
model. Whatever a turn left out is written under it in the history and kept in its record - never silently.
The provider form also has the cache prices and this window.
The template editor lists all the wildcards beside the prompt (a click inserts one at the cursor), marks them
in the text, refuses to save a template with an unknown one and only warns about a missing `{{transcript}}`;
**Показать собранный запрос…** builds the request of the form's prompt (saved or not) for a finished job of
the results folder.

**CLI.**

```powershell
python -m diarrhizer summarize --list
python -m diarrhizer summarize --list-wildcards
python -m diarrhizer summarize ".\out\meeting_20260101_120000" --template "Протокол встречи" --provider ChatGPT --print
python -m diarrhizer summarize ".\out\meeting_20260101_120000" --note "Сфокусируйся на сроках и ответственных"
python -m diarrhizer summarize ".\out\meeting_20260101_120000" --note-file ".\note.txt"
```

`--template` / `--provider` default to the ones marked as default; the argument may also be the job's
`export/result.md`. `--note` / `--note-file` (one of them; the file is UTF-8, or UTF-16 with a BOM as
PowerShell's `>` writes it) give the text for `{{note}}`. After the summary is saved the command prints what
the request used (tokens, cost, limits) when the provider reported it.

**Dialogues.** A summary is one question; `chat` asks as many as you like about the same transcript, and keeps
the dialogue in the job's `chat/` folder (any number per job, one JSON file each):

```powershell
python -m diarrhizer chat ".\out\meeting_20260101_120000" "Кто за что отвечает?" --print   # a new dialogue
python -m diarrhizer chat ".\out\meeting_20260101_120000" "А сроки?" --last --print         # its next question
python -m diarrhizer chat ".\out\meeting_20260101_120000" --list
python -m diarrhizer chat ".\out\meeting_20260101_120000" --last --export ".\dialogue.md"
```

When a provider has a context window set and the request is estimated to exceed it, `chat` sends nothing and
says so; `--drop-turns N` (leave that many more of the oldest turns out from now on) or
`--window 00:00:00-00:45:00` (keep only that part of the transcript from now on) takes one of the ways out, a
different `--provider` / `--model` the third. A new dialogue takes `--template`, `--provider`, `--note` / `--note-file` (the note is fixed for the whole
dialogue) and `--title`; with no question it carries out the template's instruction. `--conversation <id>` or
`--last` continues one; `--provider` / `--model` may change the provider for a turn (each turn records its own),
`--delete <id>` removes one. After every turn the command prints what it used - tokens with the cache parts, cost,
and whether the context went as a CLI session or as the whole history. The context of a dialogue (the template's
instruction with the transcript in it) is built once and stored; every turn sends it unchanged, then the turns so
far, so the provider's prompt cache can serve it. A `{{note}}` that stands before `{{transcript}}` works but is
warned about: dialogues with different notes then cannot share a cache. For a ChatGPT (Codex) provider the CLI
session is kept and resumed (`--no-session` sends the whole dialogue every time) - see
[docs/cli-sessions.md](docs/cli-sessions.md). `summarize` is unchanged.

Things to know:

* The transcript text leaves your machine (to OpenAI, Anthropic or the endpoint you configured) — the
  tool is otherwise fully local. A local OpenAI-compatible server (Ollama, LM Studio) keeps it on-prem.
* The whole transcript goes in one request. Summary and chat check rendered input, framing and response
  reserve against a configured context window before sending. `summarize --preview` and GUI preview show
  the same estimate. Unknown limits and provider-added overhead can still cause a provider error.
  See [context budgets](docs/llm-context.md). Truncated replies are flagged; raise `max_tokens` if appropriate.
* A subscription request counts against that subscription's usage limits (Codex adds about 14 thousand
  input tokens of its own instructions to even the shortest request).

---

## Pipeline

The processing pipeline consists of 5 stages:

```
[Input media file]
      |
      v
(1) Convert (FFmpeg)  
    -> artifacts/audio/normalized.wav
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
(5) Export  
    -> artifacts/export/result.md + result.txt + result.srt + result.json
```

---

## Output Structure

Each run creates a job-specific folder inside `--out`, containing artifacts by stage:

* `audio/` — normalized WAV and/or its archive copy (see [Audio Storage Formats](#audio-storage-formats-disk-space-vs-quality))
* `asr/` — WhisperX transcript (timestamps/words)
* `diar/` — diarization result
* `merged/` — merged segments (text + speaker)
* `export/` — final `.md`, `.txt`, `.srt`, `.json`
* `meta/run.json` — the input path and the job's full settings (used to resume it)
* `speakers.json` — speaker names saved from the GUI
* `summary/` — summaries made on request (see [Summaries](#summaries)): `<timestamp>_<template>.md` + `.json`

This allows:

* Reusing cached intermediate results (avoid recomputing heavy stages)
* Re-exporting in new formats without rerunning ASR/diarization, via `--job-dir <job folder> --from-stage export` (see [Resuming a Job](#resuming-a-job--re-running-only-part-of-the-pipeline))

---

## Troubleshooting (Essentials)

* `python -m diarrhizer doctor` — run full environment diagnostics
* `python -m pip check` — check for dependency conflicts
* `python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"` — verify torch/CUDA
* `python -m pip show whisperx faster-whisper ctranslate2 pyannote.audio torch torchaudio` — check installed versions
* `dir .venv\Lib\site-packages\torch\lib\cudnn*.dll` — verify cuDNN 8 DLLs present (GPU setups)
* `where ffmpeg` and `ffmpeg -version`
* `Could not locate cudnn_ops_infer64_8.dll` — cuDNN mismatch, see [troubleshooting](docs/troubleshooting.md)
* `Import error: No module named 'pkg_resources'` — install `setuptools<81` (see `docs/troubleshooting.md`)
* **Fallback to CPU for verification:** if GPU fails with cryptic DLL errors, try `--device cpu` to confirm the pipeline works, then fix the GPU stack

See `docs/troubleshooting.md` for detailed diagnostics.

---

## Development

* Tests: `python -m pytest tests -q` (GUI tests run offscreen and never touch your saved settings)
* CLI entry point: [`src/diarrhizer/cli.py`](src/diarrhizer/cli.py)
* GUI: [`src/diarrhizer_gui/`](src/diarrhizer_gui/) — screens in `screens/`, the job queue and child-process runner in `main_window.py`, `job_queue.py`, `pipeline_worker.py`, `child_process.py`
* Pipeline runner: [`src/diarrhizer/pipeline/runner.py`](src/diarrhizer/pipeline/runner.py)
* Pipeline stages: [`src/diarrhizer/pipeline/stages/`](src/diarrhizer/pipeline/stages/)
* External integrations (adapters): [`src/diarrhizer/adapters/`](src/diarrhizer/adapters/) — including `llm.py`, the summary providers
* Summaries: [`src/diarrhizer/summary/`](src/diarrhizer/summary/) — templates, providers, and the service that ties a job to them
* Diagnostics: [`src/diarrhizer/diagnostics/doctor.py`](src/diarrhizer/diagnostics/doctor.py)
* Research on working with calls in real time (not part of the product): [`docs/realtime.md`](docs/realtime.md)

---

## Roadmap

The pipeline, desktop GUI, batch/resume, playback, speaker naming, summaries and dialogues are implemented.

The 2.x development vector is increasing autonomy in call logging and useful artifact creation.
The [roadmap](docs/roadmap.md) describes the planned call agent and optional skills for chat and
task-tracker integrations, building on the shared CLI/GUI core. Reliability, quality measurements,
recovery and transcript editing support that direction. Realtime work remains research in
[`docs/realtime.md`](docs/realtime.md) and `prototypes/realtime/`.
See also the [audit and prioritized plan](docs/project-audit-2026-11-01.md),
[development checks](docs/development.md) and [changelog](CHANGELOG.md).

---

## Author

MRIMSH

## License

[MIT](LICENSE), copyright 2026 MRIMSH.
Third-party VoxConverse benchmark annotations retain their separate
[CC-BY-4.0 license and attribution](tools/fixtures/voxconverse-dev-mini/README.md).

### Reliability and recovery

Doctor profiles, supported installs and wheel configuration: [development guide](docs/development.md).
Artifact versions, job write locks and `python -m diarrhizer recover "out/<job>"`:
[artifact contracts](docs/artifact-contracts.md). Reproducible synthetic ASR measurement:
[quality baseline](docs/quality-baseline.md).
Full DER with overlap, independent RTTM/UEM references and a reproducible VoxConverse mini-corpus:
[diarization evaluation](docs/diarization-quality.md).
OS/native RAM, whole-device VRAM and repeated CPU/CUDA performance measurements:
[benchmark performance](docs/benchmark-performance.md).
