"""Diarize stage for speaker diarization."""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from diarrhizer.adapters.whisperx import WhisperXDiarizeAdapter
from diarrhizer.artifacts import SCHEMA_VERSION, provenance
from diarrhizer.audio_formats import find_job_audio
from diarrhizer.export.speakers import normalize_speaker_id
from diarrhizer.pipeline.cache import config_mismatch, is_stale
from diarrhizer.pipeline.channels import (
    CHANNEL_DEFAULTS,
    channel_audio,
    channel_settings,
)
from diarrhizer.pipeline.voice_refinement import (
    job_voice_references,
    refine_diarization,
    voice_reference_key,
)
from diarrhizer.utils import read_json, write_json_atomic

if TYPE_CHECKING:
    from diarrhizer.pipeline.runner import JobContext

logger = logging.getLogger(__name__)


# [SEMANTIC-BEGIN] STAGE:DIARIZE
# @purpose: Perform speaker diarization using WhisperX/pyannote
# @description: Consumes normalized WAV from convert stage and produces speaker segments.
#   Once a keep_wav=false audio format dropped the WAV, decodes the archive copy instead
#   (find_job_audio); cache staleness stays keyed on the WAV, so dropping it never invalidates diarization.
#   preflight() (called by the runner before any stage runs) fails fast when diarization will have to
#   run - not cached, or forced - and no HF token is set, instead of failing after the transcription.
#   Stored JSON includes schema_version and installed-package provenance; cache_version stays algorithm-specific.
#   Me-others mode diarizes only the opposite channel; speaker limits count only the other participants.
#   One-on-one writes an explicit model-free result and never checks HF credentials or loads pyannote.
#   Separated modes do not depend on a playback mix for cache freshness.
#   Audio-track source choices are recorded in metadata and participate in cache validation.
#   With compatible team profiles, a local refinement pass splits mixed labels on solo speech
#   and separates label proposals, time-specific reviews and boundary-verified corrections.
#   The reference set participates in cache validation. A failed refinement publishes
#   the complete pyannote result and is retried on the next diarization run.
# @inputs: artifacts/audio/normalized.wav (or artifacts/audio/archive.<ext>)
# @outputs: artifacts/diar/diarization.json
# @sideEffects: Loads pyannote model, writes diarization JSON to disk, unloads the
#   model and clears the CUDA cache when the stage finishes,
#   logs progress via logging (INFO, extra={"stage": "diarize"})
# @errors: RuntimeError if HF_TOKEN missing, FileNotFoundError
# @see: ADAPTER:WHISPERX_DIARIZE, STAGE:CONVERT, ARTIFACTS:JOB_AUDIO, PIPELINE:RUNNER, DIARIZE:VOICE_PROFILES
class DiarizeStage:
    """Stage for performing speaker diarization."""

    # Stage name for identification
    NAME = "diarize"

    # Output paths relative to job directory
    DIAR_DIR = "diar"
    DIARIZATION_JSON = "diar/diarization.json"

    # Input artifact path (from convert stage)
    INPUT_WAV = "audio/normalized.wav"

    def __init__(
        self,
        device: str = "cuda",
        min_speakers: int = 1,
        max_speakers: int = 10,
    ) -> None:
        """Initialize the diarize stage.

        Args:
            device: Device to use ("cuda" or "cpu")
            min_speakers: Minimum number of expected speakers
            max_speakers: Maximum number of expected speakers
        """
        self._diarize_adapter: WhisperXDiarizeAdapter | None = None
        self._device = device
        self._min_speakers = min_speakers
        self._max_speakers = max_speakers

    def preflight(self, job: "JobContext") -> None:
        """Raise before the pipeline starts if diarization will have to run
        but cannot: the token check otherwise only happens once transcription
        (often the longest stage) has already finished.
        """
        if job.config.channel_mode == "me-others" and job.config.one_on_one:
            return
        forced = job.config.force or job.config.force_stage == self.NAME
        if not forced and self.is_cache_valid(job):
            return
        if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")):
            raise RuntimeError(
                "HuggingFace token is required for diarization, and none is set "
                "(HF_TOKEN or HUGGINGFACE_HUB_TOKEN; the GUI saves it under Settings). "
                "Get one at https://huggingface.co/settings/tokens - or run without "
                "diarization (GUI: \"recognition only\"; CLI: --to-stage transcribe)."
            )

    def configure(self, device: str, min_speakers: int, max_speakers: int) -> None:
        """Configure diarization parameters.

        Args:
            device: Device to use ("cuda" or "cpu")
            min_speakers: Minimum number of expected speakers
            max_speakers: Maximum number of expected speakers
        """
        self._device = device
        self._min_speakers = min_speakers
        self._max_speakers = max_speakers
        # Reset adapter to use new settings
        self._diarize_adapter = None

    @property
    def diarize_adapter(self) -> WhisperXDiarizeAdapter:
        """Get or create diarize adapter (lazy initialization)."""
        if self._diarize_adapter is None:
            self._diarize_adapter = WhisperXDiarizeAdapter(
                device=self._device,
                min_speakers=self._min_speakers,
                max_speakers=self._max_speakers,
            )
        return self._diarize_adapter

    def run(self, job: "JobContext") -> dict:
        """Run the diarize stage.

        Args:
            job: Job context containing input path and configuration

        Returns:
            Dictionary with stage output paths and metadata
        """
        job_dir = job.job_dir
        config = job.config

        # The working WAV while it exists, else the archive copy a keep_wav=false
        # format left behind (ARTIFACTS:JOB_AUDIO).
        model_free = config.channel_mode == "me-others" and config.one_on_one
        if model_free:
            audio_input = None
        elif config.channel_mode == "me-others":
            other_channel = "right" if config.my_channel == "left" else "left"
            audio_input = channel_audio(job_dir, other_channel)
        else:
            audio_input = find_job_audio(job_dir) or job_dir / self.INPUT_WAV

        # Build output paths
        diar_output = job_dir / self.DIARIZATION_JSON

        logger.info(f"[{self.NAME}] Diarizing: {audio_input or 'channel labels only'}", extra={"stage": self.NAME})

        # Check if input exists
        if audio_input is not None and not audio_input.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_input}. "
                "Please run the convert stage first."
            )

        # Ensure output directory exists
        diar_output.parent.mkdir(parents=True, exist_ok=True)

        # Configure adapter with job-specific settings
        device = config.device
        min_speakers = config.min_speakers
        max_speakers = config.max_speakers

        # Apply configuration (resets adapter if settings changed)
        self.configure(
            device=device,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Run diarization
        start_time = datetime.now()

        try:
            if model_free:
                logger.info("[%s] One-on-one: speakers are defined by channels; no diarization model",
                            self.NAME, extra={"stage": self.NAME})
                result = {"segments": [], "num_speakers": 1, "speakers": ["Speaker_00"]}
            else:
                result = self.diarize_adapter.diarize(audio_path=str(audio_input))
        except RuntimeError as e:
            raise RuntimeError(
                f"Diarization failed: {e}"
            ) from e
        finally:
            if self._diarize_adapter is not None:
                self._diarize_adapter.unload()
                self._diarize_adapter = None

        profiles = self._refine_with_profiles(job_dir, audio_input, result) if audio_input is not None else {}
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        # Prepare diarization data
        diar_data = {
            "schema_version": SCHEMA_VERSION,
            "provenance": provenance(),
            "stage": self.NAME,
            "segments": result.get("segments", []),
            "num_speakers": result.get("num_speakers", 0),
            "speakers": result.get("speakers", []),
            "metadata": {
                **channel_settings(config),
                **({"voice_refinement": profiles} if profiles else {}),
                "model_free": model_free,
                "input_audio": str(audio_input) if audio_input is not None else None,
                "output_path": str(diar_output),
                "device": device,
                "min_speakers": min_speakers,
                "max_speakers": max_speakers,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_seconds": duration,
            },
        }

        # Write diarization to JSON
        write_json_atomic(diar_output, diar_data)

        logger.info(f"[{self.NAME}] Completed in {duration:.2f}s", extra={"stage": self.NAME})
        logger.info(
            f"[{self.NAME}] Speakers detected: {result.get('num_speakers', 0)}",
            extra={"stage": self.NAME},
        )
        logger.info(f"[{self.NAME}] Output: {diar_output}", extra={"stage": self.NAME})

        return {
            "stage": self.NAME,
            "status": "completed",
            "output_path": str(diar_output),
            "num_speakers": result.get("num_speakers", 0),
            "duration_seconds": duration,
        }

    def _refine_with_profiles(self, job_dir: Path, audio: Path, result: dict) -> dict:
        key = None
        try:
            references = job_voice_references(job_dir)
            key = voice_reference_key(references)
            if not key:
                return {}
            original = result.get("segments", [])
            review = []
            verified = []
            segments, matches = refine_diarization(original, audio, references, review=review, verified=verified)
            if segments is not original:
                speakers = sorted({normalize_speaker_id(seg["speaker"]) for seg in segments})
                result.update(segments=segments, speakers=speakers, num_speakers=len(speakers))
            return {"reference_key": key, "status": "complete", "matches": matches,
                    **({"verified": verified} if verified else {}),
                    **({"review": review} if review else {})}
        except Exception as exc:
            logger.warning("Voice profile refinement failed. Using pyannote intervals. %s",
                           exc, extra={"stage": self.NAME})
            return {"reference_key": key, "status": "unavailable"}

    def get_artifact_paths(self, job_dir: Path) -> dict:
        """Get the expected artifact paths for this stage.

        Args:
            job_dir: Job directory path

        Returns:
            Dictionary of artifact name to path
        """
        return {
            "input_audio": job_dir / self.INPUT_WAV,
            "diarization": job_dir / self.DIARIZATION_JSON,
        }

    def get_output_paths(self, job_dir: Path) -> dict:
        """Get only the artifact paths this stage produces (not its inputs).

        Args:
            job_dir: Job directory path

        Returns:
            Dictionary of output artifact name to path
        """
        return {"diarization": job_dir / self.DIARIZATION_JSON}

    def is_cache_valid(self, job: "JobContext") -> bool:
        """Check if output exists, matches speaker-range config, and is newer than the input wav."""
        job_dir = job.job_dir
        artifacts = self.get_artifact_paths(job_dir)
        if is_stale(
            outputs=list(self.get_output_paths(job_dir).values()),
            inputs=[] if job.config.channel_mode == "me-others" else [artifacts["input_audio"]],
        ):
            return False
        data = read_json(artifacts["diarization"])
        if not isinstance(data, dict):
            return False
        meta = data.get("metadata") or {}
        if not isinstance(meta, dict):
            return False
        for key, expected_value in channel_settings(job.config).items():
            default = CHANNEL_DEFAULTS[key]
            if meta.get(key, default) != expected_value:
                return False
        if job.config.channel_mode == "me-others" and not job.config.one_on_one:
            other = "right" if job.config.my_channel == "left" else "left"
            source = find_job_audio(job_dir, suffix=f"_{other}")
            if source is not None and is_stale(outputs=[artifacts["diarization"]], inputs=[source]):
                return False
        if not (job.config.channel_mode == "me-others" and job.config.one_on_one):
            refinement = meta.get("voice_refinement") or {}
            if not isinstance(refinement, dict):
                return False
            try:
                expected_key = voice_reference_key(job_voice_references(job_dir))
            except (OSError, ValueError, OverflowError):
                expected_key = None
            if refinement.get("reference_key") != expected_key:
                return False
            if expected_key and refinement.get("status") != "complete":
                return False
        stored = {
            "min_speakers": meta.get("min_speakers"),
            "max_speakers": meta.get("max_speakers"),
        }
        expected = {
            "min_speakers": job.config.min_speakers,
            "max_speakers": job.config.max_speakers,
        }
        return not config_mismatch(stored, expected)


# [SEMANTIC-END] STAGE:DIARIZE
