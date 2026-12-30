"""FFmpeg adapter for audio normalization."""

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional, List, Sequence

# Environment variable used to override the FFmpeg executable path.
# See resolve_ffmpeg_path() for the full resolution order.
ENV_FFMPEG_PATH = "DIARRHIZER_FFMPEG_PATH"


def resolve_ffmpeg_path(explicit: Optional[str | Path] = None) -> Optional[str]:
    """Resolve the path to the FFmpeg executable.

    Resolution order:
        1. `explicit` argument (e.g. FFmpegAdapter(ffmpeg_path=...))
        2. `DIARRHIZER_FFMPEG_PATH` environment variable
        3. `ffmpeg` found on PATH (shutil.which)

    An override from (1) or (2) that points at a nonexistent file raises
    immediately instead of silently falling back to the next priority
    level - a misconfigured override should fail loudly, not get masked
    by a PATH lookup the user didn't intend to use.

    Returns:
        The resolved path as a string, or None if nothing on PATH resolves
        and no override was given.

    Raises:
        FileNotFoundError: `explicit` or the env var is set but the path
            does not point to an existing file.
    """
    if explicit is not None:
        explicit_path = Path(explicit)
        if not explicit_path.is_file():
            raise FileNotFoundError(
                f"FFmpeg not found at explicit path (ffmpeg_path argument): {explicit_path}"
            )
        return str(explicit_path)

    env_value = os.environ.get(ENV_FFMPEG_PATH)
    if env_value:
        env_path = Path(env_value)
        if not env_path.is_file():
            raise FileNotFoundError(
                f"FFmpeg not found at path from {ENV_FFMPEG_PATH}: {env_path}"
            )
        return str(env_path)

    return shutil.which("ffmpeg")


# [SEMANTIC-BEGIN] ADAPTER:MEDIA_PROBE
# @purpose: Read metadata for local media without decoding the whole recording
# @description: Prefer ffprobe beside the configured FFmpeg, then look on PATH. Request only
#   container duration/size and audio streams in input order, matching FFmpeg's audio-only mapping.
# @inputs: local media path
# @outputs: command argv for a caller-managed process that returns UTF-8 JSON
# @sideEffects: Checks executable paths; never starts a process or writes files itself
# @errors: FileNotFoundError if ffprobe or the configured FFmpeg executable is missing
# @see: ADAPTER:FFMPEG, GUI:MEDIA_INFO
def media_probe_command(path: Path) -> list[str]:
    ffmpeg = resolve_ffmpeg_path()
    probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    sibling = Path(ffmpeg).with_name(probe_name) if ffmpeg else None
    probe = str(sibling.resolve()) if sibling and sibling.is_file() else shutil.which(probe_name)
    if not probe:
        raise FileNotFoundError("FFprobe not found")
    return [
        probe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a",
        "-show_entries", "format=duration,size:stream=codec_name,sample_rate,channels,channel_layout:"
                         "stream_tags=title,language",
        "-of", "json", "-i", str(path.absolute()),
    ]
# [SEMANTIC-END] ADAPTER:MEDIA_PROBE


# [SEMANTIC-BEGIN] ADAPTER:VOICE_ENVELOPE
# @purpose: Provide a small amplitude preview for a selected local audio stream
# @description: Low-pass the absolute mono signal to 40 values per second before piping
#   float32 samples. The GUI never needs the full PCM or a temporary audio file.
# @inputs: local path and one-based stream index
# @outputs: command arguments for an asynchronous process, or an empty list without FFmpeg
# @see: GUI:VOICE_RECORDING, ADAPTER:FFMPEG
ENVELOPE_RATE = 40


def voice_envelope_command(path: Path, track: int) -> list[str]:
    if type(track) is not int or track < 1:
        raise ValueError("Invalid audio track")
    executable = resolve_ffmpeg_path()
    if not executable:
        return []
    return [executable, "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-i", str(path.absolute()), "-map", f"0:a:{track - 1}",
            "-af", "aformat=channel_layouts=mono,aeval=abs(val(0))", "-ac", "1",
            "-ar", str(ENVELOPE_RATE), "-f", "f32le", "pipe:1"]
# [SEMANTIC-END] ADAPTER:VOICE_ENVELOPE


def list_audio_encoders(ffmpeg_path: str) -> set[str]:
    """Names of the audio encoders this ffmpeg build ships (`ffmpeg -encoders`).

    Builds differ (e.g. an "essentials" build may lack an encoder a profile
    asks for), and ffmpeg only reports that once a job actually runs.

    Raises:
        RuntimeError: If ffmpeg cannot be run.
    """
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"Could not list ffmpeg encoders: {e}") from e
    # Lines look like " A....D libmp3lame    libmp3lame MP3 ..."; the capability
    # flags start with "A" for audio encoders. The legend above the list
    # (" A..... = Audio") has the same shape, hence the "=" check.
    encoders = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0].startswith("A") and parts[1] != "=":
            encoders.add(parts[1])
    return encoders


# [SEMANTIC-BEGIN] ADAPTER:FFMPEG
# @purpose: Wrap FFmpeg calls for audio normalization and format conversion
# @description: Provides a clean interface to FFmpeg for converting media files to WAV with optional profiles.
#   Locates the ffmpeg executable via resolve_ffmpeg_path(): explicit ffmpeg_path arg > DIARRHIZER_FFMPEG_PATH
#   env var > PATH lookup. split-stereo always writes the standard mono downmix to output_path in addition
#   to the per-channel _left/_right files, so every profile leaves the same primary file behind (see
#   _convert_split_stereo). encode() writes an extra file with caller-supplied encoder args (the archive
#   copy, see CONFIG:AUDIO_FORMATS), reading the original input and applying the same profile filter
#   chain (_profile_filter) as the working WAV. validate_split_input checks one stereo stream without
#   decoding the recording. encode(channel=...) extracts the channel before applying profile filters.
#   encode_tracks selects one-based audio streams explicitly; copyts/start_at_zero plus first_pts=0
#   retains the container timeline and pads delayed streams before independent ASR or playback mixing.
#   decode_excerpt reads a bounded part of an existing source, optionally selecting a one-based audio stream.
# @inputs: media paths, audio profile, encoder or excerpt options, optional FFmpeg override
# @outputs: converted paths or mono float PCM for an excerpt
# @sideEffects: Executes FFmpeg subprocess, creates output file(s) on disk, reads DIARRHIZER_FFMPEG_PATH env var
# @errors: RuntimeError if FFmpeg is missing or conversion fails; ValueError for unsupported channel input
# @see: STAGE:CONVERT, CONFIG:AUDIO_FORMATS, DIAGNOSTICS:DOCTOR, ADAPTER:SPEAKER_EMBEDDING
class FFmpegAdapter:
    """Adapter for FFmpeg audio conversion operations."""

    # Target audio format: WAV, mono, 16kHz
    TARGET_SAMPLE_RATE = 16000
    TARGET_CHANNELS = 1  # Mono

    # Audio profile filter presets
    PROFILE_RAW = "raw"
    PROFILE_VOICE_CALL = "voice-call"
    PROFILE_DENOISE_LIGHT = "denoise-light"
    PROFILE_SPLIT_STEREO = "split-stereo"

    def __init__(self, ffmpeg_path: Optional[str | Path] = None) -> None:
        """Initialize the FFmpeg adapter and verify FFmpeg availability.

        Args:
            ffmpeg_path: Explicit path to the ffmpeg executable. Takes priority
                over the DIARRHIZER_FFMPEG_PATH environment variable and PATH.
        """
        self._ffmpeg_path: Optional[str] = None
        self._verify_ffmpeg(ffmpeg_path)

    def _verify_ffmpeg(self, ffmpeg_path: Optional[str | Path] = None) -> None:
        """Resolve and verify FFmpeg is available (explicit arg > env var > PATH)."""
        try:
            resolved = resolve_ffmpeg_path(ffmpeg_path)
        except FileNotFoundError as e:
            raise RuntimeError(str(e)) from e

        if resolved is None:
            raise RuntimeError(
                "FFmpeg not found. Install FFmpeg and add it to your system PATH, "
                f"set the {ENV_FFMPEG_PATH} environment variable, or pass "
                "ffmpeg_path=... to FFmpegAdapter(). See: https://ffmpeg.org/download.html"
            )
        self._ffmpeg_path = resolved

    @property
    def ffmpeg_path(self) -> str:
        """Get the path to FFmpeg executable."""
        return self._ffmpeg_path or ""

    def decode_excerpt(self, input_path: Path, start: float, duration: float, track: int | None = None) -> bytes:
        """Read an excerpt as 16 kHz mono float32 little-endian PCM."""
        if not math.isfinite(start) or not math.isfinite(duration) or start < 0 or duration <= 0:
            raise ValueError("Invalid audio excerpt")
        if track is not None and (type(track) is not int or track < 1):
            raise ValueError("Invalid audio track")
        mapping = ["-map", f"0:a:{track - 1}"] if track is not None else []
        cmd = [self.ffmpeg_path, "-nostdin", "-v", "error", "-ss", f"{start:.6f}",
               "-protocol_whitelist", "file", "-i", str(input_path), *mapping, "-t", f"{duration:.6f}", "-vn", "-sn", "-dn",
               "-ac", str(self.TARGET_CHANNELS), "-ar", str(self.TARGET_SAMPLE_RATE), "-f", "f32le", "pipe:1"]
        try:
            return subprocess.run(
                cmd, capture_output=True, check=True, timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Не удалось извлечь фрагмент аудио: {detail}") from exc

    def convert_to_wav(
        self,
        input_path: str | Path,
        output_path: str | Path,
        audio_profile: str = PROFILE_RAW,
    ) -> Path | List[Path]:
        """Convert input media file to WAV with optional processing profile.

        Args:
            input_path: Path to input media file (any format FFmpeg supports)
            output_path: Path to output WAV file. For split-stereo this is still
                the path downstream stages read (a standard mono downmix is
                written here too), plus two extra per-channel files derived
                from its stem/suffix (see _convert_split_stereo).
            audio_profile: Audio preprocessing profile (raw, voice-call, denoise-light, split-stereo)

        Returns:
            Path to the converted audio file, or for split-stereo a list
            `[output_path, left_path, right_path]` - output_path is the same
            standard mono downmix every other profile produces, so downstream
            stages don't need to know which profile ran; left/right are
            per-channel artifacts consumed independently in me-others mode.

        Raises:
            RuntimeError: If FFmpeg conversion fails
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if audio_profile == self.PROFILE_SPLIT_STEREO:
            return self._convert_split_stereo(input_path, output_path)
        else:
            return self._convert_single_channel(input_path, output_path, audio_profile)

    def _convert_single_channel(
        self,
        input_path: Path,
        output_path: Path,
        audio_profile: str,
    ) -> Path:
        """Convert to single channel WAV with optional audio filters.

        Args:
            input_path: Path to input media file
            output_path: Path to output WAV file
            audio_profile: Audio processing profile

        Returns:
            Path to the converted audio file
        """
        # Build base command
        cmd = [
            self._ffmpeg_path,
            "-y",  # Overwrite output file if exists
            "-i", str(input_path),
            "-ac", str(self.TARGET_CHANNELS),  # Mono
            "-ar", str(self.TARGET_SAMPLE_RATE),  # 16kHz
            "-acodec", "pcm_s16le",  # 16-bit PCM
        ]

        # Add profile-specific audio filters
        audio_filter = self._profile_filter(audio_profile)
        if audio_filter:
            cmd.extend(["-af", audio_filter])

        cmd.append(str(output_path))

        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,  # 1 hour max for large files
            )
            return output_path
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"FFmpeg conversion failed: {e.stderr}"
            ) from e

    def _profile_filter(self, audio_profile: str) -> Optional[str]:
        """The -af chain an audio profile applies, or None for no filtering.

        Shared by the working WAV and the archive copy (see encode()), so both
        hold the same processed signal.
        """
        if audio_profile == self.PROFILE_VOICE_CALL:
            return "lowpass=7000,highpass=300,equalizer=f=3000:width_type=q:w=1:g=3"
        if audio_profile == self.PROFILE_DENOISE_LIGHT:
            # afftdn's noise_type/nt option is an enum (white/vinyl/shellac/
            # custom) - "auto" was never a valid value, so this profile
            # always failed the moment it actually ran (confirmed against
            # `ffmpeg -h filter=afftdn`). Dropping nt leaves the filter's own
            # default, "white", which is what a generic light-denoise preset
            # should use anyway.
            return "afftdn=nr=12"
        return None

    def encode(
        self,
        input_path: str | Path,
        output_path: str | Path,
        encoder_args: Sequence[str],
        audio_profile: str = PROFILE_RAW,
        channel: Optional[int] = None,
    ) -> Path:
        """Encode input media with caller-chosen output options (the archive copy).

        Reads the original input rather than the working WAV, so an archive can
        use a higher sample rate or more channels than the 16 kHz mono the
        pipeline processes, while still getting the same audio_profile filters.

        Args:
            input_path: Path to input media file
            output_path: Output file; its extension selects the container
            encoder_args: Output options, e.g. AudioFormat.encoder_args()
                (["-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-q:a", "5"])
            audio_profile: Audio profile whose filter chain to apply
            channel: Keep only this input channel (0 = left, 1 = right), then apply profile filters

        Returns:
            output_path

        Raises:
            RuntimeError: If FFmpeg encoding fails
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [self._ffmpeg_path, "-y", "-i", str(input_path)]
        filters = [f"pan=mono|c0=c{channel}"] if channel is not None else []
        if profile_filter := self._profile_filter(audio_profile):
            filters.append(profile_filter)
        audio_filter = ",".join(filters)
        if audio_filter:
            cmd.extend(["-af", audio_filter])
        cmd.extend(encoder_args)
        cmd.append(str(output_path))

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=3600)
            return output_path
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg encoding to {output_path.name} failed: {e.stderr}") from e

    def _convert_split_stereo(self, input_path: Path, output_path: Path) -> List[Path]:
        """Split stereo audio into separate left/right channel files, and also
        write the standard mono downmix to output_path itself.

        The mix remains available for mixed-mode processing and playback.
        Explicit me-others processing reads the two full-length channel files.

        Args:
            input_path: Path to input media file
            output_path: Path to the standard mono downmix (left/right
                filenames are derived from its stem/suffix)

        Returns:
            List of paths to converted audio files [output_path, left, right]
        """
        stem = output_path.stem
        suffix = output_path.suffix
        parent = output_path.parent

        left_path = parent / f"{stem}_left{suffix}"
        right_path = parent / f"{stem}_right{suffix}"

        # Standard mono downmix, same as the raw profile - lets every
        # downstream stage read audio/normalized.wav regardless of profile.
        cmd_mono = [
            self._ffmpeg_path,
            "-y",
            "-i", str(input_path),
            "-ac", str(self.TARGET_CHANNELS),
            "-ar", str(self.TARGET_SAMPLE_RATE),
            "-acodec", "pcm_s16le",
            str(output_path),
        ]

        # Extract left/right channels. -map_channel is deprecated and this
        # build of ffmpeg (9.0) rejects it outright ("Unrecognized option
        # 'map_channel'") - confirmed against a real binary, not just docs.
        # The `pan` audio filter is the modern replacement: pan=mono|c0=c0
        # takes input channel 0 (left) as the sole output channel, c1 (right)
        # likewise.
        cmd_left = [
            self._ffmpeg_path,
            "-y",
            "-i", str(input_path),
            "-af", "pan=mono|c0=c0",  # Left channel
            "-ar", str(self.TARGET_SAMPLE_RATE),
            "-acodec", "pcm_s16le",
            str(left_path),
        ]

        # Extract right channel
        cmd_right = [
            self._ffmpeg_path,
            "-y",
            "-i", str(input_path),
            "-af", "pan=mono|c0=c1",  # Right channel
            "-ar", str(self.TARGET_SAMPLE_RATE),
            "-acodec", "pcm_s16le",
            str(right_path),
        ]

        try:
            subprocess.run(cmd_mono, capture_output=True, text=True, check=True, timeout=3600)
            subprocess.run(cmd_left, capture_output=True, text=True, check=True, timeout=3600)
            subprocess.run(cmd_right, capture_output=True, text=True, check=True, timeout=3600)
            return [output_path, left_path, right_path]
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"FFmpeg split-stereo conversion failed: {e.stderr}"
            ) from e

    def validate_split_input(self, input_path: str | Path) -> None:
        """Require one actual stereo stream; identical L/R contents cannot be detected here."""
        streams = self._input_audio_streams(input_path)
        if len(streams) != 1 or not re.search(r"\bstereo\b|\b2 channels\b", streams[0]):
            raise ValueError("L/R mode requires one stereo audio stream. For separate audio tracks, "
                             "select channel_source=tracks and choose your/others audio track numbers.")

    def _input_audio_streams(self, input_path: str | Path) -> list[str]:
        result = subprocess.run([self._ffmpeg_path, "-hide_banner", "-i", str(input_path)],
                                capture_output=True, text=True, check=False, timeout=30)
        return re.findall(r"Stream[^\r\n]*Audio:[^\r\n]*", result.stderr)

    def validate_track_input(self, input_path: str | Path, tracks: Sequence[int]) -> None:
        """Check one-based audio-track ordinals (video streams do not count)."""
        count = len(self._input_audio_streams(input_path))
        if not tracks or any(type(track) is not int or not 1 <= track <= count for track in tracks):
            raise ValueError(f"Selected audio tracks {list(tracks)} are unavailable; file has {count} audio track(s). "
                             "Number audio tracks from 1, excluding video streams.")

    def encode_tracks(self, input_path: str | Path, output_path: str | Path,
                      encoder_args: Sequence[str], tracks: Sequence[int], audio_profile: str = PROFILE_RAW) -> Path:
        """Encode one selected track or a synchronized mix of selected tracks, without trimming pauses."""
        if not tracks or any(type(track) is not int or track < 1 for track in tracks):
            raise ValueError("Audio track numbers must be positive integers")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self._ffmpeg_path, "-y", "-copyts", "-start_at_zero", "-i", str(input_path)]
        filters = "aresample=async=1:first_pts=0,aformat=channel_layouts=mono"
        profile_filter = self._profile_filter(audio_profile)
        if len(tracks) == 1:
            cmd += ["-map", f"0:a:{tracks[0] - 1}", "-af",
                    filters + ("," + profile_filter if profile_filter else "")]
        else:
            graph = ";".join(f"[0:a:{track - 1}]{filters}[voice{i}]" for i, track in enumerate(tracks))
            graph += ";" + "".join(f"[voice{i}]" for i in range(len(tracks)))
            graph += f"amix=inputs={len(tracks)}:duration=longest:dropout_transition=0"
            graph += ("," + profile_filter if profile_filter else "") + "[playback]"
            cmd += ["-filter_complex", graph, "-map", "[playback]"]
        cmd += [*encoder_args, str(output_path)]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=3600)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"FFmpeg audio-track extraction failed: {exc.stderr}") from exc
        return output_path

    def get_audio_info(self, input_path: str | Path) -> dict:
        """Get audio information from a media file.

        Args:
            input_path: Path to input media file

        Returns:
            Dictionary with audio properties (duration, sample_rate, channels, codec, etc.)
        """
        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        cmd = [
            self._ffmpeg_path,
            "-i", str(input_path),
            "-f", "null",
            "-",
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            stderr = result.stderr

            # Parse audio info from FFmpeg output
            info: dict = {
                "path": str(input_path),
                "exists": True,
            }

            # Parse duration (format: Duration: HH:MM:SS.ms)
            duration_match = re.search(r'Duration: (\d{2}):(\d{2}):(\d{2})\.(\d{2})', stderr)
            if duration_match:
                hours, minutes, seconds, centiseconds = duration_match.groups()
                total_seconds = (
                    int(hours) * 3600
                    + int(minutes) * 60
                    + int(seconds)
                    + int(centiseconds) / 100
                )
                info["duration_seconds"] = round(total_seconds, 2)

            # Parse audio stream info (format: Stream #0:0: Audio: codec_name, ...)
            audio_stream_match = re.search(r'Stream.*Audio: (\w+)', stderr)
            if audio_stream_match:
                info["codec"] = audio_stream_match.group(1)

            # Parse sample rate (format: ... Hz, ...)
            sample_rate_match = re.search(r'(\d+) Hz', stderr)
            if sample_rate_match:
                info["sample_rate"] = int(sample_rate_match.group(1))

            # Parse channel layout (format: stereo, 5.1(side), etc.)
            channel_match = re.search(r'(stereo|mono|(\d+(\.\d+)? ch))', stderr)
            if channel_match:
                info["channels"] = channel_match.group(1)

            return info
        except Exception as e:
            return {"path": str(input_path), "exists": True, "error": str(e)}


# [SEMANTIC-END] ADAPTER:FFMPEG


# Module-level convenience function
def convert_audio(
    input_path: str | Path,
    output_path: str | Path,
    audio_profile: str = "raw",
) -> Path | List[Path]:
    """Convenience function to convert audio using FFmpeg.

    Args:
        input_path: Path to input media file
        output_path: Path to output WAV file
        audio_profile: Audio preprocessing profile

    Returns:
        Path to the converted audio file or list of paths for split-stereo
    """
    adapter = FFmpegAdapter()
    return adapter.convert_to_wav(input_path, output_path, audio_profile)
