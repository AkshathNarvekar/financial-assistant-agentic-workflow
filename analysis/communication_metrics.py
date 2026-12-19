"""Section 20/11: observable audio features only. No sentiment, no
psychological inference -- speech-rate/pause measurements compared against
the same speaker's own historical baseline, nothing else.

Requires librosa (installed). Video/gesture/gaze features (Section 11)
additionally require opencv-python + a face-landmark model (mediapipe or
dlib), which are NOT installed in this environment -- video features return
"not_available" rather than being faked.
"""
from __future__ import annotations

import json
from typing import Optional

try:
    import librosa
    import numpy as np
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


def extract_audio_features(audio_path: str) -> Optional[dict]:
    """Real, observable features from an audio file: total duration, a
    speech-rate proxy (onset events per second of voiced audio), and pause
    count/ratio (silent-interval detection). Not a transcript, not a
    sentiment score."""
    if not LIBROSA_AVAILABLE:
        return None
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
    except Exception as e:
        return {"error": f"Could not load audio: {e}"}

    total_duration_sec = round(len(y) / sr, 2)

    non_silent = librosa.effects.split(y, top_db=30)
    voiced_samples = sum(end - start for start, end in non_silent)
    voiced_duration_sec = voiced_samples / sr
    pause_count = max(len(non_silent) - 1, 0)
    pause_ratio = round(1 - (voiced_duration_sec / total_duration_sec), 3) if total_duration_sec else None

    onset_env = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    speech_rate_proxy = round(len(onset_env) / voiced_duration_sec, 3) if voiced_duration_sec else None

    return {
        "total_duration_sec": total_duration_sec,
        "voiced_duration_sec": round(voiced_duration_sec, 2),
        "pause_count": pause_count,
        "pause_ratio": pause_ratio,
        "speech_rate_proxy_onsets_per_sec": speech_rate_proxy,
    }


def compare_to_baseline(current: dict, history: list[dict]) -> dict:
    """`history` = prior observations for the SAME speaker, oldest first,
    NOT including `current`. Returns percentage deviation from the median
    of prior observations -- never an absolute judgment."""
    if not history:
        return {"status": "no_baseline", "reason": "First observation for this speaker -- nothing to compare against yet."}

    def _median(key):
        vals = [h[key] for h in history if h.get(key) is not None]
        return sorted(vals)[len(vals) // 2] if vals else None

    baseline_rate = _median("speech_rate_proxy")
    baseline_pause_ratio = _median("pause_ratio")

    deviations = {}
    if baseline_rate and current.get("speech_rate_proxy_onsets_per_sec") is not None:
        deviations["speech_rate_deviation_pct"] = round(
            (current["speech_rate_proxy_onsets_per_sec"] - baseline_rate) / baseline_rate * 100, 1)
    if baseline_pause_ratio and current.get("pause_ratio") is not None:
        deviations["pause_ratio_deviation_pct"] = round(
            (current["pause_ratio"] - baseline_pause_ratio) / baseline_pause_ratio * 100, 1)

    return {
        "status": "compared",
        "baseline_observations": len(history),
        "baseline_speech_rate_median": baseline_rate,
        "baseline_pause_ratio_median": baseline_pause_ratio,
        "deviations": deviations,
    }
