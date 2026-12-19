"""Management Communication Agent -- Section 20.

Deliberately NOT run automatically for every company (per spec: "Only run
deep video/audio analysis for companies/events selected for deeper
investigation"). Call run() with a local audio file path to get real
observable-feature output; without one it reports not_run rather than
fabricating figures.

Video/gaze/gesture features need opencv-python + a face-landmark model,
which are not installed in this environment -- video_features is always
"not_available" until that dependency is added.
"""
from __future__ import annotations

import json
import shutil
from typing import Optional

from analysis.communication_metrics import extract_audio_features, compare_to_baseline, LIBROSA_AVAILABLE
from data.ingestion.video_search import search_company_videos, download_audio
from database import repository as repo

AGENT_NAME = "communication"


def search_videos(company_name: str, max_results: int = 8) -> list[dict]:
    """Metadata-only YouTube search for candidate management-communication
    videos. See data/ingestion/video_search.py's module docstring for the
    reliability-tagging caveat -- these are search hits, not verified
    official sources."""
    return search_company_videos(company_name, max_results)


def run_from_youtube(company_name: str, symbol: str, db_path: str, company_id: int,
                      video_url: str, speaker_label: Optional[str] = None) -> dict:
    """Downloads exactly the one selected video's audio, runs the same
    pipeline as run(), and deletes the temp file/dir afterward regardless of
    outcome -- the raw media is never retained, only the extracted features."""
    dl = download_audio(video_url)
    if "error" in dl:
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "data_unavailable", "reason": dl["error"], "signals": [],
        }
    try:
        source_label = dl.get("title") or video_url
        result = run(company_name, symbol, db_path, company_id,
                     audio_path=dl["audio_path"], speaker_label=speaker_label,
                     source_label=source_label, source_url=video_url)
        result["video_metadata"] = {k: v for k, v in dl.items() if k not in ("audio_path", "tmp_dir")}
        return result
    finally:
        shutil.rmtree(dl["tmp_dir"], ignore_errors=True)


def run(company_name: str, symbol: str, db_path: str, company_id: int,
        audio_path: Optional[str] = None, speaker_label: Optional[str] = None,
        source_label: str = "", source_url: Optional[str] = None) -> dict:
    if not audio_path:
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "not_run",
            "reason": "No audio/video file provided. This agent only runs on-demand for a specific selected event, per Section 20.",
            "video_features": "not_available (opencv/mediapipe not installed in this build)",
            "signals": [],
        }

    if not LIBROSA_AVAILABLE:
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "data_unavailable",
            "reason": "librosa is not installed in this environment.",
            "signals": [],
        }

    features = extract_audio_features(audio_path)
    if not features or "error" in (features or {}):
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "data_unavailable",
            "reason": (features or {}).get("error", "Could not extract audio features."),
            "signals": [],
        }

    speaker = speaker_label or "unspecified_speaker"
    history = repo.get_communication_baseline(db_path, company_id, speaker)
    comparison = compare_to_baseline(
        {"speech_rate_proxy_onsets_per_sec": features["speech_rate_proxy_onsets_per_sec"], "pause_ratio": features["pause_ratio"]},
        history,
    )

    repo.add_communication_observation(
        db_path, company_id, speaker, source_label,
        features["total_duration_sec"], features["speech_rate_proxy_onsets_per_sec"],
        features["pause_count"], features["pause_ratio"], json.dumps(features),
    )

    return {
        "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
        "status": "complete",
        "speaker": speaker,
        "source_label": source_label,
        "audio_features": features,
        "video_features": "not_available (opencv/mediapipe not installed in this build)",
        "baseline_comparison": comparison,
        "signals": [{
            "signal_id": "COMM-001",
            "name": "Observable Communication Deviation",
            "status": "triggered" if comparison.get("deviations") else "not_triggered",
            "observation": f"Deviation vs personal baseline: {comparison.get('deviations', {})}" if comparison["status"] == "compared" else comparison["reason"],
            "calculation": comparison,
            "confidence": "low" if comparison["status"] == "compared" and len(history) < 3 else "medium",
            "evidence": [{"source_name": "YouTube" if source_url else "Provided audio/video file",
                          "url": source_url, "document_title": source_label,
                          "label": "Open Video ↗" if source_url else None}],
        }],
    }
