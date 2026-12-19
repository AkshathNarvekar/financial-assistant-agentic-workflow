"""On-demand YouTube discovery for the Management Communication Agent
(Section 11/20). Two-step by design, matching "only run deep analysis for
an event selected for deeper investigation":

  1. search_company_videos() -- metadata only (title/channel/thumbnail/
     duration/view count), no video/audio downloaded. Cheap, safe to run
     for every company.
  2. download_audio() -- pulls the audio track of exactly ONE video the
     analyst picked, to a temp file, for the existing librosa pipeline to
     process. The temp file is the caller's responsibility to delete.

IMPORTANT CAVEAT: a keyword search cannot reliably tell an official company
investor call apart from a news channel's interview clip or an independent
YouTuber's stock-tip commentary. This module tags each result with a crude
reliability heuristic (channel name match against known business-news
outlets) but that is NOT a verification -- the UI must keep showing "verify
this is genuinely company management before analyzing" regardless of tag,
per Section 11's requirement to only use official investor
videos/interviews.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import yt_dlp

KNOWN_BUSINESS_NEWS_CHANNELS = {
    "cnbc-tv18", "cnbc tv18", "et now", "zee business", "ndtv profit",
    "bloombergquint", "bq prime", "moneycontrol", "cnbc awaaz", "business today",
    "stockadda", "trendlyne", "capitalmarket", "research bytes", "researchbytes",
}

MAX_ANALYZABLE_DURATION_SEC = 90 * 60  # 90 minutes -- avoid pulling a multi-hour stream

# YouTube's default web/tv extraction client intermittently throws
# "The page needs to be reloaded" (SABR streaming enforcement -- see
# https://github.com/yt-dlp/yt-dlp/issues/12482). Forcing the android
# client is a known, widely-used yt-dlp workaround that was verified working
# in this environment; kept as a constant so it's one place to update if
# YouTube changes behavior again.
_EXTRACTOR_ARGS = {"youtube": {"player_client": ["android"]}}


def _reliability_tag(company_name: str, channel: str) -> str:
    channel_l = (channel or "").lower()
    company_tokens = [t.lower() for t in re.findall(r"[A-Za-z]+", company_name) if len(t) > 3]
    if any(tok in channel_l for tok in company_tokens):
        return "possible_official_channel"
    if any(known in channel_l for known in KNOWN_BUSINESS_NEWS_CHANNELS):
        return "known_business_news"
    return "unverified"


def search_company_videos(company_name: str, max_results: int = 8) -> list[dict]:
    """Metadata-only search. Never downloads video/audio."""
    query = f"ytsearch{max_results}:{company_name} earnings call concall investor presentation management interview"
    opts = {"quiet": True, "extract_flat": True, "skip_download": True, "noplaylist": True,
            "extractor_args": _EXTRACTOR_ARGS}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(query, download=False)
    except Exception as e:
        return [{"error": str(e)}]

    results = []
    for e in info.get("entries", []) or []:
        channel = e.get("channel") or e.get("uploader") or ""
        results.append({
            "video_id": e.get("id"),
            "title": e.get("title"),
            "channel": channel,
            "url": e.get("url") or f"https://www.youtube.com/watch?v={e.get('id')}",
            "duration_sec": e.get("duration"),
            "view_count": e.get("view_count"),
            "thumbnail_url": (e.get("thumbnails") or [{}])[-1].get("url"),
            "reliability_tag": _reliability_tag(company_name, channel),
        })
    return results


def download_audio(video_url: str, max_duration_sec: int = MAX_ANALYZABLE_DURATION_SEC) -> dict:
    """Downloads ONLY the audio track of a single video to a temp .wav file.
    Caller must delete the returned path when done. Returns an error dict
    (never a fabricated path) if the video is missing, too long, or the
    download fails."""
    tmp_dir = tempfile.mkdtemp(prefix="forensic_audio_")
    out_template = str(Path(tmp_dir) / "%(id)s.%(ext)s")

    probe_opts = {"quiet": True, "skip_download": True, "noplaylist": True, "extractor_args": _EXTRACTOR_ARGS}
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            meta = ydl.extract_info(video_url, download=False)
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"error": f"Could not read video metadata: {e}"}

    duration = meta.get("duration") or 0
    if duration > max_duration_sec:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"error": f"Video is {duration/60:.0f} min, exceeds the {max_duration_sec/60:.0f} min analysis cap. Pick a shorter clip."}

    # Keep the native compressed audio (m4a/webm/opus, typically ~1-2MB per
    # minute) instead of transcoding to WAV -- librosa decodes compressed
    # formats directly via soundfile/audioread+ffmpeg, and re-encoding a
    # 90-minute concall to uncompressed WAV would balloon to ~900MB for no
    # benefit.
    dl_opts = {
        "quiet": True, "noplaylist": True, "format": "bestaudio/best",
        "outtmpl": out_template, "extractor_args": _EXTRACTOR_ARGS,
    }
    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.download([video_url])
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"error": f"Download failed: {e}"}

    audio_files = [p for p in Path(tmp_dir).iterdir() if p.is_file()]
    if not audio_files:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"error": "Audio download produced no output file."}

    return {
        "audio_path": str(audio_files[0]),
        "tmp_dir": tmp_dir,
        "title": meta.get("title"),
        "channel": meta.get("channel") or meta.get("uploader"),
        "upload_date": meta.get("upload_date"),
        "duration_sec": duration,
        "url": video_url,
    }
