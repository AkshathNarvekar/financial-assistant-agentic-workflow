"""
export_summary_report.py
========================
Consolidates all human-readable reports, configuration files, econometric
scorecards, and agent contracts from the output directory into a single,
auditable .txt file.

Usage:
    python export_summary_report.py
    python export_summary_report.py --out-dir ./bandforge_out --output-file ./full_audit_summary.txt
"""

# shankh

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def summarize_parquet(path: Path) -> str:
    """Extract structural metadata from parquet without raw dumping."""
    try:
        df = pd.read_parquet(path)
        out = [
            f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns",
            f"Columns: {', '.join(df.columns.tolist()[:15])}{' ...' if len(df.columns) > 15 else ''}",
        ]
        if "Date" in df.columns:
            out.append(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
        if "Ticker" in df.columns:
            tickers = df["Ticker"].unique()
            out.append(f"Tickers ({len(tickers)}): {', '.join(map(str, tickers[:10]))}{' ...' if len(tickers) > 10 else ''}")
        return "\n".join(out)
    except Exception as exc:  # noqa: BLE001
        return f"Error reading parquet: {exc}"


def build_consolidated_txt(
    out_dir: Path,
    output_file: Path,
    include_parquet_meta: bool = True,
) -> Path:
    out_dir = Path(out_dir).resolve()
    output_file = Path(output_file).resolve()

    if not out_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")

    lines: list[str] = []
    banner = "=" * 80
    sub_banner = "-" * 80

    lines.append(banner)
    lines.append("  SHANKH / BANDFORGE — CONSOLIDATED AUDIT & OUTPUT REPORT")
    lines.append(f"  Generated at (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Source Directory  : {out_dir}")
    lines.append(f"  Export Destination: {output_file}")
    lines.append(banner)
    lines.append("\n")

    # Priority file ordering
    priority_order = [
        "config.json",
        "config_holdout.json",
        "corridor_scorecard.csv",
        "holdout_*_scorecard.csv",
        "retained_features.json",
        "trained_tickers.txt",
        "universe_manifest.csv",
        "feature_eda_summary.csv",
        "agent_tool_sample_payload.json",
        "agent_tool_schema.json",
        "meta_h*.json",
    ]

    all_files = sorted([p for p in out_dir.rglob("*") if p.is_file()])
    # Exclude output file itself if located inside out_dir
    all_files = [p for p in all_files if p.resolve() != output_file]

    # Partition readable files
    text_extensions = {".csv", ".json", ".txt"}
    readable_files: list[Path] = [p for p in all_files if p.suffix.lower() in text_extensions]
    parquet_files: list[Path] = [p for p in all_files if p.suffix.lower() == ".parquet"]
    figure_files: list[Path] = [p for p in all_files if p.suffix.lower() == ".html"]

    # Table of Contents
    lines.append("TABLE OF CONTENTS")
    lines.append(sub_banner)
    for idx, p in enumerate(readable_files, 1):
        rel = p.relative_to(out_dir)
        lines.append(f"  {idx:2d}. [REPORT] {rel}")
    if include_parquet_meta and parquet_files:
        lines.append(f"  --. [DATASETS] {len(parquet_files)} Parquet tables (metadata summarized)")
    if figure_files:
        lines.append(f"  --. [FIGURES] {len(figure_files)} Interactive HTML Dashboards generated")
    lines.append("\n" + banner + "\n")

    # 1. Process Text / CSV / JSON files
    for p in readable_files:
        rel = p.relative_to(out_dir)
        lines.append(banner)
        lines.append(f"FILE: {rel}")
        lines.append(f"TYPE: {p.suffix.upper()} | SIZE: {p.stat().st_size:,} bytes")
        lines.append(sub_banner)

        try:
            if p.suffix.lower() == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                formatted_json = json.dumps(data, indent=2, default=str)
                lines.append(formatted_json)

            elif p.suffix.lower() == ".csv":
                df = pd.read_csv(p)
                if len(df) <= 100:
                    lines.append(df.to_string(index=False))
                else:
                    lines.append(f"[Preview: Showing first 40 and last 10 rows of {len(df):,} total rows]\n")
                    preview = pd.concat([df.head(40), df.tail(10)])
                    lines.append(preview.to_string(index=False))

            elif p.suffix.lower() == ".txt":
                lines.append(p.read_text(encoding="utf-8").strip())

        except Exception as exc:  # noqa: BLE001
            lines.append(f"[Error reading file: {exc}]")

        lines.append("\n\n")

    # 2. Process Parquet metadata summaries
    if include_parquet_meta and parquet_files:
        lines.append(banner)
        lines.append("DATASET INVENTORY (PARQUET TABLES METADATA)")
        lines.append(sub_banner)
        for p in parquet_files:
            rel = p.relative_to(out_dir)
            lines.append(f"\n--> {rel} ({p.stat().st_size / (1024*1024):.2f} MB)")
            lines.append(summarize_parquet(p))
            lines.append("-" * 40)
        lines.append("\n\n")

    # 3. Interactive figures inventory
    if figure_files:
        lines.append(banner)
        lines.append("INTERACTIVE HTML DASHBOARDS (CDN PLOTLY ARTIFACTS)")
        lines.append(sub_banner)
        for p in figure_files:
            rel = p.relative_to(out_dir)
            lines.append(f"  * {rel} ({p.stat().st_size / 1024:.1f} KB)")
        lines.append("\n\n")

    lines.append(banner)
    lines.append("  END OF CONSOLIDATED AUDIT REPORT")
    lines.append(banner + "\n")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines), encoding="utf-8")
    return output_file


def _cli() -> None:
    p = argparse.ArgumentParser(description="Export all readable results to a single .txt file")
    p.add_argument(
        "--out-dir",
        default="./bandforge_out",
        help="Input artifact directory (default: ./bandforge_out)",
    )
    p.add_argument(
        "--output-file",
        default="./full_audit_summary.txt",
        help="Path for output consolidated text file (default: ./full_audit_summary.txt)",
    )
    a = p.parse_args()

    out_path = build_consolidated_txt(Path(a.out_dir), Path(a.output_file))
    print(f"\n[export] Consolidated report written to -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    _cli()