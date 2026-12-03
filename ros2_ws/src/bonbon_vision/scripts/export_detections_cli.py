#!/usr/bin/env python3
"""
bonbon_vision: Detection History & Snapshot Manager CLI.

Usage:
  python3 export_detections_cli.py list [--limit 20]
  python3 export_detections_cli.py search --face Alice
  python3 export_detections_cli.py search --track person_0
  python3 export_detections_cli.py export --format csv --out detections.csv
  python3 export_detections_cli.py export --format json --out detections.json
  python3 export_detections_cli.py stats
  python3 export_detections_cli.py cleanup --older-than-days 7
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add package root to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from bonbon_vision.storage.snapshot_db import SnapshotDatabase
from bonbon_vision.storage.storage_guard import StorageGuard


def format_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def main():
    parser = argparse.ArgumentParser(description="BonBon Vision Snapshot & Detection History CLI")
    parser.add_argument(
        "--db",
        default="/home/arc/bon_bon_2/saved_detections/detections.db",
        help="Path to SQLite detections database (default: /home/arc/bon_bon_2/saved_detections/detections.db)",
    )
    parser.add_argument(
        "--storage-dir",
        default="/home/arc/bon_bon_2/saved_detections",
        help="Path to snapshot storage directory",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. List
    p_list = subparsers.add_parser("list", help="List recent detections")
    p_list.add_argument("--limit", type=int, default=20, help="Number of records to show")

    # 2. Search
    p_search = subparsers.add_parser("search", help="Search detections by face or track ID")
    p_search.add_argument("--face", type=str, help="Search by face/person name")
    p_search.add_argument("--track", type=str, help="Search by track ID")
    p_search.add_argument("--limit", type=int, default=50, help="Max results")

    # 3. Export
    p_export = subparsers.add_parser("export", help="Export detections to CSV or JSON")
    p_export.add_argument("--format", choices=["csv", "json"], default="csv", help="Output format")
    p_export.add_argument("--out", type=str, required=True, help="Output file path")

    # 4. Stats
    p_stats = subparsers.add_parser("stats", help="Show storage and detection statistics")

    # 5. Cleanup
    p_clean = subparsers.add_parser("cleanup", help="Purge older detections")
    p_clean.add_argument("--older-than-days", type=float, default=7.0, help="Purge data older than N days")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    db = SnapshotDatabase(args.db)
    guard = StorageGuard(storage_dir=args.storage_dir, database=db)

    if args.command == "stats":
        total_recs = db.total_records()
        img_mb = guard.current_image_mb
        total_mb = guard.current_storage_mb
        print("\n================ BonBon Vision Storage Stats ================")
        print(f" Database Path:       {args.db}")
        print(f" Storage Directory:   {args.storage_dir}")
        print(f" Total Saved Records: {total_recs}")
        print(f" Snapshot Image Size: {img_mb:.2f} MB")
        print(f" Total Storage Used:  {total_mb:.2f} MB")
        print(f" Disk Status Safe:    {guard.is_disk_safe()}")
        print("============================================================\n")

    elif args.command == "list":
        records = db.get_recent_detections(limit=args.limit)
        if not records:
            print("No detections found in database.")
            return

        print(f"\nRecent Detections (Last {len(records)}):")
        print("-" * 90)
        print(f"{'TIMESTAMP':<20} | {'TRACK ID':<12} | {'FACE ID':<15} | {'DIST (m)':<8} | {'IMAGE PATH'}")
        print("-" * 90)
        for r in records:
            ts_str = format_ts(r["timestamp"])
            face = r.get("face_id") or "unknown"
            dist = f"{r.get('distance_m', 0.0):.2f}"
            img = os.path.basename(r.get("full_image_path") or "")
            print(f"{ts_str:<20} | {r['track_id']:<12} | {face:<15} | {dist:<8} | {img}")
        print("-" * 90 + "\n")

    elif args.command == "search":
        records = []
        if args.face:
            records = db.get_detections_by_face(args.face, limit=args.limit)
        elif args.track:
            records = db.get_detections_by_track(args.track, limit=args.limit)
        else:
            print("Error: Specify either --face <name> or --track <id>")
            sys.exit(1)

        print(f"\nSearch Results ({len(records)} found):")
        print("-" * 90)
        for r in records:
            ts_str = format_ts(r["timestamp"])
            face = r.get("face_id") or "unknown"
            dist = f"{r.get('distance_m', 0.0):.2f}"
            print(f"[{ts_str}] Track={r['track_id']} Face={face} Dist={dist}m FullImg={r.get('full_image_path')}")
        print("-" * 90 + "\n")

    elif args.command == "export":
        records = db.get_recent_detections(limit=100000)
        if args.format == "json":
            with open(args.out, "w") as f:
                json.dump(records, f, indent=2)
            print(f"Exported {len(records)} records to JSON: {args.out}")
        elif args.format == "csv":
            if not records:
                print("No records to export.")
                return
            fieldnames = ["id", "timestamp", "track_id", "face_id", "confidence", "distance_m", "bearing_deg", "full_image_path", "crop_image_path"]
            with open(args.out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for r in records:
                    writer.writerow(r)
            print(f"Exported {len(records)} records to CSV: {args.out}")

    elif args.command == "cleanup":
        guard.ttl_days = args.older_than_days
        purged = guard.purge_ttl()
        print(f"Cleanup complete: Purged {purged} records and images older than {args.older_than_days} days.")

    db.close()


if __name__ == "__main__":
    main()
