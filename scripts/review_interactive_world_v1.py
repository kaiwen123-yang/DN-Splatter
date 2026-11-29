#!/usr/bin/env python3
"""Recompute descriptive v1 audit tables; no training, no new ground truth."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

SOURCE_COMMIT = "74f5ccd5122fba5ca0c6843749dd0fa8cc3c6d20"
SOURCE_PATH = "reports/interactive-world/20261128-v1/final/metrics.json"
SOURCE_BLOBS = {
    "metrics": "f8c300219e3d62e99217758391e1bc21aa0c0bcc",
    "status": "c5a62863d9a83cacd5e052f173073b3cc0811591",
}
MEDIA_SHA256 = {
    "preview.mp4": "b577149f33f8e2cd4001798a8f7012897cf12df96a2c135d6024bb24cae76564",
    "pusht_heldout_60s.mp4": "71e5d101bbfb6899052c3590d7192402e32c40b29b77eb185bee205765e6ff3e",
    "hall_proxy.png": "fc5ac64b3fb051a83119d7314272bbac0b52527fa880502e693a21acf792060e",
}


def recompute(metrics_path, status_path, media_dir=None):
    raw = metrics_path.read_bytes()
    m = json.loads(raw)
    status_raw = status_path.read_bytes()
    for name, data in (("metrics", raw), ("status", status_raw)):
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != SOURCE_BLOBS[name]:
            raise ValueError("Input does not match pinned source commit: " + name)
    status = json.loads(status_raw)
    out = {
        "kind": "descriptive_reanalysis_not_new_gpu_experiment",
        "source_commit": SOURCE_COMMIT,
        "source_repo_path": SOURCE_PATH,
        "local_source_sha256": hashlib.sha256(raw).hexdigest(),
        "status_source_repo_path": "reports/interactive-world/latest.json",
        "status_source_sha256": hashlib.sha256(status_raw).hexdigest(),
        "reference_status": {
            "hall": "same_capture_sensor_and_B2_coordinate_reference_not_independent_GT",
            "pusht": "shared_RGB_tracker_with_suspected_identity_switch_requires_revalidation",
            "probe": "overlapping_windows_12_episodes_no_paired_episode_CI_recomputed",
        },
        "completed_updates": {
            "hall": sum(v["durable_updates"] for v in m["hall"].values()),
            "vr": sum(v["durable_updates"] for v in status["lanes"]["F"]["variants"].values()),
            "probe": m["E"]["probe_updates"],
        },
        "natural_holes": {},
        "masked_oof": m["A"]["oof"],
        "hall_at_240k": {},
        "hall_selected": {},
        "probe_2s": {},
        "media": {},
    }
    for name in ("R1", "R2", "R3"):
        d = m["A"][name]
        if sum(d["accepted_by_source"].values()) != d["accepted"]:
            raise ValueError("Candidate source counts do not close")
        out["natural_holes"][name] = {
            **d,
            "accepted_percent": 100 * d["accepted"] / d["holes"],
            "accepted_source_percent": {
                k: 100 * v / d["accepted"] for k, v in d["accepted_by_source"].items()
            },
        }
    out["R3_to_R2_accepted_ratio"] = m["A"]["R3"]["accepted"] / m["A"]["R2"]["accepted"]
    for name, d in m["hall"].items():
        for key, step in (("hall_at_240k", 240000), ("hall_selected", d["selected"])):
            t = d["test"][str(step)]
            out[key][name] = {
                "updates": step, "images": t["images"], "reference_pixels": t["pixels"],
                "psnr_db": t["psnr"], "mae_cm": 100 * t["mae_m"],
                "p95_cm": 100 * t["p95_m"], "correct_10cm_percent": 100 * t["coverage10"],
            }
    for name, rows in m["E"]["probe_2s"].items():
        x = {seed: 1000 * r["mean_episode_position_m"] for seed, r in rows.items()}
        out["probe_2s"][name] = {
            "seed_episode_mean_mm": x,
            "mean_mm": statistics.mean(x.values()),
            "sample_sd_across_seeds_mm": statistics.stdev(x.values()),
            "independent_episodes": 12, "overlapping_windows_per_seed": 8311,
        }
    base = out["probe_2s"]["RealOnly"]["mean_mm"]
    for name, row in out["probe_2s"].items():
        row["difference_from_RealOnly_mm"] = row["mean_mm"] - base
        row["relative_reduction_from_RealOnly_percent"] = 100 * (base - row["mean_mm"]) / base
    out["C2_minus_C0_probe_2s_mm"] = (
        out["probe_2s"]["Real+C2"]["mean_mm"] - out["probe_2s"]["Real+C0"]["mean_mm"]
    )
    g = m["E"]["generation"]
    out["generation"] = {
        **g,
        "failure_percent": {
            k: 100 * n / g["episodes_per_version"][k] for k, n in g["failed_episodes"].items()
        },
    }
    out["resources"] = {**m["resources"], "observed_hours": m["resources"]["measured_seconds"] / 3600}
    out["pose"] = {
        "targets_processed": m["B"]["total_targets"],
        "fit_solutions": m["B"]["fit_solutions"],
        "no_fit_solution": m["B"]["total_targets"] - m["B"]["fit_solutions"],
        "eligible_release_targets": [1304, 1305, 1514],
        "accepted_frame_ids": m["B"]["accepted_frame_ids"],
    }
    if media_dir:
        for name, expected in MEDIA_SHA256.items():
            data = (media_dir / name).read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise ValueError("Media differs from pinned reviewed file: " + name)
            out["media"][name] = {"bytes": len(data), "sha256": actual, "matches_pinned_media": True}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--media-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = recompute(args.metrics, args.status, args.media_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "completed_updates": result["completed_updates"]}))


if __name__ == "__main__":
    main()
