#!/usr/bin/env python3
"""衡准 HengZhun — LeRobot v3 dataset pre-check mapped to YD/T 6771-2026 (4 quantifiable dimensions).
Usage: python hz_qc.py <dataset_dir> <out_json>
All numbers are computed from the files; nothing is hard-coded."""
import sys, json, glob, os, subprocess
import numpy as np, pandas as pd

def probe_frames(path):
    out = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=nb_read_frames,avg_frame_rate,codec_name","-of","json",path],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["avg_frame_rate"].split("/")
    return int(s["nb_read_frames"]), float(num)/float(den), s["codec_name"]

def dirsize(p):
    return sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(p) for f in fs)

def main(root, out):
    info = json.load(open(os.path.join(root,"meta/info.json")))
    fps = float(info["fps"])
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(root,"data/**/*.parquet"), recursive=True))], ignore_index=True)
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(root,"meta/episodes/**/*.parquet"), recursive=True))], ignore_index=True)
    R = {"dataset": os.path.basename(root.rstrip("/")), "codebase_version": info.get("codebase_version"),
         "robot_type": info.get("robot_type"), "fps": fps,
         "episodes_declared": info.get("total_episodes"), "frames_declared": info.get("total_frames"),
         "episodes_in_meta": int(len(ep)), "frames_in_data": int(len(df))}
    vkeys = [k for k,v in info["features"].items() if v.get("dtype")=="video"]
    R["video_keys"] = vkeys

    # ---- D1 multimodal temporal sync consistency
    d1 = {}
    vids = {}
    for k in vkeys:
        files = sorted(glob.glob(os.path.join(root,"videos",k,"**/*.mp4"), recursive=True))
        tot = 0; vf = set(); codecs=set()
        for f in files:
            n, fr, c = probe_frames(f); tot += n; vf.add(round(fr,3)); codecs.add(c)
        vids[k] = {"files": len(files), "decoded_frames": tot, "video_fps": sorted(vf), "codec": sorted(codecs),
                   "frame_diff_vs_data": tot - len(df)}
    d1["per_camera"] = vids
    # per-episode segment length from video timestamps vs episode length
    seg = {}
    for k in vkeys:
        a = ep[f"videos/{k}/from_timestamp"].astype(float).values
        b = ep[f"videos/{k}/to_timestamp"].astype(float).values
        seg[k] = (a, b, np.rint((b-a)*fps).astype(int))
    mism = 0
    for k in vkeys:
        mism += int(np.sum(seg[k][2] != ep["length"].astype(int).values))
    d1["episode_segments_checked"] = int(len(ep)*len(vkeys))
    d1["episode_segment_length_mismatch"] = mism
    cross = 0; gap_max = 0.0
    if len(vkeys) > 1:
        ref = vkeys[0]
        for k in vkeys[1:]:
            cross += int(np.sum((np.abs(seg[k][0]-seg[ref][0]) > 1e-6) | (np.abs(seg[k][1]-seg[ref][1]) > 1e-6)))
        order = ep.sort_values(f"videos/{ref}/from_timestamp")
        for k in vkeys:
            a = order[f"videos/{k}/from_timestamp"].astype(float).values
            b = order[f"videos/{k}/to_timestamp"].astype(float).values
            if len(a) > 1:
                gap_max = max(gap_max, float(np.max(np.abs(a[1:]-b[:-1]))))
    d1["cross_camera_segment_mismatch"] = cross if len(vkeys) > 1 else None
    d1["segment_gap_max_s"] = round(gap_max, 4) if len(vkeys) > 1 else None
    # timestamp step within episodes
    dt_bad = 0; dt_checked = 0; ts_start_bad = 0
    for e, g in df.groupby("episode_index"):
        t = g.sort_values("frame_index")["timestamp"].astype(float).values
        if abs(t[0]) > 1e-3: ts_start_bad += 1
        if len(t) > 1:
            d = np.diff(t); dt_checked += len(d)
            dt_bad += int(np.sum(np.abs(d - 1.0/fps) > 0.1/fps))
    d1["timestamp_steps_checked"] = dt_checked
    d1["timestamp_step_deviation_gt_10pct"] = dt_bad
    d1["episodes_timestamp_not_starting_at_0"] = ts_start_bad

    # ---- D2 frame / joint completeness
    d2 = {}
    d2["episodes_declared_vs_meta"] = [info.get("total_episodes"), int(len(ep))]
    d2["frames_declared_vs_data"] = [info.get("total_frames"), int(len(df))]
    d2["episode_length_sum_vs_data"] = [int(ep["length"].sum()), int(len(df))]
    idx = np.sort(df["index"].values)
    d2["global_index_gaps_or_dups"] = int(len(df) - len(np.unique(idx))) + int(np.sum(np.diff(idx) != 1))
    fi_bad = 0; len_bad = 0
    for e, g in df.groupby("episode_index"):
        fi = np.sort(g["frame_index"].values)
        if not np.array_equal(fi, np.arange(len(fi))): fi_bad += 1
        L = ep.loc[ep["episode_index"]==e, "length"]
        if len(L) and int(L.iloc[0]) != len(g): len_bad += 1
    d2["episodes_frame_index_not_contiguous"] = fi_bad
    d2["episodes_length_mismatch_meta"] = len_bad
    for col in ["observation.state", "action"]:
        if col in df.columns:
            arr = np.stack(df[col].apply(lambda x: np.asarray(x, dtype=float)).values)
            d2[col] = {"dims": int(arr.shape[1]), "nan_or_inf_values": int(np.sum(~np.isfinite(arr))),
                       "declared_shape": info["features"].get(col,{}).get("shape")}
            # constant (dead) dimensions across whole dataset
            d2[col]["constant_dims"] = int(np.sum(np.nanstd(arr, axis=0) == 0))
    nulls = {c: int(df[c].isna().sum()) for c in df.columns if df[c].dtype != object}
    d2["null_scalar_fields"] = nulls

    # ---- D3 trajectory authenticity / static anomaly
    d3 = {}
    stride = max(1, int(round(fps/10.0)))
    d3["freeze_check_stride"] = stride
    st = np.stack(df["observation.state"].apply(lambda x: np.asarray(x, dtype=float)).values)
    ac = np.stack(df["action"].apply(lambda x: np.asarray(x, dtype=float)).values)
    frozen_pairs = 0; pairs = 0; raw_same = 0; raw_pairs = 0; static_eps = []
    frozen_eps = set()
    for e, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index"); ii = g.index.values
        s = st[ii]; a = ac[ii]
        if len(s) > 1:
            raw_same += int(np.sum(np.all(s[1:]==s[:-1], axis=1))); raw_pairs += len(s)-1
        ss = s[::stride]; aa = a[::stride]
        if len(ss) > 1:
            same = np.all(ss[1:]==ss[:-1], axis=1) & np.all(aa[1:]==aa[:-1], axis=1)
            frozen_pairs += int(np.sum(same)); pairs += len(ss)-1
            if np.any(same): frozen_eps.add(int(e))
        if len(s) > 1 and np.all(s == s[0]) and np.all(a == a[0]): static_eps.append(int(e))
    d3["adjacent_pairs_raw_state_identical"] = raw_same
    d3["adjacent_pairs_raw"] = raw_pairs
    d3["raw_state_identical_ratio"] = round(raw_same/raw_pairs, 4) if raw_pairs else None
    d3["frozen_pairs_effective_10fps"] = frozen_pairs
    d3["pairs_effective_10fps"] = pairs
    d3["frozen_ratio_effective_10fps"] = round(frozen_pairs/pairs, 4) if pairs else None
    d3["episodes_with_frozen_pairs"] = len(frozen_eps)
    d3["fully_static_episodes"] = static_eps
    # termination signal
    if "next.done" in df.columns:
        done_total = int(df["next.done"].sum()); last_done = 0; extra = 0; multi = 0
        per_ep_done = []
        for e, g in df.groupby("episode_index"):
            g = g.sort_values("frame_index")
            dn = g["next.done"].astype(bool).values
            per_ep_done.append(int(dn.sum()))
            if dn[-1]: last_done += 1
            extra += int(dn[:-1].sum())
        d3["done_true_total"] = done_total
        d3["episodes_done_on_last_frame"] = last_done
        d3["done_true_outside_last_frame"] = extra
        d3["done_true_per_episode_values"] = sorted(set(per_ep_done))
    else:
        d3["done_field"] = "absent"
    if "next.success" in df.columns:
        d3["success_true_total"] = int(df["next.success"].astype(bool).sum())
        d3["success_true_episodes"] = int(df.groupby("episode_index")["next.success"].any().sum())
    else:
        d3["success_field"] = "absent"
    if "next.reward" in df.columns:
        rw = df["next.reward"].astype(float)
        d3["reward_nonzero_frames"] = int((rw != 0).sum()); d3["reward_max"] = float(rw.max())
    else:
        d3["reward_field"] = "absent"
    # episode length distribution (outliers)
    L = ep["length"].astype(int)
    d3["episode_length_min_median_max"] = [int(L.min()), float(L.median()), int(L.max())]

    # ---- D4 format usability (LeRobot)
    d4 = {}
    req = ["meta/info.json", "meta/tasks.parquet"]
    d4["required_present"] = {p: os.path.exists(os.path.join(root,p)) for p in req}
    d4["data_parquet_files"] = len(glob.glob(os.path.join(root,"data/**/*.parquet"), recursive=True))
    d4["episodes_meta_files"] = len(glob.glob(os.path.join(root,"meta/episodes/**/*.parquet"), recursive=True))
    declared_cols = set(info["features"].keys())
    d4["declared_features_missing_in_data"] = sorted(c for c in declared_cols if c not in df.columns and c not in vkeys)
    d4["data_columns_not_declared"] = sorted(c for c in df.columns if c not in declared_cols)
    actual_data = dirsize(os.path.join(root,"data"))/1e6
    actual_video = dirsize(os.path.join(root,"videos"))/1e6
    d4["declared_data_mb"] = info.get("data_files_size_in_mb"); d4["actual_data_mb"] = round(actual_data, 2)
    d4["declared_video_mb"] = info.get("video_files_size_in_mb"); d4["actual_video_mb"] = round(actual_video, 2)
    d4["robot_type"] = info.get("robot_type")
    d4["tasks"] = int(info.get("total_tasks", 0))
    d4["video_codec"] = {k: vids[k]["codec"] for k in vkeys}
    R.update({"D1_sync": d1, "D2_completeness": d2, "D3_authenticity": d3, "D4_usability": d4})
    json.dump(R, open(out,"w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps(R, ensure_ascii=False, indent=1, default=str))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
