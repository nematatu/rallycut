#!/usr/bin/env python3
"""v8: 階層型アーキテクチャ.

v3-v6 の失敗は「単一ヒューリスティクス信号で直接境界を当てる」一段構造だった。
v8 は3層に分ける:

 Layer 1 (ラリー分割): 下半分 (手前コート) のフレーム差分モーションを中央値平滑し、
   動画内の分布から Otsu 法で閾値を自己較正 (ヒステリシス付き) して
   プレー中/停止中を分け、ラリー区間の列を作る。
 Layer 2 (ギャップ分類): ラリー間の停止 (ギャップ) について、長さ・前後の組成変化を
   特徴量とし、長さは動画内で log 空間 k-means (k=3) にクラスタリングして
   相対分類する (S=ゲーム内 / M=中 / L=長)。固定秒数閾値は使わない。
 Layer 3 (ゲーム組み立て): ラリー本数を数えながら走査し、
   「長い停止」「ラリー本数がゲームとして妥当 (概ね21本以上)」「組成変化が大きい」
   の組合せでゲーム境界を決める。11点インターバルは本数が 11-21 本の位置に
   現れる中ギャップとして境界から外す。

パラメータは全動画共通の1セット (PARAMS)。動画ごとの調整はしない。
自己較正は動画内部の分布 (Otsu / k-means / パーセンタイル) からのみ。

入力: runs/v8/<name>_signals.npz (v8_signals.py で抽出), runs/<run>/detections.json
出力: 予測境界・正誤表・precision/recall (±30秒)。runs/v8/<name>_v8.json にも保存。
"""
import argparse, json
from pathlib import Path
import numpy as np

PARAMS = dict(
    smooth_k=5,          # モーション中央値平滑の窓 (秒)
    thr_lo_ratio=0.6,    # ヒステリシス下側閾値 = Otsu閾値 × この比率
    merge_gap=3,         # この秒数以下の停止を挟むプレー区間は結合
    min_rally=2,         # ラリー最小長 (秒)
    stop_min=8,          # 「停止」として分類対象にするギャップ最小長 (秒)
    kmeans_k=3,          # ギャップ長クラスタ数
    cnt_mid=18,          # M級ギャップを境界候補にする最小ラリー本数
    cnt_mid_comp=0.5,    #   その際の組成変化パーセンタイル下限
    cnt_hard=24,         # この本数以上なら M級ギャップは組成によらず境界
    cnt_short=30,        # S級でも境界にしうる最小ラリー本数
    cnt_short_comp=0.8,  #   その際の組成変化パーセンタイル下限
    cnt_force=55,        # 安全装置: この本数を超えたら最長ギャップで強制分割
)

# ---------- Layer 1 ----------

def otsu_threshold(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(float)
    omega = np.cumsum(w) / w.sum()
    mu = np.cumsum(w * centers) / w.sum()
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    sigma = np.where(denom > 0, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0)
    return float(centers[int(np.argmax(sigma))])

def med_smooth(x, k):
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])

def segment_rallies(motion, p):
    """ヒステリシス閾値でプレー区間 -> ラリー [(start, end)) を返す."""
    ms = med_smooth(motion, p["smooth_k"])
    thr_hi = float(np.exp(otsu_threshold(np.log(ms + 0.05))) - 0.05)
    thr_lo = thr_hi * p["thr_lo_ratio"]
    active = np.zeros(len(ms), dtype=bool)
    state = False
    for i, v in enumerate(ms):
        if not state and v > thr_hi:
            state = True
        elif state and v < thr_lo:
            state = False
        active[i] = state
    runs, s = [], None
    for i, a in enumerate(active):
        if a and s is None:
            s = i
        elif not a and s is not None:
            runs.append([s, i]); s = None
    if s is not None:
        runs.append([s, len(active)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= p["merge_gap"]:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    rallies = [(a, b) for a, b in merged if b - a >= p["min_rally"]]
    return rallies, thr_hi, thr_lo

# ---------- Layer 2 ----------

def gap_comp_distance(gs, ge, comp_times, comp_vecs):
    def cmean(t0, t1):
        idx = [i for i, t in enumerate(comp_times) if t0 <= t <= t1]
        return comp_vecs[idx].mean(axis=0) if len(idx) >= 2 else None
    vb, va = cmean(gs - 25, gs - 5), cmean(ge + 5, ge + 25)
    if vb is None or va is None:
        return None
    return float(np.linalg.norm(va - vb))

def cluster_durations(durations, k):
    """log 長の 1D k-means (決定的初期化)。各要素にクラスタ番号 (小さい順) を返す."""
    if not durations:
        return []
    x = np.log(np.array(durations, dtype=float))
    if len(x) < 3 * k:
        k = max(1, len(x) // 3)
    qs = np.linspace(0, 1, k + 2)[1:-1]
    centers = np.quantile(x, qs) if k > 1 else np.array([x.mean()])
    for _ in range(100):
        lab = np.argmin(np.abs(x[:, None] - centers[None, :]), axis=1)
        new = np.array([x[lab == j].mean() if (lab == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            centers = new; break
        centers = new
    order = np.argsort(centers)
    remap = {old: new for new, old in enumerate(order)}
    return [remap[int(l)] for l in lab], [float(np.exp(centers[o])) for o in order]

def build_gaps(rallies, comp_times, comp_vecs, p):
    gaps = []
    for i in range(len(rallies) - 1):
        gs, ge = rallies[i][1], rallies[i + 1][0]
        gaps.append({"idx": i, "start": gs, "end": ge, "dur": ge - gs,
                     "comp": gap_comp_distance(gs, ge, comp_times, comp_vecs),
                     "cls": 0})
    stops = [g for g in gaps if g["dur"] >= p["stop_min"]]
    if stops:
        labs, centers = cluster_durations([g["dur"] for g in stops], p["kmeans_k"])
        for g, l in zip(stops, labs):
            g["cls"] = l + 1  # 1..k (大きいほど長い)
        # 組成変化のパーセンタイル (stops 内)
        comps = sorted(g["comp"] for g in stops if g["comp"] is not None)
        for g in stops:
            if g["comp"] is not None and comps:
                g["comp_rank"] = float(np.searchsorted(comps, g["comp"]) / len(comps))
            else:
                g["comp_rank"] = 0.0
    for g in gaps:
        g.setdefault("comp_rank", 0.0)
    return gaps

# ---------- Layer 3 ----------

def assemble_games(rallies, gaps, p):
    """ラリー本数を数えながらゲーム境界を決める。境界は「ギャップ開始 = 最終ラリー終了」."""
    preds = []       # (boundary_time, gap, reason)
    count = 0        # 現ゲームのラリー本数
    interval_used = False
    pending = []     # (gap, count_at_gap) 強制分割用
    for g in gaps:
        count += 1  # このギャップの手前のラリーを数える
        cls = g["cls"]
        reason = None
        if cls >= 3:
            reason = "L級ギャップ (最長クラスタ)"
        elif cls == 2:
            if count >= p["cnt_hard"]:
                reason = f"M級ギャップ + ラリー{count}本 (>= {p['cnt_hard']})"
            elif count >= p["cnt_mid"] and g["comp_rank"] >= p["cnt_mid_comp"]:
                reason = f"M級ギャップ + ラリー{count}本 + 組成変化上位"
            elif interval_used and count >= 20:
                reason = f"M級ギャップ + インターバル済み + ラリー{count}本"
        elif cls == 1:
            if count >= p["cnt_short"] and g["comp_rank"] >= p["cnt_short_comp"]:
                reason = f"S級ギャップ + ラリー{count}本 + 組成変化最上位"
        if reason is None and count >= p["cnt_force"] and pending:
            bg, _ = max(pending, key=lambda pg: pg[0]["dur"])
            preds.append((bg["start"], bg, "安全装置: 最長ギャップで強制分割"))
            count = 0; interval_used = False; pending = []
            continue
        if reason is not None:
            preds.append((g["start"], g, reason))
            count = 0; interval_used = False; pending = []
        else:
            if cls == 2 and 8 <= count <= 22:
                interval_used = True
            pending.append((g, count))
    return preds

# ---------- 評価 ----------

def evaluate(preds, gt_bounds, tol=30):
    hit = {}
    fps = []
    for t, g, reason in preds:
        m = [b for b in gt_bounds if abs(t - b) <= tol]
        if m:
            hit[m[0]] = (t, reason)
        else:
            fps.append((t, reason))
    tp = len(hit)
    prec = tp / len(preds) if preds else 0.0
    rec = tp / len(gt_bounds) if gt_bounds else 0.0
    return tp, fps, hit, prec, rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["hillerod", "pool2"])
    args = ap.parse_args()
    p = PARAMS
    if args.name == "hillerod":
        run_dir, gt_path = "runs/v7", "gt/ground_truth_v7.json"
    else:
        run_dir, gt_path = "runs/pool2", "gt/ground_truth.json"
    sig = np.load(f"runs/v8/{args.name}_signals.npz")
    motion = sig["motion_low"]
    dur = float(sig["duration"])
    gt = json.loads(Path(gt_path).read_text())
    bounds = gt["boundaries_game_end"]

    rallies, thr_hi, thr_lo = segment_rallies(motion, p)
    gaps = build_gaps(rallies, sig["comp_times"], sig["comp_vecs"], p)
    preds = assemble_games(rallies, gaps, p)
    tp, fps, hit, prec, rec = evaluate(preds, bounds)

    print(f"=== v8 {args.name} (dur {dur:.0f}s) thr_hi={thr_hi:.2f} thr_lo={thr_lo:.2f}")
    print(f"Layer1: ラリー {len(rallies)}件, プレー占有率 "
          f"{sum(b-a for a,b in rallies)/dur:.2f}, "
          f"45秒超の結合ラリー {sum(1 for a,b in rallies if b-a>45)}件")
    stops = [g for g in gaps if g['dur'] >= p['stop_min']]
    from collections import Counter
    print(f"Layer2: ギャップ {len(gaps)}件, 停止(>={p['stop_min']}s) {len(stops)}件, "
          f"クラス分布 {dict(Counter(g['cls'] for g in stops))}")
    print(f"Layer3: 予測境界 {len(preds)}件 -> TP {tp} FP {len(fps)} "
          f"precision {prec:.2f} recall {rec:.2f}")
    print("境界ごとの正誤表:")
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            print(f"  GT {b:5d} ✓ 予測 {t:5d} (誤差 {t-b:+d}s) [{reason}]")
            rows.append({"gt": b, "pred": t, "err": t - b, "ok": True, "reason": reason})
        else:
            print(f"  GT {b:5d} ✗ 見逃し")
            rows.append({"gt": b, "pred": None, "err": None, "ok": False, "reason": None})
    for t, reason in fps:
        print(f"  予測 {t:5d} ✗ 誤検出 [{reason}]")
        rows.append({"gt": None, "pred": t, "err": None, "ok": False, "reason": reason})
    # ゲームごとのラリー本数 (GT 区間内)
    print("GT ゲーム区間ごとの検出ラリー本数:")
    edges = [0] + bounds + [int(dur)]
    counts = []
    for a, b in zip(edges[:-1], edges[1:]):
        c = sum(1 for (s, e) in rallies if a <= s < b)
        counts.append(c)
        print(f"  区間 {a:5d}-{b:5d}: ラリー {c}本")
    out = {"video": args.name, "params": p, "thr_hi": thr_hi, "thr_lo": thr_lo,
           "n_rallies": len(rallies),
           "rallies": rallies,
           "gaps": [{k: g[k] for k in ("idx", "start", "end", "dur", "comp", "cls", "comp_rank")} for g in gaps],
           "preds": [{"t": t, "reason": r} for t, g, r in preds],
           "gt": bounds, "tp": tp, "fp": len(fps),
           "precision": prec, "recall": rec, "gt_interval_rally_counts": counts}
    Path(f"runs/v8/{args.name}_v8.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"saved runs/v8/{args.name}_v8.json")

if __name__ == "__main__":
    main()
