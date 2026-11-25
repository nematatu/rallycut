#!/usr/bin/env python3
"""v34 診断: tracklet モーション特徴の分離度測定。

問い: 同一性もコート幾何も使わず、tracklet の動きの性質だけで
「真の選手」と「ノイズ (隣接コート・観客・審判・ウォームアップ)」
を分離できる特徴があるか。

ラベル (測定専用):
- 時間ラベル (全14動画): GT 境界由来の play zone / break zone への
  滞在率 >= 0.8 で game / break。dutch1 の break は隣接コートの
  試合中選手 + 次試合のウォームアップ + 審判であり、ここで分離
  できない特徴は dutch1 型には使えない。
- 同一性ラベル (dutch1 を除く13動画): v15 選手クラスタへの
  割り当てで player / other / none。健常動画で選手 vs その他が
  分離できるかの確認用。

出力: runs/v34/diag_sep_v34.json + コンソール表。
"""
import json
from pathlib import Path
import numpy as np

import v34_common as V34

ROOT = Path(__file__).parent


def auc(pos, neg):
    """Mann-Whitney AUC: P(pos の値 > neg の値)。"""
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    x = np.concatenate([pos, neg])
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    # 同点は平均順位
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0)
                 / (len(pos) * len(neg)))


def auc_table(X, lab, pos_lab, neg_lab):
    lab = np.array(lab)
    out = {}
    for j, fn in enumerate(V34.FEAT_NAMES):
        a = auc(X[lab == pos_lab, j], X[lab == neg_lab, j])
        out[fn] = a
    return out


def show(title, tab, npos, nneg):
    print(f'--- {title} (pos {npos} / neg {nneg})')
    for fn, a in sorted(tab.items(), key=lambda kv: -abs(kv[1] - 0.5)):
        print(f'    {fn:12s} AUC {a:.3f}')


def combo_auc(X, lab, pos_lab, neg_lab, seed=0):
    """全特徴のロジスティック回帰 (numpy 実装) のテスト AUC。
    単独特徴が弱くても組み合わせで分離できるかを見る。"""
    lab = np.array(lab)
    P = X[lab == pos_lab]; N = X[lab == neg_lab]
    if len(P) < 40 or len(N) < 40:
        return float('nan'), 0, 0
    rng = np.random.default_rng(seed)
    Pi, Ni = rng.permutation(len(P)), rng.permutation(len(N))
    hP, hN = len(P) // 2, len(N) // 2
    Xtr = np.vstack([P[Pi[:hP]], N[Ni[:hN]]])
    ytr = np.r_[np.ones(hP), np.zeros(hN)]
    Xte = np.vstack([P[Pi[hP:]], N[Ni[hN:]]])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(800):
        z = Xtr @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = p - ytr
        w -= 0.1 * (Xtr.T @ g / len(ytr) + 1e-3 * w)
        b -= 0.1 * g.mean()
    s = Xte @ w + b
    return auc(s[:len(P) - hP], s[len(P) - hP:]), len(P), len(N)


def main():
    res = {}
    # ---- 時間ラベル: dutch1 と全動画プール
    pool_X, pool_lab = [], []
    for name in V34.VIDEOS:
        X, _, _ = V34.tracklet_features(name)
        lab = V34.temporal_labels(name)
        pool_X.append(X); pool_lab += lab
        if name == 'dutch1':
            tab = auc_table(X, lab, 'game', 'break')
            res['dutch1_game_vs_break'] = tab
            show('dutch1 temporal game vs break', tab,
                 lab.count('game'), lab.count('break'))
            tab2 = auc_table(X, lab, 'game', 'interval')
            res['dutch1_game_vs_interval'] = tab2
            show('dutch1 temporal game vs interval', tab2,
                 lab.count('game'), lab.count('interval'))
            ca, np_, nn_ = combo_auc(X, lab, 'game', 'break')
            res['dutch1_combo_game_vs_break'] = ca
            print(f'--- dutch1 combo (logistic, all feats) game vs break: '
                  f'test AUC {ca:.3f} (pos {np_} / neg {nn_})')
            # クラス別中央値 (主要特徴)
            labA = np.array(lab)
            med = {}
            for cls in ('game', 'break', 'interval'):
                if (labA == cls).sum() >= 5:
                    med[cls] = {fn: float(np.median(X[labA == cls, j]))
                                for j, fn in enumerate(V34.FEAT_NAMES)}
            res['dutch1_medians'] = med
    Xp = np.vstack(pool_X)
    tab = auc_table(Xp, pool_lab, 'game', 'break')
    res['pooled_game_vs_break'] = tab
    show('pooled(14) temporal game vs break', tab,
         pool_lab.count('game'), pool_lab.count('break'))

    # ---- 同一性ラベル: dutch1 を除く13動画プール
    pool_X, pool_lab = [], []
    for name in V34.VIDEOS:
        if name == 'dutch1':
            continue
        X, _, _ = V34.tracklet_features(name)
        lab = V34.identity_labels(name)
        pool_X.append(X); pool_lab += lab
    Xi = np.vstack(pool_X)
    ca, np_, nn_ = combo_auc(Xi, pool_lab, 'player', 'other')
    res['identity_combo_player_vs_other'] = ca
    print(f'--- identity(13) combo (logistic, all feats) player vs other: '
          f'test AUC {ca:.3f} (pos {np_} / neg {nn_})')
    for neg in ('other', 'none'):
        tab = auc_table(Xi, pool_lab, 'player', neg)
        res[f'identity_player_vs_{neg}'] = tab
        show(f'identity(13) player vs {neg}', tab,
             pool_lab.count('player'), pool_lab.count(neg))

    out = ROOT / 'runs' / 'v34' / 'diag_sep_v34.json'
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main()
