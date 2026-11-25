#!/usr/bin/env python3
"""v34 選択器: v33 (P33F = P30F ビット同一) のフォーク + mot34。

mot34 (モーション事前フィルタ): 同一性クラスタもコート幾何も
使わず、tracklet の動きの性質 (速度・静止率・移動量) だけで
「選手らしい」tracklet を選び、その速度系列から rallies_burst で
ラリー列を再構築して、fb32/geo33 と同じ位置で構造特徴の基礎
ラリーに差し替える。規則は v34_common.RULES (全動画共通)。
mot34_on=False では P30F とビット同一 (検証済みであること)。

--- 以下は v33 の docstring (土台の説明) ---
v33 選択器: v32 (P32F = P30F ビット同一) のフォーク + v33 の2機構。

v33 はラリー定義と gap 定義に絞る (EVALUATION.md v31/v32 節の診断:
同一性フィルタはラリーを壊すが、外すと base のノイズラリーが真の
休憩を橋渡しして gap が崩壊する。解はラリー列の選び方には無い)。

1. **dens33 (gap の密度ベース化)**: 候補の gap / gap_len を、base
   ラリー列から計算した「活動密度が theta 未満の持続時間」ベースの
   ブレーク尺度に置き換える。密度 = 1 秒グリッド被覆率の窓 W 秒平均。
   候補の F-gap と交わる最長の低密度区間を採用する。同一性不使用。
   孤立ノイズラリー数本では窓平均が上がらないため橋渡しに頑健。
2. **geo33 (コート幾何のみのラリー検証)**: 構造特徴の基礎ラリーを、
   base ラリーのうち「コート領域 (登録幾何フィルタ + F ラリー由来の
   cx バンド) 内に、ネット (cy 2-means 分割) の両サイドの検出が
   K 件以上ある」ものだけに差し替える。同一性クラスタ不使用。
   fb32 と同じ差し替え位置 (cnt 系 + 任意で gap 再構築)。

いずれも dens33_on / geo33_on が既定 False で、その場合は
P30F とビット同一 (検証済みであること)。ゲートは fb32 と同じ
identity_health 閾値 ('health') か全動画 ('all')。

--- 以下は v32 の docstring (土台の説明) ---
v32 選択器: v30 (P30F) のフォーク + 同一性死フォールバック (fb32)。

v31 の診断 (EVALUATION.md v31 節) で、dutch1 の崩壊の真因は
L1 同一性フィルタによるラリー破壊 (区間3: base 53本 -> union 6本)
であり、下流の cnt/seg/gap は破壊されたラリー列の上では真の境界を
評価できないことが確定した。v32 の fb32 は、動画レベルの同一性
健全度 H (identity_health) が fb32_h_thr 未満の動画でのみ、
構造特徴の基礎ラリーを L1 フィルタ済み (v16/v18 F) から
base (未フィルタ) に差し替える:
- cnt / cnt_fb / cnt_u / rest / ctx / n_after の基礎ラリー列
- (fb32_gap=True の場合) 候補の gap / gap_len を base ラリーの
  next_subst_start で再構築
同一性特徴 (swap / li_* / fb_*) は一切変更しない。
fb32_on=False では P30F とビット同一 (検証済みであること)。

--- 以下は v30 の docstring (土台の説明) ---
v30 選択器: v29 (P29F) を土台に、ptcourt4 型の崩壊
(情報源間の矛盾・発火不足による過度の保守化) への対策を加える。

v29 held-out #13 (ptcourt4) の敗因 (diag_v30 / diag_v30b で特定):
- GT1191 / GT1881: 候補は li_qual を持ち局所昇格 (mid) で
  liswapA が立つところまで来ていたが、v26 の sb ガードが全て
  抑止した。抑止の照合キーである orig gap_end が、病理的 gap
  (gap_len >= 300) では複数の別境界で同一値 (3073) に潰れて
  おり、別々のブレークを「同一ブレーク」と誤認していた。
- GT1881: クラスタ代表時刻 1837.7 が GT より -43 秒 (許容外)。
  v16 ラリー基準の gap 開始位置が早く、union ラリー (v16+v18)
  では最終ラリー終了が 1863 にある。
- GT3471: turn 0.64 / cnt_u 16 と turnover は強いが swap 系が
  全面否定し、match の turn 下限 0.65 と cnt 下限 20 に僅差で
  落ちた。単一ソース強証拠の受理経路が無い。

v30 の追加機構 (全てスイッチ式、既定 OFF で P29F を再現):
1. **信頼性の型判定**: q25 (過剰発火) に加え、情報源間の
   矛盾率 contra (G/L の qual 級証拠と他ソースの実測否定が
   同居するクラスタ割合) と発火不足 under60 (gap>=60 で
   どのソースも発火しない割合) を測り、動画を over /
   contra / ok に分類する (reliability30)。
2. **sb の頑健 gap_end 照合** (sb_gap_src='robust'): 病理的
   gap では sb / sb2 の照合に頑健 gap_end (gap_end_r) を使う。
3. **位置補正** (pos_corr): gap_len >= pos_corr_gap_min の
   受理クラスタは、pred を union ラリーの連なりの最終ラリー
   終了まで前進させる (後退はしない、上限 pos_corr_max_shift)。
4. **単独受理経路** (solo): 型が contra の動画でのみ、単一
   ソースの強い証拠で受理する。soloL = li strict qual +
   li turn (動画ゲート・sb を経由しない、cnt_u ガード付き)。
   soloT = 全体 turnover 強 + cnt_u + 構造条件 + swap veto。

--- 以下は v29 の docstring (土台の説明) ---
v29 選択器: v28 (P28F) を土台に、同一性が崩れた動画への
フォールバックを加える。

動機 (v28 held-out court5d2: P 0.17 / R 0.15): 5 試合・延べ
14 名が類似した暗色ユニフォームで入れ替わる動画では、真の境界で
turnover が弱く (0.0–0.25)、試合中ブレークが swapCmax 1.0 /
sig 1.0 という「試合境界級」の同一性信号を示した。同一性特徴の
分布が開発動画と逆転し、同一性を信頼する選択層が裏目に出た。
なお identity_health (同一性信号の「可用性」) は court5d2 が
全動画最高の 0.156 であり、可用性では逆転を検出できない。

v29 の追加機構 (全てスイッチ式、既定で P28F を再現):
1. **同一性信頼性と distrust 重み**: 動画レベルの信頼性を
   「gap>=25 秒のクラスタのうち qual (強い同一性証拠) を持つ
   割合」q25 で測る (diag_v29: court5d2 0.35、開発動画は
   pool2 0.24 を除き <=0.13)。rel = clip((rel_hi-q25) /
   (rel_hi-rel_lo)) とし、distrust d = 1-rel を連続重みにする。
2. **同一性経路への裏付け要求** (d で連続スケール):
   swapA は gap_len >= dwA_gap*d を追加要求 (swapA は元々 gap
   条件を持たない)、swapB は turn 下限を +dwB_turn*d、
   match は turn 下限を +dwM_turn*d 引き上げる。いずれも
   _eval23_27 の受理後取り消しとして実装し、取り消された
   クラスタは li / xmatch / struct 経路に落ちられる。
3. **構造経路 (struct)**: d >= struct_d_min の動画でのみ有効。
   同一性特徴を一切使わず、cnt (ゲームのラリー本数) / gap_len /
   rest / seg だけで受理する。ただし同一性が「測れていて、かつ
   全ソースが変化なしと言っている」場合は矛盾として塞ぐ
   (struct_contra)。cold-start では ctx_on_pre (主コート率)
   ガードを流用し、空コートのリードインでは発火させない。

--- 以下は v28 の docstring (土台の説明) ---
v28 選択器: v27 (P27F) を土台に、court5 held-out の FP 内訳
(空コートのリードイン joint FP 4件 / ウォームアップ swapA /
試合中休止・インターバルの match FP) への対策を加える。

v28 の追加機構 (全てスイッチ式、既定 OFF で P27F を再現):
1. **joint の試合文脈ゲート** (j_ctx_mode): v27 の lineg veto は
   li sig が「測れている」候補にしか効かず、検出の薄い空コート
   区間 (li 未測定) では無力だった。実測 (diag_v28) では、
   リードイン FP 4件は全て li 未測定かつ、その動画で受理が
   まだ1件も無い状態で発火していた。一方、開発動画で li 未測定
   のまま joint が的中した唯一の例 (gltc 3034) は先行受理が
   2件ある状態だった。ラリー本数・継続時間の文脈特徴は FP と
   TP で分離しなかった (隣コートのプレーが F ラリーとして
   蓄積するため) ので、文脈は cascade 状態 (先行受理の有無) と
   直前 1200 秒の F ラリー蓄積で定義する。
   - 'prior': li 未測定の j_only は先行受理が無ければ発火禁止
   - 'prior_acc': 上記に加え、直前蓄積が j_ctx_pre_min 以上
     あれば先行受理なしでも許可
   - 'acc': 先行受理によらず、li 未測定の j_only は直前蓄積が
     j_ctx_pre_min 未満なら発火禁止
2. **swapA の gap 上限** (swapA_gap_hi): native swapA には gap
   条件が無く、ウォームアップ終了後の 415 秒 gap (court5
   FP4183) でも発火した。開発+ court5 の swapA 的中の gap は
   最大 318 秒。mg gap_len が上限を超える swapA 受理を取り消す。
3. **match の li-negative ガード** (match_neg_thr): mg の li が
   実測で turnover ≈ 0 かつ sig == 0.0 (同一性が「何も変わって
   いない」と言っている) 場合の match 受理を取り消す
   (court5 FP10670: 試合中の 481 秒休止、mg li_turn 0.0 /
   sig 0.0 / li_n_matched 5)。sig==0.0 の match 的中は
   mg li_turn が全て 0.4 以上だった。

--- 以下は v27 の docstring (土台の説明) ---
v27 選択器: v26 (P26F) を土台に、runs/v27 の頑健化 li 特徴と
2つの選択段の修正を加える。

1. **joint 系経路の同一性 veto** (j_id_veto): v26 held-out
   (court3d2) では joint FP の大半が、li が実測で「サイド交代
   なし」と言っている (li_swap_sig が測れて 1.0 のメンバーが
   おらず、li_swapC_max が小さい) クラスタで発火していた。
   開発動画の joint 的中は、li 未測定 (irish 2600 / gltc 3034)
   か li が肯定的 (swap 高 / sig 1.0) のどちらかだった。
   mode='lineg': li sig が測れているのに sig==1.0 のメンバーが
   皆無で li_swapC_max <= j_veto_swap_max のクラスタでは
   joint / jointA / jointB を発火させない (jswap は元々 qual
   必須なので対象外)。mode='zero': 同一性証拠 (global / li /
   fb) が完全にゼロのクラスタでのみ発火させない (実測では
   該当する受理が無く無力だった対照モード)。
2. **sb ガードの厳格化** (sb_mode='strict'): v26 の sb は後方
   クラスタに li_qual_ns があるだけでも昇格を抑止したが、
   court3d2 GT2977 では正位置クラスタ (pred 2992) が Δ+92 の
   後方クラスタ (3069, ns qual のみ) のために抑止され、両方とも
   落ちた。'strict' では後方クラスタに厳格 li_qual がある場合
   のみ抑止する。'v26' は従来通り (対照)。

候補・特徴は runs/v27 (v27_features.py)。スイッチを全て切る
(j_id_veto='off', sb_mode='v26') と、runs/v27 候補に対する
P26F を再現する (対照実験)。
"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v8 import evaluate
from pipeline_v16 import kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M
import pipeline_v21 as P21M
from pipeline_v21 import veto_value
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M
from pipeline_v24 import li_veto_value

OUT = ROOT / 'runs' / 'v30'
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = P24M.VIDEOS + ('court4', 'court4d2', 'court3d2', 'court5',
                        'court5d2', 'ptcourt4')
CANDS_DIR = ROOT / 'runs' / 'v27'

P27 = dict(P24M.P24F,
           j_id_veto='off', j_veto_swap_max=0.25, a_id_veto='off',
           sb_mode='v26', sb_jblock=True, cnt_u_mode='pred',
           li_gate_mode='binary', li_health_lo=0.035, li_health_hi=0.055,
           li_mid_turn_swap_min=0.35, li_mid_turn_scale=1.0,
           li_mid_qual_play_strict=True,
           li_mid_turn_swap_min_ns=0.6, li_mid_routes='ABM',
           li_pred_mode='cluster', li_pred_full=False,
           tail_on=False, tail_gap_min=90.0, tail_turn_min=0.85,
           tail_pre_min=2, tail_fbpost_max=20, tail_n_after_max=None,
           tail_margin=15.0,
           # v26: 局所健全度ゲート + xmatch
           loc_gate=False, loc_mid=0.4, loc_full=0.9, loc_cap=1,
           sb_on=True, sb_tol=20.0,
           nb_on=True, nb_min=120.0, nb_gap=50.0,
           promo_cnt_min=None,
           x_on=False, x_turn=0.9, x_nm_max=1, x_npre_min=3,
           x_npost_min=1, x_gap_min=120.0,
           # v28: joint 試合文脈ゲート / swapA gap 上限 / match li-neg
           j_ctx_mode='off', j_ctx_pre_min=50,
           j_ctx_on_min=0.4, j_ctx_kz=1.5, cold_pos=False,
           cold_swap_neg=False, cold_post_min=None,
           swapA_sb2=False, swapA_sb2_q=0.6, swapA_sb2_win=180.0,
           cold_post_gap=120.0, cold_post_horizon=1200.0,
           swapA_gap_hi=None, match_neg_thr=None,
           # v29: 同一性信頼性 / distrust / 構造経路
           rel_stat='q25', rel_lo=0.13, rel_hi=0.35,
           dwA_gap=0.0, dwB_turn=0.0, dwM_turn=0.0,
           struct_on=False, struct_d_min=0.5,
           struct_cnt_min=16, struct_gap_min=40.0,
           struct_rest_max=10, struct_seg_min=240.0,
           struct_contra=True, struct_contra_turn=0.15,
           struct_contra_swap=0.1, struct_ctx_guard=True,
           dwJ_turn=0.0,
           struct_lookahead=False, struct_weak_turn=0.0,
           struct_next_dur_lo=240.0, struct_next_dur_hi=1500.0,
           struct_next_cnt_lo=12, struct_next_cnt_hi=70,
           # v30: 型判定 / sb 頑健照合 / 位置補正 / 単独受理
           contra_thr=0.10, under_thr=0.30,
           sb_gap_src='orig', sb_patho_min=300.0,
           pos_corr=False, pos_corr_gap_min=300.0,
           pos_corr_win=45.0, pos_corr_max_shift=90.0,
           pos_corr_types=None,
           solo_on=False, solo_types=('contra',),
           soloL_turn_min=0.5, soloL_cnt_u_min=26,
           soloL_cnt_mode='both',
           soloT_turn_min=0.6, soloT_cnt_u_min=14,
           soloT_gap_hi=360.0, soloT_li_turn_min=0.0)


def li_level_of(health, p):
    """0=off, 1=mid, 2=full。binary モードは v24 の二値ゲート。"""
    if p['li_gate_mode'] == 'binary':
        return 2 if health < p['li_health_thr'] else 0
    if health < p['li_health_lo']:
        return 2
    if health < p['li_health_hi']:
        return 1
    return 0



def _id_evidence(cl):
    """クラスタの同一性証拠の要約 (joint veto 用)。"""
    ms = cl['members']
    return dict(
        li_sig_any=any(c.get('li_swap_sig') is not None for c in ms),
        li_sig_pos=any(c.get('li_swap_sig') == 1.0 for c in ms),
        li_swap_max=cl.get('li_swapC_max'),
        g_any=any(c.get('swap_sig') is not None
                  or (c.get('n_matched', 0) >= 1
                      and c.get('swap_cluster') is not None)
                  for c in ms),
        fb_any=any(c.get('fb_n_match', 0) >= 1
                   and c.get('fb_swap_frac') is not None for c in ms),
        li_any=any(c.get('li_swap_sig') is not None
                   or (c.get('li_n_matched', 0) >= 1
                       and c.get('li_swap_cluster') is not None)
                   for c in ms))


def _joint_blocked(cl, p, n_acc=None):
    """joint 系経路 (joint/jointA/jointB) の同一性 veto + v28 の
    試合文脈ゲート。n_acc はこのクラスタ評価時点の先行受理数。"""
    if not cl['j_only']:
        return False
    ev = _id_evidence(cl)
    # --- v28: 試合文脈ゲート (li 未測定の joint を厳格化) ---
    ctx_mode = p.get('j_ctx_mode', 'off')
    if ctx_mode == 'pos' and not ev['li_sig_any']:
        # 位置文脈: 直前 1200 秒の F ラリーが主コート上に無い
        on = cl.get('ctx_on_pre')
        if on is not None and on < p['j_ctx_on_min']:
            return True
    elif ctx_mode != 'off' and not ev['li_sig_any']:
        pre = cl.get('ctx_pre1200', 0)
        if ctx_mode == 'prior':
            if not n_acc:
                return True
        elif ctx_mode == 'prior_acc':
            if not n_acc and pre < p['j_ctx_pre_min']:
                return True
        elif ctx_mode == 'acc':
            if pre < p['j_ctx_pre_min']:
                return True
    # --- v27: 同一性 veto ---
    mode = p.get('j_id_veto', 'off')
    if mode == 'off':
        return False
    if mode == 'zero':
        return not (ev['g_any'] or ev['li_any'] or ev['fb_any'])
    if mode == 'lineg':
        return bool(ev['li_sig_any'] and not ev['li_sig_pos']
                    and ev['li_swap_max'] is not None
                    and ev['li_swap_max'] <= p['j_veto_swap_max'])
    return False


def _cold_li_negative(cl):
    """cold-start 用の li-negative 判定 (メンバーレベル)。
    li_swap_sig が測れたメンバーがいて、sig==1.0 が皆無で、
    sig が測れたメンバーの li_swap_cluster の最大が 0。
    クラスタ集約の li_swapC_max は nm>=2 等の条件で None に
    なることがあり (court5 2580: nm=1 で sig=0.0 が測れている
    のに li_swapC_max=None)、cold 判定ではメンバーレベルで見る。"""
    sigs = [c for c in cl['members'] if c.get('li_swap_sig') is not None]
    if not sigs:
        return False
    if any(c['li_swap_sig'] == 1.0 for c in sigs):
        return False
    swaps = [c['li_swap_cluster'] for c in sigs
             if c.get('li_swap_cluster') is not None]
    return bool(swaps) and max(swaps) <= 0.0


def _li_negative(cl, p):
    """li が実測で「サイド交代なし」と言っているか (lineg 条件)。"""
    ev = _id_evidence(cl)
    return bool(ev['li_sig_any'] and not ev['li_sig_pos']
                and ev['li_swap_max'] is not None
                and ev['li_swap_max'] <= p['j_veto_swap_max'])


def _eval23_27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
               cnt_fb=None, n_acc=None):
    """P23M._eval23 の v27/v28 版: j_only の joint 経路に同一性
    veto + 試合文脈ゲートを挟み、a_id_veto='lineg' のときは
    native swapA の受理も li-negative なら取り消す。v28 では
    swapA の gap 上限と match の li-negative ガードも取り消し
    方式で適用する。それ以外は _eval23 と同一。"""
    if cl['j_only'] and _joint_blocked(cl, p, n_acc):
        return False, ''
    ok, branch = P23M._eval23(cl, cnt, seg, last_route, p, LS, dur,
                               ts, j_scale, cnt_fb=cnt_fb)
    if not ok:
        return ok, branch
    # v28: cold-start ゲート — 先行受理が無い状態での match 系
    # 受理は、(a) li 未測定かつ直前ラリーの主コート率が低い
    # (空コートのリードインで joint を塞いでも match が受け皿に
    # なる問題)、または (b) li が実測で交代なしと言っている
    # (li-negative) 場合に取り消す。cold_swap_neg=True のときは
    # (b) を swapA にも広げる (対照: v27 の a_id_veto は全状態が
    # 対象で court3d2 を悪化させたが、cold-start 限定なら同動画の
    # 先行 FP 1163 を塞げる可能性があるため別途グリッドする)。
    if p.get('cold_pos') and not n_acc \
            and branch in ('match', 'fbmatch'):
        ev = _id_evidence(cl)
        on = cl.get('ctx_on_pre')
        if not ev['li_sig_any'] and on is not None \
                and on < p['j_ctx_on_min']:
            return False, ''
        if not ev['li_sig_any'] \
                and p.get('cold_post_min') is not None \
                and cl.get('ctx_post_run', 0) < p['cold_post_min']:
            return False, ''
        if _cold_li_negative(cl):
            return False, ''
    if p.get('cold_swap_neg') and not n_acc and branch == 'swapA' \
            and not cl['j_only'] and _li_negative(cl, p):
        return False, ''
    mg = cl['maxgap']
    if branch == 'swapA' and not cl['j_only']:
        if p.get('a_id_veto', 'off') == 'lineg' \
                and _li_negative(cl, p):
            return False, ''
        # v28: swapA の gap 上限 (ウォームアップ型 FP 対策)
        if p.get('swapA_gap_hi') is not None \
                and mg['gap_len'] > p['swapA_gap_hi']:
            return False, ''
        # v28: 弱い swapA の sb2 抑止 — 後方 180 秒以内に別の
        # ブレークを指す li_qual クラスタがある場合、弱い qual の
        # swapA はそちらに譲る (court5 4978 vs 5100 liswapA、
        # court3d2 2725 vs GT2977 クラスタ群が動機)。
        if p.get('swapA_sb2') and cl.get('sb2_block') \
                and cl['qual'] is not None \
                and cl['qual'].get('swap_cluster') is not None \
                and cl['qual']['swap_cluster'] <= p['swapA_sb2_q']:
            return False, ''
    if branch == 'match' and not cl['j_only'] \
            and p.get('match_neg_thr') is not None:
        # v28: mg の li が「turnover≈0 かつ sig==0.0」と実測で
        # 言っている match は取り消す (試合中休止型 FP 対策)
        if mg.get('li_swap_sig') == 0.0 \
                and mg.get('li_turnover') is not None \
                and mg['li_turnover'] <= p['match_neg_thr']:
            return False, ''
    # --- v29: distrust による同一性経路の裏付け要求 ---
    # 同一性が信頼できない動画 (d>0) では、同一性証拠だけで受理
    # された経路に追加の裏付け (gap の長さ / turnover の上乗せ)
    # を要求する。取り消されたクラスタは li / xmatch / struct に
    # 落ちられる (カスケードの cnt は消費されない)。
    d = p.get('_distrust', 0.0)
    if d > 0.0:
        if branch == 'swapA' and not cl['j_only'] \
                and p.get('dwA_gap', 0.0) > 0.0 \
                and mg['gap_len'] < p['dwA_gap'] * d:
            return False, ''
        if branch == 'swapB' and not cl['j_only'] \
                and p.get('dwB_turn', 0.0) > 0.0 \
                and (mg.get('turnover') is None
                     or mg['turnover'] < (p['turn_long_min']
                                          + p['dwB_turn'] * d) * ts):
            return False, ''
        if branch == 'match' and not cl['j_only'] \
                and p.get('dwM_turn', 0.0) > 0.0:
            thr = p['turn_match_after'] if last_route == 'match' \
                else p['turn_match']
            if mg.get('turnover') is None \
                    or mg['turnover'] < (thr + p['dwM_turn'] * d) * ts:
                return False, ''
        if branch == 'joint' and cl['j_only'] \
                and p.get('dwJ_turn', 0.0) > 0.0 \
                and (mg.get('turnover') is None
                     or mg['turnover'] < (p['turn_match']
                                          + p['dwJ_turn'] * d) * ts):
            return False, ''
    return ok, branch


def _li_agg25(clusters, p):
    """v24 の _li_agg に非厳格版 qual (li_qual_ns) を追加する。
    li_qual / li_swapC_max / li_mturn は v24 と同一に保つ。"""
    P24M._li_agg(clusters, p)
    for cl in clusters:
        ms = cl['members']
        qual = [c for c in ms
                if c.get('li_swap_cluster') is not None
                and c['li_swap_cluster'] >= p['swap_thr']
                and c.get('li_n_matched', 0) >= 2
                and c.get('li_swap_sig') == 1.0
                and (c.get('li_swap_play') is None
                     or c['li_swap_play'] >= 0.5)]
        cl['li_qual_ns'] = max(qual, key=lambda c: c['li_swap_cluster']) \
            if qual else None


def _tail_member(cl, p, dur, last_pred):
    """窓端 tail 条件を満たす最初のメンバーを返す (なければ None)。"""
    best = None
    for c in cl['members']:
        if c['gap'][1] < dur - p['tail_margin']:
            continue
        if len(c['post']) != 0:
            continue
        if c['gap_len'] < p['tail_gap_min']:
            continue
        if c['turnover'] is None or c['turnover'] < p['tail_turn_min']:
            continue
        if len(c['pre']) < p['tail_pre_min']:
            continue
        if c.get('fb_n_post', 0) > p['tail_fbpost_max']:
            continue
        if p['tail_n_after_max'] is not None \
                and c.get('n_after', 0) > p['tail_n_after_max']:
            continue
        if c['pred'] - last_pred < p['min_seg']:
            continue
        if best is None or c['pred'] < best['pred']:
            best = c
    return best


def _eval25_core27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
                 cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0,
                 n_acc=None):
    """v25 の評価そのもの。戻り値 (ok, branch, pred_override)。"""
    ok, branch = _eval23_27(cl, cnt, seg, last_route, p, LS, dur, ts,
                              j_scale, cnt_fb=cnt_fb, n_acc=n_acc)
    if ok or cl['j_only']:
        return ok, branch, None
    mg = cl['maxgap']
    # --- 窓端 tail 経路 (post 欠落時の pre 側証拠のみでの受理) ---
    if p['tail_on']:
        tm = _tail_member(cl, p, dur, last_pred)
        if tm is not None:
            veto = veto_value(cl, p)
            if (veto is None or veto <= p['swap_veto']) \
                    and cnt >= p['cnt_match'] \
                    and cl['rest'] <= p['rest_match'] \
                    and kind_guard_match(cl, p):
                return True, 'tailmatch', float(tm['pred'])
    if not li_level:
        return False, '', None
    # li 経路の本数は union ラリーで数える (v24 と同じ)。
    if cnt_u is not None:
        cnt = cnt_u
    hybrid = p['gap_mode'] == 'hybrid'
    gl_r = mg['gap_len']
    gl_o = mg.get('gap_len_orig', gl_r)

    def gap_ge(thr):
        return gl_r >= thr or (hybrid and gl_o >= thr)

    mid = li_level == 1
    li_turn_mg = mg.get('li_turnover')
    cnt_swap_li = p['cnt_swap'] if p.get('li_cnt_swap') is None \
        else p['li_cnt_swap']
    # pred のメンバー寄せは mid 帯でのみ既定で有効 (full 帯は
    # v24 の較正がクラスタ pred 前提で、寄せると cascade の
    # cnt_u が 1 本差で崩れる箇所がある: court2sf GT5944)。
    member_pred = p['li_pred_mode'] == 'member' \
        and (mid or p['li_pred_full'])
    if p['li_swap']:
        if cnt >= cnt_swap_li and seg >= p['min_seg'] \
                and kind_guard_swap(cl, LS, p):
            if mid:
                # mid 帯は二段構え: play 裏付けのある厳格 qual は
                # 通常の mid 下限、裏付けの無い ns qual は高い
                # turnover を要求する (実測: GT593 は厳格 qual で
                # turn 0.44、GT1468 は ns qual で turn 0.71、
                # FP 2件は ns qual で turn 0.5)。
                attempts = []
                if cl['li_qual'] is not None:
                    attempts.append(
                        (cl['li_qual'], p['li_mid_turn_swap_min']))
                if cl['li_qual_ns'] is not None and (
                        cl['li_qual'] is None
                        or cl['li_qual_ns']['pred']
                        != cl['li_qual']['pred']):
                    attempts.append(
                        (cl['li_qual_ns'],
                         p['li_mid_turn_swap_min_ns']))
                for q, turn_floor in attempts:
                    turn = li_turn_mg if p['li_turn_src'] == 'mg' \
                        else q.get('li_turnover')
                    if turn is None:
                        continue
                    if p['use_conclusive'] \
                            and q['li_swap_cluster'] is not None \
                            and q['li_swap_cluster'] \
                            >= p['swap_conclusive']:
                        turn_floor = p['turn_conclusive']
                    if turn >= turn_floor * ts:
                        ov = float(q['pred']) if member_pred else None
                        return True, 'liswapA', ov
            elif cl['li_qual'] is not None:
                q = cl['li_qual']
                turn = li_turn_mg if p['li_turn_src'] == 'mg' \
                    else q.get('li_turnover')
                if turn is not None:
                    turn_floor = p['turn_swap_min'] \
                        if p['li_turn_swap_min'] is None \
                        else p['li_turn_swap_min']
                    if p['use_conclusive'] \
                            and q['li_swap_cluster'] is not None \
                            and q['li_swap_cluster'] \
                            >= p['swap_conclusive']:
                        turn_floor = p['turn_conclusive']
                    if turn >= turn_floor * ts:
                        ov = float(q['pred']) if member_pred else None
                        return True, 'liswapA', ov
        if (not mid or 'B' in p['li_mid_routes']) \
                and cl['li_swapC_max'] is not None \
                and cl['li_swapC_max'] >= p['swap_thr'] \
                and gap_ge(p['gap_long']) \
                and (p['li_gap_hi'] is None
                     or gl_r <= p['li_gap_hi']
                     or (hybrid and gl_o <= p['li_gap_hi'])) \
                and cnt >= max(p['cnt_long'], cnt_swap_li) \
                and seg >= p['min_seg'] \
                and li_turn_mg is not None \
                and li_turn_mg >= p['turn_long_min'] * ts:
            return True, 'liswapB', None
    if p['li_match'] and (not mid or 'M' in p['li_mid_routes']):
        thr = p['turn_match_after'] if last_route == 'match' \
            else p['turn_match']
        if mid:
            thr = thr * p['li_mid_turn_scale']
        if p['li_turn_src'] == 'member' \
                and cl.get('li_mturn_member') is not None:
            mm = cl['li_mturn_member']
            turn_m = cl['li_mturn']
            lv = mm.get('li_swap_cluster')
            sig_m = mm.get('li_swap_sig')
            npre = mm.get('li_n_pre', 0)
            npost = mm.get('li_n_post', 0)
            sameseg_ok = not p['li_match_sameseg'] or (
                mm.get('li_seg_pre', -1) >= 0
                and mm.get('li_seg_pre') == mm.get('li_seg_post'))
            src_member = mm
        else:
            turn_m = li_turn_mg
            lv = li_veto_value(cl, p)
            sig_m = mg.get('li_swap_sig')
            npre = mg.get('li_n_pre', 0)
            npost = mg.get('li_n_post', 0)
            sameseg_ok = not p['li_match_sameseg'] or (
                mg.get('li_seg_pre', -1) >= 0
                and mg.get('li_seg_pre') == mg.get('li_seg_post'))
            src_member = mg
            if mg.get('li_n_matched', 0) < 2:
                return False, '', None
        if turn_m is None:
            return False, '', None
        if p['li_veto_mode'] == 'off':
            lv_ok = True
        elif p['li_veto_mode'] == 'sig':
            lv_ok = lv is None or lv <= p['swap_veto'] \
                or sig_m != 1.0
        else:
            lv_ok = lv is None or lv <= p['swap_veto']
        if turn_m >= thr * ts \
                and cnt >= p['cnt_match'] \
                and gap_ge(p['gap_match']) \
                and lv_ok \
                and sameseg_ok \
                and npre > 0 and npost > 0 \
                and cl['rest'] <= p['rest_match'] \
                and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            ov = float(src_member['pred']) if member_pred else None
            return True, 'limatch', ov
    return False, '', None


# ---------------- v26 追加機構 ----------------

def _h_loc(cl):
    """クラスタの局所健全度: li が測れている (n_matched>=2 かつ
    li_swap_sig が None でない) メンバーの li_sig_margin の最大。"""
    q = [float(c.get('li_sig_margin') or 0.0) for c in cl['members']
         if c.get('li_n_matched', 0) >= 2
         and c.get('li_swap_sig') is not None]
    return max(q) if q else 0.0


def _loc_level(hloc, p):
    if hloc >= p['loc_full']:
        return 2
    if hloc >= p['loc_mid']:
        return 1
    return 0


def _eff_gap_end(c):
    """v24 のアンカー gap_end 規則 (patho なら頑健 gap_end)。"""
    o = c.get('orig') or {}
    if float(o.get('gap_len', 0.0)) >= 300.0:
        return float(c['gap_end_r'])
    return float(c['gap'][1])


def _next_break(rallies, ge, dur, gap_thr):
    """ge から、v16 F ラリーの次の >=gap_thr ギャップ手前のラリー
    終了までの時間。無ければ dur - ge。"""
    prev_end = None
    for a, b in rallies:
        if b <= ge:
            prev_end = b
            continue
        if prev_end is not None and a - prev_end >= gap_thr:
            return prev_end - ge
        prev_end = b
    return dur - ge


def _promo_guards(cl, branch, cnt_u, p):
    """昇格 li 受理のガード (next_break / cnt_u)。"""
    if p['promo_cnt_min'] is not None:
        if cnt_u is None or cnt_u < p['promo_cnt_min']:
            return False
    if p['nb_on']:
        if branch == 'liswapA':
            ms = [m for m in (cl['li_qual'], cl.get('li_qual_ns'))
                  if m is not None]
        elif branch == 'liswapB':
            ms = [cl['maxgap']]
        else:  # limatch
            ms = [cl['li_mturn_member'] or cl['maxgap']]
        if not any(m.get('x_nb') is not None
                   and m['x_nb'] >= p['nb_min'] for m in ms):
            return False
    return True


def _xmatch(cl, cnt_u, seg, p):
    """試合交代経路: 完全な顔ぶれ交代 (li_turnover 高・照合ゼロ・
    セグメント変化) + 長い gap + 本数。"""
    if cl['maxgap']['gap_len'] < p['x_gap_min']:
        return False
    if cnt_u is None or cnt_u < p['cnt_match']:
        return False
    if seg < p['min_seg']:
        return False
    for c in cl['members']:
        if (c.get('li_turnover') is not None
                and c['li_turnover'] >= p['x_turn']
                and c.get('li_n_matched', 99) <= p['x_nm_max']
                and c.get('li_n_pre', 0) >= p['x_npre_min']
                and c.get('li_n_post', 0) >= p['x_npost_min']
                and c.get('li_seg_pre', -1) >= 0
                and c.get('li_seg_post', -1) >= 0
                and c['li_seg_pre'] != c['li_seg_post']):
            return True
    return False


def _eval27(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0,
            cnt_fb=None, li_level=0, cnt_u=None, last_pred=0.0,
            promoted=False, sb_block=False, n_acc=None):
    ok, branch, ov = _eval25_core27(cl, cnt, seg, last_route, p, LS, dur,
                                  ts, j_scale, cnt_fb=cnt_fb,
                                  li_level=li_level, cnt_u=cnt_u,
                                  last_pred=last_pred, n_acc=n_acc)
    if ok and branch in ('liswapA', 'liswapB', 'limatch') and promoted:
        if (p['sb_on'] and sb_block) \
                or not _promo_guards(cl, branch, cnt_u, p):
            ok, branch, ov = False, '', None
        else:
            ov = None  # 昇格時はクラスタ pred で受理する
    if not ok and p['x_on'] and not cl['j_only']:
        if _xmatch(cl, cnt_u if cnt_u is not None else cnt, seg, p):
            return True, 'xmatch', None
    if not ok and p.get('struct_on') \
            and p.get('_distrust', 0.0) >= p['struct_d_min']:
        if _struct_ok(cl, cnt, seg, p, n_acc):
            return True, 'struct', None
    # --- v30: 単独受理経路 (型が contra の動画でのみ有効) ---
    if not ok and p.get('solo_on') and p.get('_solo_active') \
            and not cl['j_only']:
        mg = cl['maxgap']
        # soloL: li strict qual + li turn の単独強証拠。動画
        # ゲートと sb を経由しない代わりに cnt_u ガードを課す。
        # cnt_mode='u' では本数条件を union 本数のみで見る
        # (v16 検出が崩れた区間では cnt が枯渇するため)。
        cnt_ok = cnt_u is not None and cnt_u >= p['soloL_cnt_u_min'] \
            if p['soloL_cnt_mode'] == 'u' else \
            (cnt >= p['cnt_swap']
             and (cnt_u is None or cnt_u >= p['soloL_cnt_u_min']))
        if cl['li_qual'] is not None and seg >= p['min_seg'] \
                and cnt_ok \
                and kind_guard_swap(cl, LS, p):
            q = cl['li_qual']
            turn = mg.get('li_turnover') if p['li_turn_src'] == 'mg' \
                else q.get('li_turnover')
            if turn is not None and turn >= p['soloL_turn_min'] * ts:
                return True, 'soloL', None
        # soloT: 全体 turnover の単独強証拠 + 構造条件 + swap veto。
        # soloT_li_turn_min > 0 のときは li turnover の弱い裏付け
        # (照合 1 件でも測れていること) を追加で要求する。
        if mg.get('turnover') is not None \
                and (p['soloT_li_turn_min'] <= 0.0
                     or (mg.get('li_turnover') is not None
                         and mg['li_turnover']
                         >= p['soloT_li_turn_min'])) \
                and mg['turnover'] >= p['soloT_turn_min'] * ts \
                and cnt_u is not None \
                and cnt_u >= p['soloT_cnt_u_min'] \
                and seg >= p['min_seg'] \
                and p['gap_match'] <= mg['gap_len'] <= p['soloT_gap_hi'] \
                and cl['rest'] <= p['rest_match'] \
                and (cl['swapC_max'] is None
                     or cl['swapC_max'] <= p['swap_veto']) \
                and kind_guard_match(cl, p):
            return True, 'soloT', None
    return ok, branch, ov


def _struct_ok(cl, cnt, seg, p, n_acc=None):
    """v29 構造経路: 同一性特徴を一切使わず、cnt (直前受理からの
    ラリー本数 = ゲームのラリー数) / gap_len (休憩の長さ) /
    rest (休憩後に続くラリー数) / seg (区間長) だけで判定する。
    同一性が「測れていて全ソースが変化なし」の場合のみ矛盾と
    して塞ぐ。cold-start では主コート率ガードで空コートの
    リードインを塞ぐ (v28 の ctx を流用)。"""
    mg = cl['maxgap']
    if cnt < p['struct_cnt_min']:
        return False
    if mg['gap_len'] < p['struct_gap_min']:
        return False
    if cl['rest'] > p['struct_rest_max']:
        return False
    if seg < p['struct_seg_min']:
        return False
    if not cl['j_only'] and not kind_guard_match(cl, p):
        return False
    # 先読み: 休憩後の区間もゲーム形状 (長さ・本数) でなければ
    # ゲーム終了とはみなさない (試合中の長い中断を弾く)。
    if p.get('struct_lookahead') and not cl.get('struct_next_ok'):
        return False
    # 弱い同一性の下限: 測れていて完全にゼロなら同一性経路と
    # 同様に疑う (contra より弱い形)。
    wt = p.get('struct_weak_turn', 0.0)
    if wt > 0.0:
        t = mg.get('turnover')
        s = cl.get('swapC_max')
        if t is not None and t < wt \
                and not (s is not None and s >= 0.3):
            return False
    if p.get('struct_ctx_guard') and not n_acc:
        on = cl.get('ctx_on_pre')
        if on is not None and on < p['j_ctx_on_min']:
            return False
    if p.get('struct_contra'):
        ms = cl['members']
        turns = [c['turnover'] for c in ms
                 if c.get('turnover') is not None]
        if turns and max(turns) <= p['struct_contra_turn']:
            swaps = [c['swap_cluster'] for c in ms
                     if c.get('swap_cluster') is not None
                     and c.get('n_matched', 0) >= 2]
            lis = [c['li_swap_cluster'] for c in ms
                   if c.get('li_swap_cluster') is not None
                   and c.get('li_n_matched', 0) >= 2]
            if (not swaps or max(swaps) <= p['struct_contra_swap']) \
                    and (not lis
                         or max(lis) <= p['struct_contra_swap']):
                return False
    return True


def identity_reliability(clusters, p):
    """動画レベルの同一性信頼性 rel と、その元統計を返す。
    rel_stat='q25': gap>=25 のクラスタ中の qual 率 (同一性の
    過剰発火率)。真の境界はクラスタの少数派なので、qual が
    ありふれている動画では同一性信号が識別力を失っている。
    rel = clip((rel_hi - q) / (rel_hi - rel_lo), 0, 1)。"""
    stat = p.get('rel_stat', 'q25')
    if stat == 'q25':
        pool = [c for c in clusters if c['maxgap']['gap_len'] >= 25]
        q = float(np.mean([c['qual'] is not None for c in pool])) \
            if pool else 0.0
    elif stat == 'q60':
        pool = [c for c in clusters if c['maxgap']['gap_len'] >= 60]
        q = float(np.mean([c['qual'] is not None for c in pool])) \
            if pool else 0.0
    elif stat == 'qall':
        q = float(np.mean([c['qual'] is not None for c in clusters])) \
            if clusters else 0.0
    elif stat == 'sc60':
        pool = [c for c in clusters if c['maxgap']['gap_len'] >= 60]
        q = float(np.mean([c['swapC_max'] is not None
                           and c['swapC_max'] >= p['swap_thr']
                           for c in pool])) if pool else 0.0
    else:
        q = 0.0
    lo, hi = p['rel_lo'], p['rel_hi']
    rel = 1.0 if hi <= lo else min(1.0, max(0.0, (hi - q) / (hi - lo)))
    return rel, q


def _src_verdicts(cl):
    """情報源ごとの verdict (+1 変化あり / -1 実測否定 / 0 無言)。
    diag_v30 と同一の定義。"""
    ms = cl['members']
    v = {}
    if cl.get('qual') is not None:
        v['G'] = 1
    elif any(c.get('n_matched', 0) >= 2 and c.get('swap_sig') == 0.0
             and c.get('swap_cluster') is not None
             and c['swap_cluster'] <= 0.1 for c in ms):
        v['G'] = -1
    else:
        v['G'] = 0
    if cl.get('li_qual') is not None:
        v['L'] = 1
    elif cl.get('li_swapC_max') is not None and cl['li_swapC_max'] <= 0.1:
        v['L'] = -1
    else:
        v['L'] = 0
    t = cl['maxgap'].get('turnover')
    v['T'] = 1 if (t is not None and t >= 0.5) else \
        (-1 if (t is not None and t <= 0.15) else 0)
    lt = cl['maxgap'].get('li_turnover')
    v['LT'] = 1 if (lt is not None and lt >= 0.5) else \
        (-1 if (lt is not None and lt <= 0.15) else 0)
    fb = cl['maxgap']
    if fb.get('fb_swap_sig') == 1.0 and (fb.get('fb_swap_frac') or 0) >= 0.5:
        v['F'] = 1
    elif fb.get('fb_swap_sig') == 0.0 and fb.get('fb_n_match', 0) >= 2:
        v['F'] = -1
    else:
        v['F'] = 0
    return v


def reliability30(clusters, p, rel=None, q=None):
    """v30 信頼性: q25 (過剰発火) に矛盾率と発火不足を加え、
    崩壊の型を返す。contra = gap>=25 のクラスタのうち、
    qual 級の +1 証拠 (G または L) と他ソースの -1 が同居する
    割合。under60 = gap>=60 のクラスタのうち、どのソースも
    +1 を出さない割合。型: over (distrust>0)、contra
    (contra>=contra_thr または under60>=under_thr)、ok。"""
    if rel is None:
        rel, q = identity_reliability(clusters, p)
    pool25 = [c for c in clusters if c['maxgap']['gap_len'] >= 25]
    n_contra = 0
    for cl in pool25:
        v = _src_verdicts(cl)
        strong = v['G'] == 1 or v['L'] == 1
        deny = any(v[s] == -1 for s in ('G', 'L', 'T', 'LT', 'F'))
        if strong and deny:
            n_contra += 1
    contra = n_contra / len(pool25) if pool25 else 0.0
    pool60 = [c for c in clusters if c['maxgap']['gap_len'] >= 60]
    n_under = sum(1 for cl in pool60
                  if 1 not in _src_verdicts(cl).values())
    under60 = n_under / len(pool60) if pool60 else 0.0
    types = []
    if rel < 1.0:
        types.append('over')
    if contra >= p['contra_thr'] or under60 >= p['under_thr']:
        types.append('contra')
    if not types:
        types.append('ok')
    return dict(rel=rel, q25=q, contra=contra, under60=under60,
                types=tuple(types))


def _sb_ge(cl, p):
    """sb 照合用の gap_end。sb_gap_src='robust' かつ病理的 gap
    (orig gap_len >= sb_patho_min) では頑健 gap_end を使う。"""
    mg = cl['maxgap']
    if p.get('sb_gap_src') == 'robust' \
            and mg['gap_len'] >= p['sb_patho_min'] \
            and mg.get('gap_end_r') is not None:
        return float(mg['gap_end_r'])
    return float(mg['gap'][1])


def _pos_correct(epred, cl, p, urallies):
    """位置補正: pred を union ラリーの連なり (間隔 <=
    pos_corr_win) の最終ラリー終了まで前進させる。前進量が
    pos_corr_max_shift を超える場合は補正しない。"""
    if not urallies:
        return epred
    cur = None
    for a, b in urallies:
        if b <= epred + 3.0 and (cur is None or b > cur):
            cur = b
    if cur is None:
        return epred
    changed = True
    while changed:
        changed = False
        for a, b in urallies:
            if a - cur <= p['pos_corr_win'] and b > cur \
                    and a <= epred + p['pos_corr_max_shift']:
                cur = b
                changed = True
    if epred < cur <= epred + p['pos_corr_max_shift']:
        return float(cur)
    return epred


def _attach_ctx_on(clusters, name, rallies, p):
    """各クラスタに ctx_on_pre (直前 1200 秒の F ラリーのうち
    主コート上にあるものの割合) を付ける。主コートは動画内の
    全 F ラリー位置の中央値 ± kz*MAD (動画内自己較正)。
    idtracks が無い動画では None のまま (ゲート無効)。"""
    ipath = ROOT / f'runs/v15/{name}_idtracks.npz'
    if not ipath.exists():
        return
    idz = np.load(ipath)
    times, tracks = idz['times'], idz['tracks']
    pos = []
    for a, b in rallies:
        m = (times >= a) & (times <= b)
        if not m.any():
            pos.append(None)
            continue
        tr = tracks[:, m, :]
        present = np.abs(tr).sum(axis=2) > 0
        if not present.any():
            pos.append(None)
            continue
        pos.append((float(np.median(tr[:, :, 0][present])),
                    float(np.median(tr[:, :, 1][present]))))
    pts = np.array([q for q in pos if q is not None])
    if len(pts) < 20:
        return
    mx, my = np.median(pts, axis=0)
    sx = max(1.4826 * np.median(np.abs(pts[:, 0] - mx)), 5.0)
    sy = max(1.4826 * np.median(np.abs(pts[:, 1] - my)), 5.0)
    kz = p.get('j_ctx_kz', 1.5)
    flags = np.array([False if q is None else
                      (abs(q[0] - mx) <= kz * sx
                       and abs(q[1] - my) <= kz * sy)
                      for q in pos])
    starts_r = np.array([a for a, b in rallies])
    for cl in clusters:
        m = (starts_r >= cl['pred'] - 1200) & (starts_r < cl['pred'])
        cl['ctx_on_pre'] = float(flags[m].mean()) if m.sum() >= 5 \
            else 0.0
        # 後方文脈: gap_end 直後から、次の長い空白 (>=cold_post_gap)
        # が来るまでに何本のラリーが続くか (上限 horizon 秒)。
        ge = float(cl['maxgap']['gap'][1])
        n = 0
        prev_end = ge
        for a, b in rallies:
            if a < ge:
                continue
            if a - prev_end >= p.get('cold_post_gap', 120.0):
                break
            if a - ge > p.get('cold_post_horizon', 1200.0):
                break
            n += 1
            prev_end = b
        cl['ctx_post_run'] = n


def select(name, p, mode='VJ', verbose=True, cands_dir=None):
    cdir = cands_dir or CANDS_DIR
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    level = li_level_of(health, p)
    cands = P20M.filter_cands(cj['candidates'], mode)
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
    starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
    from v23_features import union_rallies
    urallies = union_rallies(
        rallies, [tuple(map(float, r)) for r in l18['rallies_f']])
    starts_u = np.array([a for a, b in urallies])
    # --- v32: 同一性死フォールバック (fb32) ---
    # H が極低の動画では構造特徴の基礎ラリーを base (未フィルタ) に
    # 差し替える。同一性特徴 (候補 dict 内) は変更しない。
    fb32 = bool(p.get('fb32_on')) \
        and health < p.get('fb32_h_thr', 0.15)
    if fb32:
        import v16_features as F16
        base16 = [tuple(map(float, r)) for r in l1['rallies_base']]
        base18 = [tuple(map(float, r)) for r in l18['rallies_base']]
        rallies = base16
        starts = np.array([r[0] for r in rallies])
        starts18 = np.array([float(r[0]) for r in base18])
        urallies = base16
        starts_u = np.array([a for a, b in urallies])
        if p.get('fb32_gap', True):
            for c in cands:
                ge = F16.next_subst_start(base16, float(c['pred']), dur)
                c['gap'] = [float(c['pred']), float(ge)]
                c['gap_len'] = float(ge) - float(c['pred'])
    # --- v33: コート幾何のみのラリー検証 (geo33) ---
    # 構造特徴の基礎ラリーを幾何検証済み base ラリーに差し替える。
    # 同一性特徴 (候補 dict 内) は変更しない。fb32 と同じ位置。
    geo33 = bool(p.get('geo33_on')) \
        and (p.get('geo33_gate', 'all') == 'all'
             or health < p.get('geo33_h_thr', 0.15))
    if geo33:
        import v16_features as F16
        import v33_common as V33
        K33 = int(p.get('geo33_K', 3))
        g16 = V33.geo_rallies(name, 16, K33)
        g18 = V33.geo_rallies(name, 18, K33)
        rallies = g16
        starts = np.array([r[0] for r in rallies])
        starts18 = np.array([float(r[0]) for r in g18])
        urallies = g16
        starts_u = np.array([a for a, b in urallies])
        if p.get('geo33_gap', True):
            for c in cands:
                ge = F16.next_subst_start(g16, float(c['pred']), dur)
                c['gap'] = [float(c['pred']), float(ge)]
                c['gap_len'] = float(ge) - float(c['pred'])
    # --- v34: モーション事前フィルタ (mot34) ---
    # 構造特徴の基礎ラリーを、モーション選択 tracklet から再構築
    # したラリー列に差し替える。同一性特徴は変更しない。
    # fb32 / geo33 と同じ差し替え位置。
    mot34 = bool(p.get('mot34_on')) \
        and (p.get('mot34_gate', 'all') == 'all'
             or health < p.get('mot34_h_thr', 0.15))
    if mot34:
        import v16_features as F16
        import v34_common as V34
        rtag = p.get('mot34_rule', 'A')
        if p.get('mot34_mode', 'max') == 'f':
            mr = V34.motf_rallies(name, V34.RULES[rtag], rtag)
        else:
            mr = V34.mot_rallies(name, V34.RULES[rtag], rtag)
        rallies = mr
        starts = np.array([r[0] for r in rallies])
        starts18 = starts
        urallies = mr
        starts_u = starts
        if p.get('mot34_gap', True):
            for c in cands:
                ge = F16.next_subst_start(mr, float(c['pred']), dur)
                c['gap'] = [float(c['pred']), float(ge)]
                c['gap_len'] = float(ge) - float(c['pred'])
    # --- v33: gap の密度ベース化 (dens33) ---
    # 候補 gap を base ラリーの活動密度ベースのブレーク尺度に置換。
    dens33 = bool(p.get('dens33_on')) \
        and (p.get('dens33_gate', 'all') == 'all'
             or health < p.get('dens33_h_thr', 0.15))
    if dens33:
        import v33_common as V33
        runs33 = V33.low_runs(name, p.get('dens33_W', 60),
                              p.get('dens33_theta', 0.3))
        for c in cands:
            s33, e33, l33 = V33.density_break(
                name, float(c['gap'][0]), float(c['gap'][1]),
                p.get('dens33_W', 60), p.get('dens33_theta', 0.3), runs33)
            c['gap'] = [float(s33), float(e33)]
            c['gap_len'] = float(l33)
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    _li_agg25(clusters, p)
    for cl in clusters:
        for c in cl['members']:
            c['n_after'] = int(((starts > c['pred'])
                                & (starts <= dur)).sum())
    # --- v26: 局所健全度によるクラスタ別 li レベルと昇格ガード ---
    for cl in clusters:
        for c in cl['members']:
            c['x_nb'] = _next_break(rallies, _eff_gap_end(c), dur,
                                    p['nb_gap'])
        hl = _h_loc(cl)
        cl['h_loc'] = hl
        loc = _loc_level(hl, p) if p['loc_gate'] else 0
        if p['loc_gate'] and level == 0 and loc > 0:
            cl['li_level26'] = min(loc, p['loc_cap'])
            cl['promoted26'] = True
        else:
            cl['li_level26'] = level
            cl['promoted26'] = False
        cl['sb_block26'] = False
    if p['loc_gate'] and p['sb_on']:
        for i, cl in enumerate(clusters):
            if not cl['promoted26']:
                continue
            ge = _sb_ge(cl, p)
            for o in clusters:
                if o['pred'] > cl['pred'] \
                        and (p['sb_jblock'] or not o['j_only']) \
                        and abs(_sb_ge(o, p) - ge) <= p['sb_tol'] \
                        and (o['li_qual'] is not None
                             or (p['sb_mode'] == 'v26'
                                 and o.get('li_qual_ns') is not None)):
                    cl['sb_block26'] = True
                    break
    # --- v28: swapA sb2 抑止フラグ (後方の li_qual クラスタ) ---
    for cl in clusters:
        ge = _sb_ge(cl, p)
        cl['sb2_block'] = any(
            cl['pred'] < o['pred'] <= cl['pred'] + p['swapA_sb2_win']
            and o['li_qual'] is not None
            and abs(_sb_ge(o, p) - ge) > 30
            for o in clusters)
    j_scale = 1.0
    if p['j_norm'] == 'div':
        pool = clusters if p['j_norm_scope'] == 'all' \
            else [c for c in clusters if c['j_only']]
        jturns = [c['maxgap']['turnover'] for c in pool
                  if c['maxgap']['turnover'] is not None]
        if jturns:
            j_scale = float(min(max(
                np.percentile(np.array(jturns), p['j_norm_q']),
                p['j_norm_floor']), 1.0))
    ts = p['turn_thr_scale']
    for cl in clusters:
        # v28: 試合文脈ゲート用の直前 1200 秒 F ラリー蓄積
        cl['ctx_pre1200'] = int(((starts >= cl['pred'] - 1200)
                                 & (starts < cl['pred'])).sum())
    _attach_ctx_on(clusters, name, rallies, p)
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    # --- v29: struct 先読み特徴 (休憩後の区間の形状) ---
    for cl in clusters:
        ge = float(cl['maxgap']['gap'][1])
        nxt = [o for o in clusters
               if o['pred'] > ge + 60
               and o['maxgap']['gap_len'] >= p['struct_gap_min']]
        if nxt:
            o = min(nxt, key=lambda o: o['pred'])
            cnt_n = int(((starts >= ge) & (starts < o['pred'])).sum())
            cl['struct_next_ok'] = bool(
                p['struct_next_dur_lo'] <= o['pred'] - ge
                <= p['struct_next_dur_hi']
                and p['struct_next_cnt_lo'] <= cnt_n
                <= p['struct_next_cnt_hi'])
        else:
            cl['struct_next_ok'] = True
    # --- v29: 同一性信頼性 → distrust (p のローカルコピーに注入) ---
    rel, rel_q = identity_reliability(clusters, p)
    # --- v30: 型判定 (矛盾・発火不足) と solo 有効化 ---
    rel30 = reliability30(clusters, p, rel=rel, q=rel_q)
    solo_active = bool(set(rel30['types']) & set(p['solo_types']))
    p = dict(p, _distrust=1.0 - rel, _rel_q=rel_q,
             _vtype=rel30['types'], _solo_active=solo_active,
             _contra=rel30['contra'], _under60=rel30['under60'])

    def cnt_of(cl, last_pred):
        pred = cl['pred']
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        if starts18 is not None and not cl['j_only'] \
                and p['cnt_mode'] in ('max18', 'max18n', 'rescue'):
            cnt18 = int(((starts18 >= last_pred)
                         & (starts18 < pred)).sum())
            if p['cnt_mode'] in ('max18', 'max18n'):
                cnt = max(cnt, cnt18)
            elif cnt < p['cnt_match'] \
                    and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
                cnt = cnt18
        return cnt

    def cnt_fb_of(cl, last_pred, cnt16):
        if starts18 is None:
            return cnt16
        pred = cl['pred']
        cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
        if p['cnt_fb_mode'] == '18':
            return cnt18
        if p['cnt_fb_mode'] == 'rescue':
            if cnt16 < p['cnt_match'] \
                    and cnt18 >= p['cnt_rescue_ratio'] * max(cnt16, 1):
                cnt = cnt18
        return cnt16

    preds = []
    history = []
    last_pred = 0.0
    last_acc = -1e9
    last_route = None
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = cnt_of(cl, last_pred)
        seg = pred - last_pred
        cnt_fb = cnt_fb_of(cl, last_pred, cnt)
        pred_u = pred
        if p['cnt_u_mode'] == 'member_max':
            pred_u = max(float(c['pred']) for c in cl['members'])
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred_u)).sum())
        n_acc = len(history)
        ok, branch, ov = _eval27(cl, cnt, seg, last_route, p, LS, dur, ts,
                                 j_scale, cnt_fb=cnt_fb,
                                 li_level=cl['li_level26'],
                                 cnt_u=cnt_u, last_pred=last_pred,
                                 promoted=cl['promoted26'],
                                 sb_block=cl['sb_block26'],
                                 n_acc=n_acc)
        if not ok and p['defer'] and history:
            lp, lge, _lr = history[-1]
            if abs(cl['maxgap']['gap'][1] - lge) <= p['group_tol']:
                ppred = history[-2][0] if len(history) >= 2 else 0.0
                proute = history[-2][2] if len(history) >= 2 else None
                cnt2 = cnt_of(cl, ppred)
                seg2 = pred - ppred
                cnt_fb2 = cnt_fb_of(cl, ppred, cnt2)
                cnt_u2 = int(((starts_u >= ppred)
                              & (starts_u < pred_u)).sum())
                ok2, branch2, ov2 = _eval27(
                    cl, cnt2, seg2, proute, p, LS, dur, ts, j_scale,
                    cnt_fb=cnt_fb2, li_level=cl['li_level26'],
                    cnt_u=cnt_u2, last_pred=ppred,
                    promoted=cl['promoted26'],
                    sb_block=cl['sb_block26'], n_acc=n_acc)
                if ok2:
                    ok, branch, ov = True, branch2 + '+defer', ov2
                    cnt, seg = cnt2, seg2
        if ok:
            epred = ov if ov is not None else pred
            mg = cl['maxgap']
            # --- v30: 位置補正 (長い休憩の代表時刻の寄り) ---
            if p['pos_corr'] \
                    and (p['pos_corr_types'] is None
                         or set(rel30['types'])
                         & set(p['pos_corr_types'])) \
                    and mg['gap_len'] >= p['pos_corr_gap_min']:
                epred = _pos_correct(epred, cl, p, urallies)
            veto = veto_value(cl, p)
            preds.append((epred, None,
                          f"{branch}: cnt{cnt} seg{seg:.0f} "
                          f"swapCmax{cl['swapC_max']} "
                          f"turn{mg['turnover']} gap{mg['gap_len']:.0f} "
                          f"(orig {mg.get('gap_len_orig', -1):.0f}) "
                          f"rest{cl['rest']} veto{veto} "
                          f"li[swapC{mg.get('li_swap_cluster')} "
                          f"n{mg.get('li_n_matched')} "
                          f"turn{mg.get('li_turnover')} "
                          f"sig{mg.get('li_swap_sig')} "
                          f"max{cl['li_swapC_max']}] "
                          f"[{cl['rep']['kind']}@{pred:.0f}]"))
            history.append((epred, mg['gap'][1], branch.split('+')[0]))
            last_pred = epred
            last_acc = epred
            last_route = branch.split('+')[0]
    tp, fps, hit, prec, rec = evaluate([(t, g, r) for t, g, r in preds],
                                       bounds)
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True,
                         'reason': reason})
        else:
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False,
                         'reason': None})
    for t, reason in fps:
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False,
                     'reason': reason})
    if verbose:
        print(f"=== v30 {name} (H {health:.3f} li_level {level} "
              f"rel {rel:.2f} q {rel_q:.2f} type {rel30['types']} "
              f"contra {rel30['contra']:.2f} "
              f"under60 {rel30['under60']:.2f}): "
              f"予測 {len(preds)} TP {tp} FP {len(fps)} "
              f"precision {prec:.2f} recall {rec:.2f}")
        for r in rows:
            if r['gt'] is not None and r['ok']:
                print(f"  GT {r['gt']:5d} ✓ 予測 {r['pred']:7.1f} "
                      f"(誤差 {r['err']:+.0f}s) [{r['reason']}]")
            elif r['gt'] is not None:
                print(f"  GT {r['gt']:5d} ✗ 見逃し")
            else:
                print(f"  予測 {r['pred']:7.1f} ✗ 誤検出 [{r['reason']}]")
    return {'video': name, 'fb32': fb32, 'geo33': geo33, 'dens33': dens33,
            'mot34': mot34,
            'identity_health': health, 'li_level': level,
            'reliability': rel, 'rel_q': rel_q, 'distrust': 1.0 - rel,
            'vtype': list(rel30['types']), 'contra': rel30['contra'],
            'under60': rel30['under60'], 'solo_active': solo_active,
            'preds': [{'t': t, 'reason': r} for t, g, r in preds],
            'gt': list(bounds), 'tp': tp, 'fp': len(fps),
            'precision': prec, 'recall': rec, 'rows': rows}


# v25 凍結構成 P25F (2026-11-25、グリッド r1-r3 で決定)。
# 土台は P24F。変更は3点: (1) ゲート段階化 — mid 帯
# (0.035 <= H < 0.055) では li 経路を liswapA のみに限定し、
# qual を二段構え (厳格 qual は turn 下限 0.35、play 裏付けの
# 無い ns qual は 0.6) で評価する。(2) mid 帯でのみ受理 pred を
# 証拠メンバーの pred に寄せる。(3) 窓端 tail 経路。
# 開発8動画で P 0.87 / R 0.89 (TP34/FP5、GT38)。対照 P24F は
# 同一8動画で TP31/FP6。
P25F = dict(P27,
            li_gate_mode='tiered', li_health_lo=0.035,
            li_health_hi=0.055,
            li_mid_turn_swap_min=0.35, li_mid_turn_swap_min_ns=0.6,
            li_mid_routes='A', li_pred_mode='member',
            li_pred_full=False,
            tail_on=True, tail_gap_min=90.0, tail_turn_min=0.85,
            tail_pre_min=2, tail_fbpost_max=20, tail_n_after_max=None,
            tail_margin=15.0)

# v26 凍結構成 P26F (2026-11-25、grid_v26 r1/r2 で決定)。
# 土台は P25F。追加は2点: (1) 局所健全度ゲート — 全体ゲートが
# li を切る動画でのみ、h_loc>=loc_mid のクラスタを mid (cap=1)
# まで昇格。昇格 li は sb (同一ブレーク優先) + cnt_u>=26 の
# ガード付き、受理 pred はクラスタ pred。nb ガードは全閾値で
# 真陽性を塞いだため不採用 (grid r1/r2 で実測)。
# (2) xmatch 経路 (完全 turnover の試合交代)。
# 開発9動画 (GT44) で P 0.89 / R 0.91 (TP40/FP5)。対照 P25F は
# 同一9動画で TP36/FP5。court4d2 は 2/0 → 6/0、他動画は不変。
P27BASE = dict(P25F,
            loc_gate=True, loc_mid=0.4, loc_full=0.9, loc_cap=1,
            sb_on=True, sb_tol=20.0,
            nb_on=False, nb_min=120.0, nb_gap=50.0,
            promo_cnt_min=26,
            x_on=True, x_turn=0.9, x_nm_max=1, x_npre_min=3,
            x_npost_min=1, x_gap_min=120.0)


# v27 凍結構成 P27F (2026-11-25、grid_v27 / grid_v27_r2 で決定)。
# 土台は P27BASE (= P26F)。追加は joint 系経路の li-negative
# veto のみ (j_id_veto='lineg', j_veto_swap_max=0.0): li sig が
# 測れているのに sig==1.0 のメンバーが皆無で li_swapC_max==0.0
# の j_only クラスタでは joint/jointA/jointB を発火させない。
# 開発10動画 (GT50、全て開発データ) で P 0.83 / R 0.86
# (TP43/FP9)。対照 (veto off) は同一10動画で TP41/FP12。
# 棄却した変種: j_veto_swap_max 0.25/0.5 (irish の joint 的中を
# 食う)、sb_mode='strict' (court1 が退化)、a_id_veto (native
# swapA への拡張、court3d2 が悪化)、sb_jblock=False (court1 が
# 退化)、cnt_u_mode='member_max' (全動画で無変化)。
P27F = dict(P27BASE,
            j_id_veto='lineg', j_veto_swap_max=0.0,
            a_id_veto='off', sb_mode='v26', sb_jblock=True,
            cnt_u_mode='pred')


# v28 凍結構成 P28F (2026-11-25、grid_v28 で決定)。
# 土台は P27F。追加機構は5点 (いずれも実測で分離を確認):
# (1) joint 位置文脈ゲート (j_ctx_mode='pos'): li sig 未測定の
#     j_only クラスタは、直前 1200 秒の F ラリーの主コート率
#     (動画内中央値 ±1.5*MAD で自己較正) が 0.5 未満なら発火
#     させない。court5 リードイン joint FP 4件を抑止し、開発の
#     li 未測定 joint 的中 (gltc 3034、主コート率 0.73) は維持。
# (2) cold-start ゲート (cold_pos): 先行受理ゼロの状態での
#     match/fbmatch 受理は、li 未測定かつ主コート率 < 0.5、
#     li 未測定かつ後方ラリー継続 (次の 120 秒空白までの本数)
#     < 20、または li がメンバーレベルで交代なしと実測して
#     いる (cold li-negative) 場合に取り消す。リードインで
#     joint を塞いだ際の受け皿 match (1022/2724/2580) と
#     ウォームアップ match (3943/4045) を抑止。
# (3) swapA gap 上限 360 秒: ウォームアップ終了後の 415 秒
#     gap (court5 4183) を抑止。swapA 的中の gap は最大 318。
# (4) match li-negative ガード (match_neg_thr=0.1): mg の li が
#     turnover <= 0.1 かつ sig == 0.0 の match を取り消す
#     (court5 10670 試合中休止)。cascade で GT10945 も回収。
# (5) swapA sb2 抑止: qual <= 0.6 の弱い swapA は、後方 180 秒
#     以内に別のブレークを指す li_qual クラスタがあれば譲る
#     (court5 4978 → 5100 liswapA で GT5085 回収)。
# 開発11動画 (GT59、全て開発データ) で P 0.82 / R 0.85
# (TP50/FP11)。対照 P27F は同一11動画で TP49/FP17
# (P 0.74 / R 0.83)。パラメータはプラトー中央 (gap 340-380、
# neg 0.1-0.2、post 15-25、sb2 win 120-240 で不変)。
P28F = dict(P27F,
            j_ctx_mode='pos', j_ctx_on_min=0.5, j_ctx_kz=1.5,
            cold_pos=True, cold_post_min=20, cold_swap_neg=False,
            swapA_gap_hi=360.0, match_neg_thr=0.1,
            swapA_sb2=True, swapA_sb2_q=0.6, swapA_sb2_win=180.0)


def combined(results):
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    ngt = sum(len(r['gt']) for r in results)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return tp, fp, prec, tp / ngt


# v29 凍結構成 P29F (2026-11-25、grid_v29 / grid_v29b で決定)。
# 土台は P28F。追加は distrust 連動の裏付け要求 2 点のみ:
# (1) dwA_gap=45: distrust d の動画では swapA に gap_len >= 45*d
#     を追加要求 (court5d2 の短 gap swapA FP 3 件を抑止)。
# (2) dwJ_turn=0.2: joint 経路の turn 下限を +0.2*d 引き上げ。
# rel は q25 統計 (lo 0.13 / hi 0.35) で、court5d2 が d=1.0、
# pool2 が d=0.5、他の 10 動画は d=0.0 (無影響)。
# 開発 12 動画 (GT72、全て開発データ) で P 0.74 / R 0.72
# (TP52/FP18)。対照 P28F は同一 12 動画で TP52/FP21
# (P 0.71 / R 0.72)。変化は court5d2 の FP 10→7 のみで、
# 全動画で的中の退化ゼロ。
# 棄却: dwB_turn / dwM_turn (全グリッドで無効)、構造経路
# struct (grid 216 構成全てで正味悪化。最良でも court5d2
# TP2→4 と引き換えに FP +10 以上。TP/FP の構造プロファイル
# が court5d2 ではほぼ完全に重なるため)。
P29F = dict(P28F, dwA_gap=45.0, dwJ_turn=0.2)


# v30 凍結構成 P30F (2026-11-25、grid_v30 stage1-4 で決定)。
# 土台は P29F。追加は 3 機構:
# (1) sb 頑健照合: 病理的 gap (orig gap_len >= 600) では sb /
#     sb2 の照合に頑健 gap_end を使う。ptcourt4 の別境界が
#     orig gap_end 3073 に潰れて相互抑止していた問題を解消
#     (pmin 300 では irish GT815 を守る load-bearing な sb を
#     壊したため 600。プラトーは 500-600)。
# (2) 単独受理 (solo): 型判定が contra (矛盾率 >= 0.12、
#     under60 ゲートは不採用) の動画でのみ有効。soloL は
#     li strict qual + li turn >= 0.5、本数は union 本数
#     >= 16 のみで判定 (v16 検出が崩れた区間の cnt 枯渇対策)。
#     soloT は全体 turn >= 0.6 + li turn >= 0.5 の弱い裏付け。
# (3) 位置補正: contra 型動画で gap_len >= 300 の受理は、
#     pred を union ラリーの連なり (間隔 <= 45 秒) の最終
#     ラリー終了まで最大 +40 秒前進させる。
# 開発 13 動画 (GT76、全て開発データ) で P 0.76 / R 0.76
# (TP58/FP18)。対照 P29F は同一 13 動画で TP53/FP18
# (P 0.75 / R 0.70)。変化は ptcourt4 TP1→4 (全境界回収)、
# court5d2 TP2→4 のみで、全動画で的中の退化ゼロ・FP 増ゼロ。
P30F = dict(P29F,
            sb_gap_src='robust', sb_patho_min=600.0,
            solo_on=True, contra_thr=0.12, under_thr=0.99,
            soloL_cnt_mode='u', soloL_cnt_u_min=16,
            soloL_turn_min=0.5,
            soloT_turn_min=0.6, soloT_cnt_u_min=14,
            soloT_li_turn_min=0.5,
            pos_corr=True, pos_corr_gap_min=300.0,
            pos_corr_win=45.0, pos_corr_max_shift=40.0,
            pos_corr_types=('contra',))


# v32 凍結構成 P32F (2026-11-26、grid_v32_fb / grid_v32_imp で決定)。
# fb32 は全閾値・全併用で開発14動画が悪化したため不採用とし、
# P32F は P30F とビット同一 (fb32_on=False、検証済み)。
# 候補輸入規則の変更 (dist30 / usable30) も候補 dir 側の実験で
# 全て悪化したため不採用 (runs/v32/<rule>/ に候補と結果を保存)。
# 詳細は EVALUATION.md の v32 節。
P32F = dict(P30F,
            fb32_on=False, fb32_h_thr=0.15, fb32_gap=True)


# v33 凍結構成 P33F (grid_v33 で決定する。決定までは P30F ビット同一)。
P33F = dict(P32F,
            dens33_on=False, dens33_gate='all', dens33_h_thr=0.15,
            dens33_W=60, dens33_theta=0.3,
            geo33_on=False, geo33_gate='all', geo33_h_thr=0.15,
            geo33_K=3, geo33_gap=True)


# v34 凍結構成 P34F (grid_v34 で決定する。決定までは P30F ビット同一)。
P34F = dict(P33F,
            mot34_on=False, mot34_gate='all', mot34_h_thr=0.15,
            mot34_rule='A', mot34_mode='max', mot34_gap=True)


def run34(tag, p=None, videos=VIDEOS, verbose=True, save=True,
          cands_dir=None, out_dir=None):
    p = dict(P34F, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        od = out_dir or (ROOT / 'runs' / 'v34')
        od.mkdir(parents=True, exist_ok=True)
        for r in res:
            (od / f"{r['video']}_v34_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined({len(videos)}動画): P {prec:.2f} / "
          f"R {rec:.2f} (TP{tp}/FP{fp}, "
          f"GT{sum(len(r['gt']) for r in res)})")
    return res, (tp, fp, prec, rec)


def run32(tag, p=None, videos=VIDEOS, verbose=True, save=True,
          cands_dir=None, out_dir=None):
    p = dict(P32F, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        od = out_dir or OUT
        od.mkdir(parents=True, exist_ok=True)
        for r in res:
            (od / f"{r['video']}_v32_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined({len(videos)}動画): P {prec:.2f} / "
          f"R {rec:.2f} (TP{tp}/FP{fp}, "
          f"GT{sum(len(r['gt']) for r in res)})")
    return res, (tp, fp, prec, rec)


def run(tag, p=None, videos=VIDEOS, verbose=True, save=True,
        cands_dir=None):
    p = dict(P30F, **(p or {}))
    res = [select(n, p, verbose=verbose, cands_dir=cands_dir)
           for n in videos]
    if save:
        for r in res:
            (OUT / f"{r['video']}_v30_{tag}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1))
    tp, fp, prec, rec = combined(res)
    print(f"[{tag}] combined({len(videos)}動画): P {prec:.2f} / "
          f"R {rec:.2f} (TP{tp}/FP{fp}, "
          f"GT{sum(len(r['gt']) for r in res)})")
    return res, (tp, fp, prec, rec)


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = v
    tag = kw.pop('tag', 'base')
    over = {}
    for k, v in kw.items():
        if v in ('True', 'False'):
            over[k] = v == 'True'
        elif v == 'None':
            over[k] = None
        else:
            try:
                over[k] = float(v)
            except ValueError:
                over[k] = v
    run(tag, p=over)
