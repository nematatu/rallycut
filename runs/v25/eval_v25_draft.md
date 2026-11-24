## v25: ゲート段階化 (mid 帯 li) + 窓端 tail 経路 — 開発8動画 P 0.87 / R 0.89、held-out #9 は別途

v24 の held-out 敗因2件への対策。(1) 二値ゲートが硬い: court4 は H=0.053 で li 全滅したが
GT593 の swap 証拠は強かった。(2) 窓端境界 GT3381: post アンカーが全経路で空。
court4 は v24 節で開発データ化済みのため、v25 は **8動画すべて開発データ** (GT 計38件)
での設計・較正であり、汎化の主張は held-out #9 (本節末尾) でのみ行う。

### 診断 (8動画の候補データで実測)

- **court4 GT593**: クラスタ pred=560 (members 560/566.7/593/599.7) に GT593 が含まれ、
  li_qual メンバーは 593 本人 (li_swap 0.6・li_turn 0.444・sig 1.0・play 0.5・nplay 2 =
  厳格 qual 通過)。だがクラスタ pred は Δ-33 で許容 (±30) 外 — li を有効化するだけでは
  TP にならず、受理 pred を証拠メンバーに寄せる必要がある。
- **court4 GT3381**: 候補 3362.3/3368.3/3381.7 が巨大クラスタ (pred 3240) に連鎖して埋没。
  メンバー単位では gap が窓端 (3499.7) に届き post 空・turn 1.0・fb_n_post 0。
  従来の endwin は gap_len>=200 必須で、実測 118-137 では不発だったのが直接の敗因。
- **窓端メンバーの対照集団** (全8動画): 窓端・post 空メンバーは全て turn 1.0 / nm 0 に
  退化し turnover では分離不能。分離軸は gap_len (pool2 の FP 候補は最大 53.5、court4 GT は
  137.3)、fb_n_post (irish の FP 候補群は 135-170、court4 GT は 0)、pre 本数 (irish の
  FP 候補は pre 1、court4 GT は 3-4)、seg (hillerod の FP 候補は seg<min_seg で遮断) の組合せ。
- **court3 GT1468** (v24 で唯一の court3 FN): 厳格 li_qual は立たない (証拠メンバー
  1451.7 は li_swap 0.5・li_turn 0.714・sig 1.0 だが li_swap_play=None)。play 裏付けを
  必須としない非厳格 qual なら立つ。
- **mid 帯 FP の実測** (court3): FP2178 の ns qual メンバーは swap 0.75・turn 0.5・
  play 1.0・nplay 1 (厳格版は nplay<2 で不成立)。FP4361 は liswapB 由来。
  → mid 帯は「二段構え」: 厳格 qual は turn 下限 0.35、play 裏付けの無い ns qual は
  turn 下限 0.6 を要求。GT593 (厳格・turn 0.444) と GT1468 (ns・turn 0.714) が通り、
  FP 2件 (ns・turn 0.5) が落ちる。
- **pred メンバー寄せの副作用**: full 帯 (court2sf) にも適用すると GT5944 が崩れた
  (受理 pred が 5343→5351.7 にずれて cnt_u が 20→19 に落ち limatch 不発、代わりに
  FP@5984.7)。→ メンバー寄せは mid 帯でのみ有効に限定 (full 帯は v24 の較正が
  クラスタ pred 前提)。

### 実装 (pipeline_v25.py、土台は P24F)

1. **ゲート段階化 li_level** (0=off / 1=mid / 2=full、binary モードも残し対照可能)。
   H の実測 (8動画): court2sf 0.019 (full)、court3 0.047・court4 0.053 (mid)、
   hillerod 0.058・gltc 0.062・court1 0.094・irish 0.106・pool2 0.152 (off)。
   mid 帯は liswapA のみ (li_mid_routes='A')、二段 qual、limatch/liswapB は無効。
2. **メンバー寄せ** (mid 帯のみ): 受理 pred を証拠メンバー (liswapA は qual メンバー)
   の pred に寄せる (li_pred_full=False)。
3. **窓端 tail 経路 'tailmatch'**: _eval23 の後・li の前に評価。メンバー単位で
   「gap が窓端 (dur-15) まで届く + post 空 + gap_len>=90 + turnover>=0.85 + pre>=2 +
   fb_n_post<=20 + メンバー seg>=min_seg」を満たす最初のメンバーを pred とし、
   クラスタ側は cnt>=cnt_match・rest<=rest_match・veto・kind_guard_match を要求。

### 対照実験

全スイッチ OFF (binary ゲート、tail OFF、pred cluster) で P24F を8動画完全再現:
TP31/FP6 (pool2 2/0、hillerod 4/0、gltc 3/1、irish 6/0、court1 5/1、court3 5/1、
court2sf 4/3、court4 2/0)。v25 の土台が v24 と同一であることを確認した上での比較。

### グリッド (runs/v25/grid_v25_r{1,2,3}.json)

- r1 (旧設計・mid で全 li 経路 + ns qual 単独): 悪化 (最良でも TP30/FP9)。mid の
  limatch/liswapB が FP 量産 + cascade 汚染 (court3 が 4/2 に退化) と特定。
- r2 (二段 qual + 経路限定): routes='A' が全構成で最良。mts 0.3-0.4 / ns 0.55-0.65 /
  hi 0.055-0.06 はプラトー (結果不変)。member pred で court4 3/0・court3 6/0
  (GT1468 が pred1452 で回収、旧 FP の jointA@1503 も cascade で消滅)。
- r3 (tail 追加): **TP34/FP5**。GT3381 が tailmatch で pred 3362 (Δ-19) 回収、court4 は
  4/0。tail の分離軸は pre_min=2 が必須 (pre_min=1 では irish に FP 1件)。
  gap_min 90/120、fbpost 0/20、n_after 有無は結果不変のプラトー。

### 凍結構成 P25F

`li_gate_mode='tiered', li_health_lo=0.035, li_health_hi=0.055,
li_mid_turn_swap_min=0.35, li_mid_turn_swap_min_ns=0.6, li_mid_routes='A',
li_pred_mode='member', li_pred_full=False, tail_on=True, tail_gap_min=90.0,
tail_turn_min=0.85, tail_pre_min=2, tail_fbpost_max=20, tail_n_after_max=None,
tail_margin=15.0` (土台は P24F、pipeline_v25.py に定義)。

### 開発8動画の結果 (GT 38件、±30秒)

**P 0.87 / R 0.89 (TP34/FP5)**。対照 P24F (同一8動画 TP31/FP6、P 0.84 / R 0.82)。

| 動画 | GT | P24F TP/FP | P25F TP/FP | 変化 |
|---|---|---|---|---|
| pool2 | 3 | 2/0 | 2/0 | なし (FN GT2871 は候補局所化失敗、従来通り) |
| hillerod | 4 | 4/0 | 4/0 | なし |
| gltc | 4 | 3/1 | 3/1 | なし (FP2516 は v16 由来の既知 FP) |
| irish | 6 | 6/0 | 6/0 | なし |
| court1 | 7 | 5/1 | 5/1 | なし (FN GT1418/GT4894 は v22 以来の候補局所化失敗で v25 の対象外、未解消のまま。FP1574 は既知) |
| court3 | 6 | 5/1 | **6/0** | GT1468 回収 (pred 1452、Δ-16、liswapA ns qual)、FP jointA@1503 が cascade で消滅 |
| court2sf | 4 | 4/3 | 4/3 | なし (FP 805/4690/5343 は v24 既知) |
| court4 | 4 | 2/0 | **4/0** | GT593 回収 (pred 593、Δ0、liswapA mid + メンバー寄せ)、GT3381 回収 (pred 3362、Δ-19、tailmatch) |

**v24 の的中31件は全て維持 (退化ゼロ)**、新規回収3件、FP は 6→5。
残りの FN 4件 (pool2 GT2871、court1 GT1418/GT4894、+ court3 は解消) はいずれも
候補局所化段階の失敗で、v25 の変更範囲 (ゲート/tail) の外にある。

### 証拠 (proof_v25/)

- clips_court4/around_0593_liswapA.mp4 (503-683s): GT593 の境界前後。pred 593 で
  第1ゲーム終了 → 休憩 → 第2ゲーム開始が通して見える。
- clips_court4/around_3362_tailmatch.mp4 (3272-3452s): GT3381 の境界前後 (tailmatch
  pred 3362)。第2試合最終ゲーム終了後、窓端まで次試合のラリーが立たない様子。
- clips_court3/around_1452_liswapA.mp4 (1362-1542s): GT1468 の境界前後。

### held-out #9: court4d2 (VICTOR U19 Irish Open Court 4 Day 2、窓 0-5400s)

新規動画 (Day 1 の Court 1-5・準決勝 Court 2 とは別日・別カメラ・別選手)。
t=0 でスコア表示 0-0・ウォームアップ中から始まり、窓内に2試合が完結
(XD-U19 R2: 16-21/22-20/21-13、MS-U19 R3: 21-16/19-21/14-21、境界6件)。
GT は検出前にスコア表示の30秒間隔転記 + 3秒間隔の密フレームで作成
(gt/ground_truth_v25.json、各境界 ±2秒)。登録は従来規律通り CFG 幾何
(min_h=25、y2 35-360、実測 h p1 35 / y2 p1 48 から) と BANDS のみ。
P25F は一切変更せず適用。Court 5 Day 1 は冒頭約4100秒が完全な空コート
だったため不採用とし、本動画を採用した (経緯は GT ファイルに記録)。

**結果: P 1.00 / R 0.33 (TP2/FP0、GT 6件) — recall は悪い。誤検出ゼロは維持
したが、見逃し4件で v24 の court4 (R 0.50) を下回った。**

| GT | 結果 | 詳細 |
|---|---|---|
| 881 (M1 G1 終了) | FN | 候補 Q@884 (gap 185、swapC 0.62、fb_sig 1.0) と J@847/859 (li_swap 1.0・li_turn 0.67・li_play 1.0) があったが、li_level=0 で li 経路が無効、全体経路はクラスタ条件で不発 |
| 1658 (M1 G2 終了) | FN | li_swap 1.0・li_turn 0.72-0.75・li_play 1.0 の候補が3件あったが li 無効。全体経路は swapC 0.42-0.5 止まり |
| 2300 (M1 終了・試合交代) | FN | 試合交代型。頑健 gap が 247→23秒に縮小 (次試合のウォームアップがラリーとして検出された)、全体 turnover 0.21 (XD 4選手 + 審判で全体同一性が汚染)。最長の清浄 gap 候補は Δ+37 で許容外 |
| 3326 (M2 G1 終了) | TP | swapA、pred 3328.3 (Δ+2) |
| 4343 (M2 G2 終了) | FN | li_swap 0.67-0.75・li_turn 0.5-0.7・li_play 1.0・sig 1.0 の候補があったが li 無効。全体経路は sig 0.0 等で不発 |
| 5246 (M2 終了) | TP | match、pred 5264 (Δ+18) |

**敗因**: H=0.138 (pool2 の 0.152 と同水準) で li_level=0 となり、li 証拠が
最も強かった3境界 (881/1658/4343) を丸ごと失った。この動画はホール全体を
映す広角カメラで両隣のコートも映り、全体同一性が劣化していた (区間別の
選択選手数は [6,6,6,6,1,6,5,6] と一部区間で崩壊)。ただし反実仮想の診断
(held-out の判定は変更しない) では、単純なゲート緩和では解決しない:
- mid を強制 (hi=0.20): TP4/FP1 (P 0.80 / R 0.67)。GT881・GT4343 は回収
  できたが、GT1658 の手前 1581 に liswapA の FP が立ち (ゲーム途中の
  インターバル + サイド交代が局所的には game break と同型)、その cascade
  で GT1658 は依然 FN。GT2300 も FN のまま。
- full を強制: TP1/FP6 (P 0.14 / R 0.17) と崩壊。limatch が FP を4件量産し、
  的中していた GT3326/4343/5246 まで cascade で失った。v24 が高 H 動画で
  li を切った判断自体は、この動画でも full については正しかった。

**判断**: v25 の段階化は開発8動画では有効 (P 0.87 / R 0.89、退化ゼロ) だが、
held-out では H の絶対水準が動画のカメラ条件 (広角・複数コート映り込み)
に強く依存し、mid 帯の上限 0.055 では拾えない動画が実在した。かといって
帯を広げれば mid 強制の FP@1581 型 (ゲーム内インターバルの局所同型) が
入り、full は論外。次の打ち手はゲート閾値の再較正ではなく、(a) H を
「全体」ではなく候補近傍の局所健全度で測る、(b) 試合交代型 (GT2300) 向けに
ウォームアップ・ラリーを通常ラリーと区別する、の2点が候補。
court4d2 は本節をもって開発データ化する。

### 証拠 (held-out 分)

- proof_v25/clips_court4d2/around_3328_swapA_hit.mp4 / around_5264_match_hit.mp4:
  的中した2境界の前後180秒。
- proof_v25/clips_court4d2/around_0881_missed.mp4 / around_1658_missed.mp4 /
  around_2300_missed.mp4 / around_4343_missed.mp4: 見逃した4境界の前後180秒
  (いずれも実際にゲームが終わり休憩に入る様子が通して見える)。
