# Changelog

All notable changes to TabulaShogi are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.y.z` rules).

## [Unreleased]

## [0.6.0] - 2026-12-22

> **Note**: 本リリースは `v0.5.0` の学習済み HalfKP 評価モデル（`TABU_HK2`・Gen 147・`tabula-shogi-halfkp-hk2-g147-c4d8e3aa`）をそのまま流用する **エンジン単独の Minor リリース** です（モデルの再学習・再配布なし）。スレッド局所 Finny Tables、専用王手／王手回避生成器、2 層終盤詰み探索（ルート `df-pn` フラット置換表＋動的予算＋正確な詰み手数／PV、静止探索入口 `mate_1ply`）、および対局内ヘルパー永続化・多様化 Lazy SMP により、同一モデル条件の対 `v0.5.0` Holdout 多層認定で **`1T` `+31.2〜+51.7 Elo` / `4T` 並列 STC `+74.7 Elo`**（全 5 ゲート合格・2,450 局・異常終局 0 件）を達成しました。
>
> **導入手順（3 ステップ）**:
> 1. 本リリースの OS 別エンジンアーカイブをダウンロードして展開します（`tabula-shogi.exe` または `tabula-shogi`）。
> 2. `v0.5.0` リリースで配布済みのモデル ZIP（`tabula-shogi-halfkp-hk2-g147-c4d8e3aa.zip`）をエンジン本体と同じフォルダへ展開します（既存の `models/best_halfkp.bin` がある場合はそのまま引き継げます）。
> 3. ShogiHome 等の USI GUI へ登録し、起動時 USI 応答に `info string Loaded HalfKP: ... (c4d8e3aa)` が表示されることを確認します（モデル未配置時は従来通り `HCE` で起動します）。

### Added

- **対局内ヘルパー永続化 Lazy SMP・多様化探索・`hashfull` テレメトリ**:
  - `Threads > 1` 時に `Threads - 1` 個のヘルパー `SearchEngine` を連続 `go` 間で永続化し、History（探索間減衰付き）・Countermove・Finny Table を保持（`usinewgame` / `USI_Hash` / `Eval_Type` / `Threads` 変更時は同期リセット）。
  - ヘルパーへ Aspiration Window およびスレッド別の深さスキップ多様化を導入し、`go nodes` は決定論維持のため単一スレッド実行を保証。
  - 世代認識・`O(1)` 固定窓サンプリングによる USI `info ... hashfull <0..=1000>` 出力を追加。
- **2 層終盤詰み探索（ルート `df-pn` 刷新＋静止探索入口 `mate_1ply`）**:
  - ルート専用 `df-pn` の置換表を再利用可能な固定容量フラットテーブルへ置き換え、持ち時間・王手近傍条件に応じた動的予算拡張、サイクル保護付き PV 再構成による正確な `info score mate <plies> pv ...` 出力、および打ち歩詰め・千日手・GHI 整合性保護を実装。
  - 静止探索入口（`qply == 0`・非王手・`stand_pat` 前）にガード付き 1 手詰め検出（`mate_1ply`）を追加し、正確な詰み手数距離スコアを返却。
- **スレッド局所 Finny Tables と専用王手・王手回避生成器**:
  - 2 視点 × 81 玉位置の HalfKP アキュムレータ・盤面／持ち駒キャッシュ（Finny Tables）とバッチ差分 SIMD カーネルを導入（`TABU_HK2` ビット完全一致・0 ノード差分を維持）。
  - 呼び出し側バッファを再利用するゼロアロケーション専用王手回避生成器（`generate_evasions_into`）および専用王手生成器（`generate_checks_into`）を実装し、完全合法手集合との同値検証を完備。
- **`usi-match` の `--openings-file` 対応と Pentanomial SPRT**:
  - 外部 SFEN 局面集を Fail-Closed 検証・決定論インデックスで読み込む `--openings-file <PATH>`（`--opening` と排他）を追加。
  - 先後交代ペア単位の Pentanomial SPRT（`LL` / `LD` / `WL+DD` / `WD` / `WW`）LLR 計算および後方互換なサマリ JSON 出力を追加。

### Changed

- **Holdout 多層 5 ゲート認定結果（対 `v0.5.0`・同一 HalfKP Champion `tabula-shogi-halfkp-hk2-g147-c4d8e3aa`・`OwnBook=false`・Holdout Opening Suite 2,000 局面・Pentanomial SPRT `[0, 15]`・`alpha=beta=0.05`・`min_games=100`・全 2,450 局・異常終局 0 件）**:
  - **Gate 1 — `1T` STC（`10s+0.1s`・Hash 16 MiB・`concurrency=8`）**: **`+51.7 Elo`**（`258-191-5`, `454` 局 / `227` ペア, 勝率 `57.38%`, `WW/WD/WL+DD/LD/LL = 63/2/130/3/29`, `LLR = +3.00`, H1 採択）
  - **Gate 2 — `1T` LTC（`60s+0.6s`・Hash 32 MiB・`concurrency=8`）**: **`+37.0 Elo`**（`421-339-12`, `772` 局 / `386` ペア, 勝率 `55.31%`, `WW/WD/WL+DD/LD/LL = 107/9/198/3/69`, `LLR = +2.98`, H1 採択）
  - **Gate 3 — `1T` 秒読み `3000ms`（Hash 32 MiB・`concurrency=8`）**: **`+31.2 Elo`**（`469-391-10`, `870` 局 / `435` ペア, 勝率 `54.48%`, `WW/WD/WL+DD/LD/LL = 119/5/226/5/80`, `LLR = +3.00`, H1 採択）
  - **Gate 4 — `4T` 並列 STC（`10s+0.1s`・Hash 64 MiB・`concurrency=2`）**: **`+74.7 Elo`**（`210-135-9`, `354` 局 / `177` ペア, 勝率 `60.59%`, `WW/WD/WL+DD/LD/LL = 65/3/77/6/26`, `LLR = +3.00`, H1 採択）
  - **Gate 5 — ベンチマーク・Peak RSS 監査（`g147-c4d8e3aa`）**:
    - Cold `bench --depth 8`（Hash 64 MiB）: **`1,142,024 NPS`**（`v0.5.0` `1,316,821` 比 `0.867x`）・`178,044 nodes`（`v0.5.0` `181,043` 比 Total `0.983x`, 4 局面幾何平均 `0.990x`, 最大局面 `1.000x`, `+20%` 超回帰 0 件）・`0.156s`・Peak RSS **`133.79 MiB`**（< 500 MiB）
    - Warm `bench --warm`（22 手連続・`depth 5`・Hash 16 MiB）: **`1,055,361 NPS`**（`v0.5.0` `945,120` 比 **`1.117x`**）・`309,181 nodes`（`v0.5.0` `299,618` 比 `1.032x`）・`0.293s`・Peak RSS **`69.70 MiB`**（< 500 MiB）
    - USI 実行時 Peak RSS（`Hash 64 MiB`）: `Threads=1` **`118.18 MiB`** / `Threads=4` **`119.29 MiB`**（いずれも < 500 MiB）

### Fixed

- `setoption name Eval_Type value HalfKP` 指定時に既存の HalfKP モデルを重複リロードしていた問題を修正。

## [0.5.0] - 2026-12-19

> **Note**: 本リリースでは、完全 Tabula Rasa（自己対局・自己探索のみ、外部モデル／棋譜／定跡ゼロ）で初代 `v0.4.0` Champion（`g62`・`2285d0da`）起点の 100% HalfKP 自律自己進化（10 回連続 HalfKP→HalfKP SPRT 昇格）を経て多層 5 ゲート認定を完了した **新世代 HalfKP 評価モデル（`TABU_HK2`・Gen 147・`tabula-shogi-halfkp-hk2-g147-c4d8e3aa`）** を OS 非依存の別アセットとして配布します。同一エンジン上での対 `g62`（`2285d0da`）多層 5 ゲート認定では全 5 ゲート通過・異常終局 0 件（**STC `+112.5 Elo` / 固定 `depth 4` `+203.3 Elo` / 固定 `depth 6` `+194.9 Elo` / LTC `+151.0 Elo` / 秒読み 3 秒 `+187.3 Elo`**）、および HCE 絶対アンカー参考値（**STC `+416.6 Elo` / 固定 `depth 4` `+190.8 Elo`**）を達成しました。
>
> **導入手順（3 ステップ）**:
> 1. 本リリースの OS 別エンジンアーカイブをダウンロードして展開します（`tabula-shogi.exe` または `tabula-shogi`）。
> 2. 本リリースのモデル ZIP（`tabula-shogi-halfkp-hk2-g147-c4d8e3aa.zip`）をエンジン本体と同じフォルダへ展開します（アーカイブ内部は `models/` 配下に統一されており、エンジン側の `LICENSE` / `README.md` と衝突しません）。
> 3. ShogiHome 等の USI GUI へ登録し、起動時 USI 応答に `info string Loaded HalfKP: ... (c4d8e3aa)` が表示されることを確認します（モデル未配置時は従来通り `HCE` で起動します）。

### Added

- **新世代 HalfKP 評価モデル（`tabula-shogi-halfkp-hk2-g147-c4d8e3aa`・`TABU_HK2`）の分離配布**:
  - 系統通算 25,040 局（`g62` 起点の 100% HalfKP 自己進化 17,600 局およびブートストラップ 600 局を含む）の自己対局・自己探索 `Deep Relabeling`（`depth 7`・`max_nodes = 80,000`）のみから生成し、累計 11 回（HalfKP→HalfKP 10 回）の SPRT 昇格を経て Gen 147 で認定。
  - **多層 5 ゲート認定（対アンカー `g62-2285d0da`・同一エンジン・`OwnBook=false`・`Threads=1`・SPRT `[0, 15]`・`alpha=beta=0.05`・全 764 局・異常終局 0 件）**:
    - **STC（`10s+0.1s`・Hash 16 MiB）**: **`+112.5 Elo`**（`150-78-2`, 勝率 `65.65%`, `LLR = +2.95`）
    - **固定深さ `depth 4`（Hash 32 MiB）**: **`+203.3 Elo`**（`87-27-0`, 勝率 `76.32%`, `LLR = +3.16`）
    - **固定深さ `depth 6`（Hash 32 MiB）**: **`+194.9 Elo`**（`86-28-0`, 勝率 `75.44%`, `LLR = +2.95`）
    - **LTC（`60s+0.6s`・Hash 32 MiB）**: **`+151.0 Elo`**（`124-52-0`, 勝率 `70.45%`, `LLR = +2.96`）
    - **秒読み `3000ms`（Hash 32 MiB）**: **`+187.3 Elo`**（`97-33-0`, 勝率 `74.62%`, `LLR = +3.01`）
  - **HCE 絶対アンカー参考値（`--no-sprt`・全 120 局・異常終局 0 件）**:
    - **STC（`10s+0.1s`・Hash 16 MiB）**: **`+416.6 Elo`**（`55-5-0`, 勝率 `91.67%`）
    - **固定深さ `depth 4`（Hash 32 MiB）**: **`+190.8 Elo`**（`45-15-0`, 勝率 `75.00%`）
  - **速度・ノード・メモリ**: Cold `bench --depth 8`（Hash 64 MiB）で **`1,294,946 NPS`**・`181,043 nodes`（`g62` 比 Total `0.397x`・4 局面幾何平均 `0.535x`・最大局面 `0.842x`・単一局面 `+20%` 超回帰 0 件）・Peak RSS **`117.44 MiB`**（< 500 MiB）。Warm `bench --warm`（22 手連続・`depth 5`・Hash 16 MiB）で `943,376 NPS`・`299,618 nodes`（`g62` 比 `1.055x`）・Peak RSS **`69.72 MiB`**（< 500 MiB）。
- **27 点入玉宣言勝ちのエンジン・探索・検証基盤統一対応**:
  - CSA 27 点法に基づく入玉宣言勝ち判定を盤面ルールへ追加し、USI ルート応答 `bestmove win`、`usi-match` 審判、`negamax` / `qsearch` での宣言勝ち評価（枝刈り保護付き）、および自己対局・深読み再評価・アリーナ対局の終了判定優先順位を統一。
- **自律学習パイプライン・アリーナ検定の拡張（HalfKP→HalfKP 自己進化向け）**:
  - `tabula-shogi loop` へ非破壊の読み込み時リプレイウィンドウ（`--replay-window <N>`）、Champion 単独初期プール生成モード（`--bootstrap-only`）、および `--selfplay-nodes` 指定時の `--relabel-depth` 明示必須ガード（Fail-Closed）を追加。
  - 昇格アリーナへ SPRT 延長勝率下限オプション（`--overtime-min-win-rate <FLOAT>`、既定 `0.52`）および非 TTY 出力時の 5 ペア毎改行・明示フラッシュを追加。

## [0.4.1] - 2026-12-16

> **Note**: 本リリースは `v0.4.0` の初代学習済み HalfKP 評価モデル（`TABU_HK2`・Gen 62・`tabula-shogi-halfkp-hk2-g62-2285d0da`）をそのまま流用する **エンジン単独の Patch リリース** です（モデルの再学習・再配布なし）。Pure Rust の第 1 層高速化と HalfKP 基準の探索整理により、同一モデル条件の対 `v0.4.0` 多層認定で **`+184〜+199 Elo`**（STC `+184.20 Elo` / LTC `+199.07 Elo` / 秒読み 3 秒 `+198.28 Elo`、異常終局 0 件）および Cold `bench --depth 8` 所要時間 **`2.08 倍`** 高速化を達成しました。
>
> **導入手順（3 ステップ）**:
> 1. 本リリースの OS 別エンジンアーカイブをダウンロードして展開します（`tabula-shogi.exe` または `tabula-shogi`）。
> 2. `v0.4.0` リリースで配布済みのモデル ZIP（`tabula-shogi-halfkp-hk2-g62-2285d0da.zip`）をエンジン本体と同じフォルダへ展開します（既存の `models/best_halfkp.bin` がある場合はそのまま引き継げます）。
> 3. ShogiHome 等の USI GUI へ登録し、起動時 USI 応答に `info string Loaded HalfKP: ... (2285d0da)` が表示されることを確認します（モデル未配置時は従来通り `HCE` で起動します）。

### Added

- **Pure Rust 第 1 層高速化（Lazy Accumulator Update・AVX2 SIMD・5 段階 Staged Move Generation）**:
  - HalfKP 差分アキュムレータの遅延更新（Lazy Accumulator Update）、Null Move 時のゼロコピー共有、および単一パス融合差分更新を導入（スカラー参照とのビット完全一致を維持）。
  - 外部クレートなしの Pure Rust `std::arch` AVX2 SIMD 推論カーネル（実行時 CPU 機能判定・非 AVX2 / 非 x86_64 環境向けポータブルスカラーフォールバック・32 バイト境界アライメント・`i64` 拡幅によるオーバーフロー耐性）を単一モジュールへ隔離実装し、境界値（`±32767`・負数丸めタイ）を含む `TABU_HK2` ビット完全一致を保証。
  - `negamax` へ 5 段階の段階的指し手生成（`MovePicker`：TT 手 → 戦術手／SEE 選別 → Killer／Countermove → 静手 → 劣勢捕獲手）と厳密な擬似合法手検証器（`is_pseudo_legal`）を導入。
- **自己対局の固定ノード数モード（後方互換 CLI 拡張）**:
  - `selfplay --nodes <N>` および `loop --selfplay-nodes <N>` を追加（既定オフで既存固定深さ挙動・学習データ形式・14 列サマリ CSV との完全後方互換を維持、序盤温度サンプリング手数は浅い固定深さを保持し、`0` 指定は Fail-Closed 拒否）。

### Changed

- **HalfKP 基準での普遍 αβ 探索整理（`v0.4.0` HalfKP Champion 基準・単一 SPRT H1 通過のみ採択）**:
  - 構造化 Null Move Pruning（普遍構造ガード・深さのみ依存 `R = 3 + depth / 6`）および置換表静的評価精緻化（TT Evaluation Refinement）を導入。
  - Aspiration Window を段階幾何倍拡（`120 → 240 → ±INF`）へ刷新。
- **多層 SPRT 認定・ベンチマーク監査結果（対 `v0.4.0`・同一 HalfKP Champion `tabula-shogi-halfkp-hk2-g62-2285d0da`・`OwnBook=false`・`Threads=1`・SPRT `[0, 15]`・`alpha=beta=0.05`・全 378 局・異常終局 0 件）**:
  - **STC（`10s+0.1s`・Hash 16 MiB）**: **`+184.20 Elo`**（`102-35-1`, 勝率 `74.28%`, `LLR = +3.003`）
  - **LTC（`60s+0.6s`・Hash 32 MiB）**: **`+199.07 Elo`**（`86-27-1`, 勝率 `75.88%`, `LLR = +3.094`）
  - **秒読み `3000ms`（Hash 32 MiB）**: **`+198.28 Elo`**（`95-30-1`, 勝率 `75.79%`, `LLR = +3.025`）
  - **速度・ノード・メモリ（5 回中央値）**: Cold `bench --depth 8`（Hash 64 MiB）で **`1,238,245 NPS`**（`v0.4.0` 同環境 `807,560 NPS` 比 **`1.53×`**／`v0.4.0` 公開値 `812,884 NPS` 比 **`1.52×`**）・ノード `-26.30%`（`618,383 → 455,745`, 4 局面幾何平均 `-20.97%`, 単一局面 `+20%` 超回帰 0 件）・所要時間 **`2.08×` 高速化**（`0.766s → 0.368s`）・Peak RSS **`117.59 MiB`**（< 500 MiB）。Warm `bench --warm`（22 手連続・`depth 5`・Hash 16 MiB）で **`929,780 NPS`**（`v0.4.0` 比 **`1.39×`**）・ノード `-18.43%`（`348,115 → 283,962`, 幾何平均 `-20.51%`）・所要時間 **`1.71×` 高速化**（`0.521s → 0.305s`）・Peak RSS **`69.73 MiB`**（< 500 MiB）。

### Fixed

- 静手オーダリングに残存していた HCE 時代の敵陣駒打ち固定加点（`ENEMY_ZONE_DROP_BONUS`）および探索内で到達不能だった非捕獲成り SEE 分岐を撤廃（非劣化 SPRT 合格および 0 ノード差分検証済み）。

## [0.4.0] - 2026-12-07

> **Note**: 本リリースより、完全 Tabula Rasa（自己対局・自己探索のみ、外部モデル／棋譜／定跡ゼロ）で育成・多層 5 ゲート認定を完了した **初代学習済み HalfKP 評価モデル（`TABU_HK2`・Gen 62・`tabula-shogi-halfkp-hk2-g62-2285d0da`）** を OS 非依存の別アセットとして初回配布します。エンジン本体と同じフォルダへモデル ZIP を展開すると `models/best_halfkp.bin` が自動認識され、起動時 USI 応答に `info string Loaded HalfKP: ... (2285d0da)` が表示されます（モデル未配置時は従来通り `HCE` で起動します）。

### Added

- **初代学習済み HalfKP 評価モデル（`tabula-shogi-halfkp-hk2-g62-2285d0da`・`TABU_HK2`）の初回分離配布**:
  - 累計 7,440 局の自己対局および自己探索 `Deep Relabeling` のみから生成し、対 `v0.3.0` HCE の多層 5 ゲート認定（SPRT `[0, 15]`、`alpha=beta=0.05`、`OwnBook=false`、`Threads=1`、全 1,696 局・異常終局 0 件）を全通過：
    - **STC（`10s+0.1s`）**: **`+356.2 Elo`**（`101-13-0`, 勝率 `88.60%`）
    - **固定深さ `depth 4`**: **`+30.1 Elo`**（`549-461-8`, 勝率 `54.32%`）
    - **固定深さ `depth 6`**: **`+82.2 Elo`**（`206-128-2`, 勝率 `61.61%`）
    - **LTC（`60s+0.6s`）**: **`+416.6 Elo`**（`104-9-1`, 勝率 `91.67%`）
    - **秒読み `3000ms`**: **`+380.0 Elo`**（`102-11-1`, 勝率 `89.91%`）
  - **速度・メモリ**: Cold `bench --depth 8` で `812,884 NPS`・Peak RSS `117.26 MiB`（< 500 MiB）、Warm `bench --warm`（22 手連続）で HCE 比ノード `-17.7%`・**3.86 倍高速化**（`2.251s → 0.583s`, Peak RSS `69.51 MiB`）。
  - OS 非依存の別アセット（`tabula-shogi-halfkp-hk2-g62-2285d0da.zip`・`MODEL_CARD.md`・`MODEL_SHA256SUMS.txt`）として配布し、ZIP 内部を `models/` 配下へ統一してエンジン側 `LICENSE` / `README.md` とのファイル衝突を解消。
- **USI モデル自動探索・整合性ログ・Fail-Closed ロードの強化**:
  - 2 段階パス解決（CWD 相対 `models/best_halfkp.bin` → 実行ファイルと同ディレクトリの `models/best_halfkp.bin`）を導入し、ShogiHome 等の GUI から別作業ディレクトリで起動した場合も確実にモデルを自動認識。
  - 外部クレートなしの Pure Rust 64 KiB ストリーミング SHA-256 算出を追加し、自動ロード成功時は `usi` 応答内（`usiok` 直前）、`setoption` 切替時は切替直後に `info string Loaded HalfKP: <path> (<HASH8>)` を出力。
  - 破損・切詰め・サイズ不一致・旧 `TABU_HKP` モデル検知時の Fail-Closed 動作を厳格化（起動時自動探索では `stderr` へ明示エラーを出力して未学習重みへフォールバックせず `HCE` 継続、明示指定時は USI で現モード維持・CLI `--eval` で非 0 終了）。
- **自律学習パイプライン（`loop` / `relabel_deep` / HalfKP トレーナー）の強化**:
  - `tabula-shogi loop` に 10 個の任意 CLI オプション（`--relabel-count`, `--relabel-depth`, `--relabel-max-nodes`, `--max-dataset-samples`, `--teacher-weight`, `--arena-depth`, `--sprt-elo0`, `--sprt-elo1`, `--max-eval-pairs`, `--arena-tt-mb`）および厳格な Fail-Closed 引数検証を追加。
  - `Deep Relabeling` に動的ワーク配分、ノード上限中断時の完了反復救済採用、静止・非王手・極端評価値（`|eval| > 3000 cp`）除外フィルタ、および当該世代全体の均等リザーバサンプリングを導入。
  - HalfKP 学習器へ学習時 Virtual Factorizer、スパース AdamW 出現回数正規化・特徴重み／バイアス `weight_decay = 0.0`、ステップ後重みクランプ、`ClippedReLU` 休眠／飽和テレメトリ、チェックポイント先行保存後のモメンタム解放（500 MiB RSS 規律）、底 10 シグモイド温度スケール校正（`DEFAULT_SIGMOID_K = 1600.0`）、および Candidate 探査対局のラベル汚染隔離を実装。

### Fixed

- 静止探索（`qsearch`）を捕獲手専用へ整理し、4 回千日手判定と深さ上限（`MAX_QSEARCH_PLY = 20`）を追加して非捕獲成り連鎖による極端なノード爆発を解消。
- 固定深さ自己対局およびアリーナ対局の呼び出し側へ `200k` ノード安全上限を追加し、単局探索ハングを防止。

## [0.3.0] - 2026-12-05

> **Note**: 本リリースは Stage B（普遍 αβ 探索骨格刷新）を反映したエンジン単独の Minor リリースであり、既定の評価関数は **HCE（手動評価関数）** で動作します。HalfKP（`TABU_HK2`）評価エンジンおよび自律学習パイプラインは完全内蔵されており、`models/best_halfkp.bin` を配置すると自動で読み込まれます。初代学習済み HalfKP 重みファイルは Stage C の SPRT 昇格完了後、**`v0.4.0`** にて OS 非依存の別アセットとして配布予定です。

### Added

- **普遍 αβ 探索骨格の刷新（Stage B・ADR-0010 準拠、5/7 施策を個別 SPRT 採択）**:
  - 16B/entry 維持の 4-way バケット置換表世代管理・静的評価キャッシュ・PV 認識（`#15`）
  - 先後分離・駒打ち対応 History / Killer / Countermove・Gravity/Malus 飽和更新・探索間減衰および USI 連続 `go` 引き継ぎ（`#16`）
  - コンパイル時対数 LMR テーブル＋普遍 4 調整項（PV・王手・Killer/Countermove・線形 History、`#17`）
  - 前方枝刈り（RFP / Futility / SEE）の PV・非詰み・王手手保護ガード整理＋cp 定数ゼロの単純 LMP（`#18`）
  - 無条件 Recapture Extension の全面撤廃と Check Extension 安全上限（`depth < 20 && ply < 32`）の明文化（`#21`）
  - **多層累積検証（`#22`・HCE・Clean Baseline 対比・異常終局 0 件）**: STC（`10s+0.1s`）**`+248.55 Elo`**・LTC（`60s+0.6s`, ADR-0009）**`+290.80 Elo`**・秒読み `3000ms` **`+322.47 Elo`**（全ゲート H1 通過・正のスケーリング確認）。`bench --depth 8` は HCE でノード `-95.31%`・所要時間 **17.9 倍高速化**（`48.476s → 2.706s`）、HalfKP（`built-in`）でノード `-90.15%`・**5.3 倍高速化**、Warm-TT（`bench --warm` HCE）でノード `-66.90%`・**2.9 倍高速化**を達成。
- **バイナリ間 USI 対局検証基盤（`usi-match`）**: 先後交代ペア並列対戦（フィッシャー／秒読み／固定ノード／固定深さ）、厳密裁定と異常プロセス復旧・再現診断、SPRT 早期停止、`--max-faults` Fail-Closed 停止、原子的 `--summary-json` 出力を追加（`#8`〜`#12`）。
- **USI 制御・`bench` 監査機能の拡張**: USI `OwnBook` オプション・`go nodes`・`go depth` 対応（`#9`）に加え、`bench` コマンドへ連続手ウォーム TT 監査モード（`--warm`）・`--hash`・`--verbose`・`--position` 単一局面指定を追加。

### Fixed

- 探索部で片側連続王手の 4 回千日手を通常引き分け（`0`）として評価していた不具合を修正し、反則負けとして正確に評価・回避するよう改善（Null Move サブツリー境界保護付き）。
- 時間制限探索における `dfpn_precheck` の時間・中断上限欠如およびフィッシャー着手前残り時間上限の算出不具合を修正。
- `Move::from_usi` の非 ASCII 入力パニックおよび末尾余剰文字許容を修正。

## [0.2.0] - 2026-11-26

> **Note**: 本リリースの同梱バイナリは **HCE（手動評価関数）** が既定で動作します。HalfKP 評価エンジンおよび自律学習パイプライン（`loop` / `export-halfkp`）は完全内蔵されており、`models/best_halfkp.bin`（`TABU_HK2` 形式）を配置すると自動で読み込まれます。学習済み HalfKP 重みファイルは SPRT 昇格完了後に OS 非依存の別アセットとして配布予定です。

### Added

- **本格 HalfKP ニューラルネットワーク評価関数（204,120 特徴量 × 128 隠れ層 ClippedReLU）**: 差分アキュムレータ、Q6/Q9 固定小数点量子化（バイナリ形式 `TABU_HK2`）、スパース AdamW ストリーミング学習、検証付き `export-halfkp` サブコマンドを追加。
- **スクラッチ Residual Baseline NNUE（バイナリ形式 `TABU_NN5`）**: 自己対局データからの学習コマンド `train-nnue` および USI 動的切替（`Eval_Type`, `NNUE_File`, `HalfKP_File`）を追加。
- **自己対局・チューニング・アリーナ検定・自律改善パイプライン**: `selfplay`（CSA v2.2 / TSV）、`tune`（Texel Tuning / Adam）、`match`（先後交代ペア並列対戦＋SPRT 逐次検定・動的延長）、`loop`（自己対局 → 深読み再評価 → 学習 → アリーナ検定 → SPRT 昇格ゲート）を追加。
- **探索・詰み機能の強化**: df-pn 詰将棋探索および攻勢プリチェック、SEE 駒得オーダリング、Lazy SMP 並列探索、KIF 形式定跡読込（`use_book` 分離により自己対局では定跡を完全無効化）を追加。

### Changed

- **破壊的変更 — HalfKP バイナリ形式を `TABU_HK2` へ移行**: Q6/Q9 量子化対応に伴い旧 `TABU_HKP` 形式の読み込みを Fail-Closed で明示拒否するよう変更。
- **全永続化・モデル読込・自己対局の Fail-Closed 化**: アトミック書き出し＋`.bak` バックアップ、3 者／全ストレージパス衝突検証、8 バイトヘッダ先読みによる多態モデル解決、`LoopWorkspace` / `DatasetBatchReader` への統合を実施。
- **メモリ規律の徹底**: HalfKP モデルのストリーミング読込およびミニバッチ上限（`MAX_BATCH_SIZE = 4096`）により、実行時 RSS を 500 MiB 以内に維持。

### Fixed

- USI `Eval_Type` / `NNUE_File` 設定時に破損 NNUE ファイルでサイレントに初期重みへフォールバックしていた不具合を修正。
- 固定深さ探索・時間制限探索の中断時に未完了反復のスコアや定跡ゼロ値がラベル／置換表を汚染する不具合を修正。
- 親ディレクトリ無しパスでのデータセット追記失敗や、深読みプール永続化・読込エラーのサイレント無視を修正。

## [0.1.0] - 2026-09-12

- 初期開発版（Private リポジトリ分割前マイルストーン）：盤面表現、合法手・王手回避・打ち歩詰め判定、基本 PVS/反復深化探索、HCE 評価関数、USI プロトコル基盤。
