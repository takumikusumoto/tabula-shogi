# Changelog

All notable changes to TabulaShogi are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`0.y.z` rules).

## [Unreleased]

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
