/// 自己対局の設定パラメータ
#[derive(Debug, Clone)]
pub struct SelfPlayConfig {
    /// 生成する総対局数
    pub num_games: usize,
    /// 並行実行スレッド数
    pub threads: usize,
    /// 探索深さ (序盤温度サンプリングおよび固定深さモード時の探索深さ)
    pub depth: u8,
    /// 序盤以降の決定論的着手 (`ply > temperature_plies`) の 1 手あたり固定ノード上限
    /// (`None` の場合は従来の `depth` 固定深さ探索を維持)
    pub nodes: Option<u64>,
    /// 多様性を生むための序盤ランダム着手手数
    pub random_opening_plies: usize,
    /// 1対局あたりの最大手数 (これを超えると引き分け)
    pub max_plies: usize,
    /// 連続してこの評価値以下になった場合に投了と判定する閾値 (cp)
    pub resign_threshold: i32,
    /// CSA形式棋譜の出力先ファイルパス (Noneの場合は出力しない)
    pub csa_output: Option<String>,
    /// 強化学習用局面データセットの出力先ファイルパス (Noneの場合は出力しない)
    pub data_output: Option<String>,
    /// スレッドあたりの置換表サイズ (MB)
    pub tt_size_mb: usize,
    /// 乱数シード値 (完全自律的乱数生成用)
    pub seed: u64,
    /// 評価関数の動作モード (HCE または NNUE)
    pub eval_mode: crate::eval::EvalMode,
    /// ソフトマックス温度サンプリングを行う手数上限 (これ以降は決定論的最善手)
    pub temperature_plies: usize,
    /// 対局IDの開始オフセット (分割生成時のシード一意性を保証)
    pub start_game_id: usize,
    /// 内蔵定跡木を参照するか否か (白紙自律強化学習時はfalseで純粋自己生成を担保)
    pub use_book: bool,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        SelfPlayConfig {
            num_games: 10,
            threads: 1,
            depth: 3,
            nodes: None,
            random_opening_plies: 8,
            max_plies: 320,
            resign_threshold: -2500,
            csa_output: None,
            data_output: None,
            tt_size_mb: 16,
            seed: 0x9E3779B97F4A7C15, // 黄金比基底シード
            eval_mode: crate::eval::EvalMode::Hce,
            temperature_plies: 24,
            start_game_id: 0,
            use_book: false,
        }
    }
}

impl SelfPlayConfig {
    /// 設定値の数値範囲および出力パスの整合性を fail-closed 検証する
    pub fn validate(&self) -> Result<(), String> {
        if self.threads == 0 {
            return Err("Invalid --threads: 0 (must be >= 1)".to_string());
        }
        if self.depth == 0 {
            return Err("Invalid --depth: 0 (must be >= 1)".to_string());
        }
        if self.nodes == Some(0) {
            return Err("Invalid --nodes: 0 (must be >= 1)".to_string());
        }
        if self.max_plies == 0 {
            return Err("Invalid --max-plies: 0 (must be >= 1)".to_string());
        }
        if self.tt_size_mb == 0 {
            return Err("Invalid --tt-size: 0 (must be >= 1)".to_string());
        }
        if let Some(ref path) = self.csa_output
            && path.trim().is_empty()
        {
            return Err("Invalid --csa: path must not be empty".to_string());
        }
        if let Some(ref path) = self.data_output
            && path.trim().is_empty()
        {
            return Err("Invalid --data: path must not be empty".to_string());
        }
        Ok(())
    }
}
