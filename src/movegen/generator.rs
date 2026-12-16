use crate::board::Position;
use crate::types::{Color, DIAGONAL_DIRS, KING_DIRS, Move, ORTHOGONAL_DIRS, PieceType, Square};

pub struct MoveGenerator;

const GEN_ALL: u8 = 0;
const GEN_CAPTURES: u8 = 1;
const GEN_TACTICAL: u8 = 2;
const GEN_QUIET: u8 = 3;

impl MoveGenerator {
    /// `pos.do_move(mv)` 実行直後の局面に対し、`us` が指した `mv` が厳密に合法か（王手放置・打ち歩詰めなし）を判定
    #[inline]
    pub fn is_legal_after_do_move(pos: &mut Position, us: Color, mv: Move) -> bool {
        // 1. 自殺手（自分の玉に王手がかかったまま）のチェック
        if pos.is_in_check(us) {
            return false;
        }

        // 2. 打ち歩詰めのチェック（発生頻度が極低のため専用関数へアウトライン化し、探索スタックを肥大化させない）
        if mv.is_drop() && mv.drop_piece() == Some(PieceType::Pawn) {
            let opp = us.opposite();
            if pos.is_in_check(opp) {
                return !Self::is_pawn_drop_mate(pos, opp);
            }
        }

        true
    }

    /// 打ち歩による王手後、相手 (`opp`) に 1 つも王手回避手がない（＝打ち歩詰め）かを判定
    #[inline(never)]
    fn is_pawn_drop_mate(pos: &mut Position, opp: Color) -> bool {
        let mut opp_pseudo = Vec::with_capacity(64);
        Self::generate_pseudo_legal_moves_into(pos, &mut opp_pseudo);
        for &opp_mv in &opp_pseudo {
            pos.do_move(opp_mv);
            let escaped = !pos.is_in_check(opp);
            pos.undo_move();
            if escaped {
                return false;
            }
        }
        true
    }

    /// 現在の局面のすべての厳密な合法手 (Strict Legal Moves) を生成
    pub fn generate_legal_moves(pos: &mut Position) -> Vec<Move> {
        let mut pseudo_moves = Vec::with_capacity(128);
        Self::generate_pseudo_legal_moves_into(pos, &mut pseudo_moves);
        let us = pos.side_to_move;
        let mut legal_moves = Vec::with_capacity(pseudo_moves.len());

        for mv in pseudo_moves {
            pos.do_move(mv);
            let legal = Self::is_legal_after_do_move(pos, us, mv);
            pos.undo_move();
            if legal {
                legal_moves.push(mv);
            }
        }

        legal_moves
    }

    /// 王手を回避する合法手のみを生成（王手がかかっている局面用）
    pub fn generate_evasions(pos: &mut Position) -> Vec<Move> {
        // 王手回避手においても打ち歩詰め禁止等の完全合法手規則を厳格に適用
        Self::generate_legal_moves(pos)
    }

    /// 王手となる合法手のみを生成（詰み探索用）
    pub fn generate_checks(pos: &mut Position) -> Vec<Move> {
        let mut pseudo_moves = Vec::with_capacity(128);
        Self::generate_pseudo_legal_moves_into(pos, &mut pseudo_moves);
        let us = pos.side_to_move;
        let opp = us.opposite();
        let mut checks = Vec::with_capacity(32);

        for mv in pseudo_moves {
            pos.do_move(mv);
            if pos.is_in_check(opp) && Self::is_legal_after_do_move(pos, us, mv) {
                checks.push(mv);
            }
            pos.undo_move();
        }

        checks
    }

    /// 疑似合法手（王手放置・打ち歩詰めチェック前の移動ルールを満たす手）を厳密判定
    /// `MoveGenerator::generate_pseudo_legal_moves(pos).contains(&mv)` と 100% 一致することを保証する。
    pub fn is_pseudo_legal(pos: &Position, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }
        let us = pos.side_to_move;
        let to = mv.to();
        if to.index() >= Square::NUM_SQUARES {
            return false;
        }

        if let Some(drop_pt) = mv.drop_piece() {
            if mv.from().is_some() || mv.is_promote() {
                return false;
            }
            if pos.board[to.index()].is_some() {
                return false;
            }
            let Some(h_idx) = drop_pt.hand_index() else {
                return false;
            };
            if pos.hand[us.index()][h_idx] == 0 {
                return false;
            }
            if Self::is_unpromoted_dead_rank(drop_pt, to, us) {
                return false;
            }
            if drop_pt == PieceType::Pawn {
                let file_start = (to.file() as usize) * 9;
                if pos.board[file_start..file_start + 9]
                    .iter()
                    .any(|cell| matches!(cell, Some(p) if p.color == us && p.piece_type == PieceType::Pawn))
                {
                    return false;
                }
            }
            return true;
        }

        let Some(from) = mv.from() else {
            return false;
        };
        if from.index() >= Square::NUM_SQUARES || from == to {
            return false;
        }
        let Some(piece) = pos.board[from.index()] else {
            return false;
        };
        if piece.color != us {
            return false;
        }
        if let Some(target_p) = pos.board[to.index()]
            && target_p.color == us
        {
            return false;
        }

        let pt = piece.piece_type;
        if mv.is_promote() {
            if !(pt.can_promote() && (from.is_promoted_zone(us) || to.is_promoted_zone(us))) {
                return false;
            }
        } else if Self::is_unpromoted_dead_rank(pt, to, us) {
            return false;
        }

        let df = to.file() as i8 - from.file() as i8;
        let dr = to.rank() as i8 - from.rank() as i8;
        let fwd = us.forward_dir();

        match pt {
            PieceType::Pawn => df == 0 && dr == fwd,
            PieceType::Knight => (df == -1 || df == 1) && dr == fwd * 2,
            PieceType::Silver => (df == 0 && dr == fwd) || (df.abs() == 1 && dr.abs() == 1),
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => (df.abs() + dr.abs() == 1) || (df.abs() == 1 && dr == fwd),
            PieceType::King => df.abs() <= 1 && dr.abs() <= 1,
            PieceType::Lance => {
                df == 0 && dr * fwd > 0 && Self::is_ray_clear(pos, from, to, 0, fwd)
            }
            PieceType::Rook => {
                (df == 0 || dr == 0) && Self::is_ray_clear(pos, from, to, df.signum(), dr.signum())
            }
            PieceType::Dragon => {
                if df == 0 || dr == 0 {
                    Self::is_ray_clear(pos, from, to, df.signum(), dr.signum())
                } else {
                    df.abs() == 1 && dr.abs() == 1
                }
            }
            PieceType::Bishop => {
                df.abs() == dr.abs() && Self::is_ray_clear(pos, from, to, df.signum(), dr.signum())
            }
            PieceType::Horse => {
                if df.abs() == dr.abs() {
                    Self::is_ray_clear(pos, from, to, df.signum(), dr.signum())
                } else {
                    df.abs() + dr.abs() == 1
                }
            }
        }
    }

    #[inline(always)]
    fn is_unpromoted_dead_rank(pt: PieceType, to: Square, us: Color) -> bool {
        match pt {
            PieceType::Pawn | PieceType::Lance => {
                (us == Color::Black && to.rank() == 0) || (us == Color::White && to.rank() == 8)
            }
            PieceType::Knight => {
                (us == Color::Black && to.rank() <= 1) || (us == Color::White && to.rank() >= 7)
            }
            _ => false,
        }
    }

    #[inline(always)]
    fn is_ray_clear(pos: &Position, from: Square, to: Square, step_f: i8, step_r: i8) -> bool {
        let step = step_f as isize * 9 + step_r as isize;
        let to_idx = to.index() as isize;
        let mut idx = from.index() as isize + step;
        while idx != to_idx {
            if pos.board[idx as usize].is_some() {
                return false;
            }
            idx += step;
        }
        true
    }

    /// 疑似合法手（王手放置・打ち歩詰めチェック前の移動ルールを満たす手）を Vec で生成
    pub fn generate_pseudo_legal_moves(pos: &Position) -> Vec<Move> {
        let mut list = Vec::with_capacity(128);
        Self::generate_pseudo_legal_moves_into(pos, &mut list);
        list
    }

    /// 疑似合法手を呼び出し元所有の再利用バッファ `out` へ生成（クリア後に追記）
    pub fn generate_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        Self::generate_moves_with_mode::<GEN_ALL, true>(pos, out);
    }

    /// 静止探索用の疑似合法手（駒取りのみ、非捕獲成り・駒打ちなし）を再利用バッファ `out` へ生成
    pub fn generate_capture_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        Self::generate_moves_with_mode::<GEN_CAPTURES, false>(pos, out);
    }

    /// 段階的手生成用の戦術疑似合法手（駒取り＋非捕獲成り、駒打ちなし）を再利用バッファ `out` へ生成
    pub fn generate_tactical_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        Self::generate_moves_with_mode::<GEN_TACTICAL, false>(pos, out);
    }

    /// 段階的手生成用の静手疑似合法手（非捕獲・非成りの盤上移動＋持ち駒打ち）を再利用バッファ `out` へ生成
    pub fn generate_quiet_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        Self::generate_moves_with_mode::<GEN_QUIET, true>(pos, out);
    }

    #[inline(always)]
    fn generate_moves_with_mode<const MODE: u8, const INCLUDE_DROPS: bool>(
        pos: &Position,
        out: &mut Vec<Move>,
    ) {
        out.clear();
        let us = pos.side_to_move;

        for sq_idx in 0..81 {
            if let Some(piece) = pos.board[sq_idx]
                && piece.color == us
            {
                let from = Square::from_index(sq_idx);
                Self::generate_piece_moves::<MODE>(pos, from, piece.piece_type, us, out);
            }
        }

        if INCLUDE_DROPS {
            Self::generate_drop_moves(pos, us, out);
        }
    }

    /// 駒打ち手の生成
    fn generate_drop_moves(pos: &Position, us: Color, moves: &mut Vec<Move>) {
        let hand = &pos.hand[us.index()];
        if hand.iter().all(|&c| c == 0) {
            return;
        }

        // 二歩チェック用: 自軍の歩が存在する筋を歩を持っている場合のみ計算
        let mut pawn_files = [false; 9];
        if let Some(pawn_h_idx) = PieceType::Pawn.hand_index()
            && hand[pawn_h_idx] > 0
        {
            for sq_idx in 0..81 {
                if let Some(p) = pos.board[sq_idx]
                    && p.color == us
                    && p.piece_type == PieceType::Pawn
                {
                    pawn_files[Square::from_index(sq_idx).file() as usize] = true;
                }
            }
        }

        for (h_idx, &pt) in PieceType::HAND_PIECES.iter().enumerate() {
            if hand[h_idx] == 0 {
                continue;
            }

            let (rank_start, rank_end) = match pt {
                PieceType::Pawn | PieceType::Lance => {
                    if us == Color::Black {
                        (1, 9)
                    } else {
                        (0, 8)
                    }
                }
                PieceType::Knight => {
                    if us == Color::Black {
                        (2, 9)
                    } else {
                        (0, 7)
                    }
                }
                _ => (0, 9),
            };

            for file in 0..9u8 {
                if pt == PieceType::Pawn && pawn_files[file as usize] {
                    continue;
                }

                for rank in rank_start..rank_end {
                    let to = Square::new(file, rank);
                    if pos.board[to.index()].is_none() {
                        moves.push(Move::drop(to, pt));
                    }
                }
            }
        }
    }

    /// 盤上駒の移動手の生成 (`MODE`: 全手 / 捕獲のみ / 戦術手のみ / 静手のみ)
    fn generate_piece_moves<const MODE: u8>(
        pos: &Position,
        from: Square,
        pt: PieceType,
        us: Color,
        moves: &mut Vec<Move>,
    ) {
        let fwd_dr = us.forward_dir();

        match pt {
            PieceType::Pawn => {
                if let Some(to) = from.offset(0, fwd_dr) {
                    Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                }
            }
            PieceType::Lance => {
                Self::ray_moves::<MODE>(pos, from, &[(0, fwd_dr)], pt, us, moves);
            }
            PieceType::Knight => {
                for df in [-1, 1] {
                    if let Some(to) = from.offset(df, fwd_dr * 2) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
            PieceType::Silver => {
                if let Some(to) = from.offset(0, fwd_dr) {
                    Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                }
                for (df, dr) in DIAGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => {
                for (df, dr) in ORTHOGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
                for &df in &[-1, 1] {
                    if let Some(to) = from.offset(df, fwd_dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
            PieceType::King => {
                for (df, dr) in KING_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
            PieceType::Bishop => {
                Self::ray_moves::<MODE>(pos, from, &DIAGONAL_DIRS, pt, us, moves);
            }
            PieceType::Horse => {
                Self::ray_moves::<MODE>(pos, from, &DIAGONAL_DIRS, pt, us, moves);
                for (df, dr) in ORTHOGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
            PieceType::Rook => {
                Self::ray_moves::<MODE>(pos, from, &ORTHOGONAL_DIRS, pt, us, moves);
            }
            PieceType::Dragon => {
                Self::ray_moves::<MODE>(pos, from, &ORTHOGONAL_DIRS, pt, us, moves);
                for (df, dr) in DIAGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                }
            }
        }
    }

    /// レイスキャン用のヘルパー
    fn ray_moves<const MODE: u8>(
        pos: &Position,
        from: Square,
        dirs: &[(i8, i8)],
        pt: PieceType,
        us: Color,
        moves: &mut Vec<Move>,
    ) {
        let can_prom = pt.can_promote();
        let from_in_zone = from.is_promoted_zone(us);
        for &(df, dr) in dirs {
            let mut cf = from.file() as i8 + df;
            let mut cr = from.rank() as i8 + dr;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let to = Square::new(cf as u8, cr as u8);
                if let Some(target_p) = pos.board[to.index()] {
                    if MODE != GEN_QUIET && target_p.color != us {
                        Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                    }
                    break;
                } else if MODE == GEN_ALL || MODE == GEN_QUIET {
                    Self::add_move_with_promotion::<MODE>(from, to, pt, us, moves, pos);
                } else if MODE == GEN_TACTICAL
                    && can_prom
                    && (from_in_zone || to.is_promoted_zone(us))
                {
                    moves.push(Move::normal(from, to, true));
                }
                cf += df;
                cr += dr;
            }
        }
    }

    /// 成り・不成りの判定と手の追加
    #[inline(always)]
    fn add_move_with_promotion<const MODE: u8>(
        from: Square,
        to: Square,
        pt: PieceType,
        us: Color,
        moves: &mut Vec<Move>,
        pos: &Position,
    ) {
        let is_capture = match pos.board[to.index()] {
            Some(target_p) if target_p.color == us => return, // 味方の駒があるマスには移動不可
            Some(_) => true,
            None => false,
        };

        if MODE == GEN_CAPTURES {
            if !is_capture {
                return;
            }
        } else if MODE == GEN_QUIET {
            if is_capture {
                return;
            }
            if !Self::is_unpromoted_dead_rank(pt, to, us) {
                moves.push(Move::normal(from, to, false));
            }
            return;
        }

        let can_promote =
            pt.can_promote() && (from.is_promoted_zone(us) || to.is_promoted_zone(us));

        if MODE == GEN_TACTICAL && !is_capture {
            if can_promote {
                moves.push(Move::normal(from, to, true));
            }
            return;
        }

        // 成りの強制チェック（行き所のない駒）
        let must_promote = Self::is_unpromoted_dead_rank(pt, to, us);

        if must_promote {
            moves.push(Move::normal(from, to, true));
        } else {
            if can_promote {
                moves.push(Move::normal(from, to, true));
            }
            moves.push(Move::normal(from, to, false));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_movegen_matches_filtered_legal_moves_exactly() {
        let sfens = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
            "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL b Pps 41",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L w Pp 36",
            // Mandatory promotion (Pawn on rank 2, Knight on rank 3, Lance to rank 1), pinned piece, promoted captures
            "4k4/1P2r2L1/2N1+P1+B2/3p1p3/4R4/4K4/9/9/9 b - 1",
        ];

        for sfen in sfens {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let mut expected: Vec<String> = MoveGenerator::generate_legal_moves(&mut pos)
                .into_iter()
                .filter(|m| pos.board[m.to().index()].is_some())
                .map(|m| m.to_usi())
                .collect();
            expected.sort();

            let mut list = Vec::new();
            MoveGenerator::generate_capture_pseudo_legal_moves_into(&pos, &mut list);
            let us = pos.side_to_move;
            let mut actual = Vec::new();
            for mv in list {
                pos.do_move(mv);
                if MoveGenerator::is_legal_after_do_move(&mut pos, us, mv) {
                    actual.push(mv.to_usi());
                }
                pos.undo_move();
            }
            actual.sort();

            assert_eq!(actual, expected, "Capture movegen mismatch on SFEN: {sfen}");
        }
    }

    fn diverse_movegen_test_sfens() -> Vec<&'static str> {
        vec![
            // Startpos (Black & White)
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2",
            // Midgame with hand pieces (Black & White)
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L w Pp 36",
            // Nifu + ProPawn on same file (ProPawn must NOT block Pawn drop), all 7 hand pieces, Black dead ranks & mandatory promotions
            "k8/1P2L1+P2/2N1S1R1B/3p1+p1g1/4+R2+B1/9/1n2l1p2/4P4/8K b PLNSGBR 1",
            // White side: Nifu + ProPawn, all 7 hand pieces, White dead ranks & mandatory promotions (ranks 7-8) + Silver leaving promoted zone (rank 6 -> 5)
            "k8/1P2L1+P2/2N1S1R1B/3p1+p1g1/4+R2+B1/3s1r1b1/2n1s1+p2/1p2l1+P2/8K w plnsgbr 2",
            // Sliders (Rook, Bishop, Lance, Dragon, Horse) with friendly & enemy blockers + promoted/unpromoted pieces in both zones
            "8k/1+P1+L1+N+S2/1R1B1G1L1/2p1P1r1b/1+R1+B1p1P1/2l1n1s1g/1+p1+l1+n1+s1/9/K8 b P 1",
            "8k/1+P1+L1+N+S2/1R1B1G1L1/2p1P1r1b/1+R1+B1p1P1/2l1n1s1g/1+p1+l1+n1+s1/9/K8 w p 2",
            // In-check position with pinned pieces and hand pieces (pseudo-legal still includes moves leaving king in check)
            "4k4/4r4/9/2b6/4G4/4K4/9/9/9 b PGS 1",
            // White in check with pinned piece, hand pieces, and near dead ranks (Black Bishop 7d checks White King 5b? Use 4k4/9/4g4/7B1/4R4/9/2n6/1p5l1/4K4 w nlp 1 -> 2d Bishop checks 5a King, 5e Rook pins 5c Gold)
            "4k4/9/4g4/7B1/4R4/9/2n6/1p5l1/4K4 w nlp 1",
            // Empty hand boundary (0 of every piece in hand)
            "8k/4P4/4N4/4L4/4S4/4G4/4B4/4R4/K8 b - 1",
            // Partial hand boundary (only Knight + Lance in hand, no Pawn)
            "4k4/9/9/9/9/9/9/9/4K4 b NL 1",
            "4k4/9/9/9/9/9/9/9/4K4 w nl 2",
        ]
    }

    #[test]
    fn is_pseudo_legal_matches_full_pseudo_legal_movegen_exhaustively() {
        use std::collections::HashSet;

        for sfen in diverse_movegen_test_sfens() {
            let pos = Position::from_sfen(sfen).unwrap();
            assert!(
                !pos.is_in_check(pos.side_to_move.opposite()),
                "fixture '{sfen}' must not have non-moving side's king in check"
            );
            let generated: HashSet<Move> = MoveGenerator::generate_pseudo_legal_moves(&pos)
                .into_iter()
                .collect();

            // Move::NONE must always be rejected.
            assert!(
                !MoveGenerator::is_pseudo_legal(&pos, Move::NONE),
                "Move::NONE must not be pseudo-legal on SFEN: {sfen}"
            );

            // Exhaustively test every board move (81 * 81 * 2 = 13,122 candidates).
            for from_idx in 0..81 {
                let from = Square::from_index(from_idx);
                for to_idx in 0..81 {
                    let to = Square::from_index(to_idx);
                    for promote in [false, true] {
                        let mv = Move::normal(from, to, promote);
                        let expected = generated.contains(&mv);
                        let actual = MoveGenerator::is_pseudo_legal(&pos, mv);
                        assert_eq!(
                            actual,
                            expected,
                            "is_pseudo_legal mismatch for board move {} on SFEN: {}",
                            mv.to_usi(),
                            sfen
                        );
                    }
                }
            }

            // Exhaustively test every drop move across all 14 PieceTypes * 81 squares (including non-hand types).
            for &pt in &PieceType::ALL {
                for to_idx in 0..81 {
                    let to = Square::from_index(to_idx);
                    let mv = Move::drop(to, pt);
                    let expected = generated.contains(&mv);
                    let actual = MoveGenerator::is_pseudo_legal(&pos, mv);
                    assert_eq!(
                        actual,
                        expected,
                        "is_pseudo_legal mismatch for drop move {:?} to {} on SFEN: {}",
                        pt,
                        to.to_usi(),
                        sfen
                    );
                }
            }
        }
    }

    #[test]
    fn tactical_and_quiet_movegen_form_exact_disjoint_partition_of_pseudo_legal_moves() {
        let mut saw_in_check_black = false;
        let mut saw_in_check_white = false;

        for sfen in diverse_movegen_test_sfens() {
            let pos = Position::from_sfen(sfen).unwrap();
            assert!(
                !pos.is_in_check(pos.side_to_move.opposite()),
                "fixture '{sfen}' must not have non-moving side's king in check"
            );
            if pos.is_in_check(pos.side_to_move) {
                match pos.side_to_move {
                    Color::Black => saw_in_check_black = true,
                    Color::White => saw_in_check_white = true,
                }
            }

            let mut full = Vec::new();
            MoveGenerator::generate_pseudo_legal_moves_into(&pos, &mut full);

            let mut tactical = Vec::new();
            MoveGenerator::generate_tactical_pseudo_legal_moves_into(&pos, &mut tactical);
            let mut quiet = Vec::new();
            MoveGenerator::generate_quiet_pseudo_legal_moves_into(&pos, &mut quiet);

            for &mv in &tactical {
                let is_capture = pos.board[mv.to().index()].is_some();
                assert!(
                    !mv.is_drop() && (is_capture || mv.is_promote()),
                    "non-tactical move {} returned by tactical movegen on SFEN: {sfen}",
                    mv.to_usi()
                );
            }
            for &mv in &quiet {
                let is_capture = pos.board[mv.to().index()].is_some();
                assert!(
                    !is_capture && !mv.is_promote(),
                    "non-quiet move {} returned by quiet movegen on SFEN: {sfen}",
                    mv.to_usi()
                );
            }

            let mut combined: Vec<String> = tactical
                .iter()
                .chain(quiet.iter())
                .map(|m| m.to_usi())
                .collect();
            combined.sort();

            let mut expected: Vec<String> = full.iter().map(|m| m.to_usi()).collect();
            expected.sort();

            assert_eq!(
                combined, expected,
                "tactical ∪ quiet must match full pseudo-legal moves exactly (disjoint & complete) on SFEN: {sfen}"
            );
        }

        assert!(saw_in_check_black, "fixtures must include Black in check");
        assert!(saw_in_check_white, "fixtures must include White in check");
    }
}
