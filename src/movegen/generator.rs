use crate::board::Position;
use crate::types::{Color, DIAGONAL_DIRS, KING_DIRS, Move, ORTHOGONAL_DIRS, PieceType, Square};

pub struct MoveGenerator;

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

    /// 疑似合法手（王手放置・打ち歩詰めチェック前の移動ルールを満たす手）を Vec で生成
    pub fn generate_pseudo_legal_moves(pos: &Position) -> Vec<Move> {
        let mut list = Vec::with_capacity(128);
        Self::generate_pseudo_legal_moves_into(pos, &mut list);
        list
    }

    /// 疑似合法手を呼び出し元所有の再利用バッファ `out` へ生成（クリア後に追記）
    pub fn generate_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        out.clear();
        let us = pos.side_to_move;

        // 1. 盤上の駒の移動
        for sq_idx in 0..81 {
            if let Some(piece) = pos.board[sq_idx]
                && piece.color == us
            {
                let from = Square::from_index(sq_idx);
                Self::generate_piece_moves::<false>(pos, from, piece.piece_type, us, out);
            }
        }

        // 2. 持ち駒の打込み
        Self::generate_drop_moves(pos, us, out);
    }

    /// 静止探索用の疑似合法手（駒取り・成りのみ、駒打ちなし）を再利用バッファ `out` へ生成
    pub fn generate_tactical_pseudo_legal_moves_into(pos: &Position, out: &mut Vec<Move>) {
        out.clear();
        let us = pos.side_to_move;

        for sq_idx in 0..81 {
            if let Some(piece) = pos.board[sq_idx]
                && piece.color == us
            {
                let from = Square::from_index(sq_idx);
                Self::generate_piece_moves::<true>(pos, from, piece.piece_type, us, out);
            }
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

    /// 盤上駒の移動手の生成 (`TACTICAL_ONLY = true` で駒取り・成りのみ)
    fn generate_piece_moves<const TACTICAL_ONLY: bool>(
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
                    Self::add_move_with_promotion::<TACTICAL_ONLY>(from, to, pt, us, moves, pos);
                }
            }
            PieceType::Lance => {
                let mut cr = from.rank() as i8 + fwd_dr;
                while (0..9).contains(&cr) {
                    let to = Square::new(from.file(), cr as u8);
                    if let Some(target_p) = pos.board[to.index()] {
                        if target_p.color != us {
                            Self::add_move_with_promotion::<TACTICAL_ONLY>(
                                from, to, pt, us, moves, pos,
                            );
                        }
                        break;
                    } else if !TACTICAL_ONLY || to.is_promoted_zone(us) || from.is_promoted_zone(us)
                    {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                    cr += fwd_dr;
                }
            }
            PieceType::Knight => {
                for df in [-1, 1] {
                    if let Some(to) = from.offset(df, fwd_dr * 2) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
            }
            PieceType::Silver => {
                if let Some(to) = from.offset(0, fwd_dr) {
                    Self::add_move_with_promotion::<TACTICAL_ONLY>(from, to, pt, us, moves, pos);
                }
                for (df, dr) in DIAGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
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
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
                for &df in &[-1, 1] {
                    if let Some(to) = from.offset(df, fwd_dr) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
            }
            PieceType::King => {
                for (df, dr) in KING_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
            }
            PieceType::Bishop => {
                Self::ray_moves::<TACTICAL_ONLY>(pos, from, &DIAGONAL_DIRS, pt, us, moves);
            }
            PieceType::Horse => {
                Self::ray_moves::<TACTICAL_ONLY>(pos, from, &DIAGONAL_DIRS, pt, us, moves);
                for (df, dr) in ORTHOGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
            }
            PieceType::Rook => {
                Self::ray_moves::<TACTICAL_ONLY>(pos, from, &ORTHOGONAL_DIRS, pt, us, moves);
            }
            PieceType::Dragon => {
                Self::ray_moves::<TACTICAL_ONLY>(pos, from, &ORTHOGONAL_DIRS, pt, us, moves);
                for (df, dr) in DIAGONAL_DIRS {
                    if let Some(to) = from.offset(df, dr) {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                }
            }
        }
    }

    /// レイスキャン用のヘルパー
    fn ray_moves<const TACTICAL_ONLY: bool>(
        pos: &Position,
        from: Square,
        dirs: &[(i8, i8)],
        pt: PieceType,
        us: Color,
        moves: &mut Vec<Move>,
    ) {
        let from_prom = pt.can_promote() && from.is_promoted_zone(us);
        for &(df, dr) in dirs {
            let mut cf = from.file() as i8 + df;
            let mut cr = from.rank() as i8 + dr;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let to = Square::new(cf as u8, cr as u8);
                if let Some(target_p) = pos.board[to.index()] {
                    if target_p.color != us {
                        Self::add_move_with_promotion::<TACTICAL_ONLY>(
                            from, to, pt, us, moves, pos,
                        );
                    }
                    break;
                } else if !TACTICAL_ONLY
                    || from_prom
                    || (pt.can_promote() && to.is_promoted_zone(us))
                {
                    Self::add_move_with_promotion::<TACTICAL_ONLY>(from, to, pt, us, moves, pos);
                }
                cf += df;
                cr += dr;
            }
        }
    }

    /// 成り・不成りの判定と手の追加
    #[inline(always)]
    fn add_move_with_promotion<const TACTICAL_ONLY: bool>(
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

        let can_promote =
            pt.can_promote() && (from.is_promoted_zone(us) || to.is_promoted_zone(us));

        if TACTICAL_ONLY && !is_capture && !can_promote {
            return;
        }

        // 成りの強制チェック（行き所のない駒）
        let must_promote = match pt {
            PieceType::Pawn | PieceType::Lance => {
                (us == Color::Black && to.rank() == 0) || (us == Color::White && to.rank() == 8)
            }
            PieceType::Knight => {
                (us == Color::Black && to.rank() <= 1) || (us == Color::White && to.rank() >= 7)
            }
            _ => false,
        };

        if must_promote {
            moves.push(Move::normal(from, to, true));
        } else if TACTICAL_ONLY && !is_capture {
            // 駒取りでない戦術手は成りのみ（不成りは非戦術手）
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
    fn tactical_movegen_matches_filtered_legal_moves_exactly() {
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
                .filter(|m| pos.board[m.to().index()].is_some() || m.is_promote())
                .map(|m| m.to_usi())
                .collect();
            expected.sort();

            let mut list = Vec::new();
            MoveGenerator::generate_tactical_pseudo_legal_moves_into(&pos, &mut list);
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

            assert_eq!(
                actual, expected,
                "Tactical movegen mismatch on SFEN: {sfen}"
            );
        }
    }
}
