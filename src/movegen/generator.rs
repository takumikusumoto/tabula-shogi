use crate::board::Position;
use crate::types::{
    Color, DIAGONAL_DIRS, KING_DIRS, Move, ORTHOGONAL_DIRS, Piece, PieceType, Square,
};

pub struct MoveGenerator;

#[derive(Clone, Copy)]
struct CheckGenCtx {
    us: Color,
    opp: Color,
    opp_ksq: Square,
    fwd: i8,
}

#[derive(Clone, Copy)]
struct MateCtx {
    us: Color,
    opp: Color,
    opp_ksq: Square,
    fwd: i8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Checkers {
    None,
    Single { sq: Square, is_slider: bool },
    Double,
}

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
                return !Self::is_pawn_drop_mate(pos, opp, mv.to());
            }
        }

        true
    }

    /// 盤上非玉移動 `(from -> to)` が自玉 (`us`) を安全に保つかを一時盤面スワップで判定（Zobrist・履歴・アロケーションなし）
    #[inline]
    fn does_move_leave_king_safe(pos: &mut Position, us: Color, from: Square, to: Square) -> bool {
        let orig_from = pos.board[from.index()];
        let orig_to = pos.board[to.index()];
        pos.board[from.index()] = None;
        pos.board[to.index()] = orig_from;
        let safe = !pos.is_in_check(us);
        pos.board[from.index()] = orig_from;
        pos.board[to.index()] = orig_to;
        safe
    }

    /// `target_sq` に利きを持つ `attacker_color` の各駒を逆走査して `visit(pos, sq, pt, is_slider)` を呼ぶ。
    /// `visit` が `true` を返した時点で即座に中断して `true` を返す（ゼロアロケーション共通逆走査）。
    fn for_each_attacker(
        pos: &mut Position,
        target_sq: Square,
        attacker_color: Color,
        include_king: bool,
        mut visit: impl FnMut(&mut Position, Square, PieceType, bool) -> bool,
    ) -> bool {
        let inv_fwd = -attacker_color.forward_dir();
        let tf = target_sq.file() as i8;
        let tr = target_sq.rank() as i8;

        // 1. 歩
        if let Some(sq) = target_sq.offset(0, inv_fwd)
            && let Some(p) = pos.board[sq.index()]
            && p.color == attacker_color
            && p.piece_type == PieceType::Pawn
            && visit(pos, sq, PieceType::Pawn, false)
        {
            return true;
        }

        // 2. 桂
        for df in [-1, 1] {
            if let Some(sq) = target_sq.offset(df, 2 * inv_fwd)
                && let Some(p) = pos.board[sq.index()]
                && p.color == attacker_color
                && p.piece_type == PieceType::Knight
                && visit(pos, sq, PieceType::Knight, false)
            {
                return true;
            }
        }

        // 3. 銀
        if let Some(sq) = target_sq.offset(0, inv_fwd)
            && let Some(p) = pos.board[sq.index()]
            && p.color == attacker_color
            && p.piece_type == PieceType::Silver
            && visit(pos, sq, PieceType::Silver, false)
        {
            return true;
        }
        for (df, dr) in DIAGONAL_DIRS {
            if let Some(sq) = target_sq.offset(df, dr)
                && let Some(p) = pos.board[sq.index()]
                && p.color == attacker_color
                && p.piece_type == PieceType::Silver
                && visit(pos, sq, PieceType::Silver, false)
            {
                return true;
            }
        }

        // 4. 金・成金系
        let gold_dirs = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (-1, inv_fwd),
            (1, inv_fwd),
        ];
        for (df, dr) in gold_dirs {
            if let Some(sq) = target_sq.offset(df, dr)
                && let Some(p) = pos.board[sq.index()]
                && p.color == attacker_color
                && matches!(
                    p.piece_type,
                    PieceType::Gold
                        | PieceType::ProPawn
                        | PieceType::ProLance
                        | PieceType::ProKnight
                        | PieceType::ProSilver
                )
                && visit(pos, sq, p.piece_type, false)
            {
                return true;
            }
        }

        // 5. 玉（不正近接局面の attacks_to_internal 完全一致用）
        if include_king {
            for (df, dr) in KING_DIRS {
                if let Some(sq) = target_sq.offset(df, dr)
                    && let Some(p) = pos.board[sq.index()]
                    && p.color == attacker_color
                    && p.piece_type == PieceType::King
                    && visit(pos, sq, PieceType::King, false)
                {
                    return true;
                }
            }
        }

        // 6. 香
        let mut curr_r = tr + inv_fwd;
        while (0..9).contains(&curr_r) {
            let sq = Square::new(tf as u8, curr_r as u8);
            if let Some(p) = pos.board[sq.index()] {
                if p.color == attacker_color
                    && p.piece_type == PieceType::Lance
                    && visit(pos, sq, PieceType::Lance, true)
                {
                    return true;
                }
                break;
            }
            curr_r += inv_fwd;
        }

        // 7. 飛・竜（直交レイ）
        for (df, dr) in ORTHOGONAL_DIRS {
            let mut cf = tf + df;
            let mut cr = tr + dr;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let sq = Square::new(cf as u8, cr as u8);
                if let Some(p) = pos.board[sq.index()] {
                    if p.color == attacker_color
                        && (p.piece_type == PieceType::Rook || p.piece_type == PieceType::Dragon)
                        && visit(pos, sq, p.piece_type, true)
                    {
                        return true;
                    }
                    break;
                }
                cf += df;
                cr += dr;
            }
        }

        // 8. 角・馬（斜めレイ）
        for (df, dr) in DIAGONAL_DIRS {
            let mut cf = tf + df;
            let mut cr = tr + dr;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let sq = Square::new(cf as u8, cr as u8);
                if let Some(p) = pos.board[sq.index()] {
                    if p.color == attacker_color
                        && (p.piece_type == PieceType::Bishop || p.piece_type == PieceType::Horse)
                        && visit(pos, sq, p.piece_type, true)
                    {
                        return true;
                    }
                    break;
                }
                cf += df;
                cr += dr;
            }
        }

        // 9. 馬の近接 4 方向
        for (df, dr) in ORTHOGONAL_DIRS {
            if let Some(sq) = target_sq.offset(df, dr)
                && let Some(p) = pos.board[sq.index()]
                && p.color == attacker_color
                && p.piece_type == PieceType::Horse
                && visit(pos, sq, PieceType::Horse, false)
            {
                return true;
            }
        }

        // 10. 竜の近接 4 方向
        for (df, dr) in DIAGONAL_DIRS {
            if let Some(sq) = target_sq.offset(df, dr)
                && let Some(p) = pos.board[sq.index()]
                && p.color == attacker_color
                && p.piece_type == PieceType::Dragon
                && visit(pos, sq, PieceType::Dragon, false)
            {
                return true;
            }
        }

        false
    }

    /// `to` へ玉以外の `us` 駒が合法（自玉王手放置なし）に移動できるかをゼロアロケーションで判定
    #[inline(never)]
    fn has_legal_non_king_move_to(pos: &mut Position, us: Color, to: Square) -> bool {
        Self::for_each_attacker(pos, to, us, false, |pos, from, _, _| {
            Self::does_move_leave_king_safe(pos, us, from, to)
        })
    }

    /// 指定玉 (`ksq`) に王手をかけている相手駒 (`attacker_color`) を分類する
    #[inline(never)]
    fn find_checkers(pos: &mut Position, ksq: Square, attacker_color: Color) -> Checkers {
        let mut result = Checkers::None;
        Self::for_each_attacker(
            pos,
            ksq,
            attacker_color,
            true,
            |_, sq, _, is_slider| match result {
                Checkers::None => {
                    result = Checkers::Single { sq, is_slider };
                    false
                }
                Checkers::Single { .. } | Checkers::Double => {
                    result = Checkers::Double;
                    true
                }
            },
        );
        result
    }

    /// 玉移動の合法回避先を列挙（移動元玉を一時除去し飛び道具の貫通利きも厳密判定）
    /// `visit` が `true` を返した時点で早期中断して `true` を返す。
    fn for_each_safe_king_escape(
        pos: &mut Position,
        us: Color,
        opp: Color,
        ksq: Square,
        mut visit: impl FnMut(Square) -> bool,
    ) -> bool {
        let orig_king = pos.board[ksq.index()];
        pos.board[ksq.index()] = None;
        let mut stopped = false;
        for (df, dr) in KING_DIRS {
            if let Some(to) = ksq.offset(df, dr) {
                if let Some(p) = pos.board[to.index()]
                    && p.color == us
                {
                    continue;
                }
                if !pos.attacks_to(to, opp) && visit(to) {
                    stopped = true;
                    break;
                }
            }
        }
        pos.board[ksq.index()] = orig_king;
        stopped
    }

    /// 打ち歩による王手後、相手 (`opp`) に 1 つも王手回避手がない（＝打ち歩詰め）かをゼロアロケーションで判定
    #[inline(never)]
    fn is_pawn_drop_mate(pos: &mut Position, opp: Color, pawn_sq: Square) -> bool {
        let Some(opp_ksq) = pos.king_sq[opp.index()] else {
            return false;
        };
        let attacker = opp.opposite();

        // 1. 相手玉の安全な逃れマスがあれば不詰（飛び道具の貫通利き含む）
        if Self::for_each_safe_king_escape(pos, opp, attacker, opp_ksq, |_| true) {
            return false;
        }

        // 2. 歩打ちは開き王手を起こさないため、通常局面では pawn_sq が唯一の王手駒。
        //    （不正多重王手 fixture でも generate_legal_moves と完全一致させるための fail-closed 確認）
        if matches!(
            Self::find_checkers(pos, opp_ksq, attacker),
            Checkers::Double
        ) {
            return true;
        }

        // 3. 玉以外の相手駒が pawn_sq を合法に取れるなら不詰（合駒は距離 1 のため存在しない）
        !Self::for_each_attacker(pos, pawn_sq, opp, false, |pos, from, _, _| {
            Self::does_move_leave_king_safe(pos, opp, from, pawn_sq)
        })
    }

    /// 玉以外の `us` 駒が `to` に移動できる厳密な合法手（ピン・成り・不成り・強制成り）を `out` へ追記
    fn append_legal_non_king_moves_to(
        pos: &mut Position,
        us: Color,
        to: Square,
        out: &mut Vec<Move>,
    ) {
        Self::for_each_attacker(pos, to, us, false, |pos, from, pt, _| {
            if Self::does_move_leave_king_safe(pos, us, from, to) {
                if Self::is_unpromoted_dead_rank(pt, to, us) {
                    out.push(Move::normal(from, to, true));
                } else {
                    if pt.can_promote() && (from.is_promoted_zone(us) || to.is_promoted_zone(us)) {
                        out.push(Move::normal(from, to, true));
                    }
                    out.push(Move::normal(from, to, false));
                }
            }
            false
        });
    }

    /// 現在の局面のすべての厳密な合法手 (Strict Legal Moves) を `out` へ生成（クリア後に格納）
    pub fn generate_legal_moves_into(pos: &mut Position, out: &mut Vec<Move>) {
        out.clear();
        let mut pseudo_moves = Vec::with_capacity(128);
        Self::generate_pseudo_legal_moves_into(pos, &mut pseudo_moves);
        let us = pos.side_to_move;

        for mv in pseudo_moves {
            pos.do_move(mv);
            let legal = Self::is_legal_after_do_move(pos, us, mv);
            pos.undo_move();
            if legal {
                out.push(mv);
            }
        }
    }

    /// 現在の局面のすべての厳密な合法手 (Strict Legal Moves) を生成
    pub fn generate_legal_moves(pos: &mut Position) -> Vec<Move> {
        let mut legal_moves = Vec::with_capacity(128);
        Self::generate_legal_moves_into(pos, &mut legal_moves);
        legal_moves
    }

    /// 王手を回避する厳密な合法手のみを呼び出し元バッファ `out` へ生成（クリア後に格納）
    /// - 玉移動: 移動元玉を一時除去し飛び道具貫通利きを含めて安全性を判定
    /// - 両王手以上: 玉移動のみ生成
    /// - 単一王手: 王手駒の玉以外捕獲＋（飛び道具王手なら）遮断マスへの盤上移動・合駒打ち（二歩・行き所のない駒・打ち歩詰め禁止）
    pub fn generate_evasions_into(pos: &mut Position, out: &mut Vec<Move>) {
        out.clear();
        let us = pos.side_to_move;
        let opp = us.opposite();
        let Some(ksq) = pos.king_sq[us.index()] else {
            Self::generate_legal_moves_into(pos, out);
            return;
        };

        let checkers = Self::find_checkers(pos, ksq, opp);
        let (checker_sq, is_slider) = match checkers {
            Checkers::None => {
                Self::generate_legal_moves_into(pos, out);
                return;
            }
            Checkers::Double => {
                Self::for_each_safe_king_escape(pos, us, opp, ksq, |to| {
                    out.push(Move::normal(ksq, to, false));
                    false
                });
                return;
            }
            Checkers::Single { sq, is_slider } => (sq, is_slider),
        };

        // 1. 玉の安全回避手
        Self::for_each_safe_king_escape(pos, us, opp, ksq, |to| {
            out.push(Move::normal(ksq, to, false));
            false
        });

        // 2. 単一王手: 王手駒の非玉捕獲
        Self::append_legal_non_king_moves_to(pos, us, checker_sq, out);

        // 3. 飛び道具による単一王手: 玉と王手駒の間の空きマスへの移動・合駒打ち
        if !is_slider {
            return;
        }

        let df = (checker_sq.file() as i8 - ksq.file() as i8).signum();
        let dr = (checker_sq.rank() as i8 - ksq.rank() as i8).signum();
        let mut cf = ksq.file() as i8 + df;
        let mut cr = ksq.rank() as i8 + dr;
        let end_f = checker_sq.file() as i8;
        let end_r = checker_sq.rank() as i8;

        let hand = pos.hand[us.index()];
        let has_any_hand = hand.iter().any(|&c| c > 0);
        let has_pawn_in_hand = hand[0] > 0;
        let mut pawn_files = [false; 9];
        let mut pawn_files_ready = false;
        let opp_king_sq = pos.king_sq[opp.index()];
        let fwd = us.forward_dir();

        while cf != end_f || cr != end_r {
            let sq = Square::new(cf as u8, cr as u8);
            // 盤上駒の遮断移動（ピン・成り規則検証済み）
            Self::append_legal_non_king_moves_to(pos, us, sq, out);

            // 持ち駒の合駒打ち
            if has_any_hand {
                if has_pawn_in_hand && !pawn_files_ready {
                    for idx in 0..81 {
                        if let Some(p) = pos.board[idx]
                            && p.color == us
                            && p.piece_type == PieceType::Pawn
                        {
                            pawn_files[Square::from_index(idx).file() as usize] = true;
                        }
                    }
                    pawn_files_ready = true;
                }

                for (h_idx, &pt) in PieceType::HAND_PIECES.iter().enumerate() {
                    if hand[h_idx] == 0 || Self::is_unpromoted_dead_rank(pt, sq, us) {
                        continue;
                    }
                    if pt == PieceType::Pawn {
                        if pawn_files[sq.file() as usize] {
                            continue;
                        }
                        // 合駒の歩打ちが同時に相手玉への王手となる場合は打ち歩詰めを判定
                        if opp_king_sq == sq.offset(0, fwd) {
                            pos.board[sq.index()] = Some(Piece::new(PieceType::Pawn, us));
                            let is_mate = Self::is_pawn_drop_mate(pos, opp, sq);
                            pos.board[sq.index()] = None;
                            if is_mate {
                                continue;
                            }
                        }
                    }
                    out.push(Move::drop(sq, pt));
                }
            }

            cf += df;
            cr += dr;
        }
    }

    /// 王手を回避する合法手のみを生成（王手がかかっている局面用）
    pub fn generate_evasions(pos: &mut Position) -> Vec<Move> {
        let mut evasions = Vec::with_capacity(32);
        Self::generate_evasions_into(pos, &mut evasions);
        evasions
    }

    /// 飛び道具による単一王手で、玉と王手駒の間の空きマスへ合法な合駒（盤上移動・駒打ち）が可能かを判定
    #[inline(never)]
    fn has_legal_interposition(
        pos: &mut Position,
        us: Color,
        opp: Color,
        ksq: Square,
        checker_sq: Square,
    ) -> bool {
        let df = (checker_sq.file() as i8 - ksq.file() as i8).signum();
        let dr = (checker_sq.rank() as i8 - ksq.rank() as i8).signum();
        let mut cf = ksq.file() as i8 + df;
        let mut cr = ksq.rank() as i8 + dr;
        let end_f = checker_sq.file() as i8;
        let end_r = checker_sq.rank() as i8;

        let hand = pos.hand[us.index()];
        let has_any_hand = hand.iter().any(|&c| c > 0);
        let mut pawn_files = [false; 9];
        let mut pawn_files_ready = false;
        let opp_king_sq = pos.king_sq[opp.index()];
        let fwd = us.forward_dir();

        while cf != end_f || cr != end_r {
            let sq = Square::new(cf as u8, cr as u8);

            if Self::has_legal_non_king_move_to(pos, us, sq) {
                return true;
            }

            if has_any_hand {
                for (h_idx, &pt) in PieceType::HAND_PIECES.iter().enumerate() {
                    if hand[h_idx] == 0 || Self::is_unpromoted_dead_rank(pt, sq, us) {
                        continue;
                    }
                    if pt != PieceType::Pawn {
                        return true;
                    }
                    if !pawn_files_ready {
                        for idx in 0..81 {
                            if let Some(p) = pos.board[idx]
                                && p.color == us
                                && p.piece_type == PieceType::Pawn
                            {
                                pawn_files[Square::from_index(idx).file() as usize] = true;
                            }
                        }
                        pawn_files_ready = true;
                    }
                    if pawn_files[sq.file() as usize] {
                        continue;
                    }
                    if opp_king_sq == sq.offset(0, fwd) {
                        pos.board[sq.index()] = Some(Piece::new(PieceType::Pawn, us));
                        let is_mate = Self::is_pawn_drop_mate(pos, opp, sq);
                        pos.board[sq.index()] = None;
                        if is_mate {
                            continue;
                        }
                    }
                    return true;
                }
            }

            cf += df;
            cr += dr;
        }
        false
    }

    /// 王手中の局面に対し、厳密な合法回避手が 1 手でも存在するかをゼロアロケーション・早期中断で判定する。
    /// `generate_evasions(pos).is_empty()` の否定と完全に一致する（二歩・行き所のない駒・打ち歩詰め合駒を含む）。
    #[inline(never)]
    pub fn has_any_legal_evasion(pos: &mut Position) -> bool {
        let us = pos.side_to_move;
        let opp = us.opposite();
        let Some(ksq) = pos.king_sq[us.index()] else {
            return !Self::generate_legal_moves(pos).is_empty();
        };

        let checkers = Self::find_checkers(pos, ksq, opp);
        let (checker_sq, is_slider) = match checkers {
            Checkers::None => {
                debug_assert!(false, "has_any_legal_evasion called on non-check position");
                return !Self::generate_legal_moves(pos).is_empty();
            }
            Checkers::Double => {
                return Self::for_each_safe_king_escape(pos, us, opp, ksq, |_| true);
            }
            Checkers::Single { sq, is_slider } => (sq, is_slider),
        };

        if Self::for_each_safe_king_escape(pos, us, opp, ksq, |_| true) {
            return true;
        }
        if Self::has_legal_non_king_move_to(pos, us, checker_sq) {
            return true;
        }
        if !is_slider {
            return false;
        }
        Self::has_legal_interposition(pos, us, opp, ksq, checker_sq)
    }

    /// 駒打ちによる単一王手（`to` は空きマス・`ctx.us` は非王手・`pt != Pawn`）が即詰みか判定
    #[inline(never)]
    fn is_drop_checkmate(
        pos: &mut Position,
        ctx: MateCtx,
        to: Square,
        pt: PieceType,
        is_slider: bool,
        adjacent: bool,
    ) -> bool {
        if adjacent && !pos.attacks_to(to, ctx.us) {
            return false;
        }
        pos.board[to.index()] = Some(Piece::new(pt, ctx.us));
        let mate = !Self::for_each_safe_king_escape(pos, ctx.opp, ctx.us, ctx.opp_ksq, |_| true)
            && !Self::has_legal_non_king_move_to(pos, ctx.opp, to)
            && (!is_slider
                || !Self::has_legal_interposition(pos, ctx.opp, ctx.us, ctx.opp_ksq, to));
        pos.board[to.index()] = None;
        mate
    }

    /// 盤上移動 `from -> to`（成否確定済み）が合法かつ即詰みかを一時盤面スワップで判定
    #[inline(never)]
    fn is_board_move_mate(
        pos: &mut Position,
        ctx: MateCtx,
        from: Square,
        to: Square,
        placed_pt: PieceType,
        may_discover: bool,
        adjacent: bool,
    ) -> bool {
        let orig_from = pos.board[from.index()];
        let orig_to = pos.board[to.index()];
        let is_king = placed_pt == PieceType::King;
        let orig_ksq = pos.king_sq[ctx.us.index()];
        pos.board[from.index()] = None;
        pos.board[to.index()] = Some(Piece::new(placed_pt, ctx.us));
        if is_king {
            pos.king_sq[ctx.us.index()] = Some(to);
        }

        let prev_side = pos.side_to_move;
        pos.side_to_move = ctx.opp;
        let mut mate = false;
        let need_self_check = is_king
            || orig_ksq.is_none_or(|uk| {
                let df = from.file() as i8 - uk.file() as i8;
                let dr = from.rank() as i8 - uk.rank() as i8;
                df == 0 || dr == 0 || df.abs() == dr.abs()
            });
        if !need_self_check || !pos.is_in_check(ctx.us) {
            let unguarded_adjacent = adjacent && !may_discover && !pos.attacks_to(to, ctx.us);
            if !unguarded_adjacent && pos.is_in_check(ctx.opp) {
                mate = !Self::has_any_legal_evasion(pos);
            }
        }
        pos.side_to_move = prev_side;
        if is_king {
            pos.king_sq[ctx.us.index()] = orig_ksq;
        }
        pos.board[from.index()] = orig_from;
        pos.board[to.index()] = orig_to;
        mate
    }

    /// `to` への直接王手盤上移動（成り・不成り）のいずれかが即詰みかを検査
    #[inline(never)]
    fn has_direct_board_mate_to(
        pos: &mut Position,
        ctx: MateCtx,
        to: Square,
        adjacent: bool,
    ) -> bool {
        Self::for_each_attacker(pos, to, ctx.us, false, |pos, from, pt, _| {
            if pt.can_promote() && (from.is_promoted_zone(ctx.us) || to.is_promoted_zone(ctx.us)) {
                let promo = pt.promote().unwrap_or(pt);
                if Self::may_direct_check_at(to, promo, ctx.opp_ksq, ctx.fwd)
                    && Self::is_board_move_mate(pos, ctx, from, to, promo, false, adjacent)
                {
                    return true;
                }
            }
            if !Self::is_unpromoted_dead_rank(pt, to, ctx.us)
                && Self::may_direct_check_at(to, pt, ctx.opp_ksq, ctx.fwd)
                && Self::is_board_move_mate(pos, ctx, from, to, pt, false, adjacent)
            {
                return true;
            }
            false
        })
    }

    /// 開き王手候補の 1 駒 (`from`) からの全移動（成り・不成り）が即詰みになるかを検査
    #[inline(never)]
    fn try_discovered_piece_mate(pos: &mut Position, ctx: MateCtx, from: Square) -> bool {
        let Some(piece) = pos.board[from.index()] else {
            return false;
        };
        let pt = piece.piece_type;
        let try_to = |pos: &mut Position, to: Square| -> bool {
            if let Some(target_p) = pos.board[to.index()]
                && target_p.color == ctx.us
            {
                return false;
            }
            let adjacent = (to.file() as i8 - ctx.opp_ksq.file() as i8).abs() <= 1
                && (to.rank() as i8 - ctx.opp_ksq.rank() as i8).abs() <= 1;
            if pt.can_promote() && (from.is_promoted_zone(ctx.us) || to.is_promoted_zone(ctx.us)) {
                let promo = pt.promote().unwrap_or(pt);
                if Self::is_board_move_mate(pos, ctx, from, to, promo, true, adjacent) {
                    return true;
                }
            }
            if !Self::is_unpromoted_dead_rank(pt, to, ctx.us)
                && Self::is_board_move_mate(pos, ctx, from, to, pt, true, adjacent)
            {
                return true;
            }
            false
        };
        let try_rays = |pos: &mut Position, dirs: &[(i8, i8)]| -> bool {
            for &(df, dr) in dirs {
                let mut cf = from.file() as i8 + df;
                let mut cr = from.rank() as i8 + dr;
                while (0..9).contains(&cf) && (0..9).contains(&cr) {
                    let to = Square::new(cf as u8, cr as u8);
                    let occupied = pos.board[to.index()].is_some();
                    if try_to(pos, to) {
                        return true;
                    }
                    if occupied {
                        break;
                    }
                    cf += df;
                    cr += dr;
                }
            }
            false
        };

        match pt {
            PieceType::Pawn => from.offset(0, ctx.fwd).is_some_and(|to| try_to(pos, to)),
            PieceType::Lance => try_rays(pos, &[(0, ctx.fwd)]),
            PieceType::Knight => [-1, 1].into_iter().any(|df| {
                from.offset(df, 2 * ctx.fwd)
                    .is_some_and(|to| try_to(pos, to))
            }),
            PieceType::Silver => {
                from.offset(0, ctx.fwd).is_some_and(|to| try_to(pos, to))
                    || DIAGONAL_DIRS
                        .into_iter()
                        .any(|(df, dr)| from.offset(df, dr).is_some_and(|to| try_to(pos, to)))
            }
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => {
                ORTHOGONAL_DIRS
                    .into_iter()
                    .any(|(df, dr)| from.offset(df, dr).is_some_and(|to| try_to(pos, to)))
                    || [-1, 1]
                        .into_iter()
                        .any(|df| from.offset(df, ctx.fwd).is_some_and(|to| try_to(pos, to)))
            }
            PieceType::King => KING_DIRS
                .into_iter()
                .any(|(df, dr)| from.offset(df, dr).is_some_and(|to| try_to(pos, to))),
            PieceType::Bishop => try_rays(pos, &DIAGONAL_DIRS),
            PieceType::Horse => {
                try_rays(pos, &DIAGONAL_DIRS)
                    || ORTHOGONAL_DIRS
                        .into_iter()
                        .any(|(df, dr)| from.offset(df, dr).is_some_and(|to| try_to(pos, to)))
            }
            PieceType::Rook => try_rays(pos, &ORTHOGONAL_DIRS),
            PieceType::Dragon => {
                try_rays(pos, &ORTHOGONAL_DIRS)
                    || DIAGONAL_DIRS
                        .into_iter()
                        .any(|(df, dr)| from.offset(df, dr).is_some_and(|to| try_to(pos, to)))
            }
        }
    }

    /// 距離 >= 2 のレイ上のマス `to` へ、`ctx.us` の飛び道具（直交: 飛/竜、前方向: 香、斜め: 角/馬）による
    /// 直接王手が即詰みになるかを最小のレイ走査のみで検査する（歩/桂/銀/金/玉のチェックを完全省略）。
    #[inline(never)]
    fn has_direct_slider_mate_to(
        pos: &mut Position,
        ctx: MateCtx,
        to: Square,
        is_ortho: bool,
        is_lance_dir: bool,
    ) -> bool {
        let tf = to.file() as i8;
        let tr = to.rank() as i8;
        let dirs = if is_ortho {
            &ORTHOGONAL_DIRS
        } else {
            &DIAGONAL_DIRS
        };

        for &(df, dr) in dirs {
            let mut cf = tf + df;
            let mut cr = tr + dr;
            while (cf as u8) < 9 && (cr as u8) < 9 {
                let from_idx = (cf * 9 + cr) as usize;
                if let Some(p) = pos.board[from_idx] {
                    if p.color == ctx.us {
                        let pt = p.piece_type;
                        let matches = if is_ortho {
                            pt == PieceType::Rook || pt == PieceType::Dragon
                        } else {
                            pt == PieceType::Bishop || pt == PieceType::Horse
                        };
                        if matches {
                            let from = Square::from_index(from_idx);
                            if Self::is_board_move_mate(pos, ctx, from, to, pt, false, false) {
                                return true;
                            }
                            if pt.can_promote()
                                && (from.is_promoted_zone(ctx.us) || to.is_promoted_zone(ctx.us))
                                && Self::is_board_move_mate(
                                    pos,
                                    ctx,
                                    from,
                                    to,
                                    pt.promote().unwrap_or(pt),
                                    false,
                                    false,
                                )
                            {
                                return true;
                            }
                        }
                    }
                    break;
                }
                cf += df;
                cr += dr;
            }
        }

        if is_lance_dir {
            let inv_fwd = -ctx.fwd;
            let mut cr = tr + inv_fwd;
            while (cr as u8) < 9 {
                let from_idx = (tf * 9 + cr) as usize;
                if let Some(p) = pos.board[from_idx] {
                    if p.color == ctx.us && p.piece_type == PieceType::Lance {
                        let from = Square::from_index(from_idx);
                        if !Self::is_unpromoted_dead_rank(PieceType::Lance, to, ctx.us)
                            && Self::is_board_move_mate(
                                pos,
                                ctx,
                                from,
                                to,
                                PieceType::Lance,
                                false,
                                false,
                            )
                        {
                            return true;
                        }
                    }
                    break;
                }
                cr += inv_fwd;
            }
        }

        false
    }

    #[inline]
    fn has_direct_mate_on_ray_sq(
        pos: &mut Position,
        ctx: MateCtx,
        sq: Square,
        dist: i8,
        is_ortho: bool,
        is_lance_dir: bool,
        check_distant_slider_moves: bool,
    ) -> bool {
        if dist == 1 {
            Self::has_direct_board_mate_to(pos, ctx, sq, true)
        } else if check_distant_slider_moves {
            Self::has_direct_slider_mate_to(pos, ctx, sq, is_ortho, is_lance_dir)
        } else {
            false
        }
    }

    /// 相手玉 `ctx.opp_ksq` の隣接 8 マスについて、`KING_DIRS` 順の「空または味方駒で、かつ `ctx.us` から利いていないマス」マスクを返す。
    /// 駒打ちは味方駒を移動させないため、新たな利きを開かず、単一駒の利き範囲外のビットが残っていれば即不詰と判定できる。
    /// 6 マス以上空いていれば 1 マスの駒打ちでは絶対に覆えないため早期リターンする。
    #[inline]
    fn compute_unattacked_escape_mask(pos: &mut Position, ctx: MateCtx) -> u8 {
        let mut mask = 0u8;
        let mut count = 0u8;
        let kf = ctx.opp_ksq.file() as i8;
        let kr = ctx.opp_ksq.rank() as i8;
        for (i, &(df, dr)) in KING_DIRS.iter().enumerate() {
            let nf = kf + df;
            let nr = kr + dr;
            if (nf as u8) >= 9 || (nr as u8) >= 9 {
                continue;
            }
            let nsq = Square::from_index((nf * 9 + nr) as usize);
            if let Some(p) = pos.board[nsq.index()]
                && p.color == ctx.opp
            {
                continue;
            }
            if !pos.attacks_to(nsq, ctx.us) {
                mask |= 1u8 << i;
                count += 1;
                if count >= 6 {
                    return mask;
                }
            }
        }
        mask
    }

    /// 非王手局面に 1 手詰め（合法な駒打ち・盤上移動・開き王手・成り王手、打ち歩詰め・ピン除外）が存在するかを
    /// 81 マス全走査・`discovered_mask`・ヒープ確保・Zobrist 更新なしで判定する。
    /// `check_distant_slider_moves = true` で完全一致、`false` で距離 >= 2 の飛び道具盤上移動直接王手を省略する。
    #[inline(never)]
    pub fn has_mate_1ply(pos: &mut Position, check_distant_slider_moves: bool) -> bool {
        let us = pos.side_to_move;
        let opp = us.opposite();
        debug_assert!(!pos.is_in_check(us));
        let Some(opp_ksq) = pos.king_sq[opp.index()] else {
            return false;
        };

        let fwd = us.forward_dir();
        let ctx = MateCtx {
            us,
            opp,
            opp_ksq,
            fwd,
        };
        let inv_fwd = -fwd;
        let kf = opp_ksq.file() as i8;
        let kr = opp_ksq.rank() as i8;
        let hand = pos.hand[us.index()];
        let opp_hand = pos.hand[opp.index()];
        let opp_can_always_interpose = (opp_hand[3] | opp_hand[4] | opp_hand[5] | opp_hand[6]) != 0;
        let has_adj_drop_hand = (hand[1] | hand[3] | hand[4] | hand[5] | hand[6]) != 0;
        let has_distant_drop_hand = !opp_can_always_interpose && (hand[1] | hand[5] | hand[6]) != 0;
        let has_any_non_pawn_drop = has_adj_drop_hand || hand[2] > 0;

        // 駒打ちの事前枝刈り用マスク（1 マスの駒打ちは最大 5 隣接マスしか覆えず、開き利きも生じない）
        let unattacked_mask = if has_any_non_pawn_drop {
            Self::compute_unattacked_escape_mask(pos, ctx)
        } else {
            0xFF
        };
        let unattacked_count = if has_any_non_pawn_drop {
            unattacked_mask.count_ones()
        } else {
            0
        };

        // 1. 桂打ち（隣接外のため、相手玉に安全な逃れマスが 1 つでもあれば即不詰）
        if hand[2] > 0 && unattacked_mask == 0 {
            for df in [-1, 1] {
                let nf = kf + df;
                let nr = kr + 2 * inv_fwd;
                if (nf as u8) < 9 && (nr as u8) < 9 {
                    let to = Square::from_index((nf * 9 + nr) as usize);
                    if pos.board[to.index()].is_none()
                        && !Self::is_unpromoted_dead_rank(PieceType::Knight, to, us)
                        && Self::is_drop_checkmate(pos, ctx, to, PieceType::Knight, false, false)
                    {
                        return true;
                    }
                }
            }
        }

        // 2. 桂の直接王手（隣接外 2 マス）
        for df in [-1, 1] {
            let tf = kf + df;
            let tr = kr + 2 * inv_fwd;
            if (tf as u8) >= 9 || (tr as u8) >= 9 {
                continue;
            }
            let to = Square::from_index((tf * 9 + tr) as usize);
            if Self::is_unpromoted_dead_rank(PieceType::Knight, to, us) {
                continue;
            }
            if let Some(p) = pos.board[to.index()]
                && p.color == us
            {
                continue;
            }
            let fr = tr + 2 * inv_fwd;
            if (fr as u8) >= 9 {
                continue;
            }
            for kdf in [-1, 1] {
                let ff = tf + kdf;
                if (ff as u8) >= 9 {
                    continue;
                }
                let from_idx = (ff * 9 + fr) as usize;
                if let Some(p) = pos.board[from_idx]
                    && p.color == us
                    && p.piece_type == PieceType::Knight
                    && Self::is_board_move_mate(
                        pos,
                        ctx,
                        Square::from_index(from_idx),
                        to,
                        PieceType::Knight,
                        false,
                        false,
                    )
                {
                    return true;
                }
            }
        }

        // Precomputed KING_DIRS ray masks (computed at compile time from KING_DIRS)
        const OPP_DIR_BIT: [u8; 8] = {
            let mut tbl = [0u8; 8];
            let mut i = 0;
            while i < 8 {
                let (df, dr) = KING_DIRS[i];
                let mut j = 0;
                while j < 8 {
                    if KING_DIRS[j].0 == -df && KING_DIRS[j].1 == -dr {
                        tbl[i] = 1u8 << j;
                        break;
                    }
                    j += 1;
                }
                i += 1;
            }
            tbl
        };
        const ADJ_COVER_MASK: [u8; 8] = {
            let mut tbl = [0u8; 8];
            let mut i = 0;
            while i < 8 {
                let (df, dr) = KING_DIRS[i];
                let mut mask = 0u8;
                let mut j = 0;
                while j < 8 {
                    let (ndf, ndr) = KING_DIRS[j];
                    let ddf = (ndf - df).abs();
                    let ddr = (ndr - dr).abs();
                    if ndf == df || ndr == dr || ddf == ddr || (ddf <= 1 && ddr <= 1) {
                        mask |= 1u8 << j;
                    }
                    j += 1;
                }
                tbl[i] = mask;
                i += 1;
            }
            tbl
        };

        // 隣接マス `dir_idx` に置いた駒（飛/角/金/銀/香）が覆い得る `KING_DIRS` ビットマスク（幾何学上厳密な上限）
        let check_adj_drops = has_adj_drop_hand && unattacked_count <= 5;
        // 3. 相手玉中心の 8 レイを 1 パスで走査（隣接打ち＋遠隔打ち＋直接盤上移動＋開き王手）
        for (dir_idx, &(df, dr)) in KING_DIRS.iter().enumerate() {
            let is_ortho = df == 0 || dr == 0;
            let is_lance_dir = df == 0 && dr == inv_fwd;
            let mut cf = kf + df;
            let mut cr = kr + dr;
            let mut dist = 1i8;
            let mut first_blocker: Option<Square> = None;

            // 遠隔飛び道具（dist >= 2）は自身のレイ方向（dir と -dir）の 2 隣接マス以外を覆えない
            let ray_cover_mask = (1u8 << dir_idx) | OPP_DIR_BIT[dir_idx];
            let ray_drop_possible =
                has_distant_drop_hand && (unattacked_mask & !ray_cover_mask) == 0;

            while (cf as u8) < 9 && (cr as u8) < 9 {
                let sq = Square::from_index((cf * 9 + cr) as usize);
                let cell = pos.board[sq.index()];
                if first_blocker.is_none() {
                    if let Some(p) = cell {
                        first_blocker = Some(sq);
                        if p.color == opp {
                            if Self::has_direct_mate_on_ray_sq(
                                pos,
                                ctx,
                                sq,
                                dist,
                                is_ortho,
                                is_lance_dir,
                                check_distant_slider_moves,
                            ) {
                                return true;
                            }
                            break;
                        }
                    } else {
                        if dist == 1 && check_adj_drops {
                            if (unattacked_mask & !ADJ_COVER_MASK[dir_idx]) == 0 {
                                let adj_candidates = [
                                    (4, is_ortho || dr == inv_fwd, PieceType::Gold),
                                    (3, !is_ortho || is_lance_dir, PieceType::Silver),
                                    (6, is_ortho, PieceType::Rook),
                                    (5, !is_ortho, PieceType::Bishop),
                                    (
                                        1,
                                        is_lance_dir
                                            && !Self::is_unpromoted_dead_rank(
                                                PieceType::Lance,
                                                sq,
                                                us,
                                            ),
                                        PieceType::Lance,
                                    ),
                                ];
                                for (h_idx, ok, pt) in adj_candidates {
                                    if ok
                                        && hand[h_idx] > 0
                                        && Self::is_drop_checkmate(pos, ctx, sq, pt, false, true)
                                    {
                                        return true;
                                    }
                                }
                            }
                        } else if dist >= 2 && ray_drop_possible {
                            let distant_candidates = [
                                (6, is_ortho, PieceType::Rook),
                                (
                                    1,
                                    is_lance_dir
                                        && !Self::is_unpromoted_dead_rank(PieceType::Lance, sq, us),
                                    PieceType::Lance,
                                ),
                                (5, !is_ortho, PieceType::Bishop),
                            ];
                            for (h_idx, ok, pt) in distant_candidates {
                                if ok
                                    && hand[h_idx] > 0
                                    && Self::is_drop_checkmate(pos, ctx, sq, pt, true, false)
                                {
                                    return true;
                                }
                            }
                        }
                        if Self::has_direct_mate_on_ray_sq(
                            pos,
                            ctx,
                            sq,
                            dist,
                            is_ortho,
                            is_lance_dir,
                            check_distant_slider_moves,
                        ) {
                            return true;
                        }
                    }
                } else if let Some(p) = cell {
                    let is_slider = p.color == us
                        && if is_ortho {
                            p.piece_type == PieceType::Rook
                                || p.piece_type == PieceType::Dragon
                                || (is_lance_dir && p.piece_type == PieceType::Lance)
                        } else {
                            p.piece_type == PieceType::Bishop || p.piece_type == PieceType::Horse
                        };
                    if is_slider
                        && let Some(blocker_sq) = first_blocker
                        && Self::try_discovered_piece_mate(pos, ctx, blocker_sq)
                    {
                        return true;
                    }
                    break;
                }
                cf += df;
                cr += dr;
                dist += 1;
            }
        }

        false
    }

    /// 移動後の駒種 `placed_pt` が `to` から相手玉 `opp_ksq` へ直接王手を与え得るかを幾何学的に厳密判定
    /// （飛び道具の遮断は後段の `is_in_check` で確認する）
    #[inline(always)]
    fn may_direct_check_at(to: Square, placed_pt: PieceType, opp_ksq: Square, fwd: i8) -> bool {
        let df = (opp_ksq.file() as i8 - to.file() as i8).abs();
        let dr_to_king = opp_ksq.rank() as i8 - to.rank() as i8;
        let dr = dr_to_king.abs();

        match placed_pt {
            PieceType::Pawn => df == 0 && dr_to_king == fwd,
            PieceType::Knight => df == 1 && dr_to_king == 2 * fwd,
            PieceType::Lance => df == 0 && dr_to_king * fwd > 0,
            PieceType::Silver => (df == 0 && dr_to_king == fwd) || (df == 1 && dr == 1),
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => (df + dr == 1) || (df == 1 && dr_to_king == fwd),
            PieceType::King => false,
            PieceType::Rook => df == 0 || dr == 0,
            PieceType::Bishop => df == dr,
            PieceType::Dragon => df == 0 || dr == 0 || (df <= 1 && dr <= 1),
            PieceType::Horse => df == dr || (df <= 1 && dr <= 1),
        }
    }

    /// 相手玉 `opp_ksq` から 8 方向レイを走査し、移動すると開き王手になり得る自軍の遮断駒マスクを構築
    fn compute_discovered_check_mask(
        pos: &Position,
        opp_ksq: Square,
        us: Color,
        fwd: i8,
    ) -> [bool; 81] {
        let mut mask = [false; 81];
        let kf = opp_ksq.file() as i8;
        let kr = opp_ksq.rank() as i8;

        for (df, dr) in KING_DIRS {
            let is_ortho = df == 0 || dr == 0;
            let is_lance_dir = df == 0 && dr == -fwd;
            let mut cf = kf + df;
            let mut cr = kr + dr;
            let mut blocker: Option<Square> = None;

            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let sq = Square::new(cf as u8, cr as u8);
                if let Some(p) = pos.board[sq.index()] {
                    if let Some(blocker_sq) = blocker {
                        if p.color == us {
                            let is_slider = if is_ortho {
                                p.piece_type == PieceType::Rook
                                    || p.piece_type == PieceType::Dragon
                                    || (is_lance_dir && p.piece_type == PieceType::Lance)
                            } else {
                                p.piece_type == PieceType::Bishop
                                    || p.piece_type == PieceType::Horse
                            };
                            if is_slider {
                                mask[blocker_sq.index()] = true;
                            }
                        }
                        break;
                    } else if p.color == us {
                        blocker = Some(sq);
                    } else {
                        break;
                    }
                }
                cf += df;
                cr += dr;
            }
        }

        mask
    }

    /// 盤上移動 `mv` が直接または開き王手候補なら、一時盤面更新で厳密な王手・合法性を検証して追記
    /// （`do_move` と同等の盤面・玉位置更新を行い Zobrist・履歴更新を省く）
    #[inline]
    fn try_push_check_board_move(
        pos: &mut Position,
        ctx: CheckGenCtx,
        mv: Move,
        pt: PieceType,
        may_discover: bool,
        out: &mut Vec<Move>,
    ) {
        let from = mv.from().expect("board move must have from square");
        let to = mv.to();
        let placed_pt = if mv.is_promote() {
            pt.promote().unwrap_or(pt)
        } else {
            pt
        };
        if !may_discover && !Self::may_direct_check_at(to, placed_pt, ctx.opp_ksq, ctx.fwd) {
            return;
        }

        let orig_from = pos.board[from.index()];
        let orig_to = pos.board[to.index()];
        let prev_king = pos.king_sq[ctx.us.index()];
        pos.board[from.index()] = None;
        pos.board[to.index()] = Some(Piece::new(placed_pt, ctx.us));
        if pt == PieceType::King {
            pos.king_sq[ctx.us.index()] = Some(to);
        }

        let is_legal_check = pos.is_in_check(ctx.opp) && !pos.is_in_check(ctx.us);

        pos.board[from.index()] = orig_from;
        pos.board[to.index()] = orig_to;
        if pt == PieceType::King {
            pos.king_sq[ctx.us.index()] = prev_king;
        }

        if is_legal_check {
            out.push(mv);
        }
    }

    /// 駒打ちによる厳密な合法王手を `opp_ksq` 相対の幾何学的ターゲットマス・無遮断レイ上のみへ生成
    fn generate_check_drops_into(
        pos: &mut Position,
        us: Color,
        opp: Color,
        opp_ksq: Square,
        us_in_check: bool,
        out: &mut Vec<Move>,
    ) {
        let hand = pos.hand[us.index()];
        if hand.iter().all(|&c| c == 0) {
            return;
        }

        let fwd = us.forward_dir();
        let inv_fwd = -fwd;
        let kf = opp_ksq.file() as i8;
        let kr = opp_ksq.rank() as i8;

        let try_push_drop = |pos: &mut Position, to: Square, pt: PieceType, out: &mut Vec<Move>| {
            if pos.board[to.index()].is_some() || Self::is_unpromoted_dead_rank(pt, to, us) {
                return;
            }
            if !us_in_check && pt != PieceType::Pawn {
                out.push(Move::drop(to, pt));
                return;
            }
            pos.board[to.index()] = Some(Piece::new(pt, us));
            let ok = (!us_in_check || !pos.is_in_check(us))
                && (pt != PieceType::Pawn || !Self::is_pawn_drop_mate(pos, opp, to));
            pos.board[to.index()] = None;
            if ok {
                out.push(Move::drop(to, pt));
            }
        };

        // 歩 (hand[0])
        if hand[0] > 0
            && let Some(to) = opp_ksq.offset(0, inv_fwd)
            && pos.board[to.index()].is_none()
            && !Self::is_unpromoted_dead_rank(PieceType::Pawn, to, us)
        {
            let file_start = (to.file() as usize) * 9;
            let has_pawn_on_file = pos.board[file_start..file_start + 9].iter().any(
                |cell| matches!(cell, Some(p) if p.color == us && p.piece_type == PieceType::Pawn),
            );
            if !has_pawn_on_file {
                try_push_drop(pos, to, PieceType::Pawn, out);
            }
        }

        // 香 (hand[1]) - 無遮断レイ
        if hand[1] > 0 {
            let mut cr = kr + inv_fwd;
            while (0..9).contains(&cr) {
                let to = Square::new(kf as u8, cr as u8);
                if pos.board[to.index()].is_some() {
                    break;
                }
                try_push_drop(pos, to, PieceType::Lance, out);
                cr += inv_fwd;
            }
        }

        // 桂 (hand[2])
        if hand[2] > 0 {
            for df in [-1, 1] {
                if let Some(to) = opp_ksq.offset(df, 2 * inv_fwd) {
                    try_push_drop(pos, to, PieceType::Knight, out);
                }
            }
        }

        // 銀 (hand[3])
        if hand[3] > 0 {
            if let Some(to) = opp_ksq.offset(0, inv_fwd) {
                try_push_drop(pos, to, PieceType::Silver, out);
            }
            for (df, dr) in DIAGONAL_DIRS {
                if let Some(to) = opp_ksq.offset(df, dr) {
                    try_push_drop(pos, to, PieceType::Silver, out);
                }
            }
        }

        // 金 (hand[4])
        if hand[4] > 0 {
            let gold_dirs = [
                (0, 1),
                (0, -1),
                (1, 0),
                (-1, 0),
                (-1, inv_fwd),
                (1, inv_fwd),
            ];
            for (df, dr) in gold_dirs {
                if let Some(to) = opp_ksq.offset(df, dr) {
                    try_push_drop(pos, to, PieceType::Gold, out);
                }
            }
        }

        // 角 (hand[5]) - 無遮断斜め 4 レイ
        if hand[5] > 0 {
            for (df, dr) in DIAGONAL_DIRS {
                let mut cf = kf + df;
                let mut cr = kr + dr;
                while (0..9).contains(&cf) && (0..9).contains(&cr) {
                    let to = Square::new(cf as u8, cr as u8);
                    if pos.board[to.index()].is_some() {
                        break;
                    }
                    try_push_drop(pos, to, PieceType::Bishop, out);
                    cf += df;
                    cr += dr;
                }
            }
        }

        // 飛 (hand[6]) - 無遮断直交 4 レイ
        if hand[6] > 0 {
            for (df, dr) in ORTHOGONAL_DIRS {
                let mut cf = kf + df;
                let mut cr = kr + dr;
                while (0..9).contains(&cf) && (0..9).contains(&cr) {
                    let to = Square::new(cf as u8, cr as u8);
                    if pos.board[to.index()].is_some() {
                        break;
                    }
                    try_push_drop(pos, to, PieceType::Rook, out);
                    cf += df;
                    cr += dr;
                }
            }
        }
    }

    /// 盤上移動による直接・開き王手を幾何学プレフィルタ後に検証して追記
    fn generate_check_board_moves_into(pos: &mut Position, ctx: CheckGenCtx, out: &mut Vec<Move>) {
        let us = ctx.us;
        let discovered_mask =
            Self::compute_discovered_check_mask(pos, ctx.opp_ksq, ctx.us, ctx.fwd);

        let try_dest = |pos: &mut Position,
                        from: Square,
                        to: Square,
                        pt: PieceType,
                        may_discover: bool,
                        out: &mut Vec<Move>| {
            if let Some(target_p) = pos.board[to.index()]
                && target_p.color == us
            {
                return;
            }
            let must_promote = Self::is_unpromoted_dead_rank(pt, to, us);
            if must_promote {
                Self::try_push_check_board_move(
                    pos,
                    ctx,
                    Move::normal(from, to, true),
                    pt,
                    may_discover,
                    out,
                );
            } else {
                if pt.can_promote() && (from.is_promoted_zone(us) || to.is_promoted_zone(us)) {
                    Self::try_push_check_board_move(
                        pos,
                        ctx,
                        Move::normal(from, to, true),
                        pt,
                        may_discover,
                        out,
                    );
                }
                Self::try_push_check_board_move(
                    pos,
                    ctx,
                    Move::normal(from, to, false),
                    pt,
                    may_discover,
                    out,
                );
            }
        };

        let try_rays = |pos: &mut Position,
                        from: Square,
                        dirs: &[(i8, i8)],
                        pt: PieceType,
                        may_discover: bool,
                        out: &mut Vec<Move>| {
            for &(df, dr) in dirs {
                let mut cf = from.file() as i8 + df;
                let mut cr = from.rank() as i8 + dr;
                while (0..9).contains(&cf) && (0..9).contains(&cr) {
                    let to = Square::new(cf as u8, cr as u8);
                    let occupied = pos.board[to.index()].is_some();
                    try_dest(pos, from, to, pt, may_discover, out);
                    if occupied {
                        break;
                    }
                    cf += df;
                    cr += dr;
                }
            }
        };

        let fwd = ctx.fwd;
        for (sq_idx, &may_discover) in discovered_mask.iter().enumerate() {
            let Some(piece) = pos.board[sq_idx] else {
                continue;
            };
            if piece.color != us {
                continue;
            }
            let from = Square::from_index(sq_idx);
            let pt = piece.piece_type;

            match pt {
                PieceType::Pawn => {
                    if let Some(to) = from.offset(0, fwd) {
                        try_dest(pos, from, to, pt, may_discover, out);
                    }
                }
                PieceType::Lance => {
                    try_rays(pos, from, &[(0, fwd)], pt, may_discover, out);
                }
                PieceType::Knight => {
                    for df in [-1, 1] {
                        if let Some(to) = from.offset(df, fwd * 2) {
                            try_dest(pos, from, to, pt, may_discover, out);
                        }
                    }
                }
                PieceType::Silver => {
                    if let Some(to) = from.offset(0, fwd) {
                        try_dest(pos, from, to, pt, may_discover, out);
                    }
                    for (df, dr) in DIAGONAL_DIRS {
                        if let Some(to) = from.offset(df, dr) {
                            try_dest(pos, from, to, pt, may_discover, out);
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
                            try_dest(pos, from, to, pt, may_discover, out);
                        }
                    }
                    for &df in &[-1, 1] {
                        if let Some(to) = from.offset(df, fwd) {
                            try_dest(pos, from, to, pt, may_discover, out);
                        }
                    }
                }
                PieceType::King => {
                    // 玉移動は直接王手にならず、開き王手候補時のみ検査
                    if may_discover {
                        for (df, dr) in KING_DIRS {
                            if let Some(to) = from.offset(df, dr) {
                                try_dest(pos, from, to, pt, true, out);
                            }
                        }
                    }
                }
                PieceType::Bishop => {
                    try_rays(pos, from, &DIAGONAL_DIRS, pt, may_discover, out);
                }
                PieceType::Horse => {
                    try_rays(pos, from, &DIAGONAL_DIRS, pt, may_discover, out);
                    for (df, dr) in ORTHOGONAL_DIRS {
                        if let Some(to) = from.offset(df, dr) {
                            try_dest(pos, from, to, pt, may_discover, out);
                        }
                    }
                }
                PieceType::Rook => {
                    try_rays(pos, from, &ORTHOGONAL_DIRS, pt, may_discover, out);
                }
                PieceType::Dragon => {
                    try_rays(pos, from, &ORTHOGONAL_DIRS, pt, may_discover, out);
                    for (df, dr) in DIAGONAL_DIRS {
                        if let Some(to) = from.offset(df, dr) {
                            try_dest(pos, from, to, pt, may_discover, out);
                        }
                    }
                }
            }
        }
    }

    /// 王手となる厳密な合法手のみを呼び出し元バッファ `out` へ生成（クリア後に格納、詰み探索用）
    pub fn generate_checks_into(pos: &mut Position, out: &mut Vec<Move>) {
        out.clear();
        let us = pos.side_to_move;
        let opp = us.opposite();
        let Some(opp_ksq) = pos.king_sq[opp.index()] else {
            return;
        };
        let us_in_check = pos.is_in_check(us);
        let ctx = CheckGenCtx {
            us,
            opp,
            opp_ksq,
            fwd: us.forward_dir(),
        };

        Self::generate_check_board_moves_into(pos, ctx, out);
        Self::generate_check_drops_into(pos, us, opp, opp_ksq, us_in_check, out);
    }

    /// 王手となる合法手のみを生成（詰み探索用）
    pub fn generate_checks(pos: &mut Position) -> Vec<Move> {
        let mut checks = Vec::with_capacity(32);
        Self::generate_checks_into(pos, &mut checks);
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

    fn evasion_test_sfens() -> Vec<&'static str> {
        vec![
            // Single orthogonal Rook check (Black), x-ray through king (5g..5i), pinned Gold (4f by 1f rook),
            // ProPawn (+P) on file 5 (must NOT trigger nifu), all 7 hand pieces
            "4k4/4r4/9/9/9/4KG2r/4+P4/9/9 b PLNSGBR 1",
            // Single orthogonal Rook check on rank 1 (Black dead rank for Pawn/Lance/Knight drops) + unpromoted Pawn nifu on file 3
            "4K2r1/9/9/9/9/9/6P2/9/4k4 b PLNSGBR 1",
            // Single orthogonal Rook check on rank 9 (White dead rank for pawn/lance/knight drops) + unpromoted pawn nifu on file 3
            "4K4/9/6p2/9/9/9/9/9/4k2R1 w plnsgbr 2",
            // Single diagonal Bishop check (White), mandatory Knight capture promotion (3f->2h+), all 7 hand pieces
            "8K/9/9/9/4k4/6n2/9/7B1/9 w plnsgbr 2",
            // Single Lance check (Black), interpositions on rank b (Knight dead rank), unpromoted Pawn on file 5 blocks nifu
            "4l3k/9/4K4/9/9/9/4P4/9/9 b PLNSGBR 1",
            // Single Lance check (White), interpositions on rank h (knight dead rank), +p on file 5 allows pawn drop
            "9/9/4+p4/9/9/9/4k4/9/4L3K w plnsgbr 2",
            // Pawn-drop mate (`打ち歩詰め`) via interposition!
            // Black drops P*5d to block 4c bishop check to 6e king, checking 5c king with no escapes (4c bishop pinned by 1c R).
            "9/3ggg3/3nkb2R/3n1n3/3K5/9/9/9/9 b P 1",
            // Double check (Black): 5a rook + 4c knight -> king-only evasions despite capture/interposition/hand pieces
            "4r3k/9/5n3/9/4K4/4G4/9/9/9 b PLNSGBR 1",
            // Double check (White): 5i rook + 4g knight -> king-only evasions
            "9/9/9/4G4/4k4/9/5N3/9/4R3K w plnsgbr 2",
            // Single checks by Dragon (diagonal 1-step), Horse (orthogonal 1-step), Silver, Gold, Knight, Pawn
            "4k4/9/9/3+r5/4K4/9/9/9/9 b PGS 1",
            "4k4/9/9/4+b4/4K4/9/9/9/9 b PGS 1",
            "4k4/9/9/4s4/4K4/9/9/9/9 b PGS 1",
            "4k4/9/9/4g4/4K4/9/9/9/9 b PGS 1",
            "4k4/9/5n3/9/4K4/9/9/9/9 b PGS 1",
            "4k4/9/9/4p4/4K4/9/9/9/9 b PGS 1",
            // Checkmate (0 legal evasions) - head gold defended by rook
            "4r3k/9/9/9/9/9/9/4g4/4K4 b - 1",
            // Existing diverse fixtures that are in check
            "4k4/4r4/9/2b6/4G4/4K4/9/9/9 b PGS 1",
            "4k4/9/4g4/7B1/4R4/9/2n6/1p5l1/4K4 w nlp 1",
            // Black in check by adjacent White pawn (5d) with friendly Silver (5f) able to capture
            "4k4/9/9/4p4/4K4/4S4/9/9/9 b P 1",
        ]
    }

    #[test]
    fn generate_evasions_into_matches_full_legal_moves_exhaustively() {
        let mut saw_double_check = false;
        let mut saw_pawn_drop_mate_excluded = false;
        let mut saw_checkmate_zero_evasions = false;
        let mut saw_propawn_allows_interpose = false;
        let mut saw_nifu_blocked = false;
        let mut saw_dead_rank_drop_excluded = false;
        let mut saw_pinned_defender_excluded = false;
        let mut buf = Vec::new();

        for sfen in evasion_test_sfens() {
            let mut pos = Position::from_sfen(sfen).unwrap();
            assert!(
                !pos.is_in_check(pos.side_to_move.opposite()),
                "fixture '{sfen}' must not have non-moving side's king in check"
            );
            assert!(
                pos.is_in_check(pos.side_to_move),
                "fixture '{sfen}' must have side to move in check"
            );

            // Detect double check on this fixture (at least 2 attackers)
            let ksq = pos.king_sq[pos.side_to_move.index()].unwrap();
            let opp = pos.side_to_move.opposite();
            if matches!(
                MoveGenerator::find_checkers(&mut pos, ksq, opp),
                Checkers::Double
            ) {
                saw_double_check = true;
            }

            let mut expected: Vec<String> = MoveGenerator::generate_legal_moves(&mut pos)
                .into_iter()
                .map(|m| m.to_usi())
                .collect();
            expected.sort();

            if expected.is_empty() {
                saw_checkmate_zero_evasions = true;
            }

            if sfen == "4k4/4r4/9/9/9/4KG2r/4+P4/9/9 b PLNSGBR 1" {
                assert!(expected.contains(&"P*5c".to_string()));
                assert!(!expected.contains(&"4f5e".to_string()));
                saw_propawn_allows_interpose = true;
                saw_pinned_defender_excluded = true;
            }
            if sfen == "4K2r1/9/9/9/9/9/6P2/9/4k4 b PLNSGBR 1" {
                assert!(!expected.contains(&"P*3a".to_string()));
                assert!(!expected.contains(&"L*3a".to_string()));
                assert!(!expected.contains(&"N*3a".to_string()));
                assert!(expected.contains(&"G*3a".to_string()));
                saw_dead_rank_drop_excluded = true;
            }
            if sfen == "4l3k/9/4K4/9/9/9/4P4/9/9 b PLNSGBR 1" {
                assert!(!expected.contains(&"P*5b".to_string()));
                assert!(expected.contains(&"L*5b".to_string()));
                assert!(!expected.contains(&"N*5b".to_string()));
                saw_nifu_blocked = true;
            }

            // Detect pawn-drop mate fixture specifically
            if sfen == "9/3ggg3/3nkb2R/3n1n3/3K5/9/9/9/9 b P 1" {
                let mut pseudo = Vec::new();
                MoveGenerator::generate_pseudo_legal_moves_into(&pos, &mut pseudo);
                let uchi_fu = Move::drop(Square::from_usi("5d").unwrap(), PieceType::Pawn);
                assert!(pseudo.contains(&uchi_fu));
                assert!(
                    !expected.contains(&uchi_fu.to_usi()),
                    "P*5d must be illegal pawn-drop mate in fixture"
                );
                saw_pawn_drop_mate_excluded = true;
            }

            // Pre-fill buffer to verify generate_evasions_into clears it before appending
            buf.clear();
            buf.push(Move::NONE);
            MoveGenerator::generate_evasions_into(&mut pos, &mut buf);
            let mut actual: Vec<String> = buf.iter().map(|m| m.to_usi()).collect();
            actual.sort();

            assert_eq!(actual, expected, "Evasion mismatch on SFEN: {sfen}");
        }

        assert!(saw_double_check, "fixtures must exercise double check");
        assert!(
            saw_pawn_drop_mate_excluded,
            "fixtures must exercise pawn-drop-mate interposition exclusion"
        );
        assert!(
            saw_checkmate_zero_evasions,
            "fixtures must exercise checkmate (0 evasions)"
        );
        assert!(saw_propawn_allows_interpose);
        assert!(saw_nifu_blocked);
        assert!(saw_dead_rank_drop_excluded);
        assert!(saw_pinned_defender_excluded);
    }

    #[test]
    fn has_any_legal_evasion_matches_generate_evasions_exhaustively() {
        let mut saw_mate = false;
        let mut saw_non_mate = false;

        for sfen in evasion_test_sfens() {
            let mut pos = Position::from_sfen(sfen).unwrap();
            assert!(pos.is_in_check(pos.side_to_move));
            let expected = !MoveGenerator::generate_evasions(&mut pos).is_empty();
            let actual = MoveGenerator::has_any_legal_evasion(&mut pos);
            assert_eq!(
                actual, expected,
                "has_any_legal_evasion mismatch on SFEN: {sfen}"
            );
            if expected {
                saw_non_mate = true;
            } else {
                saw_mate = true;
            }
        }
        assert!(saw_mate, "fixtures must include at least one checkmate");
        assert!(saw_non_mate, "fixtures must include at least one non-mate");
    }

    #[test]
    fn has_mate_1ply_matches_reference_exhaustively() {
        let mut sfens = check_test_sfens();
        sfens.extend([
            // Gold / Silver / Rook / Bishop / Lance / Knight drop mates & non-mates
            "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1",
            "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b S 1",
            "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b R 1",
            "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b B 1",
            "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b L 1",
            "3lkl3/3p1p3/3g1g3/9/9/9/9/9/4K4 b N 1",
            // White side drop mate
            "4k4/9/9/9/9/9/4g4/3P1P3/4K4 w g 2",
            // Quiet board mate (4c5b)
            "4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1",
            // Illegal pawn-drop mate (uchifuzume) -> MUST be false
            "3lkl3/3p1p3/4G4/9/9/9/9/9/4K4 b P 1",
            // Pinned Gold (4g5f illegal) -> MUST be false
            "9/9/9/3lnl3/3pkp3/3s1s3/1K3Gr2/5N3/9 b - 1",
            // Unpinned Gold (4g5f legal mate) -> MUST be true
            "9/9/9/3lnl3/3pkp3/3s1s3/5Gr2/5N3/2K6 b - 1",
            // Distant Rook drop mate (no interposer, no hand piece for White)
            "3lkl3/3ppp3/9/9/9/9/9/9/4K4 b R 1",
            // Distant Rook drop blocked by White Gold in hand -> false
            "3lkl3/3ppp3/9/9/9/9/9/9/4K4 b R g 1",
            // Discovered double-check mate
            "3lkl3/3p1p3/4S4/4R4/9/9/9/9/4K4 b - 1",
            // Discovered king checkmate
            "3lkl3/3p1p3/4K4/4R4/9/9/9/9/9 b - 1",
            // Knight direct mate (non-adjacent)
            "3lkl3/3p1p3/4p4/3N5/9/9/9/9/4K4 b - 1",
            // Knight promotion mate (+N)
            "3lkl3/3p1p3/9/3N5/9/9/9/9/4K4 b - 1",
            // Distant Lance drop mate
            "3lkl3/3p1p3/9/9/9/9/9/9/4K4 b L 1",
            // Distant Bishop drop mate (corner king)
            "kl7/pp7/9/9/9/9/9/9/4K4 b B 1",
        ]);
        // Filter out fixtures where side to move is in check (has_mate_1ply precondition)
        let mut saw_true = 0usize;
        let mut saw_false = 0usize;
        for sfen in sfens {
            let mut pos = Position::from_sfen(sfen).unwrap();
            if pos.is_in_check(pos.side_to_move) {
                continue;
            }
            let before = pos.to_sfen();
            let checks = MoveGenerator::generate_checks(&mut pos);
            let mut expected = false;
            for mv in checks {
                pos.do_move(mv);
                let is_mate = !MoveGenerator::has_any_legal_evasion(&mut pos);
                pos.undo_move();
                if is_mate {
                    expected = true;
                    break;
                }
            }
            let actual = MoveGenerator::has_mate_1ply(&mut pos, true);
            assert_eq!(
                pos.to_sfen(),
                before,
                "has_mate_1ply must leave position unchanged on SFEN: {sfen}"
            );
            assert_eq!(
                actual, expected,
                "has_mate_1ply mismatch on SFEN: {sfen} (actual={actual}, expected={expected})"
            );
            if expected {
                saw_true += 1;
            } else {
                saw_false += 1;
            }
        }
        assert!(
            saw_true >= 6,
            "fixtures must cover >= 6 true 1-ply mates (got {saw_true})"
        );
        assert!(
            saw_false >= 10,
            "fixtures must cover >= 10 non-mates (got {saw_false})"
        );
    }

    fn check_test_sfens() -> Vec<&'static str> {
        vec![
            // Startpos (Black & White)
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2",
            // All 7 hand pieces checking open king (Black & White), plus unblocked slider rays
            "4k4/9/9/9/9/9/9/9/4K4 b PLNSGBR 1",
            "4k4/9/9/9/9/9/9/9/4K4 w plnsgbr 2",
            // Nifu check-drop blocked by unpromoted Pawn on file 5 (Black)
            "4k4/9/9/9/9/9/4P4/9/4K4 b P 1",
            // Nifu check-drop ALLOWED with ProPawn (+P) on file 5 (Black & White)
            "4k4/9/9/9/9/9/4+P4/9/4K4 b P 1",
            "4k4/9/4+p4/9/9/9/9/9/4K4 w p 2",
            // Dead ranks: White king on rank a (Black pawn/lance/knight drop check targets) + Black king on rank i (White)
            "4k4/9/9/9/9/9/9/9/4K4 b PLN 1",
            "9/9/4k4/9/9/9/9/9/4K4 w pln 2",
            // Direct pawn-drop mate (`打ち歩詰め`) MUST be excluded (Black dropping P*5b on surrounded White king 5a)
            "3nkn3/3n1n3/4G4/9/9/9/9/9/4K4 b P 1",
            // Direct pawn-drop mate (`打ち歩詰め`) MUST be excluded (White dropping p*5h on surrounded Black king 5i)
            "4k4/9/9/9/9/9/4g4/3N1N3/3NKN3 w p 2",
            // Discovered checks (orthogonal Rook, diagonal Bishop, Lance) + King discovered check + direct promoted checks
            "4k4/9/4S4/9/4R4/9/9/9/4K4 b - 1",
            "4k4/9/4N4/9/4L4/9/9/9/4K4 b - 1",
            "4k4/9/6S2/7B1/9/9/9/9/4K4 b - 1",
            "4k4/9/4K4/9/4L4/9/9/9/9 b - 1",
            // Pinned piece cannot give check (White rook at 1f pins Black rook at 4f to 5f king; 4f4c would check 1c king)
            "9/9/8k/9/9/4KR2r/9/9/9 b - 1",
            // Counter-check while in check (R*5c blocks 5b rook check AND checks 4c White king simultaneously!)
            "9/4r4/5k3/9/9/4K4/9/9/9 b R 1",
            // Mandatory promotion giving check (Black pawn 6b -> 6a+, Knight 3c -> 4a+) + Rook->Dragon + Bishop->Horse
            "4k4/3P5/6N2/9/9/9/9/9/4K4 b - 1",
            "4k4/9/3R5/9/9/9/9/9/4K4 b - 1",
            "4k4/9/5B3/9/9/9/9/9/4K4 b - 1",
            // White side promotions & discovered checks & pinned attacker
            "9/9/9/4kr2R/9/9/9/9/6K2 w - 2",
            "4k4/9/9/9/4l4/9/4n4/9/4K4 w - 2",
            "4k4/9/9/9/9/3b5/4p4/9/4K4 w - 2",
            // Diverse midgame & in-check fixtures
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L w Pp 36",
            "k8/1P2L1+P2/2N1S1R1B/3p1+p1g1/4+R2+B1/9/1n2l1p2/4P4/8K b PLNSGBR 1",
            "k8/1P2L1+P2/2N1S1R1B/3p1+p1g1/4+R2+B1/3s1r1b1/2n1s1+p2/1p2l1+P2/8K w plnsgbr 2",
        ]
    }

    #[test]
    fn generate_checks_into_matches_filtered_legal_moves_exhaustively() {
        let mut saw_pawn_drop_mate_black = false;
        let mut saw_pawn_drop_mate_white = false;
        let mut saw_discovered_king_check = false;
        let mut saw_counter_check_while_in_check = false;
        let mut saw_propawn_allows_pawn_check_drop = false;
        let mut saw_pinned_attacker_excluded = false;
        let mut saw_mandatory_promo_check = false;
        let mut buf = Vec::new();

        for sfen in check_test_sfens() {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let us = pos.side_to_move;
            let opp = us.opposite();
            assert!(
                !pos.is_in_check(opp),
                "fixture '{sfen}' must not have non-moving side's king in check"
            );

            let legal = MoveGenerator::generate_legal_moves(&mut pos);
            let mut expected: Vec<String> = legal
                .into_iter()
                .filter(|&mv| {
                    pos.do_move(mv);
                    let gives_check = pos.is_in_check(opp);
                    pos.undo_move();
                    gives_check
                })
                .map(|m| m.to_usi())
                .collect();
            expected.sort();

            if sfen == "3nkn3/3n1n3/4G4/9/9/9/9/9/4K4 b P 1" {
                assert!(
                    !expected.contains(&"P*5b".to_string()),
                    "P*5b must be excluded as pawn-drop mate"
                );
                saw_pawn_drop_mate_black = true;
            }
            if sfen == "4k4/9/9/9/9/9/4g4/3N1N3/3NKN3 w p 2" {
                assert!(
                    !expected.contains(&"P*5h".to_string()),
                    "P*5h must be excluded as pawn-drop mate"
                );
                saw_pawn_drop_mate_white = true;
            }
            if sfen == "4k4/9/4K4/9/4L4/9/9/9/9 b - 1" {
                assert!(
                    expected.iter().any(|m| m.starts_with("5c")),
                    "King discovered check must be present"
                );
                saw_discovered_king_check = true;
            }
            if sfen == "9/4r4/5k3/9/9/4K4/9/9/9 b R 1" {
                assert!(pos.is_in_check(us));
                assert!(
                    expected.contains(&"R*5c".to_string()),
                    "R*5c interposition counter-check must be present"
                );
                saw_counter_check_while_in_check = true;
            }
            if sfen == "4k4/9/9/9/9/9/4+P4/9/4K4 b P 1" {
                assert!(
                    expected.contains(&"P*5b".to_string()),
                    "ProPawn on file 5 must NOT block pawn check drop P*5b"
                );
                saw_propawn_allows_pawn_check_drop = true;
            }
            if sfen == "9/9/8k/9/9/4KR2r/9/9/9 b - 1" {
                assert!(!expected.contains(&"4f4c".to_string()));
                assert!(!expected.contains(&"4f4c+".to_string()));
                assert!(expected.contains(&"4f1f".to_string()));
                saw_pinned_attacker_excluded = true;
            }
            if sfen == "4k4/3P5/6N2/9/9/9/9/9/4K4 b - 1" {
                assert!(expected.contains(&"6b6a+".to_string()));
                assert!(!expected.contains(&"6b6a".to_string()));
                assert!(expected.contains(&"3c4a+".to_string()));
                assert!(!expected.contains(&"3c4a".to_string()));
                saw_mandatory_promo_check = true;
            }

            // Pre-fill buffer to verify generate_checks_into clears it before appending
            buf.clear();
            buf.push(Move::NONE);
            MoveGenerator::generate_checks_into(&mut pos, &mut buf);
            let mut actual: Vec<String> = buf.iter().map(|m| m.to_usi()).collect();
            actual.sort();

            assert_eq!(actual, expected, "Check movegen mismatch on SFEN: {sfen}");
        }

        assert!(saw_pawn_drop_mate_black);
        assert!(saw_pawn_drop_mate_white);
        assert!(saw_discovered_king_check);
        assert!(saw_counter_check_while_in_check);
        assert!(saw_propawn_allows_pawn_check_drop);
        assert!(saw_pinned_attacker_excluded);
        assert!(saw_mandatory_promo_check);
    }
}
