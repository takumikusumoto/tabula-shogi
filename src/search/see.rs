use crate::board::Position;
use crate::types::{Color, DIAGONAL_DIRS, Move, ORTHOGONAL_DIRS, Piece, PieceType, Square};

pub struct SEE;

pub const PROMOTION_SEE_VALUE: i32 = 200;
pub const MAX_SEE_DEPTH: usize = 32;
const MAX_ATTACKERS: usize = 24;

struct AttackerList {
    items: [(Square, Piece); MAX_ATTACKERS],
    len: usize,
}

impl AttackerList {
    #[inline(always)]
    fn new() -> Self {
        Self {
            items: [(Square(0), Piece::new(PieceType::Pawn, Color::Black)); MAX_ATTACKERS],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, sq: Square, p: Piece) {
        debug_assert!(
            self.len < MAX_ATTACKERS,
            "AttackerList capacity {MAX_ATTACKERS} exceeded"
        );
        if self.len < MAX_ATTACKERS {
            self.items[self.len] = (sq, p);
            self.len += 1;
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn contains_sq(&self, sq: Square) -> bool {
        self.items[..self.len].iter().any(|&(a_sq, _)| a_sq == sq)
    }

    #[inline(always)]
    fn remove_sq(&mut self, sq: Square) {
        if let Some(idx) = self.items[..self.len]
            .iter()
            .position(|&(a_sq, _)| a_sq == sq)
        {
            self.swap_remove(idx);
        }
    }

    #[inline(always)]
    fn swap_remove(&mut self, idx: usize) -> (Square, Piece) {
        let removed = self.items[idx];
        self.len -= 1;
        if idx < self.len {
            self.items[idx] = self.items[self.len];
        }
        removed
    }

    #[inline(always)]
    fn as_slice(&self) -> &[(Square, Piece)] {
        &self.items[..self.len]
    }
}

impl SEE {
    /// 静的駒交換評価 (Static Exchange Evaluation)
    /// 指定された手 `mv` を指した結果、最終的な駒得失点（センチポーン）を返す。
    /// 正の値なら駒得、負の値なら駒損（Bad Capture）。
    pub fn evaluate(pos: &Position, mv: Move) -> i32 {
        let to_sq = mv.to();
        let target_piece = match pos.board[to_sq.index()] {
            Some(p) => p,
            None => {
                // 駒取りでない場合
                return if mv.is_promote() {
                    PROMOTION_SEE_VALUE // 成りのみ
                } else {
                    0
                };
            }
        };

        // 駒打ちで取ることはできない（将棋のルール上）
        let from_sq = match mv.from() {
            Some(sq) => sq,
            None => return 0,
        };
        let moved_piece_type = match pos.board[from_sq.index()] {
            Some(p) => p.piece_type,
            None => return 0,
        };

        // 各キャプチャ段階での被捕獲駒の価値
        let mut gain = [0i32; MAX_SEE_DEPTH];
        let mut d = 0;

        // 0段階目で得る駒 (取り成りの場合は成りの価値も加算)
        gain[0] = target_piece.piece_type.base_value()
            + if mv.is_promote() {
                PROMOTION_SEE_VALUE
            } else {
                0
            };

        // スタック上で対象マスへの直接利きを高速収集 (8方向レイ + 桂4マス、ゼロアロケーション)
        let mut attackers = Self::get_attackers_to(pos, to_sq);
        let mut current_pt = if mv.is_promote() {
            moved_piece_type.promote().unwrap_or(moved_piece_type)
        } else {
            moved_piece_type
        };
        let mut side = pos.side_to_move.opposite();

        // 最初の手の攻撃駒を除去し、背後のX-ray利きを追加
        attackers.remove_sq(from_sq);
        Self::add_xray_attackers(pos, from_sq, to_sq, &mut attackers);

        while !attackers.is_empty() {
            // 最小価値の攻撃駒 (Least Valuable Attacker) を探す
            if let Some(idx) = Self::find_lva(attackers.as_slice(), side) {
                if d + 1 >= MAX_SEE_DEPTH {
                    break;
                }
                d += 1;
                // d手目で手番側が取る駒は直前の current_pt
                gain[d] = current_pt.base_value();
                let (attacker_sq, piece) = attackers.swap_remove(idx);
                current_pt = piece.piece_type;
                side = side.opposite();

                // 駒が移動した背後のX-ray利きを追加
                Self::add_xray_attackers(pos, attacker_sq, to_sq, &mut attackers);
            } else {
                break;
            }
        }

        // ミニマックス的に巻き戻し: 相手は不利ならパス（交換打ち切り）できる
        while d > 0 {
            gain[d - 1] -= gain[d].max(0);
            d -= 1;
        }

        gain[0]
    }

    /// 対象マス `target_sq` に直接利きを持つ全駒を 8 方向レイ＋桂 4 マスからゼロアロケーション収集
    fn get_attackers_to(pos: &Position, target_sq: Square) -> AttackerList {
        let mut attackers = AttackerList::new();
        let tf = target_sq.file() as i8;
        let tr = target_sq.rank() as i8;

        // 1. 縦横 4 方向（距離 1 の近接駒 + 遠距離の飛・竜・香）
        for &(df, dr) in &ORTHOGONAL_DIRS {
            let mut cf = tf + df;
            let mut cr = tr + dr;
            let mut dist = 1i8;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let sq = Square::new(cf as u8, cr as u8);
                if let Some(p) = pos.board[sq.index()] {
                    let from_behind_for_piece = df == 0 && dr == -p.color.forward_dir();
                    let attacks = if dist == 1 {
                        match p.piece_type {
                            PieceType::King
                            | PieceType::Gold
                            | PieceType::ProPawn
                            | PieceType::ProLance
                            | PieceType::ProKnight
                            | PieceType::ProSilver
                            | PieceType::Horse
                            | PieceType::Rook
                            | PieceType::Dragon => true,
                            PieceType::Pawn | PieceType::Silver | PieceType::Lance => {
                                from_behind_for_piece
                            }
                            _ => false,
                        }
                    } else {
                        match p.piece_type {
                            PieceType::Rook | PieceType::Dragon => true,
                            PieceType::Lance => from_behind_for_piece,
                            _ => false,
                        }
                    };
                    if attacks {
                        attackers.push(sq, p);
                    }
                    break;
                }
                cf += df;
                cr += dr;
                dist += 1;
            }
        }

        // 2. 斜め 4 方向（距離 1 の近接駒 + 遠距離の角・馬）
        for &(df, dr) in &DIAGONAL_DIRS {
            let mut cf = tf + df;
            let mut cr = tr + dr;
            let mut dist = 1i8;
            while (0..9).contains(&cf) && (0..9).contains(&cr) {
                let sq = Square::new(cf as u8, cr as u8);
                if let Some(p) = pos.board[sq.index()] {
                    let attacks = if dist == 1 {
                        match p.piece_type {
                            PieceType::King
                            | PieceType::Silver
                            | PieceType::Dragon
                            | PieceType::Bishop
                            | PieceType::Horse => true,
                            PieceType::Gold
                            | PieceType::ProPawn
                            | PieceType::ProLance
                            | PieceType::ProKnight
                            | PieceType::ProSilver => dr == -p.color.forward_dir(),
                            _ => false,
                        }
                    } else {
                        matches!(p.piece_type, PieceType::Bishop | PieceType::Horse)
                    };
                    if attacks {
                        attackers.push(sq, p);
                    }
                    break;
                }
                cf += df;
                cr += dr;
                dist += 1;
            }
        }

        // 3. 桂馬の利き（先手桂は target から rank+2、後手桂は rank-2 に位置）
        for &(color, dr) in &[(Color::Black, 2i8), (Color::White, -2i8)] {
            let cr = tr + dr;
            if (0..9).contains(&cr) {
                for &df in &[-1i8, 1i8] {
                    let cf = tf + df;
                    if (0..9).contains(&cf) {
                        let sq = Square::new(cf as u8, cr as u8);
                        if let Some(p) = pos.board[sq.index()]
                            && p.color == color
                            && p.piece_type == PieceType::Knight
                        {
                            attackers.push(sq, p);
                        }
                    }
                }
            }
        }

        attackers
    }

    /// 指定サイドの最小価値の攻撃駒のインデックスを探す
    #[inline]
    fn find_lva(attackers: &[(Square, Piece)], side: Color) -> Option<usize> {
        let mut best_idx = None;
        let mut min_val = i32::MAX;

        for (i, &(_, piece)) in attackers.iter().enumerate() {
            if piece.color == side {
                let val = piece.piece_type.base_value();
                if val < min_val {
                    min_val = val;
                    best_idx = Some(i);
                }
            }
        }
        best_idx
    }

    /// 駒が離脱・捕獲されたマス `removed_sq` の背後に位置する遠距離駒 (飛・香・角・竜・馬) の
    /// `target_sq` への新たな利き (X-ray attack) を探索し、`attackers` に追加する
    fn add_xray_attackers(
        pos: &Position,
        removed_sq: Square,
        target_sq: Square,
        attackers: &mut AttackerList,
    ) {
        let df = target_sq.file() as i8 - removed_sq.file() as i8;
        let dr = target_sq.rank() as i8 - removed_sq.rank() as i8;

        let is_straight = (df == 0 && dr != 0) || (dr == 0 && df != 0);
        let is_diagonal = df.abs() == dr.abs() && df != 0;

        if !is_straight && !is_diagonal {
            return;
        }

        let step_f = (removed_sq.file() as i8 - target_sq.file() as i8).signum();
        let step_r = (removed_sq.rank() as i8 - target_sq.rank() as i8).signum();

        let mut cf = removed_sq.file() as i8 + step_f;
        let mut cr = removed_sq.rank() as i8 + step_r;

        while (0..9).contains(&cf) && (0..9).contains(&cr) {
            let sq = Square::new(cf as u8, cr as u8);
            if let Some(p) = pos.board[sq.index()] {
                let can_xray = match p.piece_type {
                    PieceType::Rook | PieceType::Dragon => is_straight,
                    PieceType::Bishop | PieceType::Horse => is_diagonal,
                    PieceType::Lance => {
                        df == 0
                            && match p.color {
                                Color::Black => step_r > 0,
                                Color::White => step_r < 0,
                            }
                    }
                    _ => false,
                };

                if can_xray && !attackers.contains_sq(sq) {
                    attackers.push(sq, p);
                }
                break;
            }
            cf += step_f;
            cr += step_r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_can_attack(pos: &Position, from: Square, to: Square, p: Piece) -> bool {
        let df = to.file() as i8 - from.file() as i8;
        let dr = to.rank() as i8 - from.rank() as i8;
        let fwd_dr: i8 = if p.color == Color::Black { -1 } else { 1 };
        let ray_clear = |sf: i8, sr: i8| {
            let mut cf = from.file() as i8 + sf;
            let mut cr = from.rank() as i8 + sr;
            while cf != to.file() as i8 || cr != to.rank() as i8 {
                if pos.board[Square::new(cf as u8, cr as u8).index()].is_some() {
                    return false;
                }
                cf += sf;
                cr += sr;
            }
            true
        };
        match p.piece_type {
            PieceType::Pawn => df == 0 && dr == fwd_dr,
            PieceType::Knight => (df == -1 || df == 1) && dr == fwd_dr * 2,
            PieceType::Silver => (df == 0 && dr == fwd_dr) || (df.abs() == 1 && dr.abs() == 1),
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => (df.abs() + dr.abs() == 1) || (df.abs() == 1 && dr == fwd_dr),
            PieceType::King => df.abs() <= 1 && dr.abs() <= 1 && (df != 0 || dr != 0),
            PieceType::Lance => {
                df == 0
                    && ((p.color == Color::Black && dr < 0) || (p.color == Color::White && dr > 0))
                    && ray_clear(0, dr.signum())
            }
            PieceType::Rook | PieceType::Dragon => {
                if df == 0 || dr == 0 {
                    ray_clear(df.signum(), dr.signum())
                } else {
                    p.piece_type == PieceType::Dragon && df.abs() == 1 && dr.abs() == 1
                }
            }
            PieceType::Bishop | PieceType::Horse => {
                if df.abs() == dr.abs() {
                    ray_clear(df.signum(), dr.signum())
                } else {
                    p.piece_type == PieceType::Horse && df.abs() + dr.abs() == 1
                }
            }
        }
    }

    #[test]
    fn outward_attackers_match_brute_force_on_all_squares() {
        let sfens = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
            "4k4/4l4/3+B1+R3/2n1p1N2/4P4/3g1s3/4L4/4R4/4K4 b - 1",
            "4k4/2+b3+r2/3+p1+l3/2+n1+s1+P2/4+L4/3+N1+S3/9/9/4K4 b - 1",
        ];

        for sfen in sfens {
            let pos = Position::from_sfen(sfen).unwrap();
            for sq_idx in 0..81 {
                let target = Square::from_index(sq_idx);
                let mut expected: Vec<usize> = (0..81)
                    .filter(|&i| {
                        i != sq_idx
                            && pos.board[i].is_some_and(|p| {
                                brute_force_can_attack(&pos, Square::from_index(i), target, p)
                            })
                    })
                    .collect();
                expected.sort();

                let fast = SEE::get_attackers_to(&pos, target);
                let mut actual: Vec<usize> =
                    fast.as_slice().iter().map(|&(sq, _)| sq.index()).collect();
                actual.sort();

                assert_eq!(
                    actual, expected,
                    "Attacker mismatch at sq={sq_idx} on SFEN={sfen}"
                );
            }
        }
    }
}
