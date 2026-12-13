/* SPDX-License-Identifier: GPL-3.0-or-later */
/*! Detection of scrolled content
 *
 * Diffs compare pixels at the same position, so after scrolling almost everything differs. If a
 * rectangle of the new contents can be found elsewhere in the old contents, it is enough to tell
 * the other side to move it, and to send a diff against the result. Since that diff corrects all
 * mistakes, detection can be approximate: a wrong guess only makes the diff larger. */
use crate::util::align;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

/** A rectangle in a buffer with 4 bytes per pixel. All fields are in pixels. */
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Area {
    pub start: usize,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl Area {
    /** The range containing the rectangle, or None if there is no such rectangle */
    pub fn span(&self) -> Option<(usize, usize)> {
        if self.width == 0 || self.width > self.stride {
            return None;
        }
        let len = self
            .height
            .checked_sub(1)?
            .checked_mul(self.stride)?
            .checked_add(self.width)?;
        Some((self.start, self.start.checked_add(len)?))
    }
}

/** Copy the contents of a rectangle to another place in the same buffer */
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Move {
    /* The spans of both rectangles have been checked to not overflow */
    dst: Area,
    src: usize,
}

impl Move {
    /** Length of the serialized form */
    pub const LEN: usize = 20;

    pub fn to_bytes(self) -> [u8; Self::LEN] {
        let d = self.dst;
        let mut out = [0; Self::LEN];
        let values = [d.start, self.src, d.stride, d.width, d.height];
        for (o, v) in out.chunks_exact_mut(4).zip(values) {
            o.copy_from_slice(&(v as u32).to_le_bytes());
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Option<Move> {
        let data: &[u8; Self::LEN] = data.try_into().ok()?;
        let get = |i: usize| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
        let dst = Area {
            start: get(0) as usize,
            stride: get(2) as usize,
            width: get(3) as usize,
            height: get(4) as usize,
        };
        let src = get(1) as usize;
        dst.span()?;
        Area { start: src, ..dst }.span()?;
        Some(Move { dst, src })
    }

    /** The range containing both rectangles */
    pub fn span(&self) -> (usize, usize) {
        let (start, end) = self.dst.span().unwrap();
        let src_end = self.src + (end - start);
        (start.min(self.src), end.max(src_end))
    }

    /** The same operation, for a buffer that has `n` more pixels in front */
    pub fn offset_by(mut self, n: usize) -> Move {
        self.dst.start += n;
        self.src += n;
        self
    }

    /** The same operation, for the part of the buffer starting at pixel `n` */
    pub fn relative_to(mut self, n: usize) -> Move {
        self.dst.start -= n;
        self.src -= n;
        self
    }

    /** Move the pixels in `data`, and call `f` with the new position and contents of each row */
    pub fn apply(&self, data: &mut [u8], mut f: impl FnMut(usize, &[u8])) {
        let len = 4 * self.dst.width;
        for i in 0..self.dst.height {
            /* Do not overwrite rows that have yet to be copied */
            let y = if self.dst.start <= self.src {
                i
            } else {
                self.dst.height - 1 - i
            };
            let dst = self.dst.start + y * self.dst.stride;
            let src = self.src + y * self.dst.stride;
            data.copy_within(4 * src..4 * src + len, 4 * dst);
            f(dst, &data[4 * dst..4 * dst + len]);
        }
    }

    /** The 64-aligned byte intervals containing the destination, at least `min_gap` apart */
    pub fn damage(&self, min_gap: usize) -> Vec<(usize, usize)> {
        let mut intervals: Vec<(usize, usize)> = Vec::new();
        for y in 0..self.dst.height {
            let start = 4 * (self.dst.start + y * self.dst.stride);
            let row = (64 * (start / 64), align(start + 4 * self.dst.width, 64));
            match intervals.last_mut() {
                Some(last) if row.0 < last.1 + min_gap => last.1 = row.1,
                _ => intervals.push(row),
            }
        }
        intervals
    }
}

/* Rows are compared in strips of this many pixels, to find content scrolled next to a sidebar */
const STRIP: usize = 64;
/* Number of pixels compared in each row of a strip */
const SAMPLES: usize = 8;
/* One in this many strips is used to find the distance */
const VOTERS: usize = 4;
/* Moving fewer pixels than this is not worth it */
const MIN_PIXELS: usize = 32768;

/* Marks hashes of rows with several colors. Others are too common to tell where they came from. */
const DISTINCT: u64 = 1 << 63;

/** Passes on keys which already are hashes */
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

/** Hash one row of a strip */
fn hash_row(get: impl Fn(usize) -> u32, len: usize) -> u64 {
    let first = get(0);
    let mut hash = 0;
    let mut distinct = false;
    for i in (0..len).step_by((len / SAMPLES).max(1)) {
        let v = get(i);
        distinct |= v != first;
        hash = (hash ^ v as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }
    if distinct {
        hash | DISTINCT
    } else {
        first as u64
    }
}

/** Hash the rows of one in `step` strips; those of the same strip are next to each other */
fn hash_strips(get: impl Fn(usize) -> u32, area: &Area, step: usize) -> Vec<u64> {
    let columns = (0..area.width).step_by(step * STRIP);
    let mut out = vec![0; columns.len() * area.height];
    /* Memory is read row by row, which is much faster than strip by strip */
    for y in 0..area.height {
        for (s, x) in columns.clone().enumerate() {
            let start = y * area.stride + x;
            let len = STRIP.min(area.width - x);
            out[s * area.height + y] = hash_row(|i| get(start + i), len);
        }
    }
    out
}

/** How many rows further down most content was, if it has moved */
fn find_distance(new: &[u64], old: &[u64], height: usize) -> Option<isize> {
    let mut votes = HashMap::<isize, usize>::new();
    let mut rows = HashMap::<u64, Option<usize>, BuildHasherDefault<KeyHasher>>::default();
    for (new, old) in new.chunks(height).zip(old.chunks(height)) {
        /* Only hashes that occur once in a strip can tell where they came from */
        rows.clear();
        for (y, h) in old.iter().enumerate().filter(|(_, h)| *h & DISTINCT != 0) {
            rows.entry(*h).and_modify(|x| *x = None).or_insert(Some(y));
        }
        for (y, h) in new.iter().enumerate().filter(|(y, h)| **h != old[*y]) {
            if let Some(Some(from)) = rows.get(h) {
                *votes.entry(*from as isize - y as isize).or_default() += 1;
            }
        }
    }
    let (distance, count) = votes.into_iter().max_by_key(|(_, n)| *n)?;
    (count * STRIP * VOTERS >= MIN_PIXELS / 2).then_some(distance)
}

/** The contiguous range with the largest sum, and that sum */
fn best_range(values: impl Iterator<Item = isize>) -> (Range<usize>, isize) {
    let (mut best, mut best_sum) = (0..0, 0);
    let (mut start, mut sum) = (0, 0);
    for (i, v) in values.enumerate() {
        if sum <= 0 {
            (start, sum) = (i, 0);
        }
        sum += v;
        if sum > best_sum {
            (best, best_sum) = (start..i + 1, sum);
        }
    }
    (best, best_sum)
}

/** Find a rectangle in `area` whose content was moved vertically. `new`, `old`, and the result start
 * at the first pixel of `area`. */
pub fn find_move(new: &[AtomicU32], old: &[u8], area: &Area) -> Option<Move> {
    if area.width < STRIP || area.width * area.height < MIN_PIXELS {
        return None;
    }
    let height = area.height;
    let get_new = |i: usize| new[i].load(Ordering::Relaxed);
    let get_old = |i: usize| u32::from_ne_bytes(old[4 * i..4 * i + 4].try_into().unwrap());

    /* Most updates are not scrolling; look at a part of the strips first */
    let distance = find_distance(
        &hash_strips(get_new, area, VOTERS),
        &hash_strips(get_old, area, VOTERS),
        height,
    )?;
    let new = hash_strips(get_new, area, 1);
    let old = hash_strips(get_old, area, 1);

    /* Find the rectangle for which moving makes the most rows match that did not before */
    let first = distance.min(0).unsigned_abs();
    let rows = first..height - distance.max(0) as usize;
    let gain = |strip: usize, y: usize| {
        let i = strip * height + y;
        let moved = new[i] == old[i.wrapping_add_signed(distance)];
        moved as isize - (new[i] == old[i]) as isize
    };
    let nstrips = area.width.div_ceil(STRIP);
    let (strips, _) =
        best_range((0..nstrips).map(|s| rows.clone().map(|y| gain(s, y)).sum::<isize>()));
    let (rows, total) = best_range(
        rows.clone()
            .map(|y| strips.clone().map(|s| gain(s, y)).sum::<isize>()),
    );
    if total as usize * STRIP < MIN_PIXELS {
        return None;
    }

    let x = strips.start * STRIP;
    let start = (first + rows.start) * area.stride + x;
    Some(Move {
        dst: Area {
            start,
            stride: area.stride,
            width: area.width.min(strips.end * STRIP) - x,
            height: rows.len(),
        },
        src: start.wrapping_add_signed(distance * area.stride as isize),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::damage::union_damage;

    const SIDEBAR: usize = 128;
    const AREA: Area = Area {
        start: 0,
        stride: 660,
        width: 640,
        height: 400,
    };

    /** A fixed sidebar, next to a page scrolled by `scroll` rows */
    fn draw(scroll: usize) -> Vec<u32> {
        (0..AREA.stride * AREA.height)
            .map(|i| (i % AREA.stride, i / AREA.stride))
            .map(|(x, y)| if x < SIDEBAR { (x, y) } else { (x, y + scroll) })
            .map(|(x, y)| ((x / 3 * 7919) ^ (y * 104729)) as u32)
            .collect()
    }

    fn to_bytes(picture: &[u32]) -> Vec<u8> {
        picture.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    fn to_atomic(picture: &[u32]) -> Vec<AtomicU32> {
        picture.iter().map(|x| AtomicU32::new(*x)).collect()
    }

    #[test]
    fn scrolling_next_to_a_sidebar_is_found() {
        for (before, after) in [(0, 1), (0, 17), (40, 3), (0, 300)] {
            let new = draw(after);
            let mut data = to_bytes(&draw(before));
            let found = find_move(&to_atomic(&new), &data, &AREA).unwrap();
            let distance = after.abs_diff(before);
            assert_eq!(found.dst.width, AREA.width - SIDEBAR);
            assert_eq!(found.dst.height, AREA.height - distance);

            found.apply(&mut data, |dst, row| {
                assert_eq!(row, to_bytes(&new[dst..dst + found.dst.width]));
            });
            let new = to_bytes(&new);
            /* This panics if the intervals are not as required */
            let intervals = union_damage(&found.damage(128), &[], 128);
            for (i, (a, b)) in new.iter().zip(&data).enumerate() {
                let (x, y) = (i / 4 % AREA.stride, i / 4 / AREA.stride);
                let uncovered = if after > before {
                    y >= AREA.height - distance
                } else {
                    y < distance
                };
                let moved = (SIDEBAR..AREA.width).contains(&x) && !uncovered;
                assert!(a == b || !moved);
                assert!(!moved || intervals.iter().any(|r| (r.0..r.1).contains(&i)));
            }
        }
    }

    #[test]
    fn other_changes_are_ignored() {
        let old = draw(0);
        assert_eq!(find_move(&to_atomic(&old), &to_bytes(&old), &AREA), None);
        let new: Vec<u32> = old.iter().map(|x| x.wrapping_mul(0x01234567)).collect();
        assert_eq!(find_move(&to_atomic(&new), &to_bytes(&old), &AREA), None);
        let blank = vec![7; old.len()];
        assert_eq!(find_move(&to_atomic(&blank), &to_bytes(&old), &AREA), None);
    }

    #[test]
    fn messages_are_checked() {
        let valid = Move {
            dst: Area {
                start: 5000,
                ..AREA
            },
            src: 7,
        };
        assert_eq!(Move::from_bytes(&valid.to_bytes()), Some(valid));
        assert_eq!(valid.span(), (7, 5000 + 399 * 660 + 640));
        assert_eq!(Move::from_bytes(&valid.to_bytes()[1..]), None);
        assert_eq!(Move::from_bytes(&[0; Move::LEN]), None);
        let mut wide = valid;
        wide.dst.width = wide.dst.stride + 1;
        assert_eq!(Move::from_bytes(&wide.to_bytes()), None);
    }
}
