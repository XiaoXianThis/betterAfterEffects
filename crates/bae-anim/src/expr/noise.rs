//! AE's `noise()`, as After Effects 26 computes it (matched to its results
//! within 5e-16 on 4000 points in one, two and three dimensions): Ken Perlin's
//! original gradient noise — s-curve blend, a 4096-entry gradient table and
//! permutation filled by the C library's `rand()` (state 1997) — times 2.4.
//! Each given component is offset; missing ones are 0.

use std::sync::LazyLock;

const B: usize = 4096;
const MASK: usize = B - 1;
const MASK_I64: i64 = (B - 1) as i64;
const OFFSET: [f64; 3] = [0.012123, -0.2323, 0.57212];

struct Tables {
    gradients: Box<[[f64; 3]; B]>,
    perm: Box<[u16; B]>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut state: u32 = 1997;
    let mut rand = || {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        state as usize % (2 * B)
    };
    let mut gradients = vec![[0.0; 3]; B].into_boxed_slice();
    for g in gradients.iter_mut() {
        let v = [(); 3].map(|()| rand() as f64 - B as f64);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        *g = v.map(|c| c / len);
    }
    let gradients: Box<[[f64; 3]; B]> = gradients.try_into().expect("B gradients");
    let mut perm = vec![0u16; B].into_boxed_slice();
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = i as u16;
    }
    for i in (1..B).rev() {
        perm.swap(i, rand() & MASK);
    }
    let perm: Box<[u16; B]> = perm.try_into().expect("B perms");
    Tables { gradients, perm }
});

/// `noise(v)` for one to three components.
#[inline]
pub(crate) fn noise(v: &[f64]) -> f64 {
    match v {
        [x] => noise1(*x),
        [x, y] => noise2(*x, *y),
        [x, y, z, ..] => noise3(*x, *y, *z),
        [] => lattice([0.0, 0.0, 0.0]),
    }
}

#[inline]
pub(crate) fn noise1(x: f64) -> f64 {
    lattice([x + OFFSET[0], 0.0, 0.0])
}

#[inline]
pub(crate) fn noise2(x: f64, y: f64) -> f64 {
    lattice([x + OFFSET[0], y + OFFSET[1], 0.0])
}

#[inline]
pub(crate) fn noise3(x: f64, y: f64, z: f64) -> f64 {
    lattice([x + OFFSET[0], y + OFFSET[1], z + OFFSET[2]])
}

/// The noise at a point of the lattice's own coordinates (no offset).
#[inline]
pub(crate) fn lattice(point: [f64; 3]) -> f64 {
    let t = &*TABLES;
    let ux = point[0] + 65536.0;
    let uy = point[1] + 65536.0;
    let uz = point[2] + 65536.0;
    let fx = ux.floor();
    let fy = uy.floor();
    let fz = uz.floor();
    let bx = ((fx as i64) & MASK_I64) as usize;
    let by = ((fy as i64) & MASK_I64) as usize;
    let bz = ((fz as i64) & MASK_I64) as usize;
    let rx = ux - fx;
    let ry = uy - fy;
    let rz = uz - fz;

    let perm = &*t.perm;
    let grads = &*t.gradients;
    let p = |i: usize| perm[i & MASK] as usize;
    let (i, j) = (p(bx), p(bx + 1));
    let (b00, b10, b01, b11) = (p(i + by), p(j + by), p(i + by + 1), p(j + by + 1));
    let at = |b: usize, z: usize, x: f64, y: f64, z_: f64| {
        let g = grads[(b + z) & MASK];
        g[0] * x + g[1] * y + g[2] * z_
    };
    let s = |x: f64| x * x * (3.0 - 2.0 * x);
    let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
    let (sx, sy) = (s(rx), s(ry));
    let face = |z: usize, rz: f64| {
        let a = lerp(sx, at(b00, z, rx, ry, rz), at(b10, z, rx - 1.0, ry, rz));
        let b = lerp(
            sx,
            at(b01, z, rx, ry - 1.0, rz),
            at(b11, z, rx - 1.0, ry - 1.0, rz),
        );
        lerp(sy, a, b)
    };
    2.4 * lerp(s(rz), face(bz, rz), face(bz + 1, rz - 1.0))
}

#[cfg(test)]
mod tests {
    use super::noise;

    #[test]
    fn matches_after_effects() {
        // AE 26.2.1 (the JavaScript and ExtendScript engines agree).
        for (v, ae) in [
            (&[0.0][..], -0.008970904179170907),
            (&[1.0][..], -0.015323279998402602),
            (&[250.0][..], -0.013053577959161814),
            (&[-0.1][..], 0.09346454737557212),
            (&[0.0, 0.0][..], -0.010779125058272903),
            (&[1.0, 0.0][..], 0.2275243880539615),
            (&[0.0, 1.0][..], -0.18378765415897066),
            (&[0.0, 0.0, 0.0][..], 0.42328134848616866),
            (&[1.0, 0.0, 0.0][..], -0.2609030359759344),
            (&[3.0, 2.0, 1.0][..], -0.6546305844128002),
        ] {
            assert!((noise(v) - ae).abs() < 1e-15, "{v:?}: {} vs {ae}", noise(v));
        }
    }
}
