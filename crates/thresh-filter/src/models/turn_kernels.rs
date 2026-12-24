//! Turn-rate kernels shared by the CTRV and coordinated-turn models.
//!
//! With `a = ω·dt`, both turn models write their transition and Jacobian
//! through
//!
//! - `s(a) = sin a / a` and `c(a) = (1 − cos a) / a`;
//! - their derivatives `s'(a)` and `c'(a)`.
//!
//! These are smooth through `a = 0` (`s(0) = 1`, `c(0) = 0`, `s'(0) = 0`,
//! `c'(0) = 1/2`), so the models need no straight-line branch, and their
//! turn-rate Jacobian column at `ω = 0` is the zero-turn-rate limit of the
//! turning expressions.
//!
//! For `|a| <` [`SERIES_SWITCH`] the kernels use truncated Taylor series.
//! Each series alternates with decreasing terms, so its error is below the
//! first omitted term, at most about 3.5e-16 relative at `|a| = 1e-2`:
//!
//! | kernel | kept through | first omitted term |
//! |---|---|---|
//! | `s` | `a⁴` | `a⁶/5040` |
//! | `c` | `a⁵` | `a⁷/40320` |
//! | `s'` | `a⁵` | `a⁷/45360` |
//! | `c'` | `a⁴` | `a⁶/5760` |
//!
//! Above the switch the closed forms are used, with `1 − cos a` evaluated as
//! `2 sin²(a/2)` so that it does not cancel. The remaining cancellation, in
//! `a cos a − sin a` for `s'`, costs about `3ε/a²` relative, below 1e-11 at
//! the switch.

/// `|ω·dt|` below which the kernels use their Taylor series.
pub(crate) const SERIES_SWITCH: f64 = 1e-2;

/// `sin a`, `cos a` and the four turn kernels at one `a = ω·dt`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnKernels {
    /// `sin a`.
    pub sin_a: f64,
    /// `cos a`.
    pub cos_a: f64,
    /// `s(a) = sin a / a`.
    pub s: f64,
    /// `c(a) = (1 − cos a) / a`.
    pub c: f64,
    /// `s'(a)`.
    pub ds: f64,
    /// `c'(a)`.
    pub dc: f64,
}

impl TurnKernels {
    /// Evaluate the kernels at `a = ω·dt`.
    pub(crate) fn new(a: f64) -> Self {
        let (sin_a, cos_a) = a.sin_cos();
        let [s, c, ds, dc] = if a.abs() < SERIES_SWITCH {
            series(a)
        } else {
            closed_form(a, sin_a, cos_a)
        };
        Self {
            sin_a,
            cos_a,
            s,
            c,
            ds,
            dc,
        }
    }
}

/// Taylor series of `[s, c, s', c']`, nested for accuracy.
fn series(a: f64) -> [f64; 4] {
    let a2 = a * a;
    [
        1.0 - a2 / 6.0 * (1.0 - a2 / 20.0),
        a / 2.0 * (1.0 - a2 / 12.0 * (1.0 - a2 / 30.0)),
        -a / 3.0 * (1.0 - a2 / 10.0 * (1.0 - a2 / 28.0)),
        0.5 * (1.0 - a2 / 4.0 * (1.0 - a2 / 18.0)),
    ]
}

/// Closed forms of `[s, c, s', c']` for `|a| ≥` [`SERIES_SWITCH`].
fn closed_form(a: f64, sin_a: f64, cos_a: f64) -> [f64; 4] {
    let half = (0.5 * a).sin();
    let one_minus_cos = 2.0 * half * half;
    let a2 = a * a;
    [
        sin_a / a,
        one_minus_cos / a,
        (a * cos_a - sin_a) / a2,
        (a * sin_a - one_minus_cos) / a2,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn as_array(k: TurnKernels) -> [f64; 4] {
        [k.s, k.c, k.ds, k.dc]
    }

    #[test]
    fn kernels_at_zero_are_the_limits() {
        assert_eq!(as_array(TurnKernels::new(0.0)), [1.0, 0.0, 0.0, 0.5]);
    }

    #[test]
    fn series_and_closed_form_agree_at_the_switch() {
        for a in [SERIES_SWITCH, -SERIES_SWITCH] {
            let (sin_a, cos_a) = a.sin_cos();
            let ser = series(a);
            let closed = closed_form(a, sin_a, cos_a);
            for (k, (x, y)) in ser.iter().zip(closed).enumerate() {
                assert!((x - y).abs() <= 1e-11, "kernel {k} at a = {a}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn kernels_are_odd_or_even() {
        for a in [1e-4, 5e-3, 0.3, 2.0] {
            let (p, m) = (TurnKernels::new(a), TurnKernels::new(-a));
            assert_eq!(p.s, m.s);
            assert_eq!(p.c, -m.c);
            assert_eq!(p.ds, -m.ds);
            assert_eq!(p.dc, m.dc);
        }
    }

    #[test]
    fn closed_form_matches_definitions_away_from_zero() {
        let a = 0.7_f64;
        let k = TurnKernels::new(a);
        assert!((k.s - a.sin() / a).abs() < 1e-15);
        assert!((k.c - (1.0 - a.cos()) / a).abs() < 1e-15);
        assert!((k.ds - (a * a.cos() - a.sin()) / (a * a)).abs() < 1e-15);
        assert!((k.dc - (a * a.sin() - (1.0 - a.cos())) / (a * a)).abs() < 1e-15);
    }
}
