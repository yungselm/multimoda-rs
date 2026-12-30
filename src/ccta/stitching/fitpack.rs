//! Smoothing spline curves through points in space: what `scipy.interpolate.splprep` and
//! `splev` compute for an open curve without given parameters, knots or weights.
//!
//! This is a port of the FITPACK routines by P. Dierckx behind those two functions (`parcur`,
//! `fppara`, `fpknot`, `fpdisc`, `fpgivs`, `fprota`, `fpback`, `fpbspl`, `fprati` and
//! `splev`, as distributed with scipy under the BSD 3-clause licence). The arithmetic is kept
//! in the order of the Fortran code so that a fit comes out the same as scipy's; the
//! constants written as single precision literals there are single precision here too.
//!
//! P. Dierckx, "Curve and surface fitting with splines", Oxford University Press, 1993.

// The loops count as the Fortran ones do, so the two can be read side by side.
#![allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]

/// Relative tolerance on the smoothing condition: the fit ends when the sum of squared
/// residuals is within this fraction of `s`.
const TOL: f64 = 0.1e-02_f32 as f64;
/// Most iterations to find the smoothing parameter.
const MAXIT: usize = 20;
const CON1: f64 = 0.1_f32 as f64;
const CON9: f64 = 0.9_f32 as f64;
const CON4: f64 = 0.04_f32 as f64;
const HALF: f64 = 0.5;

/// Why a fit did not end the regular way. The curve is still the best one found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitWarning {
    /// More knots were needed than there was room for (`ier = 1`).
    StorageExceeded,
    /// The search for the smoothing parameter did not behave as theory says (`ier = 2`).
    ImpossibleResult,
    /// The smoothing parameter was not found within the allowed iterations (`ier = 3`).
    IterationsExceeded,
}

impl FitWarning {
    /// The message scipy warns with.
    pub fn message(self) -> &'static str {
        match self {
            FitWarning::StorageExceeded => {
                "The required storage space exceeds the available storage space.\n\
                 Probable causes: data (x,y) size is too small or smoothing parameter\n\
                 s is too small (fp>s)."
            }
            FitWarning::ImpossibleResult => {
                "A theoretically impossible result when finding a smoothing spline\n\
                 with fp = s. Probable cause: s too small. (abs(fp-s)/s>0.001)"
            }
            FitWarning::IterationsExceeded => {
                "The maximal number of iterations (20) allowed for finding smoothing\n\
                 spline with fp=s has been reached. Probable cause: s too small.\n\
                 (abs(fp-s)/s>0.001)"
            }
        }
    }
}

/// A spline curve in `D` dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct SplineCurve<const D: usize> {
    /// Knots.
    pub t: Vec<f64>,
    /// B-spline coefficients of each coordinate, `t.len() - k - 1` of them.
    pub c: [Vec<f64>; D],
    /// Degree.
    pub k: usize,
    /// Parameter of each data point: its share of the length of the polyline through the
    /// points, 0 at the first and 1 at the last.
    pub u: Vec<f64>,
    /// Sum of squared distances of the data points from the curve.
    pub fp: f64,
    pub warning: Option<FitWarning>,
}

/// Fits a spline curve of degree `k` (1 to 5) to `points`, as
/// `scipy.interpolate.splprep(points.T, s=s, k=k)` does.
///
/// The curve is as smooth as it can be with a sum of squared distances to the points of at
/// most `s`. With `s = 0` it passes through every point.
///
/// Fails on input FITPACK refuses: fewer than `k + 1` points, two successive points at the
/// same place, a negative `s` or a degree out of range.
pub fn splprep<const D: usize>(
    points: &[[f64; D]],
    s: f64,
    k: usize,
) -> Result<SplineCurve<D>, String> {
    let invalid = || "Invalid inputs.".to_string();
    let m = points.len();
    if D == 0 || D > 10 || !(1..=5).contains(&k) || m < k + 1 || s.is_nan() || s < 0.0 {
        return Err(invalid());
    }
    // As scipy sizes the room for the knots.
    let nest = (if s == 0.0 { m + k + 1 } else { m + 2 * k }).max(2 * k + 3);

    // The arrays count from 1, as in the Fortran code.
    let mut x = vec![0.0; m * D + 1];
    for (i, point) in points.iter().enumerate() {
        x[i * D + 1..=(i + 1) * D].copy_from_slice(point);
    }
    let mut u = vec![0.0; m + 1];
    for i in 2..=m {
        let mut dist = 0.0;
        for j in 1..=D {
            let d: f64 = x[(i - 1) * D + j] - x[(i - 2) * D + j];
            dist += d * d;
        }
        u[i] = u[i - 1] + dist.sqrt();
    }
    // A NaN fails this test the way it fails the one of the Fortran code further down.
    if u[m].is_nan() || u[m] <= 0.0 {
        return Err(invalid());
    }
    for i in 2..=m {
        u[i] /= u[m];
    }
    u[m] = 1.0;
    if (2..=m).any(|i| u[i - 1] >= u[i]) {
        return Err(invalid());
    }

    let fit = fppara(D, m, &u, &x, k, s, nest);
    let nk1 = fit.n - k - 1;
    let c = std::array::from_fn(|d| fit.c[d * fit.n + 1..=d * fit.n + nk1].to_vec());
    Ok(SplineCurve {
        t: fit.t[1..=fit.n].to_vec(),
        c,
        k,
        u: u[1..].to_vec(),
        fp: fit.fp,
        warning: match fit.ier {
            1 => Some(FitWarning::StorageExceeded),
            2 => Some(FitWarning::ImpossibleResult),
            3 => Some(FitWarning::IterationsExceeded),
            _ => None,
        },
    })
}

impl<const D: usize> SplineCurve<D> {
    /// The points of the curve at the parameters `u`, as `scipy.interpolate.splev(u, tck)`
    /// gives them. A parameter outside the knots is extrapolated from the end piece.
    pub fn splev(&self, u: &[f64]) -> Vec<[f64; D]> {
        let n = self.t.len();
        let k1 = self.k + 1;
        let k2 = k1 + 1;
        let nk1 = n - k1;
        // 1-based copies.
        let mut t = vec![0.0; n + 1];
        t[1..].copy_from_slice(&self.t);
        let mut out = vec![[0.0; D]; u.len()];
        for d in 0..D {
            let c = &self.c[d];
            let mut l = k1;
            let mut l1 = l + 1;
            let mut h = [0.0; 21];
            for (i, &arg) in u.iter().enumerate() {
                while !(arg >= t[l] || l1 == k2) {
                    l1 = l;
                    l -= 1;
                }
                while !(arg < t[l1] || l == nk1) {
                    l = l1;
                    l1 = l + 1;
                }
                fpbspl(&t, self.k, arg, l, &mut h);
                let mut sp = 0.0;
                let mut ll = l - k1;
                for hj in &h[1..=k1] {
                    ll += 1;
                    sp += c[ll - 1] * hj;
                }
                out[i][d] = sp;
            }
        }
        out
    }
}

struct Fit {
    n: usize,
    t: Vec<f64>,
    c: Vec<f64>,
    fp: f64,
    ier: i32,
}

/// The knots of an interpolating spline: at the data points for an odd degree, halfway
/// between them for an even one.
fn interpolation_knots(t: &mut [f64], u: &[f64], m: usize, k: usize) {
    let k1 = k + 1;
    let mk1 = m - k1;
    let k3 = k / 2;
    let mut i = k1 + 1;
    let mut j = k3 + 2;
    for _ in 0..mk1 {
        t[i] = if k3 * 2 == k {
            (u[j] + u[j - 1]) * HALF
        } else {
            u[j]
        };
        i += 1;
        j += 1;
    }
}

/// FITPACK's `fppara` for a new fit (`iopt = 0`) with unit weights on `[0, 1]`.
#[allow(clippy::needless_range_loop)]
fn fppara(idim: usize, m: usize, u: &[f64], x: &[f64], k: usize, s: f64, nest: usize) -> Fit {
    let k1 = k + 1;
    let k2 = k1 + 1;
    let nc = nest * idim;
    let (ub, ue) = (0.0, 1.0);

    let mut t = vec![0.0; nest + 1];
    let mut c = vec![0.0; nc + 1];
    let mut z = vec![0.0; nc + 1];
    let mut fpint = vec![0.0; nest + 1];
    let mut a = vec![vec![0.0; k1 + 1]; nest + 1];
    let mut b = vec![vec![0.0; k2 + 1]; nest + 1];
    let mut g = vec![vec![0.0; k2 + 1]; nest + 1];
    let mut q = vec![vec![0.0; k1 + 1]; m + 1];
    let mut nrdata = vec![0_usize; nest + 1];
    let mut h = [0.0; 21];
    let mut xi = [0.0; 11];

    // Part 1: the number of knots and where they are.
    let nmin = 2 * k1;
    let acc = TOL * s;
    let nmax = m + k1;
    let mut ier: i32 = 0;
    let mut fp = 0.0;
    let mut fp0 = 0.0;
    let mut fpold = 0.0;
    let mut fpms = 0.0;
    let mut nplus: i64 = 0;
    let mut n;
    if s > 0.0 {
        n = nmin;
        nrdata[1] = m - 2;
    } else {
        n = nmax;
        if nmax > nest {
            return Fit {
                n,
                t,
                c,
                fp,
                ier: 1,
            };
        }
        interpolation_knots(&mut t, u, m, k);
    }
    let mut nk1 = n - k1;

    let done = |n: usize, t: Vec<f64>, c: Vec<f64>, fp: f64, ier: i32| Fit { n, t, c, fp, ier };

    'knots: loop {
        let mut restart = false;
        for _ in 1..=m {
            if n == nmin {
                ier = -2;
            }
            let mut nrint = n - nmin + 1;
            nk1 = n - k1;
            let mut i = n;
            for j in 1..=k1 {
                t[j] = ub;
                t[i] = ue;
                i -= 1;
            }
            // The least-squares spline curve for these knots: the observation matrix is
            // built row by row and brought to upper triangular form by Givens rotations.
            fp = 0.0;
            for value in z.iter_mut() {
                *value = 0.0;
            }
            for row in a.iter_mut().take(nk1 + 1).skip(1) {
                for value in row.iter_mut() {
                    *value = 0.0;
                }
            }
            let mut l = k1;
            let mut jj = 0;
            for it in 1..=m {
                let ui = u[it];
                for j in 1..=idim {
                    jj += 1;
                    xi[j] = x[jj];
                }
                while !(ui < t[l + 1] || l == nk1) {
                    l += 1;
                }
                fpbspl(&t, k, ui, l, &mut h);
                q[it][1..=k1].copy_from_slice(&h[1..=k1]);
                let mut j = l - k1;
                for i in 1..=k1 {
                    j += 1;
                    let piv = h[i];
                    if piv == 0.0 {
                        continue;
                    }
                    let (cos, sin) = fpgivs(piv, &mut a[j][1]);
                    let mut j1 = j;
                    for j2 in 1..=idim {
                        fprota(cos, sin, &mut xi[j2], &mut z[j1]);
                        j1 += n;
                    }
                    if i == k1 {
                        break;
                    }
                    let mut i2 = 1;
                    for i1 in i + 1..=k1 {
                        i2 += 1;
                        fprota(cos, sin, &mut h[i1], &mut a[j][i2]);
                    }
                }
                for j2 in 1..=idim {
                    fp += xi[j2] * xi[j2];
                }
            }
            if ier == -2 {
                fp0 = fp;
            }
            fpint[n] = fp0;
            fpint[n - 1] = fpold;
            nrdata[n] = nplus.max(0) as usize;
            let mut j1 = 1;
            for _ in 1..=idim {
                let (solved, rhs) = (&mut c[j1..j1 + nk1], &z[j1..j1 + nk1]);
                solved.copy_from_slice(rhs);
                fpback(&a, solved, nk1, k1);
                j1 += n;
            }
            // Is this curve close enough?
            fpms = fp - s;
            if fpms.abs() < acc {
                return done(n, t, c, fp, ier);
            }
            if fpms < 0.0 {
                break 'knots;
            }
            if n == nmax {
                return done(n, t, c, fp, -1);
            }
            if n == nest {
                return done(n, t, c, fp, 1);
            }
            // How many knots to add.
            if ier != 0 {
                nplus = 1;
                ier = 0;
            } else {
                let mut npl1 = nplus * 2;
                let rn = nplus as f64;
                if fpold - fp > acc {
                    npl1 = (rn * fpms / (fpold - fp)) as i64;
                }
                nplus = (nplus * 2).min(npl1.max(nplus / 2).max(1));
            }
            fpold = fp;
            // The sum of squared residuals of each knot interval.
            let mut fpart = 0.0;
            let mut i = 1;
            let mut l = k2;
            let mut new = false;
            let mut jj = 0;
            for it in 1..=m {
                if !(u[it] < t[l] || l > nk1) {
                    new = true;
                    l += 1;
                }
                let mut term = 0.0;
                let mut l0 = l - k2;
                for _ in 1..=idim {
                    let mut fac = 0.0;
                    let mut j1 = l0;
                    for j in 1..=k1 {
                        j1 += 1;
                        fac += c[j1] * q[it][j];
                    }
                    jj += 1;
                    let d: f64 = fac - x[jj];
                    term += d * d;
                    l0 += n;
                }
                fpart += term;
                if new {
                    let store = term * HALF;
                    fpint[i] = fpart - store;
                    i += 1;
                    fpart = store;
                    new = false;
                }
            }
            fpint[nrint] = fpart;
            for _ in 1..=nplus {
                fpknot(u, &mut t, &mut n, &mut fpint, &mut nrdata, &mut nrint, 1);
                if n == nmax {
                    // As many knots as an interpolating spline has: put them where it has them.
                    interpolation_knots(&mut t, u, m, k);
                    restart = true;
                    break;
                }
                if n == nest {
                    break;
                }
            }
            if restart {
                break;
            }
        }
        if !restart {
            break;
        }
    }
    // The least-squares polynomial curve is the answer when it is close enough.
    if ier == -2 {
        return done(n, t, c, fp, ier);
    }

    // Part 2: the smoothing spline curve. The observation matrix is extended by the rows of
    // b, which say that the kth derivative has no jump at the interior knots, weighted by
    // 1/p. f(p), the sum of squared residuals, falls with p: p is searched for with
    // f(p) = s by rational interpolation.
    fpdisc(&t, n, k2, &mut b);
    let mut p1 = 0.0;
    let mut f1 = fp0 - s;
    let mut p3 = -1.0;
    let mut f3 = fpms;
    let mut p = 0.0;
    for row in a.iter().take(nk1 + 1).skip(1) {
        p += row[1];
    }
    let rn = nk1 as f64;
    p = rn / p;
    let mut ich1 = false;
    let mut ich3 = false;
    let n8 = n - nmin;
    for iter in 1..=MAXIT {
        let pinv = 1.0 / p;
        c.copy_from_slice(&z);
        for i in 1..=nk1 {
            g[i][k2] = 0.0;
            for j in 1..=k1 {
                g[i][j] = a[i][j];
            }
        }
        for it in 1..=n8 {
            for i in 1..=k2 {
                h[i] = b[it][i] * pinv;
            }
            for value in xi.iter_mut().take(idim + 1).skip(1) {
                *value = 0.0;
            }
            for j in it..=nk1 {
                let piv = h[1];
                let (cos, sin) = fpgivs(piv, &mut g[j][1]);
                let mut j1 = j;
                for j2 in 1..=idim {
                    fprota(cos, sin, &mut xi[j2], &mut c[j1]);
                    j1 += n;
                }
                if j == nk1 {
                    break;
                }
                let i2 = if j > n8 { nk1 - j } else { k1 };
                for i in 1..=i2 {
                    let i1 = i + 1;
                    fprota(cos, sin, &mut h[i1], &mut g[j][i1]);
                    h[i] = h[i1];
                }
                h[i2 + 1] = 0.0;
            }
        }
        let mut j1 = 1;
        for _ in 1..=idim {
            fpback(&g, &mut c[j1..j1 + nk1], nk1, k2);
            j1 += n;
        }
        // f(p).
        fp = 0.0;
        let mut l = k2;
        let mut jj = 0;
        for it in 1..=m {
            if !(u[it] < t[l] || l > nk1) {
                l += 1;
            }
            let mut l0 = l - k2;
            let mut term = 0.0;
            for _ in 1..=idim {
                let mut fac = 0.0;
                let mut j1 = l0;
                for j in 1..=k1 {
                    j1 += 1;
                    fac += c[j1] * q[it][j];
                }
                jj += 1;
                let d: f64 = fac - x[jj];
                term += d * d;
                l0 += n;
            }
            fp += term;
        }
        fpms = fp - s;
        if fpms.abs() < acc {
            return done(n, t, c, fp, ier);
        }
        if iter == MAXIT {
            return done(n, t, c, fp, 3);
        }
        // One more step.
        let p2 = p;
        let f2 = fpms;
        if !ich3 {
            if f2 - f3 <= acc {
                // The first p was too large.
                p3 = p2;
                f3 = f2;
                p *= CON4;
                if p <= p1 {
                    p = p1 * CON9 + p2 * CON1;
                }
                continue;
            }
            if f2 < 0.0 {
                ich3 = true;
            }
        }
        if !ich1 {
            if f1 - f2 <= acc {
                // The first p was too small.
                p1 = p2;
                f1 = f2;
                p /= CON4;
                if p3 < 0.0 {
                    continue;
                }
                if p >= p3 {
                    p = p2 * CON1 + p3 * CON9;
                }
                continue;
            }
            if f2 > 0.0 {
                ich1 = true;
            }
        }
        if f2 >= f1 || f2 <= f3 {
            return done(n, t, c, fp, 2);
        }
        p = fprati(&mut p1, &mut f1, p2, f2, &mut p3, &mut f3);
    }
    done(n, t, c, fp, 3)
}

/// Adds a knot in the interval with the largest sum of squared residuals that still has data
/// points inside, at the middle one of them.
fn fpknot(
    x: &[f64],
    t: &mut [f64],
    n: &mut usize,
    fpint: &mut [f64],
    nrdata: &mut [usize],
    nrint: &mut usize,
    istart: usize,
) {
    let k = (*n - *nrint - 1) / 2;
    let mut fpmax = 0.0;
    let mut jbegin = istart;
    let mut found: Option<(usize, usize, usize)> = None;
    for j in 1..=*nrint {
        let jpoint = nrdata[j];
        if !(fpmax >= fpint[j] || jpoint == 0) {
            fpmax = fpint[j];
            found = Some((j, jpoint, jbegin));
        }
        jbegin += jpoint + 1;
    }
    if let Some((number, maxpt, maxbeg)) = found {
        let ihalf = maxpt / 2 + 1;
        let nrx = maxbeg + ihalf;
        let next = number + 1;
        for j in next..=*nrint {
            let jj = next + *nrint - j;
            fpint[jj + 1] = fpint[jj];
            nrdata[jj + 1] = nrdata[jj];
            let jk = jj + k;
            t[jk + 1] = t[jk];
        }
        nrdata[number] = ihalf - 1;
        nrdata[next] = maxpt - ihalf;
        let am = maxpt as f64;
        let an = nrdata[number] as f64;
        fpint[number] = fpmax * an / am;
        let an = nrdata[next] as f64;
        fpint[next] = fpmax * an / am;
        let jk = next + k;
        t[jk] = x[nrx];
    }
    *n += 1;
    *nrint += 1;
}

/// The jumps of the kth derivative of the B-splines at the interior knots.
fn fpdisc(t: &[f64], n: usize, k2: usize, b: &mut [Vec<f64>]) {
    let k1 = k2 - 1;
    let k = k1 - 1;
    let nk1 = n - k1;
    let nrint = nk1 - k;
    let an = nrint as f64;
    let fac = an / (t[nk1 + 1] - t[k1]);
    let mut h = [0.0; 13];
    for l in k2..=nk1 {
        let lmk = l - k1;
        for j in 1..=k1 {
            let ik = j + k1;
            let lj = l + j;
            let lk = lj - k2;
            h[j] = t[l] - t[lk];
            h[ik] = t[l] - t[lj];
        }
        let mut lp = lmk;
        for j in 1..=k2 {
            let mut jk = j;
            let mut prod = h[j];
            for _ in 1..=k {
                jk += 1;
                prod = prod * h[jk] * fac;
            }
            let lk = lp + k1;
            b[lmk][j] = (t[lk] - t[lp]) / prod;
            lp += 1;
        }
    }
}

/// The parameters of a Givens rotation; `ww` becomes the rotated diagonal element.
fn fpgivs(piv: f64, ww: &mut f64) -> (f64, f64) {
    let store = piv.abs();
    let dd = if store >= *ww {
        store * (1.0 + (*ww / piv) * (*ww / piv)).sqrt()
    } else {
        *ww * (1.0 + (piv / *ww) * (piv / *ww)).sqrt()
    };
    let cos = *ww / dd;
    let sin = piv / dd;
    *ww = dd;
    (cos, sin)
}

/// Applies a Givens rotation to `a` and `b`.
fn fprota(cos: f64, sin: f64, a: &mut f64, b: &mut f64) {
    let stor1 = *a;
    let stor2 = *b;
    *b = cos * stor2 + sin * stor1;
    *a = cos * stor1 - sin * stor2;
}

/// Solves `a c = z` for an upper triangular `a` of bandwidth `k`, in place: `c` comes in
/// holding `z`. `c[0]` is the first unknown, the matrix counts from 1.
fn fpback(a: &[Vec<f64>], c: &mut [f64], n: usize, k: usize) {
    let k1 = k - 1;
    c[n - 1] /= a[n][1];
    let mut i = n - 1;
    for j in 2..=n {
        let mut store = c[i - 1];
        let i1 = if j <= k1 { j - 1 } else { k1 };
        let mut m = i;
        for l in 1..=i1 {
            m += 1;
            store -= c[m - 1] * a[i][l + 1];
        }
        c[i - 1] = store / a[i][1];
        i -= 1;
    }
}

/// The `k + 1` B-splines of degree `k` that are not zero on `t[l] <= x < t[l + 1]`, by the
/// recurrence of de Boor and Cox.
fn fpbspl(t: &[f64], k: usize, x: f64, l: usize, h: &mut [f64; 21]) {
    let mut hh = [0.0; 20];
    h[1] = 1.0;
    for j in 1..=k {
        hh[1..=j].copy_from_slice(&h[1..=j]);
        h[1] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li] == t[lj] {
                h[i + 1] = 0.0;
                continue;
            }
            let f = hh[i] / (t[li] - t[lj]);
            h[i] += f * (t[li] - x);
            h[i + 1] = f * (x - t[lj]);
        }
    }
}

/// The p at which the rational function through three points of f(p) is zero. Moves the
/// bracket `(p1, f1)`, `(p3, f3)` up to `(p2, f2)`; `p3 <= 0` stands for infinity.
fn fprati(p1: &mut f64, f1: &mut f64, p2: f64, f2: f64, p3: &mut f64, f3: &mut f64) -> f64 {
    let p = if *p3 > 0.0 {
        let h1 = *f1 * (f2 - *f3);
        let h2 = f2 * (*f3 - *f1);
        let h3 = *f3 * (*f1 - f2);
        -(*p1 * p2 * h3 + p2 * *p3 * h1 + *p3 * *p1 * h2) / (*p1 * h1 + p2 * h2 + *p3 * h3)
    } else {
        (*p1 * (*f1 - *f3) * f2 - p2 * (f2 - *f3) * *f1) / ((*f1 - f2) * *f3)
    };
    if f2 < 0.0 {
        *p3 = p2;
        *f3 = f2;
    } else {
        *p1 = p2;
        *f1 = f2;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// The points the reference values were computed for with scipy 1.15.3:
    /// `splprep(points.T, s=s, k=3, full_output=True)` and `splev([0, 0.37, 1], tck)`.
    fn points(n: usize) -> Vec<[f64; 3]> {
        let rounded = |v: f64| (v * 1e6).round() / 1e6;
        (0..n)
            .map(|i| {
                let a = 2.2 * i as f64 / (n - 1) as f64;
                [
                    rounded(a.cos() * (1.0 + 0.1 * (5.0 * a).sin())),
                    rounded(a.sin()),
                    rounded(0.3 * a + 0.05 * (7.0 * a).cos()),
                ]
            })
            .collect()
    }

    fn assert_curve(
        curve: &SplineCurve<3>,
        t: &[f64],
        c: [&[f64]; 3],
        fp: f64,
        at_0_037_1: [[f64; 3]; 3],
    ) {
        assert_eq!(curve.k, 3);
        assert_eq!(curve.warning, None);
        assert_eq!(curve.t.len(), t.len());
        for (got, want) in curve.t.iter().zip(t) {
            assert_relative_eq!(*got, *want, epsilon = 1e-12);
        }
        for d in 0..3 {
            assert_eq!(curve.c[d].len(), c[d].len());
            for (got, want) in curve.c[d].iter().zip(c[d]) {
                assert_relative_eq!(*got, *want, epsilon = 1e-9);
            }
        }
        assert_relative_eq!(curve.fp, fp, epsilon = 1e-9);
        for (got, want) in curve.splev(&[0.0, 0.37, 1.0]).iter().zip(at_0_037_1) {
            for d in 0..3 {
                assert_relative_eq!(got[d], want[d], epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn interpolating_curve_is_the_one_of_scipy() {
        let data = points(5);
        let curve = splprep(&data, 0.0, 3).unwrap();
        assert_curve(
            &curve,
            &[0.0, 0.0, 0.0, 0.0, 0.5291012561003889, 1.0, 1.0, 1.0, 1.0],
            [
                &[
                    1.0,
                    1.057187243249502,
                    0.5071077032737941,
                    -0.23407398972390514,
                    -0.529652,
                ],
                &[
                    0.0,
                    0.4511033364698396,
                    0.9888120197274878,
                    1.0660746493325397,
                    0.808496,
                ],
                &[
                    0.05,
                    0.04630801035155129,
                    0.3276050312361335,
                    0.5863685052142074,
                    0.612352,
                ],
            ],
            0.0,
            [
                [1.0, 0.0, 0.05],
                [0.7098833421828721, 0.7148474434974015, 0.2117030217103648],
                [-0.529652, 0.808496, 0.612352],
            ],
        );
        // It passes through every point, at the point's own parameter.
        for (on_curve, point) in curve.splev(&curve.u).iter().zip(&data) {
            for d in 0..3 {
                assert_relative_eq!(on_curve[d], point[d], epsilon = 1e-12);
            }
        }
        assert_eq!((curve.u[0], curve.u[4]), (0.0, 1.0));
    }

    #[test]
    fn smoothing_curve_is_the_one_of_scipy() {
        // One knot inside: the smoothing iteration ran.
        let curve = splprep(&points(9), 0.01, 3).unwrap();
        assert_curve(
            &curve,
            &[0.0, 0.0, 0.0, 0.0, 0.5328512620154431, 1.0, 1.0, 1.0, 1.0],
            [
                &[
                    1.0211783687007465,
                    1.0871557112127181,
                    0.5250396282297398,
                    -0.2665816776132148,
                    -0.5215599489332879,
                ],
                &[
                    0.009650958440001326,
                    0.38216662812070057,
                    1.0241359045365352,
                    1.052793397985255,
                    0.813263164819853,
                ],
                &[
                    0.044063837927066994,
                    0.06650720186648412,
                    0.3137102406336819,
                    0.5738975631368108,
                    0.6252626763345651,
                ],
            ],
            0.009998837820689133,
            [
                [
                    1.0211783687007465,
                    0.009650958440001326,
                    0.044063837927066994,
                ],
                [0.7304804361529879, 0.6935077804966042, 0.21353396717643866],
                [-0.5215599489332879, 0.813263164819853, 0.6252626763345651],
            ],
        );
    }

    #[test]
    fn a_large_smoothing_gives_the_least_squares_polynomial_of_scipy() {
        let curve = splprep(&points(12), 0.05, 3).unwrap();
        assert_curve(
            &curve,
            &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            [
                &[
                    1.0300160724468703,
                    1.124888829672766,
                    0.015356816886859243,
                    -0.5188131631760503,
                ],
                &[
                    0.01195090879782423,
                    0.693907811862873,
                    1.3205759462788984,
                    0.8145843754806181,
                ],
                &[
                    0.04413089620227998,
                    0.089381643498015,
                    0.5078129767278197,
                    0.6277584611410783,
                ],
            ],
            0.013866276075593936,
            [
                [1.0300160724468703, 0.01195090879782423, 0.04413089620227998],
                [0.7308263217826931, 0.6916439038660331, 0.21360257242424535],
                [-0.5188131631760503, 0.8145843754806181, 0.6277584611410783],
            ],
        );
    }

    #[test]
    fn unusable_input_is_refused() {
        let invalid = Err("Invalid inputs.".to_string());
        // Fewer points than the degree needs.
        assert_eq!(splprep(&points(3), 0.0, 3), invalid);
        // Two successive points at the same place.
        let repeated = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 1.0],
        ];
        assert_eq!(splprep(&repeated, 0.0, 3), invalid);
        assert_eq!(splprep(&points(6), -1.0, 3), invalid);
        assert_eq!(splprep(&points(6), f64::NAN, 3), invalid);
        assert_eq!(splprep(&points(6), 0.0, 0), invalid);
        assert_eq!(splprep(&points(6), 0.0, 6), invalid);
        assert_eq!(splprep(&[[0.0; 3]; 6], 0.0, 3), invalid);
    }

    #[test]
    fn points_on_a_line_stay_on_it() {
        let data: Vec<[f64; 2]> = [0.0, 1.0, 3.0, 4.0, 7.0, 10.0]
            .iter()
            .map(|&x| [x, 2.0 * x + 1.0])
            .collect();
        for s in [0.0, 0.5] {
            let curve = splprep(&data, s, 3).unwrap();
            for (u, point) in [0.0, 0.25, 0.5, 1.0]
                .iter()
                .zip(curve.splev(&[0.0, 0.25, 0.5, 1.0]))
            {
                assert_relative_eq!(point[0], 10.0 * u, epsilon = 1e-9);
                assert_relative_eq!(point[1], 20.0 * u + 1.0, epsilon = 1e-9);
            }
        }
    }
}
