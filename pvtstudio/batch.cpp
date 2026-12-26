// PVTStudio fixed-temperature batch flash. SI, double precision.
// The scalar Python implementation remains the fallback for difficult states.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
using namespace std;
constexpr int N = 40, M = N + 1;
using Vec = double[M];
using Mat = double[M][M];
inline double dot(int n, const double *a, const double *b) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
// In-place pivoted elimination with multiple right hand sides.
bool solve(int n, Mat A, Mat B, int nrhs) {
    for (int k = 0; k < n; k++) {
        int best = k;
        for (int i = k + 1; i < n; i++)
            if (abs(A[i][k]) > abs(A[best][k]))
                best = i;
        if (!(abs(A[best][k]) > 1.e-14))
            return false;
        if (best != k) {
            for (int j = k; j < n; j++)
                swap(A[k][j], A[best][j]);
            for (int j = 0; j < nrhs; j++)
                swap(B[k][j], B[best][j]);
        }
        for (int i = k + 1; i < n; i++) {
            double f = A[i][k] / A[k][k];
            if (!f)
                continue;
            for (int j = k + 1; j < n; j++)
                A[i][j] -= f * A[k][j];
            for (int j = 0; j < nrhs; j++)
                B[i][j] -= f * B[k][j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        for (int k = i + 1; k < n; k++)
            for (int j = 0; j < nrhs; j++)
                B[i][j] -= A[i][k] * B[k][j];
        for (int j = 0; j < nrhs; j++)
            B[i][j] /= A[i][i];
    }
    return true;
}

struct Fluid {
    int n, ref;
    double rt, T, d, e;
    const double *a, *b, *c, *tc, *pc, *mw, *vc, *visvc, *sqrtm, *low, *wilson;
    Fluid(int count, int reference, const double *data) : n(count), ref(reference) {
        rt = data[0];
        T = data[1];
        d = data[2];
        e = data[3];
        a = data + 4;
        b = a + n * n;
        c = b + n;
        tc = c + n;
        pc = tc + n;
        mw = pc + n;
        vc = mw + n;
        visvc = vc + n;
        sqrtm = visvc + n;
        low = sqrtm + n;
        wilson = low + n;
    }
};

struct Phase {
    Vec ax, phi, dv, dm;
    Mat df;
    double v, mu, Z, A, B, L;
    // Generalized cubic with analytic real roots, selecting the lowest Gibbs energy.
    bool eval(const Fluid &f, double p, const double *x, bool deriv = false,
              bool need_df = true, bool need_pressure = true) {
        const int n = f.n;
        for (int i = 0; i < n; i++)
            ax[i] = p * dot(n, f.a + i * n, x);
        A = dot(n, x, ax);
        B = p * dot(n, x, f.b);
        double s = f.d + f.e, q = f.d * f.e;
        double a = (s - 1) * B - 1, b = A + q * B * B - s * B * (1 + B), c = -B * (A + q * B * (1 + B));
        double u = b / 3 - a * a / 9, t = (a * b / 3 - c) / 2 - a * a * a / 27;
        double disc = t * t + u * u * u;
        if (disc >= 0) {
            double r = cbrt(t + copysign(sqrt(disc), t));
            Z = r - (r ? u / r : 0) - a / 3;
        } else {
            double r = sqrt(-u), theta = acos(clamp(t / (r * r * r), -1., 1.)) / 3;
            Z = 2 * r * cos(theta) - a / 3;
            double zmin = 2 * r * cos(theta + 2.09439510239319549) - a / 3;
            auto gibbs = [&](double z) {
                return z - 1 - log(z - B) - A * log((z + f.d * B) / (z + f.e * B)) / ((f.d - f.e) * B);
            };
            if (zmin > B && gibbs(zmin) < gibbs(Z))
                Z = zmin;
        }
        double slope = (3 * Z + 2 * a) * Z + b;
        if (!(Z > B && abs(slope) > 1e-12))
            return false;
        Z -= (((Z + a) * Z + b) * Z + c) / slope;
        if (!(Z > B))
            return false;
        L = log1p((f.d - f.e) * B / (Z + f.e * B)) / ((f.d - f.e) * B);
        double ln = log(Z - B), ratio = p / B;
        for (int i = 0; i < n; i++) {
            double r = f.b[i] * ratio;
            phi[i] = r * (Z - 1) - ln - (2 * ax[i] - A * r) * L;
        }
        if (!deriv)
            return true;
        slope = (3 * Z + 2 * a) * Z + b;
        v = Z * f.rt / p - dot(n, f.c, x);
        if (!(v > 0))
            return false;
        // Column n differentiates pressure, columns [0,n) differentiate composition.
        for (int j = 0; j < n + int(need_pressure); j++) {
            bool pressure = j == n;
            double dA = pressure ? A / p : 2 * ax[j], dB = pressure ? B / p : p * f.b[j];
            double dz =
                -((Z - B) * dA +
                  ((s - 1) * Z * Z + (2 * q * B - s * (1 + 2 * B)) * Z - A - q * B * (2 + 3 * B)) * dB) /
                slope;
            dv[j] = f.rt / p * (dz - (pressure ? Z / p : 0)) - (pressure ? 0 : f.c[j]);
            // The feed only needs the volume tangent, never fugacity derivatives.
            if (!need_df)
                continue;
            double dL =
                ((dz + f.d * dB) / (Z + f.d * B) - (dz + f.e * dB) / (Z + f.e * B)) / ((f.d - f.e) * B) -
                L * dB / B;
            for (int i = 0; i < n; i++) {
                double r = f.b[i] * ratio, dr = pressure ? 0 : -r * dB / B;
                double da = pressure ? ax[i] / p : p * f.a[i * n + j];
                df[i][j] = dr * (Z - 1) + r * dz - (dz - dB) / (Z - B) - (2 * da - dA * r - A * dr) * L -
                           (2 * ax[i] - A * r) * dL;
            }
        }
        return true;
    }
    void viscosity(const Fluid &f, const double *x) {
        int n = f.n;
        double S = dot(n, f.sqrtm, x), dil = dot(n, f.low, x) / S;
        double tc = dot(n, f.tc, x), pc = dot(n, f.pc, x), mw = dot(n, f.mw, x);
        double scale = sqrt(1000 * mw) * pow(pc / 101325., 2. / 3) / pow(tc, 1. / 6);
        double r = dot(n, f.visvc, x) / v;
        double y = .1023 + r * (.023364 + r * (.058533 + r * (-.040758 + .0093324 * r)));
        double dy = .023364 + r * (2 * .058533 + r * (-3 * .040758 + 4 * .0093324 * r));
        double correction = (y * y * y * y - 1.e-4) * scale;
        mu = (dil + correction) * .001;
        for (int j = 0; j <= n; j++) {
            double dr = ((j == n ? 0 : f.visvc[j]) - r * dv[j]) / v;
            double a =
                j == n
                    ? 0
                    : (f.low[j] - dil * f.sqrtm[j]) / S +
                          correction * (.5 * f.mw[j] / mw + 2 * f.pc[j] / (3 * pc) - f.tc[j] / (6 * tc));
            dm[j] = .001 * (a + 4 * y * y * y * dy * scale * dr);
        }
    }
};

struct Flash {
    Phase oil, gas, base;
    Vec x, y, K, den, logK, dxdu, dxdb, seed;
    Mat A, B;
    double beta;
    // Wilson-started tangent-plane trials. Newton acceleration at slow stationary points.
    bool trial(const Fluid &f, double p, const double *z, double dir, double &tpd) {
        int n = f.n;
        Vec h, w;
        const double lp = log(p);
        for (int i = 0; i < n; i++)
            h[i] = dir * (f.wilson[i] - lp);
        for (int it = 0; it < 1600; it++) {
            double sum = 0;
            for (int i = 0; i < n; i++)
                sum += (w[i] = z[i] * exp(clamp(h[i], -80., 80.)));
            for (int i = 0; i < n; i++)
                w[i] /= sum;
            bool accelerate = it >= 9 && it < 25 && it % 2 == 1;
            if (!oil.eval(f, p, w, accelerate, true, false))
                return false;
            double err = 0;
            for (int i = 0; i < n; i++) {
                B[i][0] = base.phi[i] - oil.phi[i] - h[i];
                err = max(err, abs(B[i][0]));
            }
            if (err < 2.e-11) {
                tpd = -log(sum);
                // Restore the nonstationary part of the tangent-plane distance.
                for (int i = 0; i < n; i++)
                    tpd -= w[i] * B[i][0];
                // A nontrivial shallow trial can still correspond to a finite
                // split. Route it to the scalar extended-precision TPD check.
                if (abs(tpd) <= 2.e-13) {
                    double extent = 0.;
                    for (int i = 0; i < n; ++i)
                        extent = max(extent, abs(h[i]));
                    if (extent > 1.e-5 && extent < .5)
                        return false;
                }
                if (tpd < -1.e-9) {
                    double sign = dot(n, w, f.mw) < dot(n, z, f.mw) ? 1 : -1;
                    for (int i = 0; i < n; i++)
                        seed[i] = sign * h[i];
                }
                return isfinite(tpd);
            }
            if (accelerate) {
                for (int i = 0; i < n; i++) {
                    double avg = dot(n, oil.df[i], w);
                    for (int j = 0; j < n; j++)
                        A[i][j] = (i == j) + (oil.df[i][j] - avg) * w[j];
                }
                if (!solve(n, A, B, 1))
                    return false;
                double step = 0;
                for (int i = 0; i < n; i++)
                    step = max(step, abs(B[i][0]));
                if (step > 2)
                    for (int i = 0; i < n; i++)
                        B[i][0] = base.phi[i] - oil.phi[i] - h[i];
            }
            for (int i = 0; i < n; i++)
                h[i] += B[i][0];
        }
        return false;
    }
    void matrix(int n) {
        for (int j = 0; j < n; j++) {
            dxdu[j] = -x[j] * beta * K[j] / den[j];
            dxdb[j] = -x[j] * (K[j] - 1) / den[j];
            A[n][j] = y[j] + (K[j] - 1) * dxdu[j];
        }
        A[n][n] = 0;
        for (int i = 0; i < n; i++) {
            A[i][n] = 0;
            for (int j = 0; j < n; j++) {
                double d = gas.df[i][j] * K[j] - oil.df[i][j];
                A[i][j] = (i == j) + d * dxdu[j] + gas.df[i][j] * y[j];
                A[i][n] += d * dxdb[j];
            }
            A[n][n] += (K[i] - 1) * dxdb[i];
        }
    }
    bool split(const Fluid &f, double p, const double *z, const double *warm) {
        int n = f.n;
        const double lp = warm ? 0. : log(p);
        for (int i = 0; i < n; i++)
            logK[i] = warm ? warm[i] : f.wilson[i] - lp;
        beta = .5;
        for (int it = 0; it < 70; it++) {
            double r0 = 0, r1 = 0;
            for (int i = 0; i < n; i++) {
                K[i] = exp(clamp(logK[i], -80., 80.));
                r0 += z[i] * (K[i] - 1);
                r1 += z[i] * (1 - 1 / K[i]);
            }
            if (r0 <= 0)
                beta = 0;
            else if (r1 >= 0)
                beta = 1;
            else {
                double lo = 0, hi = 1;
                if (beta <= 0 || beta >= 1)
                    beta = .5;
                for (int k = 0; k < 70; k++) {
                    double g = 0, dg = 0;
                    for (int i = 0; i < n; i++) {
                        double a = (K[i] - 1) / ((1 - beta) + beta * K[i]);
                        g += z[i] * a;
                        dg += z[i] * a * a;
                    }
                    if (abs(g) < 1e-14)
                        break;
                    if (g > 0)
                        lo = beta;
                    else
                        hi = beta;
                    double next = beta + g / dg;
                    beta = (next > lo && next < hi) ? next : (lo + hi) / 2;
                }
            }
            double sx = 0, sy = 0;
            for (int i = 0; i < n; i++) {
                den[i] = (1 - beta) + beta * K[i];
                sx += (x[i] = z[i] / den[i]);
                sy += (y[i] = x[i] * K[i]);
            }
            for (int i = 0; i < n; i++) {
                x[i] /= sx;
                y[i] /= sy;
            }
            bool interior = beta > 0 && beta < 1;
            bool accel = interior && (warm || it >= 4);
            if (!oil.eval(f, p, x, accel) || !gas.eval(f, p, y, accel))
                return false;
            double err = 0, diff = 0;
            for (int i = 0; i < n; i++) {
                B[i][0] = oil.phi[i] - gas.phi[i] - logK[i];
                err = max(err, abs(B[i][0]));
                diff = max(diff, abs(y[i] - x[i]));
            }
            if (err < 2e-13) {
                if (!interior || diff < 1e-8 || abs(sx - sy) > 1e-10 ||
                    dot(n, x, f.mw) < dot(n, y, f.mw))
                    return false;
                if (!accel && (!oil.eval(f, p, x, true) || !gas.eval(f, p, y, true)))
                    return false;
                return true;
            }
            if (accel) {
                matrix(n);
                B[n][0] = 0;
                if (!solve(n + 1, A, B, 1))
                    return false;
                double step = 0;
                for (int j = 0; j < n; j++)
                    step = max(step, abs(B[j][0]));
                if (step > 3)
                    for (int i = 0; i < n; i++)
                        B[i][0] = oil.phi[i] - gas.phi[i] - logK[i];
            }
            for (int i = 0; i < n; i++)
                logK[i] += B[i][0];
        }
        return false;
    }

    bool run(const Fluid &f, double p, const double *z, double *warm, double **out, int row) {
        int n = f.n, m = n + 1;
        if (!(p > 0) || !base.eval(f, p, z, true, false))
            return false;
        double a, b;
        if (!trial(f, p, z, 1, a) || !trial(f, p, z, -1, b))
            return false;
        // Shallow instability and short tie lines require the refined
        // scalar calculation before evaluating transport derivatives.
        if (min(a, b) < -1.e-13 && min(a, b) >= -1.e-9)
            return false;
        bool two = min(a, b) < -1.e-9;
        if (two) {
            if (!(isfinite(warm[0]) && split(f, p, z, warm)) && !split(f, p, z, seed) &&
                !split(f, p, z, nullptr))
                return false;
            double extent = 0;
            for (int i = 0; i < n; ++i)
                extent = max(extent, abs(logK[i]));
            if (extent < 0.5)
                return false;
            copy(logK, logK + n, warm);
            matrix(n);
            // Differentiate log K and Rachford-Rice with one dependent component.
            for (int i = 0; i < n; i++) {
                B[i][0] = oil.df[i][n] - gas.df[i][n];
                B[i][1] = 0;
                int r = f.ref;
                for (int j = 0; j < n; j++)
                    if (j != r) {
                        B[i][j + 2 - (j > r)] = (oil.df[i][j] - gas.df[i][j] * K[j]) / den[j] -
                                                (oil.df[i][r] - gas.df[i][r] * K[r]) / den[r];
                    }
            }
            B[n][0] = B[n][1] = 0;
            for (int j = 0; j < n; j++)
                if (j != f.ref)
                    B[n][j + 2 - (j > f.ref)] = (K[f.ref] - 1) / den[f.ref] - (K[j] - 1) / den[j];
            if (!solve(m, A, B, m))
                return false;
        } else {
            warm[0] = NAN;
            beta = base.Z * f.rt / p < dot(n, z, f.vc) && f.T <= dot(n, z, f.tc) ? 0 : 1;
        }
        for (int k = 0; k < 2; k++) {
            double frac = k ? beta : 1 - beta;
            if (!frac)
                continue;
            int off = 2 * row + k;
            Phase &ph = two ? (k ? gas : oil) : base;
            const double *comp = two ? (k ? y : x) : z;
            ph.viscosity(f, comp);
            if (!(ph.mu > 0 && ph.v > 0))
                return false;
            out[0][off] = frac * ph.v;
            out[4][off] = ph.mu;
            for (int i = 0; i < n; i++)
                out[2][off * n + i] = comp[i] / ph.v;
            out[6][off] = dot(n, f.mw, comp) / ph.v;
            for (int j = 0; j < m; j++) {
                Vec dx;
                int basis = j - 2 + (j - 2 >= f.ref);
                for (int i = 0; i < n; i++) {
                    double dz = j < 2 ? 0 : double(i == basis) - (i == f.ref);
                    double dl = two ? dz / den[i] + dxdu[i] * B[i][j] + dxdb[i] * B[n][j] : dz;
                    dx[i] = two && k ? K[i] * dl + y[i] * B[i][j] : dl;
                }
                double dv = dot(n, dx, ph.dv) + (j == 0 ? ph.dv[n] : 0);
                double db = two ? (k ? 1 : -1) * B[n][j] : 0;
                out[1][off * m + j] = frac * dv + ph.v * db;
                out[5][off * m + j] = dot(n, dx, ph.dm) + (j == 0 ? ph.dm[n] : 0);
                out[7][off * m + j] = (dot(n, f.mw, dx) - out[6][off] * dv) / ph.v;
                for (int i = 0; i < n; i++)
                    out[3][(off * n + i) * m + j] = (dx[i] - out[2][off * n + i] * dv) / ph.v;
            }
        }
        if (!two) {
            int src = 2 * row + int(beta), dst = 2 * row + 1 - int(beta);
            out[6][dst] = out[6][src];
            copy(out[7] + src * m, out[7] + (src + 1) * m, out[7] + dst * m);
        }
        return true;
    }
};

extern "C" __declspec(dllexport) int flash_batch(int n, int ref, int cells, int nt, const double *params,
                                                 const double *p, const double *z, double *warm,
                                                 double **out, int *failed) {
    if (n < 2 || n > N || ref < 0 || ref >= n)
        return -1;
    Fluid fluid(n, ref, params);
#pragma omp parallel num_threads(nt) if (cells > 32)
    {
        Flash work;
#pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < cells; i++)
            failed[i] = !work.run(fluid, p[i], z + i * n, warm + i * n, out, i);
    }
    return 0;
}
