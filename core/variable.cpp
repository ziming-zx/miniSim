// General block operations; no black-oil phase assumptions.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
#define API extern "C" __declspec(dllexport)
using Read = const double *;
static bool inverse(int m, double *a, double *b) {
    fill(b, b + m * m, 0.);
    for (int i = 0; i < m; i++)
        b[i * m + i] = 1;
    for (int k = 0; k < m; k++) {
        int l = k;
        for (int r = k + 1; r < m; r++)
            if (abs(a[r * m + k]) > abs(a[l * m + k]))
                l = r;
        if (!(abs(a[l * m + k]) > 1e-35))
            return false;
        if (l != k)
            for (int j = 0; j < m; j++) {
                swap(a[l * m + j], a[k * m + j]);
                swap(b[l * m + j], b[k * m + j]);
            }
        double s = 1 / a[k * m + k];
        for (int j = 0; j < m; j++) {
            a[k * m + j] *= s;
            b[k * m + j] *= s;
        }
        for (int r = 0; r < m; r++)
            if (r != k) {
                double x = a[r * m + k];
                if (x == 0)
                    continue;
                for (int j = 0; j < m; j++) {
                    a[r * m + j] -= x * a[k * m + j];
                    b[r * m + j] -= x * b[k * m + j];
                }
            }
    }
    return true;
}

static void product(int m, Read a, Read b, double *__restrict dst, double scale = 1.) {
    for (int i = 0; i < m; i++)
        for (int k = 0; k < m; k++) {
            double t = scale * a[i * m + k];
            if (t == 0.)
                continue;
            for (int j = 0; j < m; j++)
                dst[i * m + j] += t * b[k * m + j];
        }
}
// Fixed trip counts let the compiler unroll short row products without
// changing their summation order. Retain the arbitrary block size path.
template <int Width>
static inline void small_mv(Read a, Read b, double *__restrict dst, double scale) {
    for (int i = 0; i < Width; i++) {
        double v = 0;
        for (int j = 0; j < Width; j++)
            v += a[i * Width + j] * b[j];
        dst[i] += scale * v;
    }
}
static void mv(int m, Read a, Read b, double *__restrict dst, double scale) {
    switch (m) {
        case 3: return small_mv<3>(a, b, dst, scale);
        case 4: return small_mv<4>(a, b, dst, scale);
        case 5: return small_mv<5>(a, b, dst, scale);
        case 6: return small_mv<6>(a, b, dst, scale);
        case 7: return small_mv<7>(a, b, dst, scale);
        case 8: return small_mv<8>(a, b, dst, scale);
        case 9: return small_mv<9>(a, b, dst, scale);
        case 10: return small_mv<10>(a, b, dst, scale);
    }
    for (int i = 0; i < m; i++) {
        double v = 0;
        for (int j = 0; j < m; j++)
            v += a[i * m + j] * b[j];
        dst[i] += scale * v;
    }
}

// When the caller owns a disposable Jacobian, scale each row in place.
API int scale_and_pack(int n, int m, int nt, const int *ptr, const int *diag, Read data, Read rhs,
                       Read cols, double *scaled, double *b, double *packed) {
    int size = m * m, bad = 0;
#pragma omp parallel num_threads(nt) reduction(+ : bad) if (n > 200)
    {
        vector<double> work(2 * size);
        auto a = work.data(), inv = a + size;
#pragma omp for
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < size; j++)
                a[j] = data[diag[i] * size + j] * cols[j % m];
            if (!inverse(m, a, inv)) {
                bad++;
                continue;
            }
            fill(b + i * m, b + (i + 1) * m, 0.);
            mv(m, inv, rhs + i * m, b + i * m, -1.);
            for (int k = ptr[i]; k < ptr[i + 1]; k++) {
                double *dst = scaled + k * size;
                Read src = data + k * size;
                if (src == dst && k != diag[i]) {
                    copy(src, src + size, a);
                    src = a;
                }
                fill(dst, dst + size, 0.);
                if (k == diag[i]) {
                    for (int j = 0; j < m; j++)
                        dst[j * m + j] = 1;
                } else {
                    product(m, inv, src, dst);
                    for (int j = 0; j < m; j++)
                        dst[j * m] *= cols[0];
                }
                if (packed)
                    for (int j = 0; j < m; j++)
                        packed[k * m + j] = dst[j * m];
            }
        }
    }
    return bad;
}

API int scale_blocks(int n, int m, int nt, const int *ptr, const int *diag, Read data, Read rhs,
                     Read cols, double *scaled, double *b) {
    return scale_and_pack(n, m, nt, ptr, diag, data, rhs, cols, scaled, b, nullptr);
}

// Sorted BSR. Eliminate only blocks existing in the original pattern.
// Every nonzero (i,j) orders min(i,j) before max(i,j), including
// asymmetric graphs. Thus these levels work for both triangular sweeps.
API int ilu_levels(int n, const int *ptr, const int *col, const int *diag,
                   int *offset, int *rows) {
    vector<int> level(n, 0);
    int count = 0;
    for (int i = 0; i < n; i++) {
        for (int k = ptr[i]; k < diag[i]; k++)
            level[i] = max(level[i], level[col[k]] + 1);
        for (int k = diag[i] + 1; k < ptr[i + 1]; k++)
            level[col[k]] = max(level[col[k]], level[i] + 1);
        count = max(count, level[i] + 1);
    }
    fill(offset, offset + count + 1, 0);
    for (int v : level)
        offset[v + 1]++;
    for (int i = 0; i < count; i++)
        offset[i + 1] += offset[i];
    vector<int> next(offset, offset + count);
    for (int i = 0; i < n; i++)
        rows[next[level[i]]++] = i;
    return count;
}

static bool factor_row(int i, int m, const int *ptr, const int *col, const int *diag,
                       double *lu, vector<double>& tmp, const int *shift = nullptr) {
    int size = m * m;
    const int lo = shift ? shift[2 * i] : 0;
    const int hi = shift ? shift[2 * i + 1] : 0;
    for (int k = ptr[i]; k < diag[i]; k++) {
        int r = col[k];
        double *lower = lu + (k + lo) * size;
        const int upper = shift ? shift[2 * r + 1] : 0;
        fill(tmp.begin(), tmp.end(), 0.);
        product(m, lower, lu + (diag[r] + upper) * size, tmp.data());
        copy(tmp.begin(), tmp.end(), lower);
        int a = k + 1;
        for (int j = diag[r] + 1; j < ptr[r + 1]; j++) {
            while (a < ptr[i + 1] && col[a] < col[j])
                a++;
            if (a == ptr[i + 1])
                break;
            if (col[a] == col[j])
                product(m, lower, lu + (j + upper) * size,
                        lu + (a + (a < diag[i] ? lo : hi)) * size, -1);
        }
    }
    double *d = lu + (diag[i] + hi) * size;
    if (!inverse(m, d, tmp.data()))
        return false;
    copy(tmp.begin(), tmp.end(), d);
    return true;
}

API int factor(int n, int m, const int *ptr, const int *col, const int *diag, double *lu) {
    vector<double> tmp(m * m);
    for (int i = 0; i < n; i++)
        if (!factor_row(i, m, ptr, col, diag, lu, tmp))
            return 1;
    return 0;
}

API int factor_levels(int count, int m, int nt, const int *ptr, const int *col, const int *diag,
                      double *lu, const int *offset, const int *rows) {
    int bad = 0;
#pragma omp parallel num_threads(nt) reduction(+ : bad)
    {
        vector<double> tmp(m * m);
        for (int l = 0; l < count; l++) {
#pragma omp for schedule(static)
            for (int a = offset[l]; a < offset[l + 1]; a++)
                if (!factor_row(rows[a], m, ptr, col, diag, lu, tmp))
                    bad++;
        }
    }
    return bad;
}

// Store lower rows in forward level order and diagonal/upper rows
// in reverse level order. Column indices remain in the original ordering.
API int factor_stream(int count, int m, int nt, const int *ptr, const int *col, const int *diag,
                      double *lu, const int *offset, const int *rows, int *shift, Read data) {
    int n = offset[count], lo = 0, hi = ptr[n], size = m * m, bad = 0;
    for (int a = 0; a < n; ++a) {
        int i = rows[a];
        hi -= ptr[i + 1] - diag[i];
        shift[2*i] = lo - ptr[i];
        shift[2*i + 1] = hi - diag[i];
        lo += diag[i] - ptr[i];
    }
#pragma omp parallel num_threads(nt) reduction(+ : bad)
    {
        vector<double> tmp(size);
        for (int l = 0; l < count; ++l) {
#pragma omp for schedule(static)
            for (int a = offset[l]; a < offset[l+1]; ++a) {
                int i = rows[a];
                copy(data + ptr[i]*size, data + diag[i]*size,
                     lu + (ptr[i] + shift[2*i])*size);
                copy(data + diag[i]*size, data + ptr[i+1]*size,
                     lu + (diag[i] + shift[2*i+1])*size);
                if (!factor_row(i,m,ptr,col,diag,lu,tmp,shift))
                    ++bad;
            }
        }
    }
    return bad;
}

API void apply_stream(int count, int m, int nt, const int *ptr, const int *col, const int *diag,
                      Read lu, const int *offset, const int *rows, const int *shift, double *x) {
    const int size = m*m;
#pragma omp parallel num_threads(nt)
    {
        vector<double> tmp(m);
        for (int l = 0; l < count; ++l) {
#pragma omp for schedule(static)
            for (int a = offset[l]; a < offset[l+1]; ++a) {
                int i = rows[a], delta = shift[2*i];
                for (int k = ptr[i]; k < diag[i]; ++k)
                    mv(m,lu+(k+delta)*size,x+col[k]*m,x+i*m,-1);
            }
        }
        for (int l = count-1; l >= 0; --l) {
#pragma omp for schedule(static)
            for (int a = offset[l+1]-1; a >= offset[l]; --a) {
                int i = rows[a], delta = shift[2*i+1];
                for (int k = diag[i]+1; k < ptr[i+1]; ++k)
                    mv(m,lu+(k+delta)*size,x+col[k]*m,x+i*m,-1);
                fill(tmp.begin(),tmp.end(),0.);
                mv(m,lu+(diag[i]+delta)*size,x+i*m,tmp.data(),1);
                copy(tmp.begin(),tmp.end(),x+i*m);
            }
        }
    }
}

API void apply_levels(int count, int m, int nt, const int *ptr, const int *col, const int *diag,
                      Read lu, const int *offset, const int *rows, double *x) {
#pragma omp parallel num_threads(nt)
    {
        vector<double> tmp(m);
        for (int l = 0; l < count; l++) {
#pragma omp for schedule(static)
            for (int a = offset[l]; a < offset[l + 1]; a++) {
                int i = rows[a];
                for (int k = ptr[i]; k < diag[i]; k++)
                    mv(m, lu + k * m * m, x + col[k] * m, x + i * m, -1);
            }
        }
        for (int l = count - 1; l >= 0; l--) {
#pragma omp for schedule(static)
            for (int a = offset[l]; a < offset[l + 1]; a++) {
                int i = rows[a];
                for (int k = diag[i] + 1; k < ptr[i + 1]; k++)
                    mv(m, lu + k * m * m, x + col[k] * m, x + i * m, -1);
                fill(tmp.begin(), tmp.end(), 0.);
                mv(m, lu + diag[i] * m * m, x + i * m, tmp.data(), 1);
                copy(tmp.begin(), tmp.end(), x + i * m);
            }
        }
    }
}

API void apply_ilu(int n, int m, const int *ptr, const int *col, const int *diag, Read lu, double *x) {
    vector<double> tmp(m);
    for (int i = 0; i < n; i++)
        for (int k = ptr[i]; k < diag[i]; k++)
            mv(m, lu + k * m * m, x + col[k] * m, x + i * m, -1);
    for (int i = n - 1; i >= 0; i--) {
        for (int k = diag[i] + 1; k < ptr[i + 1]; k++)
            mv(m, lu + k * m * m, x + col[k] * m, x + i * m, -1);
        fill(tmp.begin(), tmp.end(), 0.);
        mv(m, lu + diag[i] * m * m, x + i * m, tmp.data(), 1);
        copy(tmp.begin(), tmp.end(), x + i * m);
    }
}

API void multiply(int n, int m, int nt, const int *ptr, const int *col, Read data, Read x, double *y) {
#pragma omp parallel for num_threads(nt) if (n > 200)
    for (int i = 0; i < n; i++) {
        fill(y + i * m, y + (i + 1) * m, 0.);
        for (int k = ptr[i]; k < ptr[i + 1]; k++)
            mv(m, data + k * m * m, x + col[k] * m, y + i * m, 1.);
    }
}

// CPR-PF has one nonzero unknown per input block in the first stage.
// Pack that column once per linear system to avoid reading whole blocks
// in every Krylov iteration.
API void pack_pressure(int count, int m, int nt, Read a, double *col0) {
#pragma omp parallel for num_threads(nt) if (count > 2048)
    for (int k = 0; k < count; k++)
        for (int i = 0; i < m; i++)
            col0[k * m + i] = a[(k * m + i) * m];
}

API void pressure_residual(int n, int m, int nt, const int *ptr, const int *col,
                           Read col0, Read p, Read rhs, double *res) {
#pragma omp parallel for num_threads(nt) if (n > 200)
    for (int i = 0; i < n; i++) {
        double *y = res + i * m;
        fill(y, y + m, 0.);
        for (int k = ptr[i]; k < ptr[i + 1]; k++) {
            const double t = p[col[k]];
            for (int j = 0; j < m; j++)
                y[j] += t * col0[k * m + j];
        }
        for (int j = 0; j < m; j++)
            y[j] = rhs[i * m + j] - y[j];
    }
}

// Each directed edge writes to a unique off-diagonal BSR block.
// Diagonal contributions are accumulated by row to avoid atomics.
static double head_weight(double x, double y, double h1, double h2) {
    if ((x > 1e-12) != (y > 1e-12))
        return x > 1e-12 ? 1. : 0.;
    return h1 / (h1 + h2);
}

API void flux_layered(int n, int m, int ne, int nt, const int *ptr, const int *inc, const int *diag,
                   const int *ij, const int *ji, const long long *edge, Read trans, Read dz, Read p,
                   Read dp, Read rho, Read drho, Read flow, Read dflow, double *r, double *a, Read jac,
                   Read dt, Read sat, Read thickness) {
    int size = m * m;
// Store off-diagonal blocks once; no concurrent writes to shared cells.
#pragma omp parallel num_threads(nt) if (ne > 300)
    {
        vector<double> potential(2 * m);
        double *dl = potential.data(), *dh = dl + m;
#pragma omp for
        for (int k = 0; k < ne; k++) {
            int i = (int)edge[k], j = (int)edge[ne + k];
            double *l = a + ji[k] * size, *h = a + ij[k] * size;
            fill(l, l + size, 0.);
            fill(h, h + size, 0.);
            double g = 9.80665 * dz[k];
            for (int ph = 0; ph < 3; ph++) {
                int v = 3 * i + ph, w = 3 * j + ph;
                double left = head_weight(sat[v], sat[w], thickness[i], thickness[j]);
                double density = left * rho[v] + (1. - left) * rho[w];
                double u = p[v] - p[w] - g * density;
                int up = u >= 0 ? v : w;
                // Potential derivatives are identical for all transported components.
                for (int col = 0; col < m; col++) {
                    dl[col] = dp[v * m + col] - g * left * drho[v * m + col];
                    dh[col] = -dp[w * m + col] - g * (1. - left) * drho[w * m + col];
                }
                for (int row = 0; row < m; row++) {
                    double t = flow[up * m + row];
                    const double *df = dflow + up * size + row * m;
                    double *lo = l + row * m, *hi = h + row * m;
                    if (t == 0.) {
                        // A zero flow can still have a nonzero upstream tangent.
                        if (u != 0.) {
                            if (up == v) {
                                for (int col = 0; col < m; col++)
                                    lo[col] -= trans[k] * (u * df[col]);
                            } else {
                                for (int col = 0; col < m; col++)
                                    hi[col] += trans[k] * (u * df[col]);
                            }
                        }
                    } else if (up == v) {
                        for (int col = 0; col < m; col++) {
                            lo[col] -= trans[k] * (t * dl[col] + u * df[col]);
                            hi[col] += trans[k] * (t * dh[col]);
                        }
                    } else {
                        for (int col = 0; col < m; col++) {
                            lo[col] -= trans[k] * (t * dl[col]);
                            hi[col] += trans[k] * (t * dh[col] + u * df[col]);
                        }
                    }
                }
            }
        }
    }
// Reduce fluxes in original edge order for each cell. Keep each row local.
#pragma omp parallel for num_threads(nt) if (n > 200)
    for (int id = 0; id < n; id++) {
        auto dst = a + diag[id] * size;
        for (int s = 0; s < size; s++)
            dst[s] = jac[id * size + s] / dt[0];
        for (int l = ptr[id]; l < ptr[id + 1]; l++) {
            int k = inc[l], i = (int)edge[k], j = (int)edge[ne + k];
            double sign = id == i ? 1. : -1.;
            for (int ph = 0; ph < 3; ph++) {
                int v = 3 * i + ph, w = 3 * j + ph;
                double left = head_weight(sat[v], sat[w], thickness[i], thickness[j]);
                double u = p[v] - p[w] - 9.80665 * dz[k] * (left * rho[v] + (1. - left) * rho[w]);
                int up = u >= 0 ? v : w;
                for (int c = 0; c < m; c++)
                    r[id * m + c] += sign * u * flow[up * m + c] * trans[k];
            }
            auto src = a + (id == i ? ji[k] : ij[k]) * size;
            for (int s = 0; s < size; s++)
                dst[s] -= src[s];
        }
    }
}

// Compositional product rule, one independent cell per worker.
// Inputs: water and HC molar densities, saturations, compositions, phase
// concentrations, mobilities, pore volume and their pressure-first tangents.
API void component_terms(int n, int m, int nt, Read *a, double *flow, double *df, double *jac) {
    const auto nw = a[0], dnw = a[1], nh = a[2], dnh = a[3], sw = a[4], z = a[5], dz = a[6], c = a[7],
               dc = a[8], mob = a[9], dmob = a[10], pv = a[11], dpv = a[12];
#pragma omp parallel for num_threads(nt) if (n > 200)
    for (int i = 0; i < n; i++) {
        const int h = m - 1, cell = i * m;
        for (int row = 0; row < m; row++) {
            const int id = cell + row, zi = i * h + row - 1;
            const double amount = row ? z[zi] * nh[i] : sw[i] * nw[i];
            for (int j = 0; j < m; j++) {
                const double d = row ? (z[zi] * dnh[cell + j] + nh[i] * dz[(row - 1) * m + j])
                                     : (nw[i] * (j == 1) + sw[i] * dnw[cell + j]);
                jac[id * m + j] = d * pv[i] + amount * dpv[cell + j];
            }
            for (int ph = 0; ph < 3; ph++) {
                const int p = 3 * i + ph, k = p * m + row;
                if ((row == 0) != (ph == 1)) {
                    flow[k] = 0;
                    fill(df + k * m, df + (k + 1) * m, 0.);
                    continue;
                }
                const int u = (2 * i + ph / 2) * h + row - 1;
                const double v = row ? c[u] : nw[i];
                flow[k] = mob[p] * v;
                for (int j = 0; j < m; j++) {
                    const double dv = row ? dc[u * m + j] : dnw[cell + j];
                    df[k * m + j] = dmob[p * m + j] * v + mob[p] * dv;
                }
            }
        }
    }
}

// One fixed pressure V-cycle. Preserve CSR summation order in each row.
// The caller owns the hierarchy, smoothers and coarse solver.
static inline double csr_row(int i, const int *ptr, const int *col, Read a, Read x) {
    double sum = 0.;
    for (int j = ptr[i]; j < ptr[i+1]; ++j)
        sum += a[j] * x[col[j]];
    return sum;
}

API void restrict_residual(int n, int nc, int nt, const int *ptr, const int *col, Read a,
                           const int *rp, const int *rc, Read r, Read b, Read x,
                           double *tmp, double *coarse) {
#pragma omp parallel num_threads(nt) if (n >= 8192)
    {
#pragma omp for
        for (int i = 0; i < n; ++i)
            tmp[i] = b[i] - csr_row(i,ptr,col,a,x);
#pragma omp for
        for (int i = 0; i < nc; ++i)
            coarse[i] = csr_row(i,rp,rc,r,tmp);
    }
}

API void prolong_add(int n, int nt, const int *ptr, const int *col, Read a, Read coarse, double *x) {
#pragma omp parallel for num_threads(nt) if (n >= 8192)
    for (int i = 0; i < n; ++i)
        x[i] += csr_row(i,ptr,col,a,coarse);
}


// Sorted, canonical CSR only. A zero initial guess makes the strictly
// upper terms of the first forward pass zero. Keep Lexicographic GS.
API void smooth_forward(int n, const int *ptr, const int *col, Read data, Read b, double *x) {
    for (int i = 0; i < n; ++i) {
        int k = ptr[i], end = ptr[i+1];
        double sum = 0.;
        for (; k < end && col[k] < i; ++k)
            sum += data[k] * x[col[k]];
        x[i] = (k < end && col[k] == i && data[k] != 0.) ? (b[i]-sum)/data[k] : 0.;
    }
}

