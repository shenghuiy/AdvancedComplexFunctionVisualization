// conradi6: native Metal renderer for the eigenvalue density of one specific
// two-parameter 6x6 matrix family, after Simone Conradi's picture of it (2026),
// see README.md in this folder,
//     { lambda in C : det(A(t1, t2) - lambda I) = 0,  t1, t2 in [-T, T] },
// with A the 6x6 matrix below, t1 at entry (5, 0) and t2 at entry (1, 5).
//
// This is the transpose of the matrix as usually printed, row by row, with t1 at
// (0, 5) and t2 at (5, 1): the well-known picture of this family comes from the
// transposed placement, as from code that fills the matrix column by column.
// Transposing all of A would not change the eigenvalues; moving only t1 and t2
// to the mirrored entries gives a different family. A0 is kept as printed.
//
// Instead of sampling (t1, t2) and scattering eigenvalues into a histogram, each
// pixel inverts the map (t1, t2) -> lambda exactly. t1 and t2 sit in different
// rows and columns, so the characteristic polynomial is bilinear in them:
//
//     F(lambda, t1, t2) = a(lambda) + b(lambda) t1 + c(lambda) t2 + d(lambda) t1 t2,
//
// with fixed polynomials a (degree 6), b, c (degree <= 5) and d (degree <= 4).
// For a given lambda, F = 0 gives t2 = -(a + b t1) / (c + d t1), which is real
// exactly when Im[(a + b t1) conj(c + d t1)] = 0, a real quadratic in t1. So a
// point has at most two preimages, and the density of eigenvalues there is
//
//     rho(lambda) = sum over preimages in [-T, T]^2 of |F_lambda|^2 / |Im(conj(F_t1) F_t2)|,
//
// the inverse Jacobian of (t1, t2) -> lambda (implicit function theorem). It is
// normalised by (2T)^2, so it integrates to 6 over the plane. Its fold
// caustics, where the Jacobian vanishes, are the sharp dark edges of the figure.
//
// The polynomial coefficients are computed once on the CPU in double precision
// and baked into the shader. The display supersamples each pixel with SS * SS
// low-discrepancy samples and shades it as ink on paper, coloured by the parameter of each preimage.
//
// The window, renderer and controls are in ../common/app.h.

#include "app.h"

#include <random>
#include <sstream>

// ---------------------------------------------------------------------------
// The matrix family. Edit A0, the parameter positions and T to plot another
// family; t1 and t2 must lie in different rows and columns.
static constexpr int ND = 6;
static const cd I_(0.0, 1.0);
static const cd A0[ND][ND] = {
    {0, 0.2, 0, -I_, 0.2, 0},
    {I_, 0.2, -I_, 0, I_, 0},    // (1, 5) is t2
    {I_, -I_, -I_, 0.2, 0.2, 0.2},
    {-I_, -I_, 0, -I_, 0, 0.2},
    {0, I_, 0.2, I_, -I_, I_},
    {0, 0, I_, 0.2, I_, 0},     // (5, 0) is t1
};
static constexpr int T1_ROW = 5, T1_COL = 0, T2_ROW = 1, T2_COL = 5;
static_assert(T1_ROW != T2_ROW && T1_COL != T2_COL, "F is bilinear only for parameters in different rows and columns");
static constexpr double T = 100.0;                     // t1, t2 in [-T, T]
static constexpr double NORM = 1.0 / (4.0 * T * T);    // rho integrates to ND over the plane
static constexpr int SS = 6;                           // display supersampling: SS * SS samples per pixel

// ---------------------------------------------------------------------------
// CPU: determinants, the bilinear coefficients, and their polynomials.

static cd det(std::vector<cd> M, int n) {  // Gaussian elimination with partial pivoting
    cd d = 1;
    for (int k = 0; k < n; k++) {
        int p = k;
        for (int r = k + 1; r < n; r++)
            if (std::norm(M[r * n + k]) > std::norm(M[p * n + k])) p = r;
        if (M[p * n + k] == cd(0)) return 0;
        if (p != k) { for (int j = 0; j < n; j++) std::swap(M[k * n + j], M[p * n + j]); d = -d; }
        d *= M[k * n + k];
        for (int r = k + 1; r < n; r++) {
            cd f = M[r * n + k] / M[k * n + k];
            for (int j = k + 1; j < n; j++) M[r * n + j] -= f * M[k * n + j];
        }
    }
    return d;
}

// det(A(t1, t2) - lambda I), directly.
static cd charDet(cd lam, double t1, double t2) {
    std::vector<cd> M(ND * ND);
    for (int r = 0; r < ND; r++)
        for (int c = 0; c < ND; c++) M[r * ND + c] = A0[r][c];
    M[T1_ROW * ND + T1_COL] = t1;
    M[T2_ROW * ND + T2_COL] = t2;
    for (int i = 0; i < ND; i++) M[i * ND + i] -= lam;
    return det(M, ND);
}

// Coefficients of a, b, c, d in lambda: poly[k][n] is the lambda^n coefficient.
static constexpr int DEG = ND;  // highest degree (of a)
static cd poly[4][DEG + 1];
static double polyTail = 0;     // largest coefficient above DEG found by the DFT (should be ~0)

static void computePolynomials() {
    // a, b, c, d at lambda from F at the corners (0,0), (1,0), (0,1), (1,1), then
    // their coefficients by a DFT over NS points on the circle |lambda| = RAD.
    constexpr int NS = 16;
    constexpr double RAD = 2.0, TAU = 6.28318530717958647692;
    cd vals[4][NS];
    for (int k = 0; k < NS; k++) {
        cd lam = std::polar(RAD, TAU * k / NS);
        cd f00 = charDet(lam, 0, 0), f10 = charDet(lam, 1, 0), f01 = charDet(lam, 0, 1), f11 = charDet(lam, 1, 1);
        vals[0][k] = f00;
        vals[1][k] = f10 - f00;
        vals[2][k] = f01 - f00;
        vals[3][k] = f11 - f10 - f01 + f00;
    }
    polyTail = 0;
    for (int q = 0; q < 4; q++)
        for (int n = 0; n < NS; n++) {
            cd s = 0;
            for (int k = 0; k < NS; k++) s += vals[q][k] * std::polar(1.0, -TAU * double(k * n) / NS);
            s /= double(NS) * std::pow(RAD, n);
            if (n <= DEG) poly[q][n] = s;
            else polyTail = std::max(polyTail, std::abs(s));
        }
    // Round-off below 1e-12 of the leading size is noise; clean exact zeros
    // (e.g. the vanishing top coefficients of b, c, d).
    for (auto& p : poly)
        for (cd& x : p) {
            if (std::abs(x.real()) < 1e-12) x.real(0);
            if (std::abs(x.imag()) < 1e-12) x.imag(0);
        }
}

static cd horner(int q, cd lam, cd& deriv) {
    cd p = 0, dp = 0;
    for (int n = DEG; n >= 0; n--) { dp = dp * lam + p; p = p * lam + poly[q][n]; }
    deriv = dp;
    return p;
}

static double imcj(cd a, cd b) { return (a * std::conj(b)).imag(); }  // Im(a conj(b))

struct Preimage { double t1, t2, rho; };

// Unnormalised density at lambda and its preimages (t1, t2): the CPU mirror of
// `density` in the shader, in double precision.
static double densityCPU(cd lam, std::vector<Preimage>* pre = nullptr) {
    cd da, db, dc, dd;
    cd a = horner(0, lam, da), b = horner(1, lam, db), c = horner(2, lam, dc), d = horner(3, lam, dd);
    double qa = imcj(b, d), qb = imcj(a, d) + imcj(b, c), qc = imcj(a, c);
    double disc = qb * qb - 4 * qa * qc;
    if (disc < 0) return 0;
    double s = std::sqrt(disc), q = qb >= 0 ? -0.5 * (qb + s) : -0.5 * (qb - s);
    if (q == 0) return 0;
    double roots[2] = {q / qa, qc / q};
    double rho = 0;
    for (int k = qa == 0 ? 1 : 0; k < 2; k++) {
        double t1 = roots[k];
        if (!(std::abs(t1) <= T)) continue;
        cd den = c + d * t1, num = -(a + b * t1);
        double den2 = std::norm(den);
        if (!(den2 > 0)) continue;
        double t2 = (num * std::conj(den)).real() / den2;
        if (!(std::abs(t2) <= T)) continue;
        cd Fl = da + db * t1 + dc * t2 + dd * (t1 * t2), F1 = b + d * t2, F2 = c + d * t1;
        double J = std::abs(imcj(F2, F1));
        if (!(J > 0)) continue;
        double r = std::norm(Fl) / J;
        rho += r;
        if (pre) pre->push_back({t1, t2, r});
    }
    return rho;
}

// ---------------------------------------------------------------------------
// GPU. The generated header (COEF, T_RANGE, NORM, SS) is prepended at startup.
static const char* EIGEN_MSL = R"MSL(
#define FADE_POLES 0
#define PLOT_CUSTOM_COLOR 1

inline void ld(constant float4& q, thread float2& o) { o = q.xz; }
inline void ld(constant float4& q, thread cdf& o) { o = cdf(df(q.x, q.y), df(q.z, q.w)); }
inline float sqrtR(float x) { return sqrt(max(x, 0.0f)); }
inline df sqrtR(df x) { return dsqrt(x); }

// Polynomial k (0..3 = a, b, c, d) and its derivative at lam, by Horner.
template <typename R, typename C> void horner(uint k, C lam, thread C& p, thread C& dp) {
    p = C(R(0.0f), R(0.0f));
    dp = p;
    for (int n = DEG; n >= 0; --n) {
        C q;
        ld(COEF[(DEG + 1) * k + uint(n)], q);
        dp = cm(dp, lam) + p;
        p = cm(p, lam) + q;
    }
}
template <typename R, typename C> R imcj(C a, C b) { return a.y * b.x - a.x * b.y; }  // Im(a conj(b))

// Unnormalised eigenvalue density at lam: the sum over the (at most two)
// preimages (t1, t2) in [-T, T]^2 of |F_lam|^2 / |Im(conj(F_t1) F_t2)|.
// su, sv: the same sum weighted by t1 / T and t2 / T; n: number of preimages.
// cap > 0 limits each preimage's contribution (display only).
template <typename R, typename C> R density(C lam, R cap, thread R& su, thread R& sv, thread uint& n) {
    C a, b, c, d, da, db, dc, dd;
    horner<R, C>(0u, lam, a, da);
    horner<R, C>(1u, lam, b, db);
    horner<R, C>(2u, lam, c, dc);
    horner<R, C>(3u, lam, d, dd);
    R zero = R(0.0f), rho = zero;
    su = zero; sv = zero; n = 0u;
    R qa = imcj<R, C>(b, d), qb = imcj<R, C>(a, d) + imcj<R, C>(b, c), qc = imcj<R, C>(a, c);
    R disc = qb * qb - R(4.0f) * qa * qc;
    if (toF(disc) < 0.0f) return rho;
    R s = sqrtR(disc);
    R q = toF(qb) >= 0.0f ? R(-0.5f) * (qb + s) : R(-0.5f) * (qb - s);  // stable roots q / qa, qc / q
    if (toF(q) == 0.0f) return rho;
    R roots[2] = {q / qa, qc / q};
    for (int k = toF(qa) == 0.0f ? 1 : 0; k < 2; ++k) {
        R t1 = roots[k];
        if (!(abs(toF(t1)) <= T_RANGE)) continue;
        C den = c + d * t1, num = -(a + b * t1);
        R den2 = abs2(den);
        if (!(toF(den2) > 0.0f)) continue;
        R t2 = (num.x * den.x + num.y * den.y) / den2;
        if (!(abs(toF(t2)) <= T_RANGE)) continue;
        C Fl = da + db * t1 + dc * t2 + dd * (t1 * t2), F1 = b + d * t2, F2 = c + d * t1;
        R J = imcj<R, C>(F2, F1);
        if (toF(J) < 0.0f) J = -J;
        if (!(toF(J) > 0.0f)) continue;
        R r = abs2(Fl) / J;
        if (toF(cap) > 0.0f && toF(r) > toF(cap)) r = cap;
        rho = rho + r;
        su = su + r * t1 / R(T_RANGE);
        sv = sv + r * t2 / R(T_RANGE);
        n++;
    }
    return rho;
}

// The compute pass evaluates the density at the pixel centre (title bar and
// --verify-gpu); the build uploads one identity matrix, so w1 = z.
void term(C z, C w2, uint index, thread C& t0, thread C& t1) {
    R su, sv;
    uint n;
    R rho = density<R, C>(z, R(0.0f), su, sv, n);
    t0 = C(rho, R(float(n)));
    t1 = C(R(0.0f), R(0.0f));
}
C plotValue(constant View& v, C a0, C a1, C z) { return a0; }

// Ink colour by parameter value u in [-1, 1]: navy, teal, warm grey, orange, brown.
float3 inkColor(float u) {
    const float3 stops[5] = {float3(0.10f, 0.16f, 0.28f), float3(0.28f, 0.55f, 0.58f), float3(0.80f, 0.76f, 0.72f),
                             float3(0.90f, 0.47f, 0.20f), float3(0.38f, 0.10f, 0.06f)};
    float x = clamp(u * 0.5f + 0.5f, 0.0f, 1.0f) * 4.0f;
    uint i = min(uint(x), 3u);
    return mix(stops[i], stops[i + 1], x - float(i));
}

// Supersampled density, shaded as ink: F picks the colouring (t1, t2 or plain),
// C paper or dark background, [ ] the exposure.
bool plotCustomColor(constant View& v, C z, thread float3& col) {
    float2 zc = toF2(z);
    float scale = v.scale[0];
    float k = EXPOSURE * v.dens * v.dens * v.dens;
    float cap = 40.0f / (k * NORM);  // per-preimage cap: far beyond saturation
    float rho = 0.0f, ru = 0.0f, rv = 0.0f;
    // R2 low-discrepancy offsets: unlike a regular grid, every sample has its own
    // x and y, so slivers thinner than a grid cell along the axes are not missed.
    for (int s = 0; s < SS * SS; ++s) {
        float2 off = fract(0.5f + float(s) * float2(0.7548776662f, 0.5698402910f)) - 0.5f;
        float su, sv;
        uint n;
        rho += density<float, float2>(zc + off * scale, cap, su, sv, n);
        ru += su;
        rv += sv;
    }
    float ink = k * NORM * rho / float(SS * SS);
    float u = v.func == 0 ? ru : (v.func == 1 ? rv : 0.0f);
    float3 c = v.func == 2 ? float3(0.13f, 0.14f, 0.17f) : inkColor(u / max(rho, 1e-30f));
    if (v.palette == 0) {
        float3 paper = float3(0.996f, 0.984f, 0.945f);
        col = paper * exp(-ink * -log(max(c, float3(0.02f))));
    } else {
        col = 1.0f - exp(-ink * (float3(0.25f) + c));
    }
    // Dither by up to half an 8-bit step, so the slow gradients do not show as
    // contour bands. Each pixel gets its own value from a hash of its coordinate.
    float2 pix = floor(zc / scale);
    float noise = fract(sin(dot(pix, float2(12.9898f, 78.233f))) * 43758.5453f);
    col = saturate(col + (noise - 0.5f) / 255.0f);
    return true;
}
)MSL";

static std::string buildMsl() {
    std::ostringstream s;
    s.precision(9);
    s << std::scientific;
    s << "#define DEG " << DEG << "\n#define T_RANGE " << float(T) << "f\n#define NORM " << NORM
      << "f\n#define SS " << SS << "\n#define EXPOSURE 120.0f\n";
    s << "constant float4 COEF[" << 4 * (DEG + 1) << "] = {\n";
    for (int q = 0; q < 4; q++)
        for (int n = 0; n <= DEG; n++) {
            float re[2], im[2];
            splitDouble(poly[q][n].real(), re);
            splitDouble(poly[q][n].imag(), im);
            s << "  float4(" << re[0] << "f, " << re[1] << "f, " << im[0] << "f, " << im[1] << "f),\n";
        }
    s << "};\n";
    return s.str() + EIGEN_MSL;
}

// ---------------------------------------------------------------------------

static std::vector<Mat> build(size_t) {
    consoleLog("eigenvalue density: 6x6 matrix, t1, t2 in [%g, %g], %d samples per pixel\n", -T, T, SS * SS);
    return {Mat{1.0, 0.0, 0.0, 1.0}};
}

static void reference(cd z, cd out[2]) {
    std::vector<Preimage> pre;
    out[0] = cd(densityCPU(z, &pre), double(pre.size()));
    out[1] = 0;
}

static cd value(cd s0, cd, int, cd) { return cd(s0.real() * NORM, s0.imag()); }

// Eigenvalues of A(t1, t2): the roots of the monic F(., t1, t2), by Aberth's method.
static std::vector<cd> eigenvalues(double t1, double t2) {
    cd c[DEG + 1];
    for (int n = 0; n <= DEG; n++) c[n] = poly[0][n] + poly[1][n] * t1 + poly[2][n] * t2 + poly[3][n] * (t1 * t2);
    auto eval = [&](cd x, cd& dp) {
        cd p = 0;
        dp = 0;
        for (int n = DEG; n >= 0; n--) { dp = dp * x + p; p = p * x + c[n]; }
        return p;
    };
    std::vector<cd> r(DEG);
    for (int k = 0; k < DEG; k++) r[k] = std::polar(10.0, 0.4 + 6.28318530717958647692 * k / DEG);
    for (int it = 0; it < 500; it++) {
        double move = 0;
        for (int k = 0; k < DEG; k++) {
            cd dp, p = eval(r[k], dp), sum = 0;
            for (int j = 0; j < DEG; j++)
                if (j != k) sum += 1.0 / (r[k] - r[j]);
            cd ratio = p / dp, w = ratio / (1.0 - ratio * sum);
            r[k] -= w;
            move = std::max(move, std::abs(w));
        }
        if (move < 1e-14) break;
    }
    return r;
}

// I key: the baked polynomials against direct determinants, and the inversion
// lambda -> (t1, t2) against eigenvalues of A at known parameters.
static void checkEigen() {
    consoleLog("\nEigenvalue density check\n");
    consoleLog("  DFT coefficients above degree %d: max %.1e\n", DEG, polyTail);
    double polyErr = 0;
    const cd lams[] = {{0.3, -0.7}, {2.5, 1.5}, {-8, 6}, {14, -14.5}, {0, 21}};
    const double ts[][2] = {{0, 0}, {37.3, -12.9}, {-100, 100}, {99, 64}};
    for (cd lam : lams)
        for (auto& t : ts) {
            cd d1, d2, d3, d4;
            cd viaPoly = horner(0, lam, d1) + horner(1, lam, d2) * t[0] + horner(2, lam, d3) * t[1] +
                         horner(3, lam, d4) * (t[0] * t[1]);
            cd direct = charDet(lam, t[0], t[1]);
            polyErr = std::max(polyErr, std::abs(viaPoly - direct) / std::max(1.0, std::abs(direct)));
        }
    consoleLog("  polynomial F vs direct det(A - lambda I), |lambda| up to 21: max rel.err %.1e\n", polyErr);

    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> uni(-T, T);
    double rootErr = 0, invErr = 0;
    int found = 0, total = 0;
    for (int trial = 0; trial < 8; trial++) {
        double t1 = uni(rng), t2 = uni(rng);
        for (cd lam : eigenvalues(t1, t2)) {
            cd direct = charDet(lam, t1, t2);
            rootErr = std::max(rootErr, std::abs(direct) / std::pow(std::max(1.0, std::abs(lam)), DEG));
            std::vector<Preimage> pre;
            densityCPU(lam, &pre);
            double best = 1e300;
            for (const Preimage& p : pre) best = std::min(best, std::hypot(p.t1 - t1, p.t2 - t2));
            total++;
            if (best < 1e-6 * T) found++;
            else invErr = std::max(invErr, best);
        }
    }
    consoleLog("  eigenvalues of A(t1, t2) at 8 random parameters: max |det|/|lambda|^6 = %.1e\n", rootErr);
    consoleLog("  inversion recovers (t1, t2) for %d of %d eigenvalues\n", found, total);
    if (polyTail > 1e-9 || polyErr > 1e-10 || rootErr > 1e-9 || found != total)
        fatal("Eigenvalue density check failed");
}

int main(int argc, char** argv) {
    computePolynomials();
    static const std::string msl = buildMsl();
    Group group = {
        "Eigenvalue density",
        "{lambda : det(A(t1, t2) - lambda I) = 0, t1, t2 in [-100, 100]}, A 6x6",
        "conradi6",
        "conradi6",
        {"rho[t1]", "rho[t2]", "rho"},
        {"rho", "unused"},
        0.0, 0.0, 23.0,
        0,  // one pass: the display supersamples
        msl.c_str(),
        build, reference, value, checkEigen,
    };
    return runApp(group, argc, argv);
}
