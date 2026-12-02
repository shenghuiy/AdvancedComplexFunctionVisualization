// Native Metal renderer for the Lambert series
//     f(z) = sum_{k>=1} z^k / (1 - z^k) = sum_{n>=1} d(n) z^n,
// where d(n) is the number of positive divisors of n.
// Native Metal port of ../../dx12/lambert/lambert.cpp.
//
// By default this plots the 10-term partial sum L_10(z) = sum_{k=1}^{10} z^k / (1 - z^k),
// a rational function with simple poles at the k-th roots of unity (1 <= k <= 10)
// and inversion symmetry L_N(z) + L_N(1/z) = -N. Use --terms N or +/- to change N,
// and F to cycle between L_N(z), the divisor power series P_N(z) = sum_{n=1}^N d(n) z^n,
// and their remainder L_N(z) - P_N(z) = O(z^{N+1}).
//
// The window, renderer and controls are in ../common/app.h.

#include "app.h"

// Each term k = index + 1 is uploaded as [[1, 0], [0, 1 + i d(k)]], so
// w1 = z and w2 = (1, d(k)).
// Sums: t0 = L_N(z) = sum z^k/(1 - z^k),  t1 = P_N(z) = sum d(k) z^k
static const char* LAMBERT_MSL = R"MSL(
#define FADE_POLES 0

// Integer power w^k by binary exponentiation.
C cpow(C w, uint k) {
    C res = C(1.0f, 0.0f);
    C base = w;
    while (k > 0u) {
        if ((k & 1u) != 0u) res = cm(res, base);
        k >>= 1u;
        if (k > 0u) base = cm(base, base);
    }
    return res;
}

void term(C z, C meta, uint index, thread C& t0, thread C& t1) {
    uint k = index + 1u;
    R dk = meta.y;
    t0 = C(0.0f, 0.0f);
    if (abs2(z) > R(1.0f)) {
        // Rewrite z^k / (1 - z^k) = -1 / (1 - (1/z)^k) outside the unit disk
        // so the power stays bounded and never overflows for large k or |z|.
        C wk = cpow(crecip(z), k);
        C denom = C(R(1.0f) - wk.x, -wk.y);
        if (toF(denom.x) != 0.0f || toF(denom.y) != 0.0f) t0 = -crecip(denom);
        t1 = dk * cpow(z, k);
    } else {
        C zk = cpow(z, k);
        C denom = C(R(1.0f) - zk.x, -zk.y);
        if (toF(denom.x) != 0.0f || toF(denom.y) != 0.0f) t0 = cm(zk, crecip(denom));
        t1 = dk * zk;
    }
}

// Cancellation-free remainder L_N(z) - P_N(z) = sum_{k=1}^N z^{((N/k)+1)k} / (1 - z^k)
// for |z| < 0.8 where direct subtraction L_N - P_N loses precision near z = 0.
C remainderNearZero(C z, uint N) {
    C sum = C(0.0f, 0.0f);
    for (uint k = 1u; k <= N; ++k) {
        uint m = (N / k + 1u) * k;
        C zk = cpow(z, k);
        C zm = cpow(z, m);
        sum = sum + cdiv(zm, C(R(1.0f) - zk.x, -zk.y));
    }
    return sum;
}

// F key: Lambert partial sum L_N, divisor power series P_N, remainder L_N - P_N
C plotValue(constant View& v, C a0, C a1, C z) {
    if (v.func == 0) return a0;
    if (v.func == 1) return a1;
    if (v.end <= 64u && toF(abs2(z)) < 0.64f)
        return remainderNearZero(z, v.end);
    return a0 - a1;
}
)MSL";

static std::vector<uint32_t> divisors;  // divisors[k] = d(k) for 1 <= k <= N
static size_t termCount = 0;

static cd cpowCPU(cd w, size_t k) {
    cd res(1.0, 0.0), base = w;
    while (k > 0) {
        if (k & 1u) res *= base;
        k >>= 1u;
        if (k > 0) base *= base;
    }
    return res;
}

static std::vector<Mat> build(size_t requested) {
    termCount = std::max<size_t>(1, requested);
    divisors.assign(termCount + 1, 0);
    for (size_t d = 1; d <= termCount; ++d)
        for (size_t m = d; m <= termCount; m += d)
            ++divisors[m];

    const size_t preview = std::min<size_t>(termCount, 10);
    consoleLog("Lambert series: %zu terms, d(1..%zu) =", termCount, preview);
    for (size_t k = 1; k <= preview; ++k) consoleLog(" %u", divisors[k]);
    consoleLog("\n");

    std::vector<Mat> matrices;
    matrices.reserve(termCount);
    for (size_t k = 1; k <= termCount; ++k)
        matrices.push_back({1.0, 0.0, 0.0, cd(1.0, double(divisors[k]))});
    return matrices;
}

static void reference(cd z, cd out[2]) {
    cd lambert(0.0, 0.0), power(0.0, 0.0);
    const double r2 = std::norm(z);
    if (r2 > 1.0) {
        const cd w = 1.0 / z;
        for (size_t k = 1; k <= termCount; ++k) {
            const cd denom = 1.0 - cpowCPU(w, k);
            if (denom != cd(0.0, 0.0)) lambert += -1.0 / denom;
            power += double(divisors[k]) * cpowCPU(z, k);
        }
    } else {
        for (size_t k = 1; k <= termCount; ++k) {
            const cd zk = cpowCPU(z, k);
            const cd denom = 1.0 - zk;
            if (denom != cd(0.0, 0.0)) lambert += zk / denom;
            power += double(divisors[k]) * zk;
        }
    }
    out[0] = lambert;
    out[1] = power;
}

static cd value(cd lambert, cd power, int func, cd) {
    return func == 0 ? lambert : (func == 1 ? power : lambert - power);
}

// I key: verify L_N(z) + L_N(1/z) = -N, Schwarz reflection, and the divisor
// Taylor coefficients d(n) extracted by Cauchy's integral on |z| = 0.5.
static void checkLambert() {
    auto evalL = [](cd z) {
        cd s[2];
        reference(z, s);
        return s[0];
    };
    const cd z0(0.3, 0.4);
    const cd Lz = evalL(z0), Linv = evalL(1.0 / z0), Lconj = evalL(std::conj(z0));
    const double invErr = std::abs(Lz + Linv + double(termCount)) / double(termCount);
    const double conjErr = std::abs(Lconj - std::conj(Lz)) / std::max(1e-30, std::abs(Lz));

    // Extract Taylor coefficients of L_N(z) via a 64-point midpoint rule on |z| = 0.5.
    constexpr int M = 64;
    constexpr double r = 0.5;
    constexpr double tau = 6.28318530717958647692;
    cd samples[M];
    for (int j = 0; j < M; ++j) samples[j] = evalL(std::polar(r, tau * j / M));
    const size_t checkN = std::min<size_t>(termCount, 12);
    double maxCoeffErr = 0.0;
    for (size_t n = 1; n <= checkN; ++n) {
        cd cn(0.0, 0.0);
        for (int j = 0; j < M; ++j) cn += samples[j] * std::polar(1.0, -tau * double(j * n) / M);
        cn /= double(M) * std::pow(r, double(n));
        maxCoeffErr = std::max(maxCoeffErr, std::abs(cn - double(divisors[n])));
    }

    cd halfSums[2];
    reference(cd(0.5, 0.0), halfSums);
    consoleLog("\nLambert series check (%zu terms)\n", termCount);
    consoleLog("  L(0.3+0.4i) + L(1/(0.3+0.4i)) + N rel.err = %.1e\n", invErr);
    consoleLog("  Schwarz reflection L(conj(z)) = conj(L(z)) rel.err = %.1e\n", conjErr);
    consoleLog("  Cauchy Taylor coeffs c_n vs d(n) (n=1..%zu) max err = %.1e\n", checkN, maxCoeffErr);
    consoleLog("  L_%zu(1/2) = %.12f   P_%zu(1/2) = %.12f   (Erdos-Borwein E = 1.606695152415)\n",
               termCount, halfSums[0].real(), termCount, halfSums[1].real());
    if (invErr > 1e-12 || conjErr > 1e-12 || maxCoeffErr > 1e-11)
        fatal("Lambert series mathematical check failed");
}

int main(int argc, char** argv) {
    Group group = {
        "Lambert series",
        "f(z) = sum_{k>=1} z^k / (1 - z^k) = sum_{n>=1} d(n) z^n",
        "lambert",
        "lambert",
        {"Lambert", "Divisor", "Remainder"},
        {"Lambert", "Divisor"},
        0.0, 0.0, 2.5,
        10,  // default: sum of the first ten terms; --terms and +/- adjust N
        LAMBERT_MSL,
        build, reference, value, checkLambert,
        true,  // L_N is a rational function on the Riemann sphere (L_N(inf) = -N)
        0,     // any partial sum can be shown
    };
    group.minTerms = 1;  // allow '-' down to 1 term
    return runApp(group, argc, argv);
}
