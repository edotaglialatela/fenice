// k-omega SST turbulence model (Menter 1994, production from the vorticity): the constants and the pointwise formulas.
//
// The engine (CellSst.cpp) transports rho k and rho omega beside the state, in CellMesh::T. The k part of the turbulent stress is
// left out of the momentum and energy equations.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace fv {

// Finest cells beside a no-slip side that an adaptive run keeps at the finest level (the width of a body's band).
constexpr int kSstWallCells = 6;

// The model of a run: what the engine needs besides the flow. It must outlive the engine.
struct SstModel {
    static constexpr double kKappa = 0.41, kBetaStar = 0.09, kA1 = 0.31;
    static constexpr double kPrandtl = 0.9;            // turbulent Prandtl number
    static constexpr double kProductionLimit = 20.0;   // the production of k is at most this many times its destruction
    static constexpr double kWallShare = 0.5;          // the part of k's velocity that counts beside a wall (wall_omega)
    static constexpr double kMaxRatio = 1e5;           // largest eddy viscosity over the molecular one (a floor of omega)
    // Constants of the wall layer (1) and of the outer flow (2), blended with F1.
    static constexpr double kSigmaK[2] = {0.85, 1.0}, kSigmaW[2] = {0.5, 0.856}, kBeta[2] = {0.075, 0.0828};

    double mu = 0.0;                    // molecular viscosity
    double k_in = 0.0, omega_in = 0.0;  // the free stream: inlets and the initial state

    // Hooks of the tests: the wall distance at a point instead of that to the no-slip sides, and sources added to the residuals
    // of rho k and rho omega (out[0], out[1]).
    std::function<double(double x, double y, double z)> distance;   // (z: 0 in 2-D)
    std::function<void(double x, double y, double z, double* out)> source;
    bool no_sources = false;   // no production, destruction, cross diffusion and value of omega beside a body: only carried and diffused

    // k and omega of a free stream from its speed, density, turbulence intensity (a fraction) and eddy viscosity ratio.
    void set_free_stream(double speed, double rho, double intensity, double ratio) {
        k_in = 1.5 * (intensity * speed) * (intensity * speed);
        omega_in = rho * k_in / (ratio * mu);
    }

    // omega at the distance y from a smooth wall with the friction velocity u_tau, in gas with the turbulent energy k: the sublayer's and the log
    // layer's value, by squares. The log layer's velocity is u_tau, or half of the one k has in a layer in equilibrium if that is larger: where the
    // friction vanishes under a turbulent flow, behind a blunt body, u_tau alone would leave omega near zero. An attached layer keeps u_tau.
    static double wall_omega(double nu, double u_tau, double k, double y) {
        const double u = std::max(u_tau, kWallShare * (std::sqrt(std::sqrt(kBetaStar)) * std::sqrt(k)));
        const double visc = 6.0 * nu / (kBeta[0] * y * y), log = u / (std::sqrt(kBetaStar) * kKappa * y);
        return std::sqrt(visc * visc + log * log);
    }

    // The production constant of omega in the wall layer (0) and in the outer flow (1).
    static double gamma(int layer) {
        static const double root = std::sqrt(kBetaStar);
        static const double value[2] = {kBeta[0] / kBetaStar - kSigmaW[0] * kKappa * kKappa / root, kBeta[1] / kBetaStar - kSigmaW[1] * kKappa * kKappa / root};
        return value[layer];
    }

    // The model at one point.
    struct Point {
        double mu_t = 0.0;           // eddy viscosity
        double gk = 0.0, gw = 0.0;   // diffusivities of k and omega (mu + sigma mu_t)
        double sk = 0.0, sw = 0.0;   // sources of rho k and rho omega
        double jk = 0.0, jw = 0.0;   // their destruction rates [1/s], for the point-implicit update
        double f1 = 0.0;             // 1 in the wall layer, 0 outside
    };
    // rho, k, omega, the distance d to the wall, the vorticity's magnitude and grad k . grad omega.
    Point evaluate(double rho, double k, double w, double d, double vorticity, double grad) const {
        const auto mix = [](double f, const double (&c)[2]) { return f * c[0] + (1.0 - f) * c[1]; };
        const double nu = mu / rho, cross = 2.0 * rho * kSigmaW[1] / w * grad;
        const double a = std::sqrt(k) / (kBetaStar * w * d), b = 500.0 * nu / (d * d * w);
        const double c = 4.0 * rho * kSigmaW[1] * k / (std::max(cross, 1e-20) * d * d);
        const double arg1 = std::min(std::max(a, b), c), arg2 = std::max(2.0 * a, b);
        Point p;
        p.f1 = std::tanh((arg1 * arg1) * (arg1 * arg1));
        const double f2 = vorticity <= kA1 * w ? 1.0 : std::tanh(arg2 * arg2);   // (no larger than 1: it cannot matter then)
        p.mu_t = rho * kA1 * k / std::max(kA1 * w, vorticity * f2);
        p.gk = mu + mix(p.f1, kSigmaK) * p.mu_t;
        p.gw = mu + mix(p.f1, kSigmaW) * p.mu_t;
        const double o2 = vorticity * vorticity, sink = kBetaStar * rho * k * w, beta = mix(p.f1, kBeta), extra = (1.0 - p.f1) * cross;
        p.sk = std::min(p.mu_t * o2, kProductionLimit * sink) - sink;
        p.sw = (p.f1 * gamma(0) + (1.0 - p.f1) * gamma(1)) * rho * o2 - beta * rho * w * w + extra;
        p.jk = kBetaStar * w;
        p.jw = beta * w + std::max(-extra, 0.0) / (rho * w);
        return p;
    }
};

}   // namespace fv
