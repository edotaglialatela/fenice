// Rotations in space as unit quaternions (w, x, y, z), for the pose of a rigid body.
#pragma once

#include <array>
#include <cmath>

namespace fv {

using Quaternion = std::array<double, 4>;

// The rotation by the vector v: its length is the angle [rad], its direction the axis (right-handed).
inline Quaternion rotation_by(const std::array<double, 3>& v) {
    const double a = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (a == 0.0) return {1.0, 0.0, 0.0, 0.0};
    const double s = std::sin(0.5 * a) / a;
    return {std::cos(0.5 * a), s * v[0], s * v[1], s * v[2]};
}

// The rotation b followed by the rotation a.
inline Quaternion compose(const Quaternion& a, const Quaternion& b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

inline Quaternion inverse(const Quaternion& q) { return {q[0], -q[1], -q[2], -q[3]}; }

inline Quaternion normalized(const Quaternion& q) {
    const double s = 1.0 / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return {s * q[0], s * q[1], s * q[2], s * q[3]};
}

// The vector of a rotation (rotation_by's argument), of at most half a turn; accurate for small angles.
inline std::array<double, 3> rotation_vector(const Quaternion& q) {
    const double s = std::sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (s == 0.0) return {0.0, 0.0, 0.0};
    const double w = q[0] < 0.0 ? -1.0 : 1.0, k = 2.0 * w * std::atan2(s, w * q[0]) / s;
    return {k * q[1], k * q[2], k * q[3]};
}

// The matrix of a rotation, row by row: the identity, exactly, for the unit quaternion (1, 0, 0, 0).
struct RotationMatrix {
    double m[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    RotationMatrix() = default;
    explicit RotationMatrix(const Quaternion& q) {
        const double w = q[0], x = q[1], y = q[2], z = q[3];
        const double r[3][3] = {{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)},
                                {2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)},
                                {2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)}};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) m[a][b] = r[a][b];
    }
    // The vector turned, and turned back.
    std::array<double, 3> turn(const std::array<double, 3>& v) const {
        return {m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
    }
    std::array<double, 3> back(const std::array<double, 3>& v) const {
        return {m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
                m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]};
    }
};

using Matrix3 = std::array<std::array<double, 3>, 3>;

inline std::array<double, 3> times(const Matrix3& a, const std::array<double, 3>& v) {
    return {a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2], a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
            a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2]};
}

// The inverse of a symmetric positive definite matrix (cofactors).
inline Matrix3 inverse_symmetric(const Matrix3& a) {
    const double c00 = a[1][1] * a[2][2] - a[1][2] * a[1][2], c01 = a[0][2] * a[1][2] - a[0][1] * a[2][2], c02 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    const double s = 1.0 / (a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02);
    const double c11 = a[0][0] * a[2][2] - a[0][2] * a[0][2], c12 = a[0][1] * a[0][2] - a[0][0] * a[1][2], c22 = a[0][0] * a[1][1] - a[0][1] * a[0][1];
    return {{{s * c00, s * c01, s * c02}, {s * c01, s * c11, s * c12}, {s * c02, s * c12, s * c22}}};
}

// The angular velocity of a rigid body turned by q from its placement, with the angular momentum l about its centre of mass (axes of space);
// inv_inertia: the inverse of its inertia about that centre at the placement.
inline std::array<double, 3> angular_velocity(const Quaternion& q, const std::array<double, 3>& l, const Matrix3& inv_inertia) {
    const RotationMatrix r(q);
    return r.turn(times(inv_inertia, r.back(l)));
}

// The turn of a rigid body after dt, when its angular momentum goes from l0 to l1: by the mean of the angular velocities at the start and, with
// a predicted turn, at the end (second order; a body whose inertia is the same about every axis: the trapezoid rule).
inline Quaternion advance_turn(const Quaternion& q, const std::array<double, 3>& l0, const std::array<double, 3>& l1, double dt, const Matrix3& inv_inertia) {
    const std::array<double, 3> w0 = angular_velocity(q, l0, inv_inertia);
    const Quaternion guess = normalized(compose(rotation_by({dt * w0[0], dt * w0[1], dt * w0[2]}), q));
    const std::array<double, 3> w1 = angular_velocity(guess, l1, inv_inertia);
    const double h = 0.5 * dt;
    return normalized(compose(rotation_by({h * (w0[0] + w1[0]), h * (w0[1] + w1[1]), h * (w0[2] + w1[2])}), q));
}

}   // namespace fv
