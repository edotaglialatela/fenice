// Immersed-body geometry in 3-D: a closed triangulated surface read from an STL file, checked and placed, with the two
// questions the solver asks of a body: is a point inside, and which wall point is closest.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "fv/CutCell.hpp"
#include "fv/Rotation.hpp"

namespace fv {

// The triangles of an STL file (binary or text), equal corners merged into one vertex and triangles without area between distinct
// vertices dropped. Throws std::runtime_error naming the file if it cannot be read. The surface is not checked here (see Surface).
TriMesh load_stl(const std::string& path);

// `b` scaled by `scale`, turned by `aoa_deg` about the z axis through the origin (positive: nose up for a flow along +x, as
// place_airfoil) and moved so that the origin sits at `at`.
TriMesh place_surface(const TriMesh& b, double scale, double aoa_deg, const std::array<double, 3>& at);

// The part of `b` on one side of the plane x_axis = at (above: x_axis > at) completed with its mirror image in that plane: the symmetric body of which a
// domain that ends at the plane holds one half. A flat cap lying on the plane goes, and so does a hole there: the wall runs on into its image. Vertices
// closer to the plane than kMirrorSnap of the body's size (the roundings of an STL file) are put on it. Empty if nothing of `b` lies on that side.
constexpr double kMirrorSnap = 1e-6;
TriMesh mirrored_body(const TriMesh& b, int axis, double at, bool above);

// The volume of a body, its centre of mass and its inertia tensor about that centre (axes of space), for the density 1.
struct MassProperties {
    double volume = 0.0;
    std::array<double, 3> centre{};
    Matrix3 inertia{};
};
// Of the body inside a closed surface with outward normals, exactly (a tetrahedron per triangle). A hollow body: the cavities do not count.
MassProperties mass_properties(const TriMesh& b);

// A closed triangulated surface with a tree over its triangles. The surface may have several separate parts and need not be convex.
class Surface {
public:
    // Checks that every edge joins exactly two triangles that run along it in opposite directions, and turns a part whose triangles face
    // into the body outwards. Throws std::runtime_error with the place of the first fault (a hole, an edge shared by more than two
    // triangles, neighbours of opposite orientation, parts lying on one another). Crossings of the surface with itself are not searched for.
    explicit Surface(TriMesh mesh);
    // The checked surface, its normals pointing out of the body.
    const TriMesh& mesh() const { return b_; }
    // Corners of the bounding box.
    const std::array<double, 3>& lo() const { return lo_; }
    const std::array<double, 3>& hi() const { return hi_; }
    // Whether (x, y, z) lies inside: the parity of the crossings of the ray along +x. Two triangles compute the crossing of their common edge
    // alike, so a ray through an edge or a vertex is counted right.
    bool contains(double x, double y, double z) const;
    // The closest point w of the surface to p, and the unit normal n there, out of the body: along the line from w to p (at an edge or a corner
    // it turns between the neighbouring faces), the triangle's own normal for a point on the surface. Equal distances: the first triangle.
    void closest(const std::array<double, 3>& p, std::array<double, 3>& w, std::array<double, 3>& n) const;
    // Curvature of the wall at its point w with outward normal n, as the symmetric tensor K (xx, xy, xz, yy, yz, zz; convex > 0; zero along n):
    // the change of the outward normal between the wall points nearest to the points `s` away on both sides along two tangents, over their
    // distance (an edge is smeared over 2 s, a flat face gives zero, a sphere 1 / r).
    void curvature(const std::array<double, 3>& w, const std::array<double, 3>& n, double s, double (&K)[6]) const;

private:
    struct Node {
        std::array<double, 3> lo, hi;   // the box of its triangles
        int first = 0, count = 0;       // a leaf: its triangles order_[first, first + count); count = 0: an inner node
        int right = 0;                  // an inner node: its second child (the first one follows it)
    };
    int build(int first, int count);
    void check_edges(std::vector<int>& part) const;
    std::array<double, 3> face_normal(int t) const;
    TriMesh b_;
    std::vector<int> order_;
    std::vector<Node> nodes_;
    std::vector<std::array<double, 3>> centre_;   // of each triangle's box (while the tree is built)
    std::array<double, 3> lo_{}, hi_{};
    double tiny_ = 0.0;                           // a distance that counts as zero: 1e-12 of the surface's size
};

}  // namespace fv
