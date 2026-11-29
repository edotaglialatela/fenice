// Cut-cell geometry of a 2-D body on the uniform mesh: the fluid part of every cell the body's boundary crosses, the wetted
// fraction (aperture) of every face, the wall inside each cut cell, and the merge groups of the small cut cells.
// Everything comes from one clip of the cell square by the body polygon (a circle is its regular polygon), so the faces and
// the wall of a cut cell close exactly: sum over its faces of aperture x length x outward normal + wall vector = 0, to roundoff.
// The conservative wall (ibm_wall = "cut") is built on this; the geometry itself does not depend on the flow.
#pragma once

#include <array>
#include <vector>

#include "fv/Core.hpp"
#include "fv/Geometry.hpp"

namespace fv {

// Small cut cells (fluid fraction below this) have their state redistributed over a neighbourhood; a fixed constant, not a parameter.
constexpr double kCutMergeFraction = 0.5;
// A crossed cell with less fluid than this fraction counts as solid (an edge through a corner leaves no fluid area); its wetted faces
// become the wall of the fluid cells beyond them; fixed.
constexpr double kCutMinFraction = 1e-9;
// A cut cell with less fluid than this fraction is a sliver (under a wall that runs nearly along a grid line): it is linked to its
// partner (root) as one control volume, one state and one fit, its own faces and wall kept; fixed.
constexpr double kCutLinkFraction = 0.05;

// The cut-cell geometry of one body on one uniform 2-D mesh.
struct CutGeometry {
    // The crossed cells made solid (kCutMinFraction), and the area and first moment of the fluid they had: the fluid of the mesh is the
    // domain minus the body minus this.
    std::vector<int> removed;
    double removed_area = 0.0;
    std::array<double, 2> removed_moment{};
    // Fluid fraction of every cell: 1 fluid, 0 solid, in between a cut cell.
    std::vector<double> alpha;
    // Wetted fraction of every face, indexed like Mesh faces (x-faces, then y-faces): 1 open, 0 closed by the body.
    std::vector<double> beta;
    // The cut cells in ascending index, and per cut cell (same order) the wall inside it: its vector (length x unit normal pointing out
    // of the fluid, into the body), defined as minus the sum over the cell's faces of aperture x length x outward normal so that the
    // cell closes to one rounding (a uniform state at rest has a zero residual to roundoff); the same vector from the clipped body
    // edges (a check of the geometry: equal up to the rounding of the coordinates); the length of the clipped edges; and their
    // length-weighted midpoint.
    std::vector<int> cut;
    std::vector<std::array<double, 2>> wall_vec;
    std::vector<std::array<double, 2>> wall_vec_edges;
    std::vector<double> wall_len;
    std::vector<std::array<double, 2>> wall_mid;
    // Per cut cell (order of `cut`): the centroid of its fluid part, where its average sits (the reconstruction starts from there).
    std::vector<std::array<double, 2>> centroid;
    // Per cut cell (order of `cut`): the second moments of its fluid part about the centroid per unit area, (xx, xy, yy) = the mean of
    // (x - xc)^2, (x - xc)(y - yc), (y - yc)^2 over the fluid part (a whole cell: dx^2 / 12, 0, dy^2 / 12).
    std::vector<std::array<double, 3>> moment;
    // Per face: the midpoint of its wetted part as a fraction of the face from its lower end (0.5 for a whole face), where its flux is taken.
    std::vector<double> face_mid;
    // Merge group of every cell: the cell itself, or for a small cut cell (alpha < kCutMergeFraction) the cell whose state it shares (a
    // cut or fluid cell that is not small). Several small cells may share one root.
    std::vector<int> root;
    // Position of cell c in `cut`, or -1.
    int cut_index(int c) const;
};

// Number of sides of the polygon a circle of radius r is replaced by (the area error is far below the truncation error of any mesh used).
constexpr int kCutCircleSides = 256;

// The regular polygon of a circle (counter-clockwise, kCutCircleSides vertices on the circle).
Polygon2D circle_polygon(double cx, double cy, double r);

// Cut-cell geometry of the body bounded by `body` (closed polygon, either orientation) on the uniform 2-D mesh `m`. Throws if a small
// cut cell has no route to a cell that is not small (a sliver of fluid surrounded by the body).
CutGeometry build_cut_geometry(const Mesh& m, const Polygon2D& body);

// Per cut cell (order of g.cut): the closure defect |sum over the faces of beta L n + v| for v = wall_vec (one rounding by construction)
// or, with `edges`, v = wall_vec_edges (the consistency of the face apertures with the clipped edges); unit-test helpers.
std::vector<double> cut_closure_defects(const Mesh& m, const CutGeometry& g, bool edges = false);

}  // namespace fv
