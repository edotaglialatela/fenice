// Cut-cell geometry of a 2-D body on the uniform mesh: the fluid part of every cell the body's boundary crosses, the wetted
// fraction (aperture) of every face, the wall inside each cut cell, and the merge groups of the small cut cells.
// Everything comes from one clip of the cell square by the body polygon (a circle is its regular polygon), so the faces and
// the wall of a cut cell close exactly: sum over its faces of aperture x length x outward normal + wall vector = 0, to roundoff.
// The conservative wall is built on this; the geometry itself does not depend on the flow.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "fv/Core.hpp"
#include "fv/Geometry.hpp"

namespace fv {

// Small cut cells (fluid fraction below this) have their state redistributed over a neighbourhood; a fixed constant, not a parameter.
constexpr double kCutMergeFraction = 0.5;
// A crossed cell with less fluid than this fraction counts as solid (an edge through a corner leaves no fluid area); its wetted faces
// become the wall of the fluid cells beyond them; fixed. Its volume is lost to a moving wall's sweep, so it is close to roundoff.
constexpr double kCutMinFraction = 1e-12;
// The limit on the mesh `m`: kCutMinFraction, but at least 64 roundings of the largest coordinate relative to the cell size (the larger of the two
// from about 70 cells on; 1.5e-11 at 1024 cells): below that the position of the wall in the cell, and with it the centroid of the fluid, is noise.
double cut_min_fraction(const Mesh& m);
// Two apertures or wetted lengths that differ by less than this relative amount tie when a cell picks a neighbour (the first in the
// fixed order left, right, bottom, top wins): a choice symmetric under mirrors about the axes; fixed.
constexpr double kCutTie = 1e-12;
// A cut cell with less fluid than this fraction is a sliver (under a wall that runs nearly along a grid line): it is linked to its
// partner (root) as one control volume, one state and one fit, its own faces and wall kept; fixed.
constexpr double kCutLinkFraction = 0.05;
// The slope of a small cell's neighbourhood is fitted over five cells in a direction in which the 3-cell block reaches less than this many
// cells from the neighbourhood's centroid. Across a wall along the grid the block reaches 0.5 to 0.75 when the cut cell holds 0.366 to 0.5 of
// fluid: one row of cells, and a slope through it alone gives the small cell its own value back, however wrong; fixed.
constexpr double kCutFitReach = 0.8;
// Two centroids closer than the root of this (in cells) are the same point but for rounding: two small cells that share with each other have
// one neighbourhood, and the fit of the slope must not take it as a second point; fixed.
constexpr double kCutSamePlace = 1e-20;
// The band fit with the wall (fixed constants): a wall row's weight is 1 / max(d, kCutWallMinDistance h)^2; a block whose fluid neighbours
// do not span the space (relative determinant below kCutWellPosed) keeps the ghost-value stencil; the curvature balance fades out from
// |u_n| = kCutCurvAlpha |u_t|; a quadratic velocity fit whose pivots fall below kCutQuadWellPosed of the largest keeps the linear one.
constexpr double kCutWallMinDistance = 0.5, kCutWellPosed = 1e-3, kCutCurvAlpha = 0.2, kCutQuadWellPosed = 1e-8;

// The cut-cell geometry of one body on one uniform 2-D mesh.
struct CutGeometry {
    // The window of the mesh it is built on (cut_window): its first column and row in the mesh; 0, 0 for the whole mesh.
    int i0 = 0, j0 = 0;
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

// Smallest number of sides of the polygon a circle is replaced by.
constexpr int kCutCircleSides = 256;

// Number of sides for a circle of radius r on cells of size h: kCutCircleSides, doubled until no side is longer than a cell (beside a slip
// wall the flow sees longer ones, and the error grows as the mesh is refined).
int circle_sides(double r, double h);

// The regular polygon of a circle (counter-clockwise, `sides` vertices on the circle).
Polygon2D circle_polygon(double cx, double cy, double r, int sides = kCutCircleSides);

// Cut-cell geometry of the body bounded by `body` (closed polygon, either orientation) on the uniform 2-D mesh `m`. Throws if a small
// cut cell has no route to a cell that is not small (a sliver of fluid surrounded by the body). On a window (cut_window): `m` has the
// window's cell counts and the mesh's origin, spacing and extent, (i0, j0) is the window's first cell; every coordinate is the mesh's
// own (x0 + (i0 + i) dx), so the window's numbers are those of the whole mesh. Cells and faces are numbered in the window.
CutGeometry build_cut_geometry(const Mesh& m, const Polygon2D& body, int i0 = 0, int j0 = 0);

// Per cut cell (order of g.cut): the closure defect |sum over the faces of beta L n + v| for v = wall_vec (one rounding by construction)
// or, with `edges`, v = wall_vec_edges (the consistency of the face apertures with the clipped edges); unit-test helpers.
std::vector<double> cut_closure_defects(const Mesh& m, const CutGeometry& g, bool edges = false);

// Number of sub-intervals of a step on which the apertures of a turning body are sampled (a translation is integrated exactly).
constexpr int kCutSweepSamples = 8;

// A face of a mesh for the swept apertures: its axis (0: the face below cell (i, j, k) along x, 1: along y, 2: along z) and that cell (window
// numbers), and its apertures at the start and the end of the step (the geometries' own).
struct SweptFace {
    int axis = 0, i = 0, j = 0, k = 0;
    double b0 = 1.0, b1 = 1.0;
};

// The apertures of `faces` averaged over a step in which the body polygon moves rigidly from `body` (s = 0): translated by (tx, ty) and
// turned by `turn` about (px, py) (the pivot at s = 0) at s = 1, both linearly in s; on the mesh `m` with the window offset (i0, j0) (as
// build_cut_geometry). A translation: exact (the length of a face outside the body is linear in s between the events where a vertex crosses
// the face's line or an edge passes an end of the face; its value in the middle of each interval, as it jumps at the event where a side
// parallel to the face crosses the line); with a turn: the trapezoid rule on kCutSweepSamples sub-intervals, the end values b0, b1. Over a step the volume a cell's faces sweep is then dt u . (minus the wall
// vector at the start) plus the change of these averages from the start (the moving wall's swept-volume exchange).
std::vector<double> swept_apertures(const Mesh& m, const Polygon2D& body, double tx, double ty, double turn, double px, double py,
                                    const std::vector<SweptFace>& faces, int i0 = 0, int j0 = 0);

// Cut-cell geometry of a body on a uniform 3-D mesh, stored per cut cell only (the whole-mesh part is one byte per cell). A cut cell has
// fluid and at least one face that is not wholly open; every other cell is a whole fluid cell or a cell of the body (`solid`). The six
// faces of a cell are numbered x-, x+, y-, y+, z-, z+. As in 2-D the wall vector closes each cut cell: the sum over its faces of aperture
// x area x outward normal plus the wall vector is zero to one rounding.
struct CutGeometry3 {
    // The window of the mesh it is built on (cut_window3): its first cell along x, y, z in the mesh; 0, 0, 0 for the whole mesh.
    int i0 = 0, j0 = 0, k0 = 0;
    std::vector<char> solid;                        // per cell of the mesh: 1 for a cell of the body (no fluid)
    std::vector<int> cut;                           // the cut cells, ascending
    // per cut cell (order of `cut`):
    std::vector<double> alpha;                      // fluid fraction
    std::vector<std::array<double, 6>> beta;        // wetted fraction of each face
    std::vector<std::array<double, 12>> face_mid;   // centroid of each face's wetted part: fractions of the face along its two other axes (ascending)
    std::vector<std::array<double, 3>> wall_vec;    // area x unit normal out of the fluid (into the body)
    std::vector<double> wall_area;                  // area of the wall inside the cell
    std::vector<std::array<double, 3>> wall_mid;    // area-weighted centroid of that wall
    std::vector<std::array<double, 3>> centroid;    // centroid of the fluid part
    std::vector<std::array<double, 6>> moment;      // second moments of the fluid part about the centroid per unit volume: xx, xy, xz, yy, yz, zz
    std::vector<int> root;                          // the cell a sliver is linked to / a small cell's root (the cell itself otherwise)
    // Position of cell c in `cut`, or -1.
    int cut_index(int c) const;
    // Fluid fraction of any cell, and the aperture of side s (0..5) of any cell of `m`.
    double alpha_of(int c) const;
    double face_beta(const Mesh& m, int c, int s) const;
};

// The component along axis d of a rigid motion (the velocity ub of the point `pivot`, the angular velocity om about it) at the face across the +
// side of cell lo along d: at the centroid of the face's wetted part, averaged over the geometries a and b. For the volume a turning wall sweeps.
double swept_face_velocity(const Mesh& m, const CutGeometry3& a, const CutGeometry3& b, int lo, int d, const double* ub, const double* om,
                           const double* pivot);

// The geometry of a 2-D body extruded along z through every layer of the 3-D mesh `m` (its layers are the 2-D mesh of `layer`, built on
// the same nx, ny, spacing and origin): every layer repeats the 2-D cut cells, the z faces of a cut cell are wetted like its fluid fraction.
CutGeometry3 extrude_cut_geometry(const Mesh& m, const CutGeometry& layer);

// A closed triangulated surface: vertices and triangles (vertex indices, counter-clockwise seen from outside, so the normals point out
// of the body). Every edge is shared by exactly two triangles.
struct TriMesh {
    std::vector<std::array<double, 3>> v;
    std::vector<std::array<int, 3>> t;
};

// The sphere as a subdivided icosahedron, the vertices on the sphere, every edge at most max_edge long.
TriMesh sphere_tri_mesh(double cx, double cy, double cz, double r, double max_edge);
// The volume inside a closed triangulated surface, and the area of its slice by the plane x_d = X (the slices of build_cut_geometry3).
double tri_mesh_volume(const TriMesh& b);
double tri_mesh_slice_area(const TriMesh& b, int d, double X);

// The cut-cell geometry of the closed triangulated body on the uniform 3-D mesh `m`: each triangle clipped exactly to the cell boxes and
// the body sliced by the grid planes (a point on a plane counts as above it, everywhere), the fluid fraction and moments by the divergence
// theorem, the wall vector by closure; crossed cells with less than kCutMinFraction fluid are solid, and a face of a solid cell is closed
// (its wetted part is the wall of the cell beyond). A body that reaches beyond a side of the mesh is cut there. Throws if the surface is not
// closed or a small cut cell has no route to one that is not small.
// With `window` (first cell and cell counts along x, y, z: a box of `m` holding the body's cells and their neighbours) the cells are numbered in
// the window and `solid` covers it only; every number is that of the whole mesh.
// `gather` (several ranks, this one `part` of `parts`): the ranks share the sums of the triangle pieces per cell, every parts-th cell
// that holds triangles each, and gather them (every rank's doubles on every rank, in rank order); the same geometry as one rank's.
using CutGather = std::function<void(const std::vector<double>& mine, std::vector<double>& all)>;
CutGeometry3 build_cut_geometry3(const Mesh& m, const TriMesh& body, const std::array<int, 6>* window = nullptr, const CutGather* gather = nullptr,
                                 int part = 0, int parts = 1);

// How many cut cells hold walls that face away from each other (the wall vector shorter than a quarter of the wall's area): a part of the
// body thinner than a cell, or an edge sharper than about 30 degrees. Such a cell has one state for the fluid on both sides.
int cut_thin_cells3(const CutGeometry3& g);

// Per cut cell (order of g.cut): |sum over the faces of beta A n + wall_vec| (unit-test helper).
std::vector<double> cut_closure_defects3(const Mesh& m, const CutGeometry3& g);

// The open fractions of `faces` (SweptFace, window numbers of the window (i0, j0, k0) of the 3-D mesh `m`) averaged over a step in which the
// closed triangulated body translates from `body` (s = 0) by `t` (s = 1), exactly: between the events (a vertex crosses the face's plane, a
// corner of the slice crosses a line of the face's sides, a side of the slice passes a corner of the face) the clipped slice's corners move
// linearly and its area is quadratic in s, so two Gauss points on each interval are exact (never at an event: the area jumps where a side of the
// body parallel to the plane crosses it). The values are 1 - (solid area of the face) / (its area) from the slices of the translated body (as
// build_cut_geometry3's; where a crossed cell below kCutMinFraction was made solid, the body's own: its fluid neighbour keeps its whole fluid
// fraction). b0, b1 unused. With parts > 1 only the planes of faces numbered part, part + parts, ... (ascending (axis, plane)) are computed,
// the other faces left NaN: the ranks of a run share the planes (each face's value is that of the whole computation).
std::vector<double> swept_apertures3(const Mesh& m, const TriMesh& body, const std::array<double, 3>& t, const std::vector<SweptFace>& faces,
                                     int i0 = 0, int j0 = 0, int k0 = 0, int part = 0, int parts = 1);

// The same for a body that turns: `body_at(s)` is the triangulated body at the fraction s of the step. The trapezoid rule on
// kCutSweepSamples sub-intervals, as for a turning polygon.
std::vector<double> swept_apertures3(const Mesh& m, const std::function<TriMesh(double)>& body_at, const std::vector<SweptFace>& faces, int i0 = 0,
                                     int j0 = 0, int k0 = 0, int part = 0, int parts = 1);

}  // namespace fv
