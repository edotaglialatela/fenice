#pragma once
#include <array>
#include <string>
#include <vector>

namespace fv {
// Per-component geometry indexed by node, cell or face.
struct Coordinates {
    // Cartesian components.
    std::vector<double> x, y, z;
    // Append a point or vector.
    void add(double a, double b, double c = 0) {
        x.push_back(a);
        y.push_back(b);
        z.push_back(c);
    }
};

// Cells in Morton order and faces in owner order.
struct UnstructuredMesh {
    // 2 for a plane of polygons, 3 for a volume of polyhedra.
    int dim = 2;
    // Node positions, centroids, outward unit normals and centre offsets.
    Coordinates nodes, centre, midpoint, normal, delta;
    // Two unit tangents of each face, completing the normal to a right-handed frame (3-D only).
    Coordinates tangent1, tangent2;
    // Per-cell geometry followed by face measures.
    std::vector<double> volume, inverse, inv_h, area;
    // Cell-to-face adjacency.
    std::vector<int> offsets{0}, faces;
    // Cell-to-node connectivity in the node order of the output format (in 2-D the perimeter, with the same offsets as the faces).
    std::vector<int> vertex_offsets{0}, vertices;
    // Cell types for output.
    std::vector<int> type;
    // Face incidence and boundary index (-1 for absent).
    std::vector<int> owner, neighbour, patch;
    // Boundary names.
    std::vector<std::string> names;
    // Read a planar (2-D) or volume (3-D) MSH 4.1 ASCII mesh.
    static UnstructuredMesh read(const std::string& path);
};

// The part of a mesh one rank works on: its own block of cells, two layers of neighbours, and the faces of the block and of
// the first layer. Geometry and the face order of every cell are copies of the whole mesh, so results do not depend on the cut.
struct MeshPart {
    // Local cells: the own block first, then the first layer, then the second. Local faces: those of own cells first. Nodes and
    // cell-to-node connectivity are left out (output uses the whole mesh).
    UnstructuredMesh mesh;
    // Index of each local cell in the whole mesh.
    std::vector<int> global;
    // Number of own cells, of own plus first-layer cells, and of faces that touch an own cell.
    int owned = 0, inner = 0, flux = 0;
    // For every rank, the local own cells it needs and the local halo cells it supplies, both in the order of the whole mesh.
    std::vector<std::vector<int>> send, receive;
};

// First cell of a rank's block in the whole mesh; block_begin(cells, size, size) == cells.
int block_begin(int cells, int rank, int size);
// Cut the whole mesh for one rank of `size`.
MeshPart partition(const UnstructuredMesh& whole, int rank, int size);
}
