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
    // Node positions, centroids, outward unit normals and centre offsets.
    Coordinates nodes, centre, midpoint, normal, delta;
    // Per-cell geometry followed by face measures.
    std::vector<double> volume, inverse, inv_h, area;
    // Perimeter connectivity and cell-to-face adjacency share the offsets in 2-D.
    std::vector<int> offsets{0}, vertices, faces;
    // Cell types for output.
    std::vector<int> type;
    // Face incidence and boundary index (-1 for absent).
    std::vector<int> owner, neighbour, patch;
    // Boundary names.
    std::vector<std::string> names;
    // Read a planar MSH 4.1 ASCII mesh.
    static UnstructuredMesh read(const std::string& path);
};
}
