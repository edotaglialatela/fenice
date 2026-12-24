#pragma once
#include "fv/Physics.hpp"

#include <functional>
#include <memory>

namespace fv {
class CellMesh;
}

namespace fv::detail {
struct Similarity {
    std::array<double, 6> stress;
    std::array<double, 3> heat, triple;
};

// This rank's strip of a box cut across y (or x) over several ranks, and what the model needs of the others.
struct StripLink {
    char dir = 'y';
    // `first` (n doubles) to the rank before, which receives it as its `hi`; `last` to the one after, as its `lo`. Periodic.
    std::function<void(const double* first, const double* last, double* lo, double* hi, size_t n)> swap;
    // The sums of this rank's (x, y) columns (row-major, `width` doubles each) into those of the whole box, on every rank.
    std::function<void(const std::vector<double>& mine, std::vector<double>& all, int width)> columns;
};

struct DynamicLES {
    std::vector<Similarity> cells, lo, hi;
    double viscosity = 0, diffusivity = 0, diffusion = 0;

    // Fit C, C/Pr_t and C_J over the periodic box for this residual. `prim`: the primitive states of the cells; `part`: null on one rank.
    void compute(const Mesh& m, const State* prim, double* const (*G)[3], double delta2, const StripLink* part);
    // Add the mixed stress, heat flux and turbulent diffusion to one viscous face.
    void add_flux(State& flux, int d, double area, double cp, double scale, const double dev[3],
                  const double vf[3], double dT, const Similarity& l, const Similarity& r) const;

    struct Work;                  // the arrays of compute(), kept between stages
    std::shared_ptr<Work> work;
};

// The model on the leaves of an unrefined mesh (CellFluxEngine). It filters rows of cells: the states go from the leaves to strips of the box,
// one a rank, and the similarity terms of the strips back to the leaves a rank holds. An (x, y) column of the fit has one owner, so its sums
// have the bits of one rank.
struct LeafDynamicLES {
    using Exchange = std::function<void(const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv)>;
    using Gather = std::function<void(const std::vector<double>& mine, std::vector<double>& all)>;
    DynamicLES model;
    std::vector<Similarity> leaves;   // per leaf of the share

    // From the states of the leaves b .. e - 1, those this rank owns (collective).
    void update(const CellMesh& m, const Field& U, const EOS& eos, int b, int e, int rank, int ranks, const Exchange& exchange, const Gather& gather);

private:
    void plan(const CellMesh& m, int b, int e, int rank, int ranks, const Exchange& exchange);
    const CellMesh* mesh_ = nullptr;   // the mesh of the plan, and its version
    int version_ = -1, b_ = -1, e_ = -1;
    int y0_ = 0, h_ = 0;               // the strip: its first row and its rows
    std::vector<int> row_;             // one rank: the cell of each leaf in the box
    // Several ranks: owned leaves to the entries of the strips (a row beside a strip too), cells of the strip to the leaves of the shares
    std::vector<std::vector<int>> send_leaf_, recv_slot_, send_cell_, recv_leaf_;
    std::vector<std::vector<double>> out_, in_;
    Field rows_, prim_;                // the strip with a row on either side; its primitive states
    std::vector<double> grad_;
};
}  // namespace fv::detail
