#include "test_common.hpp"
#include "fv/UnstructuredMesh.hpp"

TEST(unstructured_geometry) {
    for (int n : {4,12}) {
        auto m = UnstructuredMesh::read(std::string(FV_PROJECT_ROOT) + (n == 4 ? "/cpp/tests/quad.msh" : "/cpp/tests/tri.msh"));
        CHECK(static_cast<int>(m.volume.size()) == n);
        CHECK_NEAR(std::accumulate(m.volume.begin(), m.volume.end(), 0.), 1., 1e-14);
        std::set<std::string> expected{"left","right","bottom","top"};
        CHECK(std::set<std::string>(m.names.begin(),m.names.end()) == expected);
        for (int i = 0; i < n; ++i) {
            double x = 0, y = 0;
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                int f = m.faces[j];
                double a = m.owner[f] == i ? m.area[f] : -m.area[f];
                x += a*m.normal.x[f];
                y += a*m.normal.y[f];
                CHECK((m.patch[f] >= 0) == (m.neighbour[f] < 0));
            }
            CHECK(std::hypot(x,y) < 1e-14);
        }
    }
}

TEST(unstructured_bad_file) {
    auto path = tmp_dir() / "bad.msh";
    std::ofstream(path) << "$MeshFormat\n2.2 0 8\n";
    bool refused = false;
    try { UnstructuredMesh::read(path.string()); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()).find("4.1 ASCII") != std::string::npos; }
    CHECK(refused);
}
