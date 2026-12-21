#include <string>

#include "fv/IO.hpp"
#include "fv_version.hpp"

namespace fv {

std::string solver_version() {
    std::string s = "Fenice, commit " FV_GIT_COMMIT;
#if defined(__clang__)
    s += ", Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    s += ", GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#elif defined(_MSC_VER)
    s += ", MSVC " + std::to_string(_MSC_VER);
#endif
#ifdef _OPENMP
    s += ", OpenMP";
#endif
#ifdef FV_USE_MPI
    s += ", MPI";
#endif
    return s;
}

}  // namespace fv
