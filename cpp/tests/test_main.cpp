// Unit tests for the C++ solver, main(). The tests are in test_*.cpp; test_common.hpp has the harness.
// Self-contained harness: run `fenice_tests` (exit code = number of failed checks).
#include "test_common.hpp"

#include <cstdlib>

int g_fail = 0, g_checks = 0;

std::vector<TestCaseReg>& registry() {
    static std::vector<TestCaseReg> r;   // function-local: registration from several files does not depend on their initialisation order
    return r;
}

// fenice_tests                 all tests (what CI runs)
// fenice_tests --list          the names, one per line
// fenice_tests --shard K/N     part K of N of the tests (every N-th from the K-th); the parts together are all of them
// fenice_tests NAME [NAME ..]  the tests whose name contains any of the arguments; a filter that matches nothing is an error
int main(int argc, char** argv) {
    // the tests run with the halo check of a rank's share on (CellFluxEngine::localize), whatever the environment says
#ifdef _WIN32
    _putenv_s("FENICE_CHECK_HALO", "1");
#else
    setenv("FENICE_CHECK_HALO", "1", 1);
#endif
    std::vector<std::string> filters;
    size_t shard = 0, shards = 1;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--list") {
            for (const auto& t : registry()) std::printf("%s\n", t.name);
            return 0;
        }
        if (std::string(argv[a]) == "--shard") {
            int k = 0, n = 0;
            if (a + 1 >= argc || std::sscanf(argv[++a], "%d/%d", &k, &n) != 2 || k < 1 || k > n) {
                std::printf("--shard needs K/N with 1 <= K <= N\n");
                return 2;
            }
            shard = static_cast<size_t>(k - 1);
            shards = static_cast<size_t>(n);
            continue;
        }
        filters.emplace_back(argv[a]);
    }
    auto selected = [&](const char* name) {
        if (filters.empty()) return true;
        for (const std::string& f : filters)
            if (std::string(name).find(f) != std::string::npos) return true;
        return false;
    };
    int failed_tests = 0;
    size_t ran = 0, index = 0;
    for (const auto& t : registry()) {
        if (index++ % shards != shard || !selected(t.name)) continue;
        ++ran;
        const int before = g_fail;
        std::printf("[ RUN  ] %s\n", t.name);
        std::fflush(stdout);
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_fail;
            std::printf("    EXCEPTION: %s\n", e.what());
        }
        const bool ok = g_fail == before;
        failed_tests += ok ? 0 : 1;
        std::printf("[ %s ] %s\n", ok ? " OK " : "FAIL", t.name);
    }
    if (ran == 0) {
        std::printf("no test matches the filter (fenice_tests --list shows the names)\n");
        return 2;
    }
    std::printf("\n%zu tests, %d checks, %d failed checks, %d failed tests\n", ran, g_checks, g_fail, failed_tests);
    return failed_tests == 0 ? 0 : 1;
}
