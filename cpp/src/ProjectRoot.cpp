#include "fv/Params.hpp"

#include <filesystem>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#ifndef FV_PROJECT_ROOT
#define FV_PROJECT_ROOT "."
#endif

namespace fs = std::filesystem;

namespace fv {

namespace {

// The running executable, or an empty path if the system does not say.
fs::path executable_path() {
#ifdef _WIN32
    std::vector<wchar_t> buf(32768);
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    return n == 0 || n >= buf.size() ? fs::path() : fs::path(std::wstring(buf.data(), n));
#elif defined(__APPLE__)
    std::vector<char> buf(32768);
    uint32_t size = static_cast<uint32_t>(buf.size());
    return _NSGetExecutablePath(buf.data(), &size) == 0 ? fs::path(buf.data()) : fs::path();
#else
    std::error_code ec;
    return fs::read_symlink("/proc/self/exe", ec);
#endif
}

}   // namespace

std::string find_project_root(const std::string& executable) {
    std::error_code ec;
    fs::path dir = fs::path(executable).parent_path();
    for (int up = 0; up < 4 && !dir.empty(); ++up) {
        if (fs::is_directory(dir / "cases", ec) && fs::is_regular_file(dir / "cpp" / "logo.txt", ec)) return dir.generic_string();
        if (dir == dir.parent_path()) break;
        dir = dir.parent_path();
    }
    return FV_PROJECT_ROOT;
}

const std::string& project_root() {
    static const std::string root = [] {
        try {
            return find_project_root(executable_path().string());
        } catch (const std::exception&) { return std::string(FV_PROJECT_ROOT); }   // a folder name the narrow strings cannot hold
    }();
    return root;
}

}   // namespace fv
