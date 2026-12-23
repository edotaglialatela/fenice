// Fenice.exe of the Windows package: starts the workbench with the Python that is in the package, and shows where the error text is
// if it does not come up. Everything is found from the folder of this program, so the package can be unpacked anywhere.
#include <windows.h>

#include <string>
#include <vector>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    std::vector<wchar_t> buf(32768);
    GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    std::wstring root(buf.data());
    root.resize(root.find_last_of(L'\\'));

    const std::wstring python = root + L"\\runtime\\pythonw.exe";
    if (GetFileAttributesW(python.c_str()) == INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(nullptr, L"The files next to Fenice.exe are missing. Unpack the whole zip file first, then start Fenice.exe from the unpacked folder.",
                    L"Fenice", MB_ICONERROR);
        return 1;
    }
    SetEnvironmentVariableW(L"FENICE_EXE", (root + L"\\bin\\fenice.exe").c_str());

    GetTempPathW(static_cast<DWORD>(buf.size()), buf.data());
    const std::wstring log = std::wstring(buf.data()) + L"fenice-workbench.log";
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    const HANDLE out = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    const bool logged = out != INVALID_HANDLE_VALUE;
    if (logged) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = si.hStdError = out;
    }
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + python + L"\" \"" + root + L"\\gui\\workbench.py\"";
    if (!CreateProcessW(python.c_str(), &cmd[0], nullptr, nullptr, TRUE, 0, nullptr, root.c_str(), &si, &pi)) {
        MessageBoxW(nullptr, L"The workbench could not be started.", L"Fenice", MB_ICONERROR);
        return 1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (code != 0)
        MessageBoxW(nullptr, (L"The workbench stopped with an error. The details are in\n" + log).c_str(), L"Fenice", MB_ICONERROR);
    return static_cast<int>(code);
}
