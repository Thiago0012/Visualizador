/* Abre o LQCViw com o Python do pacote. Compilado duas vezes: LQCViw.exe (janela) e lqcviw-cli.exe (terminal, com -DTERMINAL). */
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <stdlib.h>
#include <wchar.h>

static wchar_t dir[32768], cmd[65536];

/* Argumentos como vieram, sem o nome do programa. */
static const wchar_t *tail(void) {
    const wchar_t *p = GetCommandLineW();
    int quoted = 0;
    for (; *p && (quoted || (*p != L' ' && *p != L'\t')); p++)
        if (*p == L'"') quoted = !quoted;
    while (*p == L' ' || *p == L'\t') p++;
    return p;
}

static int run(void) {
    STARTUPINFOW s = { sizeof s };
    PROCESS_INFORMATION p;
    DWORD code = 0;
    const wchar_t *args = tail();
    wchar_t *end;
    GetModuleFileNameW(NULL, dir, 32768);
    end = wcsrchr(dir, L'\\');
    if (end) *end = 0;
    if (wcslen(dir) * 2 + wcslen(args) + 128 > sizeof cmd / sizeof *cmd) return 1;
#ifdef TERMINAL
    wsprintfW(cmd, L"\"%s\\python\\python.exe\" -I -X utf8 \"%s\\lqcviw.py\" ", dir, dir);
    SetConsoleCtrlHandler(NULL, TRUE);
#else
    wsprintfW(cmd, L"\"%s\\python\\pythonw.exe\" -I -X utf8 \"%s\\lqcviw.py\" ", dir, dir);
    AllowSetForegroundWindow(ASFW_ANY);
#endif
    wcscat(cmd, args);
#ifdef TERMINAL
    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &s, &p)) {
#else
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &s, &p)) {
#endif
        MessageBoxW(NULL, L"O LQCViw n\u00e3o p\u00f4de ser aberto. Instale-o de novo.", L"LQCViw", MB_ICONERROR);
        return 1;
    }
#ifdef TERMINAL
    WaitForSingleObject(p.hProcess, INFINITE);
    GetExitCodeProcess(p.hProcess, &code);
#endif
    CloseHandle(p.hThread);
    CloseHandle(p.hProcess);
    return (int)code;
}

#ifdef TERMINAL
int main(void) { return run(); }
#else
int WINAPI WinMain(HINSTANCE a, HINSTANCE b, LPSTR c, int d) { (void)a; (void)b; (void)c; (void)d; return run(); }
#endif
