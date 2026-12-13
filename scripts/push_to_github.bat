@echo off
REM ---------------------------------------------------------------------------
REM Push the BIRN branches to GitHub, refusing to do so while the repository is
REM publicly visible (docs/PROJECT_MASTER.md contains internal research context).
REM
REM Usage, from Anaconda Prompt (any folder):
REM   scripts\push_to_github.bat          run all checks, then push
REM   scripts\push_to_github.bat check    run all checks and a dry-run push only
REM ---------------------------------------------------------------------------
setlocal EnableExtensions EnableDelayedExpansion

set "REPO=humbertogn-coder/BIRN"
set "EXPECTED_URL=https://github.com/%REPO%.git"
set "BRANCHES=main feat/reactor-core feat/trainable-networks feat/phase3-comparisons feat/quickfix-readout-inputs feat/fair-comparison feat/physics-gonogo feat/sakuu-forecast explore/reactor-zoo feat/trainable-pfr"
set "MODE=%~1"

cd /d "%~dp0.." || exit /b 1

where git >nul 2>&1
if errorlevel 1 (
    echo ERROR: git was not found on PATH.
    exit /b 1
)

REM 1. The remote must be the confirmed BIRN repository.
set "URL="
for /f "delims=" %%u in ('git remote get-url origin 2^>nul') do set "URL=%%u"
if /i not "!URL!"=="%EXPECTED_URL%" (
    echo ERROR: origin is "!URL!", expected "%EXPECTED_URL%".
    exit /b 1
)

REM 2. Refuse to push while the repository is public. An anonymous request to the
REM    GitHub API returns 200 for a public repository and 404 for a private one.
set "HTTP="
for /f %%c in ('curl -s -o NUL -w "%%{http_code}" https://api.github.com/repos/%REPO%') do set "HTTP=%%c"
if "!HTTP!"=="200" (
    echo STOP: https://github.com/%REPO% is PUBLIC. Nothing was pushed.
    echo Make it private first: GitHub ^> Settings ^> General ^> Danger Zone ^> Change visibility.
    exit /b 1
)
if not "!HTTP!"=="404" (
    echo WARNING: could not verify the repository visibility, HTTP status "!HTTP!".
    set /p "ANSWER=Type PRIVATE to confirm that the repository is private: "
    if /i not "!ANSWER!"=="PRIVATE" (
        echo Aborted. Nothing was pushed.
        exit /b 1
    )
)
echo OK: visibility check passed.

REM 3. Commits are attributed to the configured identity.
set "NAME="
set "EMAIL="
for /f "delims=" %%n in ('git config user.name') do set "NAME=%%n"
for /f "delims=" %%e in ('git config user.email') do set "EMAIL=%%e"
if not defined NAME (
    echo ERROR: no Git identity. Run: git config --global user.name "Your Name"
    exit /b 1
)
echo OK: Git identity: !NAME!, !EMAIL!

REM 4. Do not push with uncommitted work in the tree.
set "DIRTY="
for /f "delims=" %%s in ('git status --porcelain') do set "DIRTY=1"
if defined DIRTY (
    echo ERROR: uncommitted changes. Commit or stash them first:
    git status --short
    exit /b 1
)
echo OK: working tree clean.

REM 5. Every branch must exist locally.
for %%b in (%BRANCHES%) do (
    git rev-parse --verify --quiet refs/heads/%%b >nul
    if errorlevel 1 (
        echo ERROR: local branch %%b not found.
        exit /b 1
    )
)
echo OK: branches found: %BRANCHES%

REM 6. Push each branch, or only simulate with "check".
set "DRY="
if /i "%MODE%"=="check" set "DRY=--dry-run"
for %%b in (%BRANCHES%) do (
    echo.
    echo === git push %DRY% -u origin %%b
    git push %DRY% -u origin %%b
    if errorlevel 1 (
        echo ERROR: push of %%b failed. Local branches are unchanged.
        exit /b 1
    )
)

echo.
if defined DRY (
    echo Check finished: nothing was pushed.
) else (
    echo Done. Open a pull request from feat/trainable-pfr into main:
    echo https://github.com/%REPO%/compare/main...feat/trainable-pfr?expand=1
)
endlocal
