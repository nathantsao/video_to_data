#!/bin/bash
# Create the flash_chord Intel XPU venv from pyproject.xpu.toml on a clean clone.
#
# uv reads only pyproject.toml, so the XPU file is staged into a scratch project.
# Torch comes from the PyTorch XPU index; warp is the Intel SYCL fork, not PyPI warp-lang.
#
# Env overrides: VENV_DIR, PYTHON_VERSION, TORCH_SPEC, WARP_REPO, WARP_BRANCH, WARP_SRC
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.15.0}"
WARP_REPO="${WARP_REPO:-https://github.com/nathantsao/warp.git}"
WARP_BRANCH="${WARP_BRANCH:-intel-1.18}"
WARP_SRC="${WARP_SRC:-${REPO_ROOT}/../../thirdparty/warp}"

command -v uv >/dev/null || { echo "uv is required on PATH" >&2; exit 1; }

if [[ ! -d "${WARP_SRC}" ]]; then
    git clone --branch "${WARP_BRANCH}" "${WARP_REPO}" "${WARP_SRC}"
fi
WARP_SRC="$(cd "${WARP_SRC}" && pwd)"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
cp "${REPO_ROOT}/pyproject.xpu.toml" "${WORK_DIR}/pyproject.toml"
cp -r "${REPO_ROOT}/src" "${WORK_DIR}/src"
cp "${REPO_ROOT}/README.md" "${WORK_DIR}/README.md"

# Pin torch: its XPU index and sources live in pyproject.xpu.toml.
sed -i "/^dependencies = \[/a \    \"${TORCH_SPEC}\"," "${WORK_DIR}/pyproject.toml"

(cd "${WORK_DIR}" && uv lock --python "${PYTHON_VERSION}")
(cd "${WORK_DIR}" && UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync --python "${PYTHON_VERSION}" --extra dev)
# The sync editable-links the project to WORK_DIR, which is deleted on exit; install a copy instead.
uv pip install --python "${VENV_DIR}/bin/python" --no-deps --reinstall "${WORK_DIR}"

PY="${VENV_DIR}/bin/python"
SITE="$("${PY}" -c 'import site; print(site.getsitepackages()[0])')"

# Drop PyPI warp-lang (pulled in by mujoco-warp) and put the fork first on sys.path.
uv pip uninstall --python "${PY}" warp-lang >/dev/null 2>&1 || true
printf '%s\n' "${WARP_SRC}" > "${SITE}/zz_intel_warp_fork.pth"

# Build warp-sycl.so with icpx if it is missing (requires the oneAPI environment).
if [[ ! -f "${WARP_SRC}/warp/bin/warp-sycl.so" ]]; then
    command -v icpx >/dev/null || { echo "icpx not found; source the oneAPI setvars.sh first" >&2; exit 1; }
    (cd "${WARP_SRC}" && "${PY}" build_lib.py --sycl --no-cuda)
fi
test -f "${WARP_SRC}/warp/bin/warp-sycl.so"

"${PY}" -c 'import sys, torch, warp as wp; assert wp.__file__.startswith(sys.argv[1]), wp.__file__; print("torch", torch.__version__, "| warp", wp.config.version, "from", wp.__file__)' "${WARP_SRC}"
echo "XPU venv ready: ${VENV_DIR}"
