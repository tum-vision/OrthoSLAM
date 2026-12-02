#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
basalt="${BASALT_DIR:-$root/third_party/basalt}"
if [[ ! -d "$basalt/thirdparty/basalt-headers/include" ]]; then
    mkdir -p -- "$(dirname -- "$basalt")"
    if [[ ! -d "$basalt/.git" ]]; then
        git clone https://gitlab.freedesktop.org/mateosss/basalt.git "$basalt"
    fi
    git -C "$basalt" checkout df6e970c8da7636eb401a09e3317fbeaaf829b9a
    git -C "$basalt" submodule update --init thirdparty/basalt-headers
    git -C "$basalt/thirdparty/basalt-headers" submodule update --init thirdparty/Sophus thirdparty/cereal
fi
py="${PYTHON:-python}"
build="${BUILD_DIR:-$root/build}"
cmake -S "$root/orthoslam/cpp" -B "$build" -DBASALT="$basalt" \
    -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" \
    -DPYTHON_EXECUTABLE="$("$py" -c 'import sys; print(sys.executable)')" "$@"
cmake --build "$build" --parallel "${BUILD_JOBS:-2}"
ctest --test-dir "$build" --output-on-failure
