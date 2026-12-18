#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
deps="${NATIVE_DEPS_PREFIX:-$ROOT/deps/native}"
export PKG_CONFIG_PATH="$deps/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
game="${1:-hex}"
case "$game" in
    hex) default_len=19; game_suffix=""; cmake_game=HEX ;;
    y) default_len=27; game_suffix="-y"; cmake_game=Y ;;
    *) echo "Usage: $0 [hex|y] [backend cmake options...]" >&2; exit 1 ;;
esac
if (( $# )); then shift; fi
default_backend=opencl
suffix=so
if [[ $(uname) == Darwin ]]; then
    default_backend=metal
    suffix=dylib
fi
backend="$(echo "${USE_BACKEND:-$default_backend}" | tr '[:upper:]' '[:lower:]')"
if [[ "$game" == y && -f "$ROOT/build-engine-y/native/$backend/CMakeCache.txt" ]]; then
    default_len="$(awk -F= '$1 == "COMPILE_MAX_BOARD_LEN:STRING" {print $2}' "$ROOT/build-engine-y/native/$backend/CMakeCache.txt")"
fi
board_len="${COMPILE_MAX_BOARD_LEN:-$default_len}"
build_suffix=""
if [[ "$game" == hex && "$board_len" != "$default_len" ]]; then
    build_suffix="-$board_len"
fi
engine="$ROOT/build-engine$game_suffix$build_suffix"
build="$engine/native/$backend"
args=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$deps" -DPKG_CONFIG_ARGN=--static
      -DCOMPILE_MAX_BOARD_LEN="$board_len" -DDEFAULT_GAME="$cmake_game"
      -DUSE_BACKEND="$backend" -DKATAGOMO_NATIVE=ON -DNO_GIT_REVISION=ON)
if [[ "$backend" == metal ]]; then
    args+=(-G Ninja -DCMAKE_Swift_COMPILER_TARGET="$(uname -m)-apple-macosx15.0"
           -DCMAKE_Swift_NUM_THREADS=1
           -DCMAKE_MAKE_PROGRAM="$("${PYTHON:-python3}" -c 'import ninja; print(ninja.BIN_DIR + "/ninja")')")
elif [[ "$backend" == onnx || "$backend" == tensorrt ]]; then
    args+=(-DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON -Dprotobuf_MODULE_COMPATIBLE=ON)
fi
cmake -S "$ROOT/cpp" -B "$build" "${args[@]}" "$@"
cmake --build "$build" --target katahex -j "${BUILD_JOBS:-4}"

runtime="$engine/native/current"
mkdir -p "$runtime"
for file in "$build/libkatagoinference_$backend.$suffix" "$build/katago"; do
    staged="$(mktemp "$runtime/.install.XXXXXX")"
    cp -p "$file" "$staged"
    mv -f "$staged" "$runtime/${file##*/}"
done
if [[ ! -L "$engine/katago" ]]; then ln -s native/current/katago "$engine/katago"; fi
