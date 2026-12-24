#!/usr/bin/env bash
#
# Build the Release profile and run the NN test suites.
#
# GPU-dependent suites (ANN, CNN and NN-Server endpoints) need an OpenCL
# platform/device; they are skipped with a message when none is available.
# The NN-CLI quick suite and the NN-Server logger suite always run.
#

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

opencl_available() {
  python3 - <<'PY'
import ctypes
import ctypes.util
import sys

if sys.platform == "darwin":
  candidates = ["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
else:
  lib_name = ctypes.util.find_library("OpenCL")
  candidates = [lib_name] if lib_name else []

for candidate in candidates:
  try:
    lib = ctypes.CDLL(candidate)
  except OSError:
    continue

  lib.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
  lib.clGetPlatformIDs.restype = ctypes.c_int
  num_platforms = ctypes.c_uint(0)
  if lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms)) != 0 or num_platforms.value == 0:
    continue

  platforms = (ctypes.c_void_p * num_platforms.value)()
  if lib.clGetPlatformIDs(num_platforms.value, platforms, None) != 0:
    continue

  lib.clGetDeviceIDs.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint),
  ]
  lib.clGetDeviceIDs.restype = ctypes.c_int
  for platform in platforms:
    num_devices = ctypes.c_uint(0)
    if lib.clGetDeviceIDs(platform, 0xFFFFFFFF, 0, None, ctypes.byref(num_devices)) == 0 and num_devices.value > 0:
      sys.exit(0)

sys.exit(1)
PY
}

run_suite() {
  local label="$1"
  shift
  echo
  echo "=== $label ==="
  "$@"
}

echo "==> Building Release profile"
./build.sh --release

run_suite "NN-CLI quick tests" ./build/NN-CLI/test_nncli
run_suite "NN-Server logger tests" ./build/NN-Server/test_logger

if opencl_available; then
  run_suite "ANN tests" ./build/ANN/test_ann
  run_suite "CNN tests" ./build/CNN/test_cnn
  run_suite "NN-Server endpoint tests" ./build/NN-Server/test_endpoints
else
  echo
  echo "==> Skipping ANN/CNN/NN-Server endpoint suites: no OpenCL platform/device available"
fi

echo
echo "==> Push gate passed"
