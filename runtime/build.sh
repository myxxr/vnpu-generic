#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f /usr/include/vip_lite.h ]] || { echo "missing /usr/include/vip_lite.h"; exit 1; }
gcc -O3 -shared -fPIC -Wall -o "$here/libvnpu.so" "$here/vnpu_runtime.c" -lVIPhal -lNBGlinker
echo "built $here/libvnpu.so"
