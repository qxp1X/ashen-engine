#!/usr/bin/env bash
# Register the NVIDIA EGL driver with libglvnd so headless rendering uses the GPU.
# Google Colab and many GPU containers mount libEGL_nvidia.so.0 without the vendor
# file, and EGL then falls back to Mesa llvmpipe on the CPU. Run once, as root.
# Thanks to halthinks/ashen-engineX for finding this.
set -euo pipefail
VENDOR=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "No NVIDIA GPU found (nvidia-smi is missing). Nothing to do."; exit 0
fi
if [ -f "$VENDOR" ]; then
    echo "$VENDOR already exists. Nothing to do."; exit 0
fi
LIB="$(ldconfig -p 2>/dev/null | awk '/libEGL_nvidia\.so\.0/{print $NF; exit}' || true)"
for cand in /usr/lib64-nvidia/libEGL_nvidia.so.0 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 \
            /usr/local/nvidia/lib64/libEGL_nvidia.so.0 /usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0; do
    [ -n "$LIB" ] && break
    [ -f "$cand" ] && LIB="$cand"
done
if [ -z "$LIB" ]; then
    echo "Could not find libEGL_nvidia.so.0. Install the NVIDIA driver's EGL libraries first." >&2; exit 1
fi
mkdir -p "$(dirname "$VENDOR")"
printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "%s"\n  }\n}\n' "$LIB" > "$VENDOR"
echo "Registered $LIB in $VENDOR. Run ./run.sh doctor to check the GPU is used."
