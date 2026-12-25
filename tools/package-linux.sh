#!/bin/bash
# Package the committed Linux engine without the Bridge artwork or local renders.
# Modified 2026-12-25 by qxp1X, unofficial Linux work: LINUX-PORT.md goes in, which NOTICE names.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Provide a new .tar.gz path relative to the repo root or an absolute path}
if [[ $output != *.tar.gz || -e "$output" || -L "$output" ]]; then
    echo "Choose a new .tar.gz path." >&2
    exit 1
fi
git diff --exit-code HEAD -- docs/engine/linux/README.md
git archive --format=tar.gz --prefix=ashen-engine/ --add-file=docs/engine/linux/README.md \
    --output="$output" HEAD -- \
    LICENSE NOTICE run.sh linux.lock mac-arm64.lock linux mac gpu examples LINUX.md LINUX-PORT.md AGENTS.md ONBOARDING.md FEATURES.md \
    STUDIO.md SOUND.md ASTRA.md CHARACTERS.md QUALITY.md MAC.md llms.txt CONTRIBUTING.md \
    FILMS.md PICTURES.md MODELS.md SCULPTING.md MOVEMENT.md PERFORMANCE.md DYNAMICS.md OPTICS.md DIRECTING.md \
    "Ashen Core" "Ashen Bridge"/{LICENSE.txt,NOTICE,NOTICES.md,CC-BY-4.0.txt}
if command -v sha256sum >/dev/null; then sha256sum "$output"; else shasum -a 256 "$output"; fi
