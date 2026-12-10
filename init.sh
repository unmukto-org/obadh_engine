#!/usr/bin/env bash
# Prepares a development checkout: fetches the model files models.lock pins into models/ and
# checks each against its SHA-256. A file with no published source is reported; place it in
# models/ by hand (models.lock explains). The features that need a missing file are off.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
./tools/fetch-models.sh
