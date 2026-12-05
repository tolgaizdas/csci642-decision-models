#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for step in 01_base 02_train 03_report; do bash "$D/$step.sh"; done
