#!/usr/bin/env bash
# Runs the demo question with both strategies so their outputs can be compared.
set -euo pipefail
cd "$(dirname "$0")/.."
researchmind run --strategy single_agent
researchmind run --strategy hierarchical
echo "Reports are in outputs/reports/<run_id>/report.md"
