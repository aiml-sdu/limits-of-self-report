#!/usr/bin/env bash
# Builds the library, then checks that it holds no `sorry` and that every theorem rests only on Lean's three standard
# axioms (propext, Classical.choice, Quot.sound). Run from anywhere; needs elan (lake) on the PATH.
set -euo pipefail
cd "$(dirname "$0")"

if grep -rnwE 'sorry|admit' SelfReport/; then echo "FAIL: sorry or admit in the sources"; exit 1; fi
lake build

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
{
  echo "import SelfReport"
  for f in SelfReport/*.lean; do
    awk '
      /^namespace / { n++; kind[n] = "ns"; name[n] = $2 }
      /^section/    { n++; kind[n] = "sec"; name[n] = $2 }
      /^end/        { if (n > 0) n-- }
      /^(theorem|alias) / { p = ""; for (i = 1; i <= n; i++) if (kind[i] == "ns") p = p name[i] "."
                      print "#print axioms " p $2 }
    ' "$f"
  done
} > "$tmp/Axioms.lean"

expected=$(grep -c '^#print axioms' "$tmp/Axioms.lean")
lake env lean "$tmp/Axioms.lean" > "$tmp/out.txt" 2>&1 || { cat "$tmp/out.txt"; echo "FAIL: axiom listing did not run"; exit 1; }
found=$(grep -cE "depends on axioms|does not depend on any axioms" "$tmp/out.txt" || true)
bad=$(grep "depends on axioms" "$tmp/out.txt" | sed 's/.*\[\(.*\)\]/\1/' | tr ',' '\n' | sed 's/ //g' \
      | grep -vxE 'propext|Classical.choice|Quot.sound' || true)

if [ "$found" -ne "$expected" ]; then cat "$tmp/out.txt"; echo "FAIL: $found of $expected theorems listed"; exit 1; fi
if [ -n "$bad" ]; then grep -n "$bad" "$tmp/out.txt"; echo "FAIL: nonstandard axioms: $bad"; exit 1; fi
echo "OK: $expected theorems in $(ls SelfReport/*.lean | wc -l | tr -d ' ') files, no sorry, only the standard axioms"
