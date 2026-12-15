#!/usr/bin/env bash
# Assemble the historical test-only reference in a new detached worktree.
# Run from a KZA checkout with full history. Never package this worktree.
set -euo pipefail
umask 077
base=8b70abb78d5d09f8404ca94404cee705f2e9d012
harness=bdd0b67b0622cf0f268e5a788caba73433b8efa0
runner=6f86ec1f32b06cfb94e89d77b7d535b3be3b239f
expected=561842f41438c1abfe43582f497d36553eb9dd52
[[ $# == 1 && $1 == /* && ! -e $1 && ! -L $1 ]] || {
    echo 'Expected an unused absolute worktree path.' >&2
    exit 2
}
git merge-base --is-ancestor "$base" "$harness"
git merge-base --is-ancestor "$harness" "$runner"
git worktree add --detach "$1" "$harness"
cd "$1"
[[ -z $(git branch --show-current) && -z $(git status --porcelain) ]]
paths=(
    crates/nexa-audiod/tests/voice_lab.rs crates/nexa-brain/tests/voice_lab.rs
    tests-v2/voice_lab/{README.md,experiment.py,measure.py,corpus.py,test_experiment.py,test_lab.py}
)
git restore --worktree --source="$runner" -- "${paths[@]}"
python3 - <<'PY'
from pathlib import Path

capture = Path("crates/nexa-audiod/tests/voice_lab.rs")
brain = Path("crates/nexa-brain/tests/voice_lab.rs")
# The old wire format has no early-speech flag. Never synthesize such
# evidence for a historical decision or change any production module.
for path, before, after in [
    (capture, '"leading_speech_cut":u.leading_speech_cut,', '"leading_speech_cut":false,'),
    (brain, "        leading_speech_cut: row.leading_speech_cut,\n", ""),
    (brain, "    let server = mock_home(suggestion).await;",
     '    assert!(!row.leading_speech_cut, "not available on 2.5.20");\n'
     "    let server = mock_home(suggestion).await;"),
]:
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError("unexpected harness")
    path.write_text(source.replace(before, after))
PY
git add -- "${paths[@]}"
git diff --cached --check
git diff --cached --exit-code "$base" -- 'crates/*/src' 'crates/*/proto' workers/nexa-ml/src
[[ $(git write-tree) == "$expected" ]]
git commit -m "Reproducir el ensayo aislado de Nexa 2.5.20 sin modificar su runtime"
[[ $(git rev-parse 'HEAD^{tree}') == "$expected" && -z $(git status --porcelain) ]]
printf 'Test worktree only. Use CARGO_TARGET_DIR=%q\n' "$PWD/target"
