#!/usr/bin/env bash
# Linux. K02_ARCHIVES can point to an existing directory of verified tarballs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
echo "Results and isolated sources in $work"
cd "$work"
task=()
if [[ -n ${CPU:-} ]]; then task=(taskset -c "$CPU"); fi
g++ -std=c++20 -Wall -Wextra -O3 -march=native "$here/lab.cpp" -o lab
"${task[@]}" ./lab >cost.csv 2>memory.txt
"${task[@]}" python3 "$here/oracle.py"
fetch() {
  local repo=$1 sha=$2 file="${K02_ARCHIVES:-$work}/$1.tgz"
  if [[ ! -f $file ]]; then
    curl -fsSL --retry 2 "https://codeload.github.com/AdaWorldAPI/$repo/tar.gz/$sha" -o "$file"
  fi
  local actual
  actual=$(set +o pipefail; gzip -dc "$file" 2>/dev/null | git get-tar-commit-id)
  [[ $actual == "$sha" ]] || { echo "Wrong $repo revision" >&2; exit 1; }
  mkdir "$repo"
  tar xzf "$file" --strip-components=1 -C "$repo"
}
fetch lance-graph 47b58c6d287e47c2aeb00b6deb02368f8ac104c1
fetch ndarray 0a24b1f49bc4df83799cfc7c98689fa45c0ad743
fetch OGAR 96984718804b1a716aabe995e4800506ef3d2fae
mkdir -p run/src
cd run
cp "$here/runner.toml" Cargo.toml
cp "$here/runner.lock" Cargo.lock
cp "$here/../../../quack-mult-lab/examples/kronecker02.rs" src/main.rs
cp -r ../lance-graph/crates/quack-mult-lab/tests .
sed -i 's|git = "https://github.com/AdaWorldAPI/ndarray", branch = "master"|path = "../../../ndarray"|g;s|^\(ogar-.*\) = { git = "https://github.com/AdaWorldAPI/OGAR", branch = "main" }|\1 = { path = "../../../OGAR/crates/\1" }|' ../lance-graph/crates/{quack-mult-lab,lance-graph-{mask-risc,r2il,xlog}}/Cargo.toml
sed -i 's|git = "https://github.com/AdaWorldAPI/lance-graph", branch = "main"|path = "../../../lance-graph/crates/lance-graph-contract"|' ../OGAR/crates/ogar-{loco,r2il}/Cargo.toml
export RUSTFLAGS='-C target-cpu=native' CARGO_PROFILE_DEV_DEBUG=0
cargo test --tests --locked
"${task[@]}" cargo run --locked >../native.csv
