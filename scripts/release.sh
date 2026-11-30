#!/bin/sh
# Usage: scripts/release.sh   clean Release build of HEAD, writes .tmp/release/minf-macos-arm64.tar.gz
set -eu
[ -z "$(git status --porcelain)" ] || { echo "release: working tree is not clean"; exit 1; }
R=.tmp/release; B=$R/build; N=minf-macos-arm64
rm -rf $R
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release
cmake --build $B -j --target minf
mkdir -p $R/$N
cp $B/minf $B/minf.metallib LICENSE README.md $R/$N/
tar -C $R -czf $R/$N.tar.gz $N
shasum -a 256 $R/$N.tar.gz
