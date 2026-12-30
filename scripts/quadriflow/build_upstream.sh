#!/usr/bin/env bash
# Build the UPSTREAM QuadriFlow executable OUT OF TREE for the optional router module `quad.quadriflow`
# (crates/fymesher-quadriflow). Nothing of it is copied into this repository (owner decision FYM-OQ-13): the source,
# Eigen and Boost headers are downloaded into <work dir>, built there, and the module runs the resulting binary.
#
#   scripts/quadriflow/build_upstream.sh <work dir>
#   export FYMESHER_QUADRIFLOW=<work dir>/build/quadriflow
#
# Needs git, curl, tar, cmake and a C++14 compiler. Licences of what this downloads (you build it, you hold it):
# QuadriFlow BSD-3-Clause with an "enhancements" clause (upstream LICENSE.txt), Eigen MPL-2.0, Boost BSL-1.0 (headers
# only; upstream's max-flow uses Boost.Graph), LEMON Boost-style (built as an upstream subproject).
set -euo pipefail
WORK_ARG=${1:?usage: build_upstream.sh <work dir>}
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
COMMIT=810b7a0967c35b0dc85b4464e3835e26a756c967   # hjwdzh/QuadriFlow 810b7a0 (docs/research/QUADRIFLOW_PATH_v01.md)
QF_LICENSE_SHA=14737a4779999eda6fcedaaa1f0d8180369dc9cbe2bdf300171a6fa8b6c44ee8
EIGEN_SHA=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72   # eigen-3.4.0.tar.gz
BOOST_SHA=1bed88e40401b2cb7a1f76d4bab499e352fa4d0c5f31c0dbae64e24d34d7513b   # boost_1_86_0.tar.bz2
mkdir -p "$WORK_ARG"
WORK=$(cd "$WORK_ARG" && pwd -P)
case "$WORK/" in
  "$REPO_ROOT/"*)
    echo "build_upstream.sh: refusing to build inside the repository tree ('$WORK'); choose an out-of-tree directory" >&2
    exit 2
    ;;
esac
cd "$WORK"
[ -d QuadriFlow/.git ] || git clone -q https://github.com/hjwdzh/QuadriFlow.git QuadriFlow
git -C QuadriFlow checkout -q "$COMMIT"
HEAD_SHA=$(git -C QuadriFlow rev-parse HEAD)
if [ "$HEAD_SHA" != "$COMMIT" ]; then
  echo "build_upstream.sh: QuadriFlow HEAD '$HEAD_SHA' does not match pinned '$COMMIT'" >&2
  exit 2
fi
echo "$QF_LICENSE_SHA  QuadriFlow/LICENSE.txt" | sha256sum -c -
if [ ! -f eigen-3.4.0.tar.gz ]; then
  curl -fsSL -o eigen-3.4.0.tar.gz.part https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  mv eigen-3.4.0.tar.gz.part eigen-3.4.0.tar.gz
fi
echo "$EIGEN_SHA  eigen-3.4.0.tar.gz" | sha256sum -c -
[ -d eigen-3.4.0 ] || tar xzf eigen-3.4.0.tar.gz
if [ ! -f boost_1_86_0.tar.bz2 ]; then
  curl -fsSL -o boost_1_86_0.tar.bz2.part https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.bz2
  mv boost_1_86_0.tar.bz2.part boost_1_86_0.tar.bz2
fi
echo "$BOOST_SHA  boost_1_86_0.tar.bz2" | sha256sum -c -
[ -d boost_1_86_0/boost ] || tar xjf boost_1_86_0.tar.bz2 boost_1_86_0/boost
mkdir -p build
cmake -S QuadriFlow -B build -DCMAKE_BUILD_TYPE=Release -DEIGEN_INCLUDE_DIR="$WORK/eigen-3.4.0" \
  -DBoost_INCLUDE_DIR="$WORK/boost_1_86_0" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > build/cmake.log
cmake --build build --target quadriflow -j "${JOBS:-4}" > build/make.log
echo "built: $WORK/build/quadriflow (QuadriFlow $HEAD_SHA)"
echo "export FYMESHER_QUADRIFLOW=$WORK/build/quadriflow"
