#!/bin/bash
# usage: GIT_TOKEN=<token> setup.sh; prepares a GPU box for the Cyclops harness.
# Follows medusa's sky_gpu.yaml: a token rewrite for the private belfortlabs
# repositories, CMake >= 3.30, the pinned Cyclops source in ~/cyclops-src and the
# matching key planner in ~/cyclops-planner-install.
set -e
# The synced workdir carries a worktree .git file that git cannot resolve here.
cd ~
# The Cyclops branch alex/heir-pin: main with "Encode linear transform diagonals
# on the device" and "Build the lane inputs of EvalPoly with Clang".
REV=6e1ef9f7641a57b50461b947d834ecfabfcee1c4
# Cyclops releases the planner for commits of main only. This is the commit of
# main under REV, whose two commits do not change the planner, and the revision
# bazel/cyclops/cyclops_planner.h matches.
PLANNER_REV=2b5eb18d2211fcc58cbc4305a1bd9519627775a4
[ -n "${GIT_TOKEN:-}" ] || { echo "GIT_TOKEN is required"; exit 1; }
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -fsSL https://astral.sh/uv/install.sh | sh
uv tool install -q cmake
dpkg -s libtommath-dev >/dev/null 2>&1 || { apt-get update -qq; apt-get install -y -qq libtommath-dev clang lld; }
# The CUDA 13.2 image ships a self-referential symlink that breaks recursive globs.
rm -f /usr/local/cuda-13.2/cuda-13.2
git config --global --unset-all url."https://x-access-token:${GIT_TOKEN}@github.com/belfortlabs/".insteadOf 2>/dev/null || true
git config --global --add url."https://x-access-token:${GIT_TOKEN}@github.com/belfortlabs/".insteadOf "ssh://git@github.com/belfortlabs/"
git config --global --add url."https://x-access-token:${GIT_TOKEN}@github.com/belfortlabs/".insteadOf "git@github.com:belfortlabs/"
chmod 600 ~/.gitconfig
if [ "$(git -C ~/cyclops-src rev-parse HEAD 2>/dev/null)" != "$REV" ]; then
  rm -rf ~/cyclops-src && mkdir ~/cyclops-src && cd ~/cyclops-src && git init -q
  git remote add origin git@github.com:belfortlabs/cyclops.git
  git fetch -q --depth 1 origin "$REV" && git checkout -q FETCH_HEAD
fi
GH_TOKEN="$GIT_TOKEN" uv run --script ~/fetch_cyclops.py planner ~/cyclops-planner-install --rev $PLANNER_REV
echo "cyclops $(git -C ~/cyclops-src rev-parse --short HEAD)"; ls ~/cyclops-planner-install ~/cyclops-planner-install/lib 2>/dev/null | head
cmake --version | head -1; clang --version | head -1; ls /usr/local | grep cuda
