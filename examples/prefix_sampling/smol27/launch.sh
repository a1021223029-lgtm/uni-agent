#!/usr/bin/env bash
# Run on the allocated MI355X compute node. Never cancel the allocation here.
set -euo pipefail
umask 077
job=${1:?pass the numeric Spur job ID}
[[ $job =~ ^[0-9]+$ ]] || exit 2
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rel=examples/prefix_sampling/smol27
D=/mnt/m2m_nobackup/chushi-ab$job
export R=/home/chushi/ps-run/ab$job W=$D/sm5
data=/shared_nfs/chushi/ps-run/data/smol27-v1
source_train=${TRAIN_SOURCE:-/home/chushi/ps-run/ab455729/train.parquet}
test -r "$HOME/.ray/auth_token"
test -r "$data/ready/eval.parquet"
test -r "$source_train"
test "$(git -C "$root/verl" rev-parse HEAD)" = 769b3e600203af5257caad7b7cdb4588b75e4e2e
# Refuse reuse of previous runs and their log files.
mkdir "$R"
mkdir "$D"
mkdir -p "$W"/{repo/verl,sock,tools,tmp} "$D/harness"
cd "$D"
git -C "$root" rev-parse HEAD > "$R/revision"
git -C "$root" -c core.autocrlf=false archive HEAD | tar -xf - -C "$W/repo"
git -C "$root/verl" -c core.autocrlf=false archive HEAD | tar -xf - -C "$W/repo/verl"
here="$W/repo/$rel"
(cd "$W/repo/verl" && git -c core.autocrlf=false apply --unidiff-zero "$here/verl-compat.patch")
cp "$here/smolclient.py" "$W/repo/uni_agent/"
cp "$here/bridge.py" "$W/tools/"
sed '/env_cfg\["timeout"\] = DEFAULT_ACTION_TIMEOUT/a\        env_cfg["cwd"] = "/workdir"' \
    "$W/repo/examples/mini_swe_agent/run_agent.py" > "$W/tools/run_agent.py"
grep -Fq 'env_cfg["cwd"] = "/workdir"' "$W/tools/run_agent.py"
cp "$source_train" "$R/train.parquet"
echo "862c8959ecf3fcb59b8967b65008ba316f025eb7476163b62e8ccd2b1da893b4  $R/train.parquet" | sha256sum -c -
cp -r "$data/inputs" "$W/inputs"

# Copy a standalone interpreter, never install packages into a shared Python.
export UV_PYTHON_INSTALL_DIR="$D/python" UV_PYTHON_BIN_DIR="$D/bin"
uv python install 3.12.16
py=$(uv python find --managed-python 3.12.16)
prefix=$(realpath "$(dirname "$py")/..")
cp -a "$prefix" harness/mini
test ! -L harness/mini
ln -sfn python3.12 harness/mini/bin/python
uv pip install --python "$py" --target "$D/packages" --link-mode copy -r "$here/mini-requirements.txt"
cp -r packages/. harness/mini/lib/python3.12/site-packages/
chmod -R a+rX harness/mini "$W/tools" "$W/inputs"
uv venv --python "$py" "$W/svc"
uv pip install --python "$W/svc/bin/python" aiohttp==3.14.5
docker pull "$(sed -n 's/^IMG = "\(.*\)"$/\1/p' "$here/service.py")" > "$R/pull.log"
export APPTAINER_TMPDIR=$D APPTAINER_CACHEDIR=$D/cache
apptainer build --sandbox image docker://verlai/verl:rocm7.14_torch2.12_release_1112 > "$R/build.log" 2>&1

inside=(apptainer exec --cleanenv --bind "$W:$W" --bind "$W/tmp:/tmp"
    --bind /shared_nfs/chushi/ps-run:/shared_nfs/chushi/ps-run --bind "$R:$R"
    --env "SPUR_JOB_ID=$job" --env "W=$W" --env "R=$R"
    --env "PYTHONPATH=$W/repo:$W/repo/verl" --pwd "$W/repo" image)
"$W/svc/bin/python" -u "$here/service.py" > "$R/service.log" 2>&1 &
svc=$!
"${inside[@]}" bash "$here/run.sh" head > "$R/head.log" 2>&1 &
head_pid=$!
trap 'kill "$head_pid" "$svc" 2>/dev/null || true' EXIT
for attempt in {1..120}; do
    kill -0 "$head_pid" "$svc"
    if [[ -S $W/episode.sock ]] && grep -q 'Ray runtime started' "$R/head.log"; then break; fi
    sleep 2
done
test -S "$W/episode.sock"
grep -q 'Ray runtime started' "$R/head.log"
"${inside[@]}" bash "$here/run.sh" smoke > "$R/smoke.log" 2>&1
for mode in baseline prefix; do
    date -u >> "$R/times"
    "${inside[@]}" bash "$here/run.sh" "$mode" > "$R/$mode.run" 2>&1
    grep -q succeeded "$R/$mode.run"
    grep -q 'step:2 - ' "$R/$(cat "$R/$mode.jobid").log"
    date -u >> "$R/times"
done
python3 "$here/summarize.py" "$R"
echo DONE >> "$R/times"
