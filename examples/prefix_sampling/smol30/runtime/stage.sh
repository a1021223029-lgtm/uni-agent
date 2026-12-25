#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../config.sh"
mkdir -p "$B"
[[ ! -e "$D" ]] || { echo "Existing $D: use a new RUN_TAG or reuse the staged copy." >&2; exit 1; }
rev=$(git -C "$repo" rev-parse HEAD)
vrev=$(git -C "$repo" rev-parse HEAD:verl)
if [[ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]; then
    echo "Tracked edits won't be included in git archive. Use a clean checkout." >&2
    exit 1
fi
git -C "$repo/verl" cat-file -e "$vrev^{commit}"
for f in "$MODEL_SRC/config.json" "$SIF" "$B/full.parquet" "$B/hard54.parquet" "$B/needed.txt"; do test -s "$f"; done
while IFS= read -r bucket; do
    test -d "$SMOL_ROOT/inputs/$bucket/input" || { echo "Missing inputs: $bucket" >&2; exit 1; }
done < "$B/needed.txt"
mkdir -m 700 "$D"
mkdir -p "$W"/{repo/verl,sock,tmp,tools,model} "$D/harness"
cd "$D"
cp "$MODEL_SRC"/*.json "$MODEL_SRC"/*.txt "$MODEL_SRC"/*.jinja "$W/model/"
find "$MODEL_SRC" -maxdepth 1 -name '*.safetensors' -print0 | xargs -0 -P 5 -I{} cp '{}' "$W/model/"
test "$(find "$W/model" -name '*.safetensors' | wc -l)" = 16
cp "$SIF" image.sif
apptainer exec --cleanenv image.sif test -x /opt/venv/bin/python
cp -r "$SMOL_ROOT/inputs" "$W/inputs"
git -C "$repo" archive "$rev" | tar xf - -C "$W/repo"
git -C "$repo/verl" archive "$vrev" | tar xf - -C "$W/repo/verl"
here=$W/repo/examples/prefix_sampling/smoldataenvs
# The runner owns the image digest. Pull exactly the image it will run.
image=$(sed -n 's/^IMG = "\(.*\)"$/\1/p' "$here/service.py")
[[ $image == *@sha256:* ]]
docker pull "$image" >"$B/docker.log"
cp "$here/smolclient.py" "$W/repo/uni_agent/"
cp "$here/bridge.py" "$W/tools/"
sed '/env_cfg\["timeout"\] = DEFAULT_ACTION_TIMEOUT/a\        env_cfg["cwd"] = "/workdir"' "$W/repo/examples/mini_swe_agent/run_agent.py" >"$W/tools/run_agent.py"
grep -Fq 'env_cfg["cwd"] = "/workdir"' "$W/tools/run_agent.py"
export UV_PYTHON_INSTALL_DIR=$D/python UV_PYTHON_BIN_DIR=$D/bin
uv python install 3.12.16
py=$(uv python find --managed-python 3.12.16)
cp -a "$(realpath "$(dirname "$py")/..")" harness/mini
ln -sfn python3.12 harness/mini/bin/python
uv pip install --python "$py" --target "$D/packages" --link-mode copy -r "$here/mini-requirements.txt"
cp -r packages/. harness/mini/lib/python3.12/site-packages/
uv venv --python "$py" "$W/svc"
uv pip install --python "$W/svc/bin/python" aiohttp==3.14.5

printf '%s %s %s\n' "$rev" "$vrev" "$(hostname -s)" > "$D/staged"
