#!/usr/bin/env bash
# One-time setup on a Linux GPU machine (Ubuntu 22.04/24.04, NVIDIA driver installed). Run from the unpacked bundle:
#     bash scripts/setup_server.sh
# Installs .NET 9 (user-local) and a Python env, builds SpireHost from the bundled source and your prepared game
# files, checks every hash the released weights need, writes run.json for this machine, converts the released
# Regent checkpoint into a resumable init.pt, and plays 8 smoke games. Safe to rerun.
# Options (environment): MIX="REGENT=0.2,REGENT+REGENT=0.5,REGENT+REGENT+REGENT=0.15,REGENT+REGENT+REGENT+REGENT=0.15"  HOSTS=0 (auto)  CKPT=REGENT-S58-v8515-ema.pt
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"
W="$B/work"
CKPT="${CKPT:-REGENT-S58-v8515-ema.pt}"
STS2_SHA=ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d
say() { printf '\n== %s\n' "$*"; }
# AutoDL's accelerator (/etc/network_turbo) helps with GitHub but slows other sites (dot.net, pip): use it only there
gh_curl() { ( [ -f /etc/network_turbo ] && source /etc/network_turbo >/dev/null 2>&1; curl "$@" ); }
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
mkdir -p "$W"

say "machine"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "cpus: $(nproc)   ram: $(free -g | awk '/Mem:/{print $2}') GB   disk free: $(df -h "$B" | awk 'NR==2{print $4}')"
python3 -c 'import sys; assert sys.version_info >= (3, 11), "need Python 3.11+ (tomllib)"; print("python", sys.version.split()[0])'

say ".NET 9 SDK"
export DOTNET_ROOT="$HOME/.dotnet" PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
CONDA="$(command -v conda || ls /root/miniconda3/bin/conda /opt/conda/bin/conda 2>/dev/null | head -1 || true)"
if ! dotnet --list-sdks 2>/dev/null | grep -q '^9\.' && [ -n "$CONDA" ]; then
  # Microsoft's download servers crawl from AutoDL (~8 KB/s); conda-forge's Tsinghua mirror took 5 minutes
  rm -rf "$HOME/.dotnet"
  timeout 1800 "$CONDA" create -y -q -p "$HOME/dotnet9" --override-channels \
    -c "${CONDA_FORGE:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}" dotnet-sdk=9.0.321 \
    && mv "$HOME/dotnet9/lib/dotnet" "$HOME/.dotnet" || echo "conda-forge .NET failed; trying dotnet-install"
fi
if ! dotnet --list-sdks 2>/dev/null | grep -q '^9\.'; then
  rm -rf "$HOME/.dotnet"
  curl -fsSL --retry 3 https://dot.net/v1/dotnet-install.sh -o "$W/dotnet-install.sh"
  bash "$W/dotnet-install.sh" --channel 9.0 --install-dir "$HOME/.dotnet"
fi
dotnet --list-sdks | grep '^9\.'
if ! ldconfig -p 2>/dev/null | grep -q libicuuc; then
  if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then apt-get update -qq && apt-get install -y -qq libicu-dev; fi
fi

say "source + weights + game files"
SRC_SHA=192d5c650e8156481db515c67fc5fa182e6c7a13       # the spirenet commit the kit was built and tested with
CKPT_SHA=9df4b0e869a022458eb61ce163fbf0227a0f36a7cff7135e5fb6c4188a4841f2
if [ ! -f "$W/spirenet/py/spire/train.py" ]; then
  mkdir -p "$W/spirenet"
  if [ -f "$B/spirenet-src.tar.gz" ]; then
    tar -xzf "$B/spirenet-src.tar.gz" -C "$W/spirenet"
  else                                                   # not uploaded: fetch the same commit from GitHub
    gh_curl -fL -C - --retry 20 --retry-all-errors --retry-delay 3 -o "$W/spirenet-src.tar.gz" "https://github.com/YuuLuo/spirenet/archive/$SRC_SHA.tar.gz"
    tar -xzf "$W/spirenet-src.tar.gz" -C "$W/spirenet" --strip-components=1
  fi
fi
if [ ! -f "$B/$CKPT" ]; then                             # not uploaded: the v2.1 release asset
  gh_curl -fL -C - --retry 20 --retry-all-errors --retry-delay 3 -o "$B/$CKPT.part" "https://github.com/YuuLuo/spirenet/releases/download/v2.1/$CKPT"
  mv "$B/$CKPT.part" "$B/$CKPT"
fi
[ "$CKPT" != REGENT-S58-v8515-ema.pt ] || echo "$CKPT_SHA  $B/$CKPT" | sha256sum -c -
mkdir -p "$W/spirenet/host"
tar -xzf "$B/host-game.tar.gz" -C "$W/spirenet/host"
echo "$STS2_SHA  $W/spirenet/host/game/sts2.dll" | sha256sum -c -

say "build SpireHost"
cd "$W/spirenet"
bash host/make-publicized.sh
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false -v q
rm -rf host/out/vocab-export
host/out/bin/SpireHost/release/SpireHost --export-vocab host/out/vocab-export --merge host/vocab/vocab.json \
  | tee "$W/export-vocab.log" | tail -5
cp host/out/vocab-export/catalog.json host/vocab/
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false -v q

say "python env"
cd "$W"
if [ ! -x "$W/venv/bin/python" ]; then
  if python3 -c 'import torch, sys; v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); sys.exit(0 if torch.cuda.is_available() and v >= (2, 7) else 1)' 2>/dev/null; then
    python3 -m venv --system-site-packages "$W/venv"     # image already has a CUDA torch >= 2.7
  else
    python3 -m venv "$W/venv"
    "$W/venv/bin/pip" install -q --upgrade pip
    "$W/venv/bin/pip" install -q torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
  fi
  "$W/venv/bin/python" -c 'import numpy; assert int(numpy.__version__.split(".")[0]) >= 2' 2>/dev/null     || "$W/venv/bin/pip" install -q "numpy>=2.0"
fi
PY="$W/venv/bin/python"
"$PY" -c 'import torch; assert torch.cuda.is_available(), "torch has no CUDA"; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))'
(cd "$W/spirenet" && "$PY" py/native/build.py >/dev/null 2>&1 && echo "native tokenizer: built") || echo "native tokenizer: skipped (NumPy path, same results)"

cat > "$W/env.sh" <<EOF
export DOTNET_ROOT="\$HOME/.dotnet" PATH="\$HOME/.dotnet:\$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
export SPIREHOST_GAME_DIR="$W/spirenet/host/game"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-8}"  # 32 compile workers per process ran WSL out of memory
source "$W/venv/bin/activate"
cd "$W/spirenet/py"
EOF

say "hashes the weights need"
cd "$W/spirenet/py"
"$PY" - "$B/$CKPT" <<'EOF'
import sys, torch
from spire.vocab import Vocab, Catalog
ex = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["extra"]
v = Vocab.load("../host/out/bin/SpireHost/release/vocab/vocab.json")
c = Catalog.load("../host/out/bin/SpireHost/release/vocab/catalog.json", v)
print(f"vocab 0x{v.hash & 0xFFFFFFFF:08X} (want 0x{ex['vocab_hash'] & 0xFFFFFFFF:08X})  "
      f"catalog 0x{c.hash & 0xFFFFFFFF:08X} (want 0x{ex['catalog_hash'] & 0xFFFFFFFF:08X})")
assert v.hash == ex["vocab_hash"] and c.hash == ex["catalog_hash"], "host build does not match the weights"
EOF

say "run config + resumable checkpoint"
"$PY" -B "$B/scripts/make_config.py" --ckpt "$B/$CKPT" --out "$W/run.json" \
  --mix "${MIX:-REGENT=0.2,REGENT+REGENT=0.5,REGENT+REGENT+REGENT=0.15,REGENT+REGENT+REGENT+REGENT=0.15}" --hosts "${HOSTS:-0}" \
  ${NO_COMPILE:+--no-compile}   # NO_COMPILE=1 where torch.compile fails (torch 2.8: Float vs BFloat16 in addmm)
[ -f "$W/init.pt" ] || "$PY" -B "$B/scripts/convert_ckpt.py" --config "$W/run.json" --ckpt "$B/$CKPT" --out "$W/init.pt"

say "smoke: 4 seeds x (solo, duo) with the converted checkpoint"
"$PY" -c "import json; p=json.load(open('$B/panel-regent-1v2-200.json')); p['seeds']=p['seeds'][:4]; json.dump(p, open('$W/panel-smoke.json','w'))"
SPIREHOST_GAME_DIR="$W/spirenet/host/game" "$PY" -B -m spire.habit_eval --checkpoint "$W/init.pt" \
  --host-config configs/hosts/linux.toml --panel "$W/panel-smoke.json" --habit baseline --commit-select on \
  --removal-rule configs/removal-ratings.json --rules-mode free --envs 8 --gamelog-games 0 --out "$W/smoke" \
  | tail -3
echo
echo "setup done. Start training with:  bash $B/scripts/train.sh"
