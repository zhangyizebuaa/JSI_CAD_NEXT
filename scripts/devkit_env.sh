# Source from project root:  source scripts/devkit_env.sh
DEVKIT_VERSION="${DEVKIT_VERSION:-25.3.0}"
DEVKIT_ROOT="${DEVKIT_ROOT:-/home/zyz/KunpengDevKit}"
DEVKIT_HOME="${DEVKIT_HOME:-${DEVKIT_ROOT}/DevKit-CLI-${DEVKIT_VERSION}-Linux-Kunpeng}"
if [ -d "$DEVKIT_HOME" ] && [ -x "$DEVKIT_HOME/devkit" ]; then
  export DEVKIT_HOME
  export PATH="$DEVKIT_HOME:$PATH"
  export DEVKIT_READY=1
else
  export DEVKIT_READY=0
fi
