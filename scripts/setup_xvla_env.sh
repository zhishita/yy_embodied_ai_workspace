#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash path/to/code/scripts/setup_xvla_env.sh --workspace /absolute/workspace/path MODE
  --dry-run                    Show planned paths and disk availability without writing or downloading
  --install [--conda-exe PATH] Create or verify the Linux strategy environment
  --check [--gpu ORDINAL]      Verify an existing installation without installing anything

--conda-exe must be an absolute path if supplied. The default is CONDA_EXE or
the conda executable on PATH. --gpu selects a CUDA-visible ordinal and runs
a small tensor check only when explicitly supplied.
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

workspace_arg=
conda_exe=
mode=
gpu_args=()
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --workspace|--conda-exe|--gpu)
            (( $# >= 2 )) && [[ $2 != --* ]] || die "$1 requires a value"
            case "$1" in
                --workspace) workspace_arg=$2 ;;
                --conda-exe) conda_exe=$2 ;;
                --gpu)
                    [[ $2 =~ ^[0-9]+$ ]] || die "--gpu requires a non-negative CUDA ordinal"
                    gpu_args=(--gpu "$2")
                    ;;
            esac
            shift
            ;;
        --dry-run|--install|--check)
            [[ -z $mode ]] || die "choose exactly one mode"
            mode=$1
            ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

[[ -n $mode ]] || die "choose --dry-run, --install, or --check"
[[ ${#gpu_args[@]} -eq 0 || $mode == --check ]] || die "--gpu is only allowed with --check"
[[ -z $conda_exe || $mode == --install || $mode == --dry-run ]] || die "--conda-exe is for installation"
[[ $workspace_arg == /* ]] || die "--workspace must be an absolute path"
workspace=$(realpath -e -- "$workspace_arg")
[[ -d $workspace && $workspace != / && $workspace == "$(realpath -ms -- "$workspace_arg")" ]] ||
    die "use the real project directory without symbolic links"
script_path=$(realpath -e -- "${BASH_SOURCE[0]}")
code_root=$(dirname -- "$(dirname -- "$script_path")")
[[ $script_path == "$code_root/scripts/setup_xvla_env.sh" ]] ||
    die "keep the installer in the code repository's scripts directory"

prefix="$workspace/envs/xvla"
model_dir="$workspace/models"
source_dir="$workspace/repos/XPolicyLab"
cache_root="$workspace/cache/xvla"
temp_root="$workspace/tmp/xvla"
log_root="$workspace/logs/xvla"
conda_cache="$cache_root/conda/pkgs"
pip_cache="$cache_root/pip"
process_home="$cache_root/process-home"
gpu_cache="$cache_root/cuda"
hf_home="$cache_root/huggingface"
torch_home="$cache_root/torch"
bytecode_cache="$cache_root/pycache"
xdg_home="$cache_root/xdg"
managed="$cache_root/managed"
checker="$code_root/scripts/check_xvla_env.py"
torch_requirements="$code_root/configs/xvla/requirements-cu128.txt"
requirements="$code_root/configs/xvla/requirements.txt"
xpl_commit=e17e8b0934d193374a1aa16d90c9f0c64ca46d2e
xpl_url=https://github.com/XPolicyLab/XPolicyLab.git

# Refuse to write through existing path aliases, including dangling symlinks.
require_project_path() {
    [[ $1 == "$workspace/"* && $(realpath -m -- "$1") == "$1" && ! -L $1 ]] ||
        die "path is outside the project or resolves through a symbolic link: $1"
}
for path in "$prefix" "$model_dir" "$source_dir" "$conda_cache" "$pip_cache" "$process_home" \
    "$hf_home/hub" "$hf_home/xet" "$hf_home/assets" "$torch_home" "$bytecode_cache" \
    "$gpu_cache" "$xdg_home/cache" "$xdg_home/config" "$xdg_home/data" "$xdg_home/state" \
    "$temp_root" "$log_root" "$managed"; do
    require_project_path "$path"
done
for path in "$prefix" "$model_dir" "$source_dir" "$cache_root" "$temp_root" "$log_root"; do
    [[ $code_root != "$path" && $code_root != "$path/"* ]] || die "code root overlaps a runtime directory: $path"
done
for path in "$checker" "$torch_requirements" "$requirements"; do
    [[ -f $path && $(realpath -e -- "$path") == "$path" ]] || die "required code file missing or linked: $path"
done

[[ -z $conda_exe || ($conda_exe == /* && -f $conda_exe && -x $conda_exe) ]] ||
    die "--conda-exe must point to an executable at an absolute path"

printf 'Code root: %s\nRequirements: %s\ncu128 requirements: %s\n' \
    "$code_root" "$requirements" "$torch_requirements"
printf 'Workspace: %s\nConda prefix: %s\nConda packages: %s\npip cache: %s\n' \
    "$workspace" "$prefix" "$conda_cache" "$pip_cache"
printf 'Model directory: %s (managed separately)\n' "$model_dir"
printf 'Runtime cache root: %s\nTemporary root: %s\nInstallation logs: %s\n' \
    "$cache_root" "$temp_root" "$log_root"
printf 'HF cache (Hub, Xet, assets): %s\nTorch cache: %s\nPython bytecode: %s\n' \
    "$hf_home" "$torch_home" "$bytecode_cache"
printf 'XPolicyLab source: %s @ %s\n' "$source_dir" "$xpl_commit"
df -h -- "$workspace"
if [[ $mode == --dry-run ]]; then
    printf 'Plan only. No environment, checkout, cache, or log was created.\n'
    exit 0
fi

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "Linux x86_64 is required"
if [[ $mode == --install && -z $conda_exe ]]; then
    conda_exe=${CONDA_EXE:-$(type -P conda || true)}
fi
if [[ $mode == --install ]]; then
    [[ $conda_exe == /* && -f $conda_exe && -x $conda_exe ]] ||
        die "provide an existing Conda executable with --conda-exe"
    conda_exe=$(realpath -e -- "$conda_exe")
fi
command -v flock >/dev/null || die "flock is required to serialize access to the environment"
command -v git >/dev/null || die "git is required for the pinned policy source"

umask 077
mkdir -p -- "$cache_root"
exec 9<"$cache_root"
flock -n 9 || die "another X-VLA setup or check is using this workspace"
if [[ ! -f $managed ]]; then
    [[ $mode == --install ]] || die "run --install before --check"
    [[ ! -e $prefix && ! -e $source_dir ]] ||
        die "the target environment or checkout already exists without installer ownership"
    printf '%s\n' "ENV-01A" > "$managed"
fi

# A rerun may encounter links already placed by packages, Git, or other tools.
# Keep links within each managed tree, including Conda's Python aliases.
check_links() {
    find "$1" -type l -exec bash -c '
        set -e
        root=$1
        shift
        for link do
            case "$(realpath -m -- "$link")" in
                "$root"/*) ;;
                *) printf "Link escapes managed directory: %s\n" "$link" >&2; exit 1 ;;
            esac
        done
    ' check-links "$1" {} +
}
for path in "$cache_root" "$prefix" "$source_dir" "$temp_root" "$log_root"; do
    [[ ! -d $path ]] || check_links "$path"
done

mkdir -p -- "$workspace/envs" "$workspace/repos" "$conda_cache" "$pip_cache" "$process_home" \
    "$hf_home/"{hub,xet,assets} "$torch_home" "$bytecode_cache" "$gpu_cache" \
    "$xdg_home/"{cache,config,data,state} "$temp_root" "$log_root"
work_tmp=$(mktemp -d "$temp_root/run.XXXXXXXX")
if [[ $mode == --install ]]; then
    log_file=$(mktemp "$log_root/install.XXXXXXXX.log")
    printf 'Logging to %s\n' "$log_file"
    exec > >(tee -a -- "$log_file") 2>&1
    printf 'Target prefix: %s\nPolicy source: %s @ %s\nRuntime caches: %s\nRun temp: %s\n' \
        "$prefix" "$source_dir" "$xpl_commit" "$cache_root" "$work_tmp"
fi
trap 'printf "Failed at line %s (exit %s).\n" "$LINENO" "$?" >&2' ERR
trap 'rmdir -- "$work_tmp" 2>/dev/null || true' EXIT
cd -- "$work_tmp"

# Clear inherited package overrides while preserving site proxy and TLS environment variables.
unset ${!CONDA_@} ${!PIP_@} ${!PYTHON@} ${!GIT_@} ${!HF_@} ${!XET_@} ${!TORCH_@}
unset BASH_ENV ENV CDPATH PYTHONHOME PYTHONPATH VIRTUAL_ENV _CE_CONDA _CE_M
export CONDARC=/dev/null CONDA_NO_PLUGINS=true CONDA_REGISTER_ENVS=false
export CONDA_AUTO_UPDATE_CONDA=false CONDA_REPORT_ERRORS=false CONDA_ADD_ANACONDA_TOKEN=false
export CONDA_SSL_VERIFY=true CONDA_SOLVER=classic CONDA_SUBDIR=linux-64
export CONDA_PKGS_DIRS="$conda_cache" CONDA_ENVS_PATH="$workspace/envs"
export PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$pip_cache" PIP_NO_INPUT=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_KEYRING_PROVIDER=disabled
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
export HF_HOME="$hf_home" HF_HUB_CACHE="$hf_home/hub" HF_XET_CACHE="$hf_home/xet"
export HF_ASSETS_CACHE="$hf_home/assets" HUGGINGFACE_HUB_CACHE="$hf_home/hub"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE="$hf_home/hub"
export TORCH_HOME="$torch_home" CUDA_CACHE_PATH="$gpu_cache" PYTHONPYCACHEPREFIX="$bytecode_cache"
export PYTHONNOUSERSITE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
export XDG_CACHE_HOME="$xdg_home/cache" XDG_CONFIG_HOME="$xdg_home/config"
export XDG_DATA_HOME="$xdg_home/data" XDG_STATE_HOME="$xdg_home/state"
export TMPDIR="$work_tmp" TMP="$work_tmp" TEMP="$work_tmp"

# Give only the subprocesses a project-local home for library fallbacks.
run() { env HOME="$process_home" "$@"; }
xpl_git() {
    run git -c core.hooksPath=/dev/null -c core.fsmonitor=false -C "$source_dir" \
        --git-dir="$source_dir/.git" --work-tree="$source_dir" "$@"
}
python="$prefix/bin/python"
pip() { run "$python" -I -B -m pip "$@"; }
check() { run "$python" -I -B "$checker" --prefix "$prefix" --source "$source_dir" "$@"; }

check_prefix() {
    [[ -f $prefix/conda-meta/history && -x $python ]] ||
        die "Conda prefix is missing or incomplete; inspect the installation log"
    check_links "$prefix"
    run "$python" -I -B -c '
from pathlib import Path
import sys
import sysconfig

prefix = Path(sys.argv[1])
if Path(sys.prefix).resolve() != prefix or sys.version_info[:2] != (3, 10):
    sys.exit("Unexpected Python prefix or version")
for key in ("purelib", "platlib", "scripts", "data", "include", "platinclude"):
    target = Path(sysconfig.get_path(key)).resolve()
    if not target.is_relative_to(prefix):
        sys.exit(f"Python installation path {key} escapes the prefix: {target}")
    print(f"Effective Python installation path {key}: {target}")
' "$prefix"
}

check_checkout() {
    [[ -d $source_dir/.git && $(xpl_git rev-parse HEAD) == "$xpl_commit" ]] ||
        die "XPolicyLab checkout is missing or at a different commit"
    xpl_git diff --quiet HEAD -- || die "XPolicyLab checkout has modified tracked files"
    [[ -f $source_dir/policy/X_VLA/model.py ]] || die "XPolicyLab strategy source is missing"
}

[[ ! -e $source_dir/.git/commondir && ! -e $source_dir/.git/objects/info/alternates ]] ||
    die "XPolicyLab checkout must use its own Git metadata and object storage"
if [[ $mode == --install ]]; then
    base=$(run "$conda_exe" info --base)
    [[ -x $base/bin/python && $prefix != "$(realpath -e -- "$base")" ]] ||
        die "could not validate the Conda base interpreter and target prefix"
    run "$conda_exe" config --show pkgs_dirs envs_dirs register_envs --json |
        run "$base/bin/python" -I -B -c '
import json
import os
import sys

settings = json.load(sys.stdin)
for setting, target in zip(("pkgs_dirs", "envs_dirs"), sys.argv[1:]):
    if [os.path.realpath(p) for p in settings[setting]] != [target]:
        sys.exit(f"Unexpected effective Conda {setting}")
    print(f"Effective Conda {setting}: {target}")
if settings["register_envs"] is not False:
    sys.exit("Conda environment registration must be disabled")
' "$conda_cache" "$workspace/envs"

    if [[ ! -e $prefix ]]; then
        run "$conda_exe" create --yes --prefix "$prefix" --copy --no-default-packages --no-pin \
            --override-channels --channel https://conda.anaconda.org/conda-forge \
            --solver classic python=3.10 pip
    fi
    check_prefix
    if [[ ! -d $source_dir/.git ]]; then
        mkdir -p -- "$source_dir"
        [[ -z $(ls -A -- "$source_dir") ]] || die "XPolicyLab source directory is not empty"
        xpl_git init --quiet --template=
    fi
    if ! xpl_git rev-parse --verify HEAD >/dev/null 2>&1; then
        # Fetch a detached commit with no submodules or Git LFS assets.
        xpl_git config remote.origin.url "$xpl_url"
        xpl_git config remote.origin.promisor true
        xpl_git config remote.origin.partialclonefilter blob:none
        xpl_git fetch --depth=1 --filter=blob:none --no-tags --no-recurse-submodules origin "$xpl_commit"
        xpl_git sparse-checkout set --cone client_server utils policy/X_VLA
        xpl_git checkout --detach "$xpl_commit"
    fi
else
    check_prefix
fi

[[ -d $source_dir ]] || die "XPolicyLab checkout is missing"
check_links "$source_dir"
check_checkout
actual_pip_cache=$(pip cache dir)
[[ $(realpath -m -- "$actual_pip_cache") == "$pip_cache" ]] || die "unexpected effective pip cache"
printf 'Effective pip cache: %s\n' "$actual_pip_cache"
if [[ $mode == --install ]]; then
    if check && pip check; then
        printf 'Existing environment satisfies the pinned requirements.\n'
    else
        pip install --no-user --only-binary=:all: --no-compile --index-url https://download.pytorch.org/whl/cu128 \
            --requirement "$torch_requirements"
        pip install --no-user --only-binary=:all: --no-compile --index-url https://pypi.org/simple \
            --requirement "$requirements"
        pip install --no-user --no-deps --no-build-isolation --no-compile --editable "$source_dir"
        for path in "$prefix" "$source_dir" "$cache_root"; do check_links "$path"; done
        pip check
        check
    fi
    pip list --format=freeze
else
    pip check
    check "${gpu_args[@]}"
fi

printf 'Environment check completed for %s\n' "$prefix"
