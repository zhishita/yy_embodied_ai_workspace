#!/usr/bin/env bash
set -Eeuo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$root/scripts/xvla_install_steps.sh"
mkdir -p -- "$root/tmp"
scratch=$(mktemp -d "$root/tmp/xvla-install-tests.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
git_bin=${XVLA_TEST_GIT:-git}
"$git_bin" --version
die() { printf '%s\n' "$*" >&2; exit 1; }
reject() {
    local result=0
    (set -e; "$@") &
    wait "$!" || result=$?
    (( result != 0 )) || die "expected failure: $*"
}

xpl_url=$scratch/upstream
source_dir=$scratch/checkout
mkdir -- "$xpl_url"
xpl_git() {
    if [[ $1 == checkout && -e $scratch/fail-checkout ]]; then
        return 1
    fi
    "$git_bin" -C "$source_dir" --git-dir="$source_dir/.git" --work-tree="$source_dir" "$@"
}
"$git_bin" -C "$xpl_url" init -q --template=
"$git_bin" -C "$xpl_url" config uploadpack.allowFilter true
"$git_bin" -C "$xpl_url" config uploadpack.allowAnySHA1InWant true
for file in pyproject.toml XPolicyLab.py model_template.py client_server/ws/model_server.py \
    utils/process_data.py policy/X_VLA/model.py policy/X_VLA/xvla/models/modeling_xvla.py \
    policy/X_VLA/xvla/models/processing_xvla.py policy/excluded/file; do
    mkdir -p -- "$(dirname -- "$xpl_url/$file")"
    printf '%s\n' "$file" > "$xpl_url/$file"
done
"$git_bin" -C "$xpl_url" add .
"$git_bin" -C "$xpl_url" -c user.name=Fixture -c user.email=fixture@example.invalid commit -qm fixture
xpl_commit=$("$git_bin" -C "$xpl_url" rev-parse HEAD)

# Rerun a fresh partial checkout interrupted after the fetch and sparse setup.
touch "$scratch/fail-checkout"
reject prepare_xpl_checkout
rm -- "$scratch/fail-checkout"
prepare_xpl_checkout
check_checkout
[[ $(xpl_git config --get remote.origin.partialclonefilter) == blob:none ]]
[[ ! -e $source_dir/policy/excluded/file ]]

# Reproduce the incorrect patterns independent of the Git version running the test.
xpl_git sparse-checkout init --no-cone
printf '%s\n' --cone client_server utils policy/X_VLA | xpl_git sparse-checkout set --stdin
[[ ! -e $source_dir/pyproject.toml ]]
[[ $(xpl_git ls-files -t pyproject.toml) == 'S pyproject.toml' ]]
reject check_checkout
xpl_url=$scratch/missing-remote
prepare_xpl_checkout
check_checkout
[[ $(xpl_git ls-files -t pyproject.toml) == 'H pyproject.toml' ]]
[[ ! -e $source_dir/policy/excluded/file ]]
printf 'local edit\n' >> "$source_dir/model_template.py"
reject prepare_xpl_checkout
[[ $(tail -n1 "$source_dir/model_template.py") == 'local edit' ]]

marker=$scratch/migration.pending
wheelhouse=$scratch/wheels
requirements=$root/configs/xvla/requirements.txt
check() {
    [[ $1 == --list-conflicting-image-packages ]]
    cat "$scratch/legacy"
}
pip() {
    printf '%s\n' "$*" >> "$scratch/pip.log"
    case "$1" in
        download) [[ ! -e $scratch/fail-download ]] ;;
        uninstall)
            [[ -f $marker && $* == 'uninstall --yes mmengine opencv-python' ]]
            : > "$scratch/legacy"
            ;;
        install)
            [[ -f $marker && " $* " == *' --no-index '* && " $* " == *' --no-deps '* ]]
            [[ " $* " == *' --force-reinstall '* && " $* " == *' mmengine-lite opencv-python-headless '* ]]
            [[ ! -e $scratch/fail-install ]]
            ;;
        *) return 1 ;;
    esac
}
printf 'mmengine opencv-python\n' > "$scratch/legacy"
touch "$scratch/fail-download"
reject migrate_xvla_image_packages
[[ ! -e $marker && -s $scratch/legacy && $(wc -l < "$scratch/pip.log") -eq 1 ]]
rm -- "$scratch/fail-download"
touch "$scratch/fail-install"
reject migrate_xvla_image_packages
[[ -f $marker && ! -s $scratch/legacy ]]
rm -- "$scratch/fail-install"
migrate_xvla_image_packages
[[ ! -e $marker ]]
[[ $(grep -c '^uninstall ' "$scratch/pip.log") -eq 1 ]]
[[ $(grep -c '^install ' "$scratch/pip.log") -eq 2 ]]
before=$(wc -l < "$scratch/pip.log")
migrate_xvla_image_packages
[[ $(wc -l < "$scratch/pip.log") -eq $before ]]
printf '%s\n' 'Sparse checkout and image package migration regressions passed.'
