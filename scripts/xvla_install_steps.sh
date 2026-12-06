#!/usr/bin/env bash

check_xpl_revision() {
    [[ -d $source_dir/.git && $(xpl_git rev-parse --verify HEAD) == "$xpl_commit" ]] ||
        die "XPolicyLab checkout is missing or at a different commit"
    xpl_git diff --quiet HEAD -- || die "XPolicyLab checkout has modified tracked files"
}

prepare_xpl_checkout() {
    if [[ ! -d $source_dir/.git ]]; then
        mkdir -p -- "$source_dir"
        [[ -z $(ls -A -- "$source_dir") ]] || die "XPolicyLab source directory is not empty"
        xpl_git init --quiet --template=
    fi

    local needs_checkout=false
    if xpl_git rev-parse --verify HEAD >/dev/null 2>&1; then
        check_xpl_revision
    else
        # Fetch a detached commit with no submodules or Git LFS assets.
        xpl_git config remote.origin.url "$xpl_url"
        xpl_git config remote.origin.promisor true
        xpl_git config remote.origin.partialclonefilter blob:none
        xpl_git fetch --depth=1 --filter=blob:none --no-tags --no-recurse-submodules origin "$xpl_commit"
        needs_checkout=true
    fi

    # Git 2.34 selects cone mode in init. Reapply the paths to repair older runs.
    mkdir -p -- "$source_dir/.git/info"
    xpl_git sparse-checkout init --cone
    xpl_git sparse-checkout set client_server utils policy/X_VLA
    if [[ $needs_checkout == true ]]; then
        xpl_git checkout --detach "$xpl_commit"
    fi
}

check_checkout() {
    check_xpl_revision
    local file
    for file in pyproject.toml XPolicyLab.py model_template.py client_server/ws/model_server.py \
        utils/process_data.py policy/X_VLA/model.py policy/X_VLA/xvla/models/modeling_xvla.py \
        policy/X_VLA/xvla/models/processing_xvla.py; do
        [[ -f $source_dir/$file ]] || die "XPolicyLab source is missing: $file"
    done
}

migrate_xvla_image_packages() {
    local conflicts
    local -a legacy
    conflicts=$(check --list-conflicting-image-packages)
    [[ -n $conflicts || -f $marker ]] || return 0

    # Both old and retained wheels own shared import files. Stage replacements
    # before uninstalling and keep the marker through any failed reinstall.
    mkdir -p -- "$wheelhouse"
    pip download --only-binary=:all: --no-deps --index-url https://pypi.org/simple \
        --constraint "$requirements" --dest "$wheelhouse" mmengine-lite opencv-python-headless
    : > "$marker"
    if [[ -n $conflicts ]]; then
        read -r -a legacy <<< "$conflicts"
        pip uninstall --yes "${legacy[@]}"
    fi
    pip install --no-user --only-binary=:all: --no-deps --no-compile --force-reinstall \
        --no-index --find-links "$wheelhouse" --constraint "$requirements" mmengine-lite opencv-python-headless
    rm -- "$marker"
}
