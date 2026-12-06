"""Check the effective Conda paths before creating the strategy environment."""

import json
import os
from pathlib import Path
import sys


def main():
    cache, project_envs, conda_base, process_home = sys.argv[1:]
    settings = json.load(sys.stdin)
    if [os.path.realpath(path) for path in settings["pkgs_dirs"]] != [cache]:
        sys.exit("Unexpected effective Conda pkgs_dirs")
    print(f"Effective Conda pkgs_dirs: {cache}")

    # Conda 26.1.1 appends these Linux search paths after the configured paths.
    # The installer selects its actual destination separately with --prefix.
    envs_dirs = [Path(path) for path in settings["envs_dirs"]]
    defaults = {Path(conda_base) / "envs", Path(process_home) / ".conda" / "envs"}
    if envs_dirs[:1] != [Path(project_envs)] or set(envs_dirs[1:]) - defaults:
        sys.exit("Unexpected effective Conda envs_dirs: expected the project directory first, followed only by Conda defaults")
    print("Effective Conda envs_dirs (search order): " + ", ".join(map(str, envs_dirs)))

    if settings["register_envs"] is not False:
        sys.exit("Conda environment registration must be disabled")


if __name__ == "__main__":
    main()
