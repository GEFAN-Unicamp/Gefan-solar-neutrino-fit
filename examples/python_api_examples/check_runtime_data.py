from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import validate_runtime_data


def main() -> None:
    # Python API examples are useful when you want notebook-friendly access,
    # custom scripts, or integration with other analysis code instead of using
    # the command-line interface.
    #
    # This example checks that the bundled input tables are available under
    # data/. Set SOLAR_NEUTRINO_DATA_ROOT before running if you keep the same
    # table layout in another location.
    status = validate_runtime_data()

    found = sum(1 for file in status.files if file.exists)
    total = len(status.files)

    print("Runtime data check")
    print("------------------")
    print("This verifies that the bundled input tables needed by the examples")
    print("and public smoke tests are available.\n")
    print("Data root:")
    print(f"  {status.data_root}\n")
    print("Required files found:")
    print(f"  {found} / {total}\n")
    print("Status:")
    print(f"  {'OK' if status.ok else 'Missing required files'}")
    if status.missing_required:
        print("\nMissing files:")
        for file in status.missing_required:
            print(f"  - {file.relative_path}")


if __name__ == "__main__":
    main()
