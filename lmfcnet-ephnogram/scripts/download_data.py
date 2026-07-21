"""Download the real EPHNOGRAM WFDB records from PhysioNet's public S3 bucket.

Downloads ONLY the ``WFDB/`` folder (the ``.hea``/``.dat`` signal files this
project uses) and never touches the much larger ``MAT/`` folder of MATLAB
duplicates, since it is not part of the S3 prefix synced below.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --dest data/WFDB

Requires the ``awscli`` package (installed automatically if missing) and
outbound internet access. Works the same on Windows, macOS, and Linux —
everything here is plain Python plus ``{sys.executable} -m ...`` calls, so
it does not depend on any Unix-only shell tools or on ``aws`` being on PATH.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

S3_PREFIX = "s3://physionet-open/ephnogram/1.0.0/WFDB/"


def ensure_awscli_installed() -> None:
    """Install the awscli package into the current interpreter if it's missing."""
    try:
        import awscli  # noqa: F401
    except ImportError:
        print("Installing awscli...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "awscli"],
            check=True,
        )


def download_wfdb(dest: str) -> int:
    """Sync the WFDB/ folder from PhysioNet's S3 bucket into ``dest``.

    Args:
        dest: Local destination directory for the .hea/.dat files.

    Returns:
        The number of .hea header files present in ``dest`` after the sync.
    """
    ensure_awscli_installed()

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable, "-m", "awscli", "s3", "sync",
            "--no-sign-request", S3_PREFIX, str(dest_path),
        ],
        check=True,
    )

    n_headers = len(list(dest_path.glob("*.hea")))
    print(f"Records downloaded into {dest_path}/: {n_headers} header (.hea) files")
    return n_headers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", default="data/WFDB",
        help="Destination directory for the WFDB .hea/.dat files (default: data/WFDB)",
    )
    args = parser.parse_args()
    download_wfdb(args.dest)


if __name__ == "__main__":
    main()
