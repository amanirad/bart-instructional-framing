"""Check the immutable file inventory from the repository root."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = (ROOT / 'provenance/SHA256SUMS').read_text().splitlines()
    for row in rows:
        expected, relative = row.split('  ', 1)
        path = (ROOT / relative).resolve()
        assert ROOT in path.parents and path.is_file(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    print(f'{len(rows)} file checksums verified.')


if __name__ == '__main__':
    main()
