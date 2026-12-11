"""Verify archive hashes, preserved sources and Python syntax using stdlib."""

import ast
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8'))
    failures = []
    python_files = 0
    for record in manifest['files']:
        path = root / record['path']
        if not path.is_file():
            failures.append(f"Missing {record['path']}")
            continue
        data = path.read_bytes()
        if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
            failures.append(f"Hash mismatch {record['path']}")
        if path.suffix == '.py':
            ast.parse(data.decode('utf-8-sig'), filename=record['path'])
            python_files += 1
    sources = json.loads((root / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for record in sources['files']:
        path = root / record['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            failures.append(f"Preserved source mismatch {record['path']}")
    print(json.dumps({'status': 'passed' if not failures else 'failed',
                      'files_checked': len(manifest['files']),
                      'preserved_sources_checked': len(sources['files']),
                      'python_syntax_checked': python_files,
                      'failures': failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
