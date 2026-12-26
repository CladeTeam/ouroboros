"""Download and verify official Ouroboros artifacts into a local weights directory."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ouroboros.models import MODELS, PROTEIN_TOKENIZER, RELEASE_MODELS, RETIRED_LARGE_REVISION, TEXT_TOKENIZER

REPOS = {name: f"CladeTeam/{name}" for name in MODELS}
ADAPTER = "Ouroboros-1.2B-PETase"
REPOS[ADAPTER] = f"CladeTeam/{ADAPTER}"
BASE_FILES = {"model.safetensors", "ouroboros_config.json"}
ADAPTER_FILES = {"ouroboros_adapter.json"} | {
    f"{scope}/{name}" for scope in ("p_t5_model", "t_t5_model")
    for name in ("adapter_config.json", "adapter_model.safetensors")
}
TOKENIZER_FILES = {"config.json", "spiece.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}


def hub_request(function, *args, **kwargs):
    for attempt in range(4):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            response = getattr(error, "response", None)
            if getattr(response, "status_code", None) not in (429, 502, 503, 504) or attempt == 3:
                raise
            retry = response.headers.get("Retry-After", "")
            match = re.search(r"Retry after (\d+) seconds", str(error))
            delay = int(retry) if retry.isdigit() else int(match.group(1)) if match else 5 * 2 ** attempt
            print(f"HF requested a retry; waiting {max(1, delay)}s (attempt {attempt + 1}/4).", flush=True)
            time.sleep(max(1, delay))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_local(directory):
    manifest = json.loads((directory / "download_manifest.json").read_text())
    if not manifest["files"]:
        raise ValueError(f"No files recorded for {directory}.")
    for entry in manifest["files"]:
        relative = Path(entry["name"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid path in download manifest.")
        path = directory / relative
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}.")
    return manifest


def download(repo, directory, allowed, required, revision=None, offline=False):
    manifest_path = directory / "download_manifest.json"
    refresh = False
    saved = None
    if manifest_path.exists():
        try:
            saved = verify_local(directory)
        except (ValueError, OSError):
            if offline:
                raise
            refresh = True
        else:
            if saved["repo"] != repo:
                raise ValueError(f"{directory} belongs to a different repository.")
            present = {entry["name"] for entry in saved["files"]}
            retired = repo == REPOS["Ouroboros-1.2B"] and saved["revision"] == RETIRED_LARGE_REVISION
            if offline and retired:
                raise ValueError("Cached Large V5 is retired. Download the current Ouroboros-1.2B Large Fix online.")
            if offline and (revision is None or revision == saved["revision"]) and required <= present:
                print(f"Verified cached {repo} @ {saved['revision']}", flush=True)
                return saved
    if offline:
        raise FileNotFoundError(f"No verified local artifact at {directory}. Download it once before --offline.")
    from huggingface_hub import HfApi, hf_hub_download
    info = hub_request(HfApi().model_info, repo, revision=revision, files_metadata=True)
    entries = {entry.rfilename: entry for entry in info.siblings if entry.rfilename in allowed}
    if not required <= entries.keys():
        raise ValueError(f"{repo} lacks required files: {sorted(required - entries.keys())}.")
    if saved and saved["revision"] == info.sha and required <= {entry["name"] for entry in saved["files"]}:
        print(f"Verified cached {repo} @ {info.sha}", flush=True)
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} @ {info.sha} -> {directory}", flush=True)
    files = []
    previous = {entry["name"]: entry["sha256"] for entry in saved["files"]} if saved and saved["revision"] == info.sha else {}
    for name, entry in sorted(entries.items()):
        path = directory / name
        expected = getattr(getattr(entry, "lfs", None), "sha256", None) or previous.get(name)
        if not (path.is_file() and expected and path.stat().st_size == entry.size and sha256(path) == expected):
            path = Path(hub_request(hf_hub_download, repo, name, revision=info.sha, local_dir=directory,
                                    force_download=refresh or path.exists()))
        observed = sha256(path)
        if path.stat().st_size != entry.size or (expected and observed != expected):
            raise ValueError(f"Downloaded file failed size/SHA256 verification: {path}.")
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": observed})
    manifest = {"repo": repo, "revision": info.sha, "files": files}
    temporary = directory / "download_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*REPOS, "all"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("weights"))
    parser.add_argument("--revision", help="Pin one selected model to a Hub commit; not used with all.")
    parser.add_argument("--skip-tokenizers", action="store_true")
    parser.add_argument("--skip-base-model", action="store_true", help="Download adapter files only; never fetch a retired backbone.")
    parser.add_argument("--offline", action="store_true", help="Only verify already downloaded artifacts.")
    args = parser.parse_args(argv)
    if args.revision and args.model == "all":
        parser.error("Use --revision with one selected model; all repositories have separate revisions.")
    selected = [*RELEASE_MODELS, ADAPTER] if args.model == "all" else [args.model]
    for name in selected:
        adapter = name == ADAPTER
        revision = args.revision if name == args.model else None
        allowed = ADAPTER_FILES if adapter else BASE_FILES
        required = {f"{scope}/{file}" for scope in ("p_t5_model", "t_t5_model") for file in ("adapter_config.json", "adapter_model.safetensors")} | {"ouroboros_adapter.json"} if adapter else {"model.safetensors", "ouroboros_config.json"}
        download(REPOS[name], args.output_dir / name, allowed, required, revision, args.offline)
        if adapter:
            config = json.loads((args.output_dir / name / "ouroboros_adapter.json").read_text())
            if config.get("status") == "pending_backbone_update" or config.get("base_model_revision") == RETIRED_LARGE_REVISION:
                print("PETase adapter files retained; adapter preparation is in progress. Its retired backbone is not downloaded.", flush=True)
            elif not args.skip_base_model:
                download(REPOS["Ouroboros-1.2B"], args.output_dir / "Ouroboros-1.2B", BASE_FILES,
                         BASE_FILES, config.get("base_model_revision"), args.offline)
    if not args.skip_tokenizers:
        for branch, repo in (("protein", PROTEIN_TOKENIZER), ("text", TEXT_TOKENIZER)):
            download(repo, args.output_dir / "tokenizers" / branch, TOKENIZER_FILES, {"spiece.model", "config.json"}, offline=args.offline)
    print(f"Ready at {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
