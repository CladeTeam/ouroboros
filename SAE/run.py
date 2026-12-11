"""Run curated, byte-preserved SAE entrypoints against an external data workspace."""

import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory


ARCHIVE = Path(__file__).resolve().parent
ALIASES = {
    "projection": "interpretability_interplm_projection",
    "decoder": "interpretability_interplm_text_decoder",
}
HISTORICAL_ROOTS = ("/mnt/d/dual_t5_workspace", "D:/dual_t5_workspace")
# These figure modules perform file I/O on import and require their native
# workspace layout. Keep their original standalone entrypoints explicit.
NATIVE_FIGURES = {
    "showcase_22_struct_export.py", "showcase_24_struct_figures.py",
    "showcase_28_final_panels.py", "showcase_29_blue_render.py",
}
DECODER = Path(ALIASES["decoder"])
RANDOM_EVAL_WORKER = DECODER / "random_self_eval_server_v1/random_eval_token_worker.py"


@contextmanager
def runtime_script(script):
    if script != ARCHIVE / RANDOM_EVAL_WORKER:
        yield script
        return

    # The frozen worker imports and hashes both helpers via this historical
    # sibling directory. Stage all three files byte-for-byte so the imports
    # and recorded hashes refer to the same helper files on every platform.
    with TemporaryDirectory(prefix="ouroboros-sae-") as temporary:
        root = Path(temporary).resolve()
        worker = root / RANDOM_EVAL_WORKER
        generation = worker.parent.parent / "random_self_generation_full_v1"
        worker.parent.mkdir(parents=True)
        generation.mkdir()
        copyfile(script, worker)
        for helper in (
            DECODER / "random_self_generation_full/fingerprint.py",
            DECODER / "server_bundle_v1/scripts/server_generate_layer24.py",
        ):
            copyfile(ARCHIVE / helper, generation / helper.name)
        yield worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="External workspace containing data, tokens, caches and run artifacts")
    parser.add_argument("--inspect", action="store_true",
                        help="Import and report resolved paths without calling the entrypoint")
    parser.add_argument("script", help="For example projection/train_final_coverage.py")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    workspace = args.workspace.expanduser().resolve()
    relative = Path(args.script)
    if relative.parts and relative.parts[0] in ALIASES:
        relative = Path(ALIASES[relative.parts[0]], *relative.parts[1:])
    script = (ARCHIVE / relative).resolve()
    if not script.is_relative_to(ARCHIVE) or not script.is_file() or script.suffix != ".py":
        parser.error("script must be a Python entrypoint inside this archive")
    if script.name in NATIVE_FIGURES:
        parser.error("This optional ChimeraX figure entrypoint uses its native layout. See the projection README.")
    if not workspace.is_dir():
        parser.error(f"workspace directory does not exist: {workspace}")

    with runtime_script(script) as runnable:
        run_entrypoint(script, runnable, workspace, args)


def run_entrypoint(script, runnable, workspace, args):
    sys.dont_write_bytecode = True
    # Resolve archival imports before the workspace's historical modules.
    module_dirs = sorted({path.parent for path in ARCHIVE.rglob("*.py")})
    sys.path[:0] = [str(runnable.parent), *(str(path) for path in module_dirs)]
    sys.argv = [str(runnable), *args.arguments]

    def rebase_path(value):
        normalized = str(value).replace("\\", "/")
        roots = (*HISTORICAL_ROOTS, ARCHIVE.as_posix())
        for root in roots:
            if normalized == root or normalized.startswith(root + "/"):
                suffix = normalized[len(root):].lstrip("/")
                archived = ARCHIVE / suffix
                if suffix == "dual_training_t5" or suffix.startswith("dual_training_t5/"):
                    if archived.exists():
                        return archived
                # Source and frozen protocol files retain their original bytes
                # and __file__ locations for historical SHA256 checks.
                is_source = archived.suffix == ".py"
                is_protocol = archived.suffix == ".json" and (
                    "LOCK" in archived.name or "AUTHORIZATION" in archived.name
                    or "ADDENDUM" in archived.name or "protocol_lock" in archived.name
                )
                if archived.is_file() and (is_source or is_protocol):
                    return archived
                return workspace / suffix
        return value

    def rebase(value):
        if isinstance(value, Path):
            return rebase_path(value)
        if isinstance(value, str) and value.replace("\\", "/").startswith(HISTORICAL_ROOTS):
            return str(rebase_path(Path(value)))
        if isinstance(value, dict):
            return {key: rebase(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rebase(item) for item in value]
        if isinstance(value, tuple):
            return tuple(rebase(item) for item in value)
        return value

    spec = importlib.util.spec_from_file_location(runnable.stem, runnable)
    entrypoint = importlib.util.module_from_spec(spec)
    sys.modules[script.stem] = entrypoint
    spec.loader.exec_module(entrypoint)
    resolved = {}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        module_path = Path(filename).resolve()
        if (module_path == Path(__file__).resolve()
                or (module is not entrypoint and not module_path.is_relative_to(ARCHIVE))):
            continue
        for name, value in list(vars(module).items()):
            # ROOT is used dynamically for hashing source helpers and frozen
            # protocol JSON. Derived data paths are independently rebased.
            source_names = {"ROOT", "HERE", "HELPERS", "RANDOM_HELPERS", "GENERATION_PACKAGE"}
            if Path(filename).name == "make_level3_overview_figure.py":
                source_names.discard("HERE")
            if name.startswith("_") or name in source_names:
                continue
            changed = rebase(value)
            setattr(module, name, changed)
            if isinstance(changed, Path):
                resolved[f"{module.__name__}.{name}"] = str(changed)
    if args.inspect:
        print(json.dumps({"script": str(script), "workspace": str(workspace),
                          "paths": resolved}, indent=2))
        return

    original_parse = argparse.ArgumentParser.parse_known_args

    def parse_with_workspace(self, arguments=None, namespace=None):
        for action in self._actions:
            action.default = rebase(action.default)
        parsed, rest = original_parse(self, arguments, namespace)
        for name, value in vars(parsed).items():
            setattr(parsed, name, rebase(value))
        return parsed, rest

    argparse.ArgumentParser.parse_known_args = parse_with_workspace
    try:
        entrypoint.main()
    finally:
        argparse.ArgumentParser.parse_known_args = original_parse


if __name__ == "__main__":
    main()
