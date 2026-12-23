"""Portable, verified logical backup of the database and original range lock files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

from psycopg.conninfo import conninfo_to_dict, make_conninfo

TASKS = ("persistence", "breakout", "direction")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_files(run):
    """Identify the exact files needed by the frozen dashboard, without loading models."""
    run = Path(run).resolve()
    report = json.loads((run / "range_report.json").read_text(encoding="utf-8"))
    if report.get("source") != "twelvedata" or report.get("research_only") is not True:
        raise ValueError("Not an original Twelve Data range report")
    names, cutoffs = ["range_report.json"], set()
    for task in TASKS:
        spec = report.get("forward_tests", {}).get(task, {})
        if spec.get("status") != "locked":
            continue
        prefix = f"locks/{task}"
        lock = json.loads((run / prefix / "forward-lock.json").read_text(encoding="utf-8"))
        if lock != {k:v for k,v in spec.items() if k!="status"} or lock["symbol"] != report["symbol"]:
            raise ValueError("Frozen manifest mismatch")
        artifact = f"{prefix}/frozen-range-research.joblib"
        if digest(run / artifact) != lock["artifact_sha256"]:
            raise ValueError("Frozen artifact checksum mismatch")
        cutoffs.add(lock["development_end_exclusive"])
        names += [f"{prefix}/forward-lock.json", artifact]
    if len(cutoffs) != 1:
        raise ValueError("Require original locked run with one development cutoff")
    return names, next(iter(cutoffs)), report["symbol"]


def commands(mode, dsn, db_name="quantintel", db_user="quantintel"):
    if mode == "docker":
        # No --build, no volume changes, no binary PowerShell redirection.
        prefix = ["docker", "compose", "exec", "-T", "db"]
        dump = prefix + ["pg_dump", "-U", db_user, "-d", db_name, "-Fc", "--lock-wait-timeout=10s"]
        restore = prefix + ["pg_restore"]
        return dump, restore, None
    if mode != "native":
        raise ValueError("Unknown backup mode")
    config = conninfo_to_dict(dsn)
    env = os.environ.copy()
    # Avoid credentials in command-line arguments, exceptions or manifests.
    password = config.pop("password", None)
    if password is not None:
        env["PGPASSWORD"] = password
    return (["pg_dump", "--dbname", make_conninfo(**config), "-Fc", "--lock-wait-timeout=10s"],
            ["pg_restore"], env)


def make_backup(run, destination, dsn, mode="docker", db_name="quantintel", db_user="quantintel",
                execute=subprocess.run, clock=lambda:datetime.now(timezone.utc)):
    files, cutoff, symbol = lock_files(run)
    run = Path(run).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    now = clock()
    prefix = f"quantintel-{now.strftime('%Y%m%dT%H%M%SZ')}-"
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=destination))
    final = destination / (prefix + staging.name.removeprefix(".partial-"))
    try:
        dump, restore, env = commands(mode, dsn, db_name, db_user)
        archive = staging / "database.dump"
        with archive.open("wb") as out:
            execute(dump, stdout=out, stderr=subprocess.DEVNULL, env=env, check=True, timeout=900)
        if archive.stat().st_size == 0:
            raise ValueError("Empty database archive")
        # Read the table of contents and decode the archive without applying it.
        # This is not a substitute for a full isolated restore drill.
        with archive.open("rb") as source:
            execute(restore + ["--list"], stdin=source, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, env=env, check=True, timeout=120)
        with archive.open("rb") as source:
            execute(restore + ["--file=-"], stdin=source, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, env=env, check=True, timeout=900)
        for name in files:
            target = staging / "original-run" / run.name / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run / name, target)
        # Check the copied locks and model bytes, not just the source.
        lock_files(staging / "original-run" / run.name)
        hashes = {p.relative_to(staging).as_posix(): digest(p)
                  for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {"created_at": now.isoformat(), "symbol": symbol, "run": run.name,
                    "development_end_exclusive": cutoff, "mode": mode,
                    "verification": "archive decoded; frozen artifact checksums matched",
                    "sha256": hashes}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(final)
        return final
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--mode", choices=("docker","native"), default="docker")
    parser.add_argument("--db-name", default="quantintel")
    parser.add_argument("--db-user", default="quantintel")
    args = parser.parse_args()
    try:
        print(make_backup(args.run,args.destination,os.environ["DATABASE_URL"],args.mode,
                          args.db_name,args.db_user))
    except Exception as exc:
        parser.exit(1, f"Backup failed ({type(exc).__name__}); inspect database/tools and free disk space.\n")


if __name__ == "__main__":
    main()
