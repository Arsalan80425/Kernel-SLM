"""
Submit, monitor, and stream logs from Azure Container Apps Serverless A100 jobs.

Also syncs training/verifier/synth code cleanly to the `slmworkspace` Azure File share
while strictly enforcing zero upload of `eval/` during training unless explicitly asked
for held-out evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from string import Template

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SUBSCRIPTION = "9dc92543-e5de-4429-8929-d76728653132"
DEFAULT_RG = "rg-gpu-probe"
DEFAULT_ENV = "env-gpu-probe"
DEFAULT_STORAGE_ACCOUNT = "arsalanslmstore"
DEFAULT_SHARE_NAME = "slmworkspace"
DEFAULT_ACR = "arsalanslmacr"


def _az_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if os.name == "nt":
        cli_bin = r"C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin"
        if cli_bin not in env.get("PATH", ""):
            env["PATH"] = f"{cli_bin};{env.get('PATH', '')}"
    return env


def _az_bin() -> str:
    env = _az_env()
    return shutil.which("az.cmd" if os.name == "nt" else "az", path=env.get("PATH")) or (
        "az.cmd" if os.name == "nt" else "az"
    )


def run_az(args: list[str], capture: bool = True, check: bool = True) -> str:
    cmd = [_az_bin(), *args]
    res = subprocess.run(
        cmd,
        env=_az_env(),
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
        check=False,
    )
    if check and res.returncode != 0:
        safe_args = []
        redact_next = False
        for tok in args:
            if redact_next:
                safe_args.append("<REDACTED>")
                redact_next = False
            else:
                safe_args.append(tok)
                if tok in {"--account-key", "--password", "-p"}:
                    redact_next = True
        raise RuntimeError(
            f"Azure CLI command failed ({res.returncode}): az {' '.join(safe_args)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout.strip() if capture else ""


def get_storage_key(account: str, rg: str) -> str:
    raw = run_az(["storage", "account", "keys", "list", "-n", account, "-g", rg, "-o", "json"])
    keys = json.loads(raw)
    return keys[0]["value"]


def get_acr_credentials(acr_name: str) -> tuple[str, str, str]:
    raw = run_az(["acr", "credential", "show", "-n", acr_name, "-o", "json"])
    data = json.loads(raw)
    server = f"{acr_name}.azurecr.io"
    username = data["username"]
    password = data["passwords"][0]["value"]
    return server, username, password


def sync_code_to_share(
    *,
    account: str = DEFAULT_STORAGE_ACCOUNT,
    rg: str = DEFAULT_RG,
    share_name: str = DEFAULT_SHARE_NAME,
    include_eval: bool = False,
) -> None:
    """Upload training/verifier/synth code into `/workspace/src`.

    By default `eval/` and `eval_harness/` are EXCLUDED during training so the
    A100 container never sees held-out benchmarks. Pass `--include-eval` only for
    audit/decontamination or final held-out evaluation runs.
    """
    key = get_storage_key(account, rg)
    folders = ["synth", "verifier", "train", "tests", "azure"]
    if include_eval:
        folders.extend(["eval_harness", "audit"])

    with tempfile.TemporaryDirectory() as tmp:
        stage_root = Path(tmp)
        stage_dir = stage_root / "src"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for sub in folders:
            src = REPO_ROOT / sub
            if src.exists():
                shutil.copytree(
                    src,
                    stage_dir / sub,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache"),
                )
        pyproject = REPO_ROOT / "pyproject.toml"
        if pyproject.exists():
            shutil.copy2(pyproject, stage_dir / "pyproject.toml")

        if include_eval and (REPO_ROOT / "eval").exists():
            import tarfile

            eval_tgz = stage_dir / "_eval_bundle.tar.gz"
            print("Packing eval/ into single tarball for fast upload...")
            with tarfile.open(eval_tgz, "w:gz") as tf:
                tf.add(
                    REPO_ROOT / "eval",
                    arcname="eval",
                    filter=lambda ti: None if (".git" in ti.name.split("/") or "__pycache__" in ti.name or "/runs" in ti.name or "/cache" in ti.name) else ti,
                )
            print(f"Packed {eval_tgz.stat().st_size / (1024*1024):.1f} MiB eval tarball.")

        print(f"Uploading {folders} to Azure File Share '{share_name}/src'...")
        run_az(
            [
                "storage",
                "file",
                "upload-batch",
                "--account-name",
                account,
                "--account-key",
                key,
                "--source",
                str(stage_root),
                "--destination",
                share_name,
                "--no-progress",
                "-o",
                "none",
            ],
            capture=True,
        )
        print("Upload complete.")


def create_or_replace_job(
    *,
    job_name: str,
    image_ref: str,
    container_cmd: str,
    replica_timeout: int = 3600,
    subscription: str = DEFAULT_SUBSCRIPTION,
    rg: str = DEFAULT_RG,
    env_name: str = DEFAULT_ENV,
    acr_name: str = DEFAULT_ACR,
    storage_name: str = DEFAULT_SHARE_NAME,
) -> None:
    server, username, password = get_acr_credentials(acr_name)
    tpl_text = (REPO_ROOT / "azure" / "job_template.yaml").read_text(encoding="utf-8")
    rendered = Template(tpl_text).substitute(
        AZURE_SUBSCRIPTION_ID=subscription,
        AZURE_RESOURCE_GROUP=rg,
        AZURE_CONTAINER_ENV=env_name,
        REPLICA_TIMEOUT=replica_timeout,
        ACR_LOGIN_SERVER=server,
        ACR_USERNAME=username,
        ACR_PASSWORD=password,
        JOB_NAME=job_name,
        IMAGE_REF=image_ref,
        CONTAINER_CMD=json.dumps(container_cmd),
        AZURE_STORAGE_NAME=storage_name,
    )

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as fh:
        fh.write(rendered)
        yaml_path = fh.name

    try:
        # Delete existing job definition cleanly before recreating so YAML spec stays exact
        run_az(["containerapp", "job", "delete", "-n", job_name, "-g", rg, "--yes"], check=False)
        run_az(
            [
                "containerapp",
                "job",
                "create",
                "-n",
                job_name,
                "-g",
                rg,
                "--yaml",
                yaml_path,
                "-o",
                "none",
            ]
        )
    finally:
        try:
            os.remove(yaml_path)
        except OSError:
            pass


def download_job_log(
    *,
    log_rel_path: str,
    account: str = DEFAULT_STORAGE_ACCOUNT,
    rg: str = DEFAULT_RG,
    share_name: str = DEFAULT_SHARE_NAME,
) -> str:
    key = get_storage_key(account, rg)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "job.log"
        run_az(
            [
                "storage",
                "file",
                "download",
                "--account-name",
                account,
                "--account-key",
                key,
                "--share-name",
                share_name,
                "--path",
                log_rel_path,
                "--dest",
                str(dest),
                "--no-progress",
                "-o",
                "none",
            ],
            check=False,
        )
        if dest.exists():
            return dest.read_text(encoding="utf-8", errors="replace")
    return ""


def start_and_wait(
    job_name: str,
    rg: str = DEFAULT_RG,
    poll_seconds: int = 15,
    remote_log_path: str = "",
) -> str:
    raw = run_az(["containerapp", "job", "start", "-n", job_name, "-g", rg, "-o", "json"])
    exec_name = json.loads(raw)["name"]
    print(f"Started A100 execution: {exec_name}")

    consecutive_errs = 0
    while True:
        try:
            status_raw = run_az(
                [
                    "containerapp",
                    "job",
                    "execution",
                    "show",
                    "-n",
                    job_name,
                    "-g",
                    rg,
                    "--job-execution-name",
                    exec_name,
                    "-o",
                    "json",
                ]
            )
            consecutive_errs = 0
        except Exception as exc:
            consecutive_errs += 1
            print(f"  [{time.strftime('%H:%M:%S')}] {exec_name} -> poll error ({consecutive_errs}/12): {str(exc)[:120]}")
            if consecutive_errs >= 12:
                raise
            time.sleep(max(poll_seconds, 20))
            continue
        props = json.loads(status_raw).get("properties", {})
        status = props.get("status", "Unknown")
        print(f"  [{time.strftime('%H:%M:%S')}] {exec_name} -> {status}")
        if status in {"Succeeded", "Failed", "Stopped"}:
            break
        time.sleep(poll_seconds)

    print("\n--- Container Logs ---")
    fetched = False
    if remote_log_path:
        rel = remote_log_path.removeprefix("/workspace/").lstrip("/")
        log_text = download_job_log(log_rel_path=rel)
        if log_text:
            print(log_text.encode("ascii", errors="replace").decode("ascii"))
            fetched = True

    if not fetched:
        try:
            logs = run_az(
                [
                    "containerapp",
                    "job",
                    "logs",
                    "show",
                    "-n",
                    job_name,
                    "-g",
                    rg,
                    "--execution",
                    exec_name,
                    "--container",
                    job_name,
                    "--tail",
                    "200",
                    "--format",
                    "text",
                ]
            )
            print(logs.encode("ascii", errors="replace").decode("ascii"))
        except Exception as exc:
            print(f"Could not fetch container logs directly: {exc}")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit Kernel-SLM job to Serverless A100")
    parser.add_argument("--job-name", default="kernel-slm-runner")
    parser.add_argument("--image", default=f"{DEFAULT_ACR}.azurecr.io/slm-kernel-rl:v4")
    parser.add_argument("--cmd", default="nvidia-smi", help="Bash command inside /workspace")
    parser.add_argument("--timeout", type=int, default=36000)
    parser.add_argument("--sync", action="store_true", help="Upload code to slmworkspace/src before running")
    parser.add_argument("--sync-only", action="store_true", help="Upload code to slmworkspace/src and exit")
    parser.add_argument("--include-eval", action="store_true", help="Include eval/ during upload (held-out eval only)")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    if args.sync or args.sync_only:
        sync_code_to_share(include_eval=args.include_eval)
    if args.sync_only:
        return 0

    clean_prefix = (
        "mkdir -p /tmp/eval_src && rm -rf /workspace/src/eval && "
        "if [ -f /workspace/src/_eval_bundle.tar.gz ]; then tar --no-same-owner --no-same-permissions -m -xzf /workspace/src/_eval_bundle.tar.gz -C /tmp/eval_src; fi && "
        "export EVAL_REPO=/tmp/eval_src/eval/kernel_bench_verified && "
        if args.include_eval
        else "rm -rf /workspace/src/eval /workspace/src/eval_harness /workspace/src/audit /workspace/src/_eval_bundle.tar.gz /tmp/eval_src && "
    )
    remote_log = f"/workspace/logs/{args.job_name}_{int(time.time())}.log"
    wrapped_cmd = (
        f"mkdir -p /workspace/logs && "
        f"{{ {clean_prefix}{args.cmd} ; }} 2>&1 | tee {remote_log}; exit ${{PIPESTATUS[0]}}"
    )
    create_or_replace_job(
        job_name=args.job_name,
        image_ref=args.image,
        container_cmd=wrapped_cmd,
        replica_timeout=args.timeout,
    )
    if args.no_wait:
        raw = run_az(["containerapp", "job", "start", "-n", args.job_name, "-g", DEFAULT_RG, "-o", "json"])
        print("Started:", json.loads(raw)["name"])
        return 0

    status = start_and_wait(args.job_name, remote_log_path=remote_log)
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
