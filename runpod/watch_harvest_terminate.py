"""Local PC Sleep-Safe RunPod Controller: Launch -> Watch -> Harvest (SHA-256) -> Terminate Pod.

Run this on your local Windows PC (or let Antigravity run it in the background while you sleep!):
  1. Optionally bootstraps & starts the RunPod burst remotely over SSH.
  2. Polls every 30s until `/workspace/p3/results/BURST_COMPLETE.flag` appears (or hard timeout hits).
  3. Downloads `/workspace/p3/results/harvest_latest.tar.gz` + `.sha256` directly to your local PC.
  4. Verifies exact local SHA-256 match and extracts all JSONL / telemetry / adapters locally.
  5. Writes `HARVEST_VERIFIED.flag` and PERMANENTLY TERMINATES the RunPod Pod via
     `runpodctl pod delete $RUNPOD_POD_ID || runpodctl remove pod $RUNPOD_POD_ID` so billing hits $0.00!
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import tarfile
import time
from pathlib import Path

P3_DIR = Path(__file__).resolve().parents[1]
# Host keys seen in this run (results/raw/ is gitignored). main() clears it at start: Pods are
# short-lived and RunPod reuses addresses, so the key is pinned for one run, not across runs.
KNOWN_HOSTS = P3_DIR / "results/raw/runpod_known_hosts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssh_base_args(host: str, port: int, key: str) -> list[str]:
    # accept-new: trust the Pod's key on first contact, then refuse a different key (man-in-the-middle).
    KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f'UserKnownHostsFile="{KNOWN_HOSTS.as_posix()}"',
        "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=15",
    ]
    if key:
        args.extend(["-i", key])
    return args


def run_ssh(host: str, port: int, key: str, remote_cmd: str, timeout: int = 60) -> tuple[int, str]:
    cmd = ["ssh", "-p", str(port), *_ssh_base_args(host, port, key), host, remote_cmd]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return int(p.returncode), ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return 124, "SSH_TIMEOUT_RETRY"
    except Exception as exc:
        return 125, f"SSH_ERR: {exc}"


def run_scp_from_remote(host: str, port: int, key: str, remote_path: str, local_path: Path, timeout: int = 600) -> int:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["scp", "-P", str(port), *_ssh_base_args(host, port, key), f"{host}:{remote_path}", str(local_path)]
    for attempt in range(1, 4):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            if p.returncode == 0:
                return 0
            print(f"[scp] attempt {attempt}/3 rc={p.returncode}: {p.stderr}", flush=True)
        except Exception as exc:
            print(f"[scp] attempt {attempt}/3 error: {exc}", flush=True)
        time.sleep(5)
    return 1


def launch_remote_burst(host: str, port: int, key: str, script_cmd: str, pod_id: str = "") -> None:
    """Clone/pull repo, bootstrap packages, and start the burst detached inside nohup on the Pod."""
    remote = (
        "set -e; "
        "if [ ! -d /workspace/p3/.git ]; then "
        "  git clone https://github.com/hobby-programmer-5000/paper3-scale-fast-align.git /workspace/p3; "
        "else "
        "  cd /workspace/p3 && git pull --ff-only; "
        "fi; "
        "cd /workspace/p3; "
        "rm -f results/BURST_COMPLETE.flag results/HARVEST_VERIFIED.flag; "
        f"nohup bash -lc 'source /etc/rp_environment 2>/dev/null || true; export P3_POD_ID={pod_id}; bash runpod/00_bootstrap_pod.sh && {script_cmd}' > /workspace/p3/burst_live.log 2>&1 < /dev/null & "
        "echo STARTED_PID=$!"
    )
    rc, out = run_ssh(host, port, key, remote, timeout=120)
    print(f"[remote-launch] rc={rc}\n{out}", flush=True)
    if rc != 0:
        raise RuntimeError(f"Failed to launch remote burst (rc={rc})")


def harvest_and_terminate(
    host: str,
    port: int,
    key: str,
    *,
    local_out_dir: Path,
    pod_id: str = "",
    poll_sec: int = 30,
    hard_timeout_min: int = 90,
) -> bool:
    t0 = time.monotonic()
    deadline = t0 + hard_timeout_min * 60
    print(f"[sleep-watcher] Watching {host}:{port} (hard timeout = {hard_timeout_min} min)...", flush=True)

    completed = False
    while time.monotonic() < deadline:
        rc, out = run_ssh(
            host,
            port,
            key,
            "if [ -f /workspace/p3/results/BURST_COMPLETE.flag ]; then echo READY; "
            "else tail -n 3 /workspace/p3/burst_live.log 2>/dev/null || echo WAITING; fi",
            timeout=30,
        )
        elapsed_min = (time.monotonic() - t0) / 60.0
        if rc == 0 and "READY" in out.splitlines():
            print(f"[sleep-watcher] BURST_COMPLETE.flag detected at {elapsed_min:.1f} min!", flush=True)
            completed = True
            break
        last_line = out.splitlines()[-1] if out.splitlines() else "(no output)"
        print(f"[sleep-watcher] t={elapsed_min:5.1f}m | {last_line[:110]}", flush=True)
        time.sleep(poll_sec)

    if not completed:
        print("[sleep-watcher] Hard timeout reached! Packaging partial results before terminating Pod...", flush=True)
        run_ssh(
            host,
            port,
            key,
            "cd /workspace/p3 && bash runpod/self_terminate_guard.sh --mode wait_or_upload --grace-min 0 || true",
            timeout=120,
        )

    # Download bundle + expected SHA-256
    local_tar = local_out_dir / "harvest_latest.tar.gz"
    local_sha = local_out_dir / "harvest_latest.sha256"
    rc1 = run_scp_from_remote(host, port, key, "/workspace/p3/results/harvest_latest.tar.gz", local_tar)
    rc2 = run_scp_from_remote(host, port, key, "/workspace/p3/results/harvest_latest.sha256", local_sha)

    verified = False
    if rc1 == 0 and local_tar.exists():
        actual_sha = sha256_file(local_tar)
        expected_sha = (local_sha.read_text(encoding="utf-8").split() or [""])[0] if rc2 == 0 and local_sha.exists() else ""
        if expected_sha and actual_sha == expected_sha:
            print(f"[sleep-watcher] SHA-256 VERIFIED ({actual_sha[:16]}...). Extracting into {P3_DIR}...", flush=True)
            try:
                # filter="data" refuses members that would land outside P3_DIR (../, absolute paths, links).
                with tarfile.open(local_tar, "r:gz") as tf:
                    tf.extractall(path=P3_DIR, filter="data")
                verified = True
            except Exception as exc:
                # Keep going so the Pod is still terminated below; the bundle stays at local_tar.
                print(f"[sleep-watcher] Harvest bundle REJECTED, extraction stopped: {exc!r}", flush=True)
        else:
            print(f"[sleep-watcher] SHA-256 MISMATCH or checksum missing! expected={expected_sha or '(none)'} actual={actual_sha}. Bundle kept at {local_tar}, not extracted.", flush=True)

    # Signal verification and PERMANENTLY TERMINATE Pod
    term_cmd = (
        "source /etc/rp_environment 2>/dev/null || true; "
        "mkdir -p /workspace/p3/results && date -u > /workspace/p3/results/HARVEST_VERIFIED.flag; "
        f"PID=\"${{RUNPOD_POD_ID:-{pod_id}}}\"; "
        "runpodctl pod delete \"$PID\" 2>/dev/null "
        "|| runpodctl remove pod \"$PID\" 2>/dev/null "
        "|| runpodctl pod stop \"$PID\" 2>/dev/null "
        "|| runpodctl stop pod \"$PID\" 2>/dev/null; "
        "echo TERMINATE_DISPATCHED_PID=$PID"
    )
    rc_t, out_t = run_ssh(host, port, key, term_cmd, timeout=45)
    print(f"[sleep-watcher] Terminate command sent (rc={rc_t}): {out_t}", flush=True)
    return verified


def main() -> None:
    ap = argparse.ArgumentParser(description="Local PC Sleep-Safe RunPod Launcher, Harvester & Auto-Terminator")
    ap.add_argument("--ssh-host", type=str, required=True, help="e.g. root@194.68.245.10")
    ap.add_argument("--ssh-port", type=int, required=True, help="SSH port shown in RunPod Connect tab")
    ap.add_argument("--ssh-key", type=str, default="", help="Optional path to SSH private key (e.g. ~/.ssh/id_ed25519)")
    ap.add_argument("--launch-cmd", type=str, default="", help="Optional burst script command to launch remotely")
    ap.add_argument("--pod-id", type=str, default="", help="Explicit RunPod Pod ID fallback for runpodctl")
    ap.add_argument("--hard-timeout-min", type=int, default=90, help="Hard failsafe timeout in minutes")
    ap.add_argument("--poll-sec", type=int, default=30)
    args = ap.parse_args()

    KNOWN_HOSTS.unlink(missing_ok=True)

    if args.launch_cmd:
        launch_remote_burst(args.ssh_host, args.ssh_port, args.ssh_key, args.launch_cmd, pod_id=args.pod_id)

    ok = harvest_and_terminate(
        args.ssh_host,
        args.ssh_port,
        args.ssh_key,
        local_out_dir=P3_DIR / "results/harvests",
        pod_id=args.pod_id,
        poll_sec=args.poll_sec,
        hard_timeout_min=args.hard_timeout_min,
    )
    print(f"[sleep-watcher] FINAL STATUS: harvest_verified={ok}", flush=True)


if __name__ == "__main__":
    main()
