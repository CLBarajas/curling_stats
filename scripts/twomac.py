#!/usr/bin/env python3
"""Run `curling-score analyze` jobs on two Macs: this one and a second one over SSH.

    python3 scripts/twomac.py check                 # can the second Mac take work now?
    python3 scripts/twomac.py run jobs.json         # split a queue of games between the two
    python3 scripts/twomac.py run jobs.json --dry-run

Rochester's setup (11/22): this Mac Studio (M1 Ultra) and the MacBook Pro, SSH alias
`macbook-pro` (M2 Max). On 11/22 the laptop's chart of B 11/18 equalled the Studio's in
every field, so a game may run on either; each run records the Mac that made it in
`out/<run>.machine.json`.

jobs.json is a list of games:

    [{"run": "rcc-b-1118-v4", "url": "https://www.youtube.com/watch?v=QU4XN1R19TA"},
     {"run": "rcc-b-1028-v11", "url": "https://www.youtube.com/watch?v=6IUB9KbPkpc",
      "args": ["--start", "0", "--end", "7800", "--format", "fours"]},
     {"run": "...", "url": "...", "on": "studio"}]        # "on" pins a game to one Mac

Every job gets `--club rochester --device mps` unless its args say otherwise. Each Mac
runs one game at a time. The Studio waits while any other `analyze` is running here
(another session's), and the laptop takes a game only while `check` passes. A laptop
game that goes silent (asleep, off the network) for --lost-after minutes goes back to
the queue for the Studio. Nothing is overwritten: a job whose out/<run> exists is
skipped.

Needs: passwordless `ssh macbook-pro`; the clone at the same path on both Macs, with a
`.venv` built from the same pins; the sandbox off (ssh, rsync, the GPU). Standard
library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

CLONE = Path(__file__).resolve().parent.parent
REMOTE_CLONE = "Developer/GitHub/CLBarajas/curling_stats"       # relative to ~ on the laptop
CACHE = Path(os.environ.get("CURLING_SCORE_CACHE", Path.home() / ".cache" / "curling_score"))
REMOTE_CACHE = ".cache/curling_score"
TAILSCALE = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
DEFAULT_ARGS = ["--club", "rochester", "--device", "mps"]
# The brackets keep the pattern from matching a command line that merely contains it
# (the remote probe's own shell, a guard in another script).
ANALYZE_PATTERN = r"[c]urling-score.* analyze|[c]urling_score\.cli.* analyze"
MIN_FREE_GB = 10
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3"]

_print_lock = threading.Lock()


def say(*parts):
    with _print_lock:
        print(time.strftime("%H:%M:%S"), *parts, flush=True)


def sh(cmd, timeout=None, check=False):
    """Run a local command; returns (returncode, stdout+stderr)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    out = (p.stdout or "") + (p.stderr or "")
    if check and p.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {out.strip()[-500:]}")
    return p.returncode, out


def ssh(host, script, timeout=60, check=False):
    """Run a zsh script on the laptop with Homebrew on PATH (a non-login ssh has none)."""
    full = "export PATH=/opt/homebrew/bin:$PATH; " + script
    return sh(["ssh", *SSH_OPTS, host, full], timeout=timeout, check=check)


# ---------------------------------------------------------------- facts about each Mac

def venv_hash(freeze_text: str) -> str:
    """Same as the probe's `grep -v '^-e ' | LC_ALL=C sort | shasum -a 256`."""
    lines = sorted(l for l in freeze_text.splitlines() if l and not l.startswith("-e "))
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()[:16]


PROBE = r"""
cd ~/%(clone)s 2>/dev/null || { echo '{"error": "no clone"}'; exit 0; }
batt=$(pmset -g batt | head -2 | tr '\n' ' ')
clam=$(ioreg -r -k AppleClamshellState -d 4 2>/dev/null | grep -m1 AppleClamshellState | grep -oE 'Yes|No')
idle=$(ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}')
lpm=$(pmset -g | awk '/lowpowermode/ {print $2; exit}')
therm=$(pmset -g therm 2>/dev/null | grep -iE 'speed_limit' | grep -oE '[0-9]+' | head -1)
busy=$(pgrep -f '%(pat)s' | wc -l | tr -d ' ')
free=$(df -k ~ | awk 'NR==2 {print $4}')
head=$(git rev-parse HEAD)
dirty=$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')
ff=$(ffmpeg -version 2>/dev/null | head -1 | awk '{print $3}')
vh=$(./.venv/bin/pip freeze 2>/dev/null | grep -v '^-e ' | LC_ALL=C sort | shasum -a 256 | cut -c1-16)
chip=$(sysctl -n machdep.cpu.brand_string)
os=$(sw_vers -productVersion)
printf '{"batt": "%%s", "clamshell": "%%s", "idle_s": "%%s", "lowpower": "%%s", "speed_limit": "%%s", "busy": %%s, "free_kb": %%s, "head": "%%s", "dirty": %%s, "ffmpeg": "%%s", "venv": "%%s", "chip": "%%s", "macos": "%%s"}\n' \
  "$batt" "$clam" "$idle" "$lpm" "$therm" "$busy" "$free" "$head" "$dirty" "$ff" "$vh" "$chip" "$os"
"""


def studio_facts() -> dict:
    rc, freeze = sh([str(CLONE / ".venv/bin/pip"), "freeze"])
    _, ff = sh(["ffmpeg", "-version"])
    _, chip = sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    _, os_ = sh(["sw_vers", "-productVersion"])
    _, head = sh(["git", "-C", str(CLONE), "rev-parse", "HEAD"])
    _, dirty = sh(["git", "-C", str(CLONE), "status", "--porcelain", "--untracked-files=no",
                   "--", "src", "scripts", "pyproject.toml", "weights"])
    return {"venv": venv_hash(freeze), "ffmpeg": ff.split()[2] if ff.split()[2:] else "?",
            "chip": chip.strip(), "macos": os_.strip(), "head": head.strip(),
            "dirty_code": bool(dirty.strip())}


def studio_busy() -> list[str]:
    rc, out = sh(["pgrep", "-fl", ANALYZE_PATTERN])
    return [l for l in out.splitlines() if l.strip()] if rc == 0 else []


@dataclass
class Check:
    ok: bool
    reasons: list = field(default_factory=list)     # why not
    notes: list = field(default_factory=list)       # fine, but worth knowing
    facts: dict = field(default_factory=dict)


def check_laptop(host: str, studio: dict, *, allow_battery=False, min_batt=50, idle_min=0,
                 allow_relay=True) -> Check:
    c = Check(ok=False)
    # 1. On the tailnet, and how: a direct path or a relay.
    if Path(TAILSCALE).exists():
        rc, out = sh([TAILSCALE, "ping", "-c", "1", "--timeout", "5s", host], timeout=15)
        if "pong" not in out:
            c.reasons.append(f"{host} doesn't answer on the tailnet (asleep, lid closed or offline)")
            return c
        relay = "DERP" in out or "via DERP" in out
        c.facts["link"] = "relay" if relay else "direct"
        if relay and not allow_relay:
            c.reasons.append("the tailnet path is a relay, not direct (a video copy would crawl)")
        elif relay:
            c.notes.append("the tailnet path is a relay: copies will be slow")
    # 2. SSH without a password, and the probe.
    rc, out = ssh(host, PROBE % {"clone": REMOTE_CLONE, "pat": ANALYZE_PATTERN}, timeout=40)
    if rc:
        c.reasons.append(f"ssh failed: {out.strip()[-200:]}")
        return c
    try:
        f = json.loads(out.strip().splitlines()[-1], strict=False)    # pmset's line has a tab
    except (ValueError, IndexError):
        c.reasons.append(f"couldn't read the probe: {out.strip()[-200:]}")
        return c
    if "error" in f:
        c.reasons.append(f"no clone at ~/{REMOTE_CLONE}")
        return c
    c.facts.update(f)
    # 3. Power.
    on_ac = "AC Power" in f["batt"]
    m = re.search(r"(\d+)%", f["batt"])
    pct = int(m.group(1)) if m else None
    c.facts["power"] = "AC" if on_ac else f"battery {pct}%"
    if not on_ac:
        if not allow_battery:
            c.reasons.append(f"on battery ({pct}%); plug it in or pass --allow-battery")
        elif pct is not None and pct < min_batt:
            c.reasons.append(f"battery at {pct}%, under {min_batt}%")
    if f.get("lowpower") == "1":
        c.notes.append("Low Power Mode is on: expect a slower run")
    if f.get("speed_limit") and f["speed_limit"].isdigit() and int(f["speed_limit"]) < 100:
        c.notes.append(f"thermal speed limit {f['speed_limit']}%")
    # 4. Lid: closed and still answering means clamshell mode with a display, which is
    # fine, but closing the lid on a laptop without one puts it to sleep mid-run.
    if f.get("clamshell") == "Yes":
        c.notes.append("the lid is closed (clamshell mode): keep its display and power connected")
    # 5. Not busy, and (if asked) not in use.
    if f["busy"]:
        c.reasons.append(f"already running {f['busy']} analyze process(es)")
    idle = int(f["idle_s"]) if str(f.get("idle_s", "")).isdigit() else None
    c.facts["idle_min"] = None if idle is None else round(idle / 60, 1)
    if idle_min and idle is not None and idle < idle_min * 60:
        c.reasons.append(f"in use: idle {idle // 60} min, under --idle {idle_min}")
    # 6. Disk.
    free_gb = int(f["free_kb"]) / 1024 / 1024
    c.facts["free_gb"] = round(free_gb)
    if free_gb < MIN_FREE_GB:
        c.reasons.append(f"only {free_gb:.0f} GB free")
    # 7. Same software. Packages must match exactly; ffmpeg must share major.minor
    # (9.0.1 and 9.0.2 decoded identical bytes, 11/22); the code is synced per job.
    if f["venv"] != studio["venv"]:
        c.reasons.append("its .venv packages differ from this Mac's (rebuild from `pip freeze`)")
    if f["ffmpeg"].split(".")[:2] != studio["ffmpeg"].split(".")[:2]:
        c.reasons.append(f"ffmpeg {f['ffmpeg']} against this Mac's {studio['ffmpeg']}")
    elif f["ffmpeg"] != studio["ffmpeg"]:
        c.notes.append(f"ffmpeg {f['ffmpeg']} against {studio['ffmpeg']} (patch only; decodes matched 11/22)")
    if f["dirty"]:
        c.reasons.append("its clone has uncommitted changes (it's a mirror; clean it)")
    c.ok = not c.reasons
    return c


def print_check(host, c: Check, studio: dict):
    f = c.facts
    busy = studio_busy()
    print(f"this Mac: {studio['chip']}, macOS {studio['macos']}, ffmpeg {studio['ffmpeg']}, "
          f"code {studio['head'][:7]}{' + uncommitted code' if studio['dirty_code'] else ''}; "
          f"{'busy: ' + str(len(busy)) + ' analyze running' if busy else 'GPU free'}")
    if f.get("chip"):
        print(f"{host}: {f['chip']}, macOS {f['macos']}, ffmpeg {f['ffmpeg']}, code {f['head'][:7]}, "
              f"{f.get('power')}, link {f.get('link', '?')}, idle {f.get('idle_min')} min, "
              f"{f.get('free_gb')} GB free")
    print(f"{host}: {'AVAILABLE' if c.ok else 'NOT AVAILABLE'}")
    for r in c.reasons:
        print(f"  - {r}")
    for n in c.notes:
        print(f"  note: {n}")


# ---------------------------------------------------------------- jobs

@dataclass
class Job:
    run: str
    url: str
    args: list
    on: str | None = None          # "studio", "laptop" or None
    state: str = "queued"          # queued, running, done, failed, skipped
    machine: str | None = None
    minutes: float | None = None
    note: str = ""


def load_jobs(path: Path) -> list[Job]:
    jobs = []
    for d in json.loads(path.read_text()):
        args = list(d.get("args", []))
        for flag, val in zip(DEFAULT_ARGS[::2], DEFAULT_ARGS[1::2]):
            if flag not in args:
                args += [flag, val]
        jobs.append(Job(run=d["run"], url=d["url"], args=args, on=d.get("on")))
    return jobs


def video_id(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def analyze_cmd(job: Job) -> list[str]:
    return ["./.venv/bin/curling-score", "-v", "analyze", job.url, *job.args, "--out", f"out/{job.run}"]


def write_machine(job: Job, where: str, facts: dict, minutes: float, rc: int):
    (CLONE / "out" / f"{job.run}.machine.json").write_text(json.dumps({
        "machine": where, "chip": facts.get("chip"), "macos": facts.get("macos"),
        "ffmpeg": facts.get("ffmpeg"), "commit": facts.get("head", "")[:7],
        "minutes": round(minutes, 1), "rc": rc, "args": job.args, "url": job.url,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2) + "\n")


class Queue:
    def __init__(self, jobs: list[Job], state_path: Path):
        self.jobs, self.state_path, self.lock = jobs, state_path, threading.Lock()

    def take(self, who: str) -> Job | None:
        with self.lock:
            for j in self.jobs:
                if j.state == "queued" and j.on in (None, who):
                    j.state, j.machine = "running", who
                    self.save()
                    return j
        return None

    def anything_for(self, who: str) -> bool:
        with self.lock:
            return any(j.state == "queued" and j.on in (None, who) for j in self.jobs)

    def unfinished(self) -> bool:
        with self.lock:
            return any(j.state in ("queued", "running") for j in self.jobs)

    def put_back(self, job: Job, note: str):
        with self.lock:
            job.state, job.machine, job.note = "queued", None, note
            if job.on == "laptop":
                job.on = None          # it was pinned to a Mac that's gone; anyone may take it
            self.save()

    def finish(self, job: Job, state: str, minutes=None, note=""):
        with self.lock:
            job.state, job.minutes, job.note = state, minutes, note
            self.save()

    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([j.__dict__ for j in self.jobs], indent=2) + "\n")
        os.replace(tmp, self.state_path)


# ---------------------------------------------------------------- the two workers

def studio_worker(q: Queue, studio: dict, stop: threading.Event):
    while not stop.is_set() and q.anything_for("studio"):
        busy = studio_busy()
        if busy:
            say(f"studio: waiting, another analyze is running here ({len(busy)})")
            stop.wait(60)
            continue
        job = q.take("studio")
        if not job:
            break
        out = CLONE / "out" / job.run
        if out.exists():
            q.finish(job, "skipped", note="out/<run> already exists")
            say(f"studio: skip {job.run} (exists)")
            continue
        (CLONE / "out" / f"{job.run}.commit").write_text(studio["head"][:7] + "\n")
        say(f"studio: start {job.run}")
        t0 = time.time()
        with open(CLONE / "out" / f"{job.run}.log", "w") as log:
            rc = subprocess.call(["caffeinate", "-i", "env", "PYTHONUNBUFFERED=1", *analyze_cmd(job)],
                                 cwd=CLONE, stdout=log, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        write_machine(job, "studio", studio, mins, rc)
        q.finish(job, "done" if rc == 0 and (out / "timeline.json").exists() else "failed",
                 minutes=round(mins, 1), note="" if rc == 0 else f"rc={rc}, see out/{job.run}.log")
        say(f"studio: {'done' if rc == 0 else 'FAILED'} {job.run} rc={rc} {mins:.0f} min")


def sync_code(host: str, studio: dict):
    """Give the laptop's mirror this Mac's commit, without going through GitHub."""
    sha = studio["head"]
    sh(["git", "-C", str(CLONE), "push", "-q", "-f", f"{host}:{REMOTE_CLONE}",
        f"{sha}:refs/heads/twomac-sync"], timeout=300, check=True)
    ssh(host, f"cd ~/{REMOTE_CLONE} && git checkout -q --detach {sha} && git rev-parse HEAD",
        timeout=60, check=True)


def ship_inputs(host: str, vid: str):
    """The video, and its strip proxies if this Mac has them: the same bytes on both Macs."""
    ssh(host, f"mkdir -p ~/{REMOTE_CACHE}/videos ~/{REMOTE_CACHE}/proxies", check=True)
    v = CACHE / "videos" / f"{vid}.mp4"
    if v.exists():
        sh(["rsync", "-t", "--partial", str(v), f"{host}:{REMOTE_CACHE}/videos/"], check=True)
    proxies = sorted((CACHE / "proxies").glob(f"{vid}.*.mp4"))
    if proxies:
        sh(["rsync", "-t", "--partial", *map(str, proxies), f"{host}:{REMOTE_CACHE}/proxies/"], check=True)


REMOTE_RUN = """#!/bin/zsh
export PATH=/opt/homebrew/bin:$PATH
cd ~/{clone} || exit 1
s=$SECONDS
caffeinate -is env PYTHONUNBUFFERED=1 {cmd} > out/{run}.log 2>&1
echo "rc=$? min=$(( (SECONDS - s) / 60 ))" > out/{run}.done
"""


def laptop_worker(q: Queue, host: str, studio: dict, opts, stop: threading.Event):
    while not stop.is_set() and q.anything_for("laptop"):
        c = check_laptop(host, studio, allow_battery=opts.allow_battery, min_batt=opts.min_battery,
                         idle_min=opts.idle, allow_relay=not opts.no_relay)
        if not c.ok:
            say(f"laptop: not available ({'; '.join(c.reasons)}); checking again in {opts.recheck} min")
            stop.wait(opts.recheck * 60)
            continue
        job = q.take("laptop")
        if not job:
            break
        if (CLONE / "out" / job.run).exists():
            q.finish(job, "skipped", note="out/<run> already exists")
            say(f"laptop: skip {job.run} (exists)")
            continue
        try:
            say(f"laptop: preparing {job.run} (code {studio['head'][:7]}, inputs)")
            sync_code(host, studio)
            vid = video_id(job.url)
            if vid:
                ship_inputs(host, vid)
            script = REMOTE_RUN.format(clone=REMOTE_CLONE, run=job.run,
                                       cmd=" ".join(shlex.quote(a) for a in analyze_cmd(job)))
            p = subprocess.run(["ssh", *SSH_OPTS, host,
                                f"cd ~/{REMOTE_CLONE} && mkdir -p out && rm -rf out/{job.run} out/{job.run}.done "
                                f"&& echo {studio['head'][:7]} > out/{job.run}.commit "
                                f"&& cat > out/twomac-{job.run}.sh"],
                               input=script, text=True, capture_output=True, timeout=60)
            if p.returncode:
                raise RuntimeError(f"writing the run script: {p.stderr.strip()[-200:]}")
            rc, out = ssh(host, f"cd ~/{REMOTE_CLONE} && nohup zsh out/twomac-{job.run}.sh "
                                f"> /dev/null 2>&1 < /dev/null &", timeout=30)
            if rc:
                raise RuntimeError(f"starting the run: {out.strip()[-200:]}")
        except Exception as e:                                     # noqa: BLE001
            q.put_back(job, f"laptop setup failed: {e}")
            say(f"laptop: couldn't start {job.run} ({e}); back in the queue")
            stop.wait(opts.recheck * 60)
            continue
        say(f"laptop: start {job.run}")
        t0, last_seen, done = time.time(), time.time(), None
        while not stop.is_set():
            stop.wait(30)
            rc, out = ssh(host, f"cat ~/{REMOTE_CLONE}/out/{job.run}.done 2>/dev/null || echo running",
                          timeout=30)
            if rc:
                if time.time() - last_seen > opts.lost_after * 60:
                    break
                continue
            last_seen = time.time()
            if out.strip().startswith("rc="):
                done = out.strip()
                break
        if done is None:
            q.put_back(job, f"laptop went silent for {opts.lost_after} min")
            say(f"laptop: lost {job.run} (silent {opts.lost_after} min); back in the queue for the Studio")
            continue
        rc = int(re.search(r"rc=(-?\d+)", done).group(1))
        mins = (time.time() - t0) / 60
        sh(["rsync", "-a", f"{host}:{REMOTE_CLONE}/out/{job.run}.log",
            f"{host}:{REMOTE_CLONE}/out/{job.run}.commit", str(CLONE / "out") + "/"])
        if rc == 0:
            sh(["rsync", "-a", f"{host}:{REMOTE_CLONE}/out/{job.run}", str(CLONE / "out") + "/"], check=True)
        write_machine(job, host, dict(c.facts, head=studio["head"]), mins, rc)
        ok = rc == 0 and (CLONE / "out" / job.run / "timeline.json").exists()
        q.finish(job, "done" if ok else "failed", minutes=round(mins, 1),
                 note="" if ok else f"rc={rc}, see out/{job.run}.log")
        say(f"laptop: {'done' if ok else 'FAILED'} {job.run} rc={rc} {mins:.0f} min (copied back)")


# ---------------------------------------------------------------- commands

def cmd_check(opts) -> int:
    studio = studio_facts()
    c = check_laptop(opts.host, studio, allow_battery=opts.allow_battery, min_batt=opts.min_battery,
                     idle_min=opts.idle, allow_relay=not opts.no_relay)
    print_check(opts.host, c, studio)
    return 0 if c.ok else 1


def cmd_run(opts) -> int:
    studio = studio_facts()
    if studio["dirty_code"] and not opts.studio_only:
        print("this Mac has uncommitted code (src, scripts, weights): the laptop can only run a "
              "commit, so commit first or pass --studio-only", file=sys.stderr)
        return 2
    jobs = load_jobs(Path(opts.jobs))
    for j in jobs:
        if (CLONE / "out" / j.run).exists():
            j.state, j.note = "skipped", "out/<run> already exists"
        if opts.studio_only:
            j.on = "studio"
    state_path = CLONE / "out" / f"twomac-{Path(opts.jobs).stem}.state.json"
    q = Queue(jobs, state_path)
    q.save()
    c = check_laptop(opts.host, studio, allow_battery=opts.allow_battery, min_batt=opts.min_battery,
                     idle_min=opts.idle, allow_relay=not opts.no_relay)
    print_check(opts.host, c, studio)
    print(f"{sum(j.state == 'queued' for j in jobs)} queued, "
          f"{sum(j.state == 'skipped' for j in jobs)} skipped (exist); state in {state_path.name}")
    for j in jobs:
        print(f"  {j.state:8} {j.run:22} {' '.join(j.args)}{'  [' + j.on + ' only]' if j.on else ''}")
    if opts.dry_run:
        return 0
    stop = threading.Event()
    threads = [threading.Thread(target=studio_worker, args=(q, studio, stop), daemon=True)]
    if not opts.studio_only:
        threads.append(threading.Thread(target=laptop_worker, args=(q, opts.host, studio, opts, stop),
                                        daemon=True))
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            # A put-back job may need a worker that already ran out of work: restart the Studio's.
            if q.anything_for("studio") and not threads[0].is_alive():
                threads[0] = threading.Thread(target=studio_worker, args=(q, studio, stop), daemon=True)
                threads[0].start()
            time.sleep(5)
    except KeyboardInterrupt:
        stop.set()
        say("stopping: running games keep going on their Mac; re-run this command to pick up")
        return 130
    for j in jobs:
        print(f"  {j.state:8} {j.run:22} {j.machine or '':12} "
              f"{'' if j.minutes is None else str(j.minutes) + ' min'} {j.note}")
    return 0 if all(j.state in ("done", "skipped") for j in jobs) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="macbook-pro", help="the second Mac's SSH name")
    ap.add_argument("--allow-battery", action="store_true", help="let the laptop run on battery")
    ap.add_argument("--min-battery", type=int, default=50, help="with --allow-battery (default 50%%)")
    ap.add_argument("--idle", type=int, default=0,
                    help="take the laptop only when nobody has touched it for this many minutes")
    ap.add_argument("--no-relay", action="store_true", help="refuse a relayed (non-direct) tailnet path")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="say whether the second Mac can take a game now, and why not")
    r = sub.add_parser("run", help="split a queue of games between the two Macs")
    r.add_argument("jobs", help="a JSON list of {run, url, args?, on?}")
    r.add_argument("--dry-run", action="store_true", help="show the plan and the check, run nothing")
    r.add_argument("--studio-only", action="store_true", help="don't use the laptop")
    r.add_argument("--recheck", type=int, default=5, help="minutes between availability checks")
    r.add_argument("--lost-after", type=int, default=10,
                   help="minutes of silence before a laptop game goes back to the queue")
    opts = ap.parse_args()
    return cmd_check(opts) if opts.cmd == "check" else cmd_run(opts)


if __name__ == "__main__":
    sys.exit(main())
