"""Standalone overnight driver for dataset writers.

It reads v2/generation/queue.json (re-read every tick, so groups can be appended while it runs), and for each
group in priority order starts headless `claude -p` writers on every batch that is not complete yet, up to
--max-par at once. Writers append to their output file and resume from it, so a batch that was cut off by a
usage limit is simply started again. When a writer fails because of a usage limit the driver waits and retries,
so it picks up by itself after the five-hour limit resets.

HARD STOP: at --stop (default 07:50 local on 2026-11-20) every running writer is killed and the driver exits.
Nothing is started after that time.

Run detached:  cd datasets && setsid nohup python3 -m tools.run_queue > v2/generation/_driver/driver.log 2>&1 &
"""
import argparse, datetime as dt, json, os, re, signal, subprocess, time
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parents[1]
G = D / "v2/generation"
DRV = G / "_driver"
SCRATCH = Path("/tmp/qjudge_writer_scratch")
LIMIT_RE = re.compile(r"usage limit|limit reached|hit your .{0,40}limit|rate.?limit|out of (extra )?usage|"
                      r"limit will reset|resets? at|overloaded|quota", re.I)
STRIP_ENV = ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ID", "CLAUDE_PID",
             "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_CHILD_NOTES_DIR",
             "CLAUDE_CODE_SESSION_ATTENDED", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_EFFORT")


def log(*a):
    print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def units_done(inp: Path, out: Path, per: int, key: str):
    ids = [json.loads(l)[key] for l in open(inp) if l.strip()]
    c = Counter()
    if out.exists():
        for l in open(out):
            try:
                c[json.loads(l)[key]] += 1
            except Exception:
                pass
    return sum(1 for i in ids if c[i] >= per), len(ids)


def load_state():
    p = DRV / "state.json"
    return json.load(open(p)) if p.exists() else {"attempts": {}, "pre_done": [], "tokens": {}}


def save_state(st):
    tmp = DRV / "state.json.tmp"
    json.dump(st, open(tmp, "w"), indent=0)
    tmp.replace(DRV / "state.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", default="2026-11-20 07:50:00")
    ap.add_argument("--max-par", type=int, default=14)
    ap.add_argument("--backoff", type=int, default=420, help="seconds to wait after a usage-limit failure")
    ap.add_argument("--timeout", type=int, default=2700, help="kill a writer after this many seconds")
    ap.add_argument("--queue", default=str(G / "queue.json"), help="queue file (re-read every tick)")
    ap.add_argument("--state-dir", default=None, help="folder for state, status, pid and writer logs (default _driver)")
    a = ap.parse_args()
    global DRV
    if a.state_dir:
        DRV = Path(a.state_dir).resolve()
    stop = dt.datetime.strptime(a.stop, "%Y-%m-%d %H:%M:%S")
    DRV.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    (DRV / "driver.pid").write_text(str(os.getpid()))
    st = load_state()
    running = {}  # (group, batch) -> dict(proc, t0, logf)
    backoff_until = 0.0
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    log(f"driver start pid={os.getpid()} stop={stop} max_par={a.max_par}")

    def kill_all(why):
        for k, r in running.items():
            try:
                os.killpg(r["proc"].pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(3)
        for k, r in running.items():
            try:
                os.killpg(r["proc"].pid, signal.SIGKILL)
            except Exception:
                pass
        log(f"killed {len(running)} running writers: {why}")

    def on_term(sig, frm):
        kill_all(f"signal {sig}")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    last_idle_log = 0.0
    while True:
        now = dt.datetime.now()
        if now >= stop:
            kill_all("hard stop time reached")
            log("driver exit at hard stop")
            return
        # reap
        for k in list(running):
            r = running[k]
            rc = r["proc"].poll()
            if rc is None:
                if time.time() - r["t0"] > a.timeout:
                    try:
                        os.killpg(r["proc"].pid, signal.SIGKILL)
                    except Exception:
                        pass
                    log(f"timeout, killed {k}")
                continue
            r["logf"].close()
            txt = open(r["logpath"], errors="replace").read()
            g = r["group"]
            done, tot = units_done(r["inp"], r["out"], g["per"], g.get("key", "problem_id"))
            tok, is_err = None, rc != 0
            try:
                j = json.loads(txt[txt.index("{"):])
                is_err = is_err or bool(j.get("is_error"))
                u = j.get("usage", {})
                tok = sum(u.get(x, 0) or 0 for x in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                                     "cache_read_input_tokens"))
                res = str(j.get("result", ""))
            except Exception:
                res = txt[-2000:]
            if g.get("cli") == "codex":  # plain-text log: "tokens used\n12,345"; errors are lines starting with ERROR: {
                m = re.search(r"tokens used\s*\n\s*([\d,]+)", txt)
                tok = int(m.group(1).replace(",", "")) if m else None
                errs = re.findall(r"^ERROR: \{.*$", txt, re.M)
                is_err = rc != 0 or (bool(errs) and not tok)
                res = (errs[-1] if errs else txt[-300:])
            secs = time.time() - r["t0"]
            # any error, or a run that ends almost at once without finishing, is treated as a usage-limit
            # (or outage) failure: wait and retry, and do not count it as an attempt
            limited = is_err or not tok or bool(re.search(r"hit your .{0,40}limit|usage limit|limit reached|rate.?limit|quota", res, re.I))
            name = f"{k[0]}/{k[1]}"
            if limited:
                backoff_until = time.time() + a.backoff
                log(f"LIMIT {name} {done}/{tot}; no launches for {a.backoff}s. msg: {res[:160]!r}")
            else:
                st["attempts"][name] = st["attempts"].get(name, 0) + 1
                st["tokens"][name] = (st["tokens"].get(name) or 0) + (tok or 0)
                log(f"done {name} rc={rc} units {done}/{tot} tokens={tok} secs={int(time.time() - r['t0'])}"
                    + ("" if not is_err else f" ERR {res[:160]!r}"))
            save_state(st)
            del running[k]
        # launch
        try:
            queue = json.load(open(a.queue))
        except Exception as e:
            log("queue.json unreadable:", e)
            queue = []
        complete = {}
        pending_total = 0
        for g in queue:
            name = g["name"]
            folder = D / g["folder"]
            ins = sorted((folder / "in").glob("batch_*.jsonl")) if (folder / "in").exists() else []
            todo = []
            for inp in ins:
                out = folder / "out" / inp.name
                done, tot = units_done(inp, out, g["per"], g.get("key", "problem_id"))
                bn = f"{name}/{inp.stem}"
                if done >= tot or st["attempts"].get(bn, 0) >= g.get("max_attempts", 2):
                    continue
                todo.append((inp, out))
            pre_ok = (not g.get("pre")) or name in st["pre_done"]
            complete[name] = bool(ins) and not todo and pre_ok and not any(k[0] == name for k in running)
            if not all(complete.get(r) for r in g.get("requires", [])):
                continue
            if g.get("not_before") and time.time() < g["not_before"]:
                pending_total += len(todo) or 1
                continue
            if g.get("pre") and name not in st["pre_done"]:
                log(f"pre-step for {name}: {g['pre']}")
                p = subprocess.run(g["pre"], shell=True, cwd=D, capture_output=True, text=True)
                log(f"pre-step rc={p.returncode}: {(p.stdout + p.stderr)[-600:]}")
                if p.returncode != 0:
                    continue
                st["pre_done"].append(name)
                save_state(st)
                continue  # re-scan next tick now that in/ exists
            pending_total += len(todo)
            if time.time() < backoff_until:
                continue
            (folder / "out").mkdir(exist_ok=True)
            for inp, out in todo:
                k = (name, inp.stem)
                if k in running:
                    continue
                if len(running) >= a.max_par or sum(1 for x in running if x[0] == name) >= g.get("max_par", 99):
                    break
                if dt.datetime.now() >= stop:
                    break
                prompt = (f"Read {D / g['task']} and follow it exactly. Your batch name is {name}_{inp.stem}. "
                          f"Input file: {inp}. Output file: {out}.")
                logpath = DRV / f"{name}__{inp.stem}__{int(time.time())}.log"
                logf = open(logpath, "w")
                if g.get("cli") == "codex":
                    cmd = ["codex", "exec", "-m", g["model"], "-s", "workspace-write", "--skip-git-repo-check",
                           "--ephemeral", "-C", str(folder), "--add-dir", str(SCRATCH.parent),
                           "-c", f"model_reasoning_effort={g.get('effort', 'medium')}", prompt]
                else:
                    cmd = ["claude", "-p", prompt, "--model", g["model"], "--allowedTools", "Read,Write,Edit,Bash",
                           "--disallowedTools", "WebFetch,WebSearch,Agent", "--no-session-persistence",
                           "--output-format", "json"]
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                        cwd=SCRATCH, env=env, start_new_session=True)
                running[k] = {"proc": proc, "t0": time.time(), "logf": logf, "logpath": logpath, "group": g,
                              "inp": inp, "out": out}
                log(f"launch {name}/{inp.stem} model={g['model']} pid={proc.pid} ({len(running)} running)")
                time.sleep(1.5)
        json.dump({"time": now.isoformat(timespec="seconds"), "running": [f"{k[0]}/{k[1]}" for k in running],
                   "pids": [r["proc"].pid for r in running.values()], "pending_batches": pending_total,
                   "backoff_left": max(0, int(backoff_until - time.time())), "complete": complete},
                  open(DRV / "status.json", "w"), indent=0)
        if not running and time.time() - last_idle_log > 600:
            log(f"idle: pending={pending_total} backoff_left={max(0, int(backoff_until - time.time()))}")
            last_idle_log = time.time()
        time.sleep(8)


if __name__ == "__main__":
    main()
