"""Runner for the LVH agreement analysis: one keep-awake for the whole run, steps 15 to 19 in order.

Purpose : holds a single Windows keep-awake request for the entire analysis and runs each step as a
          subprocess with --no-keep-awake, so no child takes or releases one of its own. The keep-awake
          stays on across every step and every gap between them and is released only after the last
          step finishes (or stops), plus LVH_KEEP_AWAKE_GRACE_MINUTES.
Inputs  : none of its own. Each step reads what its own header documents.
Outputs : results/lvh/lvh_run_log.txt (what ran, in what order, with timings and exit codes).
          Every analysis output is written by the step that produces it.
Usage   : .venv\\Scripts\\python.exe scripts\\20_lvh_run_all.py
          .venv\\Scripts\\python.exe scripts\\20_lvh_run_all.py --steps 18 19
          .venv\\Scripts\\python.exe scripts\\20_lvh_run_all.py --hold    (keep-awake only, no steps)
Rules   : config.py holds every setting. Power settings are never changed. If the keep-awake request
          fails the runner stops before the first step. A failing step stops the run; later steps do
          not run, and the keep-awake is still released with its grace period.
"""
import argparse
import datetime
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

SCRIPT = "scripts/20_lvh_run_all.py"
HERE = Path(__file__).resolve().parent
OUT = cfg.LVH_OUTPUT_DIR
# (step key, script file, arguments). Order is the run order from the approved plan.
STEPS = [
    ("15", "15_lvh_cohort.py", []),
    ("16v", "16_lvh_xgboost.py", ["validation"]),
    ("16f", "16_lvh_xgboost.py", ["full"]),
    ("17v", "17_lvh_cnn.py", ["validation"]),
    ("17f", "17_lvh_cnn.py", ["full"]),
    ("18", "18_lvh_agreement.py", []),
    ("19", "19_lvh_gee_sensitivity.py", []),
    ("21", "21_lvh_report.py", []),
]


class RunnerError(Exception):
    pass


class KeepAwake:
    """SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) for the whole run.

    Same mechanism as 05_run2_xgboost.py l.638 and 13_bootstrap.py l.61, with the grace period taken
    from LVH_KEEP_AWAKE_GRACE_MINUTES. Power settings are not changed; the display may still turn off.
    """
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __init__(self, log):
        self.log = log

    def __enter__(self):
        import ctypes
        if sys.platform != "win32":
            raise RunnerError(f"{SCRIPT}: keep-awake needs Windows (SetThreadExecutionState)")
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.argtypes, f.restype = [ctypes.c_uint32], ctypes.c_uint32
        self.f = f
        prev = f(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
        if prev == 0:
            raise RunnerError(f"{SCRIPT}: SetThreadExecutionState(0x80000001) returned 0: "
                              "the keep-awake request failed, so the run was not started")
        self.on_at = datetime.datetime.now()
        say(self.log, f"Keep-awake ON at {self.on_at:%Y-%m-%d %H:%M:%S}: "
                      f"SetThreadExecutionState(0x80000001) returned 0x{prev:08X} (previous state)")
        return self

    def __exit__(self, exc_type, exc, tb):
        mins = cfg.LVH_KEEP_AWAKE_GRACE_MINUTES
        say(self.log, f"All steps ended at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
                      f"{' with an error' if exc_type else ''}; grace period {mins} min")
        try:
            time.sleep(mins * 60)
        except KeyboardInterrupt:
            say(self.log, "Grace period interrupted")
        finally:
            r = self.f(self.ES_CONTINUOUS)
            off_at = datetime.datetime.now()
            say(self.log, f"Keep-awake RELEASED at {off_at:%Y-%m-%d %H:%M:%S}: "
                          f"SetThreadExecutionState(0x80000000) returned 0x{r:08X}; "
                          f"held for {(off_at - self.on_at).total_seconds() / 3600:.2f} h")
        return False  # errors are not swallowed


def say(log, msg):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    log.append(line)
    print(line, flush=True)


def run_step(key, script, args, log):
    # Each step runs in its own process with the same interpreter, --no-keep-awake, and output streamed
    # straight through, so a long step is visible while it runs.
    cmd = [sys.executable, str(HERE / script)] + args + ["--no-keep-awake"]
    say(log, f"START {key}: {script} {' '.join(args)}")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(cfg.ROOT))
    secs = time.perf_counter() - t0
    say(log, f"END   {key}: exit {r.returncode} after {secs:.1f} s ({secs / 60:.1f} min)")
    if r.returncode != 0:
        raise RunnerError(f"{SCRIPT}: step {key} ({script} {' '.join(args)}) exited {r.returncode}; "
                          "the run stopped and no later step was started")
    return {"step": key, "script": script, "args": " ".join(args), "seconds": secs}


def main(only, hold_only):
    OUT.mkdir(parents=True, exist_ok=True)
    log = [SCRIPT, f"Started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
           f"Grace period: LVH_KEEP_AWAKE_GRACE_MINUTES = {cfg.LVH_KEEP_AWAKE_GRACE_MINUTES} min", ""]
    chosen = [s for s in STEPS if not only or s[0] in only]
    if only and len(chosen) != len(only):
        raise RunnerError(f"{SCRIPT}: unknown step keys {sorted(set(only) - {s[0] for s in chosen})}; "
                          f"known keys are {[s[0] for s in STEPS]}")
    timings = []
    try:
        with KeepAwake(log):
            if hold_only:
                say(log, "Hold mode: keep-awake only, no step is run. Stop with Ctrl+C.")
                while True:
                    time.sleep(60)
            say(log, f"Steps to run, in order: {[s[0] for s in chosen]}")
            for key, script, args in chosen:
                timings.append(run_step(key, script, args, log))
    finally:
        log += ["", "Timings:"] + [f"  {t['step']:4s} {t['script']} {t['args']}: "
                                   f"{t['seconds']:.1f} s ({t['seconds'] / 60:.1f} min)"
                                   for t in timings]
        total = sum(t["seconds"] for t in timings)
        log += [f"  total: {total:.1f} s ({total / 3600:.2f} h)",
                f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"]
        (OUT / "lvh_run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=None,
                    help=f"subset of step keys to run, in the fixed order: {[s[0] for s in STEPS]}")
    ap.add_argument("--hold", action="store_true", help="hold the keep-awake only, run no step")
    a = ap.parse_args()
    main(a.steps, a.hold)
