"""The queue worker: picks up a customer's messages once they go quiet, processes them in order.

One phone is processed at a time, so a customer's messages are never handled out of order. AI failures
are handled inside agent.process_batch (retries, fallback model, pre-written reply), so a batch is only
marked 'failed' for a bug; it is then retried on the next tick, up to MAX_ATTEMPTS.
"""
import threading
import time
import traceback

from common import config, runlog

from . import agent, store

MAX_ATTEMPTS = 3


def tick(quiet: float = config.QUIET_SECONDS, cap: float = config.BATCH_CAP_SECONDS) -> int:
    """Process every batch that is ready. Returns how many batches were processed."""
    done = 0
    for phone, msgs in store.ready_batches(quiet, cap).items():
        ids = [m["id"] for m in msgs]
        store.mark(ids, "processing")
        started = time.time()
        try:
            agent.process_batch(phone, msgs)
            store.mark(ids, "done")
        except Exception as e:  # a bug, not an AI outage
            runlog.event("worker_error", phone=phone, error=str(e), trace=traceback.format_exc()[-1500:])
            if store.replied_since(phone, started):  # the customer already got a reply: retrying would send a second one
                store.mark(ids, "done")
            else:
                store.requeue_or_fail(msgs, MAX_ATTEMPTS)
        done += 1
    for phone in store.stale_waiting(config.CUSTOMER_SILENCE_MINUTES):
        agent.on_silence(phone)
    return done


def run_forever(stop: threading.Event, interval: float = 1.0) -> None:
    while not stop.is_set():
        try:
            tick()
        except Exception:
            traceback.print_exc()
        stop.wait(interval)


def start_background() -> threading.Event:
    stop = threading.Event()
    threading.Thread(target=run_forever, args=(stop,), daemon=True, name="chs-worker").start()
    return stop


if __name__ == "__main__":
    print("Worker running (Ctrl+C to stop)")
    ev = threading.Event()
    try:
        run_forever(ev)
    except KeyboardInterrupt:
        ev.set()
