"""
Chapter 15 — Deploying to production
Topic 3: What we want from deployment, and request batching (book sections 15.1.2-15.1.3)

A GPU processes a batch of 16 almost as fast as a batch of 1. A server that runs every
request on its own wastes that. Request batching: collect requests in a queue and run
the model when either
    * the queue holds MAX_BATCH_SIZE requests, or
    * the oldest request has waited MAX_WAIT seconds.

The book builds this with Sanic (an asyncio web framework). The batching logic only
needs asyncio, so here we use the book's ModelRunner directly and simulate many clients
sending requests at the same time, comparing batch size 1 with batching.

Run:
    python 03_request_batching.py
    python 03_request_batching.py --clients 200 --max-batch-size 32
"""

import argparse
import asyncio
import functools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import get_device
from common.luna_models import build_segmentation_model

parser = argparse.ArgumentParser()
parser.add_argument("--clients", type=int, default=128)
parser.add_argument("--max-batch-size", type=int, default=16)
parser.add_argument("--max-wait", type=float, default=0.02, help="seconds")
args = parser.parse_args()

MAX_QUEUE_SIZE = 1000
device = get_device()


class HandlingError(Exception):
    pass


class ModelRunner:
    def __init__(self, model, max_batch_size, max_wait):
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait
        self.queue = []
        self.queue_lock = None              # created inside the running event loop
        self.needs_processing = None
        self.needs_processing_timer = None
        self.batch_sizes = []

    def schedule_processing_if_needed(self):
        if len(self.queue) >= self.max_batch_size:
            self.needs_processing.set()                     # a full batch: run now
        elif self.queue:
            # otherwise: run when the oldest request has waited max_wait
            self.needs_processing_timer = asyncio.get_running_loop().call_at(
                self.queue[0]["time"] + self.max_wait, self.needs_processing.set)

    async def process_input(self, input):
        our_task = {"done_event": asyncio.Event(), "input": input,
                    "time": asyncio.get_running_loop().time()}
        async with self.queue_lock:
            if len(self.queue) >= MAX_QUEUE_SIZE:
                raise HandlingError("I'm too busy", 503)
            self.queue.append(our_task)
            self.schedule_processing_if_needed()
        await our_task["done_event"].wait()                 # wait until our result is ready
        return our_task["output"]

    def run_model(self, batch):                             # runs in a worker thread
        with torch.no_grad():
            return self.model(batch.to(device)).to("cpu")

    async def model_runner(self):
        self.queue_lock = asyncio.Lock()
        self.needs_processing = asyncio.Event()
        while True:
            await self.needs_processing.wait()
            self.needs_processing.clear()
            if self.needs_processing_timer is not None:
                self.needs_processing_timer.cancel()
                self.needs_processing_timer = None
            async with self.queue_lock:
                to_process = self.queue[:self.max_batch_size]
                del self.queue[:len(to_process)]
                self.schedule_processing_if_needed()
            if not to_process:
                continue
            batch = torch.stack([t["input"] for t in to_process], dim=0)
            self.batch_sizes.append(len(to_process))
            # run the model in a thread so the event loop keeps accepting requests
            result = await asyncio.get_running_loop().run_in_executor(
                None, functools.partial(self.run_model, batch))
            for t, r in zip(to_process, result):
                t["output"] = r
                t["done_event"].set()


async def simulate(model, max_batch_size, max_wait, n_clients):
    runner = ModelRunner(model, max_batch_size, max_wait)
    runner_task = asyncio.create_task(runner.model_runner())
    await asyncio.sleep(0)                                  # let the runner create its lock

    latencies = []

    async def client(i):
        await asyncio.sleep(0.001 * (i % 32))               # requests arrive spread out a little
        t0 = time.perf_counter()
        await runner.process_input(torch.randn(7, 160, 160))
        latencies.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    await asyncio.gather(*(client(i) for i in range(n_clients)))
    total = time.perf_counter() - t0
    runner_task.cancel()
    return total, sum(latencies) / len(latencies), runner.batch_sizes


if __name__ == "__main__":
    model = build_segmentation_model().to(device).eval()    # a full-slice U-Net, as a workload
    with torch.no_grad():                                    # warm-up (CUDA initialisation)
        model(torch.randn(2, 7, 160, 160, device=device))

    print(f"{args.clients} simultaneous requests on {device}:")
    for max_batch in (1, args.max_batch_size):
        total, latency, sizes = asyncio.run(simulate(model, max_batch, args.max_wait, args.clients))
        print(f"  max batch size {max_batch:3d}: total {total:6.2f} s "
              f"({args.clients / total:6.1f} requests/s), mean latency {latency * 1000:7.1f} ms, "
              f"{len(sizes)} model calls, average batch {sum(sizes) / len(sizes):.1f}")
    print("\nBatching trades a little waiting (max_wait) for many fewer model calls.")
