#!/usr/bin/env python3
"""Multi-agent shared-prefix scenarios against a resident ninfer-serve.

Each scenario sends OpenAI chat requests that share one long document, normally as the system
message with a different user message per agent, then reads the server's request-log JSONL for
what the Engine actually did: prefill tokens computed against reused, the reuse path, queue wait,
planner fallbacks and slot occupancy. The client side supplies TTFT and token rates.

Scenarios (``--scenario``):
  shared   N agents at once on one prefix; a second round repeats it with new questions.
  mixed    two agents decode long answers on the prefix while a cold prompt of another document
           arrives, then one more agent returns to the first prefix.
  single   one agent on the prefix, then a second question on it (cold cost against warm cost).
  tail     like single, but the document and a ``--tail-chars`` tail that differs per request are
           one user message, so no message boundary marks where the prompts diverge.

The script can start the server itself (``--serve-exe`` and ``--weights``, plus any server flags
after ``--``) or attach to a running one (``--url`` and ``--request-log``). Python standard library
only.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]

QUESTIONS = [
    "Explain in detail how the speculative decoding backends described in these documents differ.",
    "Write a step by step guide to converting a model with the tools the documents describe.",
    "List every KV cache storage mode the documents mention and describe each one.",
    "Describe the HTTP serving API of this project endpoint by endpoint.",
    "Write a technical summary of the context cache design the documents describe.",
    "Explain the artifact container format described in the documents.",
    "Describe how CUDA Graphs are used according to these documents.",
    "Give an overview of the benchmark results reported in these documents.",
    "Explain the scheduling and admission rules the documents define.",
    "Describe how weights are quantized and packed according to the documents.",
    "Summarize the tokenizer and chat template handling the documents describe.",
    "Explain how prefix reuse and checkpoints work according to the documents.",
    "Describe the testing strategy these documents set out.",
    "Explain the memory planning rules the documents give.",
    "Describe the vision path of the model as documented.",
    "List the command line options the documents mention and what each does.",
]


def build_corpus(chars: int, variant: int = 0) -> str:
    """Deterministic text of exactly `chars` characters from the repository's own documents.

    `variant` rotates the file order, which yields a document sharing no prefix with variant 0.
    """
    files = sorted((REPO / "docs").rglob("*.md")) + [REPO / "README.md"]
    files = files[variant % len(files):] + files[: variant % len(files)]
    parts: list[str] = []
    total = 0
    copy = 0
    while total < chars:
        for path in files:
            text = f"\n\n===== FILE {path.relative_to(REPO).as_posix()} (copy {copy}) =====\n"
            text += path.read_text(encoding="utf-8")
            parts.append(text)
            total += len(text)
            if total >= chars:
                break
        copy += 1
    return "".join(parts)[:chars]


class Client:
    def __init__(self, url: str, model: str, mark: bool) -> None:
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.mark = mark
        self.lock = threading.Lock()
        self.results: list[dict] = []
        self.origin = time.time()

    def request(self, tag: str, document: str, user: str, max_tokens: int,
                one_message: bool = False) -> None:
        part: dict = {"type": "text", "text": document}
        if self.mark:
            part["prompt_cache_breakpoint"] = {"mode": "explicit"}
        if one_message:
            messages = [{"role": "user", "content": [part, {"type": "text", "text": user}]}]
        else:
            messages = [{"role": "system", "content": [part] if self.mark else document},
                        {"role": "user", "content": user}]
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
        }).encode()
        started = time.time()
        first = None
        usage = None
        error = None
        try:
            call = urllib.request.Request(self.url, data=body,
                                          headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(call, timeout=7200) as response:
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        error = json.dumps(chunk["error"])[:200]
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    if first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.time()
                    if chunk.get("usage"):
                        usage = chunk["usage"]
        except urllib.error.HTTPError as failure:
            error = f"HTTP {failure.code} {failure.read().decode(errors='replace')[:160]}"
        except Exception as failure:  # noqa: BLE001 - reported per request
            error = repr(failure)[:200]
        finished = time.time()
        completion = (usage or {}).get("completion_tokens", 0)
        decode = finished - (first or finished)
        with self.lock:
            self.results.append({
                "tag": tag, "start": started - self.origin,
                "ttft": (first or finished) - started, "total": finished - started,
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get(
                    "cached_tokens"),
                "completion_tokens": completion,
                "decode_tps": (completion - 1) / decode if completion > 1 and decode > 0 else None,
                "error": error,
            })

    def parallel(self, jobs: list[tuple], stagger: float = 0.0) -> None:
        threads = []
        for job in jobs:
            thread = threading.Thread(target=self.request, args=job)
            thread.start()
            threads.append(thread)
            if stagger:
                time.sleep(stagger)
        for thread in threads:
            thread.join()


def find(node: object, name: str) -> object:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == name:
                return value
            found = find(value, name)
            if found is not None:
                return found
    return None


def read_request_log(path: pathlib.Path) -> tuple[list[dict], dict]:
    done: list[dict] = []
    totals = {"maximal_fallback_selections": 0, "in_flight_prefix_waits": 0,
              "device_state_slots_peak": 0, "host_state_slots_peak": 0,
              "host_kv_bytes_peak": 0}
    if not path.exists():
        return done, totals
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("event")
        if kind == "request_done":
            materialization = find(event, "materialization") or {}
            done.append({
                "prompt_tokens": find(event, "prompt_tokens"),
                "reused": find(event, "prefix_cache_hit_tokens"),
                "computed": find(event, "computed_prefill_tokens"),
                "path": find(event, "prefix_reuse_path"),
                "queue_wait": find(event, "queue_wait_seconds"),
                "prefill": (find(event, "timings_seconds") or {}).get("prefill"),
                "maximal_fallback": materialization.get("selected_maximal_fallback"),
                "stop_reason": materialization.get("stop_reason"),
                "search_granted_ns": materialization.get("search_granted_ns"),
                "predicted_total_ns": materialization.get("predicted_total_ns"),
            })
        elif kind == "throughput":
            for key in ("maximal_fallback_selections", "in_flight_prefix_waits"):
                value = find(event, key)
                if isinstance(value, int):
                    totals[key] += value
            occupancy = find(event, "occupancy") or {}
            for key, source in (("device_state_slots_peak", "device_state_slots"),
                                ("host_state_slots_peak", "host_state_slots"),
                                ("host_kv_bytes_peak", "host_kv_bytes")):
                value = occupancy.get(source)
                if isinstance(value, int):
                    totals[key] = max(totals[key], value)
    return done, totals


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


class GpuMemoryPeak(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_mib = 0
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(1.0):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout
                self.peak_mib = max(self.peak_mib, int(out.strip().splitlines()[0]))
            except Exception:  # noqa: BLE001 - sampling is best effort
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=["shared", "mixed", "single", "tail"],
                        default="shared")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prefix-chars", type=int, default=700_000,
                        help="characters of the shared document")
    parser.add_argument("--tail-chars", type=int, default=700,
                        help="characters after the shared document that differ per request (tail)")
    parser.add_argument("--cold-chars", type=int, default=150_000,
                        help="characters of the unrelated cold document (mixed)")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--mark", action="store_true",
                        help="put an explicit prompt_cache_breakpoint after the shared document")
    parser.add_argument("--url", default="http://127.0.0.1:18431")
    parser.add_argument("--model", default=None, help="model id (default: ask /v1/models)")
    parser.add_argument("--request-log", type=pathlib.Path, default=None)
    parser.add_argument("--serve-exe", type=pathlib.Path, default=None)
    parser.add_argument("--weights", type=pathlib.Path, default=None)
    parser.add_argument("--server-log", type=pathlib.Path, default=None)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    parser.add_argument("server_args", nargs="*", help="extra ninfer-serve flags after --")
    args = parser.parse_args()

    server = None
    if args.serve_exe:
        if not args.weights or not args.request_log:
            parser.error("--serve-exe needs --weights and --request-log")
        args.request_log.unlink(missing_ok=True)
        port = args.url.rsplit(":", 1)[1].strip("/")
        # Requests queue behind the one prefill of a long shared prefix, so the admission timeout
        # must exceed it; the product default (30 s) is shorter than a 200K-token prefill.
        command = [str(args.serve_exe), str(args.weights), "--port", port,
                   "--request-log-jsonl", str(args.request_log),
                   "--log-stats-interval-ms", "1000", "--pending-timeout-ms", "3600000",
                   *args.server_args]
        log = open(args.server_log or (str(args.request_log) + ".server.log"), "w",
                   encoding="utf-8")
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 600
        model = args.model
        while True:
            if server and server.poll() is not None:
                print("server exited during startup", file=sys.stderr)
                return 1
            try:
                with urllib.request.urlopen(args.url + "/v1/models", timeout=5) as response:
                    listing = json.load(response)
                model = model or listing["data"][0]["id"]
                break
            except Exception:  # noqa: BLE001 - still starting
                if time.time() > deadline:
                    print("server did not become ready", file=sys.stderr)
                    return 1
                time.sleep(1.0)

        sampler = GpuMemoryPeak()
        sampler.start()
        client = Client(args.url, model, args.mark)
        prefix = build_corpus(args.prefix_chars)
        question = iter(QUESTIONS * 8)
        if args.scenario == "shared":
            for round_index in range(args.rounds):
                client.parallel([(f"r{round_index}a{agent}", prefix, next(question),
                                  args.max_tokens) for agent in range(args.agents)])
        elif args.scenario == "single":
            for round_index in range(args.rounds):
                client.request(f"r{round_index}a0", prefix, next(question), args.max_tokens)
        elif args.scenario == "tail":
            # The blank line belongs to the document: a breakpoint inside a message only exists when
            # the text before and after it does not share a token, and "):" + "\n\n" would.
            document = prefix + "\n\n"
            for round_index in range(args.rounds):
                tail = f"Request {round_index}: {next(question)} Context of the question: "
                tail += build_corpus(args.tail_chars, variant=round_index + 1)
                client.request(f"r{round_index}a0", document, tail[: args.tail_chars],
                               args.max_tokens, True)
        else:
            client.request("warm", prefix, next(question), 16)
            cold = build_corpus(args.cold_chars, variant=7)
            decoders = [threading.Thread(target=client.request,
                                         args=(f"dec{agent}", prefix, next(question) +
                                               " Be exhaustive.", 2500))
                        for agent in range(2)]
            for thread in decoders:
                thread.start()
            time.sleep(6.0)
            client.request("cold", cold, next(question), 32)
            client.request("back", prefix, next(question), 64)
            for thread in decoders:
                thread.join()
        sampler.stop.set()
        time.sleep(1.5)

        results = sorted(client.results, key=lambda item: item["start"])
        engine, totals = read_request_log(args.request_log) if args.request_log else ([], {})
        print(f"{'tag':8} {'start':>7} {'ttft':>8} {'total':>8} {'prompt':>8} {'cached':>8} "
              f"{'out':>5} {'tok/s':>7}  error")
        for item in results:
            rate = f"{item['decode_tps']:.1f}" if item["decode_tps"] else "-"
            print(f"{item['tag']:8} {item['start']:7.2f} {item['ttft']:8.2f} {item['total']:8.2f} "
                  f"{item['prompt_tokens'] or 0:8} {item['cached_tokens'] or 0:8} "
                  f"{item['completion_tokens']:5} {rate:>7}  {item['error'] or ''}")
        if engine:
            print("\nengine view (completion order):")
            for item in engine:
                granted = item["search_granted_ns"]
                print(f"  prompt={item['prompt_tokens']} reused={item['reused']} "
                      f"computed={item['computed']} path={item['path']} "
                      f"queue_wait={item['queue_wait']} prefill={item['prefill']} "
                      f"fallback={item['maximal_fallback']} stop={item['stop_reason']} "
                      f"granted_ns={granted} predicted_ns={item['predicted_total_ns']}")
        ttfts = [item["ttft"] for item in results if not item["error"]]
        wall = max((item["start"] + item["total"] for item in results), default=0.0)
        tokens = sum(item["completion_tokens"] for item in results)
        summary = {
            "scenario": args.scenario, "requests": len(results),
            "errors": sum(1 for item in results if item["error"]),
            "wall_seconds": wall,
            "ttft_p50": statistics.median(ttfts) if ttfts else None,
            "ttft_p95": percentile(ttfts, 0.95) if ttfts else None,
            "completion_tokens": tokens,
            "aggregate_tok_per_s": tokens / wall if wall else None,
            "computed_prefill_tokens": sum(item["computed"] or 0 for item in engine),
            "reused_prefill_tokens": sum(item["reused"] or 0 for item in engine),
            "gpu_memory_peak_mib": sampler.peak_mib, **totals,
        }
        print("\nsummary " + json.dumps(summary))
        if args.json_out:
            args.json_out.write_text(json.dumps({"summary": summary, "requests": results,
                                                 "engine": engine}, indent=1), encoding="utf-8")
        return 0
    finally:
        if server:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    sys.exit(main())
