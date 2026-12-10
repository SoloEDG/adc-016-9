"""Command line interface for byte replay and measurements."""
import argparse
from dataclasses import asdict
import json
import sys

from .csv_events import DEFAULT_RECORD_LIMIT, read_csv_events
from .events import EventReader, encode
from .metrics import evaluate
from .replay import Replay
from .training import Model, predict, train_step
from .workload import example, generate


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("fixture", help="write deterministic event bytes")
    make.add_argument("--size", type=int)
    for name in ("replay", "train", "metrics"):
        command = commands.add_parser(name)
        command.add_argument("--cutoff", type=int, default=20)
        command.add_argument("--chunk", type=int, default=8192)
        command.add_argument("--input-format", choices=("ndjson", "csv"), default="ndjson")
        command.add_argument("--csv-batch-bytes", action="append", type=int,
                             help="byte length of each concatenated CSV batch; repeat in order")
        command.add_argument("--csv-max-record-bytes", type=int, default=DEFAULT_RECORD_LIMIT,
                             help="maximum bytes retained for one CSV logical record")
    train = commands.choices["train"]
    train.add_argument("--workers", type=int, default=1)
    train.add_argument("--parallel", action="store_true")
    train.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.command == "fixture":
        events = example() if args.size is None else generate(args.size)
        for event in events:
            sys.stdout.buffer.write(encode([event]))
        return
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.csv_max_record_bytes < 1:
        parser.error("--csv-max-record-bytes must be positive")
    if args.csv_batch_bytes:
        if args.input_format != "csv":
            parser.error("--csv-batch-bytes requires --input-format csv")
        if any(size < 1 for size in args.csv_batch_bytes):
            parser.error("--csv-batch-bytes must be positive")
    try:
        if args.input_format == "csv":
            replay = Replay(read_csv_events(
                sys.stdin.buffer, args.chunk,
                batch_sizes=args.csv_batch_bytes,
                on_error=lambda error: print(error, file=sys.stderr),
                record_limit=args.csv_max_record_bytes))
        else:
            reader = EventReader()
            chunks = iter(lambda:sys.stdin.buffer.read(args.chunk), b"")
            replay = Replay(event for chunk in chunks for event in reader.feed(chunk))
            reader.finish()
        rows = replay.rows(args.cutoff)
        if args.command == "replay":
            for row in rows:
                report = asdict(row)
                if row.source is None:
                    del report["source"]
                print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        elif args.command == "metrics":
            print(json.dumps(evaluate(rows, [row.score for row in rows])))
        else:
            model = Model()
            history = [train_step(model, rows, args.workers, parallel=args.parallel)
                       for _ in range(args.steps)]
            scores = [predict(model,row) for row in rows]
            print(json.dumps({"history":history,"weights":model.weights,
                              "squares":model.accumulation,
                              "evaluation":evaluate(rows,scores)}, allow_nan=False))
    except ValueError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
