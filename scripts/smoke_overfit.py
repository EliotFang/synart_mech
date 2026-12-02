"""Memorize ONE record to test generation plumbing, never scientific accuracy."""
import argparse
import json
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from synart_mech.data import load_record
from synart_mech.inference import predict
from synart_mech.learning import load_model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    config = {
        "train_manifest": str(Path(args.manifest).resolve()), "output_dir": str(out),
        "device": "cpu", "precision": "fp32", "seed": 2026, "epochs": args.steps,
        "max_records": 1, "max_steps": args.steps, "batch_size": 1, "accumulation_steps": 1,
        "data_workers": 0, "cpu_threads": 2, "save_every_steps": args.steps,
        "learning_rate": 0.003, "weight_decay": 0.0,
        "model": {"d_model": 32, "heads": 4, "token_layers": 1, "atom_layers": 1,
                  "fusion_layers": 1, "decoder_layers": 1, "scorer_layers": 1,
                  "ff_multiplier": 2, "dropout": 0.0, "max_event_edits": 8},
    }
    started = time.perf_counter()
    train(config)
    model, _ = load_model(out / "last.pt", "cpu")
    record = load_record(args.manifest, 0)
    # Deliberately do not pass target arrays, events, or target conditions to predict.
    result = predict(model, {"source": record["source"], "condition": record["condition"]},
                     beam_width=5, center_top_k=12, max_edits=6, edit_beam=12)
    import numpy as np
    matches = [i + 1 for i, item in enumerate(result["candidates"])
               if np.array_equal(np.asarray(item["state"]["be"]), record["target_be"])]
    report = {"scope": "single training record memorization; NOT held-out prediction accuracy",
              "optimizer_steps": args.steps, "candidate_count": len(result["candidates"]),
              "target_be_match_ranks": matches, "elapsed_seconds": time.perf_counter() - started,
              "prediction": result}
    (out / "generation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "prediction"}))


if __name__ == "__main__":
    main()
