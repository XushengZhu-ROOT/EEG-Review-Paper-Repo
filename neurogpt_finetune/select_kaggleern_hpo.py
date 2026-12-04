import argparse
import json
import re
from pathlib import Path

NAME = re.compile(r"^hpo_exp(\d+)_lr([^_]+)_wd([^_]+)_bs(\d+)$")


def main():
    ap = argparse.ArgumentParser(description="Pick the KaggleERN LOSO config from the NeuroGPT search.")
    ap.add_argument("--results_dir", default="results/KaggleERN_fixslice")
    ap.add_argument("--steps", type=int, default=10000)
    a = ap.parse_args()

    runs, missing = [], []
    for d in sorted(Path(a.results_dir).iterdir()):
        m = NAME.match(d.name)
        if not d.is_dir() or not m:
            continue
        js = sorted(d.glob("*_neurogpt.json"))
        if not js:
            missing.append(d.name)
            continue
        j = json.loads(js[-1].read_text())
        hp = j.get("hyperparams", {})
        runs.append({
            "exp": int(m.group(1)),
            "lr": float(hp.get("learning_rate", m.group(2))),
            "wd": float(hp.get("weight_decay", m.group(3))),
            "bs": int(hp.get("per_device_training_batch_size", m.group(4))),
            "steps": hp.get("training_steps"),
            "best_step": j.get("best_step"),
            "val": j["val_balanced_accuracy"],
            "test": j["test_balanced_accuracy"],
        })
    if not runs:
        raise SystemExit(f"No finished runs (hpo_exp*/*_neurogpt.json) under {a.results_dir}")
    runs.sort(key=lambda r: r["exp"])

    pick = runs[0]
    for r in runs[1:]:
        if r["val"] > pick["val"]:
            pick = r
    ties = [r for r in runs if r["val"] == pick["val"]]

    lines = [f"NeuroGPT KaggleERN search ({a.results_dir}): {len(runs)} of 18 configs finished, full fine-tuning",
             f"{'':2}{'exp':>3} {'bs':>3} {'lr':>8} {'wd':>5} {'best_step':>9} {'val_bAcc':>9} {'test_bAcc':>9}"]
    for r in runs:
        mark = "*" if r is pick else " "
        lines.append(f"{mark:2}{r['exp']:>3} {r['bs']:>3} {r['lr']:>8g} {r['wd']:>5g} {str(r['best_step']):>9} {r['val']:>9.4f} {r['test']:>9.4f}")
    if len(runs) != 18:
        lines.append(f"WARNING: expected 18 configs, found {len(runs)}. Do not use the pick until all 18 are done.")
    if missing:
        lines.append("WARNING: no result json (unfinished?): " + ", ".join(missing))
    odd = [r for r in runs if r["steps"] is not None and int(r["steps"]) != a.steps]
    for r in odd:
        lines.append(f"WARNING: exp {r['exp']} ran {r['steps']} steps, expected {a.steps}.")
    if len(ties) > 1:
        lines.append("NOTE: tie on validation bAcc; picked the lowest exp number: "
                     + ", ".join(f"exp {r['exp']}" for r in ties))
    lines += ["",
              f"Selected (highest validation bAcc, test not used): exp {pick['exp']}, bs={pick['bs']} "
              f"lr={pick['lr']:g} wd={pick['wd']:g}, val_bAcc {pick['val']:.4f} at step {pick['best_step']}",
              "Put these three lines into scripts/review-finetune-KaggleERN-LOSO.sh:",
              f"lr={pick['lr']:g}", f"wd={pick['wd']:g}", f"bs={pick['bs']}"]
    text = "\n".join(lines)
    print(text)
    out = Path(a.results_dir) / "selection.txt"
    out.write_text(text + "\n")
    print(f"\n(saved to {out})")


if __name__ == "__main__":
    main()
