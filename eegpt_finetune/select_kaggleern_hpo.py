import argparse
import json
import re
from pathlib import Path

NAME = re.compile(r"_bs(\d+)_lr([^_]+)_wd([^_]+)_freeze(\d)$")
BS = [128, 64, 32]
LR = [1e-3, 4e-4, 1e-4]
WD = [1e-2, 1e-3]


def grid_index(values, x):
    return values.index(x) if x in values else len(values)


def best_epoch(run_dir):
    rows = []
    for f in run_dir.glob("epoch_*_valid.json"):
        e = int(f.stem.split("_")[1])
        v = json.loads(f.read_text())["metrics"]["balanced_accuracy"]
        tf = run_dir / f"epoch_{e}_test.json"
        t = json.loads(tf.read_text())["metrics"]["balanced_accuracy"] if tf.exists() else float("nan")
        rows.append((e, v, t))
    best = None
    for e, v, t in sorted(rows):
        if best is None or v > best[1]:
            best = (e, v, t)
    return len(rows), best


def main():
    ap = argparse.ArgumentParser(description="Pick the KaggleERN LOSO config from the EEGPT grid search.")
    ap.add_argument("--output_dir", default="output")
    ap.add_argument("--task_name", default="EEGPT_KaggleERN_fixslice")
    ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()

    runs = []
    for d in sorted(Path(a.output_dir).glob(f"{a.task_name}_bs*")):
        m = NAME.search(d.name)
        if not d.is_dir() or not m or m.group(4) != "0":
            continue
        n, best = best_epoch(d)
        if best is None:
            continue
        bs, lr, wd = int(m.group(1)), float(m.group(2)), float(m.group(3))
        runs.append({"bs": bs, "lr": lr, "wd": wd, "n": n, "epoch": best[0], "val": best[1], "test": best[2]})
    if not runs:
        raise SystemExit(f"No finished runs named {a.task_name}_bs* under {a.output_dir}")
    runs.sort(key=lambda r: (grid_index(BS, r["bs"]), grid_index(LR, r["lr"]), grid_index(WD, r["wd"])))

    pick = runs[0]
    for r in runs[1:]:
        if r["val"] > pick["val"]:
            pick = r
    ties = [r for r in runs if r["val"] == pick["val"]]

    lines = [f"EEGPT KaggleERN grid search ({a.task_name}): {len(runs)} of 18 configs found, full fine-tuning",
             f"{'':2}{'bs':>4} {'lr':>8} {'wd':>7} {'epochs':>6} {'best_ep':>7} {'val_bAcc':>9} {'test_bAcc':>9}"]
    for r in runs:
        mark = "*" if r is pick else " "
        lines.append(f"{mark:2}{r['bs']:>4} {r['lr']:>8g} {r['wd']:>7g} {r['n']:>6} {r['epoch']:>7} {r['val']:>9.4f} {r['test']:>9.4f}")
    if len(runs) != 18:
        lines.append(f"WARNING: expected 18 configs, found {len(runs)}. Do not use the pick until all 18 are done.")
    short = [r for r in runs if r["n"] < a.epochs]
    for r in short:
        lines.append(f"WARNING: bs={r['bs']} lr={r['lr']:g} wd={r['wd']:g} has {r['n']} of {a.epochs} epochs.")
    if len(ties) > 1:
        lines.append("NOTE: tie on validation bAcc; picked the first in grid order: "
                     + ", ".join(f"bs={r['bs']} lr={r['lr']:g} wd={r['wd']:g}" for r in ties))
    lines += ["",
              f"Selected (highest validation bAcc, test not used): bs={pick['bs']} lr={pick['lr']:g} wd={pick['wd']:g}, "
              f"val_bAcc {pick['val']:.4f} at epoch {pick['epoch']}",
              "Put these three lines into scripts/review-finetune-KaggleERN-LOSO.sh:",
              f"lr={pick['lr']:g}", f"wd={pick['wd']:g}", f"bs={pick['bs']}"]
    text = "\n".join(lines)
    print(text)
    out = Path(a.output_dir) / f"{a.task_name}_selection.txt"
    out.write_text(text + "\n")
    print(f"\n(saved to {out})")


if __name__ == "__main__":
    main()
