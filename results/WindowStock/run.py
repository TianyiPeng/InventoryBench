"""Supply WindowStock to the unchanged InventoryBench runner and scorer."""
import argparse
from pathlib import Path
import csv
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval",type=Path,default=Path("eval"))
    p.add_argument("--benchmark",type=Path,default=Path("benchmark"))
    p.add_argument("--out",type=Path,default=Path("WindowStock"))
    args=p.parse_args()
    sys.path.insert(0,str(args.eval.resolve()))
    import run_baseline_policy as runner
    from policy import WindowStock
    runner.ExamplePolicy=WindowStock
    targets=list(args.benchmark.rglob("train.csv"))
    if len(targets)!=1320:
        raise ValueError("The full released benchmark is required")
    dest=args.out/"results"
    if dest.exists() and any(dest.rglob("results.csv")):
        raise ValueError("Use an empty results directory")
    runner.run_all_instances(args.benchmark,dest)
    decisions=0
    for source in targets:
        name=source.parent.relative_to(args.benchmark)
        with (dest/name/"results.csv").open() as f:
            rows=list(csv.DictReader(f))
        count=47 if name.parts[0]=="real_trajectory" else 50
        assert len(rows)==count
        for j,row in enumerate(rows):
            assert int(row["period"])==j+1 and int(row["order_quantity"])>=0
        decisions+=len(rows)
    assert decisions==64200
    print("Verified 1,320 decision tables and 64,200 orders",flush=True)
    subprocess.run([sys.executable,str(args.eval/"evaluate_results.py"),
                    "--benchmark-dir",str(args.benchmark),"--submission-dir",str(args.out)],check=True)

if __name__=="__main__":main()
