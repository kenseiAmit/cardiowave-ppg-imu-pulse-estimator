"""CardioWave CLI for evaluating sample Troika PPG/IMU recordings."""

import argparse
from pathlib import Path
from cardiowave.pulse_estimator import AggregateErrorMetric, RunPulseRateAlgorithm


def main() -> None:
    parser = argparse.ArgumentParser(prog="cardiowave", description="CardioWave PPG+IMU Estimator CLI")
    parser.add_argument("--data", type=Path, default=Path("data/samples/DATA_01_TYPE01.mat"))
    parser.add_argument("--ref", type=Path, default=Path("data/samples/REF_01_TYPE01.mat"))
    args = parser.parse_args()

    errs, confs = RunPulseRateAlgorithm(str(args.data), str(args.ref))
    mae90 = AggregateErrorMetric(errs, confs)
    print(f"[CARDIOWAVE] {args.data.name} | windows={len(errs)} | MAE@100%={errs.mean():.2f} BPM | MAE@90%={mae90:.2f} BPM")


if __name__ == "__main__":
    main()
