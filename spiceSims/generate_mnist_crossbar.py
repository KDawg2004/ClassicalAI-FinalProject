#This file generates LTSpice schematics for a differential crossbar
#using the trained weights from the MNIST dataset and generate_corssbar_acs.

#Can be modified, generating one schematic per test sample, potentially 6,000 total, for digit 0-5.
import numpy as np
from pathlib import Path
import csv
import subprocess
import re
import time
from training.toyDataSet import X, y, _load_and_downsample
from spiceSims.negativesIncluded.generate_corssbar_asc import (
    generate_differential_crossbar
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_DIR / "training"
OUTPUT_DIR = PROJECT_DIR / "spiceSims" / "LTSpiceFiles"

#samples
X_test, y_test = _load_and_downsample(train=False)

print(f"Test samples: {len(X_test)}")

#Toggle Config
G_MAX = 0.001       #1 mS
R_BASE = 1 / G_MAX  #1000 ohms
V_SCALE = 0.1       #0.1 V maximum input
MAX_ATTEMPTS = 3    #retries per sample if LTspice output is bad

#Non-idealities
VARIABILITY_LEVELS = [0.60]
TOTAL_SAMPLES = 1000
RANDOM_SEED = 42

#load trained weights
W = np.load(TRAINING_DIR / "trained_weights.npy")

#clean up generated files after parsing
def cleanup_simulation_files(schematic):
    for suffix in [".asc", ".log", ".net", ".raw", ".op.raw"]:
        file = Path(schematic).with_suffix(suffix)

        try:
            file.unlink(missing_ok=True)
        except PermissionError:
            print(f"Warning: Could not delete locked file {file.name}, skipping")

#delete leftovers from a previous run so we never read a stale or partial log
def remove_old_outputs(schematic):
    for suffix in [".log", ".raw", ".op.raw", ".net"]:
        Path(schematic).with_suffix(suffix).unlink(missing_ok=True)

#reads the output values from the LTSpice log file and returns them as a list of floats
def parse_ltspice_outputs(log_file):
    text = Path(log_file).read_text(errors="replace")

    outputs = re.findall(
        #regex to find the output values in the log file, matching lines like "y1: ... = value"
        r"y\d+:\s*.*?=\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        text
    )

    if len(outputs) != 6:
        tail = text[-800:] if text else "(log is empty)"
        raise ValueError(
            f"Expected 6 outputs, found {len(outputs)}\n"
            f"--- last part of {log_file} ---\n{tail}"
        )

    return [float(value) for value in outputs]

LTSPICE_EXE = Path(
    r"C:\Users\quade\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
)

#Runs LTspice in batch mode on the given schematic
#RETURNS: a list of 6 floats representing the output voltages
def run_ltspice(schematic):
    log_file = Path(schematic).with_suffix(".log")
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        remove_old_outputs(schematic)

        try:
            subprocess.run(
                [str(LTSPICE_EXE), "-b", "-Run", str(schematic)],
                check=True,
                timeout=30
            )
        except subprocess.TimeoutExpired as e:
            last_error = e
            print(f"  attempt {attempt}: LTspice timed out on {Path(schematic).name}")
            continue

        #give the file system a moment, the log can lag behind the process exit. Painful debug
        for _ in range(10):
            if log_file.exists() and log_file.stat().st_size > 0:
                break
            time.sleep(0.2)

        if not log_file.exists():
            last_error = RuntimeError(f"LTspice log not found: {log_file}")
            print(f"  attempt {attempt}: no log for {Path(schematic).name}")
            continue

        try:
            return parse_ltspice_outputs(log_file)
        except (ValueError, OSError) as e:
            last_error = e
            print(f"  attempt {attempt}: bad log for {Path(schematic).name}")
            time.sleep(0.5)

    raise RuntimeError(
        f"LTspice failed after {MAX_ATTEMPTS} attempts on {schematic}"
    ) from last_error

if W.shape != (64, 6):
    raise ValueError(f"Expected weight shape (64, 6), got {W.shape}")

#normalize all weights using one global maximum
W_MAX = np.max(np.abs(W))

if W_MAX == 0:
    raise ValueError("All weights are zero")

W_NORMALIZED = W / W_MAX

for variability in VARIABILITY_LEVELS:
    print(f"\nStarting {variability*100:.0f}% variability")
    rng = np.random.default_rng(RANDOM_SEED)

    W_VARIATION = W_NORMALIZED.copy()

    mask = W_VARIATION != 0

    epsilon = rng.normal(0, variability, size=W_VARIATION.shape)

    W_VARIATION[mask] *= (1 + epsilon[mask])

    #Weight debug
    print(f"Largest original weight: {W_MAX:.6f}")
    print(f"Maximum conductance: {G_MAX} S")
    print(f"Base resistance: {R_BASE} ohms")

    correct = 0
    total = TOTAL_SAMPLES #min(500, len(X_test))

    for sample_idx in range(total):
        input_voltages = (X_test[sample_idx] * V_SCALE).tolist()

        output_file = OUTPUT_DIR / f"test_sample_{sample_idx}.asc"

        generate_differential_crossbar(
            matrix=W_VARIATION.tolist(), #enable device variability
            voltages=input_voltages,
            base_resistance=R_BASE,
            output=output_file
        )

        outputs = run_ltspice(output_file)

        predicted_digit = int(np.argmax(outputs))
        actual_digit = int(y_test[sample_idx])

        if predicted_digit == actual_digit:
            correct += 1

        #turn this on for big runs so you don't leave thousands of files in OneDrive
        cleanup_simulation_files(output_file)

        if (sample_idx + 1) % 100 == 0:
            print(f"Evaluated {sample_idx + 1}/{total} samples")

    accuracy = correct / total * 100

    results_file = Path(f"simulation/accuracy_results_varying{variability*100:.0f}.csv")
    results_file.parent.mkdir(parents=True, exist_ok=True)

    write_header = not results_file.exists()

    with open(results_file, "a", newline="") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow(["experiment", "samples", "correct", "accuracy"])

        writer.writerow([f"varying {variability*100:.0f}%", total, correct, round(accuracy, 2)])

    print("\nTest Results")
    print(f"Correct: {correct}/{total}")
    print(f"Test Accuracy: {accuracy:.2f}%")