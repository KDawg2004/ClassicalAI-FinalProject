#This file generates LTSpice schematics for a differential crossbar
#using the trained weights from the MNIST dataset and generate_corssbar_acs.

#Can be modified, generating one schematic per test sample, potentially 6,000 total, for digit 0-5.
import numpy as np
from pathlib import Path
import subprocess
import re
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

#Config
G_MAX = 0.001       #1 mS
R_BASE = 1 / G_MAX  #1000 ohms
V_SCALE = 0.1       #0.1 V maximum input

#load trained weights
W = np.load(TRAINING_DIR / "trained_weights.npy")

#reads the output values from the LTSpice log file and returns them as a list of floats
def parse_ltspice_outputs(log_file):
    text = Path(log_file).read_text(errors="replace")

    outputs = re.findall(
        #regex to find the output values in the log file, matching lines like "y1: ... = value"
        r"y\d+:\s*.*?=\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        text
    )

    if len(outputs) != 6:
        raise ValueError(f"Expected 6 outputs, found {len(outputs)}")

    return [float(value) for value in outputs]

LTSPICE_EXE = Path(
    r"C:\Users\quade\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
)

def run_ltspice(schematic):
    subprocess.run(
        [str(LTSPICE_EXE), "-b", "-Run", str(schematic)],
        check=True
    )

    log_file = Path(schematic).with_suffix(".log")

    if not log_file.exists():
        raise RuntimeError(f"LTspice log not found: {log_file}")

    return parse_ltspice_outputs(log_file)

if W.shape != (64, 6):
    raise ValueError(f"Expected weight shape (64, 6), got {W.shape}")

#normalize all weights using one global maximum
W_MAX = np.max(np.abs(W))

if W_MAX == 0:
    raise ValueError("All weights are zero")

W_NORMALIZED = W / W_MAX

print(f"Largest original weight: {W_MAX:.6f}")
print(f"Maximum conductance: {G_MAX} S")
print(f"Base resistance: {R_BASE} ohms")

correct = 0
total = 100

for sample_idx in range(total):
    input_voltages = (X_test[sample_idx] * V_SCALE).tolist()

    output_file = OUTPUT_DIR / f"test_sample_{sample_idx}.asc"

    generate_differential_crossbar(
        matrix=W_NORMALIZED.tolist(),
        voltages=input_voltages,
        base_resistance=R_BASE,
        output=output_file
    )

    outputs = run_ltspice(output_file)

    predicted_digit = int(np.argmax(outputs))
    actual_digit = int(y_test[sample_idx])

    if predicted_digit == actual_digit:
        correct += 1

    if (sample_idx + 1) % 100 == 0:
        print(f"Evaluated {sample_idx + 1}/{total} samples")

accuracy = correct / total * 100

print("\nTest Results")
print(f"Correct: {correct}/{total}")
print(f"Test Accuracy: {accuracy:.2f}%")