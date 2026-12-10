#This file generates LTSpice schematics for a differential crossbar
#using the trained weights from the MNIST dataset and generate_corssbar_acs.

#Can be modified, generating one schematic per test sample, potentially 6,000 total, for digit 0-5.
import numpy as np
from pathlib import Path
import csv
import os
import subprocess
import sys
import re
import time
from training.toyDataSet import _load_and_downsample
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
MAX_ATTEMPTS = 3    #retries per sample if LTspice output is bad

#Non-idealities
EXPERIMENT = "Parasitic Wires"
WIRE_RESISTANCES = (0.25, 0.5, 1.0, 2.0)  # ohms per segment

#load trained weights
W = np.load(TRAINING_DIR / "trained_weights.npy")

# add_wire_resistance modifies the schematic to add parasitic wire resistances to the crossbar.
# takes the schematic file, the number of rows and columns in the crossbar, and the resistance value to add.
def add_wire_resistance(schematic, rows, cols, resistance):
    # reads the schematic file
    lines = schematic.read_text().splitlines()
    # for each line in the schematic, look for weight resistors and modify their connections to include the wire resistance
    for index, line in enumerate(lines):
        # Only weight-resistor pins move. The source and sensor pins stay put.
        if not line.startswith("SYMBOL res "):
            continue
        match = re.fullmatch(r"SYMATTR InstName R(\d+)_(\d+)([PN])", lines[index + 1])
        if match is None:
            raise ValueError(f"Unexpected weight resistor: {lines[index + 1]}")
        #pulls out the row, column, and sign (P or N) from the resistor's instance name
        row, col, sign = match.groups()
        #negative and positive weight difference
        tap = 2 * int(col) - (sign == "P")
        branch = "pos" if sign == "P" else "neg"
        # modifies the schematic lines to include the wire resistance in the connections for this weight resistor
        lines[index + 3] = lines[index + 3].rsplit(" ", 1)[0] + f" row{row}_{tap}"
        lines[index + 4] = lines[index + 4].rsplit(" ", 1)[0] + f" col{col}_{branch}_{row}"
    # create a list of all the rails (rows and columns) and their corresponding number of taps (connections)
    rails = [(f"row{i}", 2 * cols) for i in range(1, rows + 1)]
    rails += [(f"col{j}_{sign}", rows) for j in range(1, cols + 1) for sign in ("pos", "neg")]
    wire_top = 480 + max(rows, cols * 2) * 176 + cols * 32
    # adds the wire resistance measurements to the schematic for each rail, calculating the voltage drops across the wire segments and adding measurement commands to the schematic
    for index, (rail, taps) in enumerate(rails):
        x = 64 + (index % 8) * 650
        y = wire_top + (index // 8) * (max(rows, 2 * cols) + 2) * 32
        previous = rail
        terms = []
        # adds a series of nodes and resistors to the schematic for each tap in the rail, calculating the voltage drop across each segment and adding it to the measurement terms
        for tap in range(1, taps + 1):
            node = f"{rail}_{tap}"
            # adds a resistor to the schematic between the previous node and the current node, with the specified resistance value
            lines.append(f"TEXT {x} {y} Left 2 !RW_{node} {previous} {node} {resistance:g}")
            drop = f"V({previous},{node})"
            terms.append(f"{drop}*{drop}")
            previous = node
            y += 32
        lines.append(f"TEXT {x} {y} Left 2 !.meas OP p_{rail} PARAM ({'+'.join(terms)})/{resistance:g}")
    # save the file
    lines[1] = f"SHEET 1 {max(5400, 640 + cols * 400)} {y + 128}"
    schematic.write_text("\n".join(lines) + "\n", encoding="utf-8")


#clean up generated files after parsing
def cleanup_simulation_files(schematic):
    for suffix in [".asc", ".log", ".net", ".raw", ".op.raw", ".db"]:
        file = Path(schematic).with_suffix(suffix)
        file.unlink(missing_ok=True)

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

    measurements = re.findall(
        r"^\s*(p_(?:row\d+|col\d+_(?:pos|neg))):.*=\s*(\S+)", text, re.MULTILINE | re.IGNORECASE
    )
    powers = {name.lower(): float(value) for name, value in measurements}
    expected = {f"p_row{i}" for i in range(1, 65)}
    expected.update(f"p_col{j}_{sign}" for j in range(1, 7) for sign in ("pos", "neg"))
    if powers.keys() != expected or any(not np.isfinite(power) or power < 0 for power in powers.values()):
        raise ValueError("Missing or invalid wire-power measurements")
    return [float(value) for value in outputs], sum(powers.values())

LTSPICE_EXE = os.environ.get("LTSPICE_EXE",
    r"C:\Users\quade\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
)

def ltspice_command(schematic):
    executable = Path(LTSPICE_EXE)
    # LTspice 26 for macOS bundles the Windows engine. Launch it directly
    # when available because the outer app launcher can stall in batch mode.
    if sys.platform == "darwin" and executable.parent.name == "MacOS":
        wine = executable.parent.parent / "SharedSupport" / "ltspice" / "bin" / "wine"
        if wine.is_file():
            return [
                str(wine), "--enable-alt-loader=macdrv", "--wait-children",
                "--bottle=default", "--workdir", "C:/Program Files/ADI/LTspice",
                "LTspice.exe", "-b", "-run", "Z:" + str(Path(schematic).resolve()),
            ]
    return [LTSPICE_EXE, "-b", "-Run", str(schematic)]


#Runs LTspice in batch mode on the given schematic
#Returns six classifier outputs and total wire power in watts.
def run_ltspice(schematic):
    log_file = Path(schematic).with_suffix(".log")
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        remove_old_outputs(schematic)

        try:
            subprocess.run(
                ltspice_command(schematic),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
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

#Weight debug
print(f"Largest original weight: {W_MAX:.6f}")
print(f"Maximum conductance: {G_MAX} S")
print(f"Base resistance: {R_BASE} ohms")

total = min(500, len(X_test))
results_file = PROJECT_DIR / "simulation" / "accuracy_results_parasitic_wires.csv"
results_file.parent.mkdir(parents=True, exist_ok=True)

for resistance in WIRE_RESISTANCES:
    correct = 0
    total_wire_power = 0.0
    for sample_idx in range(total):
        input_voltages = (X_test[sample_idx] * V_SCALE).tolist()

        output_file = OUTPUT_DIR / f"test_sample_wire_{sample_idx}.asc"

        generate_differential_crossbar(
            matrix=W_NORMALIZED.tolist(),
            voltages=input_voltages,
            base_resistance=R_BASE,
            output=output_file
        )

        add_wire_resistance(output_file, *W_NORMALIZED.shape, resistance)
        outputs, wire_power = run_ltspice(output_file)
        total_wire_power += wire_power

        predicted_digit = int(np.argmax(outputs))
        actual_digit = int(y_test[sample_idx])

        if predicted_digit == actual_digit:
            correct += 1

        #turn this on for big runs so you don't leave thousands of files in OneDrive
        cleanup_simulation_files(output_file)

        if (sample_idx + 1) % 100 == 0:
            print(f"{EXPERIMENT} ({resistance:g} ohms): evaluated {sample_idx + 1}/{total} samples")

    accuracy = correct / total * 100
    mean_wire_power = total_wire_power / total
    write_header = not results_file.exists()
    with results_file.open("a", newline="") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow(["experiment", "wire_resistance_ohms", "samples", "correct",
                             "accuracy", "mean_wire_power_watts"])
        writer.writerow([EXPERIMENT, resistance, total, correct, round(accuracy, 2), mean_wire_power])

    print(f"\n{EXPERIMENT} — {resistance:g} ohms per segment")
    print(f"Correct: {correct}/{total}")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Mean wire power: {mean_wire_power:.6g} W")
