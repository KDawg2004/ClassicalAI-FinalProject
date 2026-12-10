# Neuromorphic Crossbar Array Simulation
## CS 441/541 Classical AI - Final Project
Christopher Gowdy, Felipe Sanchez, Grant Conklin, Kaevin Barta, and Keita Bacon

## Purpose
This project investigates neural network inference using a resistor based differential crossbar array simulated in LTspice. A trained neural network's weights are mapped to conductance values in the crossbar, allowing analog vector matrix multiplication to perform classification on digits 0-5.

The project implements an ideal crossbar, and is then extended to investigate non-idealities of device variability and parasitic wire resistance.

## Repository Structure
```text
├── mnist_data/                            # Raw MNIST dataset files
├── simulation/                            # Simulation outputs and accuracy benchmarks (.csv)
├── spiceSims/                             # SPICE circuit simulation files
│   ├── LTSpiceFiles/                      # Generated LTspice schematics (.asc) and databases (.db) per digit
│   ├── negativesIncluded/                 # Crossbar generator scripts supporting negative weights
│   ├── positiveOnly/                      # Crossbar generator scripts restricted to positive-only weights
│   ├── generate_mnist_crossbar.py         # Main script to map MNIST weights to crossbar arrays
│   ├── generate_mnist_parasitic_wires.py  # Adds wire parasitics/resistance modeling to circuits[cite: 2]
│   └── Notes.txt                          # Circuit design notes and simulation parameters
├── training/                              # Neural network training and weight extraction
│   ├── toyDataset.py                      # Dataset loader and preprocessing
│   ├── train_net.py                       # Neural network training script
│   └── trained_weights.npy                # Exported weight matrices
├── .gitignore
├── LICENSE
└── README.md
```


## Dataset
- MNIST handwritten digit dataset
- Classification of digits 0 through 5 (six classes)
- Images downsampled from 28×28 to 8×8 pixels using Lanczos resampling
- 64 input features per image
- Pixel values normalized to the range [0, 1]
- 200 training samples per class (1,200 total)
- Separate MNIST test dataset for evaluating generalization

## Neural Network Training
- One layer linear classifier
- 64 input features and 6 output classes
- No bias term
- PyTorch implementation
- Stochastic Gradient Descent (SGD)
- Learning rate: 0.1
- Training duration: 2,000 epochs
- Cross-entropy loss
- Trained weights exported to a NumPy array for crossbar mapping

## Crossbar Mapping
- Differential resistor crossbar with positive and negative conductance branches
- Positive and negative neural network weights mapped to separate branches
- Global weight normalization used to map weights to conductances
- Maximum conductance: 1 mS
- Base resistance: 1 kΩ
- Input voltage scaling: 0.1 V maximum
- Output classification determined by the largest differential output current

## SPICE Simulation
- LTspice schematic generation using Python
- Individual input samples converted to crossbar input voltages
- Batch-mode LTspice execution through Python
- Output currents extracted automatically from simulation log files
- Differential outputs parsed and used to predict the input digit
- Classification accuracy calculated automatically across test samples

## Current Results
- Digital Training accuracy: approximately 92%
- Digital Test accuracy: 93.37%
- 500-sample SPICE test accuracy: 92%
Test Results
Correct: 460/500
Test Accuracy: 92.00%
- Ideal SPICE output currents verified against analytical Python calculations
- Out of 6,031 unseen images the digital networks infrence was:
Accuracy by digit:
0: 97.65%
1: 97.97%
2: 91.76%
3: 87.52%
4: 95.82%
5: 88.57%

## Planned Non-Ideal Behavior Experiments
- Parasitic resistance in crossbar interconnects
- Device resistance variability
- Accuracy degradation under different non-ideal conditions
- Automated simulation trials and statistical accuracy comparisons

## Device Variability
Small device level mismatches can have a big impact on the networks weights. So to model and test this behavoir, we draw a small value using Normal distobution based on the standard devation. Then add the drawn number to 1 and multiply it by the ideal conductance. This gives us a non-ideal mapping.
```python
rng = np.random.default_rng(42)

variability = 0.10  # 10% 

epsilon = rng.normal(0, variability)

actual_conductance = ideal_conductance * (1 + epsilon)
```

## Project Structure
- `training/`: MNIST dataset loading, preprocessing, neural network training, and exported weights
- `spiceSims/`: Python scripts for generating differential crossbar schematics, and implemetaion of non-ideal behavoir.
- `spiceSims/LTSpiceFiles/`: Generated LTspice schematics and simulation outputs
- `simulation/`: Simulation related project files

## Requirements
- Python
- NumPy
- PyTorch
- Torchvision
- Pillow
- LTspice

