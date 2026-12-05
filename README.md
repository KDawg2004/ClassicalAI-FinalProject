# ClassicalAI-FinalProject
## Neuromorphic Crossbar Array Simulation

Our group is investigating neural network inference using a resistor based differential crossbar array simulated in LTspice. A trained neural networks weights are mapped to conductance values in the crossbar, allowing analog vector matrix multiplication to perform classification on digits 0-5.

The project currently implements an ideal crossbar, and is being extended to investigate non-ideal device and circuit behavior.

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
- Initial 100-sample SPICE test accuracy: 94%
- Ideal SPICE output currents verified against analytical Python calculations
- Out of 6,031 unseen images the digital networks infrence was:
Accuracy by digit:
0: 97.65%
1: 97.97%
2: 91.76%
3: 87.52%
4: 95.82%
5: 88.57%

The 100 sample test result is preliminary. Full test dataset evaluation is planned.

## Planned Non-Ideal Behavior Experiments
- Parasitic resistance in crossbar interconnects
- Device resistance variability
- Accuracy degradation under different non-ideal conditions
- Automated simulation trials and statistical accuracy comparisons

## Project Structure
- `training/`: MNIST dataset loading, preprocessing, neural network training, and exported weights
- `spiceSims/`: Python scripts for generating differential crossbar schematics
- `spiceSims/LTSpiceFiles/`: Generated LTspice schematics and simulation outputs
- `simulation/`: Simulation related project files

## Requirements
- Python
- NumPy
- PyTorch
- Torchvision
- Pillow
- LTspice

