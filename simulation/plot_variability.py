import pandas as pd #Might need to install pandas with pip install pandas
import matplotlib.pyplot as plt
import glob

files = glob.glob("simulation/accuracy_results_varying*.csv")
df = pd.concat([pd.read_csv(file) for file in files])

df = df[df["samples"] == 1000]

df["variability"] = df["experiment"].str.extract(r"(\d+)%").astype(int)

df = df.sort_values("variability")

plt.plot(df["variability"], df["accuracy"], marker="o")
plt.ylim(70, 100) #axis scaling
plt.xlabel("Device Variability (%)")
plt.ylabel("Classification Accuracy (%)")
plt.title("Crossbar Accuracy vs. Device Variability")
plt.xticks(df["variability"])
plt.grid(True)

plt.savefig("simulation/variability_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()