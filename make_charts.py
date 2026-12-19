import os

import matplotlib

matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("reports/figures", exist_ok=True)
results = pd.read_csv("reports/model_results.csv")

# Consistent order for the ablation, whatever order the CSV has
SET_ORDER = ["base", "base+weather", "base+weather+events"]
SET_LABELS = ["Base", "Base +\nweather", "Base + weather\n+ events"]

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

# ----------------------------------------------------------------------
# Figure 1 — Ablation: what does each feature group add?
# Left: Task A RMSE (lower is better). Right: Task B AUC (higher better).
# One line per model, so you can see weather/events move (or not move)
# every model the same way.
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

reg = results[results["task"] == "A_regression"]
for model, group in reg[reg["features"].isin(SET_ORDER)].groupby("model"):
    group = group.set_index("features").loc[SET_ORDER]
    axes[0].plot(SET_LABELS, group["rmse"], marker="o", label=model)
baseline_rmse = reg.loc[reg["model"] == "Baseline (mean)", "rmse"].iloc[0]
axes[0].axhline(baseline_rmse, color="grey", linestyle="--",
                label="Baseline (mean)")
axes[0].set_title("Task A: delay minutes (RMSE, lower is better)")
axes[0].set_ylabel("RMSE (minutes)")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

clf = results[results["task"] == "B_classification"]
for model, group in clf[clf["features"].isin(SET_ORDER)].groupby("model"):
    group = group.set_index("features").loc[SET_ORDER]
    axes[1].plot(SET_LABELS, group["roc_auc"], marker="o", label=model)
axes[1].axhline(0.5, color="grey", linestyle="--", label="Baseline (chance)")
axes[1].set_title("Task B: delay > 5 min (ROC AUC, higher is better)")
axes[1].set_ylabel("ROC AUC")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("reports/figures/ablation.png")
plt.close(fig)
print("Saved reports/figures/ablation.png")

# ----------------------------------------------------------------------
# Figure 2 — Model comparison on the full feature set, vs baseline.
# This is the "headline results" chart for the README.
# ----------------------------------------------------------------------
full_reg = reg[reg["features"].isin(["—", "base+weather+events"])]
full_clf = clf[clf["features"].isin(["—", "base+weather+events"])]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

bars = axes[0].bar(full_reg["model"], full_reg["rmse"], color="#4C72B0")
axes[0].set_title("Task A: RMSE by model (lower is better)")
axes[0].set_ylabel("RMSE (minutes)")
axes[0].tick_params(axis="x", rotation=20)
for bar, value in zip(bars, full_reg["rmse"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.05,
                 f"{value:.2f}", ha="center", fontsize=9)
axes[0].set_ylim(0, full_reg["rmse"].max() * 1.15)

bars = axes[1].bar(full_clf["model"], full_clf["roc_auc"], color="#55A868")
axes[1].set_title("Task B: ROC AUC by model (higher is better)")
axes[1].set_ylabel("ROC AUC")
axes[1].tick_params(axis="x", rotation=20)
for bar, value in zip(bars, full_clf["roc_auc"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                 f"{value:.3f}", ha="center", fontsize=9)
axes[1].set_ylim(0, 1.0)

fig.tight_layout()
fig.savefig("reports/figures/model_comparison.png")
plt.close(fig)
print("Saved reports/figures/model_comparison.png")

# ----------------------------------------------------------------------
# Figure 3 — Top 10 feature importances (full Random Forest, Task A).
# Caution to note in the README: Random Forest importance favours
# continuous features, so weather variables rank high partly by
# construction. Treat this as indicative, not proof.
# ----------------------------------------------------------------------
importances = pd.read_csv("reports/feature_importances.csv").head(10)

fig, ax = plt.subplots(figsize=(8, 5))
# Reverse so the most important feature sits at the top
ax.barh(importances["feature"][::-1], importances["importance"][::-1],
        color="#C44E52")
ax.set_title("Top 10 features — Random Forest, full feature set (Task A)")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig("reports/figures/feature_importances.png")
plt.close(fig)
print("Saved reports/figures/feature_importances.png")

print("\nDone. Send back the three PNGs (or a ZIP of reports/figures/) "
      "for verification.")
