"""Notebook Cell 5: display and save results."""

print("=" * 90)
print("Phase 0 in silico v5_twolayer [internal model metrics]")
print("=" * 90)

summary = rdf_v5.groupby("model")[["s", "pv", "f", "na"]].mean()
summary.columns = ["Sensitivity", "PPV", "F1", "Alerts/10k/yr"]
summary[["Sensitivity", "PPV", "F1"]] *= 100
print(summary.round(1).to_string())

rdf_v5.to_csv("results_v5_twolayer.csv", index=False, encoding="utf-8-sig")
df_noise_v5.to_csv("results_v5_noise.csv", index=False, encoding="utf-8-sig")
print("CSV saved: results_v5_twolayer.csv / results_v5_noise.csv")

