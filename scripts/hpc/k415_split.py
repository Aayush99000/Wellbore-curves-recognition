import json, os, csv, sys, numpy as np
csv.field_size_limit(sys.maxsize)
K = "/scratch/katoch.aa/rogii_k415"; old = json.load(open("/scratch/katoch.aa/rogii_m/data/eval_wells.json"))
with open("/scratch/katoch.aa/rogii_m/data/train_curves_b12.csv", newline="") as f:
    r = csv.reader(f); h = next(r); j = h.index("id"); ids = [row[j] for row in r]
o = set(old["tune"]) | set(old["hold"])
new = sorted(set(ids) - o)
rng = np.random.default_rng(0); new = [new[i] for i in rng.permutation(len(new))]
hold_new, tune_new = new[:80], new[80:]
rep = {"hold_old40": old["hold"], "hold_new80": hold_new, "tune_old68": old["tune"]}
json.dump({"tune": old["tune"] + tune_new, "hold": old["hold"] + hold_new, "report": rep}, open(f"{K}/data_big/eval_wells.json", "w"))
json.dump({"tune": old["tune"], "hold": old["hold"] + hold_new, "report": rep}, open(f"{K}/data_small/eval_wells.json", "w"))
json.dump({"tune": old["tune"] + old["hold"] + new, "hold": []}, open(f"{K}/data/eval_wells.json", "w"))
have = set(f[:-4] for f in os.listdir(f"{K}/data/train_images_b12"))
need = [w for w in ids if w not in have]
open(f"{K}/fetch_names.txt", "w").write("".join(f"train_images_b12/{w}.tif\n" for w in need))
print(len(ids), "b12 wells;", len(o), "old;", len(new), "new (hold", len(hold_new), "tune", len(tune_new), ");", len(need), "images to fetch")
