import pandas as pd

# load (tsv or csv)
path = "sent_fix.tsv"          # or your csv
if path.endswith(".tsv"):
    df = pd.read_csv(path, sep="\t", low_memory=False)
else:
    df = pd.read_csv(path, low_memory=False)

# (optional) keep only word fixations like you do in training
df = df[df["CURRENT_FIX_INTEREST_AREA_LABEL"].notna()]
df = df[df["CURRENT_FIX_INTEREST_AREA_LABEL"] != "."]

# pick scanpath identity columns
group_cols = ["list", "sentenceid", "trial"]               # minimal
# group_cols = ["list", "DATA_FILE", "sentenceid", "trial"]  # safer if needed

# scanpath lengths (number of fixations)
scanpath_len = df.groupby(group_cols).size()  # a Series indexed by the group key

longest = int(scanpath_len.max())
avg = float(scanpath_len.mean())

print("Number of scanpaths:", int(scanpath_len.shape[0]))
print("Longest scanpath (fixations):", longest)
print("Average scanpath (fixations):", avg)

# which one is the longest?
print("Longest scanpath key:", scanpath_len.idxmax())
