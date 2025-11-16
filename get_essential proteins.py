import pandas as pd
import networkx as nx
from sklearn.preprocessing import MinMaxScaler

# ==============================
# CONFIG
# ==============================
INTERACTIONS_FILE = "string_interactions.tsv"          # STRING reciprocal edges TSV
ENRICH_FILE = "string_functional_annotations.tsv"      # STRING functional annotations
OUTPUT_FILE = "essential_proteins.csv"

# ==============================
# STEP 1 — LOAD INTERACTIONS
# ==============================
print("\n[1] Loading STRING PPI network...")

ppi = pd.read_csv(INTERACTIONS_FILE, sep="\t")

# Expecting first 2 columns = proteins
protein1 = ppi.columns[0]
protein2 = ppi.columns[1]

G = nx.from_pandas_edgelist(ppi, protein1, protein2)
print(f"Loaded PPI with {G.number_of_nodes()} proteins, {G.number_of_edges()} edges.")

# ==============================
# STEP 2 — CENTRALITY MEASURES
# ==============================
print("\n[2] Computing network centrality...")

deg = dict(G.degree())
bet = nx.betweenness_centrality(G)
clo = nx.closeness_centrality(G)

centrality = pd.DataFrame({
    "Protein": list(deg.keys()),
    "Degree": list(deg.values()),
    "Betweenness": [bet[p] for p in deg],
    "Closeness": [clo[p] for p in deg]
})

print("Centrality computed.")

# ==============================
# STEP 3 — PD PATHWAY ENRICHMENT (FIXED FOR YOUR FILE)
# ==============================
print("\n[3] Loading functional enrichment...")

enrich = pd.read_csv(ENRICH_FILE, sep="\t")

# YOUR enrichment file columns:
# #node | identifier | category | term ID | term description

if "#node" not in enrich.columns:
    raise ValueError("Enrichment file must contain column '#node'")

if "term description" not in enrich.columns:
    raise ValueError("Enrichment file must contain 'term description'")

# PD-related keywords
keywords = "parkinson|mitochond|dopamine|neurodeg|autophagy|lysosome|oxidative"

pd_related = enrich[
    enrich["term description"].str.contains(keywords, case=False, na=False)
]

pd_genes = set(pd_related["#node"].unique())
print(f"Found {len(pd_genes)} PD-related proteins.")

# Add PD pathway flag
centrality["PD_Pathway_Hit"] = centrality["Protein"].apply(
    lambda x: 1 if x in pd_genes else 0
)

# ==============================
# STEP 4 — ESSENTIALITY SCORE
# ==============================
print("\n[4] Calculating essentiality score...")

# Normalize centrality values
scaler = MinMaxScaler()
centrality[["Degree_N", "Betweenness_N", "Closeness_N"]] = scaler.fit_transform(
    centrality[["Degree", "Betweenness", "Closeness"]]
)

# Weighted score
centrality["EssentialityScore"] = (
    0.45 * centrality["Degree_N"] +
    0.25 * centrality["Betweenness_N"] +
    0.2 * centrality["Closeness_N"] +
    0.1 * centrality["PD_Pathway_Hit"]
)

# Top 20% = essential
threshold = centrality["EssentialityScore"].quantile(0.80)
centrality["Label"] = (centrality["EssentialityScore"] >= threshold).astype(int)

print(f"Essentiality threshold: {threshold:.3f}")
print(f"Essential proteins detected: {centrality['Label'].sum()}")

# ==============================
# STEP 5 — SAVE RESULTS
# ==============================
centrality.sort_values("EssentialityScore", ascending=False).to_csv(OUTPUT_FILE, index=False)

print(f"\n✔ Saved essentiality results to {OUTPUT_FILE}")
print("Done.\n")

