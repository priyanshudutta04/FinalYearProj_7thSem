import torch
from transformers import AutoTokenizer, AutoModel
from Bio import SeqIO
import pandas as pd
from tqdm import tqdm

tokenizer = AutoTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
model = AutoModel.from_pretrained("Rostlab/prot_bert")
model.eval()

sequences = []
ids = []

for record in SeqIO.parse("PD.fasta", "fasta"):
    seq = str(record.seq).replace(" ", "").upper()
    seq = " ".join(list(seq))
    sequences.append(seq)
    ids.append(record.id)

embeddings = []

for seq in tqdm(sequences):
    inputs = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    embeddings.append(emb)

df = pd.DataFrame(embeddings)
df.insert(0, "Protein_ID", ids)

df.to_csv("PD_ProtBERT_embeddings.csv", index=False)
print("Saved PD_ProtBERT_embeddings.csv")
