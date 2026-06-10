"""
FiRA Judgement Aggregation Starter Code
Dosen: Zico Pratama Putra
Kelompok: [Isi nama anggota kelompok]
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import json

def load_raw_judgements(file_path: str) -> pd.DataFrame:
    """Load raw FiRA judgements"""
    df = pd.read_csv(file_path, sep='\t')
    print(f"Loaded {len(df)} raw judgements")
    print("Columns:", df.columns.tolist())
    print(df.head())
    return df

def simple_majority_vote(group):
    """Baseline: Simple majority vote"""
    votes = group['judgement'].value_counts()
    return votes.idxmax()

def advanced_aggregation(group):
    """
    TODO: Implementasikan strategi agregasi yang lebih baik di sini
    Ide yang bisa dicoba:
    1. Weighted voting berdasarkan confidence annotator
    2. Remove low-confidence judgements
    3. Gunakan median + threshold
    4. Pertimbangkan agreement antar annotator
    """
    scores = group['judgement'].astype(float).values
    
    # Contoh sederhana (bisa diganti)
    if len(scores) >= 3 and np.std(scores) > 1.0:
        # Jika ada disagreement tinggi, gunakan median
        final_score = np.median(scores)
    else:
        final_score = np.mean(scores)
    
    return round(final_score)

def aggregate_judgements(df: pd.DataFrame, method='advanced') -> pd.DataFrame:
    """Main aggregation function"""
    grouped = df.groupby(['query_id', 'doc_id'])
    
    aggregated = []
    for (qid, did), group in grouped:
        if method == 'majority':
            score = simple_majority_vote(group)
        else:
            score = advanced_aggregation(group)
            
        aggregated.append({
            'query_id': int(qid),
            'doc_id': str(did),
            'score': int(score),
            'num_judgements': len(group),
            'std_score': float(np.std(group['judgement']))
        })
    
    result_df = pd.DataFrame(aggregated)
    print(f"Aggregated into {len(result_df)} unique query-doc pairs")
    return result_df

def save_qrels(aggregated_df: pd.DataFrame, output_path: str):
    """Save in TREC qrels format"""
    with open(output_path, 'w') as f:
        for _, row in aggregated_df.iterrows():
            f.write(f"{row['query_id']} 0 {row['doc_id']} {row['score']}\n")
    print(f"Qrels saved to {output_path}")

# ====================== MAIN ======================
if __name__ == "__main__":
    df = load_raw_judgements("data/fira_raw_judgements.tsv")
    
    agg_df = aggregate_judgements(df, method='advanced')
    
    save_qrels(agg_df, "data/fira_aggregated.qrels")
    
    print("\n=== Aggregation Statistics ===")
    print(agg_df['score'].value_counts().sort_index())