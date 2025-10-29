"""
Task 5 Simplified: Simulate cross-lingual using monolingual data with separate vocabularies
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from collections import defaultdict

from data_processing import prepare_dataset
from main_implementation import BM25Vectorizer
from evaluation import print_results, save_results_to_file, compute_ndcg_at_k, compute_mrr_at_k, compute_recall_at_k


# ==================== CROSS-LINGUAL MODELS ====================

class CrossLingualTranslationMatrix(nn.Module):
    """
    Cross-lingual translation matrix: T = A^T B
    A: (vocab_size_source, rank) - source language (query) embeddings
    B: (vocab_size_target, rank) - target language (corpus) embeddings
    """
    def __init__(self, vocab_size_source: int, vocab_size_target: int, rank: int = 100):
        super().__init__()
        self.vocab_size_source = vocab_size_source
        self.vocab_size_target = vocab_size_target
        self.rank = rank
        
        # Two separate embedding matrices
        self.A = nn.Parameter(torch.randn(vocab_size_source, rank) * 0.01)
        self.B = nn.Parameter(torch.randn(vocab_size_target, rank) * 0.01)
        
    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity: q^T T x where T = A^T B
        """
        q_embed = torch.matmul(q, self.A)  # (batch_size, rank)
        x_embed = torch.matmul(x, self.B)  # (num_docs, rank)
        
        if q.shape[0] == x.shape[0]:
            sim = (q_embed * x_embed).sum(dim=-1)
        else:
            sim = torch.matmul(q_embed, x_embed.T)
        
        return sim


class CrossLingualDataset(Dataset):
    """Dataset for cross-lingual IR with triplet sampling"""
    def __init__(self, query_vectors, corpus_vectors, relevance_labels, 
                 query_ids, corpus_ids):
        self.query_vectors = query_vectors
        self.corpus_vectors = corpus_vectors
        self.relevance_labels = relevance_labels
        self.query_ids = query_ids
        self.corpus_ids = corpus_ids
        
    def __len__(self):
        return len(self.query_ids)
    
    def __getitem__(self, idx):
        query_vec = self.query_vectors[idx]
        query_id = self.query_ids[idx]
        
        # Get positive document
        relevant_docs = self.relevance_labels.get(query_id, [])
        if not relevant_docs:
            pos_idx = np.random.randint(len(self.corpus_vectors))
        else:
            pos_doc_id = np.random.choice(relevant_docs)
            pos_idx = self.corpus_ids.index(pos_doc_id)
        
        pos_vec = self.corpus_vectors[pos_idx]
        
        # Get negative document
        neg_idx = np.random.randint(len(self.corpus_vectors))
        while self.corpus_ids[neg_idx] in relevant_docs:
            neg_idx = np.random.randint(len(self.corpus_vectors))
        
        neg_vec = self.corpus_vectors[neg_idx]
        
        return query_vec, pos_vec, neg_vec


def train_crosslingual_model(model, train_loader, optimizer, loss_fn, device, epochs=10):
    """Training loop for cross-lingual model"""
    model.to(device)
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        for q_vec, pos_vec, neg_vec in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            q_vec = q_vec.to(device)
            pos_vec = pos_vec.to(device)
            neg_vec = neg_vec.to(device)
            
            optimizer.zero_grad()
            
            # Embed vectors
            q_emb = torch.matmul(q_vec, model.A)
            pos_emb = torch.matmul(pos_vec, model.B)
            neg_emb = torch.matmul(neg_vec, model.B)
            
            # Compute loss
            if loss_fn == 'triplet':
                pos_sim = (q_emb * pos_emb).sum(dim=-1)
                neg_sim = (q_emb * neg_emb).sum(dim=-1)
                loss = torch.clamp(0.5 + neg_sim - pos_sim, min=0).mean()
            else:  # infonce
                pos_sim = (q_emb * pos_emb).sum(dim=-1) / 0.05
                neg_sim = (q_emb * neg_emb).sum(dim=-1) / 0.05
                logits = torch.stack([pos_sim, neg_sim], dim=1)
                labels = torch.zeros(q_vec.shape[0], dtype=torch.long, device=device)
                loss = nn.functional.cross_entropy(logits, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    return model


def evaluate_crosslingual(model, query_vectors, corpus_vectors, qrels, 
                          query_ids, corpus_ids, device='cuda'):
    """Evaluate cross-lingual retrieval"""
    model.eval()
    model.to(device)
    
    ndcg_scores = []
    mrr_scores = []
    recall_scores = []
    
    query_vectors = query_vectors.to(device)
    corpus_vectors = corpus_vectors.to(device)
    
    with torch.no_grad():
        for i in tqdm(range(len(query_ids)), desc="Evaluating"):
            query_id = query_ids[i]
            query_vec = query_vectors[i:i+1]
            
            relevant_doc_ids = set(qrels.get(query_id, []))
            if not relevant_doc_ids:
                continue
            
            # Compute similarities
            q_emb = torch.matmul(query_vec, model.A)
            c_emb = torch.matmul(corpus_vectors, model.B)
            similarities = torch.matmul(q_emb, c_emb.T).squeeze()
            
            # Rank documents
            sorted_indices = torch.argsort(similarities, descending=True).cpu().numpy()
            
            # Create relevance vector
            relevance_vector = []
            for doc_idx in sorted_indices:
                doc_id = corpus_ids[doc_idx]
                relevance_vector.append(1.0 if doc_id in relevant_doc_ids else 0.0)
            
            # Compute metrics
            ndcg_scores.append(compute_ndcg_at_k(relevance_vector, k=10))
            mrr_scores.append(compute_mrr_at_k(relevance_vector, k=10))
            recall_scores.append(compute_recall_at_k(relevance_vector, 
                                                     len(relevant_doc_ids), k=100))
    
    results = {
        'NDCG@10': np.mean(ndcg_scores) if ndcg_scores else 0.0,
        'MRR@10': np.mean(mrr_scores) if mrr_scores else 0.0,
        'Recall@100': np.mean(recall_scores) if recall_scores else 0.0
    }
    
    return results


# ==================== MAIN EXECUTION ====================

print("="*80)
print("TASK 5 (EXTRA CREDIT): CROSS-LINGUAL IR (SIMULATED)")
print("="*80)

# Load data
print("\n[Step 1] Preparing dataset...")
data = prepare_dataset(dataset_name='hotpotqa', split='train')

# Split into two "languages" by splitting vocabulary
vocab_size = data['vocab_size']
split_point = vocab_size // 2

# Create two separate vocabularies (simulating two languages)
vocab_list = sorted(data['vocab_to_idx'].keys())
vocab_A = {word: idx for idx, word in enumerate(vocab_list[:split_point])}
vocab_B = {word: idx for idx, word in enumerate(vocab_list[split_point:])}

print(f"'Language A' vocabulary: {len(vocab_A)} words")
print(f"'Language B' vocabulary: {len(vocab_B)} words")

# Create BM25 vectors with different vocabularies
print("\n[Step 2] Creating separate vector spaces...")
bm25_A = BM25Vectorizer(k1=1.5, b=0.75, vocab=vocab_A)
bm25_A.fit(data['tokenized_corpus'])

bm25_B = BM25Vectorizer(k1=1.5, b=0.75, vocab=vocab_B)
bm25_B.fit(data['tokenized_corpus'])

# Queries use vocab A, documents use vocab B
query_vecs = bm25_A.transform(data['tokenized_queries'])
corpus_vecs = bm25_B.transform(data['tokenized_corpus'])

print(f"Query vectors shape: {query_vecs.shape}")
print(f"Corpus vectors shape: {corpus_vecs.shape}")

# Train/val split
num_queries = len(data['query_ids'])
num_val = int(num_queries * 0.2)
indices = list(range(num_queries))
np.random.shuffle(indices)

train_indices = indices[num_val:]
val_indices = indices[:num_val]

train_query_vecs = query_vecs[train_indices]
val_query_vecs = query_vecs[val_indices]

train_query_ids = [data['query_ids'][i] for i in train_indices]
val_query_ids = [data['query_ids'][i] for i in val_indices]

print(f"Training queries: {len(train_query_ids)}")
print(f"Validation queries: {len(val_query_ids)}")

# Train cross-lingual model
print("\n[Step 3] Training cross-lingual translation matrix...")

results = {}
device = 'cuda' if torch.cuda.is_available() else 'cpu'

for loss_fn in ['triplet', 'infonce']:
    print(f"\n--- Training with {loss_fn.upper()} loss ---")
    
    model = CrossLingualTranslationMatrix(
        vocab_size_source=len(vocab_A),
        vocab_size_target=len(vocab_B),
        rank=100
    )
    
    # Create dataset
    dataset = CrossLingualDataset(
        query_vectors=train_query_vecs,
        corpus_vectors=corpus_vecs,
        relevance_labels=data['qrels'],
        query_ids=train_query_ids,
        corpus_ids=data['corpus_ids']
    )
    
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model = train_crosslingual_model(
        model=model,
        train_loader=dataloader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        epochs=10
    )
    
    # Evaluate
    test_results = evaluate_crosslingual(
        model=model,
        query_vectors=val_query_vecs,
        corpus_vectors=corpus_vecs,
        qrels=data['qrels'],
        query_ids=val_query_ids,
        corpus_ids=data['corpus_ids'],
        device=device
    )
    
    print_results(test_results, f"Cross-lingual Simulation ({loss_fn})")
    results[loss_fn] = test_results

# Save results
save_results_to_file(
    results,
    "results/task5_crosslingual_simulated.json",
    "Task 5: Cross-lingual IR (Simulated)",
    {
        'note': 'Simulated cross-lingual by splitting vocabulary',
        'vocab_size_A': len(vocab_A),
        'vocab_size_B': len(vocab_B),
        'rank': 100,
        'epochs': 10
    }
)

print("\n✅ Task 5 (simulated) completed!")
print("\nNote: This simulates cross-lingual IR by using two separate vocabularies")
print("from the same language. It demonstrates the T = A^T B approach without")
print("requiring actual multilingual data.")