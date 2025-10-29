import torch
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
from tqdm import tqdm

# ==================== EVALUATION METRICS ====================

def compute_ndcg_at_k(relevance_scores: List[float], k: int = 10) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at k
    relevance_scores: list of relevance scores in ranked order
    """
    if not relevance_scores:
        return 0.0
    
    # Truncate to k
    relevance_scores = relevance_scores[:k]
    
    # Compute DCG
    dcg = 0.0
    for i, rel in enumerate(relevance_scores):
        dcg += rel / np.log2(i + 2)  # i+2 because index starts at 0
    
    # Compute IDCG (Ideal DCG)
    ideal_relevance = sorted(relevance_scores, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_relevance):
        idcg += rel / np.log2(i + 2)
    
    # Avoid division by zero
    if idcg == 0:
        return 0.0
    
    ndcg = dcg / idcg
    return ndcg


def compute_mrr_at_k(relevance_scores: List[float], k: int = 10) -> float:
    """
    Compute Mean Reciprocal Rank at k
    relevance_scores: list of relevance scores in ranked order
    """
    # Truncate to k
    relevance_scores = relevance_scores[:k]
    
    # Find first relevant document (relevance > 0)
    for i, rel in enumerate(relevance_scores):
        if rel > 0:
            return 1.0 / (i + 1)
    
    return 0.0


def compute_recall_at_k(relevance_scores: List[float], total_relevant: int, 
                        k: int = 100) -> float:
    """
    Compute Recall at k
    relevance_scores: list of relevance scores in ranked order
    total_relevant: total number of relevant documents for this query
    """
    if total_relevant == 0:
        return 0.0
    
    # Truncate to k
    relevance_scores = relevance_scores[:k]
    
    # Count relevant documents in top-k
    num_relevant_retrieved = sum(1 for rel in relevance_scores if rel > 0)
    
    recall = num_relevant_retrieved / total_relevant
    return recall


def evaluate_retrieval(query_vectors: torch.Tensor, 
                       corpus_vectors: torch.Tensor,
                       qrels: Dict[str, List[str]],
                       query_ids: List[str],
                       corpus_ids: List[str],
                       k_values: List[int] = [10, 100],
                       batch_size: int = 32) -> Dict[str, float]:
    """
    Evaluate retrieval performance
    
    Args:
        query_vectors: (num_queries, dim) tensor
        corpus_vectors: (num_docs, dim) tensor
        qrels: Dict mapping query_id to list of relevant doc_ids
        query_ids: List of query IDs
        corpus_ids: List of corpus document IDs
        k_values: List of k values for metrics
        
    Returns:
        Dictionary of metric scores
    """
    print("Evaluating retrieval performance...")
    
    ndcg_scores = {k: [] for k in k_values}
    mrr_scores = {k: [] for k in k_values}
    recall_scores = {k: [] for k in k_values}
    
    num_queries = len(query_ids)
    
    # Process queries in batches for efficiency
    for i in tqdm(range(0, num_queries, batch_size)):
        batch_end = min(i + batch_size, num_queries)
        batch_query_vecs = query_vectors[i:batch_end]
        
        # Compute similarity scores: (batch_size, num_docs)
        similarities = torch.matmul(batch_query_vecs, corpus_vectors.T)
        
        # Process each query in batch
        for j, sim_scores in enumerate(similarities):
            query_idx = i + j
            query_id = query_ids[query_idx]
            
            # Get relevant documents for this query
            relevant_doc_ids = set(qrels.get(query_id, []))
            if not relevant_doc_ids:
                continue
            
            # Sort documents by similarity score (descending)
            sorted_indices = torch.argsort(sim_scores, descending=True).cpu().numpy()
            
            # Create relevance vector (1 if relevant, 0 otherwise)
            relevance_vector = []
            for doc_idx in sorted_indices:
                doc_id = corpus_ids[doc_idx]
                relevance_vector.append(1.0 if doc_id in relevant_doc_ids else 0.0)
            
            # Compute metrics for different k values
            for k in k_values:
                if k == 10:
                    ndcg = compute_ndcg_at_k(relevance_vector, k=k)
                    mrr = compute_mrr_at_k(relevance_vector, k=k)
                    ndcg_scores[k].append(ndcg)
                    mrr_scores[k].append(mrr)
                
                if k == 100:
                    recall = compute_recall_at_k(relevance_vector, 
                                                 len(relevant_doc_ids), k=k)
                    recall_scores[k].append(recall)
    
    # Compute average scores
    results = {}
    for k in k_values:
        if k == 10:
            results[f'NDCG@{k}'] = np.mean(ndcg_scores[k]) if ndcg_scores[k] else 0.0
            results[f'MRR@{k}'] = np.mean(mrr_scores[k]) if mrr_scores[k] else 0.0
        if k == 100:
            results[f'Recall@{k}'] = np.mean(recall_scores[k]) if recall_scores[k] else 0.0
    
    return results


def evaluate_with_translation_matrix(model: torch.nn.Module,
                                     query_vectors: torch.Tensor,
                                     corpus_vectors: torch.Tensor,
                                     qrels: Dict[str, List[str]],
                                     query_ids: List[str],
                                     corpus_ids: List[str],
                                     device: str = 'cuda',
                                     batch_size: int = 32) -> Dict[str, float]:
    """
    Evaluate retrieval with translation matrix model
    """
    print("Evaluating with translation matrix...")
    model.eval()
    model.to(device)
    
    ndcg_scores = []
    mrr_scores = []
    recall_scores = []
    
    query_vectors = query_vectors.to(device)
    corpus_vectors = corpus_vectors.to(device)
    
    with torch.no_grad():
        for i in tqdm(range(len(query_ids))):
            query_id = query_ids[i]
            query_vec = query_vectors[i:i+1]
            
            # Get relevant documents
            relevant_doc_ids = set(qrels.get(query_id, []))
            if not relevant_doc_ids:
                continue
            
            # Compute similarities using translation matrix
            if hasattr(model, 'A'):
                # Embed query and corpus
                q_emb = torch.matmul(query_vec, model.A)  # (1, rank)
                c_emb = torch.matmul(corpus_vectors, model.A)  # (num_docs, rank)
                similarities = torch.matmul(q_emb, c_emb.T).squeeze()  # (num_docs,)
            else:
                similarities = model(query_vec, corpus_vectors)
            
            # Sort by similarity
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


def print_results(results: Dict[str, float], title: str = "Results"):
    """Pretty print evaluation results"""
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    for metric, score in results.items():
        print(f"{metric:20s}: {score:.4f}")
    print(f"{'='*50}\n")


def compare_results(baseline_results: Dict[str, float],
                   improved_results: Dict[str, float],
                   method_name: str):
    """
    Compare and display improvement over baseline
    """
    print(f"\n{'='*60}")
    print(f"Comparison: Baseline vs {method_name}")
    print(f"{'='*60}")
    print(f"{'Metric':<20} {'Baseline':<12} {method_name:<12} {'Δ':<12}")
    print(f"{'-'*60}")
    
    for metric in baseline_results.keys():
        baseline = baseline_results[metric]
        improved = improved_results[metric]
        delta = improved - baseline
        delta_pct = (delta / baseline * 100) if baseline > 0 else 0
        
        print(f"{metric:<20} {baseline:>10.4f}  {improved:>10.4f}  "
              f"{delta:>+6.4f} ({delta_pct:>+6.2f}%)")
    
    print(f"{'='*60}\n")


# ==================== ANALYSIS UTILITIES ====================

def analyze_query_performance(query_vectors: torch.Tensor,
                              corpus_vectors: torch.Tensor,
                              qrels: Dict[str, List[str]],
                              query_ids: List[str],
                              corpus_ids: List[str],
                              query_texts: List[str],
                              top_k: int = 5,
                              bottom_k: int = 5):
    """
    Analyze best and worst performing queries
    """
    print("Analyzing query performance...")
    
    query_scores = []
    
    for i in range(len(query_ids)):
        query_id = query_ids[i]
        query_vec = query_vectors[i:i+1]
        
        relevant_doc_ids = set(qrels.get(query_id, []))
        if not relevant_doc_ids:
            continue
        
        # Compute similarities
        similarities = torch.matmul(query_vec, corpus_vectors.T).squeeze()
        sorted_indices = torch.argsort(similarities, descending=True).cpu().numpy()
        
        # Create relevance vector
        relevance_vector = []
        for doc_idx in sorted_indices[:100]:
            doc_id = corpus_ids[doc_idx]
            relevance_vector.append(1.0 if doc_id in relevant_doc_ids else 0.0)
        
        # Compute NDCG@10
        ndcg = compute_ndcg_at_k(relevance_vector, k=10)
        query_scores.append((query_id, query_texts[i], ndcg))
    
    # Sort by NDCG
    query_scores.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\n{'='*80}")
    print(f"Top {top_k} Best Performing Queries")
    print(f"{'='*80}")
    for i, (qid, qtext, score) in enumerate(query_scores[:top_k]):
        print(f"{i+1}. NDCG@10: {score:.4f}")
        print(f"   Query: {qtext[:100]}...")
        print()
    
    print(f"\n{'='*80}")
    print(f"Top {bottom_k} Worst Performing Queries")
    print(f"{'='*80}")
    for i, (qid, qtext, score) in enumerate(query_scores[-bottom_k:]):
        print(f"{i+1}. NDCG@10: {score:.4f}")
        print(f"   Query: {qtext[:100]}...")
        print()


def save_results_to_file(results: Dict[str, float], 
                         filepath: str,
                         task_name: str,
                         additional_info: Dict = None):
    """
    Save evaluation results to JSON file
    """
    import json
    from datetime import datetime
    
    output = {
        'task': task_name,
        'timestamp': datetime.now().isoformat(),
        'metrics': results
    }
    
    if additional_info:
        output['additional_info'] = additional_info
    
    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Results saved to {filepath}")


# ==================== EXAMPLE USAGE ====================
if __name__ == "__main__":
    # Example: Evaluate random vectors (replace with actual vectors)
    num_queries = 100
    num_docs = 1000
    dim = 768
    
    query_vectors = torch.randn(num_queries, dim)
    corpus_vectors = torch.randn(num_docs, dim)
    
    # Create dummy qrels
    qrels = {}
    query_ids = [f"q_{i}" for i in range(num_queries)]
    corpus_ids = [f"doc_{i}" for i in range(num_docs)]
    
    for i in range(num_queries):
        # Randomly assign 2-5 relevant documents
        num_relevant = np.random.randint(2, 6)
        relevant_docs = np.random.choice(corpus_ids, num_relevant, replace=False)
        qrels[query_ids[i]] = list(relevant_docs)
    
    # Evaluate
    results = evaluate_retrieval(
        query_vectors=query_vectors,
        corpus_vectors=corpus_vectors,
        qrels=qrels,
        query_ids=query_ids,
        corpus_ids=corpus_ids,
        k_values=[10, 100]
    )
    
    print_results(results, "Random Baseline")