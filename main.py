"""
Complete Pipeline for CS6101 Programming Assignment 2
Improved Sparse Retrieval

Run this script to execute all tasks sequentially
"""

import torch
import torch.optim as optim
import numpy as np
import argparse
import json
from pathlib import Path

# Import custom modules (assuming they're in same directory)
from data_processing import prepare_dataset, load_glove_embeddings
from main_implementation import (
    BM25Vectorizer, BERTEncoder, TranslationMatrix,
    WordNetConstrainedMatrix, Word2VecConstrainedMatrix,
    triplet_loss, infonce_loss, IRDataset, train_model
)
from evaluation import (
    evaluate_retrieval, evaluate_with_translation_matrix,
    print_results, compare_results, save_results_to_file
)

def setup_directories():
    """Create necessary directories for outputs"""
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    print("Setup directories created.")


def task1_baselines(data, device='cuda'):
    """
    Task 1: Evaluate BM25 and BERT baselines
    """
    print("\n" + "="*80)
    print("TASK 1: BASELINES")
    print("="*80)
    
    results = {}
    
    # ===== BM25 Baseline =====
    print("\n[1/2] Running BM25 baseline...")
    bm25 = BM25Vectorizer(k1=1.5, b=0.75,vocab=data['vocab_to_idx'])
        
    # Fit on corpus
    bm25.fit(data['tokenized_corpus'])
    
    # Transform queries and corpus
    query_bm25 = bm25.transform(data['tokenized_queries'])
    corpus_bm25 = bm25.transform(data['tokenized_corpus'])
    
    # Evaluate
    bm25_results = evaluate_retrieval(
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        k_values=[10, 100]
    )
    
    print_results(bm25_results, "BM25 Baseline")
    results['bm25'] = bm25_results
    
    # ===== BERT Baseline =====
    print("\n[2/2] Running BERT baseline...")
    bert_encoder = BERTEncoder(model_name='bert-base-uncased', pooling='mean')
    
    # Encode queries and corpus
    query_bert = bert_encoder.encode(data['query_texts'], batch_size=16)
    corpus_bert = bert_encoder.encode(data['corpus_texts'], batch_size=16)
    
    # Normalize for cosine similarity
    query_bert = torch.nn.functional.normalize(query_bert, p=2, dim=1)
    corpus_bert = torch.nn.functional.normalize(corpus_bert, p=2, dim=1)
    
    # Evaluate
    bert_results = evaluate_retrieval(
        query_vectors=query_bert,
        corpus_vectors=corpus_bert,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        k_values=[10, 100]
    )
    
    print_results(bert_results, "BERT Baseline (mean pooling)")
    results['bert'] = bert_results
    
    # Save results
    save_results_to_file(
        results,
        "results/task1_baselines.json",
        "Task 1: Baselines",
        {'pooling': 'mean', 'vocab_size': bm25.vocab_size}
    )
    
    return results, query_bm25, corpus_bm25


def task2_translation_matrix(data, query_bm25, corpus_bm25, device='cuda', 
                             rank=100, epochs=10, batch_size=32):
    """
    Task 2: Learnable Translation Matrix with low-rank factorization
    """
    print("\n" + "="*80)
    print("TASK 2: TRANSLATION MATRIX")
    print("="*80)
    
    results = {}
    vocab_size = data['vocab_size']
    
    # CREATE TRAIN/VAL SPLIT
    num_queries = len(data['query_ids'])
    num_val = int(num_queries * 0.2)  # 20% for validation
    indices = list(range(num_queries))
    import random
    random.shuffle(indices)
    
    train_indices = indices[num_val:]
    val_indices = indices[:num_val]
    
    train_query_bm25 = query_bm25[train_indices]
    val_query_bm25 = query_bm25[val_indices]
    
    train_query_ids = [data['query_ids'][i] for i in train_indices]
    val_query_ids = [data['query_ids'][i] for i in val_indices]
    
    print(f"Training queries: {len(train_query_ids)}")
    print(f"Validation queries: {len(val_query_ids)}")
    
    # Test different ranks
    ranks_to_test = [50, 100, 200]
    
    for rank in ranks_to_test:
        print(f"\n{'='*60}")
        print(f"Testing rank m = {rank}")
        print(f"{'='*60}")
        
        # ===== Triplet Loss =====
        print(f"\n[1/2] Training with Triplet Loss (rank={rank})...")
        model_triplet = TranslationMatrix(vocab_size=vocab_size, rank=rank)
        
        # Create dataset
        dataset = IRDataset(
            queries=data['query_ids'],
            query_vectors=query_bm25,
            corpus_vectors=corpus_bm25,
            relevance_labels=data['qrels'],
            corpus_ids=data['corpus_ids']
        )
        
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        
        # Train
        optimizer = optim.Adam(model_triplet.parameters(), lr=0.001)
        model_triplet = train_model(
            model=model_triplet,
            train_loader=dataloader,
            optimizer=optimizer,
            loss_fn='triplet',
            device=device,
            epochs=epochs,
            val_query_vecs=val_query_bm25,
            val_corpus_vecs=corpus_bm25,
            val_qrels=data['qrels'],
            val_query_ids=val_query_ids,
            val_corpus_ids=data['corpus_ids']
        )
        
        # Evaluate
        triplet_results = evaluate_with_translation_matrix(
            model=model_triplet,
            query_vectors=query_bm25,
            corpus_vectors=corpus_bm25,
            qrels=data['qrels'],
            query_ids=data['query_ids'],
            corpus_ids=data['corpus_ids'],
            device=device
        )
        
        print_results(triplet_results, f"Translation Matrix - Triplet (rank={rank})")
        results[f'triplet_rank{rank}'] = triplet_results
        
        # ===== InfoNCE Loss =====
        print(f"\n[2/2] Training with InfoNCE Loss (rank={rank})...")
        model_infonce = TranslationMatrix(vocab_size=vocab_size, rank=rank)
        
        optimizer = optim.Adam(model_infonce.parameters(), lr=0.001)
        model_infonce = train_model(
            model=model_infonce,
            train_loader=dataloader,
            optimizer=optimizer,
            loss_fn='infonce',
            device=device,
            epochs=epochs,
            val_query_vecs=val_query_bm25,
            val_corpus_vecs=corpus_bm25,
            val_qrels=data['qrels'],
            val_query_ids=val_query_ids,
            val_corpus_ids=data['corpus_ids']
        )
        
        # Evaluate
        infonce_results = evaluate_with_translation_matrix(
            model=model_infonce,
            query_vectors=query_bm25,
            corpus_vectors=corpus_bm25,
            qrels=data['qrels'],
            query_ids=data['query_ids'],
            corpus_ids=data['corpus_ids'],
            device=device
        )
        
        print_results(infonce_results, f"Translation Matrix - InfoNCE (rank={rank})")
        results[f'infonce_rank{rank}'] = infonce_results
        
        # Save models
        torch.save(model_triplet.state_dict(), 
                  f"models/task2_triplet_rank{rank}.pt")
        torch.save(model_infonce.state_dict(), 
                  f"models/task2_infonce_rank{rank}.pt")
    
    # Save results
    save_results_to_file(
        results,
        "results/task2_translation_matrix.json",
        "Task 2: Translation Matrix",
        {
            'vocab_size': vocab_size,
            'ranks_tested': ranks_to_test,
            'initialization': 'Random normal * 0.01',
            'shape_A': f'{vocab_size} x rank',
            'shape_T': f'{vocab_size} x {vocab_size}',
            'epochs': epochs
        }
    )
    
    return results


def task3_wordnet_constraints(data, query_bm25, corpus_bm25, device='cuda',
                              rank=100, epochs=10, batch_size=32):
    """
    Task 3: WordNet-guided Translation Matrix
    """
    print("\n" + "="*80)
    print("TASK 3: WORDNET-GUIDED TRANSLATION MATRIX")
    print("="*80)
    
    results = {}
    vocab_size = data['vocab_size']
    
    # ===== Triplet Loss =====
    print("\n[1/2] Training with Triplet Loss...")
    model_triplet = WordNetConstrainedMatrix(
        vocab_size=vocab_size,
        rank=rank,
        vocab_to_idx=data['vocab_to_idx'],
        idx_to_vocab=data['idx_to_vocab']
    )
    
    dataset = IRDataset(
        queries=data['query_ids'],
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        relevance_labels=data['qrels'],
        corpus_ids=data['corpus_ids']
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )
    
    optimizer = optim.Adam(model_triplet.parameters(), lr=0.001)
    model_triplet = train_model(
        model=model_triplet,
        train_loader=dataloader,
        optimizer=optimizer,
        loss_fn='triplet',
        device=device,
        epochs=epochs
    )
    
    # Evaluate
    triplet_results = evaluate_with_translation_matrix(
        model=model_triplet,
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        device=device
    )
    
    print_results(triplet_results, "WordNet - Triplet")
    results['triplet'] = triplet_results
    
    # ===== InfoNCE Loss =====
    print("\n[2/2] Training with InfoNCE Loss...")
    model_infonce = WordNetConstrainedMatrix(
        vocab_size=vocab_size,
        rank=rank,
        vocab_to_idx=data['vocab_to_idx'],
        idx_to_vocab=data['idx_to_vocab']
    )
    
    optimizer = optim.Adam(model_infonce.parameters(), lr=0.001)
    model_infonce = train_model(
        model=model_infonce,
        train_loader=dataloader,
        optimizer=optimizer,
        loss_fn='infonce',
        device=device,
        epochs=epochs
    )
    
    # Evaluate
    infonce_results = evaluate_with_translation_matrix(
        model=model_infonce,
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        device=device
    )
    
    print_results(infonce_results, "WordNet - InfoNCE")
    results['infonce'] = infonce_results
    
    # Count non-zero entries in mask
    mask_density = model_triplet.mask.sum().item() / (vocab_size ** 2)
    
    # Save results
    save_results_to_file(
        results,
        "results/task3_wordnet.json",
        "Task 3: WordNet Constraints",
        {
            'constraints': 'synonyms, hypernyms, hyponyms',
            'mask_density': mask_density,
            'vocab_size': vocab_size,
            'rank': rank,
            'epochs': epochs
        }
    )
    
    return results


def task4_word2vec_constraints(data, query_bm25, corpus_bm25, 
                               glove_path=None, device='cuda',
                               rank=100, k_neighbors=10, epochs=10, batch_size=32):
    """
    Task 4: word2vec/GloVe-guided Translation Matrix
    """
    print("\n" + "="*80)
    print("TASK 4: WORD2VEC/GLOVE-GUIDED TRANSLATION MATRIX")
    print("="*80)
    
    # Load word embeddings
    if glove_path is None:
        print("WARNING: No GloVe path provided. Please download from:")
        print("https://nlp.stanford.edu/projects/glove/")
        return {}
    
    word_embeddings = load_glove_embeddings(glove_path, data['vocab_to_idx'])
    
    results = {}
    vocab_size = data['vocab_size']
    
    # ===== Triplet Loss =====
    print(f"\n[1/2] Training with Triplet Loss (k={k_neighbors} neighbors)...")
    model_triplet = Word2VecConstrainedMatrix(
        vocab_size=vocab_size,
        rank=rank,
        word_embeddings=word_embeddings,
        vocab_to_idx=data['vocab_to_idx'],
        idx_to_vocab=data['idx_to_vocab'],
        k=k_neighbors
    )
    
    dataset = IRDataset(
        queries=data['query_ids'],
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        relevance_labels=data['qrels'],
        corpus_ids=data['corpus_ids']
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )
    
    optimizer = optim.Adam(model_triplet.parameters(), lr=0.001)
    model_triplet = train_model(
        model=model_triplet,
        train_loader=dataloader,
        optimizer=optimizer,
        loss_fn='triplet',
        device=device,
        epochs=epochs
    )
    
    # Evaluate
    triplet_results = evaluate_with_translation_matrix(
        model=model_triplet,
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        device=device
    )
    
    print_results(triplet_results, "Word2Vec/GloVe - Triplet")
    results['triplet'] = triplet_results
    
    # ===== InfoNCE Loss =====
    print(f"\n[2/2] Training with InfoNCE Loss (k={k_neighbors} neighbors)...")
    model_infonce = Word2VecConstrainedMatrix(
        vocab_size=vocab_size,
        rank=rank,
        word_embeddings=word_embeddings,
        vocab_to_idx=data['vocab_to_idx'],
        idx_to_vocab=data['idx_to_vocab'],
        k=k_neighbors
    )
    
    optimizer = optim.Adam(model_infonce.parameters(), lr=0.001)
    model_infonce = train_model(
        model=model_infonce,
        train_loader=dataloader,
        optimizer=optimizer,
        loss_fn='infonce',
        device=device,
        epochs=epochs
    )
    
    # Evaluate
    infonce_results = evaluate_with_translation_matrix(
        model=model_infonce,
        query_vectors=query_bm25,
        corpus_vectors=corpus_bm25,
        qrels=data['qrels'],
        query_ids=data['query_ids'],
        corpus_ids=data['corpus_ids'],
        device=device
    )
    
    print_results(infonce_results, "Word2Vec/GloVe - InfoNCE")
    results['infonce'] = infonce_results
    
    # Count non-zero entries in mask
    mask_density = model_triplet.mask.sum().item() / (vocab_size ** 2)
    
    # Save results
    save_results_to_file(
        results,
        "results/task4_word2vec.json",
        "Task 4: Word2Vec/GloVe Constraints",
        {
            'embedding_source': 'GloVe' if glove_path else 'word2vec',
            'k_neighbors': k_neighbors,
            'mask_density': mask_density,
            'vocab_size': vocab_size,
            'rank': rank,
            'epochs': epochs
        }
    )
    
    return results


def main():
    """Main execution pipeline"""
    parser = argparse.ArgumentParser(description='CS6101 PA2: Improved Sparse Retrieval')
    parser.add_argument('--dataset', type=str, default='hotpotqa', 
                       choices=['hotpotqa', 'wikiclir'],
                       help='Dataset to use')
    parser.add_argument('--split', type=str, default='train',
                       help='Dataset split')
    parser.add_argument('--tasks', type=str, default='1,2,3,4',
                       help='Comma-separated task numbers to run (e.g., 1,2,3)')
    parser.add_argument('--rank', type=int, default=100,
                       help='Rank for low-rank factorization')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--glove_path', type=str, default=None,
                       help='Path to GloVe embeddings file')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available. Switching to CPU.")
        args.device = 'cpu'
    
    # Setup
    setup_directories()
    
    # Parse tasks to run
    tasks_to_run = [int(t) for t in args.tasks.split(',')]
    
    print("\n" + "="*80)
    print("CS6101 Programming Assignment 2: Improved Sparse Retrieval")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Split: {args.split}")
    print(f"Tasks to run: {tasks_to_run}")
    print(f"Device: {args.device}")
    print(f"Rank: {args.rank}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print("="*80)
    
    # Prepare data
    print("\n[STEP 1] Preparing dataset...")
    data = prepare_dataset(dataset_name=args.dataset, split=args.split)
    
    print(f"\nDataset prepared:")
    print(f"  - Queries: {len(data['query_ids'])}")
    print(f"  - Documents: {len(data['corpus_ids'])}")
    print(f"  - Vocabulary size: {data['vocab_size']}")
    
    # Store all results for final comparison
    all_results = {}
    
    # Run tasks
    if 1 in tasks_to_run:
        baseline_results, query_bm25, corpus_bm25 = task1_baselines(data, args.device)
        all_results['task1'] = baseline_results
    else:
        # If Task 1 not run, we still need BM25 vectors for other tasks
        print("\nGenerating BM25 vectors (needed for Tasks 2-4)...")
        bm25 = BM25Vectorizer(k1=1.5, b=0.75,vocab=data['vocab_to_idx'])
             
        bm25.fit(data['tokenized_corpus'])
        query_bm25 = bm25.transform(data['tokenized_queries'])
        corpus_bm25 = bm25.transform(data['tokenized_corpus'])
    
    if 2 in tasks_to_run:
        task2_results = task2_translation_matrix(
            data, query_bm25, corpus_bm25, 
            device=args.device, rank=args.rank, 
            epochs=args.epochs, batch_size=args.batch_size
        )
        all_results['task2'] = task2_results
    
    if 3 in tasks_to_run:
        task3_results = task3_wordnet_constraints(
            data, query_bm25, corpus_bm25,
            device=args.device, rank=args.rank,
            epochs=args.epochs, batch_size=args.batch_size
        )
        all_results['task3'] = task3_results
    
    if 4 in tasks_to_run:
        if args.glove_path is None:
            print("\n[WARNING] Skipping Task 4: No GloVe path provided")
            print("Download GloVe from: https://nlp.stanford.edu/projects/glove/")
        else:
            task4_results = task4_word2vec_constraints(
                data, query_bm25, corpus_bm25,
                glove_path=args.glove_path,
                device=args.device, rank=args.rank,
                k_neighbors=10, epochs=args.epochs, 
                batch_size=args.batch_size
            )
            all_results['task4'] = task4_results
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    
    # Save consolidated results
    with open('results/all_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\nAll results saved to results/all_results.json")
    print("\nExperiment completed successfully!")
    print("\nNext steps:")
    print("1. Review results in the results/ directory")
    print("2. Analyze model checkpoints in models/ directory")
    print("3. Prepare your report with findings")
    print("4. Document GenAI usage (this conversation!)")


if __name__ == "__main__":
    main()