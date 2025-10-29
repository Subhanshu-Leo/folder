"""
Quick Testing Script - Use this to verify your setup and run quick tests
"""

import torch
import sys
from pathlib import Path

def test_dependencies():
    """Test if all required packages are installed"""
    print("Testing dependencies...")
    required_packages = {
        'torch': 'PyTorch',
        'transformers': 'Hugging Face Transformers',
        'datasets': 'Hugging Face Datasets',
        'ir_datasets': 'IR Datasets',
        'nltk': 'NLTK',
        'numpy': 'NumPy',
        'tqdm': 'tqdm',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing))
        return False
    
    print("\n✅ All dependencies installed!")
    return True


def test_cuda():
    """Test CUDA availability"""
    print("\n" + "="*60)
    print("Testing CUDA...")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA is available!")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("⚠️  CUDA not available - will use CPU (slower)")
        return False


def test_nltk_data():
    """Test NLTK data availability"""
    print("\n" + "="*60)
    print("Testing NLTK data...")
    
    import nltk
    required_data = ['stopwords', 'wordnet', 'omw-1.4']
    missing = []
    
    for data in required_data:
        try:
            nltk.data.find(f'corpora/{data}')
            print(f"✓ {data}")
        except LookupError:
            print(f"✗ {data} - MISSING")
            missing.append(data)
    
    if missing:
        print(f"\n❌ Missing NLTK data: {', '.join(missing)}")
        print("Download with:")
        for data in missing:
            print(f"  python -c \"import nltk; nltk.download('{data}')\"")
        return False
    
    print("\n✅ All NLTK data available!")
    return True


def test_small_dataset():
    """Test data loading with a small sample"""
    print("\n" + "="*60)
    print("Testing data loading with small sample...")
    
    try:
        from data_processing import TextPreprocessor
        
        # Test preprocessor
        preprocessor = TextPreprocessor()
        
        sample_texts = [
            "What year was the actress born?",
            "The quick brown fox jumps over the lazy dog.",
            "Information retrieval is important for search engines."
        ]
        
        print("\nPreprocessing samples:")
        for text in sample_texts:
            tokens = preprocessor.tokenize(text)
            print(f"  '{text[:40]}...' -> {tokens}")
        
        print("\n✅ Data processing works!")
        return True
        
    except Exception as e:
        print(f"\n❌ Data processing failed: {e}")
        return False


def test_bm25():
    """Test BM25 implementation"""
    print("\n" + "="*60)
    print("Testing BM25 implementation...")
    
    try:
        from main_implementation import BM25Vectorizer
        
        # Sample corpus
        corpus = [
            ['information', 'retrieval', 'system'],
            ['search', 'engine', 'algorithm'],
            ['document', 'ranking', 'retrieval']
        ]
        
        # Sample query
        query = [['information', 'system']]
        
        # Create and test BM25
        bm25 = BM25Vectorizer()
        bm25.fit(corpus)
        
        query_vec = bm25.transform(query)
        corpus_vec = bm25.transform(corpus)
        
        print(f"  Vocabulary size: {bm25.vocab_size}")
        print(f"  Query vector shape: {query_vec.shape}")
        print(f"  Corpus vector shape: {corpus_vec.shape}")
        
        # Compute similarities
        sims = torch.matmul(query_vec, corpus_vec.T)
        print(f"  Similarities: {sims.squeeze().tolist()}")
        
        print("\n✅ BM25 works!")
        return True
        
    except Exception as e:
        print(f"\n❌ BM25 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_bert():
    """Test BERT encoder (quick test with small model)"""
    print("\n" + "="*60)
    print("Testing BERT encoder (this may take a moment)...")
    
    try:
        from main_implementation import BERTEncoder
        
        # Use distilbert for faster testing
        encoder = BERTEncoder(model_name='distilbert-base-uncased', pooling='mean')
        
        sample_texts = [
            "This is a test sentence.",
            "Another test for BERT encoding."
        ]
        
        print("  Encoding sample texts...")
        embeddings = encoder.encode(sample_texts, batch_size=2)
        
        print(f"  Embeddings shape: {embeddings.shape}")
        print(f"  Expected: (2, 768)")
        
        print("\n✅ BERT encoder works!")
        return True
        
    except Exception as e:
        print(f"\n❌ BERT encoder failed: {e}")
        print("  This is normal if you don't have enough memory.")
        print("  You can skip BERT baseline if needed.")
        return False


def test_translation_matrix():
    """Test translation matrix implementation"""
    print("\n" + "="*60)
    print("Testing Translation Matrix...")
    
    try:
        from main_implementation import TranslationMatrix
        
        vocab_size = 100
        rank = 10
        
        model = TranslationMatrix(vocab_size=vocab_size, rank=rank)
        
        # Create sample vectors
        q = torch.randn(1, vocab_size)
        x = torch.randn(5, vocab_size)
        
        # Test forward pass
        sim = model(q, x)
        
        print(f"  Vocab size: {vocab_size}")
        print(f"  Rank: {rank}")
        print(f"  A shape: {model.A.shape}")
        print(f"  Similarity shape: {sim.shape}")
        print(f"  Expected: (5,)")
        
        print("\n✅ Translation Matrix works!")
        return True
        
    except Exception as e:
        print(f"\n❌ Translation Matrix failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evaluation():
    """Test evaluation metrics"""
    print("\n" + "="*60)
    print("Testing evaluation metrics...")
    
    try:
        from evaluation import compute_ndcg_at_k, compute_mrr_at_k, compute_recall_at_k
        
        # Sample relevance scores
        relevance = [1, 0, 1, 0, 1, 0, 0, 1, 0, 0]
        
        ndcg = compute_ndcg_at_k(relevance, k=10)
        mrr = compute_mrr_at_k(relevance, k=10)
        recall = compute_recall_at_k(relevance, total_relevant=4, k=10)
        
        print(f"  NDCG@10: {ndcg:.4f}")
        print(f"  MRR@10: {mrr:.4f}")
        print(f"  Recall@100: {recall:.4f}")
        
        print("\n✅ Evaluation metrics work!")
        return True
        
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("Running Quick Tests for CS6101 PA2")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Dependencies", test_dependencies()))
    results.append(("CUDA", test_cuda()))
    results.append(("NLTK Data", test_nltk_data()))
    results.append(("Data Processing", test_small_dataset()))
    results.append(("BM25", test_bm25()))
    results.append(("Translation Matrix", test_translation_matrix()))
    results.append(("Evaluation", test_evaluation()))
    results.append(("BERT (optional)", test_bert()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{name:20s}: {status}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to run the full pipeline.")
        print("\nNext steps:")
        print("1. Run: python main.py --tasks 1 --epochs 2  (quick baseline test)")
        print("2. Then run full experiments with --epochs 10")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues before running full experiments.")
        print("\nCommon issues:")
        print("- Missing packages: pip install -r requirements.txt")
        print("- Missing NLTK data: See commands above")
        print("- CUDA issues: Use --device cpu if no GPU available")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)