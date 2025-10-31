cat > README.md << 'EOF'
# CS6101 Programming Assignment 2: Improved Sparse Retrieval

Implementation of sparse retrieval methods with neural translation matrices for information retrieval.

## Overview

This project explores extensions to sparse retrieval (BM25) using learnable translation matrices with low-rank factorization, comparing them with dense retrievers (BERT).

## Tasks Completed

- ✅ **Task 1**: BM25 and BERT baselines
- ✅ **Task 2**: Translation matrix T = A^T A (ranks: 50, 100, 200)
- ✅ **Task 3**: WordNet-guided constraints
- ✅ **Task 4**: GloVe-guided constraints  
- ✅ **Task 5**: Cross-lingual IR (extra credit)

## Key Results

| Method | NDCG@10 | MRR@10 | Recall@100 |
|--------|---------|--------|------------|
| BM25 | 0.6526 | 0.6205 | 0.8400 |
| BERT | 0.3759 | 0.3367 | 0.5998 |
| T (rank=200) | 0.3559 | 0.3016 | 0.5713 |
| T + WordNet | 0.2936 | 0.2464 | 0.4843 |
| T + GloVe | 0.2857 | 0.2389 | 0.4800 |

## Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"

# Download GloVe embeddings
wget http://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip -d glove/
```

## Usage
```bash
# Run all tasks
python main.py --tasks 1,2,3,4 --epochs 10 --glove_path glove/glove.6B.100d.txt

# Task 5 (extra credit)
python task5_simple.py
```

## Project Structure

- `main_implementation.py` - Core models (BM25, BERT, Translation Matrices)
- `data_processing.py` - Data loading and preprocessing
- `evaluation.py` - Evaluation metrics (NDCG, MRR, Recall)
- `main.py` - Complete pipeline
- `task5_simple.py` - Cross-lingual IR
- `results/` - Experimental results

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers
- NLTK
- See `requirements.txt` for complete list

## Dataset

- **HotpotQA**: Multi-hop question answering (2000 samples used)
- Vocabulary: 5000 words
- Preprocessing: Lowercase, stopword removal, Porter stemming

## GenAI Usage

This implementation was developed with assistance from Claude (Anthropic) for:
- Code structure and implementation
- Model architectures
- Evaluation metrics
- Debugging

All experiments, analysis, and report writing were conducted independently.

## License

Academic use only - CS6101 Assignment
EOF
