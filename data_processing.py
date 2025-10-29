import json
import re
from typing import List, Dict, Tuple
from datasets import load_dataset
import ir_datasets
from collections import defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# ==================== TEXT PREPROCESSING ====================
class TextPreprocessor:
    """Text preprocessing for IR tasks"""
    def __init__(self, lowercase=True, remove_stopwords=True, 
                 stem=True, min_length=2):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.min_length = min_length
        
        if remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
        
        if stem:
            self.stemmer = PorterStemmer()
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text"""
        # Remove special characters, keep alphanumeric
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Split into tokens
        tokens = text.split()
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        
        # Apply stemming
        if self.stem:
            tokens = [self.stemmer.stem(t) for t in tokens]
        
        # Filter by length
        tokens = [t for t in tokens if len(t) >= self.min_length]
        
        return tokens
    
    def preprocess_batch(self, texts: List[str]) -> List[List[str]]:
        """Preprocess a batch of texts"""
        return [self.tokenize(text) for text in texts]


# ==================== HOTPOTQA DATASET ====================
def load_hotpotqa_data(split='train', subset='distractor'):
    """
    Load HotpotQA dataset
    Returns: queries, corpus, qrels (query relevance labels)
    """
    print(f"Loading HotpotQA {split} set...")
    dataset = load_dataset('hotpot_qa', subset, split=split)
    print(f"Original dataset size: {len(dataset)}")
    if len(dataset) > 2000:
      dataset = dataset.select(range(2000))
      print(f"Limited to {len(dataset)} samples for memory efficiency")
    queries = []
    corpus = {}
    qrels = defaultdict(list)
    
    for idx, item in enumerate(dataset):
        query_id = f"q_{idx}"
        query = item['question']
        queries.append({'id': query_id, 'text': query})
        
        # Context contains supporting documents
        contexts = item['context']
        supporting_facts = item['supporting_facts']
        
        # Get supporting titles as a set for quick lookup
        supporting_titles = set(supporting_facts['title'])
        
        # Create corpus from contexts
        for ctx_idx, (title, sentences) in enumerate(zip(contexts['title'], contexts['sentences'])):
            doc_id = f"q_{idx}_doc_{ctx_idx}"
            doc_text = ' '.join(sentences)
            corpus[doc_id] = {'title': title, 'text': doc_text}
            
            # Check if this is a supporting document
            if title in supporting_titles:
                qrels[query_id].append(doc_id)
    
    print(f"Loaded {len(queries)} queries and {len(corpus)} documents")
    return queries, corpus, qrels

# ==================== WIKICLIR DATASET ====================
def load_wikiclir_data(language_pair='en/simple', test_size=0.2):
    """
    Load WikiCLIR dataset
    Returns: queries, corpus, qrels, split indices
    """
    print(f"Loading WikiCLIR {language_pair}...")
    dataset = ir_datasets.load(f'wikiclir/{language_pair}')
    
    queries = {}
    corpus = {}
    qrels = defaultdict(list)
    
    # Load queries
    for query in dataset.queries_iter():
        queries[query.query_id] = query.text
    
    # Load documents
    for doc in dataset.docs_iter():
        corpus[doc.doc_id] = doc.text
    
    # Load relevance judgments
    for qrel in dataset.qrels_iter():
        if qrel.relevance > 0:  # Only consider relevant documents
            qrels[qrel.query_id].append(qrel.doc_id)
    
    # Create train/test split
    query_ids = list(queries.keys())
    np.random.shuffle(query_ids)
    split_idx = int(len(query_ids) * (1 - test_size))
    
    train_qids = query_ids[:split_idx]
    test_qids = query_ids[split_idx:]
    
    print(f"Loaded {len(queries)} queries, {len(corpus)} documents")
    print(f"Train: {len(train_qids)} queries, Test: {len(test_qids)} queries")
    
    return queries, corpus, qrels, train_qids, test_qids


# ==================== VOCABULARY BUILDING ====================
def build_vocabulary(tokenized_texts: List[List[str]], 
                     min_freq: int = 3, max_vocab_size: int = 10000) -> Dict:
    """
    Build vocabulary from tokenized texts
    """
    print("Building vocabulary...")
    token_freq = defaultdict(int)
    
    for tokens in tokenized_texts:
        for token in set(tokens):  # Count each token once per document
            token_freq[token] += 1
    
    # Filter by frequency
    vocab_tokens = [token for token, freq in token_freq.items() if freq >= min_freq]
    
    # Limit vocabulary size
    if max_vocab_size and len(vocab_tokens) > max_vocab_size:
        vocab_tokens = sorted(vocab_tokens, key=lambda t: token_freq[t], reverse=True)[:max_vocab_size]
    
    # Create vocab dictionaries
    vocab_to_idx = {token: idx for idx, token in enumerate(sorted(vocab_tokens))}
    idx_to_vocab = {idx: token for token, idx in vocab_to_idx.items()}
    
    print(f"Vocabulary size: {len(vocab_to_idx)}")
    return vocab_to_idx, idx_to_vocab


# ==================== WORD EMBEDDINGS ====================
def load_glove_embeddings(glove_path: str, vocab: Dict[str, int]) -> Dict[str, np.ndarray]:
    """
    Load pre-trained GloVe embeddings
    Download from: https://nlp.stanford.edu/projects/glove/
    """
    print(f"Loading GloVe embeddings from {glove_path}...")
    embeddings = {}
    
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            
            if word in vocab:
                vector = np.array(values[1:], dtype='float32')
                embeddings[word] = vector
    
    print(f"Loaded embeddings for {len(embeddings)}/{len(vocab)} vocabulary words")
    return embeddings


def load_word2vec_embeddings(word2vec_path: str, vocab: Dict[str, int]) -> Dict[str, np.ndarray]:
    """
    Load pre-trained word2vec embeddings
    Can use gensim to load binary format
    """
    from gensim.models import KeyedVectors
    
    print(f"Loading word2vec embeddings from {word2vec_path}...")
    w2v_model = KeyedVectors.load_word2vec_format(word2vec_path, binary=True)
    
    embeddings = {}
    for word in vocab:
        if word in w2v_model:
            embeddings[word] = w2v_model[word]
    
    print(f"Loaded embeddings for {len(embeddings)}/{len(vocab)} vocabulary words")
    return embeddings


# ==================== DATA PREPARATION PIPELINE ====================
def prepare_dataset(dataset_name='hotpotqa', split='train', 
                   preprocessing_config=None):
    """
    Complete data preparation pipeline
    """
    # Initialize preprocessor
    if preprocessing_config is None:
        preprocessing_config = {
            'lowercase': True,
            'remove_stopwords': True,
            'stem': True,
            'min_length': 2
        }
    
    preprocessor = TextPreprocessor(**preprocessing_config)
    
    # Load dataset
    if dataset_name == 'hotpotqa':
        queries, corpus, qrels = load_hotpotqa_data(split=split)
        
        # Preprocess queries
        query_texts = [q['text'] for q in queries]
        query_ids = [q['id'] for q in queries]
        tokenized_queries = preprocessor.preprocess_batch(query_texts)
        
        # Preprocess corpus
        corpus_ids = list(corpus.keys())
        corpus_texts = [corpus[doc_id]['text'] for doc_id in corpus_ids]
        tokenized_corpus = preprocessor.preprocess_batch(corpus_texts)
        
    elif dataset_name.startswith('wikiclir'):
        lang_pair = dataset_name.split('_')[1] if '_' in dataset_name else 'en/simple'
        queries, corpus, qrels, train_qids, test_qids = load_wikiclir_data(lang_pair)
        
        # Filter by split
        if split == 'train':
            query_ids = train_qids
        else:
            query_ids = test_qids
        
        query_texts = [queries[qid] for qid in query_ids]
        tokenized_queries = preprocessor.preprocess_batch(query_texts)
        
        # Preprocess corpus
        corpus_ids = list(corpus.keys())
        corpus_texts = [corpus[doc_id] for doc_id in corpus_ids]
        tokenized_corpus = preprocessor.preprocess_batch(corpus_texts)
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Build vocabulary from both queries and corpus
    all_tokenized = tokenized_queries + tokenized_corpus
    vocab_to_idx, idx_to_vocab = build_vocabulary(all_tokenized, min_freq=5,max_vocab_size=5000)
    
    # Prepare data dictionary
    data = {
        'query_ids': query_ids,
        'query_texts': query_texts,
        'tokenized_queries': tokenized_queries,
        'corpus_ids': corpus_ids,
        'corpus_texts': corpus_texts,
        'tokenized_corpus': tokenized_corpus,
        'qrels': qrels,
        'vocab_to_idx': vocab_to_idx,
        'idx_to_vocab': idx_to_vocab,
        'vocab_size': len(vocab_to_idx),
        'preprocessing': preprocessing_config
    }
    
    return data


# ==================== EXAMPLE USAGE ====================
if __name__ == "__main__":
    # Prepare HotpotQA training data
    train_data = prepare_dataset(dataset_name='hotpotqa', split='train')
    
    print("\n=== Dataset Statistics ===")
    print(f"Number of queries: {len(train_data['query_ids'])}")
    print(f"Number of documents: {len(train_data['corpus_ids'])}")
    print(f"Vocabulary size: {train_data['vocab_size']}")
    print(f"Preprocessing: {train_data['preprocessing']}")
    
    # Example query
    print("\n=== Example Query ===")
    print(f"Original: {train_data['query_texts'][0]}")
    print(f"Tokenized: {train_data['tokenized_queries'][0][:20]}...")  # First 20 tokens
    
    # Example document
    print("\n=== Example Document ===")
    print(f"Original: {train_data['corpus_texts'][0][:200]}...")  # First 200 chars
    print(f"Tokenized: {train_data['tokenized_corpus'][0][:20]}...")  # First 20 tokens