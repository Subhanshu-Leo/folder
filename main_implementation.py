import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import json
from tqdm import tqdm

# ==================== SPARSE REPRESENTATION ====================
class BM25Vectorizer:
    """BM25 implementation for sparse retrieval"""
    def __init__(self, k1=1.5, b=0.75, vocab=None):
        self.k1 = k1
        self.b = b
        self.vocab = vocab  # Allow external vocabulary
        self.idf = {}
        self.avgdl = 0
        self.doc_lens = []
        
    def fit(self, documents: List[List[str]]):
        """Build vocabulary and compute IDF scores"""
        # Build vocabulary only if not provided
        if self.vocab is None:
            vocab_set = set()
            for doc in documents:
                vocab_set.update(doc)
            self.vocab = {word: idx for idx, word in enumerate(sorted(vocab_set))}
        
        self.vocab_size = len(self.vocab)
        
        # Compute IDF
        N = len(documents)
        df = defaultdict(int)
        self.doc_lens = [len(doc) for doc in documents]
        self.avgdl = sum(self.doc_lens) / N if N > 0 else 0
        
        for doc in documents:
            unique_tokens = set(doc)
            for token in unique_tokens:
                if token in self.vocab:  # Only count tokens in vocabulary
                    df[token] += 1
        
        for token, doc_freq in df.items():
            if token in self.vocab:
                self.idf[token] = np.log((N - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
    
    def transform(self, texts: List[List[str]]) -> torch.Tensor:
        """Convert texts to BM25 sparse vectors"""
        vectors = torch.zeros(len(texts), self.vocab_size)
        
        for i, tokens in enumerate(texts):
            doc_len = len(tokens)
            if doc_len == 0:
                continue
                
            tf = defaultdict(int)
            for token in tokens:
                if token in self.vocab:  # Only process tokens in vocabulary
                    tf[token] += 1
            
            for token, freq in tf.items():
                if token in self.vocab:
                    idx = self.vocab[token]
                    idf = self.idf.get(token, 0)
                    numerator = freq * (self.k1 + 1)
                    denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                    vectors[i, idx] = idf * (numerator / denominator)
        
        return vectors


# ==================== DENSE REPRESENTATION ====================
from transformers import AutoTokenizer, AutoModel

class BERTEncoder:
    """BERT-based dense encoder"""
    def __init__(self, model_name='bert-base-uncased', pooling='mean'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.pooling = pooling
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def encode(self, texts: List[str], batch_size=32) -> torch.Tensor:
        """Encode texts to dense vectors"""
        self.model.eval()
        all_embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                inputs = self.tokenizer(batch_texts, padding=True, truncation=True, 
                                       return_tensors='pt', max_length=512)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                
                if self.pooling == 'mean':
                    # Mean pooling
                    mask = inputs['attention_mask'].unsqueeze(-1)
                    embeddings = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
                elif self.pooling == 'cls':
                    # CLS token
                    embeddings = outputs.last_hidden_state[:, 0, :]
                else:
                    raise ValueError(f"Unknown pooling: {self.pooling}")
                
                all_embeddings.append(embeddings.cpu())
        
        return torch.cat(all_embeddings, dim=0)


# ==================== TASK 2: TRANSLATION MATRIX ====================
class TranslationMatrix(nn.Module):
    """Learnable translation matrix with low-rank factorization"""
    def __init__(self, vocab_size: int, rank: int = 100):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        
        # Low-rank factorization: T = A^T A
        # A has shape (vocab_size, rank)
        self.A = nn.Parameter(torch.randn(vocab_size, rank) * 0.01)
        
    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity: q^T T x where T = A^T A
        q: (batch_size, vocab_size)
        x: (batch_size, vocab_size) or (num_docs, vocab_size)
        """
        # q^T A
        q_embed = torch.matmul(q, self.A)  # (batch_size, rank)
        
        # A^T x
        x_embed = torch.matmul(x, self.A)  # (batch_size or num_docs, rank)
        
        # Compute similarity
        if q.shape[0] == x.shape[0]:
            # Same batch size - element-wise
            sim = (q_embed * x_embed).sum(dim=-1)  # (batch_size,)
        else:
            # Different sizes - matrix multiplication
            sim = torch.matmul(q_embed, x_embed.T)  # (batch_size, num_docs)
        
        return sim
    
    def get_T(self) -> torch.Tensor:
        """Get the full translation matrix T = A^T A"""
        return torch.matmul(self.A.T, self.A)


# ==================== TASK 3: WORDNET CONSTRAINTS ====================
from nltk.corpus import wordnet as wn

class WordNetConstrainedMatrix(nn.Module):
    """Translation matrix with WordNet constraints"""
    def __init__(self, vocab_size: int, rank: int, vocab_to_idx: Dict[str, int], 
                 idx_to_vocab: Dict[int, str]):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.A = nn.Parameter(torch.randn(vocab_size, rank) * 0.01)
        
        # Create constraint mask based on WordNet
        self.register_buffer('mask', self._create_wordnet_mask(vocab_to_idx, idx_to_vocab))
    
    def _create_wordnet_mask(self, vocab_to_idx: Dict[str, int], 
                            idx_to_vocab: Dict[int, str]) -> torch.Tensor:
        """Create binary mask where 1 = allowed pair, 0 = forbidden"""
        mask = torch.zeros(self.vocab_size, self.vocab_size)
        
        print("Creating WordNet constraint mask...")
        for i in tqdm(range(self.vocab_size)):
            word_i = idx_to_vocab.get(i, '')
            synsets_i = wn.synsets(word_i)
            
            if not synsets_i:
                continue
            
            # Get synonyms and hypernyms/hyponyms
            related_words = set()
            for syn in synsets_i:
                # Synonyms
                for lemma in syn.lemmas():
                    related_words.add(lemma.name().lower())
                
                # Hypernyms
                for hyper in syn.hypernyms():
                    for lemma in hyper.lemmas():
                        related_words.add(lemma.name().lower())
                
                # Hyponyms
                for hypo in syn.hyponyms():
                    for lemma in hypo.lemmas():
                        related_words.add(lemma.name().lower())
            
            # Set mask to 1 for related words
            for word_j in related_words:
                if word_j in vocab_to_idx:
                    j = vocab_to_idx[word_j]
                    mask[i, j] = 1
        
        # Make symmetric and add diagonal
        mask = (mask + mask.T).clamp(0, 1)
        mask.fill_diagonal_(1)
        
        return mask
    
    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Apply mask to T
        T = torch.matmul(self.A.T, self.A)  # (vocab_size, vocab_size)
        T = T * self.mask
        
        # q^T T x
        sim = torch.matmul(torch.matmul(q, T), x.T)
        return sim.squeeze()


# ==================== TASK 4: WORD2VEC/GLOVE CONSTRAINTS ====================
class Word2VecConstrainedMatrix(nn.Module):
    """Translation matrix with word2vec/GloVe constraints"""
    def __init__(self, vocab_size: int, rank: int, word_embeddings: Dict[str, np.ndarray],
                 vocab_to_idx: Dict[str, int], idx_to_vocab: Dict[int, str], k: int = 10):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.A = nn.Parameter(torch.randn(vocab_size, rank) * 0.01)
        
        # Create constraint mask based on nearest neighbors
        self.register_buffer('mask', self._create_nn_mask(word_embeddings, vocab_to_idx, 
                                                          idx_to_vocab, k))
    
    def _create_nn_mask(self, word_embeddings: Dict[str, np.ndarray],
                       vocab_to_idx: Dict[str, int], idx_to_vocab: Dict[int, str],
                       k: int) -> torch.Tensor:
        """Create mask based on top-k nearest neighbors"""
        mask = torch.zeros(self.vocab_size, self.vocab_size)
        
        # Build embedding matrix for vocabulary
        embed_dim = next(iter(word_embeddings.values())).shape[0]
        vocab_embeds = np.zeros((self.vocab_size, embed_dim))
        valid_indices = []
        
        for idx in range(self.vocab_size):
            word = idx_to_vocab.get(idx, '')
            if word in word_embeddings:
                vocab_embeds[idx] = word_embeddings[word]
                valid_indices.append(idx)
        
        vocab_embeds = torch.tensor(vocab_embeds, dtype=torch.float32)
        
        print(f"Creating top-{k} nearest neighbor mask...")
        for i in tqdm(valid_indices):
            # Compute cosine similarity
            embed_i = vocab_embeds[i:i+1]  # (1, dim)
            sims = F.cosine_similarity(embed_i, vocab_embeds, dim=1)  # (vocab_size,)
            
            # Get top-k neighbors
            topk_vals, topk_indices = torch.topk(sims, k + 1)  # +1 to include self
            
            # Set mask
            for j in topk_indices:
                mask[i, j] = 1
        
        # Make symmetric
        mask = (mask + mask.T).clamp(0, 1)
        
        return mask
    
    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        T = torch.matmul(self.A.T, self.A)
        T = T * self.mask
        sim = torch.matmul(torch.matmul(q, T), x.T)
        return sim.squeeze()


# ==================== LOSS FUNCTIONS ====================
def triplet_loss(q_emb: torch.Tensor, pos_emb: torch.Tensor, 
                neg_emb: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """
    Triplet loss: max(0, m + sim(q, neg) - sim(q, pos))
    """
    pos_sim = (q_emb * pos_emb).sum(dim=-1)
    neg_sim = (q_emb * neg_emb).sum(dim=-1)
    loss = torch.clamp(margin + neg_sim - pos_sim, min=0)
    return loss.mean()


def infonce_loss(q_emb: torch.Tensor, pos_emb: torch.Tensor, 
                neg_embs: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """
    InfoNCE contrastive loss
    q_emb: (batch_size, dim)
    pos_emb: (batch_size, dim)
    neg_embs: (batch_size, num_negatives, dim)
    """
    batch_size = q_emb.shape[0]
    
    # Positive similarity
    pos_sim = (q_emb * pos_emb).sum(dim=-1) / temperature  # (batch_size,)
    
    # Negative similarities
    neg_sim = torch.bmm(neg_embs, q_emb.unsqueeze(-1)).squeeze(-1) / temperature  # (batch_size, num_neg)
    
    # Concatenate positive and negatives
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (batch_size, 1 + num_neg)
    
    # Labels are 0 (first position is positive)
    labels = torch.zeros(batch_size, dtype=torch.long, device=q_emb.device)
    
    loss = F.cross_entropy(logits, labels)
    return loss


# ==================== TRAINING UTILITIES ====================
class IRDataset(Dataset):
    """Information Retrieval Dataset"""
    def __init__(self, queries, query_vectors, corpus_vectors, 
                 relevance_labels, corpus_ids):
        self.queries = queries
        self.query_vectors = query_vectors
        self.corpus_vectors = corpus_vectors
        self.relevance_labels = relevance_labels  # Dict[query_id] -> List[relevant_doc_ids]
        self.corpus_ids = corpus_ids
        
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        query_vec = self.query_vectors[idx]
        query_id = idx
        
        # Get positive document
        relevant_docs = self.relevance_labels.get(query_id, [])
        if not relevant_docs:
            # Use random doc as positive if no labels
            pos_idx = np.random.randint(len(self.corpus_vectors))
        else:
            pos_doc_id = np.random.choice(relevant_docs)
            pos_idx = self.corpus_ids.index(pos_doc_id)
        
        pos_vec = self.corpus_vectors[pos_idx]
        
        # Get negative document (random, not in relevant set)
        neg_idx = np.random.randint(len(self.corpus_vectors))
        while neg_idx in [self.corpus_ids.index(d) for d in relevant_docs]:
            neg_idx = np.random.randint(len(self.corpus_vectors))
        
        neg_vec = self.corpus_vectors[neg_idx]
        
        return query_vec, pos_vec, neg_vec


def train_model(model, train_loader, optimizer, loss_fn, device, epochs=10,
                val_query_vecs=None, val_corpus_vecs=None, val_qrels=None,
                val_query_ids=None, val_corpus_ids=None):
    """Generic training loop with validation"""
    model.to(device)
    
    # Initialize tracking
    train_losses = []
    val_scores = []
    best_val_score = 0
    patience_counter = 0
    patience = 3  # Stop if no improvement for 3 epochs
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        total_loss = 0
        
        for batch_idx, (q_vec, pos_vec, neg_vec) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")):
            q_vec = q_vec.to(device)
            pos_vec = pos_vec.to(device)
            neg_vec = neg_vec.to(device)
            
            optimizer.zero_grad()
            
            if loss_fn == 'triplet':
                # For translation matrix models
                if hasattr(model, 'A'):
                    q_emb = torch.matmul(q_vec, model.A)
                    pos_emb = torch.matmul(pos_vec, model.A)
                    neg_emb = torch.matmul(neg_vec, model.A)
                    loss = triplet_loss(q_emb, pos_emb, neg_emb)
                else:
                    loss = triplet_loss(q_vec, pos_vec, neg_vec)
            else:  # infonce
                q_emb = torch.matmul(q_vec, model.A)
                pos_emb = torch.matmul(pos_vec, model.A)
                neg_emb = torch.matmul(neg_vec, model.A).unsqueeze(1)
                loss = infonce_loss(q_emb, pos_emb, neg_emb)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # Validation phase (if validation data provided)
        val_ndcg = None
        if val_query_vecs is not None:
            model.eval()
            with torch.no_grad():
                from evaluation import evaluate_with_translation_matrix
                val_results = evaluate_with_translation_matrix(
                    model=model,
                    query_vectors=val_query_vecs,
                    corpus_vectors=val_corpus_vecs,
                    qrels=val_qrels,
                    query_ids=val_query_ids,
                    corpus_ids=val_corpus_ids,
                    device=device
                )
                val_ndcg = val_results['NDCG@10']
                val_scores.append(val_ndcg)
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val NDCG@10: {val_ndcg:.4f}")
            
            # Early stopping check
            if val_ndcg > best_val_score:
                best_val_score = val_ndcg
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break
        else:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    # Save training history to model
    model.train_losses = train_losses
    model.val_scores = val_scores if val_scores else None
    
    return model

print("Implementation loaded. See data_processing.py and evaluation.py for complete pipeline.")