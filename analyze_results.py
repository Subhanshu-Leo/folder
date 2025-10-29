import json
import matplotlib.pyplot as plt
import seaborn as sns

# Load results
with open('results/all_results.json') as f:
    results = json.load(f)

# 1. Rank Study Plot
ranks = [50, 100, 200]
triplet_scores = [0.1773, 0.2809, 0.3559]
infonce_scores = [0.1788, 0.2665, 0.3505]

plt.figure(figsize=(10, 6))
plt.plot(ranks, triplet_scores, marker='o', label='Triplet', linewidth=2, markersize=10)
plt.plot(ranks, infonce_scores, marker='s', label='InfoNCE', linewidth=2, markersize=10)
plt.axhline(y=0.6526, color='r', linestyle='--', label='BM25 Baseline')
plt.axhline(y=0.3759, color='g', linestyle='--', label='BERT Baseline')
plt.xlabel('Rank (m)', fontsize=12)
plt.ylabel('NDCG@10', fontsize=12)
plt.title('Effect of Rank on Translation Matrix Performance', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.savefig('results/rank_study.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Method Comparison
methods = ['BM25', 'BERT', 'T(200)\nTriplet', 'T(200)\nInfoNCE', 
           'WordNet\nInfoNCE', 'GloVe\nInfoNCE']
scores = [0.6526, 0.3759, 0.3559, 0.3505, 0.2936, 0.2857]

plt.figure(figsize=(12, 6))
colors = ['#2ecc71', '#3498db', '#e74c3c','#e67e22', '#9b59b6', '#1abc9c']
bars = plt.bar(methods, scores, color=colors, alpha=0.8, edgecolor='black')
plt.ylabel('NDCG@10', fontsize=12)
plt.title('Comparison of All Methods', fontsize=14)
plt.ylim(0, 0.7)
plt.grid(True, axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}',
             ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('results/method_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("Plots saved!")