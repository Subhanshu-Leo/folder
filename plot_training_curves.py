"""
Extract training curves from the experiment output
"""
import re
import matplotlib.pyplot as plt
import json

# Your experiment output (paste the content from the document you shared)
log_text = """
[Your full experiment output here]
"""

def extract_training_data(log_text):
    """Extract epoch, loss, and validation scores from log"""
    
    # Pattern for training epochs
    pattern = r'Epoch (\d+)/\d+, Loss: ([\d.]+)(?:, Val NDCG@10: ([\d.]+))?'
    
    # Store results by task and method
    results = {
        'task2_rank50_triplet': {'epochs': [], 'losses': [], 'val_scores': []},
        'task2_rank50_infonce': {'epochs': [], 'losses': [], 'val_scores': []},
        'task2_rank100_triplet': {'epochs': [], 'losses': [], 'val_scores': []},
        'task2_rank100_infonce': {'epochs': [], 'losses': [], 'val_scores': []},
        'task2_rank200_triplet': {'epochs': [], 'losses': [], 'val_scores': []},
        'task2_rank200_infonce': {'epochs': [], 'losses': [], 'val_scores': []},
        'task3_triplet': {'epochs': [], 'losses': []},
        'task3_infonce': {'epochs': [], 'losses': []},
        'task4_triplet': {'epochs': [], 'losses': []},
        'task4_infonce': {'epochs': [], 'losses': []},
    }
    
    current_task = None
    
    # Identify task sections
    lines = log_text.split('\n')
    for i, line in enumerate(lines):
        # Identify which task we're in
        if 'Testing rank m = 50' in line:
            current_section = 'rank50'
        elif 'Testing rank m = 100' in line:
            current_section = 'rank100'
        elif 'Testing rank m = 200' in line:
            current_section = 'rank200'
        elif 'TASK 3: WORDNET' in line:
            current_section = 'wordnet'
        elif 'TASK 4: WORD2VEC' in line:
            current_section = 'glove'
        
        if 'Training with Triplet Loss' in line:
            if current_section == 'rank50':
                current_task = 'task2_rank50_triplet'
            elif current_section == 'rank100':
                current_task = 'task2_rank100_triplet'
            elif current_section == 'rank200':
                current_task = 'task2_rank200_triplet'
            elif current_section == 'wordnet':
                current_task = 'task3_triplet'
            elif current_section == 'glove':
                current_task = 'task4_triplet'
                
        elif 'Training with InfoNCE Loss' in line:
            if current_section == 'rank50':
                current_task = 'task2_rank50_infonce'
            elif current_section == 'rank100':
                current_task = 'task2_rank100_infonce'
            elif current_section == 'rank200':
                current_task = 'task2_rank200_infonce'
            elif current_section == 'wordnet':
                current_task = 'task3_infonce'
            elif current_section == 'glove':
                current_task = 'task4_infonce'
        
        # Extract epoch data
        match = re.search(pattern, line)
        if match and current_task:
            epoch = int(match.group(1))
            loss = float(match.group(2))
            val_score = float(match.group(3)) if match.group(3) else None
            
            results[current_task]['epochs'].append(epoch)
            results[current_task]['losses'].append(loss)
            if val_score:
                results[current_task]['val_scores'].append(val_score)
    
    return results

# Manually input the data from your results
training_data = {
    'task2_rank50_triplet': {
        'epochs': list(range(1, 10)),
        'losses': [1.0804, 2.7865, 3.9143, 5.5629, 6.8307, 7.3009, 8.2576, 9.3336, 9.5693],
        'val_scores': [0.1299, 0.1588, 0.1564, 0.1661, 0.1712, 0.1787, 0.1519, 0.1756, 0.1689]
    },
    'task2_rank50_infonce': {
        'epochs': list(range(1, 10)),
        'losses': [17.2517, 48.8698, 77.3820, 98.6799, 125.7876, 141.5471, 160.9844, 186.3101, 178.0111],
        'val_scores': [0.0964, 0.1207, 0.1524, 0.1502, 0.1696, 0.1757, 0.1617, 0.1677, 0.1598]
    },
    'task2_rank100_triplet': {
        'epochs': list(range(1, 11)),
        'losses': [1.5624, 4.3830, 6.6648, 9.5283, 10.7110, 12.9244, 13.7428, 15.4207, 16.7286, 17.7356],
        'val_scores': [0.1797, 0.2203, 0.2320, 0.2449, 0.2477, 0.2686, 0.2861, 0.2792, 0.2838, 0.2865]
    },
    'task2_rank100_infonce': {
        'epochs': list(range(1, 9)),
        'losses': [26.9419, 79.1175, 133.5775, 178.8710, 207.5439, 235.4364, 291.3689, 301.0891],
        'val_scores': [0.2000, 0.2449, 0.2419, 0.2562, 0.2770, 0.2692, 0.2653, 0.2713]
    },
    'task2_rank200_triplet': {
        'epochs': list(range(1, 11)),
        'losses': [2.2977, 7.2349, 11.5302, 16.0287, 20.1032, 21.9651, 23.5138, 26.7882, 31.4692, 31.9543],
        'val_scores': [0.2706, 0.3059, 0.3015, 0.3104, 0.3273, 0.3257, 0.3321, 0.3330, 0.3388, 0.3587]
    },
    'task2_rank200_infonce': {
        'epochs': list(range(1, 11)),
        'losses': [38.7199, 128.2242, 230.4349, 321.7769, 394.6246, 469.2808, 550.3230, 582.8372, 632.4968, 622.5640],
        'val_scores': [0.2645, 0.3260, 0.3142, 0.3181, 0.3395, 0.3296, 0.3511, 0.3616, 0.3640, 0.3555]
    },
    'task3_triplet': {
        'epochs': list(range(1, 11)),
        'losses': [1.5918, 4.3628, 6.8779, 9.4793, 11.1170, 13.2935, 14.7574, 15.7309, 17.4826, 17.7660]
    },
    'task3_infonce': {
        'epochs': list(range(1, 11)),
        'losses': [27.1012, 78.7534, 133.7025, 181.1061, 210.9508, 253.3986, 288.8827, 306.5055, 338.4443, 349.6903]
    },
    'task4_triplet': {
        'epochs': list(range(1, 11)),
        'losses': [1.4399, 4.1211, 6.6572, 9.1466, 10.9468, 12.7451, 15.6964, 14.9818, 17.2922, 17.9218]
    },
    'task4_infonce': {
        'epochs': list(range(1, 11)),
        'losses': [27.3612, 77.8414, 141.9924, 182.1423, 219.1831, 242.0060, 284.8557, 303.9397, 343.9229, 365.8232]
    }
}

# Plot Training Curves
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Training Loss Curves for All Tasks', fontsize=16, fontweight='bold')

# Task 2 - Rank 50
ax = axes[0, 0]
ax.plot(training_data['task2_rank50_triplet']['epochs'], 
        training_data['task2_rank50_triplet']['losses'], 
        'o-', label='Triplet', linewidth=2)
ax.plot(training_data['task2_rank50_infonce']['epochs'], 
        training_data['task2_rank50_infonce']['losses'], 
        's-', label='InfoNCE', linewidth=2)
ax.set_title('Task 2: Rank 50', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# Task 2 - Rank 100
ax = axes[0, 1]
ax.plot(training_data['task2_rank100_triplet']['epochs'], 
        training_data['task2_rank100_triplet']['losses'], 
        'o-', label='Triplet', linewidth=2)
ax.plot(training_data['task2_rank100_infonce']['epochs'], 
        training_data['task2_rank100_infonce']['losses'], 
        's-', label='InfoNCE', linewidth=2)
ax.set_title('Task 2: Rank 100', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# Task 2 - Rank 200
ax = axes[0, 2]
ax.plot(training_data['task2_rank200_triplet']['epochs'], 
        training_data['task2_rank200_triplet']['losses'], 
        'o-', label='Triplet', linewidth=2)
ax.plot(training_data['task2_rank200_infonce']['epochs'], 
        training_data['task2_rank200_infonce']['losses'], 
        's-', label='InfoNCE', linewidth=2)
ax.set_title('Task 2: Rank 200', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# Task 3 - WordNet
ax = axes[1, 0]
ax.plot(training_data['task3_triplet']['epochs'], 
        training_data['task3_triplet']['losses'], 
        'o-', label='Triplet', linewidth=2, color='purple')
ax.plot(training_data['task3_infonce']['epochs'], 
        training_data['task3_infonce']['losses'], 
        's-', label='InfoNCE', linewidth=2, color='orange')
ax.set_title('Task 3: WordNet Constraints', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# Task 4 - GloVe
ax = axes[1, 1]
ax.plot(training_data['task4_triplet']['epochs'], 
        training_data['task4_triplet']['losses'], 
        'o-', label='Triplet', linewidth=2, color='green')
ax.plot(training_data['task4_infonce']['epochs'], 
        training_data['task4_infonce']['losses'], 
        's-', label='InfoNCE', linewidth=2, color='red')
ax.set_title('Task 4: GloVe Constraints', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# Hide the last subplot
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
print("Training curves saved to results/training_curves.png")
plt.show()

# Plot Validation Curves
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Validation NDCG@10 During Training', fontsize=16, fontweight='bold')

# Rank 50
ax = axes[0]
ax.plot(training_data['task2_rank50_triplet']['epochs'], 
        training_data['task2_rank50_triplet']['val_scores'], 
        'o-', label='Triplet', linewidth=2, markersize=8)
ax.plot(training_data['task2_rank50_infonce']['epochs'], 
        training_data['task2_rank50_infonce']['val_scores'], 
        's-', label='InfoNCE', linewidth=2, markersize=8)
ax.set_title('Rank 50', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation NDCG@10')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.4)

# Rank 100
ax = axes[1]
ax.plot(training_data['task2_rank100_triplet']['epochs'], 
        training_data['task2_rank100_triplet']['val_scores'], 
        'o-', label='Triplet', linewidth=2, markersize=8)
ax.plot(training_data['task2_rank100_infonce']['epochs'], 
        training_data['task2_rank100_infonce']['val_scores'], 
        's-', label='InfoNCE', linewidth=2, markersize=8)
ax.set_title('Rank 100', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation NDCG@10')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.4)

# Rank 200
ax = axes[2]
ax.plot(training_data['task2_rank200_triplet']['epochs'], 
        training_data['task2_rank200_triplet']['val_scores'], 
        'o-', label='Triplet', linewidth=2, markersize=8)
ax.plot(training_data['task2_rank200_infonce']['epochs'], 
        training_data['task2_rank200_infonce']['val_scores'], 
        's-', label='InfoNCE', linewidth=2, markersize=8)
ax.set_title('Rank 200', fontsize=12, fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation NDCG@10')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.4)

plt.tight_layout()
plt.savefig('results/validation_curves.png', dpi=300, bbox_inches='tight')
print("Validation curves saved to results/validation_curves.png")
plt.show()

print("\nAll plots generated successfully!")