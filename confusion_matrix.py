import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

# Your confusion matrix data
cm = np.array([[17, 0, 1],
               [1, 32, 2], 
               [2, 12, 3]])

class_names = ['High Risk', 'Low Risk', 'Mid Risk']

# Create a larger figure to accommodate text
plt.figure(figsize=(10, 8))

# Create heatmap with adjusted parameters
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Number of Predictions'},
            annot_kws={'size': 12})  # Increase annotation font size

plt.title('Confusion Matrix - Pregnancy Risk Prediction', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Label', fontsize=14, labelpad=10)
plt.ylabel('True Label', fontsize=14, labelpad=10)

# Rotate x-axis labels for better readability
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# Add accuracy text with better positioning
total = np.sum(cm)
accuracy = np.trace(cm) / total
plt.text(0.5, -0.15, f'Overall Accuracy: {accuracy:.1%}', 
         transform=plt.gca().transAxes, fontsize=12, ha='center',
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

# Adjust layout to prevent cutting off elements
plt.tight_layout()

# Save with higher DPI and proper bounding box
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()