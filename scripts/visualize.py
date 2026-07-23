import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

FEATURES = r'C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\data\features.csv'
FIGDIR   = r'C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\figures'

df = pd.read_csv(FEATURES)
X  = df.drop('Label', axis=1)
y  = df['Label']

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM':                 SVC(kernel='rbf', C=1.0, gamma='scale', probability=True),
    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)

print('Models trained successfully...')

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, models.items()):
    pred = model.predict(X_test)
    acc  = round((pred == y_test).mean() * 100, 2)
    cm   = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Non-Toxic', 'Toxic'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name + '\nAccuracy: ' + str(acc) + '%', fontsize=11)

plt.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGDIR + '\\confusion_matrices.png', dpi=150)
plt.close()
print('Saved: confusion_matrices.png')

accuracies = {}
for name, model in models.items():
    pred = model.predict(X_test)
    accuracies[name] = (pred == y_test).mean()

plt.figure(figsize=(7, 5))
colors = ['#4C72B0', '#DD8452', '#55A868']
bars   = plt.bar(list(accuracies.keys()), list(accuracies.values()), color=colors, width=0.5)

for bar, acc in zip(bars, accuracies.values()):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, str(round(acc * 100, 2)) + '%', ha='center', fontsize=11, fontweight='bold')

plt.ylim(0, 1.1)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Model Accuracy Comparison', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGDIR + '\\accuracy_comparison.png', dpi=150)
plt.close()
print('Saved: accuracy_comparison.png')

rf            = models['Random Forest']
importances   = rf.feature_importances_
feature_names = list(df.drop('Label', axis=1).columns)
indices       = np.argsort(importances)[::-1][:10]

plt.figure(figsize=(10, 5))
plt.bar(range(10), importances[indices], color='#55A868')
plt.xticks(range(10), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.ylabel('Importance Score', fontsize=12)
plt.title('Top 10 Most Important Features (Random Forest)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGDIR + '\\feature_importance.png', dpi=150)
plt.close()
print('Saved: feature_importance.png')

plt.figure(figsize=(8, 6))
colors = ['#4C72B0', '#DD8452', '#55A868']
for (name, model), color in zip(models.items(), colors):
    proba       = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc     = round(auc(fpr, tpr), 2)
    plt.plot(fpr, tpr, color=color, lw=2, label=name + ' (AUC = ' + str(roc_auc) + ')')

plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves', fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.tight_layout()
plt.savefig(FIGDIR + '\\roc_curves.png', dpi=150)
plt.close()
print('Saved: roc_curves.png')

train_sizes, train_scores, test_scores = learning_curve(RandomForestClassifier(n_estimators=200, random_state=42), X_scaled, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy')

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
test_mean  = test_scores.mean(axis=1)
test_std   = test_scores.std(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, 'o-', color='#55A868', label='Training Accuracy')
plt.plot(train_sizes, test_mean,  'o-', color='#4C72B0', label='Validation Accuracy')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='#55A868')
plt.fill_between(train_sizes, test_mean  - test_std,  test_mean  + test_std,  alpha=0.1, color='#4C72B0')
plt.xlabel('Training Set Size', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Learning Curve - Random Forest', fontsize=13, fontweight='bold')
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(FIGDIR + '\\learning_curve.png', dpi=150)
plt.close()
print('Saved: learning_curve.png')

cv      = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv_data = []
labels  = []

for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    cv_data.append(scores)
    labels.append(name)

plt.figure(figsize=(8, 5))
bp = plt.boxplot(cv_data, labels=labels, patch_artist=True, medianprops=dict(color='black', linewidth=2))

colors = ['#4C72B0', '#DD8452', '#55A868']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

plt.ylabel('Accuracy', fontsize=12)
plt.title('10-Fold Cross Validation - Model Comparison', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGDIR + '\\cv_boxplot.png', dpi=150)
plt.close()
print('Saved: cv_boxplot.png')

print('All 6 figures generated successfully!')
