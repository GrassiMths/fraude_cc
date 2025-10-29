import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=== COMEÇANDO ANALISE DE FRAUDE ===")

df = pd.read_csv('dados/creditcard.csv')

print(f"Tamanho dos dados: {df.shape}")
print(f"Fraudes: {df['Class'].sum()} ({df['Class'].mean()*100:.3f}%)")

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

selector = SelectKBest(score_func=f_classif, k=15)
X_train_sel = selector.fit_transform(X_train_scaled, y_train)
X_test_sel = selector.transform(X_test_scaled)

print(f"Features selecionadas: {X_train_sel.shape[1]}")

tecnicas = ['original', 'smote', 'undersample']
resultados_sampling = {}

for tecnica in tecnicas:
    if tecnica == 'original':
        X_bal, y_bal = X_train_sel, y_train
    elif tecnica == 'smote':
        sm = SMOTE(random_state=42)
        X_bal, y_bal = sm.fit_resample(X_train_sel, y_train)
    else:
        rus = RandomUnderSampler(random_state=42)
        X_bal, y_bal = rus.fit_resample(X_train_sel, y_train)
    
    model_test = RandomForestClassifier(n_estimators=50, random_state=42)
    model_test.fit(X_bal, y_bal)
    pred = model_test.predict(X_test_sel)
    f1 = f1_score(y_test, pred, average='macro')
    resultados_sampling[tecnica] = f1
    print(f"{tecnica}: f1 = {f1:.4f}")

melhor_tec = max(resultados_sampling, key=resultados_sampling.get)
print(f"Melhor tecnica: {melhor_tec}")

if melhor_tec == 'smote':
    sm = SMOTE(random_state=42)
    X_final, y_final = sm.fit_resample(X_train_sel, y_train)
elif melhor_tec == 'undersample':
    rus = RandomUnderSampler(random_state=42)
    X_final, y_final = rus.fit_resample(X_train_sel, y_train)
else:
    X_final, y_final = X_train_sel, y_train

print("Ajustando modelos...")

rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5]
}

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear']
}

xgb_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1]
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params,
    n_iter=5,
    cv=3,
    random_state=42,
    n_jobs=-1
)
rf_search.fit(X_final, y_final)

svm_search = RandomizedSearchCV(
    SVC(random_state=42, probability=True),
    svm_params,
    n_iter=4,
    cv=3,
    random_state=42,
    n_jobs=-1
)
svm_search.fit(X_final, y_final)

xgb_search = RandomizedSearchCV(
    XGBClassifier(random_state=42),
    xgb_params,
    n_iter=5,
    cv=3,
    random_state=42,
    n_jobs=-1
)
xgb_search.fit(X_final, y_final)

melhor_rf = rf_search.best_estimator_
melhor_svm = svm_search.best_estimator_
melhor_xgb = xgb_search.best_estimator_

ensemble = VotingClassifier(
    estimators=[
        ('rf', melhor_rf),
        ('xgb', melhor_xgb),
        ('svm', melhor_svm)
    ],
    voting='soft'
)
ensemble.fit(X_final, y_final)

modelos = {
    'Random Forest': melhor_rf,
    'SVM': melhor_svm,
    'XGBoost': melhor_xgb,
    'Ensemble': ensemble
}

resultados_finais = {}

print("\n=== RESULTADOS FINAIS ===")
for nome, model in modelos.items():
    preds = model.predict(X_test_sel)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')
    resultados_finais[nome] = f1
    
    print(f"\n--- {nome} ---")
    print(f"Acurácia: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(confusion_matrix(y_test, preds))

melhor_modelo_nome = max(resultados_finais, key=resultados_finais.get)
melhor_modelo = modelos[melhor_modelo_nome]

print(f"\n>>> MELHOR MODELO: {melhor_modelo_nome} <<<")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
nomes = list(resultados_sampling.keys())
valores = list(resultados_sampling.values())
plt.bar(nomes, valores)
plt.title('Técnicas de Balanceamento')
plt.ylabel('F1-Score')

plt.subplot(1, 2, 2)
nomes_mod = list(resultados_finais.keys())
valores_mod = list(resultados_finais.values())
plt.bar(nomes_mod, valores_mod)
plt.title('Comparação de Modelos')
plt.xticks(rotation=45)
plt.ylabel('F1-Score')

plt.tight_layout()
plt.savefig('resultados/comparacao.png', dpi=150, bbox_inches='tight')

pred_final = melhor_modelo.predict(X_test_sel)
print("\n=== RELATORIO FINAL ===")
print(classification_report(y_test, pred_final))

cm = confusion_matrix(y_test, pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Matriz de Confusão - Modelo Final')
plt.ylabel('Real')
plt.xlabel('Predito')
plt.savefig('resultados/matriz_confusao.png', dpi=150, bbox_inches='tight')

if hasattr(melhor_modelo, 'feature_importances_'):
    importancias = melhor_modelo.feature_importances_
    plt.figure(figsize=(8, 6))
    indices = np.argsort(importancias)[::-1][:10]
    plt.barh(range(10), importancias[indices])
    plt.yticks(range(10), [f'Feature {i}' for i in indices])
    plt.title('Top 10 Features Mais Importantes')
    plt.xlabel('Importância')
    plt.gca().invert_yaxis()
    plt.savefig('resultados/features_importantes.png', dpi=150, bbox_inches='tight')

print("\n=== ANALISE CONCLUIDA ===")
print(f"Melhor técnica: {melhor_tec}")
print(f"Melhor modelo: {melhor_modelo_nome}")
print(f"Melhor F1-Score: {resultados_finais[melhor_modelo_nome]:.4f}")