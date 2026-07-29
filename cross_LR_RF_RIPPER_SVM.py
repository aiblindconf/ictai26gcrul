import pandas as pd
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import wittgenstein as lw

def save_as_transactions(X, y, output_path):
    """
    Transforme les features en transactions d'items numériques.
    Chaque feature possède deux items : un pour la valeur 1, un pour la valeur 0.
    La dernière colonne (classe) est transformée : 1 devient 1, 0 devient 2.
    Chaque transaction se termine par 0.
    """
    transactions = []
    
    # On aligne les index pour combiner X et y
    X_reset = X.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)
    
    # Parcours ligne par ligne
    for i in range(len(X_reset)):
        transaction = []
        
        # 1. Traitement des features (toutes les colonnes sauf la dernière)
        for col_idx, col_name in enumerate(X_reset.columns):
            value = int(X_reset.iloc[i, col_idx])
            # Formule d'association pour les features
            if value == 1:
                item = (2 * col_idx) + 1
            else:
                item = (2 * col_idx) + 2
            transaction.append(str(item))
        
        # 2. Traitement de la classe (dernière colonne)
        # On force les classes en 1 ou 2 (si 1 -> 1, si 0 -> 2)
        class_val = int(y_reset.iloc[i])
        if class_val == 1:
            target_item = "1"
        else:
            target_item = "2"
        transaction.append(target_item)
        
        # 3. Ajout du 0 obligatoire à la fin de la transaction
        transaction.append("0")
        transactions.append(" ".join(transaction))
    
    # Écriture dans le fichier (une transaction par ligne)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(transactions) + "\n")

def run_benchmarks(csv_path):
    if not os.path.exists(csv_path):
        print(f"❌ Erreur : Le fichier {csv_path} est introuvable.")
        return

    # 1. Chargement du CSV
    try:
        df = pd.read_csv(csv_path, sep=None, engine='python')
        df = df.dropna()
        
        if df.shape[1] < 2:
            print(f"❌ Erreur : Séparateur non reconnu. Vérifiez le format du CSV.")
            return
            
        print(f"✅ Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
    except Exception as e:
        print(f"❌ Erreur de lecture : {e}")
        return

    # 2. Préparation des données
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].astype(str).str.strip()

    unique_classes = sorted(y.unique())
    pos_label = '1' if '1' in unique_classes else unique_classes[0]

    # Split avec stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # --- 💾 MODIFICATION : SAUVEGARDE DES TRANSACTIONS (TRAIN & TEST) ---
    base_name = os.path.splitext(csv_path)[0]
    
    train_tx_filename = f"{base_name}.train.cnf"
    test_tx_filename = f"{base_name}.test.cnf"
    
    # Sauvegarde de la partie Training
    save_as_transactions(X_train, y_train, train_tx_filename)
    print(f"💾 Fichier de transactions d'entraînement sauvegardé : {train_tx_filename}")
    
    # Sauvegarde de la partie Testing
    save_as_transactions(X_test, y_test, test_tx_filename)
    print(f"💾 Fichier de transactions de test sauvegardé : {test_tx_filename}")
    # ---------------------------------------------------------------------

    # 3. Modèles
    models = [
        ("Random Forest", RandomForestClassifier(random_state=42)),
        ("Régression Logistique", LogisticRegression(max_iter=5000, random_state=42)),
        ("SVM (Linear)", SVC(kernel='linear', random_state=42)),
        ("RIPPER", lw.RIPPER(random_state=42))
    ]

    print(f"\n--- 🤖 Performances (Pos_class: {pos_label}) ---")
    print(f"{'Modèle':<22} | {'Train Acc':<10} | {'Test Acc':<10}")
    print("-" * 50)

    for name, model in models:
        try:
            if name == "RIPPER":
                model.fit(X_train, y_train, pos_class=pos_label)
            else:
                model.fit(X_train, y_train)

            # Prédictions
            y_train_pred_raw = model.predict(X_train)
            y_test_pred_raw = model.predict(X_test)

            if name == "RIPPER":
                other_labels = [l for l in unique_classes if l != pos_label]
                other_label = other_labels[0] if other_labels else "0"
                y_train_pred = [pos_label if p else other_label for p in y_train_pred_raw]
                y_test_pred = [pos_label if p else other_label for p in y_test_pred_raw]
            else:
                y_train_pred = y_train_pred_raw
                y_test_pred = y_test_pred_raw

            train_acc = accuracy_score(y_train, y_train_pred) * 100
            test_acc = accuracy_score(y_test, y_test_pred) * 100

            print(f"{name:<22} | {train_acc:>8.2f}% | {test_acc:>8.2f}%")
            
            # --- 💾 MODIFICATION : REGLÈ DE L'SVM LINEAIRE ---
            if name == "SVM (Linear)":
                print("\n📈 Règle de décision SVM Linéaire :")
                # Récupération des coefficients (w) et de l'intercept (b)
                weights = model.coef_[0]
                intercept = model.intercept_[0]
                features = X_train.columns
                
                # Construction de la chaîne d'équation
                terms = []
                for weight, feat in zip(weights, features):
                    if weight >= 0:
                        terms.append(f"+ {weight:.4f} * ({feat})")
                    else:
                        terms.append(f"- {abs(weight):.4f} * ({feat})")
                
                equation = " ".join(terms)
                if intercept >= 0:
                    equation += f" + {intercept:.4f}"
                else:
                    equation += f" - {abs(intercept):.4f}"
                
                # Suppression du premier "+" inutile si présent au tout début
                if equation.startswith("+ "):
                    equation = equation[2:]
                    
                print(f"Decision function f(x) =\n{equation}")
                print(f"Si f(x) > 0 => Prediction: Class {model.classes_[1]}")
                print(f"Si f(x) <= 0 => Prediction: Class {model.classes_[0]}")
                print("-" * 50)

            if name == "RIPPER":
                print("\n📜 Règles RIPPER :")
                model.out_model()
                print("-" * 50)

        except Exception as e:
            print(f"❌ Erreur avec {name}: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script.py <data.csv>")
        sys.exit(1)
    run_benchmarks(sys.argv[1])
