import pandas as pd
import sys
import os
from sklearn.model_selection import train_test_split

def evaluate_itemset(data_path, itemset_path):
    if not os.path.exists(data_path) or not os.path.exists(itemset_path):
        print(" Fichier(s) introuvable(s).")
        return

    # 1. Chargement pour format espace (delim_whitespace=True)
    # On ne définit pas de noms de colonnes pour rester flexible
    try:
        df = pd.read_csv(data_path, sep=r'\s+', header=None, engine='python')
    except Exception as e:
        print(f" Erreur de lecture : {e}")
        return

    # 2. Lecture de l'itemset (ex: "2, 3")
    with open(itemset_path, 'r') as f:
        content = f.read().strip()
        # On remplace les virgules par des espaces, puis on split pour avoir chaque nombre
        itemset = content.replace(',', ' ').split()
    
    print(f"🔍 Itemset cible : {itemset}")

    # 3. Partitionnement 80/20
    # On garde toutes les lignes. Le "0" final est traité comme une colonne.
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)

    # 4. Sauvegarde des fichiers (format espace, sans index ni en-tête)
    base_name = os.path.splitext(data_path)[0]
    train_output = f"{base_name}.train.cnf"
    test_output = f"{base_name}_test.cnf"

    train_df.to_csv(train_output, sep=' ', index=False, header=False)
    test_df.to_csv(test_output, sep=' ', index=False, header=False)
    
    print(f" Fichiers créés : {train_output} et {test_output}")

    # 5. Évaluation sur le test set
    correct_predictions = 0
    total_test = len(test_df)

    for _, row in test_df.iterrows():
        # Transformation de la ligne en liste de strings
        row_list = row.astype(str).tolist()
        
        # Structure de ta ligne : [item1, item2, item3, ..., CLASSE, 0]
        # On ignore les deux derniers éléments pour la recherche d'itemset
        useful_data_items = set(row_list[:-2])
        
        # La classe est l'avant-dernier élément
        actual_class = row_list[-2]
        
        # Vérification de l'itemset
        # k est le nombre maximum d'items manquants autorisés
        k = 1  # Par exemple, tu peux le passer en argument ou le définir ici

        # On compte le nombre d'items de l'itemset qui NE SONT PAS dans useful_data_items
        nb_presents = sum(1 for item in itemset if item in useful_data_items)
        # L'itemset est considéré présent si le nombre de manquants est <= k
        itemset_present = (nb_presents >= 0) and (nb_presents >= len(itemset) - k)
        # Logique demandée :
        # Si classe 1 : correct si itemset présent
        # Si autre classe : correct si itemset absent
        if actual_class == '1':
            print(useful_data_items,itemset,correct_predictions)
            if itemset_present:
                correct_predictions += 1
        else:
            if not itemset_present:
                correct_predictions += 1

    # 6. Résultat final
    accuracy = (correct_predictions / total_test) * 100
    print("-" * 40)
    print(f"📊 ACCURACY : {accuracy:.2f}% ({correct_predictions}/{total_test})")
    print("-" * 40)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python script.py <data.txt> <itemset.txt>")
        sys.exit(1)
    evaluate_itemset(sys.argv[1], sys.argv[2])
