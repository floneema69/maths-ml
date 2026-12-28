from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

from maths_ml.jour03_regression import entrainer_multi, mse
from maths_ml.jour05_stats import (
    Standardiseur,
    correlation,
    detecter_aberrantes,
    ecart_type,
    mediane,
    moyenne,
)


# =============================================================================
# Fonctions
# =============================================================================


def charger_donnees() -> pd.DataFrame:
    """Charge le dataset California Housing sous forme de tableau pandas."""
    return fetch_california_housing(as_frame=True).frame


def resumer_colonne(valeurs: list[float]) -> dict[str, float | int]:
    """Renvoie les statistiques principales d'une liste de valeurs."""
    return {
        "moyenne": moyenne(valeurs),
        "mediane": mediane(valeurs),
        "ecart_type": ecart_type(valeurs),
        "nombre_aberrantes": len(detecter_aberrantes(valeurs)),
    }


def preparer_donnees(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sépare les données en entraînement et test, puis les standardise."""
    X = df.drop(columns="MedHouseVal").to_numpy()
    y = df["MedHouseVal"].to_numpy()

    np.random.seed(42)
    ordre = np.random.permutation(len(X))
    X = X[ordre]
    y = y[ordre]

    coupure = int(0.8 * len(X))
    X_train, y_train = X[:coupure], y[:coupure]
    X_test, y_test = X[coupure:], y[coupure:]

    standardiseur = Standardiseur().fit(X_train)
    X_train_std = standardiseur.transform(X_train)
    X_test_std = standardiseur.transform(X_test)

    return X_train_std, X_test_std, y_train, y_test


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    dossier_images = Path("images")
    dossier_images.mkdir(exist_ok=True)

    # =========================================================================
    # Exercice 1 : regarder les données
    # =========================================================================

    # Étapes 1 et 2 : charger les données et afficher leur taille
    df = charger_donnees()
    print(df.head())
    print(f"\nNombre de lignes et de colonnes : {df.shape}")

    # Étape 4 : tableau résumé de chaque colonne
    print("\nRésumé de toutes les colonnes :")
    largeur_colonne = 12
    largeur_nombre = 12
    print(
        f"{'Colonne':<{largeur_colonne}}"
        f"{'Moyenne':>{largeur_nombre}}"
        f"{'Médiane':>{largeur_nombre}}"
        f"{'Écart-type':>{largeur_nombre}}"
        f"{'Aberrantes':>{largeur_nombre}}"
    )
    for nom_colonne in df.columns:
        resume = resumer_colonne(df[nom_colonne].tolist())
        print(
            f"{nom_colonne:<{largeur_colonne}}"
            f"{resume['moyenne']:>{largeur_nombre}.2f}"
            f"{resume['mediane']:>{largeur_nombre}.2f}"
            f"{resume['ecart_type']:>{largeur_nombre}.2f}"
            f"{resume['nombre_aberrantes']:>{largeur_nombre}}"
        )

    # =========================================================================
    # Exercice 2 : le graphique des prix
    # =========================================================================

    # Étapes 1 à 3 : histogramme de la valeur des maisons
    plt.hist(df["MedHouseVal"], bins=50)
    plt.title("Distribution de la valeur des maisons en Californie")
    plt.xlabel("Valeur des maisons (centaines de milliers de dollars)")
    plt.ylabel("Nombre de quartiers")
    plt.savefig(dossier_images / "histogramme_prix.png")
    plt.show()

    # Étapes 4 et 5 : le prix maximum et le nombre de quartiers qui l'ont
    valeur_max = df["MedHouseVal"].max()
    nombre_valeur_max = (df["MedHouseVal"] == valeur_max).sum()
    print(f"\nValeur maximale de MedHouseVal : {valeur_max}")
    print(f"Nombre de quartiers ayant cette valeur : {nombre_valeur_max}")

    # =========================================================================
    # Exercice 3 : quelles colonnes sont liées au prix ?
    # =========================================================================

    # Étape 1 : toutes les corrélations
    correlations = df.corr()
    print("\nMatrice des corrélations :")
    print(correlations)

    # Étapes 2 à 4 : les corrélations avec le prix, triées
    correlations_prix = (
        correlations["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)
    )
    print("\nCorrélations avec MedHouseVal :")
    print(correlations_prix)

    # Étape 5 : vérifier ma fonction du jour 5 avec pandas
    ma_correlation = correlation(df["MedInc"].tolist(), df["MedHouseVal"].tolist())
    correlation_pandas = correlations.loc["MedInc", "MedHouseVal"]
    print("\nCorrélation entre MedInc et MedHouseVal :")
    print(f"Ma fonction : {ma_correlation:.4f}")
    print(f"pandas      : {correlation_pandas:.4f}")

    # Étapes 6 à 8 : la carte des corrélations
    plt.imshow(correlations.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Coefficient de corrélation")
    plt.xticks(range(len(correlations.columns)), correlations.columns, rotation=90)
    plt.yticks(range(len(correlations.index)), correlations.index)
    plt.title("Matrice des corrélations")
    plt.tight_layout()
    plt.savefig(dossier_images / "carte_correlations.png")
    plt.show()

    # =========================================================================
    # Exercice 4 : préparer les données
    # =========================================================================

    # Étapes 1 à 8 : tout est dans la fonction preparer_donnees, en haut du fichier
    X_train_std, X_test_std, y_train, y_test = preparer_donnees(df)

    # Vérification : les formes des 4 tableaux
    print(f"\nX_train_std : {X_train_std.shape}")
    print(f"X_test_std  : {X_test_std.shape}")
    print(f"y_train     : {y_train.shape}")
    print(f"y_test      : {y_test.shape}")

    # Vérification : moyennes à 0 et écarts-types à 1 après standardisation
    print(f"\nMoyennes de X_train_std      : {np.round(X_train_std.mean(axis=0), 2)}")
    print(f"Écarts-types de X_train_std  : {np.round(X_train_std.std(axis=0), 2)}")
    print(f"Moyennes de X_test_std       : {np.round(X_test_std.mean(axis=0), 2)}")
    print(f"Écarts-types de X_test_std   : {np.round(X_test_std.std(axis=0), 2)}")

    # =========================================================================
    # Exercice 5 : entraîner ton modèle
    # =========================================================================

    # Étape 1 : les 4 tableaux viennent de l'exercice 4, rien à refaire
    # Étape 2 : entrainer_multi et mse sont importés en haut du fichier

    # Étape 3 : entraîner avec un learning rate de 0,1 et 5 000 itérations
    poids, biais, historique = entrainer_multi(
        X_train_std, y_train, lr=0.1, iterations=5000
    )

    # Étape 4 : afficher chaque poids à côté du nom de sa colonne
    noms_colonnes = df.drop(columns="MedHouseVal").columns
    print("\nPoids appris par mon modèle :")
    for nom_colonne, poids_colonne in zip(noms_colonnes, poids):
        print(f"  {nom_colonne:<12} {poids_colonne:>8.4f}")
    print(f"  {'Biais':<12} {biais:>8.4f}")

    # Étape 5 : prix devinés pour le test = X_test @ poids + biais
    y_pred = X_test_std @ poids + biais

    # Étape 6 : MSE sur le test
    mse_test = mse(y_pred, y_test)
    print(f"\nMSE sur le test : {mse_test:.4f}")

    # Étape 7 : erreur en dollars = racine de la MSE x 100 000
    erreur_dollars = np.sqrt(mse_test) * 100_000
    print(f"Erreur moyenne en dollars : {erreur_dollars:,.0f} $")

    # Étape 8 : courbe de l'historique des pertes
    plt.plot(historique)
    plt.title("Historique des pertes (MSE) pendant l'entraînement")
    plt.xlabel("Itérations")
    plt.ylabel("MSE")
    plt.yscale("log")
    plt.savefig(dossier_images / "historique_pertes.png")
    plt.show()

    # =========================================================================
    # Exercice 6 : vérifier avec scikit-learn
    # =========================================================================

    # Étape 1 : importer LinearRegression
    from sklearn.linear_model import LinearRegression

    # Étape 2 : entraîner sur X_train standardisé et y_train
    modele = LinearRegression().fit(X_train_std, y_train)

    # Étape 3 : prédire sur X_test standardisé
    y_pred_sklearn = modele.predict(X_test_std)

    # Étape 4 : MSE de scikit-learn
    mse_sklearn = mse(y_pred_sklearn, y_test)

    # Étape 5 : afficher les deux MSE l'une sous l'autre
    print(f"\nMSE sur le test (mon modèle)   : {mse_test:.4f}")
    print(f"MSE sur le test (scikit-learn) : {mse_sklearn:.4f}")

    # Étape 6 : afficher les poids côte à côte, colonne par colonne
    print(f"\n  {'Colonne':<12} {'Mon modèle':>12} {'scikit-learn':>14}")
    for nom_colonne, mon_poids, poids_sklearn in zip(noms_colonnes, poids, modele.coef_):
        print(f"  {nom_colonne:<12} {mon_poids:>12.4f} {poids_sklearn:>14.4f}")
    print(f"  {'Biais':<12} {biais:>12.4f} {modele.intercept_:>14.4f}")

    # =========================================================================
    # Exercice 7 : le README
    # =========================================================================

    # Étapes 1 et 2 : les graphiques sont enregistrés dans le dossier images/


    # avec plt.savefig, juste avant chaque plt.show().
    # Le reste de l'exercice se fait dans le README.