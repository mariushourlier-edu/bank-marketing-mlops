

Comparaison des modèles

PR AUC (CV)	   standard	robust	minmax
logreg	       0.390	0.390	0.390
hgb	           0.429	0.429	0.429
rf	           0.417	0.417	0.417
knn	           0.337	0.317	0.351

Meilleur réglages :

logreg : C = 1
hgb : learning_rate = 0.05, max_depth = None
rf : max_depth = None, min_samples_leaf = 5
knn : k = 100 en standard et minmax, k = 50 en robust
1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi (seuils, poids, distances) ?

Le modèle qui change le plus est knn, les 3 autres modèles ne changent pas.

Il est également possible que 2 autres modèles changent en réalité en plus que knn mais que ces modèles soient si peu sensibles à la normalisation qu'ils n'affectent pas le résultat du PR AUC au millième près.

RF et HGB sont peu sensibles à la normalisation car ils reposent sur des arbres de décision. Ces arbres utilisent des seuils pour séparer les observations. Les normalisations conservent généralement l'ordre des valeurs : les seuils changent donc, mais les séparations restent les mêmes.

La régression logistique utilise des coefficients (poids) associés aux variables. Elle peut donc être sensible à la normalisation, même si cela ne se traduit pas par une différence visible dans nos résultats.

C’est normal que knn soit le modèle qui change le plus car ce modèle prend les k plus proches voisins en terme de valeurs des différentes catégories pour assigner une classé (ici “yes” ou “no”) or sans normalisation le compte en banque (parfois avec des valeurs qui dépasse le millier) aurait beaucoup plus de poids que l’âge par exemple.

2. Pourquoi knn est-il le moins bon avec RobustScaler ? Indice : describe() sur pdays.

On remarque qu’une très grande majorité des clients n’ont jamais été contacté et donc pays vaut -1 pour de nombreuses observations :

bash
uv run python -c "from mlops_projet.data.load import load_bank_data; df = load_bank_data(); print(df['pdays'].value_counts().head())"

text
pdays
-1      36954
182       167
92        147
91        126
183       126
Name: count, dtype: int64


or RobustScaler applique la transformation (X-médiane)/IQR donc dans ce cas IQR =0 et est remplacé automatiquement par 1 par le programme et la médiane = -1 donc on a X qui devient X+1 donc on a pas modifié l’amplitude de pdays.

Or KNN repose sur le calcul des distances entre les observations. pdays peut donc prendre une importance disproportionnée dans ce calcul et perturber la sélection des voisins les plus proches.

Ceci qui explique pourquoi RobustScaler est le moins bon pour knn.

3. En standard, le meilleur k de knn est 100, le bord de la grille. Que faire ?

Si le meilleur hyperparamètre est au bord de la grille cela signifie qu’il est possible que le meilleur hyperparamètre absolue (pas seulement parmi ceux qu’on a testé) se trouve en dehors de la grille. Dans ce cas, le mieux est d’élargir la grille pour vérifier si il n’y a pas une valeur qui donne de meilleurs résultats.

4. Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?

Une fois qu’on a fixée les hyperparamètres, on va chercher à comparer le modèle sur des données déjà présentes pour décider quel choix d’hyperparamètres est le plus pertinent ensuite on pourra calculer ses performances sur des données qu’il n’aura jamais vu.

Pour ce faire, on utilise le cross-validation, les hyperparamètres sont calculés avec une partie des données présentes mais pas toutes ; elles seront ensuite évaluées sur une petite partie des données qui n’ont pas servi à la phase train : c’est la partie validation. Si on agit ainsi c’est pour éviter que le modèle fasse de l’overfitting qu’il apprenne par cœur au lieu de se concentrer sur la généralisation. Concernant le jeu de test, il n’est pas utilisé pour le calcul des hyperparamètres car son but est de connaître les performances du modèle déjà établi.



--------------


Quel modèle choisissons-nous, et pourquoi ?
Nous choisissons HistGradientBoosting (hgb) car il obtient le coût de validation le plus faible parmi les quatre modèles testés.

Résultats obtenus :


Modèle	Coût de validation
Logistic Regression	31 910 €
HistGradientBoosting	28 800 €
Random Forest	29 805 €
KNN	32 750 €
HistGradientBoosting est également conforme au résultat de référence fourni dans l'énoncé.

Pourquoi choisir sur cout_val et pas sur cout_test ?
Le jeu de validation permet d'affiner le modèle et de comparer éventuellement différents modèles qui tous auront été construit à partir du même jeu de données.
Le but du jeu de test est de tester les performances du modèle si on testait le modèle sur les mêmes données qui l'ont définie alors on aurait un biais.


--------------

1. Pourquoi l’API de la séance 5 chargera-t-elle @champion, et non version 2 ?
Elle chargera @champion et non version 2 car le meilleur modèle pourra changer ce ne sera pas forcément toujours le modèle de la version 2.


2. Pourquoi le challenger doit-il être un autre type de modèle ?
Parce que le challenger est le modèle qui pourrait dépassé le meilleur modèle mais qui ne le dépasse pas actuellement.
Si le challenger était le champion, le challenger perdrait de son intérêt.


--------------

4. Dans docs/comparaison.md, expliquez avec vos mots l’étape ② : que compare-t-on, et quand y a-t-il dérive ?
L'étape 2 consiste à créer le PSI un outil qui permet de vérifier si de nouvelles données ont globalement la même distribution de valeurs à celle enregistrée dans l'historique,
le but étant de vérifier si les données sont suffisament proches des anciennes pour que faire des prédictions dessus soit toujours pertinent.
Dans notre cas, l'historique est choisit comme les 30 000 premières lignes puis des lots sont créées avec des lignes suivantes.
Il y a dérive lorsqu'une vriable admet un PSI supérieur à 0.2 dans ce cas on estime que les données ont une distribution suffisament différente par rapport à l'historique pour déclenché une alerte.
Dans notre cas, on a eu une dérive car les dernières lignes du csv contenait des valeurs assez éloignées en moyenne des premières lignes pour la variable "compaign".

5. Même chose pour l’étape ③ : quels modèles compare-t-on, sur quels clients, et quand le nouveau devient-il 
@champion ?
On compare le modèle qui utilise uniquement l'historique avec un modèle qui utilise également l'historique mais aussi les 2 premiers lots et la première moitié du lot 3.
Sur quels clients ? On vérifie les performances sur la seconde partie de lot_3 que les 2 modèles n'ont jamais vu : c'est la variable juge dans le code.
Le nouveau modèle devient @champion lorsqu'il a un cout plus faible que le précédent.

6. Le modèle réentraîné a-t-il les mêmes hyperparamètres que le champion du TP 3 (voir 
build_pipeline("hgb")) ? Faut-il refaire la recherche à chaque réentraînement ?
Oui il a les même hyperparamètres que le champion du TP3 on peut le vérifier en relisant les réponses aux TP3 dans ce même fichier on avait explicitement dit :
Nous choisissons HistGradientBoosting (hgb) car il obtient le coût de validation le plus faible parmi les quatre modèles testés.
Or on réutilise à nouveau la méthode HistGradientBoosting :

def entrainer(df: pd.DataFrame) -> Pipeline:  # le pipeline du TP 3, modèle hgb
    return build_pipeline("hgb").fit(build_features(df), build_target(df))

On ne change pas les hyperparamètres à chaque réentraînement. Par contre on va obtenir de nouveaux paramètres appris car l'entraînement n'est plus effectué sur les mêmes données.