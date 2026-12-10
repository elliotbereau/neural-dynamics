# Note de réflexion — pistes de prolongement à discuter

> Cette note est distincte du projet S5 MTH réalisé à Centrale Lyon. Elle ne provient ni du sujet original ni du rapport académique : ce sont des pistes préliminaires de mise en forme, non réalisées et non encore validées. Elles pourront être revues ou supprimées après discussion.

Les expériences actuelles permettent de simuler le réseau, d'ajuster ses connexions et d'étudier sa sensibilité à certaines perturbations. La suite serait de vérifier plus systématiquement ces résultats, puis de passer de l'ajustement d'un champ connu à l'apprentissage d'une dynamique à partir d'observations.

Les travaux ci-dessous sont des pistes à développer. Ils ne font pas partie des résultats déjà obtenus.

## 1. Consolider l'étude des incertitudes

La recherche actuelle d'un écart-type admissible repose sur une borne normale approchée et sur un échantillon de 1 000 perturbations. Le seuil obtenu dépend donc des tirages et de la discrétisation temporelle.

La première étape serait de comparer plusieurs tailles d'échantillon et plusieurs pas de temps, puis de valider le seuil retenu sur de nouveaux tirages. Une borne binomiale permettrait aussi de comparer l'approximation normale à un intervalle adapté aux événements peu fréquents.

Le résultat attendu serait une estimation du seuil accompagnée de sa variabilité, plutôt qu'une seule valeur issue d'une recherche de racine.

## 2. Comparer les stratégies de calibration

Le gradient stochastique existant utilise un pas constant. Il serait utile de le comparer à une suite de pas décroissants, en gardant les mêmes initialisations et les mêmes lots de perturbations pour chaque méthode.

La comparaison porterait sur la fonction coût, l'écart entre trajectoires et le temps de calcul. Répéter l'expérience depuis plusieurs matrices initiales permettrait de voir si des matrices différentes reproduisent la même dynamique.

Un autre point serait de séparer les trajectoires utilisées pour l'ajustement de celles utilisées pour l'évaluation. Un bon ajustement sur une trajectoire ne suffit pas à montrer que le modèle reproduit correctement d'autres conditions initiales.

## 3. Relier la connectivité à la stabilité

Les expériences montrent des équilibres, des activités localisées et des ondes progressives. Une analyse du jacobien autour des états stationnaires permettrait de relier ces observations au spectre du système.

Pour une modulation différentiable :

$$
J(S)=-\lambda I+\operatorname{diag}\!\left(\Phi'(WS+B)\right)W.
$$

On pourrait commencer par les configurations à deux neurones, où les portraits de phase rendent les résultats faciles à interpréter, puis augmenter la dimension. Les points où la ReLU n'est pas différentiable demanderaient un traitement distinct.

## 4. Passer à l'apprentissage d'une dynamique

Dans la calibration actuelle, le champ cible est connu. Une extension plus ambitieuse consisterait à n'observer que des trajectoires et à ajuster le modèle pour prédire leur évolution.

Le modèle neuronal en temps continu fournirait un premier candidat. On pourrait ensuite le comparer à un réseau récurrent discret et à une Neural ODE, sur une même tâche et avec un budget de paramètres comparable.

Les critères seraient l'erreur sur des trajectoires non utilisées à l'entraînement, la stabilité des prédictions à long terme, la sensibilité au bruit et le coût de calcul. L'intérêt serait de mesurer ce que la structure issue du modèle biologique apporte réellement à l'apprentissage.

Cette étape viendrait après la consolidation des expériences actuelles. Elle ne suppose pas que les modèles en temps continu soient nécessairement meilleurs : la comparaison doit permettre de le vérifier.
