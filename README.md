# Modélisation de l’activité électrique du cerveau

**Projet de mathématiques appliquées — Dynamique non linéaire et optimisation numérique · École Centrale de Lyon · S5 MTH · septembre 2025–janvier 2026**

Projet réalisé par **Elliot Béreau**. À partir d’un modèle de réseau de neurones biologiques en temps continu, le travail étudie un système d’équations différentielles couplées non linéaires : comparaison des activations ReLU et logistique, étude des équilibres et de leur stabilité, puis exploration des effets de différentes matrices de connectivité.

Le volet numérique traite ensuite un problème inverse : ajuster les 100 coefficients d’une matrice de connectivité pour rapprocher le champ du modèle d’une dynamique cible, en calculant le gradient analytique puis en appliquant une descente de gradient. Le projet aborde aussi l’optimisation avec un input aléatoire et la propagation des incertitudes par simulation de Monte Carlo, avec estimation statistique de la probabilité de dépassement.

Le projet a été mené de septembre 2025 à janvier 2026 ; le dépôt a été organisé et mis en ligne ultérieurement pour en présenter les programmes et les résultats. **Neural Dynamics** est le nom du dépôt ; le titre académique est celui indiqué ci-dessus.

Documents : [sujet original de Centrale Lyon (PDF)](docs/academic/sujet-original.pdf) · [rapport mis en forme pour le dépôt (PDF)](docs/academic/rapport-complet.pdf) · [version détaillée en Markdown](docs/academic/RAPPORT.md) · [documents initiaux](docs/academic/documents-initiaux).

$$
\frac{dS}{dt}=-\lambda S+\Phi(WS+B).
$$

Les poids de la matrice $W$ décrivent les connexions entre neurones. Le vecteur $B$ représente un input extérieur, et la fonction $\Phi$ est une ReLU ou une sigmoïde logistique.

![Activité qui se propage dans un réseau à connectivité décalée](docs/figures/q2-28.png)

*Une connectivité asymétrique produit ici une activité qui se déplace sur le cercle de neurones. À gauche, la modulation ReLU ; à droite, la logistique.*

## Travail réalisé dans le cadre du projet

### Partir de comportements simples

Les premières expériences portent sur deux neurones. On fait varier leurs connexions pour observer les équilibres, la compétition entre deux activités et l'effet de la saturation. Ce cas permet de lire directement les trajectoires dans un plan de phase et de comprendre les limites du modèle avant d'augmenter sa taille.

### Changer la structure du réseau

On passe ensuite à 100 neurones, avec des connexions aléatoires, locales ou organisées sur un cercle. L'objectif est de distinguer une activité qui suit le signal extérieur d'une structure produite par le réseau lui-même. Les expériences font apparaître des activités presque uniformes, des pics localisés et des ondes progressives.

### Passer de la simulation à la calibration

Une fois ces comportements explorés, on cherche une matrice de connectivité capable de reproduire une dynamique cible. Le gradient du critère est calculé analytiquement, puis utilisé dans une descente de gradient. L'ajustement porte sur le champ de vecteurs le long d'une trajectoire ; les trajectoires sont ensuite comparées pour évaluer le résultat.

### Examiner la sensibilité du modèle

Enfin, on perturbe les conditions initiales et l'input extérieur. Une estimation Monte Carlo mesure la probabilité de dépasser un écart donné à la trajectoire de référence. Un gradient stochastique permet aussi d'explorer la calibration lorsque l'input est incertain.

[Lire l'étude numérique et les résultats détaillés](docs/study.md)

## Quelques résultats

- La structure des connexions change fortement l'activité collective : les expériences passent d'un état presque uniforme à des pics ou à une activité qui se propage.
- Dans l'exemple de calibration à dix neurones, le critère passe d'environ **11,98 à 0,000837** après **19 999 mises à jour**. Ce résultat concerne la dynamique cible étudiée, sans établir l'unicité de la matrice obtenue.
- Pour l'exemple de perturbation des conditions initiales, la réexécution à graine fixée donne **12,4 % de dépassements** du seuil choisi sur **1 000 tirages**. L'étude précise l'incertitude d'échantillonnage et les limites de la recherche d'un seuil de variabilité.

Les notebooks contiennent leurs résultats et leurs figures. Les calculs Monte Carlo dépendent du modèle, de la discrétisation et des tirages retenus.

## Explorer le dépôt

| Dossier | Contenu |
| --- | --- |
| [src/neural_dynamics](src/neural_dynamics) | Fonctions partagées du modèle, du champ cible et des tracés. |
| [experiments](experiments) | Explorations à deux neurones et des structures de connectivité. |
| [notebooks](notebooks) | Calibration, gradient stochastique et propagation des incertitudes. |
| [tests](tests) | Vérifications numériques des fonctions et du gradient. |
| [docs](docs) | Étude détaillée, figures et documents académiques. |

## Reproduire les expériences

Depuis la racine du dépôt, créer un environnement Python puis installer le projet :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebooks]"
```

Sur Windows, remplacer la commande d'activation par `.venv\Scripts\activate`.

Pour lancer les explorations :

```bash
python experiments/two_neurons.py
python experiments/network_connectivity.py
```

Pour ouvrir les notebooks :

```bash
python -m jupyterlab
```

- [Calibration de la connectivité](notebooks/connectivity_calibration.ipynb)
- [Incertitudes sur les conditions initiales](notebooks/initial_state_uncertainty.ipynb)

Les cellules sont à exécuter dans l'ordre. Les scripts ouvrent plusieurs figures et les calculs Monte Carlo peuvent prendre quelques minutes selon la machine.

Pour exécuter les quatre vérifications numériques :

```bash
python -m unittest discover -s tests -v
```

## Pistes pour la suite

Les prolongements éventuels seront définis séparément, après discussion. Ils ne font pas partie du travail réalisé dans le cadre du projet S5 MTH présenté ici.
