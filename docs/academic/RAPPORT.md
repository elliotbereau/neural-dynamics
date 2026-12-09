# Modélisation de l'activité électrique du cerveau

[Rapport PDF avec le sujet en annexe](rapport-complet.pdf) · [Sujet original](sujet-original.pdf) · [Programmes et notebooks](#programmes)

## Sommaire

- [Le modèle](#modele)
- [Question 1](#question-1)
- [Question 2](#question-2)
- [Question 3](#question-3)
- [Question 4](#question-4)
- [Question 5](#question-5)

<a id="presentation"></a>

## Présentation du projet

Elliot Béreau — École Centrale de Lyon

Projet de mathématiques appliquées, S5 MTH, année 2025–2026. Mise en forme pour publication sur GitHub : décembre 2026.

On étudie un réseau de neurones dont l'activité est décrite par un système d'équations différentielles. Les premières expériences portent sur l'effet des connexions entre neurones. On cherche ensuite à ajuster ces connexions pour reproduire une dynamique donnée, puis à prendre en compte des incertitudes sur les données du modèle.

$$
\frac{dS}{dt}=-\lambda S+\Phi(WS+B).
$$

Le travail a été réalisé avant la création du dépôt. Sa mise en ligne regroupe donc des programmes et des résultats déjà développés ; la date des premiers commits correspond à la publication, et non à la réalisation de l'ensemble du projet en une journée.

| Partie | Contenu |
| --- | --- |
| Modèle | Notations, fonctions de modulation et propriétés générales. |
| Question 1 | Deux neurones : excitation, inhibition et équilibres. |
| Question 2 | Réseaux de grande dimension et organisation de la connectivité. |
| Question 3 | Calibration de W par descente de gradient. |
| Question 4 | Propagation des incertitudes sur les conditions initiales. |
| Question 5 | Optimisation avec un input extérieur aléatoire. |
| Annexe | Sujet original complet, reproduit à la fin du PDF. |

Les programmes, les notebooks et les documents initiaux accompagnent le rapport. Les rappels d'énoncé placés en tête de chaque question servent à la lecture ; le PDF original reste la référence pour le texte intégral.

<a id="modele"></a>

## Le modèle et ses notations

Pour $i\in\{1,\ldots,n\}$, l'activité $s_i(t)$ du neurone $i$ vérifie

$$
\frac{ds_i}{dt}=-\lambda s_i(t)+\Phi\!\left(\sum_{j=1}^{n}w_{ij}s_j(t)+B_i\right).
$$

Le terme $-\lambda s_i$ traduit la décroissance de l'activité en l'absence de stimulation. Le coefficient $w_{ij}$ représente l'influence du neurone $j$ sur le neurone $i$ : une valeur positive correspond à une connexion excitatrice, une valeur négative à une connexion inhibitrice. Le vecteur $B$ décrit une stimulation extérieure constante.

$$
\Phi_{\mathrm{ReLU}}(x)=\max(x,0),\qquad \Phi_{\mathrm{log}}(x)=\frac{1}{1+e^{-\beta x}},\quad \beta>0.
$$

La ReLU réagit linéairement aux stimulations positives. La logistique introduit une saturation : l'activité produite par la modulation reste comprise entre 0 et 1.

Les deux fonctions sont globalement lipschitziennes. À paramètres fixés, le problème de Cauchy admet une solution unique globale en temps. Si $s_i=0$ et si toutes les activités sont positives ou nulles, la dérivée de cette coordonnée vaut $\Phi((WS+B)_i)\geq0$. L'orthant positif est donc invariant.

Avec la logistique, on dispose de l'encadrement suivant pour une condition initiale positive :

$$
0\leq s_i(t)\leq s_i(0)e^{-\lambda t}+\frac{1-e^{-\lambda t}}{\lambda}.
$$

Une solution globale en temps n'est pas nécessairement bornée. Avec ReLU, une excitation trop forte peut entraîner une croissance sans borne quand le temps augmente. La saturation logistique évite cette croissance.

Dans les scripts, les trajectoires sont calculées avec scipy.integrate.odeint. Les figures comparent les deux modulations pour les mêmes connexions et les mêmes données initiales.

<a id="question-1"></a>

## Question 1 — Deux neurones

Énoncé. Étudier le comportement des solutions pour différents paramètres et différentes conditions initiales. Comparer les deux fonctions de modulation et discuter les limites du modèle ainsi que les interprétations possibles de l'activité observée.

On prend $n=2$. Les trajectoires sont représentées dans le plan $(s_1,s_2)$. Le script Question1.py explore cinq configurations, avec un temps final $T=200$ et 5 000 points de calcul.

| Cas | Connexions | Question étudiée |
| --- | --- | --- |
| 1 | Auto-inhibition, excitation réciproque | Convergence vers un état commun. |
| 2 | Excitation réciproque renforcée | Effet de la saturation de la modulation. |
| 3 | Auto-excitation, inhibition réciproque | Compétition entre deux activités. |
| 4 | Inhibition réciproque renforcée | Approche des états de décision. |
| 5 | Excitation et inhibition extérieure équilibrées | Coexistence de plusieurs états stationnaires. |

Les états stationnaires sont recherchés par résolution numérique de $-\lambda S+\Phi(WS+B)=0$, à partir d'une grille d'initialisations. Les étoiles rouges indiquent les états retenus par cette recherche ou les extrémités des trajectoires ; leur présence sur une figure ne constitue pas, à elle seule, une preuve de stabilité.

Le programme plafonne la modulation ReLU à 1 000 pour limiter les débordements numériques. Cette convention est conservée. Dans les cas où le modèle non plafonné diverge, le comportement à proximité de cette limite ne doit pas être interprété comme un équilibre du modèle initial.

### Question 1 — Auto-inhibition et excitation réciproque

Cas 1. On prend $\lambda=1$, $W=\left(\begin{smallmatrix}-2&1\\1&-2\end{smallmatrix}\right)$, $B=(1,2)^\top$ et $\beta=1$. Chaque neurone s'inhibe lui-même et excite l'autre. Les trajectoires positives se rapprochent d'un même état stationnaire ; les deux modulations donnent ici des comportements proches.

![Cas 1 : trajectoires dans le plan des activités. Les deux axes correspondent aux deux neurones.](../figures/q1-01.png)

*Figure 1 — Cas 1 : trajectoires dans le plan des activités. Les deux axes correspondent aux deux neurones.*

Cas 2. On prend $W=\left(\begin{smallmatrix}-1&3\\3&-1\end{smallmatrix}\right)$ et $B=(1,1)^\top$, avec les mêmes valeurs de $\lambda$ et $\beta$. L'excitation réciproque domine la dissipation en ReLU. La logistique conduit à une activité bornée proche de la saturation.

![Cas 2 : la forte excitation distingue nettement la ReLU plafonnée de la logistique.](../figures/q1-02.png)

*Figure 2 — Cas 2 : la forte excitation distingue nettement la ReLU plafonnée de la logistique.*

### Question 1 — Compétition entre deux activités

Cas 3. Avec $W=\left(\begin{smallmatrix}0.5&-1\\-1&0.5\end{smallmatrix}\right)$, $B=(1,1)^\top$, $\lambda=1$ et $\beta=1$, chaque neurone s'excite lui-même et inhibe l'autre. Pour la ReLU, deux équilibres stables correspondent aux situations où un neurone est actif et l'autre silencieux ; l'équilibre symétrique est instable. Avec la logistique, la figure montre une convergence vers un état commun.

![Cas 3 : la condition initiale détermine l'activité dominante en ReLU.](../figures/q1-03.png)

*Figure 3 — Cas 3 : la condition initiale détermine l'activité dominante en ReLU.*

Cas 4. On renforce l'inhibition réciproque en prenant $W=\left(\begin{smallmatrix}0.5&-3\\-3&0.5\end{smallmatrix}\right)$. En ReLU, on retrouve la compétition entre deux états. Les trajectoires se rapprochent d'abord rapidement d'une courbe, puis évoluent plus lentement vers un état stable.

![Cas 4 : renforcement de l'inhibition entre les deux neurones.](../figures/q1-04.png)

*Figure 4 — Cas 4 : renforcement de l'inhibition entre les deux neurones.*

### Question 1 — Plusieurs états stationnaires

Cas 5. Les paramètres du script sont $\lambda=1/15$, $\beta=1/4$, $W=\left(\begin{smallmatrix}1.6&-1.9\\-1.9&1.6\end{smallmatrix}\right)$ et $B=(-11.4,-11.4)^\top$. On élargit la grille de conditions initiales.

![Cas 5 : coexistence de plusieurs états dans le modèle logistique.](../figures/q1-05.png)

*Figure 5 — Cas 5 : coexistence de plusieurs états dans le modèle logistique.*

L'équilibre entre excitation, inhibition et stimulation extérieure permet d'obtenir, pour la logistique, cinq états stationnaires dans l'étude initiale : trois stables et deux instables. Le point central peut représenter un état indécis ; les deux autres états stables correspondent à des activités dominées par l'un ou l'autre neurone.

Cette lecture donne une interprétation possible en termes de prise de décision. Elle reste qualitative : le modèle ne décrit ni les potentiels d'action individuels ni les mécanismes ioniques d'un neurone réel.

Le cas ReLU rappelle la limite déjà rencontrée : l'absence de saturation intrinsèque permet une croissance excessive pour certaines conditions initiales. Les paramètres de cette figure sont ceux du code, notamment pour le vecteur B.

<a id="question-2"></a>

## Question 2 — Réseaux de n neurones

Énoncé. Reprendre l'exploration pour un réseau de plus de deux neurones, avec plusieurs types de matrices de connectivité. Choisir une construction de W qui reste pertinente lorsque la taille du réseau augmente.

Le script Question2.py travaille avec $n=100$ et $\lambda=1$. Les premières simulations vont jusqu'à $T=10$ ; le dernier exemple est prolongé jusqu'à $T=50$ pour observer la propagation d'une activité.

Deux constructions permettent de contrôler l'effet de la taille : limiter à $k$ le nombre de connexions par ligne, avec des poids de taille $1/k$, ou normaliser les poids par $1/n$. Les exemples locaux utilisent aussi une décroissance avec la distance circulaire.

$$
d_{\mathrm{circ}}(i,j)=\min\!\left(|i-j|,\ n-|i-j|\right),\qquad 0\leq i,j<n.
$$

| Cas | Construction utilisée dans le script |
| --- | --- |
| 1 | $k=10$ voisins par ligne ; poids uniformes dans $[-1/k,1/k]$. |
| 2 | $w_{ij}=\exp(-0.1\,d_{\mathrm{circ}}(i,j)^2)/10$. |
| 3 | $w_{ij}=-\exp(-0.01\,d_{\mathrm{circ}}(i,j)^2)/10$. |
| 4 | $w_{ij}=-10/n+(10/n)\sin(4\pi d_{\mathrm{circ}}(i,j)/n)$. |
| 5 | $w_{ij}=-10/n+(10/n)\cos(4\pi d_{\mathrm{circ}}(i,j)/n)$. |
| 6 | $w_{ij}=-0.1+0.2\cos(8\pi d_{\mathrm{circ}}(i,j)/n)$. |
| 7 | $w_{ij}=-5/n+(10/n)\cos(2\pi d_{\mathrm{circ}}(i,j+5)/n)$. |

Les expressions ci-dessus suivent les scripts fournis. Les premières constructions localisées ne sont pas normalisées pour toute valeur de n : leur comparaison est ici réalisée à taille fixée. Les cartes des pages suivantes représentent l'activité de chaque neurone en fonction du temps.

### Question 2 — Transmission d’un signal extérieur

Cas 1. Les connexions sont aléatoires et le signal extérieur est une gaussienne centrée sur le milieu du réseau. L'activité finale conserve la structure du signal, avec des variations dues aux connexions et un changement d'échelle.

![Connexions aléatoires : activité des 100 neurones au cours du temps.](../figures/q2-04.png)

*Figure 6 — Connexions aléatoires : activité des 100 neurones au cours du temps.*

Cas 2. Les connexions sont excitatrices, locales et décroissent avec la distance circulaire. Le signal extérieur reste gaussien. La forme du signal est transmise avec peu de déformation dans cette expérience.

![Excitation locale : le réseau conserve une activité localisée autour du signal extérieur.](../figures/q2-08.png)

*Figure 7 — Excitation locale : le réseau conserve une activité localisée autour du signal extérieur.*

### Question 2 — Inhibition et apparition d’une structure

Cas 3. Les connexions sont négatives et localisées. Le signal extérieur est constant, tandis que l'état initial est gaussien. L'activité devient presque uniforme : cette construction ne maintient pas la structure de la condition initiale.

![Inhibition locale : les valeurs tendent vers une activité presque uniforme.](../figures/q2-12.png)

*Figure 8 — Inhibition locale : les valeurs tendent vers une activité presque uniforme.*

Cas 4. On utilise des connexions inhibitrices variant avec un sinus de la distance. Une petite perturbation initiale est placée sur le neurone d'indice 50. Une activité localisée apparaît alors que le signal extérieur est constant.

![Connexions sinusoïdales inhibitrices : formation d’un pic d’activité.](../figures/q2-16.png)

*Figure 9 — Connexions sinusoïdales inhibitrices : formation d’un pic d’activité.*

### Question 2 — Plusieurs pics d’activité

Cas 5. La dépendance en cosinus produit une structure à deux pics sur le cercle. Le signal extérieur est toujours constant ; la forme observée dépend donc de la connectivité et de l'état initial, et non d'une stimulation extérieure structurée.

![Connexions inhibitrices en cosinus : organisation de l’activité sur le cercle.](../figures/q2-20.png)

*Figure 10 — Connexions inhibitrices en cosinus : organisation de l’activité sur le cercle.*

Cas 6. Les connexions changent de signe et oscillent plus rapidement avec la distance. L'activité se répartit en plusieurs zones actives, séparées par des zones moins actives. Les amplitudes ReLU peuvent devenir très grandes ; la simulation ne suffit pas à conclure à un comportement borné pour toutes les conditions initiales.

![Connexions de signe variable : contraste entre zones actives et zones peu actives.](../figures/q2-24.png)

*Figure 11 — Connexions de signe variable : contraste entre zones actives et zones peu actives.*

### Question 2 — Une activité qui se propage

Cas 7. Un décalage de cinq indices est introduit dans la distance utilisée pour construire W. La matrice n'est plus symétrique. Sur la durée étudiée, les cartes montrent une activité qui se déplace le long du cercle de neurones.

![Connectivité décalée : apparition d’une onde progressive sur le cercle.](../figures/q2-28.png)

*Figure 12 — Connectivité décalée : apparition d’une onde progressive sur le cercle.*

![Évolution temporelle de certaines coordonnées : une coordonnée sur dix est représentée pour alléger la lecture.](../figures/q2-25.png)

*Figure 13 — Évolution temporelle de certaines coordonnées : une coordonnée sur dix est représentée pour alléger la lecture.*

Cet exemple distingue une forme spatiale stable d'une dynamique temporelle stationnaire : le pic peut garder une forme reconnaissable tout en se déplaçant. La simulation illustre ce mouvement ; elle ne constitue pas une preuve générale d'existence ou d'attractivité d'un cycle périodique.

<a id="question-3"></a>

## Question 3 — Ajuster la connectivité

Énoncé. Déterminer une matrice W pour laquelle le champ du modèle neuronal se rapproche d'un champ cible. Calculer le gradient du critère, appliquer une descente de gradient et vérifier l'écart entre les trajectoires. Commencer par un champ généré par une matrice connue.

Le problème complet utilise $n=10$, $\lambda=1$, $\beta=1$ et $T=5$. Pour $i=1,\ldots,n$, les données sont

$$
y_i(0)=\frac14\left(1-\frac{i}{2(n-1)}\right),\qquad B_i=1+\frac{i}{n-1}.
$$

La trajectoire cible y est obtenue en intégrant $y'=\xi(y)$. On note $A$ la matrice tridiagonale de diagonale $-2$ et de sous- et sur-diagonales égales à 1. Alors

$$
\xi_i(y)=(Ay)_i+\left(R_i-\frac12\sum_{j=1}^{n}y_j\right)y_i,\qquad R_i=9-\frac{80}{n}-\frac{|i-n/2|}{n}.
$$

Plutôt que de dériver la solution de l'EDO par rapport à chaque coefficient de W, on compare les deux champs le long de la trajectoire cible. Le sujet définit le critère

$$
H_{\mathrm{sujet}}(W)=\int_0^T\left\|-\lambda y(t)+\Phi(Wy(t)+B)-\xi(y(t))\right\|_2^2\,dt.
$$

Le notebook utilise $H=H_{\mathrm{sujet}}/2$. Ce facteur simplifie l'écriture du gradient sans modifier les minimisateurs. L'intégrale est approchée par une somme sur 101 instants, espacés de $\Delta t=0.05$.

### Question 3 — Gradient et cas test

On pose $r_i(t;W)=-\lambda y_i(t)+\Phi(\sum_j w_{ij}y_j(t)+B_i)-\xi_i(y(t))$. Pour le critère du code, la dérivation donne

$$
\frac{\partial H}{\partial w_{ij}}(W)=\int_0^T r_i(t;W)\,\Phi'\!\left((Wy(t)+B)_i\right)y_j(t)\,dt.
$$

Dans le cas logistique, $\Phi'(x)=\beta\Phi(x)(1-\Phi(x))$. Le notebook rassemble les résidus dans V et les dérivées de la modulation dans U, puis calcule le produit extérieur de chaque ligne de UV avec y.

$$
W^{k+1}=W^k-\gamma\,\nabla H(W^k).
$$

Le premier test utilise un champ généré par $W^*=I_{10}$. Le critère est nul pour cette matrice. Avec $W^0=0$, un pas $\gamma=1$ et neuf mises à jour, on obtient $H\simeq0.001096$ et un écart discret entre trajectoires d'environ $0.03962$ en norme $L^2$.

![Cas test : évolution de la fonction coût pour une dynamique générée par une matrice connue.](../figures/q3-test-cout.png)

*Figure 14 — Cas test : évolution de la fonction coût pour une dynamique générée par une matrice connue.*

Un contrôle par différences finies est également fourni dans test_numerics.py. Il compare le gradient analytique du notebook à une approximation numérique, coefficient par coefficient. Une faible erreur sur la trajectoire ne prouve pas que la matrice est identifiée de manière unique.

### Question 3 — Résultats sur le champ cible

Pour le champ $\xi$ du sujet, on repart de $W^0=0$. Le programme conserve 20 000 matrices, soit 19 999 mises à jour, avec un pas fixe $\gamma=10$.

![Évolution du critère sur l’ensemble de la descente. L’axe vertical est logarithmique.](../figures/q3-cout.png)

*Figure 15 — Évolution du critère sur l’ensemble de la descente. L’axe vertical est logarithmique.*

| Quantité | Valeur de la réexécution |
| --- | --- |
| Coût initial | 11.9809328268 |
| Coût final | 0.0008368913 |
| Durée et pas d’observation | $T=5$, $\Delta t=0.05$. |

![Trajectoires cibles et trajectoires du modèle avec la dernière matrice calculée.](../figures/q3-trajectoires.png)

*Figure 16 — Trajectoires cibles et trajectoires du modèle avec la dernière matrice calculée.*

La réduction du critère et la comparaison des trajectoires indiquent un bon ajustement sur l'exemple étudié. Il s'agit d'une observation numérique sur la trajectoire choisie, et non d'une preuve de minimum global ou d'identifiabilité des connexions.

<a id="question-4"></a>

## Question 4 — Perturber les conditions initiales

Énoncé. Perturber les données initiales par des variables normales indépendantes de variance $\sigma^2$. Estimer la probabilité que l'écart à la trajectoire de référence dépasse un seuil en norme $L^2$, préciser l'incertitude d'estimation et rechercher une variabilité compatible avec une probabilité de dépassement de 10 %.

$$
S(0)=S_{00}+\sigma Z,\qquad Z\sim\mathcal N(0,I_2).
$$

Le notebook prend $\lambda=2$, $W=\left(\begin{smallmatrix}1&-2\\-2&1\end{smallmatrix}\right)$, $B=(1,1)^\top$ et la ReLU. Le temps final vaut 5, avec 101 instants. Un premier essai autour de $(0.5,0.5)^\top$ montre la sensibilité aux perturbations d'une trajectoire symétrique.

![Premier essai : trajectoires perturbées autour de la condition initiale symétrique.](../figures/q4-bassins.png)

*Figure 17 — Premier essai : trajectoires perturbées autour de la condition initiale symétrique.*

L'estimation principale utilise ensuite $S_{00}=(0.5,1)^\top$. Pour chaque tirage, on intègre une trajectoire et on la compare à la solution non perturbée $S^0$. Les tirages gaussiens ne sont pas tronqués : ils peuvent produire des coordonnées initiales négatives.

### Question 4 — Probabilité de dépassement

Pour chaque trajectoire m, le programme calcule une approximation de $D_m=\|S^{(m)}-S^0\|_{L^2}$. Pour le seuil $\delta=0.15$, on considère l'indicatrice de dépassement et sa moyenne :

$$
I_m=\mathbf1_{\{D_m>\delta\}},\qquad \widehat p=\frac1M\sum_{m=1}^{M}I_m.
$$

Avec $M=1000$ et $\sigma=0.1$, la réexécution à graine fixée donne les valeurs suivantes. L'écart-type $\widehat\sigma_I$ est celui des indicatrices, calculé avec le facteur $1/(M-1)$.

| Quantité | Valeur |
| --- | --- |
| $\widehat p$ | 0.124 |
| $\widehat\sigma_I$ | 0.329746 |
| $u_{0.99}$ | 2.326348 |
| $\widehat p+u_{0.99}\widehat\sigma_I/\sqrt M$ | 0.148258 |

![Trente trajectoires parmi les mille tirages de l’estimation principale.](../figures/q4-trajectoires.png)

*Figure 18 — Trente trajectoires parmi les mille tirages de l’estimation principale.*

La borne supérieure utilise l'approximation normale de l'estimateur. Elle mesure l'incertitude d'échantillonnage sous le modèle et la discrétisation choisis ; ce n'est pas une borne exacte valable pour tout effectif.

### Question 4 — Rechercher un écart-type admissible

Pour rechercher une probabilité de dépassement d'au plus 10 %, le programme évalue la borne supérieure en fonction de l'écart-type des conditions initiales. On définit

$$
G(\sigma)=\widehat p(\sigma)+u_{0.99}\frac{\widehat\sigma_I(\sigma)}{\sqrt M}-0.1.
$$

![Valeurs échantillonnées de G pour plusieurs écarts-types.](../figures/q4-seuil.png)

*Figure 19 — Valeurs échantillonnées de G pour plusieurs écarts-types.*

La recherche numérique par brentq est effectuée sur $[0.01,0.1]$. Avec les tirages fixés de la version publiée, elle renvoie $\sigma\simeq0.08775$, soit environ 0.088.

On conserve les mêmes réalisations normales lorsque sigma varie. Cela évite de changer simultanément l'écart-type et l'échantillon pendant la recherche. La fonction empirique reste toutefois construite à partir d'indicatrices : elle présente des sauts.

Ce résultat est donc un seuil numérique pour l'échantillon retenu et la borne approchée. Il ne garantit pas, à lui seul, que la vraie probabilité est inférieure à 10 %. Une validation sur de nouveaux tirages et une étude de l'erreur numérique permettraient de préciser ce point.

<a id="question-5"></a>

## Question 5 — Un input extérieur aléatoire

Énoncé. Reprendre la calibration de la question 3 lorsque B est aléatoire. Minimiser l'espérance du critère en remplaçant, à chaque étape, le gradient moyen par le gradient calculé pour une réalisation de B.

$$
\min_W\ \mathbb E_B[H(W,B)],\qquad W^{k+1}=W^k-\gamma_k\,\nabla_W H(W^k,B^{(k+1)}).
$$

Le sujet rappelle les conditions $\gamma_k\to0$ et $\sum_{k\geq1}\gamma_k=+\infty$, sous des hypothèses supplémentaires de convergence qu'il ne demande pas de vérifier.

Dans le programme fourni, l'input est perturbé suivant $B^{(k)}=\overline B+0.1Z^{(k)}$, avec des coordonnées normales indépendantes. La trajectoire cible y et le champ z restent ceux de la question 3.

L'implémentation utilise 20 000 matrices et un pas constant $\gamma=10$. Ce choix est conservé dans la publication pour ne pas modifier l'expérience initiale. Il illustre le gradient stochastique, mais ne satisfait pas la condition de pas décroissant énoncée dans le sujet.

La fonction H_batch évalue le coût pour plusieurs réalisations de B. Sa moyenne empirique sert à comparer quelques étapes de la descente. Cette évaluation réutilise le lot de perturbations du calcul ; elle ne constitue pas un test sur de nouvelles données.

![Moyenne empirique du critère à quelques étapes du gradient stochastique.](../figures/q5-cout.png)

*Figure 20 — Moyenne empirique du critère à quelques étapes du gradient stochastique.*

### Question 5 — Comparaison des matrices calculées

![Matrices obtenues avec input perturbé et sans perturbation. Les couleurs de chaque panneau ont leur propre échelle.](../figures/q5-matrices.png)

*Figure 21 — Matrices obtenues avec input perturbé et sans perturbation. Les couleurs de chaque panneau ont leur propre échelle.*

Les deux expériences produisent des matrices de connectivité qui permettent de rapprocher le modèle du champ cible. La perturbation de l'input modifie les coefficients trouvés par l'optimisation. On compare donc les dynamiques obtenues en complément des matrices elles-mêmes.

![Comparaison de trajectoires après l’étape 100 du calcul stochastique, avec le vecteur B nominal.](../figures/q5-trajectoires.png)

*Figure 22 — Comparaison de trajectoires après l’étape 100 du calcul stochastique, avec le vecteur B nominal.*

La baisse du critère est rapide au début de l'expérience, puis plus lente. Le pas fixe et les gradients bruités ne permettent pas de conclure à une convergence exacte vers un minimiseur de l'espérance. Comparer un pas fixe à une suite décroissante serait un prolongement naturel de ce travail.

<a id="programmes"></a>

## Programmes, résultats et documents initiaux

| Fichier | Rôle |
| --- | --- |
| Question1.py | Exploration des cinq configurations à deux neurones. |
| Question2.py | Exploration de sept constructions de connectivité. |
| projet.py | Fonctions partagées : modulations, champ cible, normes et tracés. |
| question3et5.ipynb | Calculs de calibration et de gradient stochastique. |
| question4.ipynb | Estimations Monte Carlo et recherche du seuil de variabilité. |
| test_numerics.py | Quatre vérifications numériques, dont le contrôle du gradient. |

Les programmes existants constituent la base du dépôt. La mise en forme regroupe les questions, précise les légendes et présente les figures dans un ordre commun. Les longues séries de tracés des notebooks ont été regroupées pour faciliter la lecture.

Les ajustements de calcul sont limités : suppression d'un import SciPy inutilisé devenu incompatible, contrôle de la norme du résidu pour la recherche d'équilibres, sélection de voisins distincts dans le réseau aléatoire et fixation des tirages pour la reproductibilité. Dans la recherche du seuil de la question 4, les mêmes réalisations normales sont utilisées pour chaque sigma.

Le module projet.py est conservé sans modification. Les descentes de gradient gardent leurs paramètres et leurs critères initiaux. Les documents PDF fournis au départ restent accessibles dans docs/documents-initiaux ; ils peuvent contenir des valeurs Monte Carlo différentes, correspondant à d'autres tirages.

Le modèle étudié est un modèle d'activité neuronale en temps continu. Le travail présenté ici ne comprend pas encore d'architecture de deep learning ni de Neural ODE entraînée par différentiation à travers un solveur.

Le sujet original complet suit en annexe. Il est également fourni séparément dans docs/sujet-original.pdf.

## Sujet original et documents initiaux

Le [sujet complet](sujet-original.pdf) est reproduit sans modification en annexe du [rapport PDF](rapport-complet.pdf).

Documents initiaux : [Question 1](documents-initiaux/question1.pdf), [Question 2](documents-initiaux/question2.pdf), [Questions 3 et 5](documents-initiaux/questions3et5.pdf), [Question 4](documents-initiaux/question4.pdf).
