# Moteur de recherche documentaire

Un moteur de recherche écrit en Python **sans bibliothèque externe** : index inversé positionnel, langage de requêtes et classement vectoriel tf-idf, avec une interface web.

Projet universitaire de Master 1 Informatique (Université d'Angers, 2026), réalisé en binôme par Mayas Khemri et Oualid Idir, testé sur 3 034 dépêches de l'Associated Press (décembre 1989).

![Interface de recherche](docs/apercu.png)

## Fonctionnalités

| Requête | Sens |
| --- | --- |
| `coup AND (army OR military) NOT panama` | formule logique |
| `"military coup"` | phrase exacte |
| `noriega NEAR/3 surrender` | proximité : 3 mots d'écart au plus |
| `corrupt*` | joker, par index de bigrammes |
| `noriga~1` | tolérance aux fautes (distance de Damerau-Levenshtein) |

- Prétraitement : stop list, stemming par dictionnaire puis algorithme de Porter.
- Classement : similarité cosinus, poids `(1 + log10 tf) × log10(N / df)`.
- Interface web : extraits surlignés, pagination, « Vouliez-vous dire… ».

Sur le corpus complet : 29 852 racines, index de 17 Mo construit en 4 à 6 secondes.

## Lancer

Python 3.10 ou plus. Le corpus AP n'est pas distribué ici ; le dossier `exemple/` contient 5 dépêches inventées pour essayer le moteur.

```bash
python3 build_index.py exemple stopwords.txt stem.txt index.pkl
python3 app.py index.pkl stopwords.txt stem.txt queries.txt     # http://localhost:8000
```

Essayer par exemple `harbor`, `"winter storm"` ou `libary~`.

Avec le corpus complet, placer les fichiers `AP8912xx` dans un dossier `AP/` et remplacer `exemple` par `AP`. Les 25 questions du corpus se lancent avec :

```bash
python3 run_queries.py index.pkl stopwords.txt stem.txt queries.txt
```

## Organisation

| Fichier | Rôle |
| --- | --- |
| `ri/loader.py`, `ri/preprocess.py`, `ri/porter.py` | lecture du corpus, découpage, stemming |
| `ri/index.py`, `ri/vocab.py` | index inversé, bigrammes |
| `ri/query.py`, `ri/search.py` | analyse (parseur récursif descendant) et évaluation des requêtes |
| `ri/ranking.py`, `ri/highlight.py` | classement tf-idf, surlignage |
| `app.py` | interface web (`http.server`) |

## Limites

- `NEAR` relie deux mots simples ; pas de joker dans une phrase exacte.
- Qualité non mesurée (précision, rappel), faute de jugements de pertinence.

Un assistant IA a été utilisé pour une partie du projet : index des bigrammes, interface web, débogage et commentaires.
