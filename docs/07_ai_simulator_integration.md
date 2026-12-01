# 07 — Connexion des agents IA au rejeu simulateur

## 1. Objectif

Ce jalon assemble les trois modèles déjà entraînés en une boucle de décision commune : détection de GPS spoofing, estimation de position pendant un blackout, puis priorisation des risques de proximité. Le rejeu complet traite les **43 573 observations**, soit **250 drones et 251 frames à 10 Hz** (25,1 secondes de mission).

L'interface de sortie est un journal de commandes CSV, une ligne par drone actif et par frame. Il contient la position retenue, l'urgence, la décision de contrôle, le score de spoofing et l'état/source de la position. Cela fournit un contrat d'échange reproductible avec un adaptateur de simulateur.

## 2. Chaîne d'intégration

Le script `scripts/07_ai_simulator_demo.py` charge les modèles sérialisés de `models/` et les mêmes extracteurs de caractéristiques que les modules d'entraînement.

1. **Entrée capteurs** — `data/processed/fleet_telemetry_processed.csv`. Les indicateurs `is_spoofed` et `is_blackout` servent à évaluer le rejeu, pas à alimenter les prédictions.
2. **Agent 2 — Anti-spoofing** — calcule les 11 caractéristiques cinématiques et temporelles et estime la probabilité d'altération GPS. Avec un seuil de `0.5`, un signal déclaré spoofé est remplacé par la dernière position fiable disponible.
3. **Agent 3 — Blackout** — pendant une coupure, prédit le déplacement à partir des 10 pas d'historique disponibles, puis réinjecte ses propres prédictions dans la fenêtre. La vérité terrain n'est consultée qu'après la prédiction pour calculer l'erreur.
4. **Agent 1 — Priorisation** — calcule la distance au voisin le plus proche, la vitesse de rapprochement, la densité du voxel et la vitesse. Les positions utilisées sont celles assainies par les agents précédents, ou estimées pendant le blackout.
5. **Sortie contrôleur** — `BRAKE_AND_YIELD` pour P0, `YIELD` pour P1 et `TRACK` pour P2. Le CSV exporte également `spoof_probability`, `sensor_state` et `position_source` pour rendre chaque décision explicable.

L'extraction des caractéristiques de priorité est vectorisée pour conserver la même définition que l'extracteur d'entraînement tout en maîtrisant les pires frames denses. La comparaison sur les **43 573 lignes** donne zéro différence sur `d_min`, `voxel_density`, `v_norm` et le niveau d'urgence; l'écart maximal de `v_close` est inférieur à `2e-15`.

Avant le chronomètre de mission, le script réchauffe les trois modèles avec des entrées factices de 250 observations. Les deux Random Forest sont forcées en `n_jobs=1`; le GC automatique est suspendu uniquement pendant la boucle de frames, puis une collecte est effectuée et son état initial est restauré, y compris si l'itération échoue.

## 3. Lancement de la démonstration

Depuis la racine du dépôt :

```bash
venv/bin/python scripts/07_ai_simulator_demo.py --realtime
```

`--realtime` joue les 251 frames à 10 Hz, soit une démo de 25,1 secondes. Sans cette option, le rejeu se termine dès que le calcul est terminé. Le script affiche un résumé de mission toutes les dix frames et produit les commandes, les métriques et le tableau de bord.

## 4. Mesures observées

Résultats du rejeu local sur les modèles et les données du dépôt :

| Mesure                                  |                                 Résultat |
| --------------------------------------- | ---------------------------------------: |
| Frames / observations                   |                         `251` / `43 573` |
| Latence moyenne de boucle par frame     |                               `17.70 ms` |
| Latence p95                             |                               `21.39 ms` |
| Latence maximale observée               |                               `29.25 ms` |
| Frames à `50 ms` ou plus                |                                `0 / 251` |
| Agent 2 — précision / rappel spoofing   |                    `99.25 %` / `98.88 %` |
| Agent 2 — faux positifs / faux négatifs | `2` / `3` sur le split de test par drone |
| Agent 3 — blackout évalué               |                `500` frames, `25` drones |
| Agent 3 — RMSE / référence linéaire     |                  `1.1068 m` / `2.8425 m` |
| Gain RMSE vs référence                  |                                `61.06 %` |
| Commandes exportées                     |                                 `43 573` |

La latence de boucle comprend l'inférence des agents, l'extraction des caractéristiques de priorité et la construction des décisions pour une frame.

## 5. Scénarios et analyse des erreurs

- **Vol nominal / congestion** : les 250 drones actifs sont classés en P0/P1/P2 à chaque frame; les ordres `BRAKE_AND_YIELD`, `YIELD` et `TRACK` sont conservés dans le journal.
- **GPS spoofing** : l'Agent 2 retrouve sur son test `266/269` frames attaquées et produit deux fausses alertes sur `8 405` frames saines.
- **Blackout** : les 25 épisodes sont traités sans utiliser les coordonnées vraies pendant la coupure. Le RMSE global est sous les 2 m, mais certaines erreurs instantanées dépassent le seuil : le cas le plus sévère est le drone `201`, frame `41`, à `8.34 m`. Le RMSE seul ne garantit donc pas la sécurité de chaque frame; une politique de secours reste nécessaire lors des longues extrapolations.
- **Priorisation** : sur le test temporel de `1 481` échantillons, l'accuracy est `99.39 %`. Neuf classifications diffèrent des niveaux issus des critères physiques : deux P0 sont classés P1, et les autres erreurs sont des transitions entre niveaux voisins. Les cas sont consignés dans le rapport JSON.
- **Bord de coupure spoofing** : le rapport détaille trois faux négatifs et deux faux positifs par drone/frame/probabilité, afin de rendre visibles les transitions d'attaque et les faux déclenchements.

Les plus grandes erreurs et les matrices de confusion sont exportées dans `failure_analysis` du rapport JSON; le journal de mission HTML présente en plus la latence et le nombre d'alertes par frame.

## 6. Artefacts produits

- **Rejeu et contrôleur IA** : `scripts/07_ai_simulator_demo.py`
- **Tests ciblés** : `tests/test_ai_simulator_demo.py`
- **Métriques, latences et analyse d'erreurs** : `results/ai_simulator_demo.json`
- **Commandes du contrôleur (43 573 lignes)** : `results/ai_simulator_commands.csv`
- **Tableau de bord autonome** : `results/ai_simulator_demo.html`
