# Les variables du modèle

Le modèle principal (`LightGBM`, météo par département) prédit **le prix day-ahead français d'une heure donnée**, en €/MWh. Il reçoit **502 variables** par heure : 480 de météo locale et 22 autres.

Deux modèles se suivent : le modèle 1 estime la production solaire et éolienne, le modèle 2 (celui décrit ici) s'en sert pour prédire le prix.

*J* est le jour à prévoir. L'enchère a lieu à J-1, midi : une variable n'est utilisable en réel que si elle est connue à ce moment-là.

## Modèle principal

### Prix passés (2)

| Variable | Signification | Connue à temps ? |
|---|---|---|
| `price_lag_1d` | Prix à la même heure la veille (J-1) | Oui, publié à J-2 |
| `price_lag_7d` | Prix à la même heure, 7 jours avant | Oui |

### Équilibre offre / demande (4)

| Variable | Signification | Source |
|---|---|---|
| `load_forecast` | Consommation française prévue (MW) | ENTSO-E, publiée avant l'enchère |
| `wind_estimate` | Production éolienne estimée (MW) | Modèle 1 (détail plus bas) |
| `solar_estimate` | Production solaire estimée (MW) | Modèle 1 (détail plus bas) |
| `net_load_estimate` | Consommation − éolien − solaire : ce que les centrales pilotables doivent fournir | Notre calcul |

Les prévisions éolien/solaire d'ENTSO-E ne sont pas utilisées : elles peuvent paraître après l'enchère de midi.

### Rampes (4)

`net_load_grad`, `load_grad`, `solar_grad`, `wind_grad` : variation des quatre variables précédentes par rapport à l'heure d'avant. Elles repèrent la montée du soleil le matin et sa chute le soir.

### Capacités renouvelables installées (2)

| Variable | Signification |
|---|---|
| `solar_capacity_total` | Puissance solaire installée en France à cette date (MW) |
| `wind_capacity_total` | Puissance éolienne installée à cette date (MW) |

Source : registre national ODRE (détail par département et par jour), calé sur le parc officiel RTE par région. Seul, le registre surestimait le solaire de 90 % début 2015, car il regroupe les petites toitures à la date de la première.

### Gaz (1)

`gas_price` : prix du gaz TTF (€/MWh), dernière clôture connue à J-2. Les centrales à gaz fixent souvent le prix de l'électricité.

### Calendrier (9)

| Variable | Signification |
|---|---|
| `hour`, `hour_sin`, `hour_cos` | Heure de la journée ; sinus et cosinus rendent 23 h et 0 h voisines |
| `month`, `month_sin`, `month_cos` | Mois, même principe |
| `day_of_week` | Jour de la semaine (0 = lundi) |
| `day_of_year` | Jour de l'année (1 à 366) |
| `is_weekend` | 1 le week-end **et** les jours fériés |

### Météo locale (480 = 5 variables × 96 départements)

Prise à la préfecture de chaque département, nommée `variable__département` (ex. `temperature_2m__75`).

| Variable | Effet attendu sur le prix |
|---|---|
| `temperature_2m` (°C) | Chauffage électrique, climatisation |
| `wind_speed_10m` (km/h) | Production éolienne |
| `shortwave_radiation` (W/m²) | Production solaire |
| `cloud_cover` (%) | Production solaire, éclairage |
| `precipitation` (mm) | Hydraulique |

C'est la météo *prévue 48 h avant*, donc connue avant l'enchère, à l'entraînement comme en réel. Seule exception : avant février 2024, faute d'archive de prévisions, l'entraînement utilise la météo *observée* (ERA5).

## Modèle 1 : production solaire et éolienne

Il prédit le taux d'utilisation du parc (production ÷ capacité installée), qu'on multiplie ensuite par la capacité du jour. Il apprend sur la production réelle publiée par ENTSO-E, qui n'est jamais donnée au modèle de prix.

| Filière | Variables |
|---|---|
| Solaire | Rayonnement, température et nuages moyens, pondérés par la capacité solaire ; rayonnement par région |
| Éolien | Vent et vent³ moyens, pondérés par la capacité éolienne ; vent de l'heure d'avant et d'après ; vent par région |
| Les deux | Heure, jour de l'année |

Le modèle de prix apprend sur des estimations faites sans connaître la réponse : chaque mois est estimé par un modèle 1 qui n'a vu que le passé. Les 90 premiers jours servent d'amorçage et ne sont pas utilisés pour le prix.

## Variables optionnelles, hors du modèle principal

| Bloc | Variables | Pourquoi hors du modèle |
|---|---|---|
| Nucléaire | `nuclear_gen_d2` (production J-2), `nuclear_gen_d2_trend` (évolution sur 7 jours), `nuclear_planned_unavail` (MW en arrêt planifié), `nuclear_unavail_delta_1d`, `thermal_residual` | Aucun gain mesuré avant corrections |
| Prix négatifs | `renewable_share`, `is_bridge` (pont), `solar_x_offday`, `neg_hours_d1`, `neg_hours_d7`, `price_min_d1` | Gain marginal avant corrections |
| Prix voisins | `price_DE`, `price_BE`, `price_ES`, `price_IT`, `price_CH` | **Fuite** : fixés en même temps que le prix français |
| Pas de 15 min | `quarter_of_hour`, `minute_of_day_sin`, `minute_of_day_cos` | Ajoutées seulement avec `freq="15min"` |

## Ce que le modèle utilisait le plus

Part du gain LightGBM dans le backtest d'octobre 2026, **avant correction des bugs** (à recalculer) :

| Variable | Part |
|---|---|
| Prix de la veille | 58,6 % |
| Demande résiduelle prévue | 15,7 % |
| Vent par département | 4,8 % |
| Prix à J-7 | 3,4 % |
| Capacité solaire totale | 3,3 % |
| Température par département | 1,9 % |
| Capacité éolienne totale | 1,6 % |
| Gaz | 1,4 % |

## Ce qui manque

Niveau des barrages, prix du CO2, capacités d'interconnexion, pannes nucléaires fortuites et production renouvelable des pays voisins.
