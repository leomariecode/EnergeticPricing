# Les variables du modèle

Le modèle principal (`LightGBM`, météo par département) prédit **le prix day-ahead français d'une heure donnée**, en €/MWh. Il reçoit **504 variables** par heure : 480 de météo locale et 24 autres.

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
| `wind_estimate` | Production éolienne estimée (MW) | Notre calcul : vent local × capacité × courbe de puissance |
| `solar_estimate` | Production solaire estimée (MW) | Notre calcul : rayonnement local × capacité |
| `net_load_estimate` | Consommation − éolien − solaire : ce que les centrales pilotables doivent fournir | Notre calcul |

Les prévisions éolien/solaire d'ENTSO-E ne sont pas utilisées : elles peuvent paraître après l'enchère de midi.

### Rampes (4)

`net_load_grad`, `load_grad`, `solar_grad`, `wind_grad` : variation des quatre variables précédentes par rapport à l'heure d'avant. Elles repèrent la montée du soleil le matin et sa chute le soir.

### Capacités renouvelables installées (4)

| Variable | Signification |
|---|---|
| `solar_capacity_total` | Puissance solaire installée en France à cette date (MW) |
| `wind_capacity_total` | Puissance éolienne installée à cette date (MW) |
| `solar_potential` | Somme sur les départements de : capacité solaire × rayonnement local |
| `wind_potential` | Somme sur les départements de : capacité éolienne × (vitesse du vent)³ |

Source : registre national ODRE, avec la date de mise en service de chaque installation.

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

Relevée à la préfecture de chaque département, nommée `variable__département` (ex. `temperature_2m__75`).

| Variable | Effet attendu sur le prix |
|---|---|
| `temperature_2m` (°C) | Chauffage électrique, climatisation |
| `wind_speed_10m` (km/h) | Production éolienne |
| `shortwave_radiation` (W/m²) | Production solaire |
| `cloud_cover` (%) | Production solaire, éclairage |
| `precipitation` (mm) | Hydraulique |

**Réserve :** pour l'historique, c'est la météo *observée* (ERA5). En réel, le modèle reçoit une météo *prévue*, moins exacte. Le backtest est donc un peu optimiste.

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

Niveau des barrages, prix du CO2, capacités d'interconnexion, pannes nucléaires fortuites, prévisions renouvelables des pays voisins, et la météo telle qu'elle était prévue à J-1.
