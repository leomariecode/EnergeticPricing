import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import load_data, load_renewable_generation
from src.models.pricing_from_meteo import (
    model_learn,
    model_score,
    predict_price_from_data,
    predict_spike_proba,
)
from src.models.renewables import (
    EMBARGO,
    fit_renewables,
    predict_renewables,
    renewable_inputs,
    to_quarter_hours,
    walk_forward_renewables,
)


_SUPPORTED_FREQS = ("1h", "15min")
_SUPPORTED_METEO_MODES = ("department", "national")

# Horizon maximal de prédiction au-delà d'aujourd'hui : Open-Meteo donne plusieurs jours
# de forecast, ENTSO-E ne publie le day-ahead que J+1, et la qualité de la prévision
# météo se dégrade vite -> 3 jours est un compromis raisonnable.
MAX_FORWARD_DAYS = 3
MIN_HISTORY_DAYS = 180  # le modèle de production s'amorce sur 90 jours


class EnergyMarket:

    def __init__(
        self, start, end, freq: str = "1h", meteo_mode: str = "department",
        nuclear: bool = False, neighbours: bool = False,
    ):
        # freq : "1h" (par défaut) ou "15min". Détermine le pas de temps cible utilisé
        # pour tout le pipeline (prix, prévisions ENTSO-E, météo, features, modèle).
        # En "15min", les prix DA récents (post-oct 2025) restent au pas natif 15 min ;
        # les heures plus anciennes sont upsamplées via ffill (le prix horaire s'applique
        # à chaque slot 15 min). La météo est fetchée en horaire et interpolée à 15 min.
        #
        # meteo_mode : "department" (défaut) garde la météo par département (96x5 colonnes,
        # le modèle voit la structure spatiale) ; "national" l'agrège en une moyenne
        # pondérée population (baseline plus compacte).
        #
        # nuclear : charge les features nucléaires (production J-2, arrêts planifiés
        # REMIT). Premier téléchargement lent (~20 min), sans gain mesuré sur 2024-2026.
        # neighbours : charge les prix DA voisins. Non connus avant l'enchère -> à
        # réserver à l'analyse a posteriori (learn(use_neighbour_prices=True)).
        if freq not in _SUPPORTED_FREQS:
            raise ValueError(f"freq doit être dans {_SUPPORTED_FREQS}, reçu '{freq}'")
        if meteo_mode not in _SUPPORTED_METEO_MODES:
            raise ValueError(
                f"meteo_mode doit être dans {_SUPPORTED_METEO_MODES}, reçu '{meteo_mode}'"
            )
        self.data = None
        self.model = None
        self.model_type = None
        self.renewable_models = None  # modèle 1, entraîné sur tout l'historique
        self.renewables = None        # production estimée (MW), une ligne par pas de temps
        self.start = start
        self.end = end
        self.freq = freq
        self.meteo_mode = meteo_mode
        self.nuclear = nuclear
        self.neighbours = neighbours

    def initialize(self):
        print(
            f"[EnergyMarket.initialize] start={self.start}, end={self.end}, "
            f"freq={self.freq}, meteo_mode={self.meteo_mode}"
        )
        self.data = self._load(self.start, self.end)
        self.model = self.renewables = self.renewable_models = None  # à réapprendre
        print(f"[EnergyMarket.initialize] Données chargées : {len(self.data)} lignes")

    def _load(self, start, end):
        return load_data(
            start, end, freq=self.freq, nuclear=self.nuclear, neighbours=self.neighbours,
            meteo="forecast",  # météo prévue : la même qu'en conditions réelles
        )

    def _load_actual_output(self, start, end):
        return load_renewable_generation(start, end).set_index("time")

    def _output_inputs(self, since=None) -> pd.DataFrame:
        # Entrées du modèle 1. Toujours à l'heure : la production réalisée est horaire.
        d = self.data if since is None else self.data[self.data["time"] >= since]
        return renewable_inputs(d[d["time"].dt.minute == 0])

    def _to_freq(self, estimates: pd.DataFrame) -> pd.DataFrame:
        return to_quarter_hours(estimates) if self.freq == "15min" else estimates

    def _learn_output(self):
        # Modèle 1 : météo + capacités -> production solaire et éolienne. Le modèle de
        # prix apprend sur des estimations hors échantillon, comme il en recevra en réel.
        inputs = self._output_inputs()
        first, last = inputs.index.min(), inputs.index.max()
        if (last - first).days < MIN_HISTORY_DAYS:
            raise ValueError(f"Il faut au moins {MIN_HISTORY_DAYS} jours d'historique : avancer start.")
        print("[EnergyMarket.learn] Modèle 1 : production solaire et éolienne")
        actual = self._load_actual_output(f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}")
        est = walk_forward_renewables(inputs, actual)
        self.renewable_models = fit_renewables(inputs[inputs.index <= last - EMBARGO], actual)
        for kind, label in (("solar", "solaire"), ("wind", "éolien")):
            j = est[[f"{kind}_estimate"]].join(actual[f"{kind}_actual"]).dropna()
            err = (j.iloc[:, 0] - j.iloc[:, 1]).abs().mean() / j.iloc[:, 1].mean()
            print(f"  - {label} : erreur hors échantillon {err:.1%} de la production moyenne")
        self.renewables = self._to_freq(est)

    def learn(self, model_type, use_neighbour_prices: bool = False, neg_features: bool = False):
        if use_neighbour_prices and not self.neighbours:
            raise ValueError("use_neighbour_prices=True requiert EnergyMarket(neighbours=True).")
        if self.renewables is None:
            self._learn_output()
        print(f"[EnergyMarket.learn] Modèle 2 : prix, {model_type} (météo {self.meteo_mode})")
        self.model_type = model_type
        self.model = model_learn(
            self.data, model_type, meteo_mode=self.meteo_mode,
            use_neighbour_prices=use_neighbour_prices, neg_features=neg_features,
            renewables=self.renewables,
        )
        print("[EnergyMarket.learn] Modèle prêt")
        # Récap visuel : dernier jour, dernier mois, dernière année, sur les
        # prédictions hors échantillon de la validation croisée.
        self._plot_training_summary()

    def _last_priced_day(self) -> pd.Timestamp:
        # Dernier jour dont tous les prix sont connus.
        last = self.data.loc[self.data["price"].notna(), "time"].max()
        step = pd.Timedelta(minutes=15 if self.freq == "15min" else 60)
        return (last + step).normalize() - pd.Timedelta(days=1)

    def _ensure_data_covers(self, date_ts: pd.Timestamp) -> None:
        # Étend self.data jusqu'à date_ts et rafraîchit les jours dont le prix manquait
        # encore au dernier chargement.
        last_priced = self._last_priced_day()
        if date_ts <= last_priced:
            return
        extra_start = f"{last_priced + pd.Timedelta(days=1):%Y-%m-%d}"
        print(f"[EnergyMarket] Mise à jour des données : {extra_start} -> {date_ts.date()}")
        extra = self._load(extra_start, f"{date_ts:%Y-%m-%d}")
        self.data = (
            pd.concat([self.data, extra], ignore_index=True)
            .drop_duplicates(subset=["time", "code"], keep="last")
            .sort_values(["time", "code"])
            .reset_index(drop=True)
        )
        # Production estimée des jours ajoutés. Un jour de marge avant, car le modèle 1
        # regarde aussi le vent des heures voisines.
        since = pd.Timestamp(extra_start)
        est = predict_renewables(self.renewable_models,
                                 self._output_inputs(since - pd.Timedelta(days=1)))
        self.renewables = pd.concat([
            self.renewables[self.renewables.index < since],
            self._to_freq(est[est.index >= since]),
        ])

    def _forecast_day(self, date_ts: pd.Timestamp):
        # Prévision "live" d'un jour. Si le prix de la veille n'est pas encore connu
        # (J+2, J+3), on prédit jour par jour en réinjectant la prévision comme lag.
        ctx = self.data[(self.data["time"] >= date_ts - pd.Timedelta(days=15))
                        & (self.data["time"] < date_ts + pd.Timedelta(days=1))].copy()
        missing = ctx.loc[ctx["load_forecast"].isna() & (ctx["time"] >= date_ts), "time"].nunique()
        if missing:
            print(f"[EnergyMarket] ATTENTION : consommation prévue pas encore publiée ({missing} "
                  f"créneaux le {date_ts.date()}). Prévision très incertaine.")
        day = min(date_ts, self._last_priced_day() + pd.Timedelta(days=1))
        while True:
            upto = ctx[ctx["time"] < day + pd.Timedelta(days=1)]
            pred = predict_price_from_data(self.model, upto, self.renewables)
            pred = pred[pred.index.normalize() == day]
            if day == date_ts:
                proba = predict_spike_proba(self.model, upto, self.renewables)
                return pred, proba[proba.index.normalize() == day]
            print(f"[EnergyMarket] Prix du {day.date()} inconnu : remplacé par sa prévision")
            ctx["price"] = ctx["price"].fillna(ctx["time"].map(pred))
            day += pd.Timedelta(days=1)

    def _build_eval_df(self) -> pd.DataFrame:
        # 'predicted' (hors échantillon) et 'real', indexés par time.
        oof = self.model["oof_pred"].set_index("time").sort_index()
        return oof[["y_pred", "y_true"]].rename(columns={"y_pred": "predicted", "y_true": "real"})

    def _plot_training_summary(self):
        if self.model is None:
            return
        df = self._build_eval_df()
        if df.empty:
            print("[EnergyMarket.learn] Pas de données pour le récap visuel.")
            return

        end_ts = pd.to_datetime(self.end).normalize()
        model_name = self.model_type or "?"

        # 1) Dernier jour au pas natif (1h ou 15min selon self.freq).
        day_mask = df.index.normalize() == end_ts
        day_slice = df.loc[day_mask]
        if day_slice.empty:
            # Fallback : le dernier jour effectivement présent dans les données.
            last_present = df.index.normalize().max()
            day_slice = df.loc[df.index.normalize() == last_present]
            end_ts = last_present
        self._plot_eval_window(
            day_slice,
            title=f"[{model_name}] Dernier jour — {end_ts.strftime('%A %d %B %Y')} ({self.freq})",
            xfmt="%H:%M",
            xlocator=mdates.HourLocator(interval=2),
            xlim=(end_ts, end_ts + pd.Timedelta(hours=23, minutes=59)),
            xlabel="Heure de la journée",
        )

        # 2) Dernier mois (30 jours glissants), moyenne par jour.
        month_start = end_ts - pd.Timedelta(days=30)
        month_slice = df.loc[df.index >= month_start]
        month_daily = month_slice.resample("D").mean()
        self._plot_eval_window(
            month_daily,
            title=f"[{model_name}] Dernier mois (moyenne journalière) — "
                  f"{month_start.strftime('%d %b %Y')} → {end_ts.strftime('%d %b %Y')}",
            xfmt="%d %b",
            xlocator=mdates.DayLocator(interval=3),
            xlim=(month_start, end_ts),
            xlabel="Jour",
        )

        # 3) Dernière année (365 jours glissants), moyenne par jour.
        year_start = end_ts - pd.Timedelta(days=365)
        year_slice = df.loc[df.index >= year_start]
        year_daily = year_slice.resample("D").mean()
        self._plot_eval_window(
            year_daily,
            title=f"[{model_name}] Dernière année (moyenne journalière) — "
                  f"{year_start.strftime('%b %Y')} → {end_ts.strftime('%b %Y')}",
            xfmt="%b %Y",
            xlocator=mdates.MonthLocator(interval=1),
            xlim=(year_start, end_ts),
            xlabel="Mois",
        )

    def _plot_eval_window(self, df, title, xfmt, xlocator, xlim, xlabel):
        # df : DataFrame indexé par datetime, colonnes 'predicted' et 'real' (NaN possible).
        fig, ax = plt.subplots(figsize=(12, 4.5))

        ax.plot(
            df.index, df["predicted"].values,
            marker="x", markersize=5, linestyle="--", linewidth=1.5,
            color="#E67E22", label="Prix prédit (modèle)",
        )
        # Pour le réel : on ne trace que les points effectivement disponibles, sans interpoler.
        real = df["real"].dropna()
        if not real.empty:
            ax.plot(
                real.index, real.values,
                marker="o", markersize=4, linestyle="-", linewidth=1.8,
                color="#2E86AB", label="Prix réel (ENTSO-E)",
            )

        ax.xaxis.set_major_locator(xlocator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter(xfmt))
        if xlim is not None:
            ax.set_xlim(*xlim)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Prix (EUR/MWh)", fontsize=10)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(loc="best", frameon=True, framealpha=0.9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        fig.autofmt_xdate(rotation=30, ha="right")
        fig.tight_layout()
        plt.show()

    def score(self):
        # Affiche les scores hors échantillon du modèle.
        if self.model is None:
            raise RuntimeError("Aucun modèle entraîné : appeler learn() d'abord.")
        return model_score(self.model)

    def predict_from_meteo(self, date):
        # Prédit les 24h d'une journée. Compare au prix réel quand disponible,
        # heure par heure : aucune heure n'est moyennée ni interpolée.
        # On accepte une date jusqu'à MAX_FORWARD_DAYS après aujourd'hui : si
        # elle est au-delà du dataset déjà chargé, on étend self.data à la volée
        # (météo prévue, consommation prévue par ENTSO-E, production estimée par le
        # modèle 1). Le prix réel reste NaN tant qu'il n'est pas publié.
        print(f"[EnergyMarket.predict_from_meteo] date={date}")
        if self.data is None:
            raise RuntimeError("self.data est None : appeler initialize() d'abord.")
        if self.model is None:
            raise RuntimeError("self.model est None : appeler learn() d'abord.")

        date_ts = pd.to_datetime(date).normalize()
        start_ts = pd.to_datetime(self.start).normalize()
        today = pd.Timestamp.today().normalize()
        max_allowed = today + pd.Timedelta(days=MAX_FORWARD_DAYS)
        if date_ts < start_ts:
            raise ValueError(
                f"date {date_ts.date()} antérieure au start configuré ({start_ts.date()})"
            )
        if date_ts > max_allowed:
            raise ValueError(
                f"date {date_ts.date()} au-delà de la limite (aujourd'hui + "
                f"{MAX_FORWARD_DAYS} jours = {max_allowed.date()})"
            )

        # Si la date demandée dépasse le dataset, on charge le complément.
        self._ensure_data_covers(date_ts)

        times = pd.to_datetime(self.data["time"])
        if not (times.dt.normalize() == date_ts).any():
            raise ValueError(
                f"Aucune donnée météo pour {date_ts.date()} dans self.data "
                "après extension. Vérifie la disponibilité Open-Meteo / ENTSO-E."
            )

        # Date vue à l'entraînement : on montre la prédiction hors échantillon du
        # backtest, pas celle d'un modèle qui connaît déjà la réponse.
        spike = None
        if date_ts <= pd.to_datetime(self.model["end"]):
            oof = self._build_eval_df()["predicted"]
            predicted = oof[oof.index.normalize() == date_ts]
            if predicted.empty:
                raise ValueError(
                    f"{date_ts.date()} n'est dans aucun pli de test : le modèle n'a pas de "
                    f"prédiction hors échantillon avant le {oof.index.min().date()}."
                )
            print("[EnergyMarket] Date passée : prédiction hors échantillon du backtest")
        else:
            predicted, spike = self._forecast_day(date_ts)

        # Le prix réel ENTSO-E peut être manquant pour les heures les plus récentes :
        # on ne le construit que sur les heures où il existe vraiment (NaN exclus).
        real = None
        if "price" in self.data.columns:
            real_df = (
                self.data.loc[times.dt.normalize() == date_ts]
                .drop_duplicates(subset="time")
                .loc[:, ["time", "price"]]
                .dropna(subset=["price"])
                .sort_values("time")
            )
            if not real_df.empty:
                real = real_df.set_index("time")["price"]

        self._plot_prices(date_ts, real, predicted)
        self._print_comparison(date_ts, real, predicted)
        self._print_spike_report(date_ts, spike)
        return predicted, real

    def _print_spike_report(self, date_ts, spike):
        # Résume le risque de pic sur la journée à partir du classifieur dédié.
        if spike is None or spike.empty:
            return
        hi = spike[spike >= 0.5]
        if hi.empty:
            print(
                f"Risque de pic le {date_ts.date()} : faible "
                f"(proba max = {spike.max():.0%} à {spike.idxmax():%H:%M})."
            )
            return
        creneaux = ", ".join(f"{t:%H:%M} ({p:.0%})" for t, p in hi.items())
        print(
            f"Risque de pic le {date_ts.date()} : {len(hi)} créneau(x) flaggé(s) "
            f"(proba ≥ 50%) -> {creneaux}"
        )

    def _plot_prices(self, date_ts, real, predicted):
        fig, ax = plt.subplots(figsize=(11, 5))

        ax.plot(
            predicted.index, predicted.values,
            marker="x", markersize=7, linestyle="--", linewidth=1.8,
            color="#E67E22", label="Prix prédit (modèle)",
        )
        if real is not None and not real.empty:
            ax.plot(
                real.index, real.values,
                marker="o", markersize=6, linestyle="-", linewidth=2,
                color="#2E86AB", label="Prix réel (ENTSO-E)",
            )
            title = f"Prix horaire le {date_ts.strftime('%A %d %B %Y')} — réel vs prédit"
        else:
            title = (
                f"Prix horaire le {date_ts.strftime('%A %d %B %Y')} — "
                "prédit uniquement (réel non publié)"
            )

        # Axe horizontal : on n'affiche que les heures (HH:MM) et pas la date,
        # puisque tout le graphique correspond à la même journée.
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlim(
            date_ts,
            date_ts + pd.Timedelta(hours=23, minutes=59),
        )

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Heure de la journée", fontsize=11)
        ax.set_ylabel("Prix (EUR/MWh)", fontsize=11)
        ax.grid(True, which="major", alpha=0.35)
        ax.grid(True, which="minor", alpha=0.12)
        ax.legend(loc="best", frameon=True, framealpha=0.9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        fig.autofmt_xdate(rotation=0, ha="center")
        fig.tight_layout()
        plt.show()

    def _print_comparison(self, date_ts, real, predicted):
        n_pred = len(predicted)
        if real is None or real.empty:
            print(
                f"Le {date_ts.date()} : prédit sur {n_pred}h "
                f"(moyenne prédite = {predicted.mean():.2f} EUR/MWh). "
                "Aucun prix réel ENTSO-E disponible sur cette journée."
            )
            return

        # Jointure heure-par-heure : on ne compare que les heures où le réel existe.
        df = pd.concat(
            [real.rename("real"), predicted.rename("pred")], axis=1, join="inner"
        )
        if df.empty:
            print(
                f"Le {date_ts.date()} : prédit sur {n_pred}h mais aucune heure réelle "
                "ne coïncide avec une heure prédite."
            )
            return

        err = df["pred"] - df["real"]
        mae = err.abs().mean()
        rmse = float(np.sqrt((err ** 2).mean()))
        n_real = len(df)
        print(
            f"Le {date_ts.date()} : {n_real}/{n_pred}h avec prix réel — "
            f"moy réel={df['real'].mean():.2f}, moy prédit={df['pred'].mean():.2f}, "
            f"MAE={mae:.2f} EUR/MWh, RMSE={rmse:.2f} EUR/MWh."
        )
        if n_real < n_pred:
            print(
                f"  -> {n_pred - n_real}h restantes prédites sans contrepartie réelle "
                "(non agrégées dans les métriques ci-dessus)."
            )
