#!/usr/bin/env python3
"""Coût des sécheresses du Grand Est sur les trajectoires de SWI générées par SwiGAN.

La chaîne de cout_secheresse_departements.py, où le SWI des années tarifées
n'est plus l'observé mais celui des cartes d'inférence (`swigan/inference.py`) :

    SWI généré (trajectoire k, 2022-2025)
      -> éligibilité de la commune c l'année a      critère SWI, seuils 1 et 2
      -> intensité S_ct (déficit de juin à octobre)  intensite_swi.py
      -> coût(k, a) = Σ_c éligible × π × C_c × [τ_ct / τ_c] × [h_ct / h̄]

C_c = τ_c × Σ_m t_m × p_d × S_m est le coût de la commune reconnue (ONRN, GLM du
taux de dommage, prix au m²), inchangé. τ_ct = min(τ_c × g_ct / ḡ_c, τ_max) et
h_ct / h̄ sont les modulations de frequence_secheresse_swi.py et de
severite_secheresse_swi.py, tirage a posteriori par tirage. π est la
probabilité qu'une commune éligible soit reconnue (--p-reconnaissance, 0,15
par défaut), la même pour toutes les communes, comme dans
cout_secheresse_departements.py ; ce script ne lit pas la table des paramètres.

CE QUI VIENT DU SWI GÉNÉRÉ, ET CE QUI RESTE OBSERVÉ
---------------------------------------------------
Généré, pour chaque trajectoire : les douze SWI mensuels de chaque maille pour
les années de l'inférence. Ils décident de tout ce qui dépend de l'année
tarifée — le minimum annuel et son rang, donc les seuils 1 et 2 et
l'éligibilité, et le déficit S_ct, donc g et h.

Observé : ce qui précède l'inférence, et qui est le passé de la trajectoire.
  - la fenêtre glissante de 30 ans : 2022 se range parmi 1993-2021 observés et
    lui-même ; 2023 parmi 1994-2021 observés et 2022-2023 générés. Le seuil 2
    de 2023 lit donc le 2022 de la même trajectoire, pas le 2022 observé ;
  - la climatologie fixe 1981-2010 du déficit (quantile 20 % de chaque mois) ;
  - ḡ_c, moyenne de g sur les années 1995-2021 où la commune a été reconnue :
    c'est la calibration sur l'ONRN, antérieure à l'inférence.

Le rang oppose ainsi des années générées à des années observées : un biais du
générateur s'y lit comme un signal climatique (eligibilite_catnat.py,
« la fenêtre mixte »). Le script mesure ce biais sur 2022-2025, où l'observé
existe, et repasse le SWI observé dans exactement la même chaîne (scénario
« observé ») pour que l'écart de coût se lise directement.

L'intensité d'une commune est la moyenne des mailles du Grand Est qui la
couvrent, pondérée par la surface : la grille générée ne porte pas les mailles
des régions voisines, que intensite_swi.py (grille France) donne aux communes
de bordure. Le scénario « observé » suit la même règle.

Prérequis : ceux de cout_secheresse_departements.py avec --intensite et
--severite (cache d'intensité, tirages a posteriori), sauf les classeurs ONRN.
Usage : python3 cout_secheresse_swi_genere.py
            [--swi-genere ../Outputs/inference_grand_est_400ep_nomask_rcp85.npy]
            [--grille "../Outputs/rcp_8.5/Grand Est/Grand_Est_2022_2025.parquet"]
            [--intensite deficit_iid_seuil deficit_bym2_seuil] [--severite deficit]
            [--plafond-s] [--annee-dommage 2024] [--p-reconnaissance 0.15]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cout_secheresse_departements import (CODE, COEFS, DEPARTEMENTS, MAISONS, MODALITES, OUT,
                                          P_RECONNAISSANCE, PRIX, SWI, TAUX, TIRAGES_COUT,
                                          charger_swi, correspondance, effets_glm,
                                          eligibilite_communes, lire_tirages,
                                          maisons_par_commune, prix_departements)
from eligibilite_catnat import (FENETRE_DEFAUT, RANG_5_ANS, RANG_10_ANS, appliquer_seuils,
                                rangs_glissants)
from extract_maisons import GRAND_EST
from extraire_catnat import CATNAT_DEFAUT
from intensite_swi import (REFERENCE, charger_intensite, climatologie, cube_mensuel, magnitudes,
                           vers_communes)
from prix_m2_communes import referentiel, voisinages
from taux_destruction_onrn import DEBUT, FIN, TAU_MAX, annees_reconnues

ROOT = Path(__file__).resolve().parent
GENERE = ROOT.parent / "Outputs" / "inference_grand_est_400ep_nomask_rcp85.npy"
GRILLE = SWI / "Grand_Est_2022_2025.parquet"
SORTIE = OUT / "cout_secheresse_swi_genere_{}.csv"
OBSERVE = "observé"
SANS = "sans intensité"


# --------------------------------------------------------------------------- #
# SWI généré : du .npy aux mailles                                             #
# --------------------------------------------------------------------------- #

def charger_genere(chemin: Path, grille: Path, mailles: pd.DataFrame
                   ) -> tuple[np.ndarray, list[int]]:
    """Cartes générées en (trajectoire, année, mois, maille), et leurs années.

    `utils.preprocessing.dataframe_to_rasters` trie par (année, mois, y, x) et met
    à plat en (hauteur, largeur) : la ligne i est le i-ème y croissant, la colonne
    j le j-ème x croissant, sur la grille complétée par `fill_all_missing_pixels`
    (produit cartésien des x et des y du parquet d'entrée). Les pixels de
    remplissage, masqués à l'inférence, ne sont jamais lus : seules les mailles de
    `mailles` le sont.
    """
    cartes = np.load(chemin)
    if cartes.ndim == 5:
        cartes = cartes[:, :, 0]
    n_traj, n_pas, hauteur, largeur = cartes.shape
    ref = pd.read_parquet(grille, columns=["year", "month", "x", "y"])
    xs, ys = np.sort(ref["x"].unique()), np.sort(ref["y"].unique())
    if (len(ys), len(xs)) != (hauteur, largeur):
        raise SystemExit(f"{chemin.name} est {hauteur}x{largeur}, {grille.name} porte "
                         f"{len(ys)} y × {len(xs)} x")
    ligne, col = np.searchsorted(ys, mailles["y"]), np.searchsorted(xs, mailles["x"])
    if (ligne >= hauteur).any() or (col >= largeur).any() or \
            (ys[ligne] != mailles["y"]).any() or (xs[col] != mailles["x"]).any():
        raise SystemExit(f"{grille.name} : des mailles du SWI observé manquent à la grille")
    cal = ref[["year", "month"]].drop_duplicates().sort_values(["year", "month"]).tail(n_pas)
    annees = sorted(cal["year"].unique())
    if n_pas != 12 * len(annees) or cal["month"].tolist() != list(range(1, 13)) * len(annees):
        raise SystemExit(f"{chemin.name} : {n_pas} pas ne font pas des années civiles entières")
    plat = cartes.reshape(n_traj, n_pas, -1)[:, :, ligne * largeur + col].astype(np.float64)
    return plat.reshape(n_traj, len(annees), 12, len(mailles)), [int(a) for a in annees]


def greffer(cube: np.ndarray, annees: np.ndarray, genere: np.ndarray,
            annees_g: list[int]) -> np.ndarray:
    """Cube (maille, année, mois) observé, les années générées d'une trajectoire à leur place."""
    c = cube.copy()
    c[:, np.searchsorted(annees, annees_g), :] = genere.transpose(2, 0, 1)
    return c


# --------------------------------------------------------------------------- #
# Un scénario de SWI -> éligibilité et intensité par commune                   #
# --------------------------------------------------------------------------- #

def lire_scenario(cube: np.ndarray, clim: dict, ids: np.ndarray, annees: np.ndarray,
                  voulues: list[int], corr: pd.DataFrame, communes, adjacence
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mailles (rang, seuils), éligibilité et intensité des communes, pour les années voulues."""
    mag = magnitudes(cube, clim)
    rangs = rangs_glissants(mag["swi_min"].astype(np.float32), FENETRE_DEFAUT)
    seuils = appliquer_seuils(rangs, RANG_10_ANS, RANG_5_ANS)
    rp5 = ~np.isnan(rangs) & (np.nan_to_num(rangs, nan=np.inf) <= RANG_5_ANS)
    j = np.searchsorted(annees, voulues)
    m = pd.DataFrame({"maille": np.repeat(ids, len(j)), "annee": np.tile(voulues, len(ids)),
                      "rang": rangs[:, j].ravel(), "seuil1": seuils["seuil1"][:, j].ravel(),
                      "seuil2": seuils["seuil2"][:, j].ravel(), "rp5": rp5[:, j].ravel(),
                      "swi_min": mag["swi_min"][:, j].ravel(),
                      "deficit": mag["deficit"][:, j].ravel()})
    elig = eligibilite_communes(m[["maille", "annee", "rang", "seuil1", "seuil2", "rp5"]],
                                corr, communes, adjacence)
    inten = vers_communes(corr, ids, np.asarray(voulues), {k: v[:, j] for k, v in mag.items()},
                          rangs[:, j], {k: seuils[k][:, j] for k in ["seuil1", "seuil2"]})
    return m, elig, inten


def en_tableau(t: pd.DataFrame, col: str, codes: np.ndarray, annees: list[int],
               vide) -> np.ndarray:
    """(commune, année) dans l'ordre de `codes` ; `vide` pour une commune sans maille."""
    p = t.pivot(index=CODE, columns="annee", values=col).reindex(index=codes, columns=annees)
    return (p if vide is None else p.fillna(vide)).to_numpy()


# --------------------------------------------------------------------------- #
# Coût d'une commune reconnue (cout_secheresse_departements.main)              #
# --------------------------------------------------------------------------- #

def communes_reconnues(annee_dommage: str) -> pd.DataFrame:
    constante, effets = effets_glm(COEFS, MODALITES)
    if annee_dommage not in effets["annee"]:
        raise SystemExit(f"--annee-dommage {annee_dommage} absente du GLM")
    niveau = constante * effets["annee"][annee_dommage]
    d = maisons_par_commune(MAISONS, effets)
    taux = pd.read_csv(TAUX, dtype={CODE: str}, usecols=[CODE, "libelle_commune", "tau_retenu"])
    d = d.merge(taux, on=CODE, how="left")
    d["prix_m2"] = d["dep"].map(prix_departements(PRIX))
    d["effet_dep"] = d["dep"].map(effets["dep"]).fillna(1.0)
    d["cout_par_sinistre"] = (niveau * d["effet_dep"] * d["prix_m2"]
                              * d["surface_ponderee"] / d["n_maisons"])
    d["cout_si_reconnue"] = (d["tau_retenu"] * d["n_maisons"] * d["cout_par_sinistre"]).fillna(0)
    return d


# --------------------------------------------------------------------------- #
# Modulations g et h (cout_secheresse_departements.modulations)                #
# --------------------------------------------------------------------------- #

class Modulation:
    """τ_ct / τ_c (× h / h̄) pour une variante de fréquence, ḡ_c calculé sur l'observé."""

    def __init__(self, variante: str, severite: tuple | None, d: pd.DataFrame,
                 elig_hist: pd.DataFrame, reco: pd.DataFrame, plafond: bool, n_tirages: int):
        from frequence_secheresse_swi import SORTIE as GABARIT_G, exposition_france, multiplicateur
        self.g = multiplicateur
        self.tir, self.meta = lire_tirages(GABARIT_G, variante, n_tirages, 0)
        self.sev, self.plafond = severite, plafond
        if severite and len(self.tir) != len(severite[0]):
            raise SystemExit("tirages de fréquence et de sévérité en nombres différents")
        codes = d[CODE].to_numpy()
        argile = exposition_france().set_index(CODE)["argile"]
        self.argile = d[CODE].map(argile).fillna(
            argile[argile.index.str[:2].isin(GRAND_EST)].median()).to_numpy()
        tau = d["tau_retenu"].to_numpy()
        self.tau_ok = np.nan_to_num(tau) > 0
        self.tau = np.nan_to_num(tau)
        # ḡ_c : années reconnues 1995-2021, intensité observée (cache France), E du critère SWI.
        hist = list(range(DEBUT, FIN + 1))
        inten = charger_intensite()
        inten = inten[inten[CODE].isin(set(codes)) & inten["annee"].between(DEBUT, FIN)]
        s = en_tableau(inten, self.meta["intensite"], codes, hist, None).astype(float)
        e = en_tableau(elig_hist, "eligible", codes, hist, False).astype(bool)
        r = reco[reco["annee"].between(DEBUT, FIN)].assign(v=True).drop_duplicates([CODE, "annee"])
        reconnue = en_tableau(r, "v", codes, hist, False).astype(bool)
        somme = np.zeros((len(self.tir), len(codes)))
        for j in range(len(hist)):
            somme += self.brut(self.tir, self.meta, s[:, j], e[:, j]) * reconnue[:, j]
        n_reco = reconnue.sum(axis=1)
        gbar = somme / np.maximum(n_reco, 1)
        dep = d["dep"].to_numpy()
        for x in np.unique(dep):
            dans = dep == x
            if (n_reco[dans] == 0).any() and n_reco[dans].sum() > 0:
                gbar[:, dans & (n_reco == 0)] = (somme[:, dans].sum(axis=1)
                                                 / n_reco[dans].sum())[:, None]
        gbar[:, n_reco == 0] = np.where(gbar[:, n_reco == 0] > 0, gbar[:, n_reco == 0], 1.0)
        self.gbar = gbar

    def brut(self, tir: pd.DataFrame, meta: dict, s: np.ndarray, e: np.ndarray | None
             ) -> np.ndarray:
        """g (ou h, sans e) d'une année, une ligne par tirage ; 1 sans intensité connue."""
        f = np.ones((len(tir), len(s)))
        ok = ~np.isnan(s)
        f[:, ok] = self.g(tir, meta, s[ok], self.argile[ok], self.plafond,
                          eligible=None if e is None else e[ok])
        return f

    def facteur(self, s: np.ndarray, e: np.ndarray, avec_h: bool) -> np.ndarray:
        """Coût de l'année rapporté à C_c, (tirages, communes)."""
        g = self.brut(self.tir, self.meta, s, e) / self.gbar
        f = np.where(self.tau_ok, np.minimum(self.tau * g, TAU_MAX)
                     / np.where(self.tau_ok, self.tau, 1.0), 1.0)
        if avec_h:
            tir_h, meta_h, hbar = self.sev
            f = f * self.brut(tir_h, meta_h, s, None) / hbar
        return f


# --------------------------------------------------------------------------- #
# Rapport                                                                      #
# --------------------------------------------------------------------------- #

def _m(v: float) -> str:
    return f"{v / 1e6:,.1f}"


def diagnostic_biais(obs: pd.DataFrame, gen: list[pd.DataFrame], annees: list[int]) -> None:
    """Minimum annuel et déficit générés contre observés, par maille, sur le recouvrement."""
    print("\n=== SWI généré contre observé, par maille (moyenne des trajectoires) ===")
    g = pd.concat(gen).groupby(["maille", "annee"], as_index=False)[["swi_min", "deficit"]].mean()
    x = obs.merge(g, on=["maille", "annee"], suffixes=("_obs", "_gen"))
    t = x.groupby("annee").agg(
        swi_min_obs=("swi_min_obs", "mean"), swi_min_gen=("swi_min_gen", "mean"),
        deficit_obs=("deficit_obs", "mean"), deficit_gen=("deficit_gen", "mean"))
    t["ecart_swi_min"] = t["swi_min_gen"] - t["swi_min_obs"]
    t["correlation_spatiale"] = [np.corrcoef(*x.loc[x["annee"] == a, ["swi_min_obs",
                                 "swi_min_gen"]].to_numpy().T)[0, 1] for a in t.index]
    print(t.reindex(annees).to_string(float_format=lambda v: f"{v:.3f}"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--swi-genere", type=Path, default=GENERE, help=".npy de swigan/inference.py")
    p.add_argument("--grille", type=Path, default=GRILLE, help="parquet d'entrée de l'inférence")
    p.add_argument("--swi", type=Path, default=SWI, help="dossier des parquets SWI du Grand Est")
    p.add_argument("--catnat", type=Path, default=CATNAT_DEFAUT)
    p.add_argument("--annee-dommage", default="2024")
    p.add_argument("--p-reconnaissance", type=float, default=P_RECONNAISSANCE,
                   help="probabilité qu'une commune éligible au critère SWI soit reconnue, "
                        f"appliquée à son coût (défaut {P_RECONNAISSANCE:g} ; 1 : toutes reconnues)")
    p.add_argument("--intensite", nargs="+", default=["deficit_iid_seuil", "deficit_bym2_seuil"])
    p.add_argument("--severite", nargs="+", default=["deficit"])
    p.add_argument("--plafond-s", action="store_true",
                   help="intensité ramenée au maximum observé à l'estimation")
    p.add_argument("--tirages-cout", type=int, default=TIRAGES_COUT)
    a = p.parse_args()
    if not 0 <= a.p_reconnaissance <= 1:
        p.error("--p-reconnaissance doit être entre 0 et 1")
    pi = a.p_reconnaissance

    # SWI observé, SWI généré, climatologie fixe.
    swi, mailles = charger_swi(a.swi)
    cube, ids, annees = cube_mensuel(swi)
    clim = climatologie(cube, annees, REFERENCE)
    genere, annees_g = charger_genere(a.swi_genere, a.grille, mailles)
    n_traj = len(genere)
    print(f"SWI observé : {len(mailles)} mailles, {annees[0]}-{annees[-1]} ; généré : {n_traj} "
          f"trajectoires, {annees_g[0]}-{annees_g[-1]} ({a.swi_genere.name})")
    if annees_g[0] > annees[-1] + 1:
        raise SystemExit("trou entre l'observé et le généré : fenêtre de 30 ans incomplète")

    communes = referentiel()
    communes = communes[communes["code_departement"].isin(GRAND_EST)].reset_index(drop=True)
    corr = correspondance(communes, mailles)
    adjacence = voisinages(communes, 1)[0]

    print("maisons :")
    d = communes_reconnues(a.annee_dommage)
    codes, cout, dep = d[CODE].to_numpy(), d["cout_si_reconnue"].to_numpy(), d["dep"].to_numpy()
    print(f"  {d['n_maisons'].sum():,.0f} maisons dans {len(d):,} communes ; coût si toutes "
          f"reconnues {_m(cout.sum())} M€ ; P(reconnaissance | éligibilité) {pi:g}")

    # Scénarios : l'observé (référence) et chaque trajectoire, lus par la même chaîne.
    hist = list(range(DEBUT, FIN + 1))
    _, elig_hist, _ = lire_scenario(cube, clim, ids, annees, hist, corr, communes, adjacence)
    scenarios = {}
    if set(annees_g) <= set(annees):
        scenarios[OBSERVE] = lire_scenario(cube, clim, ids, annees, annees_g, corr, communes,
                                           adjacence)
    annees_k = np.arange(annees[0], max(annees[-1], annees_g[-1]) + 1)
    socle = np.full((len(ids), len(annees_k), 12), np.nan)
    socle[:, :len(annees), :] = cube
    for k in range(n_traj):
        scenarios[k] = lire_scenario(greffer(socle, annees_k, genere[k], annees_g), clim, ids,
                                     annees_k, annees_g, corr, communes, adjacence)
    if OBSERVE in scenarios:
        diagnostic_biais(scenarios[OBSERVE][0], [scenarios[k][0] for k in range(n_traj)], annees_g)

    # Modulations.
    from severite_secheresse_swi import SORTIE as GABARIT_H
    reco = annees_reconnues(a.catnat)
    severites = {}
    for v in a.severite:
        tir_h, meta_h = lire_tirages(GABARIT_H, v, a.tirages_cout, 1)
        severites[meta_h["intensite"]] = (tir_h, meta_h, tir_h["hbar"].to_numpy()[:, None])
    modulations = {}
    for v in a.intensite:
        mod = Modulation(v, None, d, elig_hist, reco, a.plafond_s, a.tirages_cout)
        mod.sev = severites.get(mod.meta["intensite"])
        modulations[v] = mod
    variantes = [SANS] + [f"{v} × h" if h else v for v in a.intensite
                          for h in ([False, True] if modulations[v].sev else [False])]

    # Coûts : (scénario, année, variante) -> coûts par tirage ; moyennes par commune.
    lignes, par_commune, par_dep = [], {}, []
    tirages_traj = {(an, v): [] for an in annees_g for v in variantes}
    p_elig = np.zeros((len(codes), len(annees_g)))
    for nom, (m, elig, inten) in scenarios.items():
        e = en_tableau(elig, "eligible", codes, annees_g, False).astype(bool)
        s3 = en_tableau(elig, "seuil3", codes, annees_g, False).astype(bool)
        if nom != OBSERVE:
            p_elig += e / n_traj
        for j, an in enumerate(annees_g):
            mj = m[m["annee"] == an]
            base = {"scenario": nom, "annee": an, "mailles_seuil1": int(mj["seuil1"].sum()),
                    "mailles_seuil2": int(mj["seuil2"].sum()),
                    "communes_eligibles": int(e[:, j].sum()), "communes_seuil3": int(s3[:, j].sum()),
                    "communes_reconnues_attendues": pi * e[:, j].sum(),
                    "swi_min_moyen": mj["swi_min"].mean(), "deficit_moyen": mj["deficit"].mean()}
            ce = pi * cout * e[:, j]
            for v in variantes:
                if v == SANS:
                    c = ce[None, :]
                else:
                    mod = modulations[v.removesuffix(" × h")]
                    s = en_tableau(inten, mod.meta["intensite"], codes, annees_g, None)[:, j]
                    c = mod.facteur(s.astype(float), e[:, j], v.endswith(" × h")) * ce
                tot = c.sum(axis=1)
                lignes.append({**base, "variante": v, "cout": tot.mean(),
                               "q05": np.quantile(tot, .05), "q95": np.quantile(tot, .95)})
                moy = c.mean(axis=0)
                par_dep.append(pd.Series(moy).groupby(dep).sum().rename_axis("dep").reset_index(
                    name="cout").assign(scenario=nom, annee=an, variante=v))
                if nom != OBSERVE:
                    tirages_traj[an, v].append(tot)
                    cle = f"cout_{an}_{v.replace(' × ', '_x_').replace(' ', '_')}"
                    par_commune[cle] = par_commune.get(cle, 0) + moy / n_traj
    t = pd.DataFrame(lignes)
    g = t[t["scenario"] != OBSERVE]

    print(f"\n=== Éligibilité au critère SWI (seuil 1 ou 2), {len(mailles)} mailles, "
          f"{len(codes):,} communes ===")
    u = g[g["variante"] == SANS].groupby("annee").agg(
        mailles_s1=("mailles_seuil1", "mean"), mailles_s2=("mailles_seuil2", "mean"),
        communes=("communes_eligibles", "mean"), communes_min=("communes_eligibles", "min"),
        communes_max=("communes_eligibles", "max"), seuil3=("communes_seuil3", "mean"),
        reconnues_attendues=("communes_reconnues_attendues", "mean"))
    if OBSERVE in scenarios:
        o = t[(t["scenario"] == OBSERVE) & (t["variante"] == SANS)].set_index("annee")
        u.insert(0, "observé : communes", o["communes_eligibles"])
        u.insert(0, "observé : mailles s1 / s2",
                 o["mailles_seuil1"].astype(str) + " / " + o["mailles_seuil2"].astype(str))
    print(u.to_string(float_format=lambda v: f"{v:,.1f}"))

    print(f"\n=== Coût Grand Est sur le SWI généré (M€) : moyenne sur {n_traj} trajectoires et "
          "tirages a posteriori\n    [5 % - 95 %, trajectoires et tirages confondus] "
          "{min - max des trajectoires} ===")
    synthese = []
    for an in annees_g:
        for v in variantes:
            x = np.stack(tirages_traj[an, v])            # (trajectoires, tirages)
            par_traj = x.mean(axis=1)
            synthese.append({"annee": an, "variante": v, "cout": x.mean(),
                             "q05": np.quantile(x, .05), "q95": np.quantile(x, .95),
                             "trajectoire_min": par_traj.min(), "trajectoire_max": par_traj.max(),
                             "trajectoire_ecart_type": par_traj.std(ddof=1)})
    cumul = {v: np.stack([np.stack(tirages_traj[an, v]) for an in annees_g]).sum(axis=0)
             for v in variantes}
    libelle = f"{annees_g[0]}-{annees_g[-1]}"
    for v, x in cumul.items():
        par_traj = x.mean(axis=1)
        synthese.append({"annee": libelle, "variante": v, "cout": x.mean(),
                         "q05": np.quantile(x, .05), "q95": np.quantile(x, .95),
                         "trajectoire_min": par_traj.min(), "trajectoire_max": par_traj.max(),
                         "trajectoire_ecart_type": par_traj.std(ddof=1)})
    s = pd.DataFrame(synthese)
    if OBSERVE in scenarios:
        o = t[t["scenario"] == OBSERVE]
        o = pd.concat([o[["annee", "variante", "cout"]],
                       o.groupby("variante", as_index=False)["cout"].sum().assign(annee=libelle)])
        s = s.merge(o.rename(columns={"cout": "cout_swi_observe"}), on=["annee", "variante"])
    cellule = [f"{_m(c)} [{_m(a_)} - {_m(b)}] {{{_m(lo)} - {_m(hi)}}}" for c, a_, b, lo, hi in
               zip(s["cout"], s["q05"], s["q95"], s["trajectoire_min"], s["trajectoire_max"])]
    large = s.assign(cellule=cellule).pivot(index="annee", columns="variante", values="cellule")
    print(large.reindex(index=[*annees_g, libelle], columns=variantes).T.to_string())
    if OBSERVE in scenarios:
        print("\nmême chaîne sur le SWI observé (M€, moyenne a posteriori)")
        print(s.pivot(index="annee", columns="variante", values="cout_swi_observe")
              .reindex(index=[*annees_g, libelle], columns=variantes).T.map(_m).to_string())

    pd_ = pd.concat(par_dep)
    dg = (pd_[pd_["scenario"] != OBSERVE].groupby(["dep", "annee", "variante"], as_index=False)
          ["cout"].mean())
    retenues = [v for v in variantes if v.endswith(" × h")] or variantes[1:]
    print("\n=== Coût par département sur le SWI généré (M€, moyenne des trajectoires) ===")
    for v in [SANS, *retenues]:
        x = dg[dg["variante"] == v].pivot(index="dep", columns="annee", values="cout")
        x[libelle] = x.sum(axis=1)
        x.loc["Grand Est"] = x.sum()
        x.insert(0, "département", [DEPARTEMENTS.get(i, "") for i in x.index])
        print(f"\n{v}")
        print(x.to_string(formatters={c: _m for c in x.columns if c != "département"}))

    # Sorties.
    c = d[[CODE, "libelle_commune", "dep", "n_maisons", "tau_retenu", "cout_si_reconnue"]].copy()
    for j, an in enumerate(annees_g):
        c[f"p_eligible_{an}"] = p_elig[:, j]
    c = pd.concat([c, pd.DataFrame(par_commune, index=c.index)], axis=1)
    dg["departement"] = dg["dep"].map(DEPARTEMENTS)
    OUT.mkdir(exist_ok=True)
    print()
    for quoi, x in {"trajectoires": t, "synthese": s, "departements": dg, "communes": c}.items():
        x.to_csv(str(SORTIE).format(quoi), index=False)
        print(f"{quoi} -> {str(SORTIE).format(quoi)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
