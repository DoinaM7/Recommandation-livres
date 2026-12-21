from io import BytesIO
from pathlib import Path
import ast
import base64
import html
import random
import nltk
from nltk.corpus import stopwords
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
import streamlit as st
import streamlit.components.v1 as components



st.set_page_config(
    page_title="BDFL Analytics — Bibliothécaire numérique",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",)

st.markdown("""
<style>

/* Supprimer les marges de la page principale */
.block-container {
    padding-top: 0rem !important;
    padding-left: 0rem !important;
    padding-right: 0rem !important;
    max-width: 100% !important;
}

/* Supprimer les bordures arrondies de l'image */
[data-testid="stImage"] img {
    width: 100% !important;
    border-radius: 0px !important;
    margin: 0 !important;
}

/* Masquer la barre supérieure Streamlit */
[data-testid="stHeader"] {
    display: none;
}

</style>
""", unsafe_allow_html=True)



DOSSIER = Path(__file__).resolve().parent
IMAGES = DOSSIER / "images"
FICHIER_CSV = DOSSIER / "tables_jointures.csv"
ONGLETS_VALIDES = {"Accueil", "Recommandations", "Statistiques"}

CATEGORIES_ENVIES = {
    "🔎 Policier": ["mystery", "detective", "crime", "murder", "thriller", "policier"],
    "❤️ Romance": ["romance", "love", "amour", "marriage", "passion"],
    "🧙 Fantasy": ["fantasy", "magic", "wizard", "dragon", "elf", "fantastique"],
    "🌍 Aventure": ["adventure", "aventure", "voyage", "expedition", "quest", "island"],
    "🏛️ Histoire": ["history", "historical", "histoire", "war", "guerre", "empire"],
    "🚀 Science-fiction": ["science fiction", "sci-fi", "space", "alien", "future", "dystopia"],
    "🧸 Jeunesse": ["juvenile", "children", "kids", "jeunesse", "fairy"],
    "📚 Classiques": ["classic", "classics", "classique", "literature", "novel"],}


def _b64(path: Path) -> str | None:
    return base64.b64encode(path.read_bytes()).decode() if path.is_file() else None


def _visuel_bds() -> str | None:
    for p in [
        IMAGES / "bds_consulting.png", IMAGES / "bds_consulting.jpg",
        IMAGES / "logo_bds.png", IMAGES / "bds.png", IMAGES / "bds.jpg",
        DOSSIER / "bds_consulting.png", DOSSIER / "bds_consulting.jpg",]:
        enc = _b64(p)
        if enc:
            ext = "jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "png"
            return f"data:image/{ext};base64,{enc}"
    return None


def _recadrer_bds(box: tuple[float, float, float, float]) -> str | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    for src in [
        IMAGES / "bds_affiche.png", IMAGES / "bds_affiche.jpg",
        DOSSIER / "bds_affiche.png", DOSSIER / "bds_affiche.jpg",]:
        if src.exists():
            try:
                with Image.open(src) as img:
                    w, h = img.size
                    crop = img.crop((int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3]))).convert("RGB")
                    buf = BytesIO()
                    crop.save(buf, format="JPEG", quality=88)
                    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
            except Exception:
                continue
    return None


st.markdown(
    """
    <style>
        .stApp { background-color: #FFFFFF; color: #2E241F; }
        h1, h2, h3 { color: #2E241F !important; }
        div[data-testid="stAppViewContainer"] > section > div.block-container p { color: #2E241F; }
        label, div[data-testid="stWidgetLabel"] label, div[data-testid="stWidgetLabel"] p {
            color: #2E241F !important; font-weight: 600 !important; opacity: 1 !important;
        }
        div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
            background-color: #FAF7F2 !important; color: #2E241F !important;
            border: 1px solid #C8B9A6 !important; border-radius: 10px !important;
        }
        div[data-baseweb="input"] input, div[data-baseweb="select"] span, div[data-baseweb="select"] div {
            color: #2E241F !important;
        }
        div[data-baseweb="input"] input::placeholder { color: #7A6A5E !important; opacity: 1 !important; }
        div[data-testid="stAlert"] { border-radius: 10px !important; }
        div[data-testid="stAlert"] * { color: #FFFFFF !important; font-weight: 500 !important; }

        /* Bouton retour bien contrasté avant et après saisie */
        div[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"],
        div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"] {
            background-color: #EFE9E0 !important; color: #2E241F !important;
            -webkit-text-fill-color: #2E241F !important; border: 1px solid #C8B9A6 !important;
            border-radius: 10px !important; font-weight: 700 !important; font-size: 1.25rem !important; opacity: 1 !important;
        }
        div[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"] *,
        div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"] * {
            color: #2E241F !important; -webkit-text-fill-color: #2E241F !important;
            font-size: 1.25rem !important; opacity: 1 !important;
        }
        div[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"]:disabled,
        div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"]:disabled {
            background-color: #F5F1EB !important; border-color: #D8CEC2 !important; opacity: 1 !important;
        }
        div[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"]:disabled *,
        div[data-testid="stAppViewContainer"] div.stButton > button[kind="secondary"]:disabled * {
            color: #5C4D43 !important; -webkit-text-fill-color: #5C4D43 !important; opacity: 1 !important;
        }

        /* Colonne gauche adoucie + panneaux doré-ocre uniformes */
        section[data-testid="stSidebar"] {
            background-color: #2A150A !important; border-right: 1px solid #4F311D !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            display: flex;
            flex-direction: column;
            min-height: 94vh;
        }
        section[data-testid="stSidebar"] div.stButton { width: 100% !important; margin-bottom: 6px !important; }
        section[data-testid="stSidebar"] div.stButton > button,
        section[data-testid="stSidebar"] div.stButton > button * {
            font-size: 15px !important; line-height: 1.4 !important;
            color: #241309 !important; -webkit-text-fill-color: #241309 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button {
            width: 100% !important; min-width: 100% !important; height: 46px !important;
            text-align: left !important; justify-content: flex-start !important; align-items: center !important;
            border-radius: 10px !important; padding: 0 14px !important; font-weight: 600 !important;
            box-sizing: border-box !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
            background: linear-gradient(135deg, #D9AF52 0%, #C4973B 100%) !important;
            border: 1px solid #E8C76E !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #ECC66B 0%, #D9A73E 100%) !important;
            border: 2px solid #F5DF9E !important; font-weight: 700 !important;
        }

        /* Boutons page principale */
        div[data-testid="stAppViewContainer"] > section:not([data-testid="stSidebar"]) div.stButton > button:not([kind="primary"]):not([kind="secondary"]) {
            background-color: #FAF7F2 !important; color: #2E241F !important;
            -webkit-text-fill-color: #2E241F !important; border: 1px solid #C8B9A6 !important;
            border-radius: 10px !important; font-weight: 600 !important; min-height: 40px;
        }
        div[data-testid="stAppViewContainer"] > section:not([data-testid="stSidebar"]) div.stButton > button:not([kind="primary"]):not([kind="secondary"]) * {
            color: #2E241F !important; -webkit-text-fill-color: #2E241F !important;
        }
        div[data-testid="stAppViewContainer"] > section:not([data-testid="stSidebar"]) div.stButton > button:not([kind="primary"]):not([kind="secondary"]):hover {
            background-color: #795241 !important; border-color: #795241 !important;
        }
        div[data-testid="stAppViewContainer"] > section:not([data-testid="stSidebar"]) div.stButton > button:not([kind="primary"]):not([kind="secondary"]):hover * {
            color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
        }

        /* Accueil & sidebar */
        .citation-accueil {
            text-align: center; color: #795241 !important; font-size: 26px;
            font-family: Georgia, serif; font-style: italic; padding: 16px 20px; margin: 8px 0;
        }
        .auteur-accueil { color: #795241 !important; font-size: 20px; font-weight: 600; margin: -6px 0 8px 0; }
        .pied-accueil { text-align: center; color: #5C4D43 !important; font-size: 13px; margin-top: 24px; }

        .sidebar-top-title {
            text-align: center;
            font-family: Georgia, serif;
            font-size: 21px;
            font-weight: 700;
            line-height: 1.3;
            color: #E8C76E !important;
            -webkit-text-fill-color: #E8C76E !important;
            padding: 10px 6px 14px 6px;
            margin-bottom: 12px;
            border-bottom: 1px solid rgba(218, 175, 78, 0.28);
        }

        .sidebar-spacer {
            flex: 1 1 auto;
            min-height: 24px;
        }

        .bds-footer-box {
            text-align: center;
            padding: 12px 6px 6px 6px;
            border-top: 1px solid rgba(218, 175, 78, 0.28);
            margin-top: 16px;
        }
        .bds-logo-img { max-width: 185px; width: 100%; height: auto; border-radius: 10px; margin: 0 auto 6px auto; display: block; }
        .bds-brand-title {
            font-family: Georgia, serif; font-size: 19px; font-weight: 700; letter-spacing: 1.5px;
            color: #E8C76E !important; -webkit-text-fill-color: #E8C76E !important;
        }
        .bds-brand-sub {
            font-size: 10px; letter-spacing: 2px; text-transform: uppercase;
            color: #D6A849 !important; -webkit-text-fill-color: #D6A849 !important;
        }

        .couverture-accueil-box {
            width: 150px;
            height: 220px;
            background: linear-gradient(155deg, #795241 0%, #4E3327 100%);
            border-radius: 4px 12px 12px 4px;
            border-left: 10px solid #362219;
            box-shadow: 3px 5px 12px rgba(46, 36, 31, 0.16);
            padding: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #FFFFFF !important;
            font-weight: 700;
            font-size: 14px;
            line-height: 1.3;
        }

        /* Métriques & expander */
        div[data-testid="stMetric"] { background-color: #FFFFFF; border: 1px solid #E5DDD3; border-radius: 12px; padding: 14px 18px; }
        div[data-testid="stMetricLabel"] p { color: #5C4D43 !important; }
        div[data-testid="stMetricValue"] { color: #795241 !important; font-weight: 700; }
        details[data-testid="stExpander"] { background-color: #FAF7F2; border: 1px solid #E5DDD3; border-radius: 10px; }
        details[data-testid="stExpander"] * { color: #2E241F !important; }

        /* Grille des 5 cartes */
        .reco-grid {
            display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 16px; margin: 12px 0 16px 0; align-items: stretch;
        }
        @media (max-width: 1150px) { .reco-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
        @media (max-width: 640px) { .reco-grid { grid-template-columns: 1fr; } }

        .livre-silhouette-card {
            position: relative; width: 100%; min-width: 0; height: 335px;
            background: linear-gradient(155deg, #795241 0%, #4E3327 100%) !important;
            border-radius: 4px 16px 16px 4px; border-left: 14px solid #362219;
            box-shadow: 4px 6px 14px rgba(46, 36, 31, 0.16);
            padding: 14px; display: flex; flex-direction: column; justify-content: space-between;
            overflow: hidden; cursor: pointer; transition: transform 0.2s ease;
        }
        .livre-silhouette-card:hover { transform: translateY(-4px); }
        .livre-haut-carte { min-height: 22px; display: flex; align-items: center; }
        .livre-badge {
            background-color: #EFE9E0 !important; color: #2E241F !important;
            -webkit-text-fill-color: #2E241F !important; font-size: 10px; font-weight: 700;
            padding: 3px 8px; border-radius: 999px; text-transform: uppercase;
        }
        .livre-corps-avant-survol { display: flex; flex-direction: column; align-items: center; gap: 8px; }
        .livre-couverture-avant {
            width: 68px; height: 100px; object-fit: cover; border-radius: 6px;
            border: 1px solid rgba(255, 255, 255, 0.35);
        }
        .livre-titre-centre {
            color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
            font-size: 15px; font-weight: 700; line-height: 1.25; text-align: center;
            display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
        }
        .livre-infos-gen, .livre-infos-gen * {
            color: #FAF3EB !important; -webkit-text-fill-color: #FAF3EB !important;
            font-size: 11.5px; font-weight: 500; line-height: 1.4; text-align: center;
        }
        .livre-infos-gen { border-top: 1px solid rgba(255, 255, 255, 0.28); padding-top: 7px; }

        .livre-hover-resume-box {
            position: absolute; inset: 0; background-color: #FAF7F2 !important;
            padding: 16px; opacity: 0; visibility: hidden; transition: opacity 0.2s ease;
            display: flex; flex-direction: column; border-radius: 4px 16px 16px 4px;
            border: 2px solid #795241; z-index: 5;
        }
        .livre-silhouette-card:hover .livre-hover-resume-box { opacity: 1; visibility: visible; }
        .hover-resume-titre {
            font-size: 13px; font-weight: 700; color: #795241 !important;
            -webkit-text-fill-color: #795241 !important; margin-bottom: 8px;
            padding-bottom: 6px; border-bottom: 1px solid #E5DDD3;
        }
        .hover-resume-texte {
            font-size: 12px; line-height: 1.48; color: #2E241F !important;
            -webkit-text-fill-color: #2E241F !important; overflow-y: auto; flex: 1 1 auto;
        }
    </style>
    """,
    unsafe_allow_html=True,)


@st.cache_data
def charger_stopwords() -> list[str]:
    nltk.download("stopwords", quiet=True)
    mots = []
    for lang in ["english", "french", "italian", "german"]:
        mots += stopwords.words(lang)
    return list(set(mots))


def extraire_auteur_principal(val):
    if pd.isna(val):
        return None
    d = val if isinstance(val, dict) else None
    if d is None:
        try:
            d = ast.literal_eval(str(val))
        except (ValueError, SyntaxError):
            return str(val).strip()
    if isinstance(d, dict) and d:
        for nom, ordre in d.items():
            if ordre == 1:
                return nom
        return min(d.items(), key=lambda c: c[1])[0]
    return None


@st.cache_data
def charger_et_preparer_donnees(chemin_csv: str) -> pd.DataFrame:
    df = pd.read_csv(chemin_csv)
    if "auteur_principal" not in df.columns and "authors" in df.columns:
        df["auteur_principal"] = df["authors"].apply(extraire_auteur_principal)
    elif "authors" in df.columns:
        df["auteur_principal"] = df["auteur_principal"].fillna(df["authors"].apply(extraire_auteur_principal))

    df = df.drop(columns=[c for c in ["sous_titre", "nb_editions", "langues", "authors"] if c in df.columns])
    df = df[(df["sujet"].fillna("").str.strip() != "") | (df["resume"].fillna("").str.strip() != "")].copy()

    num = ["nb_pages_median", "nb_lecteurs", "nb_notes", "note_moyenne"]
    df[num] = df[num].fillna(df[num].median())
    for col in ["sujet", "resume"]:
        df[col] = df[col].fillna("")
    df["cover_url"] = df["cover_url"].fillna("") if "cover_url" in df.columns else ""
    df["titre"] = df["titre"].fillna("Titre inconnu")
    df["auteur_principal"] = df["auteur_principal"].fillna("Inconnu")
    return df.reset_index(drop=True)


@st.cache_resource
def entrainer_modele(df_model: pd.DataFrame, mots_vides: list[str]):
    num = ["nb_pages_median", "nb_lecteurs", "nb_notes", "note_moyenne"]
    texte = ["sujet", "resume"]
    trans = [("num", MinMaxScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), [])] + [
        (col, TfidfVectorizer(stop_words=mots_vides), col) for col in texte]
    k = min(200, len(df_model))
    pipe = Pipeline([
        ("preparation", ColumnTransformer(trans)),
        ("modele", NearestNeighbors(n_neighbors=k, metric="cosine")),])
    pipe.fit(df_model)
    return pipe


def obtenir_url_couverture_locale(ligne: pd.Series) -> str | None:
    url = str(ligne.get("cover_url", "") or "").strip()
    if url and url.lower() not in {"nan", "none"}:
        return url
    cover_id = ligne.get("cover_id")
    if pd.notna(cover_id):
        try:
            cid = int(float(cover_id))
            if cid > 0:
                return f"https://covers.openlibrary.org/b/id/{cid}-M.jpg"
        except (ValueError, TypeError):
            pass
    return None


def obtenir_resume_local(ligne: pd.Series) -> str:
    texte = str(ligne.get("resume", "") or "").strip()
    if texte and texte.lower() not in {"nan", "none"}:
        return texte
    return "Aucun résumé disponible pour ce livre."


def tirer_mise_en_avant_accueil(df_model: pd.DataFrame):
    """Tire aléatoirement 3 pépites et 1 livre du jour depuis le catalogue local."""
    if df_model is None or df_model.empty:
        return [], None

    qualite = df_model[
        (df_model["titre"].fillna("").str.strip() != "")
        & (df_model["titre"] != "Titre inconnu")
        & (df_model["note_moyenne"] >= 4.0)]
    pool = qualite if len(qualite) >= 4 else df_model

    avec_resume = pool[pool["resume"].fillna("").str.strip() != ""]
    pool_jour = avec_resume if not avec_resume.empty else pool
    livre_jour = pool_jour.sample(n=1, random_state=random.randint(1, 10_000_000)).iloc[0].to_dict()

    reste = pool[pool["titre"] != livre_jour["titre"]]
    if len(reste) < 3:
        reste = df_model[df_model["titre"] != livre_jour["titre"]]
    nb_pepites = min(3, len(reste))
    pepites_df = reste.sample(n=nb_pepites, random_state=random.randint(1, 10_000_000))
    pepites = [row.to_dict() for _, row in pepites_df.iterrows()]
    return pepites, livre_jour


def rechercher_livres_dynamique(df_model: pd.DataFrame, requete: str, limite: int = 10, score_min: int = 55) -> pd.DataFrame:
    terme = requete.strip().lower()
    if not terme:
        return pd.DataFrame()
    matches = process.extract(terme, df_model["titre"].astype(str).str.lower().tolist(), scorer=fuzz.WRatio, limit=limite, score_cutoff=score_min)
    if not matches:
        return pd.DataFrame()
    return df_model.iloc[[m[2] for m in matches]].copy()


def choisir_livre_categorie(df_model: pd.DataFrame, categorie_label: str, dernier_titre: str | None) -> str:
    mots = CATEGORIES_ENVIES.get(categorie_label, [])
    texte = (df_model["sujet"] + " " + df_model["resume"] + " " + df_model["titre"]).str.lower()
    masque = pd.Series(False, index=df_model.index)
    for m in mots:
        masque = masque | texte.str.contains(m, regex=False)
    candidats = df_model[masque]
    if candidats.empty:
        candidats = df_model
    bons = candidats[(candidats["note_moyenne"] >= 4.0) & (candidats["nb_notes"] >= 3)]
    if bons.empty:
        bons = candidats
    pool = bons.sort_values(by=["note_moyenne", "nb_notes"], ascending=[False, False]).head(30)
    if dernier_titre and len(pool) > 1:
        sans_doublon = pool[pool["titre"] != dernier_titre]
        if not sans_doublon.empty:
            pool = sans_doublon
    return str(pool.sample(n=1, random_state=random.randint(1, 1_000_000)).iloc[0]["titre"])


def generer_recommandations(df_model: pd.DataFrame, pipeline: Pipeline, index_depart: int) -> pd.DataFrame:
    prep = pipeline.named_steps["preparation"]
    modele = pipeline.named_steps["modele"]
    livre_start = df_model.iloc[[index_depart]]
    distances, positions = modele.kneighbors(prep.transform(livre_start), n_neighbors=modele.n_neighbors)

    id_depart = livre_start.iloc[0]["work_id"]
    auteur_depart = livre_start.iloc[0]["auteur_principal"]
    classement = df_model.iloc[positions[0]].copy()
    classement["distance"] = distances[0]
    classement = classement[classement["work_id"] != id_depart]

    vivier_auteur = classement[classement["auteur_principal"] == auteur_depart].head(20)
    quota_auteur_cible = 2
    nb_normale = quota_auteur_cible + max(0, quota_auteur_cible - len(vivier_auteur))

    autres = classement[classement["auteur_principal"] != auteur_depart]
    autres_fiables = autres[autres["nb_notes"] >= 3]
    vivier_normale = (autres_fiables if not autres_fiables.empty else autres).head(20)

    pepites = classement[
        (classement["distance"] < 0.5)
        & (classement["nb_notes"] >= 5)
        & (classement["nb_lecteurs"] <= 40)
        & (classement["note_moyenne"] >= 4.0)]
    if pepites.empty:
        nb_normale += 1

    recos, pris = [], {id_depart}

    def ajouter_aleatoire(src: pd.DataFrame, cat: str, limite: int):
        if src.empty or limite <= 0 or len(recos) >= 5:
            return
        disponibles = [(_, row) for _, row in src.iterrows() if row["work_id"] not in pris]
        if not disponibles:
            return
        random.shuffle(disponibles)
        for _, row in disponibles[: min(limite, 5 - len(recos))]:
            pris.add(row["work_id"])
            item = row.to_dict()
            item["categorie_reco"] = cat
            recos.append(item)

    ajouter_aleatoire(vivier_auteur, "même auteur", quota_auteur_cible)
    ajouter_aleatoire(vivier_normale, "recommandation normale", nb_normale)
    ajouter_aleatoire(pepites, "pépite", 1)

    if len(recos) < 5:
        ajouter_aleatoire(vivier_normale, "recommandation normale", 5 - len(recos))
    if len(recos) < 5:
        ajouter_aleatoire(autres.head(20), "recommandation normale", 5 - len(recos))

    return pd.DataFrame(recos)


def afficher_cartes_recommandations(df_recos: pd.DataFrame):
    cartes = ['<div class="reco-grid">']
    for _, r in df_recos.iterrows():
        titre = str(r.get("titre", "Titre inconnu"))
        auteur = str(r.get("auteur_principal", "Inconnu"))
        cat = str(r.get("categorie_reco", "")).strip().lower()
        badge = f'<span class="livre-badge">{html.escape(cat)}</span>' if cat in {"même auteur", "pépite"} else ""
        couverture = obtenir_url_couverture_locale(r)
        img_html = f'<img class="livre-couverture-avant" src="{html.escape(couverture)}" alt="{html.escape(titre)}" />' if couverture else ""
        resume = html.escape(obtenir_resume_local(r))

        cartes.append(
            '<div class="livre-silhouette-card">'
            f'<div class="livre-haut-carte">{badge}</div>'
            '<div class="livre-corps-avant-survol">'
            f'{img_html}<div class="livre-titre-centre">{html.escape(titre)}</div>'
            '</div>'
            '<div class="livre-infos-gen">'
            f'<div>{html.escape(auteur)}</div>'
            f'<div>⭐ {float(r.get("note_moyenne", 0.0)):.2f} • {int(float(r.get("nb_notes", 0)))} notes • {int(float(r.get("nb_lecteurs", 0)))} lecteurs</div>'
            '</div>'
            '<div class="livre-hover-resume-box">'
            f'<div class="hover-resume-titre">{html.escape(titre)}</div>'
            f'<div class="hover-resume-texte">{resume}</div>'
            '</div></div>')
    cartes.append("</div>")
    st.markdown("".join(cartes), unsafe_allow_html=True)


df_model = None
pipeline = None
if FICHIER_CSV.exists():
    df_model = charger_et_preparer_donnees(str(FICHIER_CSV))
    pipeline = entrainer_modele(df_model, charger_stopwords())

onglet_url = st.query_params.get("onglet", "Accueil")
onglet_initial = onglet_url if onglet_url in ONGLETS_VALIDES else "Accueil"
st.session_state.setdefault("onglet_actif", onglet_initial)
st.query_params["onglet"] = st.session_state["onglet_actif"]
st.session_state.setdefault("saisie_titre", "")
st.session_state.setdefault("dernier_livre_envie", None)

if "pepites_accueil" not in st.session_state or "livre_du_jour_accueil" not in st.session_state:
    pepites_tirees, livre_jour_tire = tirer_mise_en_avant_accueil(df_model)
    st.session_state["pepites_accueil"] = pepites_tirees
    st.session_state["livre_du_jour_accueil"] = livre_jour_tire


def changer_onglet(nom: str):
    if nom in ONGLETS_VALIDES:
        st.session_state["onglet_actif"] = nom
        st.query_params["onglet"] = nom


def aller_recommandations(terme: str = ""):
    st.session_state["saisie_titre"] = terme.strip()
    changer_onglet("Recommandations")


def aller_categorie(cat: str):
    if df_model is not None and not df_model.empty:
        choisi = choisir_livre_categorie(df_model, cat, st.session_state["dernier_livre_envie"])
        st.session_state["dernier_livre_envie"] = choisi
        st.session_state["saisie_titre"] = choisi
    aller_recommandations(st.session_state["saisie_titre"])


visuel_bds = _visuel_bds()
logo_bds = _recadrer_bds((0.03, 0.02, 0.97, 0.25))

with st.sidebar:
    st.markdown(
        '<div class="sidebar-top-title">Bibliothécaire numérique</div>',
        unsafe_allow_html=True,)

    for label, nom in [("📖  Accueil", "Accueil"), ("🔍  Recommandations", "Recommandations"), ("📄  Statistiques", "Statistiques")]:
        if st.button(label, type="primary" if st.session_state["onglet_actif"] == nom else "secondary", use_container_width=True):
            changer_onglet(nom)
            st.rerun()

    st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)

    if logo_bds:
        logo_html = f'<img class="bds-logo-img" src="{logo_bds}" alt="BDS Consulting" />'
    elif visuel_bds:
        logo_html = f'<img class="bds-logo-img" src="{visuel_bds}" style="max-height:85px;object-fit:cover;object-position:top;" alt="BDS Consulting" />'
    else:
        logo_html = (
            '<svg width="68" height="40" viewBox="0 0 120 70" style="display:block;margin:0 auto 4px auto;">'
            '<path d="M12 52 Q36 34 60 50 Q84 34 108 52 L104 58 Q82 42 60 56 Q38 42 16 58 Z" fill="none" stroke="#E8C76E" stroke-width="3.5"/>'
            '<rect x="38" y="28" width="8" height="18" rx="1.5" fill="#C99632"/>'
            '<rect x="50" y="20" width="8" height="26" rx="1.5" fill="#D9AF52"/>'
            '<rect x="62" y="12" width="8" height="34" rx="1.5" fill="#E8C76E"/>'
            '<rect x="76" y="8" width="7" height="7" fill="#E8C76E"/>'
            '<rect x="85" y="15" width="6" height="6" fill="#C99632"/></svg>')

    st.markdown(
        f'<div class="bds-footer-box">{logo_html}<div class="bds-brand-title">BDS CONSULTING</div>'
        '<div class="bds-brand-sub">Data • Business • Strategy</div></div>',
        unsafe_allow_html=True,)

onglet = st.session_state["onglet_actif"]

if onglet == "Accueil":
    banniere = _b64(IMAGES / "creuse.jpg")
    if banniere:
        st.markdown(
            f'<img src="data:image/jpeg;base64,{banniere}" style="width:100%;height:113px;object-fit:cover;border-radius:20px;border:1px solid #E5DDD3;">',
            unsafe_allow_html=True,)

    logo_acc = _b64(IMAGES / "logo.png")
    prefix_acc = f'<img src="data:image/png;base64,{logo_acc}" style="width:64px;vertical-align:middle;margin-right:10px;">' if logo_acc else "📖 "
    st.markdown(f'<h1 style="text-align:center;margin-top:14px;">{prefix_acc}Bienvenue, chers lecteurs !</h1>', unsafe_allow_html=True)

    components.html(
        """
        <style>
            .carrousel { width: 100%; overflow: hidden; padding: 10px 0; }
            .livres { display: flex; gap: 25px; width: max-content; animation: defilement 30s linear infinite; }
            .livres img { height: 160px; width: 105px; object-fit: cover; border-radius: 6px; border: 1px solid #E5DDD3; }
            @keyframes defilement { from { transform: translateX(0); } to { transform: translateX(-50%); } }
            .livres:hover { animation-play-state: paused; }
        </style>
        <div class="carrousel"><div class="livres" id="livres"></div></div>
        <script>
            const livres = ["9782070612758","9782253004226","9782070360024","9782070408504","9782070643028","9782070360247","9782253006329","9782070368228"];
            const g = document.getElementById("livres");
            [...livres, ...livres].forEach(i => { const img = document.createElement("img"); img.src = `https://covers.openlibrary.org/b/isbn/${i}-M.jpg`; g.appendChild(img); });
        </script>
        """,
        height=190,)

    st.markdown('<p class="citation-accueil">« Un livre par jour éloigne l\'ennui pour toujours. »</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<h2 style="text-align:center;">Trouvez votre prochaine lecture</h2>', unsafe_allow_html=True)

    _, col_r, _ = st.columns([1, 4, 1])
    with col_r:
        rech = st.text_input("Rechercher un livre", placeholder="🔍 Rechercher un livre, un auteur...", label_visibility="collapsed", key="recherche_accueil")

    _, col_b, _ = st.columns([2, 2, 2])
    with col_b:
        if st.button("Recommandations", use_container_width=True, key="btn_accueil_reco"):
            aller_recommandations(rech)
            st.rerun()

    st.divider()
    st.markdown('<h2 style="text-align:center;">Explorez selon vos envies</h2>', unsafe_allow_html=True)

    for r_idx, rangee in enumerate([
        ["🔎 Policier", "❤️ Romance", "🧙 Fantasy", "🌍 Aventure"],
        ["🏛️ Histoire", "🚀 Science-fiction", "🧸 Jeunesse", "📚 Classiques"],]):
        cols = st.columns(4)
        for c_idx, lib in enumerate(rangee):
            with cols[c_idx]:
                if st.button(lib, use_container_width=True, key=f"envie_{r_idx}_{c_idx}"):
                    aller_categorie(lib)
                    st.rerun()

    st.divider()
    st.markdown('<h2 style="text-align:center;">💎 Les pépites à découvrir</h2>', unsafe_allow_html=True)

    pepites_liste = st.session_state.get("pepites_accueil") or []
    if pepites_liste:
        cols_p = st.columns(len(pepites_liste))
        for idx_p, livre_p in enumerate(pepites_liste):
            serie_p = pd.Series(livre_p)
            titre_p = str(serie_p.get("titre", "Titre inconnu"))
            auteur_p = str(serie_p.get("auteur_principal", "Inconnu"))
            url_p = obtenir_url_couverture_locale(serie_p)
            with cols_p[idx_p]:
                if url_p:
                    st.image(url_p, width=150)
                else:
                    st.markdown(
                        f'<div class="couverture-accueil-box">{html.escape(titre_p)}</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(f"**{titre_p}**")
                st.caption(auteur_p)

    st.divider()
    st.markdown('<h2 style="text-align:center;">📖 Le livre du jour</h2>', unsafe_allow_html=True)

    livre_j = st.session_state.get("livre_du_jour_accueil")
    if livre_j:
        serie_j = pd.Series(livre_j)
        titre_j = str(serie_j.get("titre", "Titre inconnu"))
        auteur_j = str(serie_j.get("auteur_principal", "Inconnu"))
        url_j = obtenir_url_couverture_locale(serie_j)
        resume_j = obtenir_resume_local(serie_j)
        extrait_j = resume_j if len(resume_j) <= 360 else resume_j[:357].rsplit(" ", 1)[0] + "..."

        col_j1, col_j2 = st.columns([1, 3])
        with col_j1:
            if url_j:
                st.image(url_j, width=160)
            else:
                st.markdown(
                    f'<div class="couverture-accueil-box">{html.escape(titre_j)}</div>',
                    unsafe_allow_html=True,)
        with col_j2:
            st.subheader(titre_j)
            st.markdown(f'<p class="auteur-accueil">{html.escape(auteur_j)}</p>', unsafe_allow_html=True)
            st.write(extrait_j)
            if st.button("Découvrir ce livre", key="btn_livre_du_jour"):
                aller_recommandations(titre_j)
                st.rerun()

    _, col_tirage, _ = st.columns([2, 2, 2])
    with col_tirage:
        if st.button("🎲 Nouveau tirage (pépites & livre du jour)", use_container_width=True, key="btn_nouveau_tirage"):
            pepites_tirees, livre_jour_tire = tirer_mise_en_avant_accueil(df_model)
            st.session_state["pepites_accueil"] = pepites_tirees
            st.session_state["livre_du_jour_accueil"] = livre_jour_tire
            st.rerun()

    st.divider()
     # ==================================================
    # BOUTONS EN BAS DE LA PAGE D'ACCUEIL
    # ==================================================

    _, c1, c2, c3, _ = st.columns([2, 1, 1, 1, 2])

    with c1:
        if st.button("Statistiques", use_container_width=True, key="btn_bas_stats"):
            changer_onglet("Statistiques")
            st.rerun()

    with c2:
        afficher_apropos = st.button(
            "À propos",
            use_container_width=True,
            key="btn_bas_apropos"
        )

    with c3:
        afficher_contact = st.button(
            "Contact",
            use_container_width=True,
            key="btn_bas_contact"
        )

    # Message À propos ou Contact

    if afficher_apropos or afficher_contact:

        if afficher_apropos:
            message = (
                "BDFL Analytics — Bibliothèque digitale "
                "et moteur de recommandation littéraire."
            )
        else:
            message = "bdfl.analytics@loutre.it"

        st.markdown(f"""
            <div style="
                background-color:#F5E6C8;
                color:#43230F;
                padding:18px;
                border-radius:8px;
                border:1px solid #D4AF37;
                font-size:16px;
                text-align:center;
                width:60%;
                margin:15px auto;
            ">
                {message}
            </div>
        """, unsafe_allow_html=True)

    # Pied de page

    st.markdown(
        '<p class="pied-accueil">© BDFL Analytics — Bibliothèque digitale</p>',
        unsafe_allow_html=True
    )

#page stats ----------------------------------------------------------------------------------------

# ==================================================
# PAGE STATISTIQUES
# ==================================================

# ==================================================
# PAGE STATISTIQUES
# ==================================================

elif onglet == "Statistiques":

    from PIL import Image
    from io import BytesIO
    import base64

    # 1. Titre et sous-titre

    st.markdown("""
        <h1 style="text-align:center; margin-top:20px;">
            📊 Statistiques
        </h1>

        <p style="text-align:center; font-size:18px;">
            Tableau de bord des avis lecteurs — genre Policier
        </p>
    """, unsafe_allow_html=True)

    # 2. Chemin de l'image

    image_stats = IMAGES / "statistiques.png"

    if image_stats.is_file():

        # 3. Agrandir l'image

        with Image.open(image_stats) as img:
            tableau = img.convert("RGB")

        largeur = 2000
        hauteur = int(tableau.height * largeur / tableau.width)

        tableau = tableau.resize(
            (largeur, hauteur),
            Image.Resampling.LANCZOS
        )

        # 4. Convertir l'image

        buffer = BytesIO()
        tableau.save(buffer, format="PNG")

        image_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode()

        # 5. Affichage sur toute la largeur

        st.markdown(
            f"""
            <div style="
                width:100%;
                margin:0;
                padding:0;
                text-align:center;
            ">
                <img
                    src="data:image/png;base64,{image_base64}"
                    style="
                        width:100% !important;
                        max-width:none !important;
                        height:auto !important;
                        display:block;
                        margin:auto;
                    "
                >
            </div>
            """,
            unsafe_allow_html=True
        )

        # 6. Génération du PDF

        rapport = BytesIO()

        tableau.save(
            rapport,
            format="PDF",
            resolution=150.0
        )

        # 7. Bouton de téléchargement

        _, col_pdf, _ = st.columns([1, 2, 1])

        with col_pdf:

            st.download_button(
                label="📥 Télécharger le rapport (PDF)",
                data=rapport.getvalue(),
                file_name="rapport_statistiques.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        # 8. Source des données

        st.markdown("""
            <p style="
                text-align:center;
                color:#795241;
                font-size:12px;
            ">
                Source : tableau de bord Power BI —
                avis des lecteurs Open Library · BDS Consulting.
            </p>
        """, unsafe_allow_html=True)

    else:
        st.warning("Image des statistiques introuvable.")
    
# page recommandations -------------------------------------------------------------------------------
elif onglet == "Recommandations":
    st.title("Découvrir mes recommandations")
    st.write("Saisissez le titre d'un livre pour afficher vos 5 recommandations")

    if not FICHIER_CSV.exists() or df_model is None or pipeline is None:
        st.error(f"Fichier introuvable : `{FICHIER_CSV}`.")
        st.stop()

    col_rech, col_ret = st.columns([11, 1], vertical_alignment="bottom")
    with col_rech:
        saisie = st.text_input("Rechercher un livre par titre", key="saisie_titre", placeholder="Ex. : Murder on the Orient Express")
    with col_ret:
        st.button(
            "↩",
            on_click=lambda: st.session_state.update({"saisie_titre": ""}),
            disabled=not bool(st.session_state["saisie_titre"].strip()),
            help="Effacer la recherche",
            use_container_width=True,)

    if not saisie.strip():
        st.markdown("""
    <div style="
        background-color:#F5E6C8;
        color:#43230F;
        padding:18px;
        border-radius:8px;
        border:1px solid #D4AF37;
        font-size:16px;
    ">
        Commencez à taper un titre ci-dessus pour rechercher
        un livre dans le catalogue.
    </div>
""", unsafe_allow_html=True)
        st.stop()

    correspondances = rechercher_livres_dynamique(df_model, saisie)
    if correspondances.empty:
        st.warning(f"Aucun résultat trouvé pour « {saisie} ».")
        st.stop()

    idx_sel = st.selectbox(
        "Sélectionner le livre",
        options=correspondances.index.tolist(),
        format_func=lambda i: f"{correspondances.loc[i, 'titre']} — {correspondances.loc[i, 'auteur_principal']}",)

    livre = df_model.loc[idx_sel]
    st.divider()
    st.subheader(f"📖 {livre['titre']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Auteur principal", livre["auteur_principal"])
    m2.metric("Note moyenne", f"{livre['note_moyenne']:.2f} / 5")
    m3.metric("Nombre de notes", int(livre["nb_notes"]))
    m4.metric("Nombre de lecteurs", int(livre["nb_lecteurs"]))

    res_depart = obtenir_resume_local(livre)
    if res_depart != "Aucun résumé disponible pour ce livre.":
        with st.expander("Voir le résumé du livre", expanded=True):
            st.write(res_depart)

    st.divider()
    st.subheader("Vos 5 recommandations")

    df_recos = generer_recommandations(df_model, pipeline, idx_sel)
    if df_recos.empty:
        st.info("Aucune recommandation disponible pour ce livre.")
    else:
        afficher_cartes_recommandations(df_recos)