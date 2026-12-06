#!/usr/bin/env python3
"""Layer 3: the PTB-XL case viewer, step by step (Streamlit).

Purpose : a home page listing the eight cases, and a case page that moves through five steps, one
          at a time, each replacing the one before it:
            1 ECG       the tracing, with the patient's sex and age band, and a quiz: which of the
                        five superclasses did the cardiologist diagnose?
            2 Your call the answer, with each of the five marked correct, missed or wrong.
            3 Models    what XGBoost and the CNN called, each class coloured against the
                        cardiologist, with an optional score on every call.
            4 Why       the three 12SL features behind XGBoost's prediction for one class, and the
                        three leads carrying most of the CNN's attribution for the same class.
            5 LVH       whether the four guideline criteria, 12SL and the two LVH models agree with
                        the cardiologist on LVH.
Method  : nothing is computed here. Every label, call, score and threshold is read from
          app/cases.csv, and every feature and lead share from app/case_shap.csv, both built once by
          app/build_cases.py from files the pipeline already wrote. No model is loaded, no score is
          recalculated and no call is re-derived. The waveform and the record metadata are read from
          the PTB-XL 1.0.3 copy on this machine (config.APP_DATA_SOURCE = "local"). The record's sex
          and age band are recomputed from the raw ptbxl_database.csv and compared with
          app/cases.csv, so a mismatched record is caught instead of being drawn under the wrong case.
Inputs  : config.APP_CASES_CSV (app/cases.csv), config.APP2_CASE_SHAP_CSV (app/case_shap.csv);
          config.DATABASE_CSV and the 500 Hz records under config.PTBXL_DIR. Settings from
          scripts/config.py (sections 1, 3, 4, 6, 20, 21, 26).
Outputs : none. The app writes no file and changes nothing on disk.
Usage   : .venv\\Scripts\\python.exe -m streamlit run app/app.py
          Run it from the repository root, so Streamlit reads .streamlit/config.toml. That file
          turns off Streamlit's own anonymous usage telemetry, which is on by default and is the
          only thing in the process that would otherwise reach the network, and binds the server to
          127.0.0.1. Started from anywhere else, those settings are not picked up: add
          --browser.gatherUsageStats false --server.address 127.0.0.1 instead.
Rules   : - Local only. No network access: the app stops unless config.APP_DATA_SOURCE is "local",
            and the "physionet" option in config is not implemented. Nothing is loaded from a CDN or
            a font service: the styling is inline, the fonts are whichever of config.APP_FONT_STACK
            the machine already has, and there is no JavaScript.
          - Read only. Nothing under results/ or data/ is written.
          - No ECG data is stored in this repository: the waveform is read from data/raw at display
            time, and app/cases.csv and app/case_shap.csv are gitignored. No record id is ever shown
            on any step, and none is ever put in the URL.
          - Every setting, path, class list, age band, lead order, colour, size and string comes from
            config.py sections 20 and 26. This app defines none of its own.
          - Research demonstration only. config.APP2_DISCLAIMER is a footer pinned to the bottom of
            the window on the home page and on every step, and the footnote (config.APP2_FOOTNOTE) is on the last one.
"""
import html
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no interactive backend: figures are rendered for the browser only
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import streamlit as st
import wfdb

# scripts/ holds config.py; app/ is a sibling folder, so add scripts/ to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import config as cfg  # all settings; this app defines none of its own

CLASSES = list(cfg.OUTCOMES)
CLASS_MODELS = [name for name, _ in cfg.APP_CLASS_MODELS]
LVH_MODELS = [name for name, _ in cfg.APP_LVH_MODELS]
LVH_ROWS = [row for _, rows in cfg.APP_LVH_GROUPS for row in rows]

st.set_page_config(page_title=cfg.APP_TITLE, layout="wide")


def esc(value):
    """HTML-escape one value. Every string that reaches the page goes through this."""
    return html.escape(str(value))


# ---------------------------------------------------------------- 1. data source guard
# "physionet" (live loading via wfdb pn_dir) is a future option only, if the app is ever deployed.
# Only the local path is implemented, so anything else stops here rather than reaching for a network.
if cfg.APP_DATA_SOURCE != "local":
    st.error(f"config.APP_DATA_SOURCE is '{cfg.APP_DATA_SOURCE}'. This app only implements 'local', "
             "which reads the PTB-XL copy already on this machine. It makes no network requests.")
    st.stop()


# ---------------------------------------------------------------- 2. loading, with the checks each needs
@st.cache_data(show_spinner=False)
def load_cases():
    """The eight chosen ECGs. Built once by app/build_cases.py; this app never rebuilds them."""
    if not cfg.APP_CASES_CSV.exists():
        return None
    return pd.read_csv(cfg.APP_CASES_CSV)


@st.cache_data(show_spinner=False)
def load_why():
    """The features and lead shares the Why step shows, one row per case, source and rank."""
    if not cfg.APP2_CASE_SHAP_CSV.exists():
        return None
    return pd.read_csv(cfg.APP2_CASE_SHAP_CSV)


@st.cache_data(show_spinner=False)
def load_database():
    """Sex and age for every PTB-XL record, from the raw database table.

    Read from the raw ptbxl_database.csv rather than from the cleaned cohort, so the sex and age band
    check below compares app/cases.csv against the original PTB-XL metadata and not against another
    file derived from the same place.
    """
    if not cfg.DATABASE_CSV.exists():
        return None
    db = pd.read_csv(cfg.DATABASE_CSV,
                     usecols=[cfg.ID_COLUMN, cfg.SEX_COLUMN, cfg.AGE_COLUMN,
                              cfg.APP_DISPLAY_FILENAME_COLUMN])
    return db.set_index(cfg.ID_COLUMN)


def age_band_of(age):
    """Age band for one raw PTB-XL age, exactly as the cohort was built.

    Mirrors scripts/01_prepare_data.py: ages over 89 are stored as config.AGE_300_CODE and recoded to
    config.AGE_300_RECODE (l.334 to l.338), the age is rounded to an integer (l.405), and the bands
    come from config.AGE_BANDS with the upper bound included (l.406, pd.cut right=True).
    """
    band_labels = [label for label, _ in cfg.AGE_BANDS]
    band_edges = [-np.inf] + [upper for _, upper in cfg.AGE_BANDS if upper is not None] + [np.inf]
    if age == cfg.AGE_300_CODE:
        age = cfg.AGE_300_RECODE
    age = int(round(float(age)))
    return str(pd.cut(pd.Series([age]), bins=band_edges, labels=band_labels, right=True).iloc[0])


@st.cache_data(show_spinner=False)
def load_signal(record_path):
    """Read one 12-lead record from the local PTB-XL folder.

    Returns (signal, lead names, sampling rate). wfdb takes the record path without its extension;
    config.APP_DISPLAY_FILENAME_COLUMN already stores it that way (for example records500/00000/00009_hr).
    """
    signal, fields = wfdb.rdsamp(str(cfg.PTBXL_DIR / record_path))
    return signal, list(fields["sig_name"]), float(fields["fs"])


cases = load_cases()
if cases is None:
    st.error(f"{cfg.APP_CASES_CSV.name} is missing. Build it first:\n\n"
             "    .venv\\Scripts\\python.exe app/build_cases.py")
    st.stop()
if len(cases) != cfg.APP_N_CASES:
    st.error(f"{cfg.APP_CASES_CSV.name} has {len(cases)} cases, expected {cfg.APP_N_CASES} "
             "(config.APP_N_CASES). Rebuild it with app/build_cases.py --rebuild.")
    st.stop()

why_table = load_why()
if why_table is None:
    st.error(f"{cfg.APP2_CASE_SHAP_CSV.name} is missing. The Why step reads it. Build it with:\n\n"
             "    .venv\\Scripts\\python.exe app/build_cases.py --rebuild")
    st.stop()
if list(why_table.columns) != list(cfg.APP2_CASE_SHAP_COLUMNS):
    st.error(f"{cfg.APP2_CASE_SHAP_CSV.name} does not hold config.APP2_CASE_SHAP_COLUMNS. "
             "Rebuild it with app/build_cases.py --rebuild.")
    st.stop()

database = load_database()
if database is None:
    st.error(f"The PTB-XL database table was not found at:\n\n    {cfg.DATABASE_CSV}\n\n"
             "This app reads the copy of PTB-XL 1.0.3 already on this machine and downloads nothing.")
    st.stop()


# ---------------------------------------------------------------- 3. the look, written once
# White cards on a tinted page, one card per step, in a fixed width centred column. Streamlit's own
# chrome is hidden: the header bar, the main menu and the image toolbar, whose fullscreen button
# would otherwise sit over the top right corner of the tracing.
MARKDOWN = 'div[data-testid="stMarkdownContainer"]'


def type_css(name):
    """The font size and weight of one piece of text, from config.APP2_TYPE (section 26)."""
    size, weight = cfg.APP2_TYPE[name]
    return f"font-size: {size}px; font-weight: {weight};"


CARD_TOP, CARD_SIDE = cfg.APP2_CARD_PADDING_PX
PAGE_TOP, PAGE_SIDE = cfg.APP2_PAGE_PADDING_PX

STYLE = f"""
<style>
/* ---- the page itself
   Streamlit picks its light or dark theme from the browser, so on a machine set to dark mode the
   page behind these cards came out near black. The design has one palette, checked for contrast
   against light backgrounds only (config.APP2_TEXT_COLOUR_CHECKS), so the light scheme is set here
   rather than left to whoever opens it. */
html, body, .stApp, div[data-testid="stAppViewContainer"] {{
    background: {cfg.APP2_PAGE_BG};
    color: {cfg.APP2_TEXT};
    color-scheme: light;
    font-family: {cfg.APP_FONT_STACK};
}}
header[data-testid="stHeader"] {{ display: none; }}
div[data-testid="stMainBlockContainer"] {{
    max-width: {cfg.APP2_MAX_WIDTH_PX}px;
    margin-left: auto; margin-right: auto;
    /* The bottom padding keeps the last button clear of the fixed disclaimer footer. */
    padding: {PAGE_TOP}px {PAGE_SIDE}px {PAGE_TOP + cfg.APP2_FOOTER_CLEARANCE_PX}px {PAGE_SIDE}px;
}}
/* Streamlit hangs every markdown block 1rem past its own box, which makes blocks overlap.
   Zeroed here once, so every gap on the page is the one the layout asks for. */
{MARKDOWN} {{ margin-bottom: 0; }}
/* Font only. A colour here would be more specific than the classes below and would flatten
   every green, red and accent on the page to one colour. */
{MARKDOWN}, {MARKDOWN} div, {MARKDOWN} span, {MARKDOWN} a {{
    font-family: {cfg.APP_FONT_STACK};
}}
/* The image toolbar carries Streamlit's fullscreen button, which lands on top of the tracing. */
div[data-testid="stElementToolbar"],
div[data-testid="stElementToolbar"] button {{ display: none !important; }}

/* ---- the card each step and the home page sit in */
div[class*="st-key-cv2-card"] {{
    background: {cfg.APP2_CARD_BG};
    border-radius: {cfg.APP2_CARD_RADIUS_PX}px;
    padding: {CARD_TOP}px {CARD_SIDE}px;
    box-shadow: {cfg.APP2_SHADOW};
}}
div[class*="st-key-cv2-card"] > div[data-testid="stVerticalBlock"] {{
    gap: {cfg.APP2_BLOCK_GAP_PX}px;
}}

/* ---- navigation: Home on the left, the counter and Back on the right */
div[class*="st-key-cv2-nav"] {{ margin-bottom: {cfg.APP2_NAV_GAP_PX}px; }}
div[class*="st-key-cv2-nav"] button {{
    {type_css('nav_button')}
    border: 2px solid {cfg.APP2_ACCENT};
    border-radius: {cfg.APP_BACK_RADIUS_PX}px;
    background: transparent;
    color: {cfg.APP2_ACCENT};
    padding: 6px 18px;
    width: 100%;
}}
div[class*="st-key-cv2-nav"] button:hover:not(:disabled) {{
    background: {cfg.APP2_ACCENT_BG};
    color: {cfg.APP2_ACCENT};
    border-color: {cfg.APP2_ACCENT};
}}
div[class*="st-key-cv2-nav"] button:disabled {{ opacity: 0.25; }}
.cv2-counter {{
    {type_css('case_counter')}
    color: {cfg.APP2_GREY};
    text-align: right;
    line-height: 32px;
}}

/* ---- the stepper, on every step */
.cv2-stepper {{
    display: flex; align-items: center; justify-content: center;
    margin: 0 0 {cfg.APP2_STEPPER_GAP_PX}px 0;
}}
.cv2-step {{
    display: flex; align-items: center; gap: 5px; padding: 5px 8px;
    {type_css('stepper')}
    color: {cfg.APP2_STEP_FUTURE};
}}
.cv2-step.done {{ color: {cfg.APP2_ACCENT_LIGHT}; }}
.cv2-step.active {{ color: {cfg.APP2_ACCENT}; }}
.cv2-num {{
    width: {cfg.APP2_STEPPER_CIRCLE_PX}px; height: {cfg.APP2_STEPPER_CIRCLE_PX}px;
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    {type_css('stepper_num')}
    background: {cfg.APP2_STEP_FUTURE_BG}; color: {cfg.APP2_STEP_FUTURE}; flex-shrink: 0;
}}
.cv2-step.done .cv2-num {{ background: {cfg.APP2_ACCENT_LIGHT}; color: #FFFFFF; }}
.cv2-step.active .cv2-num {{ background: {cfg.APP2_ACCENT}; color: #FFFFFF; }}
.cv2-line {{ width: {cfg.APP2_STEPPER_LINE_PX}px; height: 2px; background: {cfg.APP2_BORDER}; }}
.cv2-line.done {{ background: {cfg.APP2_ACCENT_LIGHT}; }}

/* ---- text */
.cv2-case-title {{ {type_css('case_title')} color: {cfg.APP2_ACCENT}; text-align: center; }}
.cv2-heading {{ {type_css('step_heading')} color: {cfg.APP2_ACCENT}; }}
.cv2-question {{ {type_css('question')} color: {cfg.APP2_ACCENT}; margin-bottom: 4px; }}
.cv2-hint {{ {type_css('hint')} color: {cfg.APP2_GREY}; }}
.cv2-summary {{ {type_css('summary')} color: {cfg.APP2_GREY}; }}
.cv2-match {{ {type_css('match')} color: {cfg.APP2_GREY}; }}
.cv2-note {{
    {type_css('note')} color: {cfg.APP2_GREY};
    background: {cfg.APP2_PANEL_BG}; border-radius: 6px; padding: 8px 12px;
}}
.cv2-row-note {{ margin: {cfg.APP2_ROW_NOTE_GAP_PX}px 0 0 0; }}
.cv2-caption {{ {type_css('caption')} color: {cfg.APP2_GREY}; margin-top: 4px; }}
.cv2-section-label {{
    {type_css('section_label')} color: {cfg.APP2_ACCENT_LIGHT};
    text-transform: uppercase; letter-spacing: 0.08em; margin: 16px 0 6px 0;
}}
/* The disclaimer is pinned to the bottom of the window on every page, so it is on screen without
   scrolling (config.APP2_FOOTER_*, section 26). */
.cv2-disclaimer {{
    {type_css('disclaimer')} color: {cfg.APP2_ACCENT_LIGHT};
    text-align: center;
    position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000;
    padding: {cfg.APP2_FOOTER_PADDING_PX}px {PAGE_SIDE}px;
    background: {cfg.APP2_FOOTER_BG};
    border-top: 1px solid {cfg.APP2_BORDER};
    box-shadow: {cfg.APP2_FOOTER_SHADOW};
}}
.cv2-footnote {{
    {type_css('footnote')} color: {cfg.APP2_GREY}; line-height: 1.55;
    background: {cfg.APP2_PANEL_BG}; border-radius: 8px; padding: 16px; margin-top: 20px;
}}

/* ---- step 1: the patient fields above the tracing */
.cv2-patient {{ display: flex; gap: 32px; justify-content: center; margin: 12px 0; }}
.cv2-patient-label {{
    {type_css('patient_label')} color: {cfg.APP2_ACCENT_LIGHT};
    text-transform: uppercase; letter-spacing: 0.1em; text-align: center;
}}
.cv2-patient-value {{
    {type_css('patient_value')} color: {cfg.APP2_TEXT};
    text-align: center; margin-top: 2px;
}}
div[class*="st-key-cv2-ecg"] img {{
    border: 1px solid {cfg.APP2_ECG_BORDER};
    border-radius: {cfg.APP2_ECG_RADIUS_PX}px;
}}

/* ---- the quiz buttons: Streamlit buttons, secondary when off and primary when picked */
div[class*="st-key-cv2-quiz"] button {{
    {type_css('quiz')}
    width: 100%; padding: 16px 8px; border-radius: {cfg.APP2_ROW_RADIUS_PX}px;
    border: 2px solid {cfg.APP2_BORDER}; background: {cfg.APP2_CARD_BG}; color: {cfg.APP2_TEXT};
}}
div[class*="st-key-cv2-quiz"] button p {{ color: inherit; }}
div[class*="st-key-cv2-nav"] button p {{ color: inherit; }}
div[class*="st-key-cv2-next"] button p {{ color: inherit; }}
div[class*="st-key-cv2-quiz"] button:hover {{
    border-color: {cfg.APP2_ACCENT}; background: {cfg.APP2_ACCENT_BG}; color: {cfg.APP2_ACCENT};
}}
div[class*="st-key-cv2-quiz"] button[data-testid="stBaseButton-primary"] {{
    border-color: {cfg.APP2_ACCENT}; background: {cfg.APP2_ACCENT_BG}; color: {cfg.APP2_ACCENT};
}}
/* step 2 draws the same five as plain blocks, since they are an answer and not a control */
.cv2-quiz-grid {{
    display: grid; grid-template-columns: repeat({len(CLASSES)}, 1fr);
    gap: {cfg.APP2_QUIZ_GAP_PX}px; margin: 14px 0;
}}
.cv2-quiz-result {{
    padding: 16px 8px; border-radius: {cfg.APP2_ROW_RADIUS_PX}px; border: 2px solid;
    text-align: center; {type_css('quiz')}
}}
.cv2-quiz-result.yes {{
    border-color: {cfg.APP2_GREEN}; background: {cfg.APP2_GREEN_BG}; color: {cfg.APP2_GREEN};
}}
.cv2-quiz-result.no {{
    border-color: {cfg.APP2_RED}; background: {cfg.APP2_RED_BG}; color: {cfg.APP2_RED};
}}

/* ---- the primary button at the foot of each step */
div[class*="st-key-cv2-next"] {{ margin-top: 16px; }}
/* Centred under the step, as the prototype has it. Streamlit wraps a button in two divs whose
   names have changed between versions, so the rule covers both and the button's own margins. */
div[class*="st-key-cv2-next"] div[data-testid="stElementContainer"],
div[class*="st-key-cv2-next"] div[data-testid="stButton"] {{
    display: flex; flex-direction: row; justify-content: center; align-items: center;
    width: 100%;
}}
/* The row direction and the centred cross axis are both needed: Streamlit's own wrapper is a
   column flex, so without them the button stretches to the width of the card instead of centring. */
div[class*="st-key-cv2-next"] button {{ width: auto; margin-left: auto; margin-right: auto; }}
div[class*="st-key-cv2-next"] button {{
    {type_css('button_primary')}
    border: none; border-radius: {cfg.APP2_ROW_RADIUS_PX}px;
    background: {cfg.APP2_ACCENT}; color: #FFFFFF; padding: 14px 32px;
}}
div[class*="st-key-cv2-next"] button:hover {{ background: {cfg.APP2_ACCENT_DARK}; color: #FFFFFF; }}

/* ---- step 3: one row per source, five pills each */
.cv2-row {{
    display: flex; align-items: center; gap: 6px;
    padding: 10px 16px; background: {cfg.APP2_NEUTRAL_BG};
    border-radius: {cfg.APP2_ROW_RADIUS_PX}px; margin: {cfg.APP2_BLOCK_GAP_PX}px 0 0 0;
}}
.cv2-who {{
    {type_css('row_label')} color: {cfg.APP2_ACCENT};
    min-width: {cfg.APP2_ROW_LABEL_WIDTH_PX}px;
}}
.cv2-pills {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.cv2-pill {{
    {type_css('pill')} padding: 4px 10px; border-radius: {cfg.APP2_PILL_RADIUS_PX}px;
    background: {cfg.APP2_NEUTRAL_PILL_BG}; color: {cfg.APP2_NEUTRAL_PILL_FG};
}}
.cv2-pill.yes {{ background: {cfg.APP2_GREEN_BG}; color: {cfg.APP2_GREEN}; }}
.cv2-pill.no {{ background: {cfg.APP2_RED_BG}; color: {cfg.APP2_RED}; }}
.cv2-score {{ {type_css('pill_score')} opacity: 0.7; }}
div[class*="st-key-cv2-toggle"] label p {{ {type_css('toggle')} color: {cfg.APP2_GREY}; }}

/* ---- step 4: one bar per feature or lead */
.cv2-why-title {{ {type_css('shap_title')} color: {cfg.APP2_ACCENT}; margin: 20px 0 10px 0; }}
.cv2-bar-row {{ display: flex; align-items: center; gap: 10px; margin: 8px 0; }}
.cv2-bar-label {{
    width: {cfg.APP2_SHAP_LABEL_WIDTH_PX}px; text-align: right; line-height: 1.2;
    {type_css('shap_label')} color: {cfg.APP2_GREY};
}}
.cv2-bar-desc {{ {type_css('shap_desc')} color: {cfg.APP2_GREY}; display: block; }}
.cv2-track {{
    flex: 1; height: {cfg.APP2_TRACK_HEIGHT_PX}px;
    background: {cfg.APP2_TRACK_BG}; border-radius: {cfg.APP2_TRACK_RADIUS_PX}px;
}}
.cv2-fill {{ height: 100%; border-radius: {cfg.APP2_TRACK_RADIUS_PX}px; }}
.cv2-fill.pos {{ background: {cfg.APP2_ACCENT}; }}
.cv2-fill.neg {{ background: {cfg.APP2_BAR_NEG}; }}
.cv2-bar-value {{
    {type_css('shap_value')} color: {cfg.APP2_GREY};
    width: {cfg.APP2_SHAP_VALUE_WIDTH_PX}px; text-align: right;
}}

/* ---- step 5: one row per method */
.cv2-lvh-reference {{ {type_css('lvh_reference')} color: {cfg.APP2_ACCENT}; margin: 8px 0; }}
.cv2-lvh-row {{
    display: flex; align-items: center;
    padding: 10px 16px; background: {cfg.APP2_NEUTRAL_BG};
    border-radius: {cfg.APP2_ROW_RADIUS_PX}px; margin: {cfg.APP2_BLOCK_GAP_PX}px 0 0 0;
}}
.cv2-lvh-name {{ {type_css('row_label')} color: {cfg.APP2_ACCENT}; flex: 1; }}
.cv2-lvh-name.agrees {{ color: {cfg.APP2_GREEN}; }}
.cv2-tag {{
    {type_css('tag')} padding: 2px 8px; border-radius: 4px;
    background: {cfg.APP2_TAG_BG}; color: {cfg.APP2_TAG_FG}; margin-left: 8px;
}}

/* ---- the home page */
.cv2-home-kicker {{
    {type_css('home_kicker')} color: {cfg.APP2_ACCENT_LIGHT};
    text-transform: uppercase; letter-spacing: 0.12em; text-align: center;
}}
.cv2-home-title {{
    {type_css('home_title')} color: {cfg.APP2_ACCENT}; text-align: center; margin: 8px 0;
}}
.cv2-home-subtitle {{
    {type_css('home_subtitle')} color: {cfg.APP2_GREY}; text-align: center; margin-bottom: 32px;
}}
.cv2-grid {{
    display: grid; grid-template-columns: repeat({cfg.APP_HOME_COLUMNS}, 1fr);
    gap: {cfg.APP_HOME_GAP_PX}px;
}}
.cv2-case-card {{
    display: block; text-decoration: none;
    background: {cfg.APP2_CARD_BG}; border-radius: {cfg.APP_CARD_RADIUS_PX}px;
    padding: 18px 16px; border-left: {cfg.APP2_HOME_CARD_BORDER_PX}px solid {cfg.APP2_ACCENT_LIGHT};
    box-shadow: {cfg.APP2_SHADOW};
}}
{MARKDOWN} a.cv2-case-card, {MARKDOWN} a.cv2-case-card div {{ text-decoration: none; }}
.cv2-case-card:hover {{
    background: {cfg.APP2_ACCENT_BG}; border-left-color: {cfg.APP2_ACCENT};
    box-shadow: {cfg.APP2_CARD_SHADOW_HOVER};
}}
.cv2-case-card:focus-visible {{ outline: 2px solid {cfg.APP_FOCUS_RING_COLOUR}; outline-offset: 2px; }}
.cv2-card-number {{ {type_css('card_number')} color: {cfg.APP2_ACCENT_LIGHT}; }}
.cv2-card-name {{ {type_css('card_name')} color: {cfg.APP2_ACCENT}; margin: 4px 0; }}
.cv2-card-info {{ {type_css('card_info')} color: {cfg.APP2_GREY}; }}
.cv2-home-summary {{
    {type_css('home_summary')} color: {cfg.APP2_GREY}; line-height: 1.55;
    margin: 0 0 24px 0;
}}
/* The home page sits a third of the way down the window rather than at the top
   (config.APP_HOME_SPACE_ABOVE and APP_HOME_SPACE_BELOW). */
div[data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"]:has(.cv2-home-title) {{
    min-height: calc(100vh - {2 * PAGE_TOP + cfg.APP2_FOOTER_CLEARANCE_PX}px);
    display: flex; flex-direction: column; gap: 0;
}}
div[data-testid="stMainBlockContainer"] >
    div[data-testid="stVerticalBlock"]:has(.cv2-home-title)::before {{
    content: ""; flex: {cfg.APP_HOME_SPACE_ABOVE} 1 0;
}}
div[data-testid="stMainBlockContainer"] >
    div[data-testid="stVerticalBlock"]:has(.cv2-home-title)::after {{
    content: ""; flex: {cfg.APP_HOME_SPACE_BELOW} 1 0;
}}
/* The home card is narrower than a step. The wrapper carries the width, the card inside it carries
   the white, so that the "st-key-cv2-card" rule above does not paint two nested cards. */
div[class*="st-key-cv2-home-wrap"] {{
    max-width: {cfg.APP2_HOME_MAX_WIDTH_PX}px; margin: 0 auto; width: 100%;
}}

/* ---- narrow windows: the five quiz columns and the four home cards wrap */
@media (max-width: {cfg.APP_BREAKPOINT_SINGLE_PX}px) {{
    .cv2-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .cv2-quiz-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .cv2-bar-label {{ width: 96px; }}
    .cv2-who {{ min-width: 70px; }}
}}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)
# The disclaimer, drawn once before the home page and the steps branch apart, so every page has it.
# The .cv2-disclaimer rule above pins it to the bottom of the window.
st.markdown(f'<div class="cv2-disclaimer">{esc(cfg.APP2_DISCLAIMER)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 4. which case and which step
# The case is read from the URL, so a case can be linked to and the browser's own back button works.
# config.APP_STATE_KEY is the fallback, read only when there is no query parameter: streamlit.testing
# AppTest (1.67) cannot set query parameters, so that is how the headless test opens a case.
def opened_case():
    """The case number in the URL, or None for the home page. Anything unrecognised is None."""
    raw = st.query_params.get(cfg.APP_QUERY_KEY)
    if raw is None:
        raw = st.session_state.get(cfg.APP_STATE_KEY)
    if raw is None:
        return None
    try:
        number = int(str(raw))
    except ValueError:
        return None
    return number if number in set(cases["case_number"].astype(int)) else None


def case_href(number):
    """The link that opens one case. It carries the case number only, never a record id."""
    return f"?{cfg.APP_QUERY_KEY}={int(number)}"


open_number = opened_case()

# The step lives in the session, one entry per case, so going home and opening another case starts
# that one at step 1 rather than part way through the last one.
STEP_KEY = f"{cfg.APP2_STEP_STATE_KEY}_{open_number}"
PICKS_KEY = f"{cfg.APP2_PICKS_STATE_KEY}_{open_number}"
if open_number is not None:
    st.session_state.setdefault(STEP_KEY, cfg.APP2_FIRST_STEP)
    st.session_state.setdefault(PICKS_KEY, set())
st.session_state.setdefault(cfg.APP2_SCORES_STATE_KEY, False)


def go_home():
    """Back to the home page: clear the case from the URL and forget this case's progress."""
    st.session_state.pop(STEP_KEY, None)
    st.session_state.pop(PICKS_KEY, None)
    st.session_state.pop(cfg.APP_STATE_KEY, None)
    st.session_state[cfg.APP2_SCORES_STATE_KEY] = False
    st.query_params.clear()


def go_step(step):
    """Move to one step. Called from a button, so Streamlit reruns the page by itself."""
    st.session_state[STEP_KEY] = step


# ---------------------------------------------------------------- 5. the home page
if open_number is None:
    with st.container(key="cv2-home-wrap"):
        with st.container(key="cv2-card-home"):
            cards = []
            for _, row in cases.iterrows():
                number = int(row["case_number"])
                profile = cfg.APP_HOME_PROFILE_JOINER.join(
                    [cfg.APP_SEX_DISPLAY[int(row[cfg.SEX_COLUMN])],
                     cfg.APP2_AGE_BAND_DISPLAY[str(row["age_band"])]])
                cards.append(
                    f'<a class="cv2-case-card" href="{case_href(number)}" target="_self">'
                    f'<div class="cv2-card-number">{cfg.APP_HOME_NUMBER_FORMAT.format(n=number)}</div>'
                    f'<div class="cv2-card-name">{esc(row["case_label"])}</div>'
                    f'<div class="cv2-card-info">{esc(profile)}</div></a>')
            st.markdown(
                f'<div class="cv2-home-kicker">{esc(cfg.APP_HOME_KICKER)}</div>'
                f'<div class="cv2-home-title">{esc(cfg.APP_TITLE)}</div>'
                f'<div class="cv2-home-subtitle">{esc(cfg.APP_HOME_SUBTITLE)}</div>'
                f'<div class="cv2-home-summary">{esc(cfg.APP2_HOME_SUMMARY)}</div>'
                f'<div class="cv2-grid">{"".join(cards)}</div>',
                unsafe_allow_html=True)
    st.stop()


# ---------------------------------------------------------------- 6. the case, and its record check
case = cases[cases["case_number"] == open_number].iloc[0]
ecg_id = int(case[cfg.ID_COLUMN])
case_sex = int(case[cfg.SEX_COLUMN])
case_band = str(case["age_band"])
step = int(st.session_state[STEP_KEY])

# The record is looked up in the raw PTB-XL table and its sex and age band are compared with the
# values recorded when the case was chosen. A mismatch means the app is about to draw the wrong
# patient's tracing under this case, so nothing is drawn.
if ecg_id not in database.index:
    st.error(f"This case is in {cfg.APP_CASES_CSV.name} but its record is not in "
             f"{cfg.DATABASE_CSV.name}. The case file and the local PTB-XL copy do not match.")
    st.stop()
record = database.loc[ecg_id]
problems = []
if int(record[cfg.SEX_COLUMN]) != case_sex:
    problems.append("sex")
if age_band_of(record[cfg.AGE_COLUMN]) != case_band:
    problems.append("age band")
if problems:
    st.error("This record does not match the case file (" + " and ".join(problems)
             + "), so no tracing is shown.\n\n"
             f"Rebuild {cfg.APP_CASES_CSV.name} with app/build_cases.py --rebuild, or check that "
             "the local PTB-XL copy is version 1.0.3.")
    st.stop()

# What the cardiologists labelled, and what each model called, as 0 or 1 from app/cases.csv.
reference = {c: int(case[f"label_{c}"]) for c in CLASSES}
model_calls = {m: {c: int(case[f"{m}_call_{c}"]) for c in CLASSES} for m in CLASS_MODELS}
model_scores = {m: {c: float(case[f"{m}_score_{c}"]) for c in CLASSES} for m in CLASS_MODELS}
diagnosed = [c for c in CLASSES if reference[c] == 1]


def call_word(value):
    """Yes or No, from config, so the two words are written in one place."""
    return cfg.APP_CALL_YES if value else cfg.APP_CALL_NO


def score_text(value):
    """One score at config.APP_SCORE_DECIMALS."""
    return f"{value:.{cfg.APP_SCORE_DECIMALS}f}"


def join_names(names):
    """A list in words: "MI", "MI and CD", "MI, CD and HYP"."""
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return cfg.APP2_LIST_JOINER.join(names[:-1]) + cfg.APP2_LIST_LAST_JOINER + names[-1]


# ---------------------------------------------------------------- 7. the bar on every step
# Home on the left, then the case counter and Back on the right. Back is disabled on the first step,
# which has nothing behind it.
nav = st.container(key="cv2-nav")
home_column, spacer_column, back_column = nav.columns([1, 3, 1], vertical_alignment="center")
with home_column:
    st.button(cfg.APP2_HOME_LABEL, key="cv2-nav-home", on_click=go_home)
with spacer_column:
    st.markdown(f'<div class="cv2-counter">'
                f'{esc(cfg.APP2_CASE_COUNTER.format(n=open_number, total=cfg.APP_N_CASES))}</div>',
                unsafe_allow_html=True)
with back_column:
    st.button(cfg.APP2_BACK_LABEL, key="cv2-nav-back", on_click=go_step, args=(step - 1,),
              disabled=step <= cfg.APP2_FIRST_STEP)

# The stepper: a filled circle per step, joined by a line. Done, active and future are the three
# states, coloured in the stylesheet.
marks = []
for index, (number, label) in enumerate(cfg.APP2_STEPS):
    state = "done" if number < step else ("active" if number == step else "")
    marks.append(f'<div class="cv2-step {state}"><div class="cv2-num">{number}</div>{esc(label)}</div>')
    if index < len(cfg.APP2_STEPS) - 1:
        marks.append(f'<div class="cv2-line {"done" if number < step else ""}"></div>')
st.markdown(f'<div class="cv2-stepper">{"".join(marks)}</div>', unsafe_allow_html=True)

card = st.container(key="cv2-card")


# ---------------------------------------------------------------- 8. step 1: the ECG and the quiz
def plot_ecg(signal, lead_names):
    """The standard 3 by 4 layout plus a lead II rhythm strip, on one continuous grid.

    Unchanged from the first viewer (archive/app_v1/app.py). The figure is laid out in millimetres
    and its size is derived from that, so its proportions are a true config.APP_PLOT_MM_PER_S by
    config.APP_PLOT_MM_PER_MV recording: the same gain for every lead and every case. Each of the
    four columns shows a different config.APP_COLUMN_SECONDS window of the same recording, as a
    clinical 3 by 4 does, and the rhythm strip repeats the whole ten seconds of one lead as the
    fourth band of the same grid.

    Row heights follow the content: each band is only as tall as the highest and lowest sample of its
    own leads, plus config.APP_PLOT_ROW_MARGIN_MM above and below and config.APP_PLOT_LABEL_ROOM_MM
    more at the top for the lead label, rounded up to a whole config.APP_PLOT_ROW_STEP_MM. So nothing
    clips, no band overlaps its neighbour, and every band boundary lands on a grid line.
    """
    rate = cfg.APP_DISPLAY_RATE_HZ
    column_of = {name.upper(): i for i, name in enumerate(lead_names)}
    n_rows = len(cfg.APP_LEAD_COLUMNS[0])
    margin_mv = cfg.APP_PLOT_ROW_MARGIN_MM / cfg.APP_PLOT_MM_PER_MV
    label_mv = cfg.APP_PLOT_LABEL_ROOM_MM / cfg.APP_PLOT_MM_PER_MV
    step_mv = cfg.APP_PLOT_ROW_STEP_MM / cfg.APP_PLOT_MM_PER_MV

    def window(lead, start_s, stop_s):
        """One lead's samples over [start_s, stop_s).

        Leads are matched by name, not by position, so a lead can never be drawn under another
        lead's label even if a record stored them in a different order.
        """
        first, last = int(round(start_s * rate)), int(round(stop_s * rate))
        return signal[first:last, column_of[lead.upper()]]

    # The bands, top to bottom: the three rows of the 3 by 4 block, then the rhythm strip. Each is
    # a list of (lead, start second) and the seconds each of those pieces covers.
    bands = []
    for row_index in range(n_rows):
        pieces = [(column[row_index], index * cfg.APP_COLUMN_SECONDS)
                  for index, column in enumerate(cfg.APP_LEAD_COLUMNS)]
        # Half the gap comes off each end of a lead's window, so the blank between one lead and the
        # next is a whole config.APP_PLOT_LEAD_GAP_S wide and each lead is visibly its own segment.
        bands.append((pieces, cfg.APP_COLUMN_SECONDS, cfg.APP_PLOT_LEAD_GAP_S / 2.0))
    # The rhythm strip is one lead read straight through, so it is not inset: the whole ten seconds
    # is shown there however wide the gap above it is.
    bands.append(([(cfg.APP_RHYTHM_LEAD, 0.0)], cfg.APP_RHYTHM_SECONDS, 0.0))

    # Each band's own vertical extent, then its height rounded up to a whole step.
    extents, heights = [], []
    for pieces, seconds, inset in bands:
        values = np.concatenate([window(lead, start + inset, start + seconds - inset)
                                 for lead, start in pieces])
        low = float(np.min(values)) - margin_mv
        high = float(np.max(values)) + margin_mv + label_mv
        height = np.ceil((high - low) / step_mv - 1e-9) * step_mv
        extents.append(low)
        heights.append(height)

    total_mv = float(sum(heights))
    # Bottom edge of each band in the shared axis, measured from the bottom of the figure.
    bottoms = [float(sum(heights[index + 1:])) for index in range(len(bands))]

    # Zero margin on all four sides, so the grid reaches every edge of the image.
    mm_to_inch = 1.0 / 25.4
    fig_w_mm = cfg.APP_DISPLAY_SECONDS * cfg.APP_PLOT_MM_PER_S
    fig_h_mm = total_mv * cfg.APP_PLOT_MM_PER_MV
    fig = plt.figure(figsize=(fig_w_mm * mm_to_inch, fig_h_mm * mm_to_inch), dpi=cfg.APP_PLOT_DPI)
    fig.patch.set_facecolor(cfg.APP2_CARD_BG)
    axis = fig.add_axes([0.0, 0.0, 1.0, 1.0])

    # ECG paper: 1 mm minor and 5 mm major grid on both axes, no numbers, no frame. A clinical
    # tracing carries no axis numbers: the grid itself is the scale.
    axis.set_xlim(0.0, cfg.APP_DISPLAY_SECONDS)
    axis.set_ylim(0.0, total_mv)
    axis.xaxis.set_minor_locator(MultipleLocator(cfg.APP_PLOT_MINOR_S))
    axis.xaxis.set_major_locator(MultipleLocator(cfg.APP_PLOT_MAJOR_S))
    axis.yaxis.set_minor_locator(MultipleLocator(cfg.APP_PLOT_MINOR_MV))
    axis.yaxis.set_major_locator(MultipleLocator(cfg.APP_PLOT_MAJOR_MV))
    axis.grid(True, which="minor", color=cfg.APP_PLOT_MINOR_COLOUR, linewidth=0.3)
    axis.grid(True, which="major", color=cfg.APP_PLOT_GRID_COLOUR, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xticklabels([])
    axis.set_yticklabels([])
    axis.tick_params(which="both", length=0)
    for side in axis.spines.values():
        side.set_visible(False)

    for index, (pieces, seconds, inset) in enumerate(bands):
        # The band's own zero: its lowest sample sits one margin above its bottom edge.
        offset = bottoms[index] - extents[index]
        top = bottoms[index] + heights[index]
        for lead, start in pieces:
            # One plot call per lead, over that lead's own window only, so no line ever runs from
            # the end of one lead into the start of the next. There are no dividers to draw: the
            # blank left by the inset is what separates one lead from its neighbour, and the lead
            # name marks where each segment starts.
            first_s = start + inset
            trace = window(lead, first_s, start + seconds - inset)
            times = np.arange(trace.size) / rate + first_s
            axis.plot(times, trace + offset,
                      linewidth=cfg.APP_PLOT_LINE_WIDTH, color=cfg.APP_PLOT_LINE_COLOUR)
            # The lead name, small and bold at the top left of that lead.
            name = cfg.APP_RHYTHM_LABEL if index == len(bands) - 1 else lead
            axis.text(first_s + 0.06, top - 0.25 * label_mv, name,
                      fontsize=cfg.APP_PLOT_LEAD_LABEL_SIZE, fontweight="bold",
                      color=cfg.APP_PLOT_LINE_COLOUR, ha="left", va="top")
    return fig


@st.cache_data(show_spinner=False)
def tracing_png(record_path):
    """The drawn tracing as PNG bytes, drawn once per record and then reused.

    Cached so that pressing a quiz button, or any other rerun, never redraws the figure: the browser
    is handed the same bytes and does not reload the image.
    """
    signal, lead_names, sampling_rate = load_signal(record_path)
    # Shape, rate and lead checks. A record that fails any of these is not the 10 s 12-lead record
    # the page describes, so the tracing would not match the calls beside it.
    problems = []
    if signal.shape != (cfg.APP_DISPLAY_SAMPLES, len(cfg.APP_LEAD_ORDER)):
        problems.append(f"shape is {signal.shape}, expected "
                        f"({cfg.APP_DISPLAY_SAMPLES}, {len(cfg.APP_LEAD_ORDER)})")
    if sampling_rate != cfg.APP_DISPLAY_RATE_HZ:
        problems.append(f"sampling rate is {sampling_rate} Hz, "
                        f"expected {cfg.APP_DISPLAY_RATE_HZ} Hz")
    if sorted(n.upper() for n in lead_names) != sorted(n.upper() for n in cfg.APP_LEAD_ORDER):
        problems.append("the 12 standard leads are not all present")
    if problems:
        return None, problems
    figure = plot_ecg(signal, lead_names)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=cfg.APP_PLOT_DPI, bbox_inches=None, pad_inches=0,
                   facecolor=cfg.APP2_CARD_BG)
    plt.close(figure)
    return buffer.getvalue(), []


def toggle_pick(outcome):
    """Add or remove one class from the reader's answer. Runs inside the quiz fragment."""
    picks = set(st.session_state[PICKS_KEY])
    picks.symmetric_difference_update({outcome})
    st.session_state[PICKS_KEY] = picks


@st.fragment
def quiz_buttons():
    """The five class buttons.

    A fragment, so that pressing one reruns this block alone. The tracing above it is not part of
    the fragment and is not redrawn or reloaded, which is what keeps the page from flashing.
    """
    columns = st.columns(len(CLASSES), gap="small")
    picks = st.session_state[PICKS_KEY]
    for column, outcome in zip(columns, CLASSES):
        with column:
            st.button(outcome, key=f"cv2-quiz-{outcome}", on_click=toggle_pick, args=(outcome,),
                      width="stretch",
                      type="primary" if outcome in picks else "secondary")


if step == 1:
    with card:
        st.markdown(f'<div class="cv2-case-title">{esc(case["case_label"])}</div>'
                    '<div class="cv2-patient">'
                    f'<div><div class="cv2-patient-label">{esc(cfg.APP_SEX_LABEL)}</div>'
                    f'<div class="cv2-patient-value">{esc(cfg.APP_SEX_DISPLAY[case_sex])}</div></div>'
                    f'<div><div class="cv2-patient-label">{esc(cfg.APP_AGE_LABEL)}</div>'
                    f'<div class="cv2-patient-value">'
                    f'{esc(cfg.APP2_AGE_BAND_DISPLAY[case_band])}</div></div>'
                    '</div>', unsafe_allow_html=True)

        with st.container(key="cv2-ecg"):
            try:
                png, signal_problems = tracing_png(str(case[cfg.APP_DISPLAY_FILENAME_COLUMN]))
            except FileNotFoundError:
                st.error(f"The waveform file for this case was not found under:\n\n"
                         f"    {cfg.PTBXL_DIR}\n\nThis app reads the local PTB-XL 1.0.3 copy and "
                         f"downloads nothing. Check that the records{cfg.APP_DISPLAY_RATE_HZ:.0f} "
                         "folder is present and complete.")
                st.stop()
            except Exception as error:              # unreadable or truncated record
                st.error("The waveform for this case could not be read from the local PTB-XL copy."
                         f"\n\n{type(error).__name__}: {error}")
                st.stop()
            if png is None:
                st.error("This record is not the expected 12-lead record, so no tracing is shown."
                         "\n\n" + "\n\n".join(f"- {p}" for p in signal_problems))
                st.stop()
            st.image(png)
            st.markdown(f'<div class="cv2-caption">{esc(cfg.APP_TRACING_LABEL)}</div>',
                        unsafe_allow_html=True)

        st.markdown(f'<div class="cv2-question">{esc(cfg.APP2_QUIZ_QUESTION)}</div>'
                    f'<div class="cv2-hint">{esc(cfg.APP2_QUIZ_HINT)}</div>',
                    unsafe_allow_html=True)
        with st.container(key="cv2-quiz"):
            quiz_buttons()


# ---------------------------------------------------------------- 9. step 2: the diagnosis
elif step == 2:
    with card:
        picks = set(st.session_state[PICKS_KEY])
        # The five buttons carry the cardiologist's answer alone: green for a class diagnosed, red
        # for one not diagnosed. Nothing on a button says anything about the reader's own guess.
        cells = [f'<div class="cv2-quiz-result {"yes" if reference[outcome] == 1 else "no"}">'
                 f'{esc(outcome)}</div>' for outcome in CLASSES]
        # How the reader did, said once underneath.
        picked = [c for c in CLASSES if c in picks]
        matched = sum(1 for c in diagnosed if c in picks)
        line = cfg.APP2_REVEAL_LINE.format(
            diagnosed=cfg.APP2_PICKS_SEPARATOR.join(diagnosed),
            picks=cfg.APP2_PICKS_SEPARATOR.join(picked) if picked else cfg.APP2_PICKS_NONE,
            n=matched, total=len(diagnosed))
        st.markdown(f'<div class="cv2-heading">{esc(cfg.APP2_REVEAL_HEADING)}</div>'
                    f'<div class="cv2-quiz-grid">{"".join(cells)}</div>'
                    f'<div class="cv2-match">{esc(line)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 10. step 3: the model calls
@st.fragment
def model_rows():
    """The Show scores toggle and the three rows it changes.

    One fragment, so that flipping the toggle reruns these rows alone and nothing else on the step
    is rebuilt.
    """
    heading_column, toggle_column = st.columns([3, 1], vertical_alignment="center")
    with heading_column:
        st.markdown(f'<div class="cv2-heading">{esc(cfg.APP2_MODELS_HEADING)}</div>',
                    unsafe_allow_html=True)
    with toggle_column:
        with st.container(key="cv2-toggle"):
            show_scores = st.toggle(cfg.APP_SCORES_TOGGLE, key=cfg.APP2_SCORES_STATE_KEY)

    rows = []
    # The cardiologists first, in grey: they are the reference the two model rows are coloured
    # against, so their own pills take no side.
    pills = "".join(f'<span class="cv2-pill">'
                    + esc(cfg.APP2_PILL_TEMPLATE.format(cls=c, call=call_word(reference[c])))
                    + '</span>' for c in CLASSES)
    rows.append(f'<div class="cv2-row"><span class="cv2-who">{esc(cfg.APP2_REFERENCE_ROW)}</span>'
                f'<div class="cv2-pills">{pills}</div></div>')
    for model in CLASS_MODELS:
        pills = []
        for outcome in CLASSES:
            agrees = model_calls[model][outcome] == reference[outcome]
            text = esc(cfg.APP2_PILL_TEMPLATE.format(cls=outcome,
                                                     call=call_word(model_calls[model][outcome])))
            if show_scores:
                text += ('<span class="cv2-score"> '
                         + esc(score_text(model_scores[model][outcome])) + '</span>')
            pills.append(f'<span class="cv2-pill {"yes" if agrees else "no"}">{text}</span>')
        rows.append(f'<div class="cv2-row"><span class="cv2-who">{esc(model)}</span>'
                    f'<div class="cv2-pills">{"".join(pills)}</div></div>')
        # A model can call NORM and a disease class on the same ECG: the five heads are
        # independent binary classifiers, each cut at its own fold 9 threshold, and nothing makes
        # NORM exclusive of the others (config.APP2_CONTRADICTION_NOTE, section 26, for the fold 10
        # counts). Both calls are shown as they are, with the note underneath that model's row; no
        # call is suppressed. The cardiologist row never carries it: the note is about how the
        # models decide.
        if (model_calls[model][cfg.APP2_NORMAL_CLASS] == 1
                and any(model_calls[model][outcome] == 1
                        for outcome in CLASSES if outcome != cfg.APP2_NORMAL_CLASS)):
            rows.append(f'<div class="cv2-note cv2-row-note">'
                        f'{esc(cfg.APP2_CONTRADICTION_NOTE)}</div>')
    st.markdown("".join(rows), unsafe_allow_html=True)


if step == 3:
    with card:
        model_rows()
        # The summary. A model with nothing wrong gets one sentence. A mistake every model made in
        # the same way is said once ("Both learned models missed MI") rather than repeated for each
        # of them; the two kinds of mistake are collapsed separately, so a model that also erred on
        # its own still gets its own sentence after the shared one. When no model disagrees
        # anywhere, one sentence covers them all.
        missed = {m: [c for c in CLASSES if reference[c] == 1 and model_calls[m][c] == 0]
                  for m in CLASS_MODELS}
        false_calls = {m: [c for c in CLASSES if reference[c] == 0 and model_calls[m][c] == 1]
                       for m in CLASS_MODELS}
        first = CLASS_MODELS[0]
        shared_missed = (len(CLASS_MODELS) > 1 and missed[first]
                         and all(missed[m] == missed[first] for m in CLASS_MODELS))
        shared_false = (len(CLASS_MODELS) > 1 and false_calls[first]
                        and all(false_calls[m] == false_calls[first] for m in CLASS_MODELS))
        sentences = []
        if shared_missed:
            sentences.append(cfg.APP2_SUMMARY_BOTH_MISSED.format(
                classes=join_names(missed[first])))
        if shared_false:
            sentences.append(cfg.APP2_SUMMARY_BOTH_FALSE.format(
                classes=join_names(false_calls[first])))
        for model in CLASS_MODELS:
            if not missed[model] and not false_calls[model]:
                sentences.append(cfg.APP2_SUMMARY_ALL_RIGHT.format(model=model))
                continue
            if missed[model] and not shared_missed:
                sentences.append(cfg.APP2_SUMMARY_MISSED.format(
                    model=model, classes=join_names(missed[model])))
            if false_calls[model] and not shared_false:
                sentences.append(cfg.APP2_SUMMARY_FALSE.format(
                    model=model, classes=join_names(false_calls[model])))
        if all(model_calls[m][c] == reference[c] for m in CLASS_MODELS for c in CLASSES):
            sentences = [cfg.APP2_SUMMARY_BOTH_RIGHT]
        st.markdown(f'<div class="cv2-summary">{esc(" ".join(sentences))}</div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- 11. step 4: what drove them
def bar_rows(rows, scale, formatter):
    """One bar per row, longest filling the track.

    Bar lengths are relative to the largest absolute value shown (config.APP2_WHY_BAR_FULL_PCT), so
    a fixed divisor cannot clip them or leave them all stubs. Negative values are grey, which is a
    second reading of the sign the printed value already carries.
    """
    drawn = []
    for _, row in rows.iterrows():
        value = float(row["value"])
        width = max(cfg.APP2_WHY_BAR_MIN_PCT,
                    abs(value) / scale * cfg.APP2_WHY_BAR_FULL_PCT) if scale > 0 else 0.0
        drawn.append(
            '<div class="cv2-bar-row">'
            f'<div class="cv2-bar-label">{esc(row["name"])}'
            f'<span class="cv2-bar-desc">{esc(row["description"])}</span></div>'
            f'<div class="cv2-track"><div class="cv2-fill {"pos" if value >= 0 else "neg"}" '
            f'style="width: {width:.1f}%"></div></div>'
            f'<div class="cv2-bar-value">{esc(formatter(value))}</div></div>')
    return "".join(drawn)


if step == 4:
    with card:
        why_case = why_table[why_table["case_number"] == open_number]
        if why_case.empty:
            st.error(f"{cfg.APP2_CASE_SHAP_CSV.name} has no rows for this case. Rebuild it with "
                     "app/build_cases.py --rebuild.")
            st.stop()
        # The one class this step explains, chosen when the file was built
        # (config.APP2_WHY_CLASS_PRIORITY).
        outcome = str(why_case["class"].iloc[0])
        status = cfg.APP2_WHY_DIAGNOSED if reference[outcome] == 1 else cfg.APP2_WHY_ABSENT
        st.markdown(f'<div class="cv2-heading">{esc(cfg.APP2_WHY_HEADING)}</div>'
                    f'<div class="cv2-hint">'
                    + esc(cfg.APP2_WHY_SUBHEAD.format(cls=outcome, status=status))
                    + f'</div><div class="cv2-note">{esc(cfg.APP2_WHY_NOTE)}</div>',
                    unsafe_allow_html=True)

        # XGBoost: the stored SHAP values, in log-odds, positive pushing the prediction toward Yes.
        xgb_model, cnn_model = CLASS_MODELS[0], CLASS_MODELS[1]
        shap_rows = why_case[why_case["source"] == cfg.APP2_SHAP_SOURCE].sort_values("rank")
        verdict = (cfg.APP2_WHY_AGREES if model_calls[xgb_model][outcome] == reference[outcome]
                   else cfg.APP2_WHY_DISAGREES)
        scale = float(shap_rows["value"].abs().max()) if not shap_rows.empty else 0.0
        st.markdown(
            '<div class="cv2-why-title">'
            + esc(cfg.APP2_WHY_SECTION_TITLE.format(model=xgb_model, cls=outcome, verdict=verdict))
            + '</div>'
            + f'<div class="cv2-hint">{esc(cfg.APP2_SHAP_FRAMING)}</div>'
            + bar_rows(shap_rows, scale,
                       lambda v: f"{v:+.{cfg.APP2_WHY_VALUE_DECIMALS}f}"),
            unsafe_allow_html=True)

        # The CNN: lead shares, not features. It reads the waveform, so there is no 12SL measurement
        # to rank; what it has is where in the tracing the attribution fell.
        lead_rows = why_case[why_case["source"] == cfg.APP2_IG_SOURCE].sort_values("rank")
        verdict = (cfg.APP2_WHY_AGREES if model_calls[cnn_model][outcome] == reference[outcome]
                   else cfg.APP2_WHY_DISAGREES)
        body = f'<div class="cv2-hint">{esc(cfg.APP2_CNN_FRAMING)}</div>'
        if lead_rows.empty:
            # Integrated gradients were computed for the cardiologist-positive ECGs of each class
            # only (scripts/09_run2_cnn_attribution.py), so some cases have none.
            body = f'<div class="cv2-note">{esc(cfg.APP2_CNN_UNAVAILABLE.format(cls=outcome))}</div>'
        else:
            scale = float(lead_rows["value"].abs().max())
            body += bar_rows(
                lead_rows.assign(name=[cfg.APP2_CNN_LEAD_LABEL.format(lead=n)
                                       for n in lead_rows["name"]]),
                scale, lambda v: f"{v * 100:.{cfg.APP2_CNN_SHARE_DECIMALS}f}%")
        st.markdown(
            '<div class="cv2-why-title">'
            + esc(cfg.APP2_WHY_SECTION_TITLE.format(model=cnn_model, cls=outcome, verdict=verdict))
            + '</div>' + body, unsafe_allow_html=True)


# ---------------------------------------------------------------- 12. step 5: the LVH agreement
def lvh_call_of(kind, key):
    """One method's LVH call, and its score where it has one, from app/cases.csv.

    kind is config.APP_LVH_GROUPS': "criterion" reads the column 15_lvh_cohort.py wrote for that
    criterion, "12sl" reads 12SL as exported, and "model" reads the call build_cases.py derived from
    that model's own stored score and its own fold 9 threshold.
    """
    if kind == "criterion":
        return int(case[cfg.APP_CRITERION_CALL_TEMPLATE.format(name=key)]), None
    if kind == "12sl":
        return int(case[key]), None
    return int(case[f"{key}_call"]), float(case[f"{key}_score"])


@st.fragment
def lvh_rows(lvh_label):
    """The Show scores toggle and the method rows it changes, for the same reason as step 3."""
    # The question and the toggle share one row, as the heading and the toggle do on step 3, so the
    # toggle does not sit on a line of its own with empty space beside it.
    question_column, toggle_column = st.columns([3, 1], vertical_alignment="center")
    with question_column:
        st.markdown(f'<div class="cv2-hint">{esc(cfg.APP2_LVH_SUBHEAD)}</div>',
                    unsafe_allow_html=True)
    with toggle_column:
        with st.container(key="cv2-toggle-lvh"):
            show_scores = st.toggle(cfg.APP_SCORES_TOGGLE, key=cfg.APP2_SCORES_STATE_KEY)
    blocks = []
    for group, rows in cfg.APP_LVH_GROUPS:
        blocks.append(f'<div class="cv2-section-label">{esc(group)}</div>')
        for label, kind, key in rows:
            call, score = lvh_call_of(kind, key)
            agrees = call == lvh_label
            # The sex-specific fact is a tag beside the name here, so it is stripped from the label
            # rather than written out a second time (config.APP2_SEX_SPECIFIC_SUFFIX).
            name = label.replace(cfg.APP2_SEX_SPECIFIC_SUFFIX, "")
            tag = (f'<span class="cv2-tag">{esc(cfg.APP2_SEX_SPECIFIC_TAG)}</span>'
                   if label.endswith(cfg.APP2_SEX_SPECIFIC_SUFFIX) else "")
            word = cfg.APP2_AGREE_WORD if agrees else cfg.APP2_DISAGREE_WORD
            pill = f'<span class="cv2-pill {"yes" if agrees else "no"}">{esc(word)}'
            if show_scores and score is not None:
                pill += f'<span class="cv2-score"> {esc(score_text(score))}</span>'
            pill += '</span>'
            blocks.append(f'<div class="cv2-lvh-row">'
                          f'<span class="cv2-lvh-name {"agrees" if agrees else ""}">'
                          f'{esc(name)}{tag}</span>{pill}</div>')
    st.markdown("".join(blocks), unsafe_allow_html=True)


if step == 5:
    with card:
        lvh_label = int(case[cfg.APP_LVH_LABEL_COLUMN])
        st.markdown(
            f'<div class="cv2-heading">{esc(cfg.APP2_LVH_HEADING)}</div>'
            '<div class="cv2-lvh-reference">'
            + esc(cfg.APP2_LVH_REF_TEMPLATE.format(
                call=cfg.APP2_LVH_YES if lvh_label else cfg.APP2_LVH_NO))
            + '</div>',
            unsafe_allow_html=True)
        lvh_rows(lvh_label)

        # The summary. Counted from the same rows that were just drawn, so it cannot describe a
        # pattern the rows do not show.
        agreement = {label: lvh_call_of(kind, key)[0] == lvh_label
                     for label, kind, key in LVH_ROWS}
        guideline_labels = [label for label, _, _ in cfg.APP_LVH_GROUPS[0][1]]
        model_labels = [label for label, _, _ in cfg.APP_LVH_GROUPS[2][1]]
        commercial_labels = [label for label, _, _ in cfg.APP_LVH_GROUPS[1][1]]
        guideline_bad = sum(not agreement[label] for label in guideline_labels)
        models_good = sum(agreement[label] for label in model_labels)
        all_bad = sum(not agreement[label] for label in agreement)
        if lvh_label:
            if (guideline_bad == len(guideline_labels)
                    and all(not agreement[label] for label in commercial_labels)
                    and models_good == len(model_labels)):
                summary = cfg.APP2_LVH_SUMMARY_SPECIAL
            else:
                summary = cfg.APP2_LVH_SUMMARY_POS.format(bad=guideline_bad,
                                                          total=len(guideline_labels),
                                                          good=models_good,
                                                          models=len(model_labels))
        elif all_bad == 0:
            summary = cfg.APP2_LVH_SUMMARY_NEG_ALL
        else:
            summary = cfg.APP2_LVH_SUMMARY_NEG_SOME.format(bad=all_bad, total=len(agreement))
        st.markdown(f'<div class="cv2-summary">{esc(summary)}</div>', unsafe_allow_html=True)

        # The footnote. The two cut-offs are read from the thresholds the models stored, not typed,
        # and checked against config.APP_FOOTNOTE_EXPECTED so a stale number cannot be printed.
        cutoffs = {model: score_text(float(case[f"{model}_threshold"])) for model in LVH_MODELS}
        wrong = {model: value for model, value in cutoffs.items()
                 if value != cfg.APP_FOOTNOTE_EXPECTED[model]}
        if wrong:
            st.error("The stored LVH cut-offs are not the ones the footnote expects "
                     f"(config.APP_FOOTNOTE_EXPECTED): {wrong}. The footnote is not shown rather "
                     "than printing a number that does not match the models.")
        else:
            st.markdown('<div class="cv2-footnote">'
                        + esc(cfg.APP2_FOOTNOTE.format(xgboost=cutoffs[LVH_MODELS[0]],
                                                       cnn=cutoffs[LVH_MODELS[1]]))
                        + '</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 13. the button on to the next step
# On the last step it goes home instead, so there is always one obvious way forward.
with card:
    with st.container(key="cv2-next"):
        if step == cfg.APP2_LAST_STEP:
            st.button(cfg.APP2_NEXT_LABELS[step], key="cv2-next-button", on_click=go_home)
        else:
            st.button(cfg.APP2_NEXT_LABELS[step], key="cv2-next-button",
                      on_click=go_step, args=(step + 1,))
