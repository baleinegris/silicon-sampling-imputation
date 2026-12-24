"""
Load the real CES 2025 and the silicon (LLM) responses into the shared schema
expected by ces_dae.py, then run the real-vs-silicon comparison.

Both datasets have one row per CES respondent (the silicon persona is built from
that respondent's demographics), keyed by cps25_ResponseId. Demographics are
taken from the .dta for both, so they are coded identically.

Run `python ces_data.py` from this directory.
"""
from __future__ import annotations

import os
import re

import pandas as pd
import pyreadstat

from ces_dae import (SurveyData, Var, compare, greedy_select, group_split,
                     save_model, single_unit_gains, train_dae)

DTA_PATH = "../../data/ces_2025.dta"
RESPONSES_PATH = "../../data/responses.parquet"  # used when no LLM is named
QUESTIONS_PATH = "../selected_questions.txt"
MODEL_DIR = "../../data/models"  # the real DAE (it doesn't depend on the LLM)


def llm_dir(llm: str) -> str:
    """Folder for everything from one LLM, same as silicon_sampling/sample.ipynb:
    "deepseek/deepseek-v4.1-flash-1017" -> ../../data/deepseek/deepseek-v4.1-flash-1017.
    Windows doesn't allow ':' in paths, so it becomes '_'."""
    return f"../../data/{llm.replace(':', '_')}"

ID = "cps25_ResponseId"
WEIGHT = "cps25_weight_general_all"
PES_WEIGHT = "pes25_weight_general_all"

# The questions asked in the prompt, in prompt order (question 1 is the first line)
with open(QUESTIONS_PATH) as f:
    QUESTIONS = [line.strip() for line in f if line.strip()]

_, _meta = pyreadstat.read_dta(DTA_PATH, metadataonly=True)

# CES variable -> its answer codes in order. Every option, including "Don't know/
# Prefer not to answer", is its own category; codes are mapped to 0..n-1 by position.
ITEM_CODES = {var: sorted(_meta.value_labels[_meta.variable_to_label[var]]) for var in QUESTIONS}

# Persona variables -> (kind, number of valid codes for "cat"). Codes outside
# 1..n_cat (e.g. "Don't know") and -99 on the sliders are coded as missing.
DEMOGRAPHICS = {
    "cps25_age_in_years": ("cont", 0),
    "cps25_lr_scale_bef_1": ("cont", 0),
    "cps25_interest_gen_1": ("cont", 0),
    "cps25_citizenship": ("cat", 3),
    "cps25_genderid": ("cat", 4),
    "cps25_province": ("cat", 13),
    "cps25_education": ("cat", 11),
    "cps25_income": ("cat", 8),
}

SCHEMA = (
    [Var(name, kind, n_cat, always_observed=True) for name, (kind, n_cat) in DEMOGRAPHICS.items()]
    + [Var(var, "cat", len(codes)) for var, codes in ITEM_CODES.items()]
)


def recode_cat(codes: pd.Series, n_cat: int) -> pd.Series:
    """1-based survey codes -> 0..n_cat-1, anything else -> NaN."""
    codes = pd.to_numeric(codes, errors="coerce")
    return (codes - 1).where(codes.between(1, n_cat))


def recode_item(codes: pd.Series, var: str) -> pd.Series:
    """Survey answer codes -> position in ITEM_CODES[var], unknown codes -> NaN."""
    position = {code: i for i, code in enumerate(ITEM_CODES[var])}
    return pd.to_numeric(codes, errors="coerce").map(position)


def load_demographics() -> pd.DataFrame:
    df, _ = pyreadstat.read_dta(DTA_PATH, usecols=[ID, WEIGHT, *DEMOGRAPHICS])
    for name, (kind, n_cat) in DEMOGRAPHICS.items():
        if kind == "cat":
            df[name] = recode_cat(df[name], n_cat)
        else:
            df[name] = df[name].where(df[name] >= 0)
    # a handful of respondents have no weight
    df[WEIGHT] = df[WEIGHT].fillna(1.0)
    return df.set_index(ID)


def load_real(demographics: pd.DataFrame) -> pd.DataFrame:
    items, _ = pyreadstat.read_dta(DTA_PATH, usecols=[ID, PES_WEIGHT, *QUESTIONS])
    items = items.set_index(ID)
    # The post-election (pes25_) questions were only asked of respondents who completed
    # that wave; the prompts in eda.ipynb are restricted the same way
    if any(var.startswith("pes25_") for var in QUESTIONS):
        items = items[items[PES_WEIGHT].notna()]
    for var in QUESTIONS:
        items[var] = recode_item(items[var], var)
    return demographics.join(items.drop(columns=PES_WEIGHT), how="inner")


def parse_response(text) -> dict[int, int]:
    """Pull '<question>\\t<answer>' lines out of a response, ignoring any preamble."""
    if not isinstance(text, str):
        return {}
    return {int(q): int(a) for q, a in re.findall(r"^\s*(\d+)\s*\t\s*(\d+)", text, re.M)}


def load_silicon(demographics: pd.DataFrame, llm: str | None = None) -> pd.DataFrame:
    """Silicon answers from `llm`'s folder (see llm_dir), or RESPONSES_PATH if no LLM is named."""
    path = f"{llm_dir(llm)}/responses.parquet" if llm else RESPONSES_PATH
    responses = pd.read_parquet(path, columns=[ID, "response"]).set_index(ID)
    parsed = responses["response"].map(parse_response)
    items = pd.DataFrame(index=responses.index)
    for q, var in enumerate(QUESTIONS, 1):
        items[var] = recode_item(parsed.map(lambda d: d.get(q)), var)
    return demographics.join(items, how="inner")


def to_survey_data(df: pd.DataFrame) -> SurveyData:
    # groups = respondent id, so real and silicon split on the same respondents
    return SurveyData(df, SCHEMA, weights=df[WEIGHT], groups=df.index.to_numpy())


if __name__ == "__main__":
    K = 6
    demographics = load_demographics()
    real_df = load_real(demographics)
    sil_df = load_silicon(demographics)

    print("Share of respondents with a valid answer")
    print(pd.DataFrame({"real": real_df[QUESTIONS].notna().mean(),
                        "silicon": sil_df[QUESTIONS].notna().mean()}).round(3))

    real, sil = to_survey_data(real_df), to_survey_data(sil_df)
    assert real.unit_names == sil.unit_names

    r_train, r_sel, r_test = group_split(real, seed=0)
    s_train, s_sel, _ = group_split(sil, seed=0)

    print("\nTraining on real data")
    m_real = train_dae(r_train, r_sel)
    print("Training on silicon data")
    m_sil = train_dae(s_train, s_sel)

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_model(m_real, r_train, f"{MODEL_DIR}/dae_real.pt")
    save_model(m_sil, s_train, f"{MODEL_DIR}/dae_silicon.pt")
    print(f"Saved models to {MODEL_DIR}")

    print("\nGreedy selection, real")
    sel_real, _ = greedy_select(m_real, r_sel, K)
    print("Greedy selection, silicon")
    sel_sil, _ = greedy_select(m_sil, s_sel, K)

    print("\nEvaluation on held-out real data")
    for k, v in compare(m_real, r_test, sel_sil, sel_real).items():
        print(f"  {k:<24} {v}")

    g_real, g_sil = single_unit_gains(m_real, r_sel), single_unit_gains(m_sil, s_sel)
    print("  spearman (single-unit gains)",
          round(g_real.corr(g_sil.reindex(g_real.index), method="spearman"), 3))
