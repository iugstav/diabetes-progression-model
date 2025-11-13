from sklearn.preprocessing import LabelEncoder
import numpy as np
import joblib
import os
import math

# Tradução de códigos SNOMED/LOINC/RXNORM
CODE_MAPPING = {
    "conditions": {  # SNOMED
        44054006: "Diabetes_Type2",
        59621000: "Hipertensão",
        13644009: "Hiperlipidemia",
        162864005: "Obesidade",
        237602007: "Sindrome_metabolica",
        1551000119108: "Retinopatia",
        368581000119106: "Neuropatia",  # Consequência da diabetes tipo 2
        714628002: "Prédiabetes",
        # 302870006: "Hypertriglyceridemia",
    },
    "observations": {  # LOINC
        "4548-4": ("A1C", 5.0),
        "2339-0": "Glucose_blood",  # Testes de glicose via amostras de sangue
        "2345-7": "Glucose_serum_plasma",  # Testes de glicose via amostras de soro sanguíneo ou plasma
        "39156-5": ("IMC", 25),  # IMC
        "29463-7": "Peso",
        "18262-6": ("LDL", 60.0),
        "8480-6": ("PAS", 70.0),  # Pressão Arterial Sistólica
        "38483-4": ("Creatinina", 1.5),
        "2571-8": ("Triglicerideos", 100.0),
    },
    "medications": {  # RXNORM
        860975: "Metformina",
        106892: "Insulina",
        314231: "Simvastatina",
        314076: "Lisinopril",
        979485: "Losartana",
        1656356: "Valsartana",
        310798: "Hidroclorotiazida",
        596926: "Duloxetina",
        308136: "Anlodipina",
        833135: "Milnaciprano",
    },
}


def safe_float(x):
    try:
        if x is None:
            return float("nan")
        if isinstance(x, (int, float, np.floating, np.integer)):
            return float(x)

        s = str(x).strip()
        s = s.replace(",", ".")
        return float(s)
    except Exception:
        return float("nan")


def extract_last_observation_value(obs_dict, codes):
    """
    obs_dict: dict(code -> value) ou outro tipo.
    codes: set/list de codes para procurar.
    Retorna último (por ordem desconhecida) valor numérico disponível; se varios, pega o max.
    """
    if not isinstance(obs_dict, dict) or not obs_dict:
        return float("nan")

    vals = []
    for k, v in obs_dict.items():
        if str(k) in codes:
            if isinstance(v, (list, tuple)):
                for vv in reversed(v):
                    fv = safe_float(vv)
                    if not math.isnan(fv):
                        vals.append(fv)
                        break
            else:
                fv = safe_float(v)
                if not math.isnan(fv):
                    vals.append(fv)

    if not vals:
        # se nenhum code específico, tentar pegar algum valor numérico disponível
        for k, v in obs_dict.items():
            if isinstance(v, (list, tuple)):
                for vv in reversed(v):
                    fv = safe_float(vv)
                    if not math.isnan(fv):
                        vals.append(fv)
                        break

            else:
                fv = safe_float(v)
                if not math.isnan(fv):
                    vals.append(fv)

    if not vals:
        return float("nan")

    # retornar o ultimo lógico (ou o max); aqui retornamos o máximo (útil para glicose)
    return max(vals)


def extract_mean_a1c(obs_dict):
    if not isinstance(obs_dict, dict):
        return float("nan")

    vals = []
    for k, v in obs_dict.items():
        if str(k) == "4548-4":
            if isinstance(v, (list, tuple)):
                for vv in v:
                    fv = safe_float(vv)
                    if not math.isnan(fv):
                        vals.append(fv)
            else:
                fv = safe_float(v)
                if not math.isnan(fv):
                    vals.append(fv)

    if not vals:
        return float("nan")

    return float(sum(vals) / len(vals))


def has_diabetes(cond_list):
    if not cond_list:
        return False

    for c in cond_list:
        s = str(c).lower()
        if "diabet" in s or "e11" in s or c in ("44054006", "714628002"):
            return True
    return False


def categorize_a1c(value):
    if value < 5.7:
        return "Normal"
    elif value < 6.5:
        return "Prediabetes"
    else:
        return "Diabetes"


def categorize_glucose_max(value):
    if value < 140:
        return "Normal"
    elif value < 200:
        return "Elevado"
    else:
        return "Diabetes_Level"


def categorize_pas(value):
    if value < 120:
        return "Normal"
    elif value < 140:
        return "Pre_Hiper"
    elif value < 160:
        return "Hiper_Est1"
    else:
        return "Hiper_Est2"


def categorize_ldl(value):
    if value < 100:
        return "Otimo"
    elif value < 130:
        return "Limítrofe"
    elif value < 160:
        return "Alto"
    else:
        return "Muito_Alto"


def categorize_imc(value):
    if value < 18.5:
        return "Abaixo"
    elif value < 25:
        return "Normal"
    elif value < 30:
        return "Sobrepeso"
    else:
        return "Obeso"


def categorize_slices(df):
    """Categoriza todas as variáveis APÓS tratar missing data"""
    print("aplicando categorização...")

    df = df.copy()
    df["A1C_value"] = df["observations"].apply(
        lambda x: extract_mean_a1c(x) if isinstance(x, dict) else float("nan")
    )
    df["Glicose_max_value"] = df["observations"].apply(
        lambda x: (
            extract_last_observation_value(x, ["2339-0", "2345-7"])
            if isinstance(x, dict)
            else float("nan")
        )
    )
    df["LDL_value"] = df["observations"].apply(
        lambda x: (
            extract_last_observation_value(x, ["18262-6"])
            if isinstance(x, dict)
            else float("nan")
        )
    )
    df["PAS_value"] = df["observations"].apply(
        lambda x: (
            extract_last_observation_value(x, ["8480-6"])
            if isinstance(x, dict)
            else float("nan")
        )
    )

    # df["Adesao_Tratamento"] = calculate_treatment_adherence(df)

    def compute_imc_from_obs(o):
        if not isinstance(o, dict):
            return float("nan")

        if "39156-5" in o:
            v = safe_float(o.get("39156-5"))
            if not math.isnan(v):
                return v

        w = None
        h = None
        # "29463-7": "Peso",
        # "8302-2": "Altura",

        if "29463-7" in o:
            w = safe_float(o.get("29463-7"))

        if "8302-2" in o:
            h = safe_float(o.get("8302-2"))

        if w is not None and h is not None and not math.isnan(w) and not math.isnan(h):
            if h > 0:
                return w / (h * h)

        return float("nan")

    df["IMC_value"] = df["observations"].apply(
        lambda x: compute_imc_from_obs(x) if isinstance(x, dict) else float("nan")
    )

    df["A1C_Category"] = df["A1C_value"].apply(lambda x: categorize_a1c(x))
    df["Glicose_Category"] = df["Glicose_max_value"].apply(
        lambda x: categorize_glucose_max(x)
    )
    df["LDL_Category"] = df["LDL_value"].apply(lambda x: categorize_ldl(x))
    df["PAS_Category"] = df["PAS_value"].apply(lambda x: categorize_pas(x))
    df["IMC_Category"] = df["IMC_value"].apply(lambda x: categorize_imc(x))

    # Missing indicators
    df["A1C_was_missing"] = df["A1C_value"].apply(lambda x: bool(math.isnan(x)))
    df["Glicose_was_missing"] = df["Glicose_max_value"].apply(
        lambda x: bool(math.isnan(x))
    )
    df["LDL_was_missing"] = df["LDL_value"].apply(lambda x: bool(math.isnan(x)))
    df["PAS_was_missing"] = df["PAS_value"].apply(lambda x: bool(math.isnan(x)))
    df["IMC_was_missing"] = df["IMC_value"].apply(lambda x: bool(math.isnan(x)))

    if "Adesao_Tratamento" not in df.columns:
        # contar meds por slice
        df["med_count"] = df["medications"].apply(
            lambda m: len(m) if isinstance(m, (list, tuple)) else 0
        )
        # marcar slice relevante só se há condição de diabetes nas condições
        df["has_diabetes_condition"] = df["conditions"].apply(
            lambda c: (has_diabetes(c) if isinstance(c, (list, tuple)) else False)
        )

        def map_adherence(row):
            if not row["has_diabetes_condition"]:
                return "Nao_Aplica"
            if row["med_count"] >= 2:
                return "Alta"
            if row["med_count"] == 1:
                return "Media"
            return "Baixa"

        df["Adesao_Tratamento"] = df.apply(map_adherence, axis=1)
        df["Adesao_Tratamento_was_missing"] = False
        # limpar coluna temporária
        df = df.drop(columns=["med_count", "has_diabetes_condition"])
    else:
        df["Adesao_Tratamento_was_missing"] = df["Adesao_Tratamento"].isna()

    print("todas as variáveis categorizadas")
    return df


def encode_with_labelencoder(df, encoders_path="encoders/", save=True):
    """Codifica categorias com LabelEncoder"""
    encoders = {}

    cat_cols = [
        "A1C_Category",
        "Glicose_Category",
        "PAS_Category",
        "LDL_Category",
        "IMC_Category",
        "Adesao_Tratamento",
    ]

    df = df.copy()

    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna("Desconhecido")

    for column in cat_cols:
        if column not in df.columns:
            continue

        le = LabelEncoder()

        df[column] = df[column].astype(str)
        le.fit(df[column].unique().tolist())
        df[f"{column}_enc"] = le.transform(df[column])
        encoders[column] = le

    for column in cat_cols:
        enc_col = f"{column}_enc"
        if enc_col in df.columns and f"{column}_was_missing" not in df.columns:
            df[f"{column}_was_missing"] = df[column].apply(
                lambda x: x == "Desconhecido"
            )

    # Salvar encoders se solicitado
    if save and encoders:
        os.makedirs(encoders_path, exist_ok=True)
        for col_name, encoder in encoders.items():
            encoder_path = os.path.join(encoders_path, f"{col_name}_encoder.pkl")
            joblib.dump(encoder, encoder_path)
        print(f"{len(encoders)} encoders salvos em {encoders_path}")

    return df, encoders
