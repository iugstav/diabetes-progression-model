import pandas as pd


class Pipe:
    def __init__(self, value):
        self.value = value

    def __or__(self, func):
        self.value = func(self.value)
        return self

    def result(self):
        return self.value


def create_clinical_groups(df):
    """Cria grupos clínicos para imputação inteligente"""
    groups = {}

    groups["diabetic_hypertensive"] = (df["Diabetes_Type2"] == True) & (
        df["Hipertensão"] == True
    )
    groups["diabetic_normotensive"] = (df["Diabetes_Type2"] == True) & (
        df["Hipertensão"] == False
    )
    groups["nondiabetic_hypertensive"] = (df["Diabetes_Type2"] == False) & (
        df["Hipertensão"] == True
    )
    groups["healthy"] = (
        (df["Diabetes_Type2"] == False)
        & (df["Hipertensão"] == False)
        & (df["Hiperlipidemia"] == False)
    )

    return groups


def add_missing_indicators(df):
    """Adiciona indicadores de dados originalmente faltantes"""
    numeric_vars = [
        "Glicose",
        "A1C",
        "PAS",
        "LDL",
        "LDL",
        "IMC",
        "Triglicerideos",
        "Creatinina",
    ]

    for var in numeric_vars:
        if var in df.columns:
            indicator_name = f"{var}_was_missing"
            df[indicator_name] = df[var].isna().astype(int)

    print(f"      ✅ {len(numeric_vars)} indicadores de missing adicionados")
    return df


def impute_a1c(df):
    """Estratégia específica para imputação de A1C"""
    initial_missing = df["A1C"].isna().sum()

    # 1. Usar relação com glicose quando disponível
    if "Glicose" in df.columns:
        mask = df["A1C"].isna() & df["Glicose"].notna()
        # Fórmula: A1C ≈ (Glicose + 46.7) / 28.7
        df.loc[mask, "A1C"] = (df.loc[mask, "Glicose"] + 46.7) / 28.7

    # 2. Forward fill por paciente
    df["A1C"] = df.groupby("patient_id")["A1C"].ffill()
    df["A1C"] = df.groupby("patient_id")["A1C"].bfill()

    # 3. Preencher com medianas por grupo clínico
    if df["A1C"].isna().sum() > 0:
        clinical_groups = create_clinical_groups(df)
        for group_name, group_mask in clinical_groups.items():
            median_val = df[group_name]["A1C"].median()
            if not pd.isna(median_val):
                missing_in_group = group_mask & df["A1C"].isna()
                df.loc[missing_in_group, "A1C"] = median_val

    # 4. Último recurso: mediana global
    if df["A1C"].isna().sum() > 0:
        global_median = df["A1C"].median()
        df["A1C"] = df["A1C"].fillna(global_median)

    final_missing = df["A1C"].isna().sum()
    print(f"      A1C: {initial_missing} → {final_missing} missing")

    return df


def impute_glucose(df):
    """Estratégia específica para imputação de glicose"""
    initial_missing = df["Glicose"].isna().sum()

    # 1. Forward/backward fill por paciente
    df["Glicose"] = df.groupby("patient_id")["Glicose"].ffill()
    df["Glicose"] = df.groupby("patient_id")["Glicose"].bfill()

    # 2. Preencher com medianas por grupo de diabetes
    if df["Glicose"].isna().sum() > 0:
        # Diabéticos têm glicose mais alta
        mask_diabetic = df["Diabetes_Type2"] == True
        mask_normal = df["Diabetes_Type2"] == False

        median_diabetic = df[mask_diabetic]["Glicose"].median()
        median_normal = df[mask_normal]["Glicose"].median()

        if not pd.isna(median_diabetic):
            df.loc[mask_diabetic & df["Glicose"].isna(), "Glicose"] = median_diabetic
        if not pd.isna(median_normal):
            df.loc[mask_normal & df["Glicose"].isna(), "Glicose"] = median_normal

    # 3. Último recurso: mediana global
    if df["Glicose"].isna().sum() > 0:
        global_median = df["Glicose"].median()
        df["Glicose"] = df["Glicose"].fillna(global_median)

    final_missing = df["Glicose"].isna().sum()
    print(f"      Glicose: {initial_missing} → {final_missing} missing")

    return df


def impute_pas(df):
    """Estratégia específica para imputação de pressão arterial"""
    initial_missing = df["PAS"].isna().sum()

    # 1. Forward/backward fill por paciente
    df["PAS"] = df.groupby("patient_id")["PAS"].ffill()
    df["PAS"] = df.groupby("patient_id")["PAS"].bfill()

    # 2. Valores típicos baseados em hipertensão
    if df["PAS"].isna().sum() > 0:
        mask_hypertensive = df["Hipertensão"] == True
        mask_normotensive = df["Hipertensão"] == False

        # Valores clínicos típicos
        df.loc[mask_hypertensive & df["PAS"].isna(), "PAS"] = 145
        df.loc[mask_normotensive & df["PAS"].isna(), "PAS"] = 120

    final_missing = df["PAS"].isna().sum()
    print(f"      PAS: {initial_missing} → {final_missing} missing")

    return df


def impute_ldl(df):
    """Estratégia específica para imputação de LDL"""
    initial_missing = df["LDL"].isna().sum()

    # 1. Fórmula de Friedewald quando possível
    if "LDL" in df.columns and "Triglicerideos" in df.columns:
        mask = df["LDL"].isna() & df["LDL"].notna() & df["Triglicerideos"].notna()
        # LDL = Colesterol Total - HDL - (Triglicerídeos/5)
        # Assumindo colesterol total ≈ LDL + HDL + (Triglicerídeos/5)
        df.loc[mask, "LDL"] = df.loc[mask, "LDL"] + (df.loc[mask, "Triglicerideos"] / 5)

    # 2. Forward/backward fill
    df["LDL"] = df.groupby("patient_id")["LDL"].ffill()
    df["LDL"] = df.groupby("patient_id")["LDL"].bfill()

    # 3. Valores por dislipidemia
    if df["LDL"].isna().sum() > 0:
        mask_hiperlipidemia = df["Hiperlipidemia"] == True
        mask_normal = df["Hiperlipidemia"] == False

        df.loc[mask_hiperlipidemia & df["LDL"].isna(), "LDL"] = 160
        df.loc[mask_normal & df["LDL"].isna(), "LDL"] = 100

    final_missing = df["LDL"].isna().sum()
    print(f"      LDL: {initial_missing} → {final_missing} missing")

    return df


def impute_triglycerides(df):
    """Estratégia específica para imputação de triglicerídeos"""
    initial_missing = df["Triglicerideos"].isna().sum()

    df["Triglicerideos"] = df.groupby("patient_id")["Triglicerideos"].ffill()
    df["Triglicerideos"] = df.groupby("patient_id")["Triglicerideos"].bfill()

    if df["Triglicerideos"].isna().sum() > 0:
        global_median = df["Triglicerideos"].median()
        df["Triglicerideos"] = df["Triglicerideos"].fillna(
            global_median if not pd.isna(global_median) else 150
        )

    final_missing = df["Triglicerideos"].isna().sum()
    print(f"      Triglicerídeos: {initial_missing} → {final_missing} missing")

    return df


def impute_imc(df):
    """Estratégia específica para imputação de IMC"""
    initial_missing = df["IMC"].isna().sum()

    df["IMC"] = df.groupby("patient_id")["IMC"].ffill()
    df["IMC"] = df.groupby("patient_id")["IMC"].bfill()

    if df["IMC"].isna().sum() > 0:
        # Valores por obesidade
        mask_obese = df["Obesidade"] == True
        mask_normal = df["Obesidade"] == False

        df.loc[mask_obese & df["IMC"].isna(), "IMC"] = 32
        df.loc[mask_normal & df["IMC"].isna(), "IMC"] = 24

    final_missing = df["IMC"].isna().sum()
    print(f"      IMC: {initial_missing} → {final_missing} missing")

    return df


def impute_creatinine(df):
    """Estratégia específica para imputação de creatinina"""
    if "Creatinina" in df.columns:
        initial_missing = df["Creatinina"].isna().sum()

        df["Creatinina"] = df.groupby("patient_id")["Creatinina"].ffill()
        df["Creatinina"] = df.groupby("patient_id")["Creatinina"].bfill()

        if df["Creatinina"].isna().sum() > 0:
            global_median = df["Creatinina"].median()
            df["Creatinina"] = df["Creatinina"].fillna(
                global_median if not pd.isna(global_median) else 1.0
            )

        final_missing = df["Creatinina"].isna().sum()
        print(f"      Creatinina: {initial_missing} → {final_missing} missing")

    return df
