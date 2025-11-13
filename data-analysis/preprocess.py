from datetime import datetime
from joblib import Parallel, delayed
import multiprocessing
import pandas as pd
import numpy as np

from pathlib import Path
from categorization import *

synthea_data_path = Path("../csv")

patients_df = pd.read_csv(synthea_data_path / "patients.csv", low_memory=False)
conditions_df = pd.read_csv(synthea_data_path / "conditions.csv", low_memory=False)
observations_df = pd.read_csv(synthea_data_path / "observations.csv", low_memory=False)
medications_df = pd.read_csv(synthea_data_path / "medications.csv", low_memory=False)
encounters_df = pd.read_csv(synthea_data_path / "encounters.csv", low_memory=False)
procedures_df = pd.read_csv(synthea_data_path / "procedures.csv", low_memory=False)

patients_df.rename(columns={"Id": "PATIENT"}, inplace=True)


# funções auxiliares
def has_condition(slice_data, snomed_code):
    """Verifica se paciente tem condição específica"""
    return snomed_code in slice_data.get("conditions", [])


def has_medication(slice_data, rxnorm_code):
    """Verifica se paciente usa medicação específica"""
    return rxnorm_code in slice_data.get("medications", [])


def get_observation_value(slice_data, loinc_code, default=None):
    """Obtém valor de observação laboratorial"""
    observations = (
        slice_data.get("observations", {}) if isinstance(slice_data, dict) else {}
    )
    value = observations.get(loinc_code, default)

    if isinstance(value, list):
        # tentar retornar último valor numérico válido (reverso)
        for v in reversed(value):
            try:
                return float(v)
            except (ValueError, TypeError):
                continue
        return None
    else:
        try:
            return float(value) if value is not None else None
        except (ValueError, TypeError):
            return None


def filter_metabolic_patients(events_df):
    metabolic_codes = []

    for section_name, section in CODE_MAPPING.items():
        for k in section.keys():
            if section_name == "conditions" and str(k) in [
                "1551000119108",
                "368581000119106",
            ]:
                continue
            metabolic_codes.append(str(k))

    df = events_df.copy()
    patient_ids = (
        df.loc[df["code"].astype(str).isin(metabolic_codes), "patient_id"]
        .unique()
        .astype(str)
        .tolist()
    )

    return patient_ids


def build_events_df():

    def normalize_and_select(df, src_type, cols_map):
        df2 = df.copy()

        # Renomear colunas conforme mapa passado (por exemplo {"PATIENT":"patient_id", ...})
        df2 = df2.rename(columns=cols_map)

        # Garantir colunas básicas
        if "patient_id" not in df2.columns:
            for c in ("PATIENT", "Patient", "patient"):
                if c in df2.columns:
                    df2 = df2.rename(columns={c: "patient_id"})
                    break
        if "code" not in df2.columns:
            for c in ("CODE", "Code", "concept_code"):
                if c in df2.columns:
                    df2 = df2.rename(columns={c: "code"})
                    break
        if "value" not in df2.columns:
            for c in ("VALUE", "Value", "RESULT", "numeric_value"):
                if c in df2.columns:
                    df2 = df2.rename(columns={c: "value"})
                    break
        if "date" not in df2.columns:
            for c in ("DATE", "Date", "START", "start", "DATE_TIME"):
                if c in df2.columns:
                    df2 = df2.rename(columns={c: "date"})
                    break

        # Normalizar tipos mínimos
        df2["patient_id"] = (
            df2["patient_id"].astype(str) if "patient_id" in df2.columns else None
        )
        if "date" in df2.columns:
            df2["date"] = pd.to_datetime(df2["date"], utc=True, errors="coerce")
        else:
            df2["date"] = pd.NaT

        if "code" in df2.columns:
            df2["code"] = df2["code"].astype(str)
        else:
            df2["code"] = None

        # valor: se não existir, criar coluna e preencher com NaN
        if "value" not in df2.columns:
            df2["value"] = np.nan

        # atribuir tipo explicitamente (faz-se aqui, por DataFrame, antes do concat)
        df2["type"] = src_type

        # selecionar colunas mínimas para evitar que colunas extras 'vazem' entre os conjuntos
        base_cols = ["patient_id", "date", "type", "code", "value"]
        # garantir que essas colunas existam e estejam na ordem
        for c in base_cols:
            if c not in df2.columns:
                df2[c] = None
        return df2[base_cols]

    # filtrar apenas códigos relevantes para evitar dataframes enormes
    cond_codes = list(CODE_MAPPING["conditions"].keys())
    obs_codes = list(CODE_MAPPING["observations"].keys())
    med_codes = list(CODE_MAPPING["medications"].keys())

    cond_small = conditions_df[conditions_df["CODE"].isin(cond_codes)].copy()
    obs_small = observations_df[observations_df["CODE"].isin(obs_codes)].copy()
    med_small = medications_df[medications_df["CODE"].isin(med_codes)].copy()

    cond_map = {"PATIENT": "patient_id", "CODE": "code", "START": "date"}
    obs_map = {
        "PATIENT": "patient_id",
        "CODE": "code",
        "VALUE": "value",
        "DATE": "date",
    }
    med_map = {"PATIENT": "patient_id", "CODE": "code", "START": "date"}

    cond_df = normalize_and_select(cond_small, "condition", cond_map)
    obs_df = normalize_and_select(obs_small, "observation", obs_map)
    med_df = normalize_and_select(med_small, "medication", med_map)

    events = pd.concat(
        [cond_df, obs_df, med_df],
        ignore_index=True,
    ).reset_index(drop=True)

    events["date"] = pd.to_datetime(events["date"], utc=True, errors="coerce")
    events = events.dropna(subset=["patient_id", "code"])
    events = events.sort_values(["patient_id", "date"])
    return events


def process_one_patient_slice(patient_id, patient_events, window_months=6):
    if patient_events is None or patient_events.empty:
        return []

    pe = patient_events.copy()
    pe["date"] = pd.to_datetime(pe["date"], utc=True, errors="coerce")
    pe = pe.sort_values("date")
    pe["year"] = pe["date"].dt.year.astype("int32")
    pe["month"] = pe["date"].dt.month.astype("int32")
    pe["month_index"] = (pe["year"] * 12 + pe["month"]).astype("int32")

    min_month = pe["month_index"].min()
    pe["slice_id"] = ((pe["month_index"] - min_month) // int(window_months)).astype(
        "int32"
    )

    slices = []
    for sid, g in pe.groupby("slice_id", sort=True):
        conditions = g.loc[g["type"] == "condition", "code"].astype(str).tolist()

        obs_df = g.loc[g["type"] == "observation", ["code", "value"]]
        observations = (
            dict(zip(obs_df["code"].astype(str), obs_df["value"]))
            if not obs_df.empty
            else {}
        )

        medications = g.loc[g["type"] == "medication", "code"].astype(str).tolist()
        slices.append(
            {
                "patient_id": str(patient_id),
                "slice_id": int(sid),
                "time_slice_start": g["date"].min(),
                "time_slice_end": g["date"].max(),
                "conditions": conditions,
                "observations": observations,
                "medications": medications,
                "n_events": int(len(g)),
            }
        )
    return slices


def extract_slices(events_df, n_jobs=None):
    if events_df is None or events_df.empty:
        return []

    patients = events_df["patient_id"].unique().tolist()
    if n_jobs is None:
        n_jobs = max(1, multiprocessing.cpu_count() - 1)

    patient_groups = [events_df[events_df["patient_id"] == pid] for pid in patients]
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(process_one_patient_slice)(pid, grp)
        for pid, grp in zip(patients, patient_groups)
    )

    all_slices = [s for patient_slices in results for s in patient_slices]
    return all_slices


def extract_features_from_slice(slice_data):
    max_glucose = get_max_glucose_per_pacient(slice_data, ["2339-0", "2345-7"])

    extra = {
        "patient_id": slice_data["patient_id"],
        "time_slice": slice_data["time_slice"],
        "Glicose": max_glucose,
    }

    conditions = {
        v: has_condition(slice_data, k) for k, v in CODE_MAPPING["conditions"].items()
    }
    observations = {
        v[0]: get_observation_value(slice_data, k, v[1])
        for k, v in CODE_MAPPING["observations"].items()
        if k not in ["2339-0", "2345-7"]
    }
    medications = {
        v: has_medication(slice_data, k) for k, v in CODE_MAPPING["medications"].items()
    }

    return extra | conditions | observations | medications


def build_slices_vectorized(events_df, window_months=6, min_events_in_slice=2):
    df = events_df.copy()

    df = df.dropna(subset=["patient_id", "date", "code"]).reset_index(drop=True)
    if df.empty:
        return []

    df["year"] = df["date"].dt.year.astype("int32")
    df["month"] = df["date"].dt.month.astype("int32")
    df["month_index"] = (df["year"] * 12 + df["month"]).astype("int32")

    # index minimo do mês por paciente
    df["min_month"] = df.groupby("patient_id")["month_index"].transform("min")

    df["slice_id"] = (
        (df["month_index"] - df["min_month"]) // int(window_months)
    ).astype("int32")

    df["type"] = df["type"].astype(str)
    df["code"] = df["code"].astype(str)

    # Aggregações separadas
    conds = (
        df[df["type"] == "condition"]
        .groupby(["patient_id", "slice_id"], sort=True)["code"]
        .agg(list)
        .rename("conditions")
    )

    obs_df = df[df["type"] == "observation"]
    if not obs_df.empty:
        obs_df = obs_df.sort_values(["patient_id", "slice_id", "code", "date"])
        obs_grouped = (
            obs_df.groupby(["patient_id", "slice_id", "code"])["value"]
            .agg(list)
            .reset_index()
        )

        obs = (
            obs_grouped.groupby(["patient_id", "slice_id"])
            .apply(
                lambda g: dict(zip(g["code"].astype(str), g["value"])),
                include_groups=False,
            )
            .rename("observations")
        )
    else:
        obs = pd.Series(dtype=object, name="observations")

    meds = (
        df[df["type"] == "medication"]
        .groupby(["patient_id", "slice_id"], sort=True)["code"]
        .agg(list)
        .rename("medications")
    )

    all_idx = conds.index.union(obs.index).union(meds.index)

    result = pd.DataFrame(index=all_idx)
    result["conditions"] = conds.reindex(all_idx).apply(
        lambda x: x if isinstance(x, list) else []
    )
    result["observations"] = obs.reindex(all_idx).apply(
        lambda x: x if isinstance(x, dict) else {}
    )
    result["medications"] = meds.reindex(all_idx).apply(
        lambda x: x if isinstance(x, list) else []
    )

    # recuperar time slice bounds (menor e maior data por slice)
    grouped = df.groupby(["patient_id", "slice_id"], sort=True)
    dates_agg = (
        grouped["date"]
        .agg(["min", "max"])
        .reindex(all_idx)
        .reset_index()
        .rename(columns={"min": "time_slice_start", "max": "time_slice_end"})
    )

    result = result.reset_index().merge(
        dates_agg, on=["patient_id", "slice_id"], how="left"
    )

    # contar eventos por slice
    result["n_events"] = (
        result["conditions"].str.len().fillna(0).astype("int32")
        + result["observations"]
        .apply(lambda d: len(d) if isinstance(d, dict) else 0)
        .astype("int32")
        + result["medications"].str.len().fillna(0).astype("int32")
    )

    # filtrar slices pequenos
    result = result[result["n_events"] >= int(min_events_in_slice)].reset_index(
        drop=True
    )

    # construir lista final
    slices = []
    for _, r in result.iterrows():
        slices.append(
            {
                "patient_id": r["patient_id"],
                "slice_id": int(r["slice_id"]),
                "time_slice_start": r["time_slice_start"],
                "time_slice_end": r["time_slice_end"],
                "conditions": r["conditions"],
                "observations": r["observations"],
                "medications": r["medications"],
                "n_events": int(r["n_events"]),
            }
        )

    return slices


def handle_missing_data(df):
    df = df.groupby("patient_id").apply(lambda x: x.ffill())

    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df.groupby("patient_id")[column].transform(
            lambda x: x.fillna(x.mode()[0] if not x.mode().empty else "Unknown")
        )

    return df


def get_max_glucose_per_pacient(slice_data, codes):
    glucose_values = []

    for code in codes:
        value = get_observation_value(slice_data, code)
        if value is not None:
            glucose_values.append(value)

    return max(glucose_values) if glucose_values else None


def create_windowed_dbn_sequences(
    df_slices,
    T=3,
    patient_col="patient_id",
    slice_col="slice_id",
    numeric_features=None,
    categorical_enc_cols=None,
    fillna_with=-1,
    drop_if_any_na=True,
    add_deltas=True,
):
    """
    Cria sequências de comprimento T (t, t+1, ..., t+T-1) vetorizadas a partir de df_slices.
    - df_slices: DataFrame resultante das slices (deve conter patient_id e slice_id).
    - T: comprimento da janela (int >= 2).
    - numeric_features: lista de colunas numéricas (ex.: ["A1C_value","Glucose_max_value"])
    - categorical_enc_cols: lista de colunas categóricas já codificadas (ex.: ["A1C_Category_enc"])
    - fillna_with: valor para preencher NaNs (quando drop_if_any_na=False).
    - drop_if_any_na: se True descarta pares com NaN; se False preenche com fillna_with.
    - add_deltas: cria colunas delta para features numéricas.
    Retorna DataFrame com colunas sufixadas _0 .. _{T-1}.
    """

    if df_slices is None or len(df_slices) == 0:
        return pd.DataFrame()

    df = df_slices.copy()
    if patient_col not in df.columns or slice_col not in df.columns:
        raise ValueError("patient_col or slice_col missing in df_slices")

    # Defaults automáticos
    if numeric_features is None:
        numeric_features = [c for c in df.columns if c.endswith("_value")]
    if categorical_enc_cols is None:
        categorical_enc_cols = [c for c in df.columns if c.endswith("_enc")]

    feature_list = [
        f for f in (numeric_features + categorical_enc_cols) if f in df.columns
    ]
    if not feature_list:
        raise ValueError(
            "No features found in df_slices for numeric_features/categorical_enc_cols"
        )

    rows = []
    # iterar por paciente (mantém ordenação por slice_id)
    for pid, g in df.groupby(patient_col, sort=True):
        g_sorted = g.sort_values(slice_col).reset_index(drop=True)
        n = len(g_sorted)
        if n < int(T):
            continue
        for i in range(0, n - int(T) + 1):
            win = {patient_col: pid, slice_col: int(g_sorted.loc[i, slice_col])}
            for k in range(int(T)):
                row = g_sorted.loc[i + k]
                for f in feature_list:
                    win[f"{f}_{k}"] = row.get(f, np.nan)
            rows.append(win)

    merged = pd.DataFrame(rows)
    if merged.empty:
        return merged

    # opcional: descartar linhas com NaN em qualquer feature (política antiga)
    feature_cols = [c for c in merged.columns if c not in (patient_col, slice_col)]
    if drop_if_any_na:
        merged = merged.dropna(subset=feature_cols)
    else:
        merged = merged.fillna(fillna_with)

    # adicionar deltas para features numéricas
    if add_deltas and numeric_features:
        for f in numeric_features:
            f0 = f + "_0"
            flast = f + f"_{int(T) - 1}"
            if f0 in merged.columns and flast in merged.columns:
                merged[f + "_delta_total"] = merged[flast].astype(float) - merged[
                    f0
                ].astype(float)
            for i in range(0, int(T) - 1):
                ci = f + f"_{i}"
                cj = f + f"_{i+1}"
                if ci in merged.columns and cj in merged.columns:
                    merged[f + f"_delta_{i}_{i+1}"] = merged[cj].astype(float) - merged[
                        ci
                    ].astype(float)

    # garantir index limpo
    return merged.reset_index(drop=True)


def generate_dbn_example(
    df_slices,
    T=3,
    target_enc_col="A1C_Category_enc",
    patient_col="patient_id",
    slice_col="slice_id",
    numeric_features=None,
    categorical_enc_cols=None,
    fillna_with=-1,
    drop_if_any_na=True,
):
    """
    Gera X, y a partir de df_slices para treinar DBN:
      - sequences de comprimento T via create_windowed_dbn_sequences
      - target é target_enc_col at time T-1 (ex: A1C_Category_enc_{T-1})
    Retorna (sequences_df, X, y, feature_columns)
    where X is numpy array of features and y is numpy array of targets.
    """
    seq_df = create_windowed_dbn_sequences(
        df_slices,
        T=T,
        patient_col=patient_col,
        slice_col=slice_col,
        numeric_features=numeric_features,
        categorical_enc_cols=categorical_enc_cols,
        fillna_with=fillna_with,
        drop_if_any_na=drop_if_any_na,
    )

    if seq_df.empty:
        print("No sequences generated.")
        return seq_df, None, None, []

    target_col_name = f"{target_enc_col}_{int(T-1)}"
    if target_col_name not in seq_df.columns:
        raise ValueError(
            f"Target column {target_col_name} not found in sequences. Ensure target_enc_col exists in df_slices and was encoded."
        )

    exclude = {patient_col, slice_col, target_col_name}
    feature_cols = [c for c in seq_df.columns if c not in exclude]

    # X: numeric representation - convert all feature columns to numeric (attempt)
    X = seq_df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(fillna_with)

    X_arr = X.values.astype(np.float32)
    y_arr = (
        pd.to_numeric(seq_df[target_col_name], errors="coerce")
        .astype(np.int64)
        .values
    )

    return seq_df, X_arr, y_arr, feature_cols


def save_processed_data(sequences_df, feature_df, encoders, output_path: Path):
    """Salva todos os dados processados"""
    if not output_path.exists():
        output_path.mkdir()

    # Salvar DataFrames
    sequences_df.to_csv(output_path / "dbn_sequences.csv", index=False)
    feature_df.to_csv(output_path / "features.csv", index=False)

    # Salvar metadados
    import json

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "total_patients": feature_df["patient_id"].nunique(),
        "total_sequences": len(sequences_df),
        "feature_columns": list(sequences_df.columns),
        "encoders": list(encoders.keys()),
        "description": "Dados processados do Synthea para DBN - Síndrome Metabólica",
    }

    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Salvar informações dos encoders
    encoder_info = {}
    for feature_name, encoder in encoders.items():
        encoder_info[feature_name] = {
            "classes": list(encoder.classes_),
            "n_classes": len(encoder.classes_),
        }

    with open(output_path / "encoder_info.json", "w") as f:
        json.dump(encoder_info, f, indent=2, ensure_ascii=False)

    print(f"      💾 Dados salvos em: {output_path}")


if __name__ == "__main__":
    window_months = 6
    min_slices = 2

    events_df = build_events_df()

    print("filtrando pacientes")
    metabolic_patients = filter_metabolic_patients(events_df)
    print(f"obtido um dataframe de {len(metabolic_patients)} pacientes")

    print("criando dataframe de eventos")
    events_df = events_df[
        events_df["patient_id"].astype(str).isin(metabolic_patients)
    ].reset_index(drop=True)

    print("criando time slices para os pacientes")
    slices = build_slices_vectorized(events_df)

    print("unindo as time slices em um dataframe")
    df_slices = pd.DataFrame(slices)
    if df_slices.empty:
        raise ValueError("Dataframe de slices vazio, nada a ser feito")

    print("categorizando e codificando as variáveis")
    df_slices = categorize_slices(df_slices)
    df_slices, encoders = encode_with_labelencoder(df_slices)

    print("criando as sequências t -> t+1")
    sequences_df, X, y, feats = generate_dbn_example(
        df_slices, T=3, target_enc_col="A1C_Category_enc", drop_if_any_na=False
    )
    print(
        sequences_df.shape,
        X.shape if X is not None else None,
        y.shape if y is not None else None,
    )

    save_processed_data(sequences_df, df_slices, encoders, Path("output"))

    print("\n" + "=" * 70)
    print("PRÉ-PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 70)
    print(f"Estatísticas Finais:")
    print(f"• Sequências DBN: {len(sequences_df)}")
    print(f"• Variáveis categóricas: {len(encoders)}")
    print(f"• Arquivos salvos em: {Path('output')}")
