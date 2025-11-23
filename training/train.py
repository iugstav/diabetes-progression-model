import logging
from collections import defaultdict
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from evaluation import evaluate_certainty_and_calibration, plot_calibration_multiclass
from model import *
from calibrator import *
from feature_selection import collect_evidence_variables, build_evidence_from_row

from sklearn.model_selection import GroupShuffleSplit

logging.getLogger("pgmpy").setLevel(logging.WARNING)

MED_NAME_CANDIDATES = [
    "Adesao",
    "Tratamento",
]
A1C_NAME_CANDIDATES = ["A1C", "a1c", "A1C_Category"]
MAX_PSEUDO_COMBINATIONS = 5000
artifacts_dir = Path("artifacts")


# ---------------- utilitários -----------------
def load_sequences(path="../output/dbn_sequences.csv"):
    """
    Carrega o arquivo CSV de sequências gerado pelo pré-processamento.

    Argumentos:
        path (str): O caminho para o arquivo 'dbn_sequences.csv'.

    Levanta:
        FileNotFoundError: Se o arquivo não for encontrado no caminho
            especificado.

    Retorna:
        pd.DataFrame: O DataFrame carregado.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Rode o preprocess para gerar dbn_sequences.csv"
        )
    df = pd.read_csv(p)
    return df


def is_categorical(v):
    """
    Verifica se uma série (coluna) do pandas é do tipo Categórico.

    Argumentos:
        v (pd.Series): A coluna do DataFrame a ser verificada.

    Retorna:
        bool: True se a coluna tiver dtype Categórico, False caso contrário.
    """
    return isinstance(v.dtype, pd.api.types.CategoricalDtype)


# ---------------- main pipeline -----------------
if __name__ == "__main__":
    seq = load_sequences()
    print("Sequências carregadas:", seq.shape)

    # escolher variáveis base (ex.: A1C category enc, Glicose, IMC_enc, meds)
    base_vars = select_variables(seq, max_vars=6)
    print("Variáveis selecionadas (base names):", base_vars)

    try:
        df_long = build_two_slice_df(
            seq, base_vars, t0_suffix="_enc_0", t1_suffix="_enc_1", dropna=True
        )
    except ValueError as e:
        print("Erro ao construir df duas fatias:", e)
        raise

    print("DataFrame 2-slices shape:", df_long.shape)

    numeric_cols = [c for c in df_long.columns if df_long[c].dtype.kind in "fc"]
    # se variáveis numéricas estiverem presentes, discretizamos (ordinal bins)
    if numeric_cols:
        print("Discretizando colunas numéricas:", numeric_cols)
        df_long = discretize_columns(
            df_long, numeric_cols, n_bins=2, strategy="quantile"
        )

        for c in df_long.columns:
            if df_long[c].dtype.kind in "f":
                df_long[c] = df_long[c].astype(int)
    else:
        print("Nenhuma coluna numérica (float) detectada (ou já discretizadas).")

    # construir estrutura (edges)
    edges = build_bn_structure(
        df_long,
        base_vars,
        add_self_links=True,
        add_med_to_a1c=True,
        learn_intraslice=True,
    )
    print(f"Arestas totais (Ex. com HillClimbSearch): {len(edges)}")
    # print("Primeiras 20 Arestas propostas:", edges[:20])

    parents_map = defaultdict(list)
    for parent, child in edges:
        parents_map[child].append(parent)

    df_aug = df_long.copy().drop(columns=["patient_id"])
    for child, parents in parents_map.items():
        if child not in df_aug.columns:
            print(f"filho {child} não pertence às colunas, pulando aumento")
            continue

        for c in [child] + parents:
            if not is_categorical(df_aug[c]):
                df_aug[c] = pd.Categorical(df_aug[c])

        k_child = len(df_aug[child].cat.categories)
        # count combinatorial explosion
        parent_cardinalities = [len(df_aug[p].cat.categories) for p in parents]
        comb = np.prod(parent_cardinalities) if parent_cardinalities else 1
        total_combinations = comb * k_child
        if total_combinations > MAX_PSEUDO_COMBINATIONS:
            print(
                f"Skipping augment for {child}: combinations {total_combinations} exceed max {MAX_PSEUDO_COMBINATIONS}",
            )
            continue
        df_aug = augment_with_pseudo_counts(df_aug, child, parents, repeat=1)

    print(f"df depois do augmentation: {df_aug.shape}")

    # treinar BN via MLE
    print("fazendo fit da BayesianNetwork por MLE")
    bn = fit_bn_with_mle(df_aug, edges)
    print("aprendizado concluído")

    print("\n" + ("=" * 15) + "  INFERÊNCIA DE ESTADO  " + ("=" * 15))

    target_candidates_base = [
        v for v in base_vars if any(k in v.lower() for k in A1C_NAME_CANDIDATES)
    ]
    if not target_candidates_base:
        target_candidates_base = [base_vars[0]]
    target_a1c_base = target_candidates_base[0]
    target_a1c_t1 = f"{target_a1c_base}_enc_1"

    med_base_candidates = [
        v for v in base_vars if any(k in v.lower() for k in MED_NAME_CANDIDATES)
    ]

    targets_conjuntos_t1 = [target_a1c_t1]

    target_adesao_t1 = None
    if med_base_candidates:
        # Adiciona a variável de adesão em t=1
        adesao_t1_col_name = f"{med_base_candidates[0]}_enc_1"
        if target_adesao_t1 in df_long.columns:
            targets_conjuntos_t1.append(adesao_t1_col_name)
            target_adesao_t1 = adesao_t1_col_name

    print(
        f"Alvos da Previsão Conjunta (Proxy para diabetes tipo 2): {targets_conjuntos_t1}"
    )

    evidence_cols = collect_evidence_variables(
        seq_df=seq,  # suas sequências originais
        df_aug=df_aug if "df_aug" in locals() else None,
        suffix_t0="_enc_0",
        exclude_bases=[
            target_a1c_base
        ],  # não incluir o próprio target t0 como evidência se não quiser
        med_name_candidates=MED_NAME_CANDIDATES,
        max_vars=6,
        prefer_selected=[
            target_a1c_base
        ],  # opcional: garantir A1C entre os primeiros (se quiser)
    )

    # pegar uma linha de exemplo (ex.: paciente específico ou moda)
    row = df_long.iloc[0]  # ou df_test.iloc[i] ou df[df['patient_id']==pid].iloc[-1]

    # construir evidence mapeando labels -> códigos do df_aug (se existir)
    evidence = build_evidence_from_row(
        row,
        evidence_cols,
        df_ref=(df_aug if "df_aug" in locals() else df_long),
        fallback_mode=0,
    )

    print("\nEvidência básica:", evidence)
    print(f"P({', '.join(targets_conjuntos_t1)} | evidence):")

    df_resultado_conjunto = query_predict_joint(bn, targets_conjuntos_t1, evidence)
    print(df_resultado_conjunto.head(10))

    print("=" * 50)
    print("\n" + ("=" * 15) + "  MÉTRICAS  " + ("=" * 15))

    # instanciar inferência
    infer = VariableElimination(bn)

    test_frac = 0.2
    patients = seq["patient_id"].unique()
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=42)
    train_p_idx, test_p_idx = next(gss.split(patients, groups=patients))
    test_patients = patients[test_p_idx]

    df_test = df_long[df_long["patient_id"].astype(str).isin(test_patients)].copy()
    df_train = df_long[~df_long["patient_id"].astype(str).isin(test_patients)].copy()

    print(f"Train: {df_train.shape}, Test: {df_test.shape}")

    # definir target_t1 e evidence_cols_t0
    target_t1 = next(
        (c for c in df_long.columns if c.endswith("_enc_1") and "a1c" in c.lower()),
        None,
    )
    # fallback se não achou
    if target_t1 is None:
        # pegar primeira coluna terminada em _1 como target
        target_t1_candidates = [c for c in df_test.columns if c.endswith("_1")]
        target_t1 = (
            target_t1_candidates[0] if target_t1_candidates else df_test.columns[-1]
        )
    # evidence: todas as colunas tempo t (terminam em _0)
    evidence_cols_t0 = [c for c in df_test.columns if c.endswith("_0")]

    print("Target para avaliação: %s", target_t1)
    print("Evidências usadas (t0): %s", evidence_cols_t0)

    results = evaluate_certainty_and_calibration(
        model=bn,
        infer=infer,
        df_test=df_test,
        target_t1=target_t1,
        evidence_cols_t0=evidence_cols_t0,
        sample_limit=None,  # ou um inteiro para acelerar debug
        verbose=True,
    )

    probs_calibrated = apply_calibration(
        results["probs_val"], results["y_true"], results["probs_val"].shape[1]
    )

    results["probs_calibrated"] = probs_calibrated
    results["probs_calibrated_mean"] = probs_calibrated.max(axis=1).mean()

    try:
        print("\nGerando gráficos de calibração...")
        plot_calibration_multiclass(results, n_bins=6)
    except Exception as e:
        print("Falha ao plotar curva original:", e)

    try:
        print("\nGerando curva de calibração pós-ajuste...")
        plot_calibration_multiclass(
            {
                "probs_val": probs_calibrated,
                "y_true": results["y_true"],
                "classes": results["classes"],
            },
            n_bins=6,
        )
    except Exception as e:
        print("Falha ao plotar curva calibrada:", e)

    # salvar resultados em CSV
    out_summary_path = Path("evaluation_summary.csv")
    pd.DataFrame(
        {
            "accuracy": [results["accuracy"]],
            "mean_confidence": [results["mean_confidence"]],
            "mean_confidence_calibrated": [results["probs_calibrated_mean"]],
            "mean_entropy_normalized": [results["mean_entropy_normalized"]],
            "mean_brier": [results["mean_brier"]],
        }
    ).to_csv(out_summary_path, index=False)
    print("Saved summary to", out_summary_path)

    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(bn, artifacts_dir / "bn_model.joblib")

    # salvar calibradores (gerados em evaluate_certainty_and_calibration)
    if "calibrators" in results and "state_names" in results:
        state_names = list(
            bn.get_cpds("A1C_Category_enc_1").state_names["A1C_Category_enc_1"]
        )

        joblib.dump(
            {"calibrators": results["calibrators"], "state_names": state_names},
            artifacts_dir / "calibrators.joblib",
        )

    print("Artefatos salvos em:", artifacts_dir)
