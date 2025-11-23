from tqdm import tqdm
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.calibration import calibration_curve


def entropy_from_probs(probs):
    """
    Calcula a entropia de Shannon (em 'nats') para um array de probabilidades.

    Nota: Esta função, como escrita, calcula a *entropia total somada*
    de todos os elementos no array de entrada, não a entropia por amostra.
    Ela primeiro achata o array, filtra p > 0, e depois calcula -sum(p*log(p)).

    Argumentos:
        probs (np.ndarray): Um array (1D ou N-D) de probabilidades.

    Retorna:
        float: A soma da entropia (em nats) de todos os elementos p > 0.
    """
    p = np.array(probs, dtype=float)
    p = p[p > 0]  # Filtra p=0 e achata o array
    return -np.sum(p * np.log(p))


def evaluate_certainty_and_calibration(
    model,
    infer,
    df_test,
    target_t1,
    evidence_cols_t0,
    sample_limit=None,
    verbose=True,
):
    """
    Avalia o desempenho e calibração de uma rede bayesiana em um conjunto
    de teste.

    Itera sobre o df_test, realiza inferência (query) para cada linha
    usando as colunas de evidência (t0) para prever o alvo (t1),
    e calcula métricas de acurácia, confiança, entropia e Brier score.

    Argumentos:
        model (DiscreteBayesianNetwork): O modelo pgmpy treinado.
        infer (VariableElimination): Instância de inferência do pgmpy.
        df_test (pd.DataFrame): O conjunto de dados de teste (2-slice).
        target_t1 (str): O nome da coluna de destino (ex: 'A1C_enc_1').
        evidence_cols_t0 (list[str]): Lista de colunas a serem usadas
            como evidência (ex: ['A1C_enc_0', 'Med_enc_0']).
        sample_limit (int, opcional): Limita a avaliação a um número
            de amostras aleatórias do df_test.
        verbose (bool): Se True, imprime o progresso (tqdm) e os
            resultados das métricas.

    Levanta:
        RuntimeError: Se nenhuma amostra puder ser avaliada (ex: todas
            as queries falharam ou não havia dados).

    Retorna:
        dict: Um dicionário contendo os resultados:
            - 'y_true': (np.ndarray) Labels reais (índices).
            - 'y_pred': (np.ndarray) Predições do modelo (índices).
            - 'probs_val': (np.ndarray) Array (N, K) de probabilidades
              previstas.
            - 'accuracy': (float) Acurácia.
            - 'mean_confidence': (float) Confiança média (prob da
              classe predita).
            - 'mean_entropy_normalized': (float) Entropia média
              normalizada (log(K)).
            - 'mean_brier': (float) Brier score médio multiclasse.
            - 'classes': (list) Lista de nomes/estados das classes
              na ordem usada por 'probs_val'.
    """

    # limitar amostras se necessário
    if sample_limit is not None:
        df_test = df_test.sample(n=min(sample_limit, len(df_test)), random_state=42)

    # Obter ordem de estados (classes) do target a partir do modelo
    try:
        # A ordem canônica é definida pela CPD do modelo
        state_names_model = model.get_cpds(target_t1).state_names[target_t1]
        classes = list(state_names_model)
    except Exception:
        # Fallback: usar categorias do df_test (menos robusto)
        if pd.api.types.is_categorical_dtype(df_test[target_t1]):
            classes = list(df_test[target_t1].cat.categories)
        else:
            classes = sorted(df_test[target_t1].dropna().unique())

    K = len(classes)
    # Mapeamento de 'nome do estado' -> 'índice 0..K-1'
    class_to_idx = {c: i for i, c in enumerate(classes)}

    probs_list = []
    y_true = []
    y_pred = []

    it = tqdm(
        df_test.iterrows(), total=len(df_test), disable=not verbose, desc="Evaluating"
    )
    for _, row in it:
        # montar evidence dict só com colunas válidas
        evidence = {}
        for c in evidence_cols_t0:
            if c in df_test.columns and pd.notna(row[c]):
                # Assume que o valor na linha já é o estado (int)
                evidence[c] = int(row[c])

        # evitar inferência sem evidência útil
        if not evidence:
            continue

        try:
            q = infer.query(
                variables=[target_t1], evidence=evidence, show_progress=False
            )
        except Exception:
            # pular amostras onde a query falha
            continue

        # A ordem dos estados na query (q) pode não ser a mesma
        # da nossa ordem canônica (classes). Precisamos realinhar.
        state_names_q = q.state_names[target_t1]
        raw = np.array(q.values).flatten()
        probs = np.zeros(K, dtype=float)  # Array na ordem canônica

        # Mapeia da ordem da query (state_names_q) para a ordem canônica (probs)
        for i, s in enumerate(state_names_q):
            try:
                j = class_to_idx[s]  # s pode ser int (0) ou str ('0')
            except Exception:
                try:
                    j = int(s)
                    if j < 0 or j >= K:
                        continue
                except Exception:
                    continue
            probs[j] = float(raw[i])

        # renormalizar por segurança (ex: se algum estado faltou na query)
        ssum = probs.sum()
        if ssum > 0:
            probs /= ssum

        probs_list.append(probs)

        # y_true: mapear valor do df para índice via classes
        true_val = row[target_t1]
        if pd.isna(true_val):
            continue  # Não podemos avaliar sem o real

        if isinstance(true_val, (int, np.integer)) and 0 <= int(true_val) < K:
            true_idx = int(true_val)
        else:
            try:
                true_idx = class_to_idx[true_val]
            except Exception:
                continue  # Valor real não reconhecido

        y_true.append(true_idx)
        y_pred.append(int(np.argmax(probs)))

    if len(probs_list) == 0:
        raise RuntimeError(
            "Nenhuma amostra avaliada (probs_list vazia). Verifique evidências e df_test."
        )

    probs_val = np.vstack(probs_list)
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    # --- Métricas ---
    accuracy = accuracy_score(y_true, y_pred)

    # Confiança = prob da classe predita por amostra
    idxs = np.arange(len(y_pred))
    confidence = probs_val[idxs, y_pred]
    mean_confidence = float(np.mean(confidence))

    # Entropia por amostra (base e) -> normalizar dividindo por log(K)
    # NOTA: A função entropy_from_probs é usada de forma não-padrão aqui.
    ent_per_sample = entropy_from_probs(probs_val.T)  # Calcula entropia total
    mean_entropy_normalized = (
        float(np.mean(ent_per_sample / np.log(K))) if K > 1 else 0.0
    )

    # Brier score multiclass: média por amostra de sum_k (p_k - y_k)^2
    n_samples = probs_val.shape[0]
    brier_per_sample = []
    for i in range(n_samples):
        y_onehot = np.zeros(K, dtype=float)
        y_onehot[y_true[i]] = 1.0
        brier_per_sample.append(np.sum((probs_val[i] - y_onehot) ** 2))
    mean_brier = float(np.mean(brier_per_sample))

    if verbose:
        print(f"Evaluated samples: {n_samples}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Mean confidence: {mean_confidence:.4f}")
        print(f"Mean entropy (normalized): {mean_entropy_normalized:.4f}")
        print(f"Mean Brier: {mean_brier:.6f}")

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs_val": probs_val,
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "mean_entropy_normalized": mean_entropy_normalized,
        "mean_brier": mean_brier,
        "classes": classes,
    }


# ----------------------------------------------------------------------
# Curva de calibração (multiclass -> transform to one-vs-rest for each class)
# ----------------------------------------------------------------------
def plot_calibration_multiclass(
    results_or_probs, n_bins: int = 10, title: str | None = None
):
    """
    Plota curvas de calibração One-vs-Rest (OvR) para um
    modelo multiclasse.

    Aceita entrada em dois formatos:
    1. Um dicionário `results` (retornado por
       `evaluate_certainty_and_calibration`) contendo:
       'probs_val', 'y_true', 'classes'.
       Opcionalmente, pode conter 'probs_calibrated' para plotar
       uma comparação.
    2. Uma tupla/lista `(probs_val, y_true, classes)`.

    Argumentos:
        results_or_probs (dict or tuple): Os dados de entrada.
        n_bins (int): Número de bins para a curva de calibração.
        title (str, opcional): Título customizado para o gráfico.
    """
    # extrair inputs de ambos os formatos aceitos
    if isinstance(results_or_probs, dict):
        results = results_or_probs
        probs_raw = results.get("probs_val", None)
        probs_cal = results.get("probs_calibrated", None)
        y_true = results.get("y_true", None)
        classes = results.get("classes", None)
        if probs_raw is None or y_true is None or classes is None:
            raise ValueError(
                "results dict must contain keys 'probs_val', 'y_true', 'classes'."
            )
    else:
        # assumimos (probs, y_true, classes)
        probs_raw, y_true, classes = results_or_probs
        probs_cal = None

    probs_raw = np.asarray(probs_raw)
    y_true = np.asarray(y_true)

    if probs_raw.ndim != 2:
        raise ValueError("probs must be 2D array shape (N, K).")
    _, K = probs_raw.shape

    if probs_cal is not None:
        probs_cal = np.asarray(probs_cal)
        if probs_cal.shape != probs_raw.shape:
            raise ValueError("probs_calibrated must have same shape as probs_val")

    # preparar figura
    plt.figure(figsize=(8, 6))
    if title is None:
        title = "Curvas de Calibração (multiclasse, one-vs-rest)"
    plt.title(title)

    cmap = plt.get_cmap("tab10")

    # Plota uma curva OvR para cada classe k
    for k in range(K):
        # 1. Curva original (raw)
        mask_raw = ~np.isnan(probs_raw[:, k])
        if mask_raw.sum() == 0:
            continue
        y_bin = (y_true[mask_raw] == k).astype(int)  # OvR label
        p_k = probs_raw[mask_raw, k]  # Prob da classe k
        try:
            prob_true, prob_pred = calibration_curve(
                y_bin, p_k, n_bins=n_bins, strategy="quantile"
            )
            plt.plot(
                prob_pred,
                prob_true,
                marker="o",
                label=f"raw class {k}: {classes[k]}",
                color=cmap(k % 10),
                linestyle="--",
            )
        except Exception:
            pass  # Pula se calibration_curve falhar (ex: sem positivos)

        # 2. Curva calibrada (se fornecida)
        if probs_cal is not None:
            mask_cal = ~np.isnan(probs_cal[:, k])
            mask = mask_raw & mask_cal  # Usar interseção
            if mask.sum() == 0:
                continue
            y_bin_cal = (y_true[mask] == k).astype(int)
            p_k_cal = probs_cal[mask, k]
            try:
                prob_true_c, prob_pred_c = calibration_curve(
                    y_bin_cal, p_k_cal, n_bins=n_bins, strategy="quantile"
                )
                plt.plot(
                    prob_pred_c,
                    prob_true_c,
                    marker="o",
                    label=f"calibrated class {k}: {classes[k]}",
                    color=cmap(k % 10),
                    linestyle="-",  # Linha sólida
                )
            except Exception:
                pass

    # Linha diagonal (calibração perfeita)
    plt.plot([0, 1], [0, 1], "k--", label="calibração perfeita")
    plt.xlabel("Probabilidade média prevista (confiança)")
    plt.ylabel("Fração de positivos (acurácia)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.legend(loc="best", fontsize="small")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
