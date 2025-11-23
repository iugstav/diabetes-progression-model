from itertools import product
from typing import OrderedDict
import pandas as pd
import numpy as np

# discretização e modelagem
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.impute import SimpleImputer

# pgmpy
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import (
    MaximumLikelihoodEstimator,
    HillClimbSearch,
    BayesianEstimator,
)
from pgmpy.inference import VariableElimination


MED_NAME_CANDIDATES = [
    "Adesao",
    "Tratamento",
]
A1C_NAME_CANDIDATES = ["A1C", "a1c", "A1C_Category"]
MAX_PSEUDO_COMBINATIONS = 5000  # proteção contra explosão exponencial ao augmentar


def select_variables(seq_df, max_vars=6):
    """
    Seleciona variáveis candidatas automaticamente do DataFrame de sequências.

    A heurística de seleção prioriza:
    1. Colunas categóricas já codificadas (terminando com '_enc_0').
    2. Colunas numéricas (terminando com '_0', mas não '_enc_0')
       para discretização posterior.

    Retorna apenas os nomes base (ex: "A1C_Category" em vez de
    "A1C_Category_enc_0").

    Argumentos:
        seq_df (pd.DataFrame): DataFrame contendo os dados sequenciais
            com sufixos _0, _1, etc.
        max_vars (int): O número máximo de nomes base de variáveis
            a serem retornados.

    Retorna:
        list[str]: Uma lista de nomes base de variáveis selecionadas,
            ordenadas por prioridade.
    """
    cols = seq_df.columns.tolist()

    # Prioriza colunas que parecem já estar codificadas (ex: A1C_enc_0)
    enc_cols = [c for c in cols if c.endswith("_enc_0")]  # tolerant
    enc_bases = sorted({c.rsplit("_", 2)[0] for c in enc_cols})

    # Em seguida, pega valores numéricos/outros (ex: Glicose_0)
    val_cols = [c for c in cols if c.endswith("_0") and c not in enc_cols]
    val_bases = sorted({c.rsplit("_", 1)[0] for c in val_cols})

    # heurística: prioriza enc_bases, depois val_bases
    selected = enc_bases + val_bases
    # remover duplicates keep order
    seen = set()
    final = []
    for v in selected:
        if v not in seen:
            final.append(v)
            seen.add(v)
        if len(final) >= max_vars:
            break

    return final


def discretize_columns(df, numeric_cols, n_bins=4, strategy="quantile"):
    """
    Aplica imputação de mediana e discretização KBinsDiscretizer às
    colunas numéricas.

    Argumentos:
        df (pd.DataFrame): O DataFrame para modificar.
        numeric_cols (list[str]): Lista de nomes de colunas numéricas
            para discretizar.
        n_bins (int): O número de bins a serem criados.
        strategy (str): A estratégia para KBinsDiscretizer
            ('quantile', 'uniform', 'kmeans').

    Retorna:
        pd.DataFrame: Uma cópia do DataFrame com as colunas numéricas
            substituídas por valores inteiros (ordinais) discretizados.
    """
    if not numeric_cols:
        return df

    # Imputa valores ausentes com a mediana antes de discretizar
    imputer = SimpleImputer(strategy="median")
    # Codifica em bins ordinais (0, 1, 2, ...)
    enc = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy)

    data_to_transform = df[numeric_cols].values

    imputed_arr = imputer.fit_transform(data_to_transform)
    arr = enc.fit_transform(imputed_arr)

    df_copy = df.copy()
    for i, c in enumerate(numeric_cols):
        df_copy[c] = arr[:, i].astype(int)

    return df_copy


# ---------------- preparar dataset 2-slices -----------------
def build_two_slice_df(seq_df, base_vars, t0_suffix="_0", t1_suffix="_1", dropna=True):
    """
    Constrói um DataFrame "2-slice" para a Rede Bayesiana Dinâmica (DBN).

    Ele extrai colunas de dois intervalos de tempo (t0 e t1) para cada
    variável base, criando um DataFrame onde cada linha representa uma
    transição t0 -> t1.

    Argumentos:
        seq_df (pd.DataFrame): O DataFrame original de sequências.
        base_vars (list[str]): Lista de nomes base das variáveis
            (ex: ['A1C', 'Glicose']).
        t0_suffix (str): O sufixo que identifica as colunas do tempo t0
            (ex: '_enc_0').
        t1_suffix (str): O sufixo que identifica as colunas do tempo t1
            (ex: '_enc_1').
        dropna (bool): Se True, remove linhas onde qualquer uma das
            colunas t0 ou t1 selecionadas seja NaN.

    Levanta:
        ValueError: Se qualquer uma das colunas (base + sufixo)
            esperadas não for encontrada no seq_df.

    Retorna:
        pd.DataFrame: O DataFrame 2-slice (ex: colunas
            ['A1C_enc_0', 'A1C_enc_1', 'Glicose_0', 'Glicose_1']).
    """
    cols = []
    for v in base_vars:
        c0 = f"{v}{t0_suffix}"
        c1 = f"{v}{t1_suffix}"
        cols.extend([c0, c1])

    # verificar existência das colunas
    missing = [c for c in cols if c not in seq_df.columns.tolist()]
    if missing:
        raise ValueError(
            f"As colunas esperadas estão faltando no sequences_df: {missing}"
        )

    df2 = seq_df[["patient_id"] + cols].copy()
    if dropna:
        df2 = df2.dropna().reset_index(drop=True)
    return df2


# ---------------- construir e ajustar BN de transição -----------------
def learn_intraslice_edges(df: pd.DataFrame):
    """
    Aprende a estrutura (arestas) DENTRO de uma única fatia de tempo
    (ex: t=0 ou t=1) usando HillClimbSearch e score BIC.

    Argumentos:
        df (pd.DataFrame): DataFrame contendo apenas as colunas de UMA
            fatia de tempo (ex: todas as colunas terminam com '_0').

    Retorna:
        list[tuple]: Uma lista de arestas aprendidas (ex: [('A_0', 'B_0')]).
    """
    df_codes = df.copy()
    # Converte colunas não inteiras (ex: categóricas) em códigos
    for c in df_codes.columns:
        if not pd.api.types.is_integer_dtype(df_codes[c].dtype):
            df_codes[c] = pd.Categorical(df_codes[c]).codes

    hc = HillClimbSearch(data=df_codes, use_cache=True)

    # Usar BIC score para penalizar modelos mais complexos
    # max_indegree=2 é uma boa heurística para evitar overfitting
    estimated_model = hc.estimate(
        scoring_method="bic-d",
        max_indegree=2,
        epsilon=1e-5,  # Parar quando o ganho for muito pequeno
        max_iter=200,
    )

    # O modelo retorna as arestas, que já possuem o sufixo (ex: A_0 -> B_0)
    return list(estimated_model.edges)


def build_bn_structure(
    df_long: pd.DataFrame,
    base_vars: list[str],
    add_self_links=True,
    add_med_to_a1c=True,
    learn_intraslice=False,
):
    """
    Gera a lista de arestas (estrutura) para a DBN 2-slice.

    Combina heurísticas e aprendizado de estrutura opcional:
    1. (Heurística) Adiciona links inter-fatias (ex: A_enc_0 -> A_enc_1).
    2. (Opcional) `add_self_links`: Redundante se o passo 1 for usado.
    3. (Opcional) `learn_intraslice`: Chama `learn_intraslice_edges`
       para t0 e t1.
    4. (Opcional) `add_med_to_a1c`: Adiciona heurísticas de domínio
       (ex: Med_0 -> A1C_1).

    Argumentos:
        df_long (pd.DataFrame): O DataFrame 2-slice (usado por
            learn_intraslice).
        base_vars (list[str]): Lista de nomes base das variáveis.
        add_self_links (bool): Se True, adiciona links A_0 -> A_1.
        add_med_to_a1c (bool): Se True, adiciona heurísticas de
            medicamento -> A1C.
        learn_intraslice (bool): Se True, aprende arestas intra-fatia
            (A_0 -> B_0 e A_1 -> B_1).

    Retorna:
        list[tuple]: Lista final de arestas únicas (estrutura da BN).
    """
    edges = []
    # 1. Links inter-fatias (A_0 -> A_1)
    for v in base_vars:
        edges.append((f"{v}_enc_0", f"{v}_enc_1"))

    # 2. Links auto-referenciados (redundante com o passo 1)
    if add_self_links:
        for v in base_vars:
            edges.append((f"{v}_enc_0", f"{v}_enc_1"))

    # 3. Aprender estrutura intra-fatia (A_0 -> B_0 e A_1 -> B_1)
    if learn_intraslice:
        t0_cols = [f"{v}_enc_0" for v in base_vars]
        if all(c in df_long.columns for c in t0_cols):
            edges += learn_intraslice_edges(df_long[t0_cols])

        t1_cols = [f"{v}_enc_1" for v in base_vars]
        if all(c in df_long.columns for c in t1_cols):
            edges += learn_intraslice_edges(df_long[t1_cols])

    # 4. Heurística: conectar medicamentos detectados para A1C
    if add_med_to_a1c:
        meds = [
            m
            for m in base_vars
            if any(s.lower() in m.lower() for s in MED_NAME_CANDIDATES)
        ]
        a1cs = [
            a
            for a in base_vars
            if any(s.lower() in a.lower() for s in A1C_NAME_CANDIDATES)
        ]

        # conexão inter-slice: Med_enc_0 -> A1C_enc_1
        for med in meds:
            for a in a1cs:
                if (f"{med}_enc_0", f"{a}_enc_1") not in edges:
                    edges.append((f"{med}_enc_0", f"{a}_enc_1"))

        # intra-slice: med_enc_1 -> A1C_enc_1 (se não for aprendida)
        if not learn_intraslice:
            for med in meds:
                for a in a1cs:
                    if (f"{med}_enc_1", f"{a}_enc_1") not in edges:
                        edges.append((f"{med}_enc_1", f"{a}_enc_1"))

    # Remove duplicatas mantendo a ordem
    edges = list(OrderedDict.fromkeys(edges))
    return edges


def augment_with_pseudo_counts(
    df: pd.DataFrame,
    child: str,
    parents: list[str],
    repeat: int = 1,
    max_combinations: int = MAX_PSEUDO_COMBINATIONS,
) -> pd.DataFrame:
    """
    Adiciona linhas sintéticas (pseudo-contagens) ao DataFrame.

    Isso é usado para evitar probabilidades zero no Maximum Likelihood
    Estimator (MLE) para combinações de pais/filhos que não
    são vistas nos dados reais.

    Ele gera todas as combinações de estados dos pais e, para cada uma,
    adiciona linhas para cada estado possível do filho.

    Se o número total de combinações (pais x filho) exceder
    `max_combinations`, ele usa uma amostragem aleatória das combinações
    de pais para evitar explosão de memória/tempo.

    Argumentos:
        df (pd.DataFrame): O DataFrame original (deve ter colunas
            Categóricas).
        child (str): O nome da coluna filha (nó).
        parents (list[str]): Lista de nomes das colunas pais.
        repeat (int): Quantas vezes adicionar cada combinação sintética.
        max_combinations (int): Limite para fallback de amostragem.

    Retorna:
        pd.DataFrame: O DataFrame aumentado com as linhas sintéticas.
    """
    df = df.copy()
    # estados do child
    k_child = len(df[child].cat.categories)
    parent_states = [list(df[p].cat.categories) for p in parents] if parents else [[]]
    all_parent_combos = list(product(*parent_states)) if parents else [()]

    n_combinations = len(all_parent_combos) * k_child
    if n_combinations > max_combinations:
        # fallback: sample only a subset of parent combinations uniformly
        print(
            f"Skipping full augment for {child} because combinations={n_combinations} > max={max_combinations}. Sampling subset.",
        )
        # choose subset size proportional but limited
        sample_size = max_combinations // max(1, k_child)
        rng = np.random.default_rng(42)
        parent_combos_sample = rng.choice(
            all_parent_combos, size=sample_size, replace=False
        ).tolist()
        parent_combinations = parent_combos_sample
    else:
        parent_combinations = all_parent_combos

    # default values (mode) for other columns
    default_vals = {}
    for c in df.columns:
        if not pd.api.types.is_categorical_dtype(df[c]):
            df[c] = pd.Categorical(df[c])

        mode_series = df[c].cat.codes.mode()
        default_vals[c] = int(mode_series.iloc[0]) if not mode_series.empty else 0

    synth_rows = []
    for pc in parent_combinations:
        for s in range(k_child):
            row = default_vals.copy()
            for i, p in enumerate(parents):
                row[p] = int(pc[i])
            row[child] = int(s)
            for _ in range(repeat):
                synth_rows.append(row)

    if not synth_rows:
        return df

    synth_df = pd.DataFrame(synth_rows, columns=df.columns)
    # convert to categorical with same categories as original
    for c in df.columns:
        k = len(df[c].cat.categories)
        synth_df[c] = pd.Categorical(synth_df[c].astype(int), categories=list(range(k)))
    df_aug = pd.concat([df, synth_df], ignore_index=True)

    print(
        f"Augmented {child}: added {len(synth_df)} synthetic rows (total now {len(df_aug)})"
    )
    return df_aug


def fit_bn_with_mle(df_long, edges):
    """
    Constrói e ajusta (treina) o modelo DiscreteBayesianNetwork.

    Argumentos:
        df_long (pd.DataFrame): O DataFrame 2-slice (potencialmente
            aumentado) contendo os dados de treinamento. As colunas
            devem ser categóricas ou inteiros.
        edges (list[tuple]): A lista de arestas (estrutura do modelo).

    Levanta:
        ValueError: Se algum nó nas arestas não existir nas colunas do df_long.

    Retorna:
        DiscreteBayesianNetwork: O modelo pgmpy ajustado (treinado).
    """
    model = DiscreteBayesianNetwork(edges)
    nodes = set(df_long.columns)
    missing = {n for e in edges for n in e} - nodes
    if missing:
        raise ValueError(f"nós nas arestas não existem no DataFrame: {missing}")

    # Ajusta as CPDs (Conditional Probability Distributions) usando MLE
    model.fit(
        df_long,
        prior_type="BDeu",
        estimator=BayesianEstimator,
        equivalent_sample_size=1,
    )
    return model


# def query_predict(model, target_var_t1, evidence_t0):
#     """
#     Usa VariableElimination para calcular P(target_var_t1 | evidence_t0)
#     evidence_t0: dict, ex: {'Metformina_0': 1, 'A1C_0': 2}
#     """
#     infer = VariableElimination(model)
#     q = infer.query(
#         variables=[target_var_t1], evidence=evidence_t0, show_progress=False
#     )
#     # q é DiscreteFactor; converter em dict
#     # retornar DataFrame com valor e prob
#     vals = q.state_names[target_var_t1]
#     probs = q.values.flatten()
#     return (
#         pd.DataFrame({"value": vals, "prob": probs})
#         .sort_values("prob", ascending=False)
#         .reset_index(drop=True)
#     )


# Proxy Approach para prever DM2
def query_predict_joint(
    model, target_vars_t1: list[str], evidence_t0: dict[str, int]
) -> pd.DataFrame:
    """
    Calcula a distribuição de probabilidade CONJUNTA P(Targets_t1 | Evidence_t0).

    Usa VariableElimination para calcular a probabilidade de todas as
    combinações das variáveis de destino (target_vars_t1) dadas
    as observações (evidence_t0).

    Argumentos:
        model (DiscreteBayesianNetwork): O modelo pgmpy treinado.
        target_vars_t1 (list[str]): Lista de variáveis de destino em t=1
            (ex: ['A1C_enc_1', 'Adesao_enc_1']).
        evidence_t0 (dict[str, int]): Dicionário de evidências (observações)
            em t=0 (ex: {'A1C_enc_0': 2}). Os valores devem ser
            os códigos inteiros (estados).

    Retorna:
        pd.DataFrame: Um DataFrame onde cada linha é uma combinação
            possível dos estados de destino, com as colunas
            correspondentes e uma coluna 'prob'. Ordenado por 'prob'
            descendente.
    """
    infer = VariableElimination(model)
    q = infer.query(variables=target_vars_t1, evidence=evidence_t0, show_progress=True)
    # 'q' é um pgmpy.factors.discrete.DiscreteFactor.
    # precisamos convertê-lo em um DataFrame legível.

    # obter todas as combinações de estados
    state_name_lists = [q.state_names[var] for var in q.variables]
    combinations = list(product(*state_name_lists))

    # criar o DataFrame a partir das combinações
    df_joint = pd.DataFrame(combinations, columns=q.variables)

    # adicionar as probabilidades
    # q.values é um array n-dimensional. flatten() o achata na
    # ordem correta correspondente ao 'product'.
    df_joint["prob"] = q.values.flatten()

    return df_joint.sort_values("prob", ascending=False).reset_index(drop=True)
