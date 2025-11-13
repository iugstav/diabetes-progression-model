import pandas as pd
from typing import Optional, Any
import numpy as np


def collect_evidence_variables(
    seq_df: pd.DataFrame,
    df_aug: Optional[pd.DataFrame] = None,
    *,
    suffix_t0: str = "_enc_0",
    exclude_bases: Optional[list[str]] = None,
    med_name_candidates: Optional[list[str]] = None,
    max_vars: Optional[int] = None,
    prefer_selected: Optional[list[str]] = None,
) -> list[str]:
    """
    Seleciona e prioriza colunas do tempo t0 para serem usadas como evidência
    na inferência.

    A função aplica uma série de heurísticas para filtrar e ordenar as
    variáveis candidatas:
    1. Filtra colunas que terminam com `suffix_t0`.
    2. Remove colunas não informativas (ex: totalmente NaN ou com < 2
       valores únicos).
    3. Remove colunas cujos nomes base estão em `exclude_bases`.
    4. Prioriza colunas na ordem:
        a. `prefer_selected` (bases fornecidas manualmente).
        b. `med_name_candidates` (bases que parecem ser medicamentos).
        c. Restante das variáveis.
    5. Opcionalmente (se `df_aug` for fornecido), pode filtrar ou reordenar
       com base na cardinalidade (número de categorias) para evitar
       variáveis com muitos estados.
    6. Limita o número total de variáveis se `max_vars` for definido.

    Argumentos:
        seq_df (pd.DataFrame): DataFrame original (ex: `seq` ou `df_long`)
            de onde as colunas t0 serão lidas.
        df_aug (pd.DataFrame, opcional): DataFrame de referência (ex: o
            DataFrame de treino aumentado) usado para verificar
            cardinalidades de variáveis categóricas.
        suffix_t0 (str): O sufixo que identifica as colunas do tempo t0
            (ex: "_enc_0").
        exclude_bases (list[str], opcional): Lista de nomes base (sem sufixo)
            a serem explicitamente excluídos (ex: ['A1C_Category']).
        med_name_candidates (list[str], opcional): Lista de substrings
            (ex: ['Adesao']) usadas para identificar e priorizar
            variáveis de medicamento.
        max_vars (int, opcional): O número máximo de colunas de evidência
            a serem retornadas.
        prefer_selected (list[str], opcional): Lista de nomes base (sem sufixo)
            que devem ser incluídos e priorizados na lista final.

    Retorna:
        list[str]: Uma lista de nomes de colunas (com sufixo) prontas
            para serem usadas como evidência.
    """
    exclude_bases = set(exclude_bases or [])
    prefer_selected = prefer_selected or []

    # encontrar todas colunas t0
    cols = [c for c in seq_df.columns if c.endswith(suffix_t0)]

    # remover colunas não informativas
    useful = []
    for c in cols:
        ser = seq_df[c]
        if ser.dropna().shape[0] == 0:
            continue
        nunique = ser.dropna().nunique()
        if nunique <= 1:
            continue
        useful.append(c)

    # transformar em base names sem sufixo
    bases = [c[: -len(suffix_t0)] for c in useful]

    # aplicar exclusões
    bases = [b for b in bases if b not in exclude_bases]

    # priorizar: prefer_selected, meds, depois o resto
    meds = []
    if med_name_candidates:
        meds = [
            b for b in bases if any(s.lower() in b.lower() for s in med_name_candidates)
        ]

    preferred = []
    for b in prefer_selected:
        if b in bases and b not in preferred:
            preferred.append(b)
    for m in meds:
        if m not in preferred:
            preferred.append(m)

    rest = [b for b in bases if b not in preferred]
    final_bases = preferred + rest

    # opcional: filtrar/reordenar por cardinalidade (se df_aug fornecido)
    if df_aug is not None:
        filtered = []
        for b in final_bases:
            col = f"{b}{suffix_t0}"
            if col in df_aug.columns and pd.api.types.is_categorical_dtype(df_aug[col]):
                # heurística: limitar cardinalidade a 12 estados
                if len(df_aug[col].cat.categories) <= 12:
                    filtered.append(b)
                else:
                    # se tiver muitos estados, ainda manter, mas talvez
                    # rebaixar (aqui apenas mantém)
                    filtered.append(b)
            else:
                filtered.append(b)
        final_bases = filtered

    # aplica limite max_vars
    if max_vars:
        final_bases = final_bases[:max_vars]

    # retornar com sufixo
    return [f"{b}{suffix_t0}" for b in final_bases]


def build_evidence_from_row(
    row: pd.Series,
    evidence_cols: list[str],
    df_ref: Optional[pd.DataFrame] = None,
    *,
    fallback_mode: int = 0,
) -> dict[str, Any]:
    """
    Constrói um dicionário de evidência (ex: {'A1C_enc_0': 2}) a partir de
    uma linha (pd.Series) de dados.

    A função lida com a complexidade de mapear valores da linha (que
    podem ser labels, ex: 'Alto', ou códigos inteiros, ex: 2) para os
    códigos inteiros (estados) que o modelo pgmpy espera.

    Argumentos:
        row (pd.Series): A linha de dados (ex: `df_test.iloc[i]`)
            contendo os valores observados.
        evidence_cols (list[str]): A lista de colunas (com sufixo)
            que devem ser extraídas da linha para compor a evidência.
        df_ref (pd.DataFrame, opcional): O DataFrame de referência (ex:
            `df_aug` ou `df_long`) que contém as definições de
            categorias (.cat.categories) usadas no treinamento do modelo.
            Essencial para mapear labels (strings) para códigos (int).
        fallback_mode (int): O valor inteiro (código/estado) a ser usado
            como fallback se um valor não puder ser mapeado ou
            estiver ausente (NaN). Geralmente 0 (a moda ou
            primeira categoria).

    Retorna:
        dict[str, Any]: O dicionário de evidência pronto para ser
            passado para `infer.query()`. Os valores são sempre
            inteiros (códigos de estado).
    """
    evidence = {}
    for col in evidence_cols:
        if col not in row.index:
            continue
        val = row[col]

        # ignorar valores ausentes (NaN)
        if pd.isna(val):
            continue

        # Mapeamento via df_ref (o método mais robusto)
        if (
            df_ref is not None
            and col in df_ref.columns
            and pd.api.types.is_categorical_dtype(df_ref[col])
        ):
            cats = list(df_ref[col].cat.categories)
            try:
                # se 'val' já for um código int válido (0 <= val < K)
                if isinstance(val, (int, np.integer)) and 0 <= int(val) < len(cats):
                    evidence[col] = int(val)
                    continue
            except Exception:
                pass

            try:
                # se 'val' for um label (ex: 'Alto') presente nas categorias
                idx = cats.index(val)
                evidence[col] = int(idx)
                continue
            except Exception:
                # se 'val' for uma string numérica (ex: "2")
                try:
                    evidence[col] = int(val)
                    continue
                except Exception:
                    # fallback: usar a moda (código 0) do df_ref
                    mode_code = (
                        int(df_ref[col].cat.codes.mode().iloc[0])
                        if not df_ref[col].cat.codes.mode().empty
                        else int(fallback_mode)
                    )
                    evidence[col] = mode_code
                    continue

        # se df_ref não estiver disponível ou a coluna não estiver lá
        # Tentar usar o tipo da própria linha
        try:
            if pd.api.types.is_categorical_dtype(row[col]):
                evidence[col] = int(
                    row[col].cat.codes
                )  # Obsoleto se row[col] é só o valor
                continue
        except Exception:
            pass

        # se 'val' for um inteiro simples
        if isinstance(val, (int, np.integer)):
            evidence[col] = int(val)
            continue

        # se 'val' for uma string que representa um dígito
        try:
            evidence[col] = int(val)
            continue
        except Exception:
            pass

        # último fallback: usar o modo de fallback
        evidence[col] = int(fallback_mode)

    return evidence
