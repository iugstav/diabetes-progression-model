from sklearn.isotonic import IsotonicRegression
import numpy as np


def apply_calibration(probs_val, y_true, n_classes):
    """
    Aplica calibração isotônica one-vs-rest (OvR) para cada classe.

    Este método treina um calibrador de regressão isotônica separado para
    cada classe. Para a classe 'k', ele trata o problema como binário:
    a classe 'k' é 1 (positivo) e todas as outras classes são 0 (negativo).

    Após a calibração de cada classe independentemente, as probabilidades
    resultantes podem não somar 1. Portanto, uma etapa final de
    normalização (dividindo pela soma da linha) é aplicada.

    Argumentos:
        probs_val (np.ndarray): Array de probabilidades não calibradas
            com shape (N, C), onde N é o número de amostras e C
            é o número de classes.
        y_true (np.ndarray): Array de labels verdadeiros (inteiros)
            com shape (N,).
        n_classes (int): O número de classes (C).

    Retorna:
        np.ndarray: O array de probabilidades calibradas e normalizadas,
            com shape (N, C).
    """
    calibrated = np.zeros_like(probs_val)
    for k in range(n_classes):
        ir = IsotonicRegression(out_of_bounds="clip")
        # alvo binário 1 para classe k, 0 para demais
        y_bin = (y_true == k).astype(float)
        ir.fit(probs_val[:, k], y_bin)
        calibrated[:, k] = ir.predict(probs_val[:, k])

    # normaliza para somar 1, tratando divisão por zero (linhas com soma 0)
    row_sums = calibrated.sum(axis=1, keepdims=True)
    # Evitar divisão por zero se uma linha inteira for 0
    safe_sums = np.where(row_sums == 0, 1.0, row_sums)
    calibrated /= safe_sums

    return calibrated
