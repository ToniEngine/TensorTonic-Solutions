import numpy as np

def roc_curve(y_true, y_score):
    """
    Compute ROC curve from binary labels and scores.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # sort scores descending
    order = np.argsort(-y_score)
    y_true = y_true[order]
    y_score = y_score[order]

    # total positives & negatives
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    # initial point
    tpr = [0.0]
    fpr = [0.0]
    thresholds = [np.inf]

    tp = 0
    fp = 0

    # get all unique thresholds in descending order
    thresholds_unique = np.unique(y_score)[::-1]

    idx = 0  # pointer through sorted arrays

    for thr in thresholds_unique:
        # process all samples with this threshold
        while idx < len(y_score) and y_score[idx] == thr:
            if y_true[idx] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1

        tpr.append(tp / P)
        fpr.append(fp / N)
        thresholds.append(thr)

    return np.array(fpr), np.array(tpr), np.array(thresholds)
