import numpy as np
import pandas as pd
import scipy as sp
from scipy.spatial import distance
from scipy.spatial.distance import pdist, squareform
from scipy.stats import expon, gaussian_kde
from sklearn.neighbors import KNeighborsClassifier


def knn_predict(data_train, label_train, data_test, k=10):
    """
Parameters:

    X_train:      ks profile matrix of  n * p, where n = number of wells, p = number of features.
    y_train:      vector of n dimension, compound category label in each well.

    X_test:       ks profile matrix to predict compound labels.

    k:            number of nearest neighbors to consider.

Outputs:

    combined:     matrix in data_test sample number * 2, where each row represent label predicted and confidence score.


    """

    predictor = KNeighborsClassifier(n_neighbors=k)

    predictor.fit(data_train, label_train)
    label_test = predictor.predict(data_test)
    prob_test = predictor.predict_proba(data_test)

    combined = pd.DataFrame({'label': label_test, 'score': np.max(prob_test, axis=1)}, index=data_test.index)

    return combined


def knn_predict_comparison(
    z_ref,
    label_ref,
    z_predict,
    X_raw,
    y_raw,
    query_specs,
    reverse_map=None,
    output_path="knn_prediction.csv",
    meta_cols=3,
    k=10,
):
    combined_scores = []

    z_ref_df = pd.DataFrame(z_ref)
    label_ref_series = pd.Series(label_ref)

    for spec in query_specs:
        source = spec["source"]
        clipn_key = spec["clipn_key"]
        raw_key = spec.get("raw_key", None)
        query_data = spec["query_data"]
        query_meta = spec["query_meta"]

        if isinstance(query_data, pd.DataFrame):
            query_data_df = query_data.reset_index(drop=True)
        else:
            query_data_df = pd.DataFrame(query_data)

        z_query_df = pd.DataFrame(z_predict[clipn_key]).reset_index(drop=True)
        if len(z_query_df) != len(query_data_df) or len(z_query_df) != len(query_meta):
            raise ValueError(
                f"{source}: z_predict, query_data, and query_meta must have the same number of rows "
                f"({len(z_query_df)}, {len(query_data_df)}, {len(query_meta)})."
            )

        score_clipn = knn_predict(
            z_ref_df,
            label_ref_series,
            z_query_df,
            k=k,
        )

        score_clipn.columns = ["label", "confidence"]
        raw_missing_reason = pd.NA
        if raw_key is None or raw_key not in X_raw or raw_key not in y_raw:
            qdim = query_data_df.shape[1]
            candidates = [k for k, x in X_raw.items() if x.shape[1] == qdim and k in y_raw]
            raw_key = candidates[0] if candidates else None
            if raw_key is None:
                raw_missing_reason = f"No raw reference dataset has {qdim} features."

        if raw_key is None or raw_key not in X_raw or raw_key not in y_raw:
            score_raw = pd.DataFrame(
                {
                    "raw_label": [pd.NA] * len(score_clipn),
                    "raw_confidence": [pd.NA] * len(score_clipn),
                }
            )
        else:
            raw_train = pd.DataFrame(X_raw[raw_key])
            if len(raw_train) != len(pd.Series(y_raw[raw_key])):
                raise ValueError(
                    f"{source}: X_raw[{raw_key}] and y_raw[{raw_key}] must have the same number of rows."
                )
            if raw_train.shape[1] != query_data_df.shape[1]:
                raw_missing_reason = (
                    f"Raw reference dataset {raw_key} has {raw_train.shape[1]} features, "
                    f"but query_data has {query_data_df.shape[1]} features."
                )
                score_raw = pd.DataFrame(
                    {
                        "raw_label": [pd.NA] * len(score_clipn),
                        "raw_confidence": [pd.NA] * len(score_clipn),
                    }
                )
            else:
                score_raw = knn_predict(
                    raw_train,
                    pd.Series(y_raw[raw_key]),
                    query_data_df,
                    k=k,
                )
                score_raw.columns = ["raw_label", "raw_confidence"]

        if reverse_map is not None:
            score_clipn["label_name"] = pd.to_numeric(score_clipn["label"], errors="coerce").astype("Int64").map(reverse_map)
            if "raw_label" in score_raw.columns:
                score_raw["raw_label_name"] = pd.to_numeric(score_raw["raw_label"], errors="coerce").astype("Int64").map(reverse_map)

        merged_score = pd.concat(
            [score_clipn.reset_index(drop=True), score_raw.reset_index(drop=True)],
            axis=1,
        )
        merged_score = pd.concat(
            [
                merged_score,
                query_meta.iloc[:, :meta_cols].reset_index(drop=True),
            ],
            axis=1,
        )
        merged_score["source"] = source
        merged_score["raw_reference_key"] = raw_key if raw_key is not None else pd.NA
        merged_score["raw_missing_reason"] = raw_missing_reason
        if reverse_map is not None:
            preferred_cols = [
                "label",
                "confidence",
                "raw_label",
                "raw_confidence",
                "label_name",
                "raw_label_name",
            ]
            preferred_cols += [c for c in merged_score.columns if c not in preferred_cols]
            merged_score = merged_score[preferred_cols]
        combined_scores.append(merged_score)

    combined_score = pd.concat(combined_scores, axis=0, ignore_index=True)

    if output_path is not None:
        combined_score.to_csv(output_path, index=False)

    return combined_score


def get_confidence(xq, data_ref, G_ref):
    G, GN = np.unique(G_ref, return_inverse=True)

    Dis_train = squareform(pdist(data_ref, metric='euclidean'))  # distance matrix of training data
    Dis_train[Dis_train == 0] = np.nan
    min_dis_train = np.zeros((Dis_train.shape[0], len(G)))  # shortest distance to each class
    for g in G:
        if np.sum(G_ref == g) > 0:  # This class has at least one member
            min_dis_train[:, g] = np.nanmin(Dis_train[:, G_ref == g], axis=1)
        else:
            min_dis_train[:, g] = np.nan

    label_mat = (np.transpose(np.repeat(np.expand_dims(G_ref, axis=0), len(G), axis=0))
                 == np.repeat(np.arange(len(G)).reshape(1, -1), len(G_ref), axis=0))
    nd_r1 = min_dis_train[label_mat]  # nearest distance to the same class
    nd_r1 = nd_r1[~np.isnan(nd_r1)]
    nd_r2 = min_dis_train[~label_mat]  # nearest to different class
    nd_r2 = nd_r2[~np.isnan(nd_r2)]

    pd_r1 = expon.fit(nd_r1)[0]
    pd_r2 = gaussian_kde(nd_r2)

    pr1 = np.sum(label_mat) / np.prod(label_mat.shape)  # Pr(Rx=1)
    prD_r1 = expon.pdf(np.squeeze(xq), *expon.fit(nd_r1))  # Pr(D | Rx=1)
    prD_r2 = pd_r2.evaluate(np.squeeze(xq))  # Pr(D | Rx=-1)

    y = prD_r1 * pr1 / (prD_r1 * pr1 + prD_r2 * (1 - pr1))
    y[np.isnan(y)] = 0
    y[(prD_r1 < 1e-6) & (prD_r2 < prD_r1)] = 0

    return y


# def get_confidence(xq, data_ref, G_ref):
#     """Calculates the confidence level, Pr(Rx=1 | D), for query distances.
#
#     Args:
#       xq: A vector of query distances.
#       data_ref: Reference data points.
#       G_ref: Group labels for reference data points.
#
#     Returns:
#       A vector of confidence values for each query distance.
#     """
#
#     # Group reference data by label
#     unique_labels, label_counts = np.unique(G_ref, return_counts=True)
#
#     # Get distances to same and different class neighbors
#     neighbors = NearestNeighbors(n_neighbors=1).fit(data_ref)
#     same_class_distances, _ = neighbors.kneighbors(data_ref)
#     different_class_distances, _ = neighbors.kneighbors(data_ref[~G_ref])
#
#     # Filter out invalid distances
#     same_class_distances = same_class_distances[G_ref]
#     different_class_distances = different_class_distances[~G_ref]
#
#     # Fit probability density functions
#     pd_same_class = expon.fit(same_class_distances.flatten())
#     pd_different_class = KernelDensity(kernel='gaussian').fit(different_class_distances.flatten())
#
#     # Calculate prior probability and conditional probabilities
#     prior_same_class = label_counts[0] / len(G_ref)
#     conditional_same_class = pd_same_class.pdf(xq)
#     conditional_different_class = pd_different_class.evaluate(xq)
#
#     # Calculate confidence using Bayes' theorem
#     confidence = conditional_same_class * prior_same_class / (
#             conditional_same_class * prior_same_class +
#             conditional_different_class * (1 - prior_same_class))
#
#     # Set confidence to 0 for invalid cases
#     confidence[np.isnan(confidence)] = 0
#     confidence[conditional_same_class < 1e-6 & conditional_different_class < conditional_same_class] = 0
#
#     return confidence


def oracl_predict(data_train, label_train, data_test, classifier='kNN'):
    """
    Parameters:

      X_train:      ks profile matrix of  n * p, where n = number of wells, p = number of features.
      y_train:      vector of n dimension, compound category label in each well.
      X_test:       ks profile matrix to predict compound labels.
      is_LDA:       if True, perform LDA transformation to data_train and data_test
      classifier:   classifier used in cross validation, support two key words
                    1) "kNN": k-nearest neighbor classifier, default setting;
                    2) "SVM": supporting vector machine.

    Outputs:

      confidence_score:  label predicted for data_test samples (column 1) and confidence score (column 2).
      score_all:        matrix in data_test sample number * unique class number, where each entry represent confidence score.
    """
    # map string labels to numeric labels
    label_mapping = dict(zip(label_train.unique(), np.arange(len(label_train.unique()))))
    label_mapping_r = dict(zip(np.arange(len(label_train.unique())), label_train.unique()))

    label_train_mapped = label_train.replace(label_mapping)

    data_test_index = data_test.index

    # 1. LDA transformation
    # we transformed feature space and reduced dimensionality to maximally separate our reference drug classes from
    # one another. Linear discriminant analysis (LDA)
    # if is_LDA:
    #     clf = LinearDiscriminantAnalysis()
    #     clf.fit(data_train, label_train_mapped)
    #     data_train = clf.transform(data_train)
    #     data_test = clf.transform(data_test)

    # 2. assign unknown drugs to nearest drug classes

    predictor = KNeighborsClassifier(n_neighbors=1, metric='euclidean')

    predictor.fit(data_train, label_train_mapped)
    label_test_mapped = predictor.predict(data_test)
    test_distance, _ = predictor.kneighbors(data_test, n_neighbors=1)

    # map back to compound labels
    label_test = pd.Series(data=label_test_mapped).replace(label_mapping_r)

    # 3. Calculate confidence score

    conf_score = get_confidence(test_distance, data_train.values, label_train_mapped.values)

    confidence_score = pd.DataFrame(data={'label': label_test.values,
                                          'score': conf_score}, index=data_test_index)

    return confidence_score


# def oracl_predict(data_train, label_train, data_test, classifier='kNN'):
#     """
#     Parameters:
#
#       X_train:      ks profile matrix of  n * p, where n = number of wells, p = number of features.
#       y_train:      vector of n dimension, compound category label in each well.
#       X_test:       ks profile matrix to predict compound labels.
#       is_LDA:       if True, perform LDA transformation to data_train and data_test
#       classifier:   classifier used in cross validation, support two key words
#                     1) "kNN": k-nearest neighbor classifier, default setting;
#                     2) "SVM": supporting vector machine.
#
#     Outputs:
#
#       confidence_score:  label predicted for data_test samples (column 1) and confidence score (column 2).
#       score_all:        matrix in data_test sample number * unique class number, where each entry represent confidence score.
#     """
#     # map string labels to numeric labels
#     label_mapping = dict(zip(label_train.unique(), np.arange(len(label_train.unique()))))
#     label_mapping_r = dict(zip(np.arange(len(label_train.unique())), label_train.unique()))
#
#     label_train_mapped = label_train.replace(label_mapping)
#
#     data_test_index = data_test.index
#
#     # 1. LDA transformation
#     # we transformed feature space and reduced dimensionality to maximally separate our reference drug classes from
#     # one another. Linear discriminant analysis (LDA)
#     # if is_LDA:
#     #     clf = LinearDiscriminantAnalysis()
#     #     clf.fit(data_train, label_train_mapped)
#     #     data_train = clf.transform(data_train)
#     #     data_test = clf.transform(data_test)
#
#     # 2. assign unknown drugs to nearest drug classes
#     if classifier == 'kNN':
#         predictor = KNeighborsClassifier(n_neighbors=10)
#     elif classifier == 'SVM':
#         predictor = svm.SVC()
#     else:
#         print('Wrong classifier assigned, use default kNN classifier.')
#         predictor = KNeighborsClassifier()
#
#     predictor.fit(data_train, label_train_mapped)
#     label_test_mapped = predictor.predict(data_test)
#
#     # map back to compound labels
#     label_test = pd.Series(data=label_test_mapped).replace(label_mapping_r)
#
#     # 3. Calculate confidence score
#     label_unique = label_train.unique()
#     distance = np.zeros([data_test.shape[0], label_unique.size])  # data_test sample * unique label number
#
#     for label_i in np.arange(label_unique.size):
#         label_data = data_train[label_train == label_unique[label_i]]
#         distance[:, label_i] = euclidean(data_test, label_data)
#
#     distance_pd = pd.DataFrame(data=distance, columns=label_unique, index=data_test_index)
#     score = distance_pd.div(distance_pd.sum(axis=1), axis=0)
#
#     score_label = [score.iloc[i, :][label_test[i]] for i in range(label_test.size)]
#
#     confidence_score = pd.DataFrame(data={'label': label_test.values,
#                                           'score': score_label}, index=data_test_index)
#
#     return confidence_score, score


def euclidean(x, y):
    distances = distance.cdist(x, np.mean(y.values, axis=0, keepdims=True), 'euclidean')
    return np.squeeze(distances)


def mahalanobis(x=None, data=None, cov=None):
    """Compute the Mahalanobis Distance between each row of x and the data
    x    : vector or matrix of data with, say, p columns.
    data : ndarray of the distribution from which Mahalanobis distance of each observation of x is to be computed.
    cov  : covariance matrix (p x p) of the distribution. If None, will be computed from data.
    """
    x_minus_mu = x - np.mean(data)
    if not cov:
        cov = np.cov(data.T)
    inv_covmat = sp.linalg.inv(cov)
    left_term = np.dot(x_minus_mu, inv_covmat)
    mahal = np.dot(left_term, x_minus_mu.T)
    return mahal.diagonal()
