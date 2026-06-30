import os
import zipfile
import urllib.request
from pathlib import Path
import umap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold


def gen_color(cmap="tab10", n=10):
    # Get the "tab10" colormap
    cmap = plt.get_cmap(cmap)

    colors = [cmap(i / (n - 1)) for i in range(n)]
    return colors


def recall_k(Z_train, Z_test, y_train, y_test, k=[1, 5, 10, 20, 50]):
    """
    Calculate recall@k for the given latent space and labels.
    Z_train: A dictionary of latent spaces for training datasets.
    Z_test: A dictionary of latent spaces for testing datasets.

    """

    Z_train_mat = np.array([])
    y_train_vec = np.array([])
    Z_test_mat = np.array([])
    y_test_vec = np.array([])

    for id in Z_train.keys():
        Z_train_mat = (
            np.vstack((Z_train_mat, Z_train[id])) if Z_train_mat.size else Z_train[id]
        )
        y_train_vec = np.concatenate((y_train_vec, y_train[id]))

    for id in Z_test.keys():
        Z_test_mat = (
            np.vstack((Z_test_mat, Z_test[id])) if Z_test_mat.size else Z_test[id]
        )
        y_test_vec = np.concatenate((y_test_vec, y_test[id]))

    # Calculate using inner product
    sim = Z_test_mat @ Z_train_mat.T

    rank = np.argsort(-sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    compare = label_rank == y_test_vec[:, np.newaxis]
    recall = np.zeros(len(k))

    for i in range(len(k)):
        recall[i] = np.any(compare[:, : k[i]], axis=1).sum() / compare.shape[0]
    return recall


def recall_k_flex(Z_train, Z_test, y_train, y_test, k=[1, 5, 10, 20, 50]):
    Z_train_mat = np.array([])
    y_train_vec = np.array([])
    Z_test_mat = np.array([])
    y_test_vec = np.array([])

    for id in Z_train.keys():
        Z_train_mat = (
            np.vstack((Z_train_mat, Z_train[id])) if Z_train_mat.size else Z_train[id]
        )
        y_train_vec = np.concatenate((y_train_vec, y_train[id]))

    for id in Z_test.keys():
        Z_test_mat = (
            np.vstack((Z_test_mat, Z_test[id])) if Z_test_mat.size else Z_test[id]
        )
        y_test_vec = np.concatenate((y_test_vec, y_test[id]))

    # Calculate using inner product
    sim = Z_test_mat @ Z_train_mat.T

    rank = np.argsort(-sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    compare = (
        (label_rank == y_test_vec[:, np.newaxis])
        + (label_rank == (y_test_vec[:, np.newaxis] + 1))
        + (label_rank == (y_test_vec[:, np.newaxis] - 1))
    )
    recall = np.zeros(len(k))

    for i in range(len(k)):
        recall[i] = np.any(compare[:, : k[i]], axis=1).sum() / compare.shape[0]
    return recall


def recall_k_flex_reconstruct(
    Z_train_mat, Z_test_mat, y_train_vec, y_test_vec, k=[1, 5, 10, 20, 50]
):
    # Calculate using inner product
    sim = Z_test_mat @ Z_train_mat.T

    rank = np.argsort(-sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    compare = (
        (label_rank == y_test_vec[:, np.newaxis])
        + (label_rank == (y_test_vec[:, np.newaxis] + 1))
        + (label_rank == (y_test_vec[:, np.newaxis] - 1))
    )
    recall = np.zeros(len(k))

    for i in range(len(k)):
        recall[i] = np.any(compare[:, : k[i]], axis=1).sum() / compare.shape[0]
    return recall


def confusion_matrix(Z_train, y_train, Z_test, y_test):
    Z_train_mat, y_train_vec, ID_train = dict_to_array(Z_train, y_train)
    Z_test_mat, y_test_vec, ID_test = dict_to_array(Z_test, y_test)

    # Calculate using inner product
    sim = Z_test_mat @ Z_train_mat.T

    rank = np.argsort(-sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    top_1_label = label_rank[:, 0]

    conf_mat = np.zeros([10, 10])
    for i in range(10):
        select_top = top_1_label[y_test_vec == i]
        conf_mat[i, :] = (
            np.bincount(select_top.astype(int), minlength=10) / select_top.size
        )

    return conf_mat


def confusion_matrix_eud(Z_train, y_train, Z_test, y_test):
    Z_train_mat, y_train_vec, ID_train = dict_to_array(Z_train, y_train)
    Z_test_mat, y_test_vec, ID_test = dict_to_array(Z_test, y_test)

    # Calculate using inner product
    sim = pairwise_distances(Z_test_mat, Z_train_mat, metric="euclidean")

    rank = np.argsort(sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    top_1_label = label_rank[:, 0]

    conf_mat = np.zeros([10, 10])
    for i in range(10):
        select_top = top_1_label[y_test_vec == i]
        conf_mat[i, :] = (
            np.bincount(select_top.astype(int), minlength=10) / select_top.size
        )

    return conf_mat


def recall_k_by_category(Z_train, Z_test, y_train, y_test, k=[1, 5, 10, 20, 50]):
    Z_train_mat = np.array([])
    y_train_vec = np.array([])
    Z_test_mat = np.array([])
    y_test_vec = np.array([])

    for id in Z_train.keys():
        Z_train_mat = (
            np.vstack((Z_train_mat, Z_train[id])) if Z_train_mat.size else Z_train[id]
        )
        y_train_vec = np.concatenate((y_train_vec, y_train[id]))

    for id in Z_test.keys():
        Z_test_mat = (
            np.vstack((Z_test_mat, Z_test[id])) if Z_test_mat.size else Z_test[id]
        )
        y_test_vec = np.concatenate((y_test_vec, y_test[id]))

    # Calculate using inner product
    sim = Z_test_mat @ Z_train_mat.T

    rank = np.argsort(-sim, axis=1)  # Enable descending ordering
    label_mat_train = np.vstack([y_train_vec] * Z_test_mat.shape[0])
    label_rank = np.take_along_axis(label_mat_train, rank, axis=1)

    compare = label_rank == y_test_vec[:, np.newaxis]
    recall = pd.DataFrame(index=k, columns=np.unique(y_test_vec))

    for i in k:
        for j in np.unique(y_test_vec):
            recall.loc[i, j] = (
                np.any(compare[y_test_vec == j, :i], axis=1).sum()
                / (y_test_vec == j).sum()
            )

    return recall


def linear_classifier_f1(X_train: dict, y_train: dict, X_test: dict, y_test: dict):
    train_keys = list(X_train.keys())

    combined_X_train = np.empty((0, X_train[train_keys[0]].shape[1]))
    combine_y_train = np.array([])

    for i in train_keys:
        combined_X_train = np.concatenate([combined_X_train, X_train[i]], axis=0)
        combine_y_train = np.concatenate([combine_y_train, y_train[i]], axis=0)

    test_keys = list(X_test.keys())

    combined_X_test = np.empty((0, X_test[test_keys[0]].shape[1]))
    combine_y_test = np.array([])

    for i in test_keys:
        combined_X_test = np.concatenate([combined_X_test, X_test[i]], axis=0)
        combine_y_test = np.concatenate([combine_y_test, y_test[i]], axis=0)

    # Create a logistic regression classifier
    clf = LogisticRegression(solver="liblinear", multi_class="auto")

    clf.fit(combined_X_train, combine_y_train)
    y_pred = clf.predict(combined_X_test)
    f1 = f1_score(combine_y_test, y_pred, average="macro")

    return f1


def linear_classifier_f1_by_category(
    X_train: dict, y_train: dict, X_test: dict, y_test: dict
):
    train_keys = list(X_train.keys())

    combined_X_train = np.empty((0, X_train[train_keys[0]].shape[1]))
    combine_y_train = np.array([])

    for i in train_keys:
        combined_X_train = np.concatenate([combined_X_train, X_train[i]], axis=0)
        combine_y_train = np.concatenate([combine_y_train, y_train[i]], axis=0)

    test_keys = list(X_test.keys())

    combined_X_test = np.empty((0, X_test[test_keys[0]].shape[1]))
    combine_y_test = np.array([])

    for i in test_keys:
        combined_X_test = np.concatenate([combined_X_test, X_test[i]], axis=0)
        combine_y_test = np.concatenate([combine_y_test, y_test[i]], axis=0)

    # Create a logistic regression classifier
    clf = LogisticRegression(solver="liblinear", multi_class="auto")

    clf.fit(combined_X_train, combine_y_train)
    y_pred = clf.predict(combined_X_test)
    f1 = f1_score(combine_y_test, y_pred, average=None)

    return f1


def umap_scatter(Z: dict, y: dict):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    dataset_n = len(np.unique(combine_dataID))
    label_n = len(np.unique(combine_label))

    colors = gen_color(cmap="tab10", n=label_n)

    color_mapping = dict(zip(range(label_n), colors))

    colors = gen_color(cmap="Accent", n=dataset_n)

    new_color_mapping = dict(zip(range(dataset_n), colors))

    embed = umap.UMAP().fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # First plot
    for label in plot_pd.label.unique():
        ax1.scatter(
            plot_pd[plot_pd.label == label]["umap-1"],
            plot_pd[plot_pd.label == label]["umap-2"],
            c=color_mapping[int(label)],
            s=0.5,
        )
    #
    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2', hue='label',
    #                 s=1, ax=ax1, legend=False)
    ax1.axis("square")
    ax1.set_title("Color by labels")

    # Second plot
    for label in plot_pd.dataset.unique():
        ax2.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=0.5,
        )

    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2',
    #                 hue='dataset', cmap='Dark2', s=1, ax=ax2, legend=False)
    ax2.axis("square")
    ax2.set_title("Color by datasets")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def pca_scatter(Z: dict, y: dict):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    colors = gen_color(cmap="tab10", n=10)

    color_mapping = dict(zip(range(10), colors))

    colors = gen_color(cmap="Accent", n=10)

    new_color_mapping = dict(zip(range(10), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)
    pca = PCA(n_components=2)
    embed = pca.fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # First plot
    for label in plot_pd.label.unique():
        ax1.scatter(
            plot_pd[plot_pd.label == label]["umap-1"],
            plot_pd[plot_pd.label == label]["umap-2"],
            c=color_mapping[int(label)],
            s=0.5,
        )
    #
    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2', hue='label',
    #                 s=1, ax=ax1, legend=False)
    # ax1.axis('square')
    ax1.set_title("Color by labels")

    # Second plot
    for label in plot_pd.dataset.unique():
        ax2.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=0.5,
        )

    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2',
    #                 hue='dataset', cmap='Dark2', s=1, ax=ax2, legend=False)
    # ax2.axis('square')
    ax2.set_title("Color by datasets")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def umap_scatter_highlight(Z: dict, y: dict, select_label):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    colors = gen_color(cmap="tab10", n=10)

    color_mapping = dict(zip(range(10), colors))

    colors = gen_color(cmap="Accent", n=8)

    new_color_mapping = dict(zip(range(8), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    embed = umap.UMAP().fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # First plot
    for label in plot_pd.label.unique():
        ax1.scatter(
            plot_pd[plot_pd.label == label]["umap-1"],
            plot_pd[plot_pd.label == label]["umap-2"],
            c=color_mapping[int(label)],
            s=0.5,
        )
    ax1.scatter(
        plot_pd[plot_pd.label == select_label]["umap-1"],
        plot_pd[plot_pd.label == select_label]["umap-2"],
        c="k",
        s=2,
        marker="^",
    )
    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2', hue='label',
    #                 s=1, ax=ax1, legend=False)
    ax1.axis("square")
    ax1.set_title("Color by labels")

    # Second plot
    for label in plot_pd.dataset.unique():
        ax2.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=0.5,
        )
    # ax2.scatter(plot_pd[plot_pd.dataset == select_label]['umap-1'],
    #             plot_pd[plot_pd.dataset == select_label]['umap-2'],
    #             c=new_color_mapping[int(select_label)], s=2, marker='^', edgecolors='w', linewidths=0.1)
    # sns.scatterplot(data=plot_pd, x='umap-1', y='umap-2',
    #                 hue='dataset', cmap='Dark2', s=1, ax=ax2, legend=False)
    ax2.axis("square")
    ax2.set_title("Color by datasets")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def umap_scatter_save(Z: dict, y: dict, path: str):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    colors = gen_color(cmap="tab10", n=10)

    color_mapping = dict(zip(range(10), colors))

    colors = gen_color(cmap="Accent", n=8)

    new_color_mapping = dict(zip(range(8), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    embed = umap.UMAP().fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    plt.figure(figsize=(5, 5))

    kf = KFold(n_splits=20)
    for train_index, test_index in kf.split(plot_pd):
        plot_pd_sub = plot_pd.iloc[test_index]
        # First plot
        for label in plot_pd_sub.label.unique():
            plt.scatter(
                plot_pd_sub[plot_pd_sub.label == label]["umap-1"],
                plot_pd_sub[plot_pd_sub.label == label]["umap-2"],
                c=color_mapping[int(label)],
                s=0.2,
            )
    plt.axis("square")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path + "_labels.png", dpi=300)
    # ax1.set_title('Color by labels')

    # Second plot
    plt.figure(figsize=(5, 5))
    kf = KFold(n_splits=20)
    for train_index, test_index in kf.split(plot_pd):
        plot_pd_sub = plot_pd.iloc[test_index]
        # First plot
        for label in plot_pd_sub.dataset.unique():
            plt.scatter(
                plot_pd_sub[plot_pd_sub.dataset == label]["umap-1"],
                plot_pd_sub[plot_pd_sub.dataset == label]["umap-2"],
                c=new_color_mapping[int(label)],
                s=0.2,
            )

    plt.axis("square")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path + "_datasets.png", dpi=300)


def umap_scatter_save_highlight(Z: dict, y: dict, path: str, label_highlight):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    colors = gen_color(cmap="tab10", n=10)

    color_mapping = dict(zip(range(10), colors))

    colors = gen_color(cmap="Accent", n=8)

    new_color_mapping = dict(zip(range(8), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    embed = umap.UMAP().fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    plt.figure(figsize=(5, 5))

    kf = KFold(n_splits=20)
    for train_index, test_index in kf.split(plot_pd):
        plot_pd_sub = plot_pd.iloc[test_index]
        # First plot
        for label in plot_pd_sub.label.unique():
            plt.scatter(
                plot_pd_sub[plot_pd_sub.label == label]["umap-1"],
                plot_pd_sub[plot_pd_sub.label == label]["umap-2"],
                c=color_mapping[int(label)],
                s=0.2,
            )
    plt.scatter(
        plot_pd[plot_pd.label == label_highlight]["umap-1"],
        plot_pd[plot_pd.label == label_highlight]["umap-2"],
        c="k",
        s=2,
        marker="^",
    )
    plt.axis("square")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path + "_labels.png", dpi=300)
    # ax1.set_title('Color by labels')

    # Second plot
    plt.figure(figsize=(5, 5))
    for label in plot_pd.dataset.unique():
        plt.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=0.5,
        )

    plt.axis("square")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path + "_datasets.png", dpi=300)


def label_freq(Z, y, n=100):
    nbrs = NearestNeighbors(n_neighbors=n + 1, algorithm="ball_tree").fit(Z)
    distances, indices = nbrs.kneighbors(Z)
    nn_labels = y[indices[:, 1:]]

    label_freq = np.zeros((len(y), len(np.unique(y))))

    for i in range(len(np.unique(y))):
        label_freq[:, i] = np.sum(nn_labels == i, axis=1)

    label_freq = label_freq / n

    # entropy=np.sum(-label_freq*np.log(label_freq),axis=1)

    return label_freq


def dict_to_array(Z: dict, y: dict):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )

    return combined_Z, combine_label, combine_dataID


def construct_null_label_distribution(y, id):
    label_observe = np.zeros((len(np.unique(y)), len(np.unique(id))))  # label x dataset

    for i in range(len(np.unique(y))):
        id_select = id[y == i]
        unique, counts = np.unique(id_select, return_counts=True)

        label_observe[i, unique.astype(int)] = counts

    label_observe = label_observe / label_observe.sum(axis=1, keepdims=True)

    y_id_map = label_observe[y.astype(int), :]
    return y_id_map


# def construct_null_label_distribution_hypoxia(y, id):
#     label_observe = np.zeros((len(np.unique(y)), len(np.unique(id))))  # label x dataset
#     for i in range(len(np.unique(y))):
#         id_select = id[y == i]
#         label_observe[i, np.unique(id_select).astype(int)] = 1
#
#     label_observe = label_observe / label_observe.sum(axis=1, keepdims=True)
#
#     y_id_map = label_observe[y.astype(int), :]
#     return y_id_map


def umap_scatter_train_test(Z: dict, y: dict, Z_test: dict, y_test: dict):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    id = list(Z_test.keys())

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z_test[i]], axis=0)
        combine_label = np.concatenate([combine_label, y_test[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y_test[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["test"] * np.size(y_test[i])], axis=0)

    embed = umap.UMAP().fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label.astype(str),
            "dataset": combine_dataID.astype(str),
            "train": train_ID,
        }
    )

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9, 3))

    # First plot
    sns.scatterplot(
        data=plot_pd,
        x="umap-1",
        y="umap-2",
        hue="label",
        cmap="tab10",
        s=1,
        ax=ax1,
        legend=False,
    )
    ax1.axis("square")
    ax1.set_title("Color by labels")

    # Second plot
    sns.scatterplot(
        data=plot_pd,
        x="umap-1",
        y="umap-2",
        hue="dataset",
        cmap="Dark2",
        s=1,
        ax=ax2,
        legend=False,
    )
    ax2.axis("square")
    ax2.set_title("Color by datasets")

    # Third plot
    sns.scatterplot(
        data=plot_pd,
        x="umap-1",
        y="umap-2",
        hue="train",
        cmap="Dark2",
        s=1,
        ax=ax3,
        legend=False,
    )
    ax3.axis("square")
    ax3.set_title("Color by train/test")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def pca_scatter_train_test(Z: dict, y: dict, Z_test: dict, y_test: dict):
    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    id = list(Z_test.keys())

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z_test[i]], axis=0)
        combine_label = np.concatenate([combine_label, y_test[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y_test[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["test"] * np.size(y_test[i])], axis=0)
    pc = PCA(n_components=2)
    embed = pc.fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "PC-1": embed[:, 0],
            "PC-2": embed[:, 1],
            "label": combine_label.astype(str),
            "dataset": combine_dataID.astype(str),
            "train": train_ID,
        }
    )

    colors = gen_color(cmap="tab10", n=10)

    color_mapping = dict(zip(range(10), colors))

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9, 3))

    # First plot
    sns.scatterplot(
        data=plot_pd,
        x="PC-1",
        y="PC-2",
        hue="label",
        hue_order=np.sort(plot_pd.label.unique()),
        cmap="tab10",
        s=1,
        ax=ax1,
        legend=False,
    )
    ax1.axis("square")
    ax1.set_title("Color by labels")

    # Second plot
    sns.scatterplot(
        data=plot_pd,
        x="PC-1",
        y="PC-2",
        hue="dataset",
        cmap="Dark2",
        s=1,
        ax=ax2,
        legend=False,
    )
    ax2.axis("square")
    ax2.set_title("Color by datasets")

    # Third plot
    sns.scatterplot(
        data=plot_pd,
        x="PC-1",
        y="PC-2",
        hue="train",
        cmap="Dark2",
        s=1,
        ax=ax3,
        legend=False,
    )
    ax3.axis("square")
    ax3.set_title("Color by train/test")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def pca_scatter_hypoxia(Z: dict, y: dict):
    label_mapping = dict(
        zip(
            [
                "Normoxia",
                "Hypoxia_6h",
                "Hypoxia_24h",
                "Hypoxia_48h",
                "Hypoxia_72h",
                "Hypoxia_6d",
                "Hypoxia_10d",
            ],
            range(7),
        )
    )

    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    color_1 = gen_color(cmap="winter_r", n=6)
    color_2 = gen_color(cmap="Greys", n=3)
    colors = [color_2[1]] + color_1[:3] + ["#00a6fb", "#0466c8", "#03045e"]

    color_mapping = dict(zip(range(10), colors))

    colors = gen_color(cmap="Accent", n=6)

    new_color_mapping = dict(zip(range(10), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)
    pca = PCA(n_components=2)
    embed = pca.fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # First plot
    for label in plot_pd.label.unique():
        ax1.scatter(
            plot_pd[plot_pd.label == label]["umap-1"],
            plot_pd[plot_pd.label == label]["umap-2"],
            c=color_mapping[int(label)],
            s=0.5,
        )

    ax1.axis("square")
    ax1.set_title("Color by labels")

    # Second plot
    for label in plot_pd.dataset.unique():
        ax2.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=0.5,
        )

    ax2.axis("square")
    ax2.set_title("Color by datasets")

    # Adjust space between plots
    plt.subplots_adjust(wspace=0.3)

    plt.show()


def pca_scatter_hypoxia_save(Z: dict, y: dict, path: str):
    label_mapping = dict(
        zip(
            [
                "Normoxia",
                "Hypoxia_6h",
                "Hypoxia_24h",
                "Hypoxia_48h",
                "Hypoxia_72h",
                "Hypoxia_6d",
                "Hypoxia_10d",
            ],
            range(7),
        )
    )

    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    color_1 = gen_color(cmap="winter_r", n=6)
    color_2 = gen_color(cmap="Greys", n=3)
    colors = [color_2[1]] + color_1[:3] + ["#00a6fb", "#0466c8", "#03045e"]

    color_mapping = dict(zip(range(7), colors))

    colors = gen_color(cmap="Accent", n=6)

    new_color_mapping = dict(zip(range(10), colors))

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)
    pca = PCA(n_components=2)
    embed = pca.fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "umap-1": embed[:, 0],
            "umap-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
        }
    )

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    plt.figure(figsize=(4, 4))

    # First plot
    for label in plot_pd.label.unique():
        plt.scatter(
            plot_pd[plot_pd.label == label]["umap-1"],
            plot_pd[plot_pd.label == label]["umap-2"],
            c=color_mapping[int(label)],
            s=1,
        )

    # plt.axis('square')
    plt.xlabel("PC-1")
    plt.ylabel("PC-2")
    # plt.tight_layout()
    plt.savefig(path + "_labels.png", dpi=300)

    # Second plot
    plt.figure(figsize=(4, 4))
    for label in plot_pd.dataset.unique():
        plt.scatter(
            plot_pd[plot_pd.dataset == label]["umap-1"],
            plot_pd[plot_pd.dataset == label]["umap-2"],
            c=new_color_mapping[int(label)],
            s=1,
        )

    # plt.axis('square')
    plt.xlabel("PC-1")
    plt.ylabel("PC-2")
    # plt.tight_layout()
    plt.savefig(path + "_datasets.png", dpi=300)


def pca_scatter_hypoxia_impute(Z: dict, y: dict, Z_test, y_test, path=None):
    label_mapping = dict(
        zip(
            [
                "Normoxia",
                "Hypoxia_6h",
                "Hypoxia_24h",
                "Hypoxia_48h",
                "Hypoxia_72h",
                "Hypoxia_6d",
                "Hypoxia_10d",
            ],
            range(7),
        )
    )

    id = list(Z.keys())

    combined_Z = np.empty((0, Z[id[0]].shape[1]))
    combine_label = np.array([])
    combine_dataID = np.array([])
    train_ID = np.array([])

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z[i]], axis=0)
        combine_label = np.concatenate([combine_label, y[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["train"] * np.size(y[i])], axis=0)

    id = list(Z_test.keys())

    for i in id:
        combined_Z = np.concatenate([combined_Z, Z_test[i]], axis=0)
        combine_label = np.concatenate([combine_label, y_test[i]], axis=0)
        combine_dataID = np.concatenate(
            [combine_dataID, np.ones_like(y_test[i]) * i], axis=0
        )
        train_ID = np.concatenate([train_ID, ["test"] * np.size(y_test[i])], axis=0)
    pc = PCA(n_components=2)
    embed = pc.fit_transform(combined_Z)
    plot_pd = pd.DataFrame(
        {
            "PC-1": embed[:, 0],
            "PC-2": embed[:, 1],
            "label": combine_label,
            "dataset": combine_dataID,
            "train": train_ID,
        }
    )

    color_1 = gen_color(cmap="winter_r", n=6)
    color_2 = gen_color(cmap="Greys", n=3)
    colors = [color_2[1]] + color_1[:3] + ["#00a6fb", "#0466c8", "#03045e"]

    color_mapping = dict(zip(range(7), colors))

    colors = gen_color(cmap="Accent", n=6)

    new_color_mapping = dict(zip(range(10), colors))

    plot_pd["Color_label"] = plot_pd["label"].map(color_mapping)
    plot_pd["Color_dataset"] = plot_pd["dataset"].map(new_color_mapping)

    # Create figure with 1 row, 2 columns
    plt.figure(figsize=(4, 4))

    # First plot
    for label in plot_pd.label.unique():
        plt.scatter(
            plot_pd[(plot_pd.label == label) & (plot_pd.train == "train")]["PC-1"],
            plot_pd[(plot_pd.label == label) & (plot_pd.train == "train")]["PC-2"],
            c=color_mapping[int(label)],
            s=5,
        )

    plot_pd_test = plot_pd[(plot_pd.train == "test")]

    plt.scatter(plot_pd_test["PC-1"], plot_pd_test["PC-2"], c="salmon", s=5)
    plt.xlabel("PC-1")
    plt.ylabel("PC-2")
    plt.grid(False)
    if path is None:
        plt.show()
    else:
        print("save")
        plt.savefig(path + "_labels.png", dpi=300)

    # Second plot
    plt.figure(figsize=(4, 4))
    for label in plot_pd.dataset.unique():
        plt.scatter(
            plot_pd[plot_pd.dataset == label]["PC-1"],
            plot_pd[plot_pd.dataset == label]["PC-2"],
            c=new_color_mapping[int(label)],
            s=5,
        )

    plt.xlabel("PC-1")
    plt.ylabel("PC-2")
    plt.grid(False)
    if path is None:
        plt.show()
    else:
        plt.savefig(path + "_datasets.png", dpi=300)

def umap_embedding(
    Z: dict,
    y: dict,
    reverse_map: dict,
    random_state=42,
    figsize=(8, 8),
    s=5,
    alpha=0.7,
    output_path=None,
):
    Z_arr, y_arr, id_arr = dict_to_array(Z, y)
    embed = umap.UMAP(random_state=random_state).fit_transform(Z_arr)

    plot_pd = pd.DataFrame({"x": embed[:, 0], "y": embed[:, 1], "label": y_arr, "dataset": id_arr})
    plot_pd["label_name"] = plot_pd["label"].map(reverse_map)

    plt.figure(figsize=figsize)
    sns.scatterplot(data=plot_pd, x="x", y="y", hue="dataset", palette="tab10", s=s, alpha=alpha, edgecolor=None)
    plt.title("UMAP Projection by Dataset Source")
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300, transparent=True)

    plt.show()

    return embed, plot_pd

def umap_embedding_by_category(Z_dict, y_dict, reverse_map, batch_size=10, random_state=42):
    Z_arr, y_arr, dataset_id = dict_to_array(Z_dict, y_dict)

    reducer = umap.UMAP(random_state=random_state)
    embed = reducer.fit_transform(Z_arr)

    plot_pd = pd.DataFrame({
        "x": embed[:, 0],
        "y": embed[:, 1],
        "label": y_arr.astype(int),
        "dataset": dataset_id.astype(int)
    })

    plot_pd["label_name"] = plot_pd["label"].map(reverse_map)
    plot_pd["dataset"] = plot_pd["dataset"].astype(str)

    labels_sorted = sorted(plot_pd["label"].dropna().unique())

    for start in range(0, len(labels_sorted), batch_size):
        batch_labels = labels_sorted[start:start + batch_size]
        plot_sub = plot_pd[plot_pd["label"].isin(batch_labels)].copy()

        fig = px.scatter(
            plot_sub,
            x="x",
            y="y",
            color="label_name",
            symbol="dataset",
            height=600,
            width=800,
            title=f"UMAP colored by category: labels {start}-{start + len(batch_labels) - 1}"
        )
        fig.show()

    plt.figure(figsize=(8, 8))
    sns.scatterplot(
        data=plot_pd,
        x="x",
        y="y",
        hue="label_name",
        palette="tab20",
        s=3,
        linewidth=0,
        alpha=0.8
    )
    plt.title("UMAP colored by compound category")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", markerscale=3)
    plt.tight_layout()
    plt.show()

    return plot_pd

def plot_query_projection_umap(
    z_clipn,
    y,
    reverse_map,
    z_predict,
    selected_index_path="selected_index.csv",
    label_map_path="./label_map.xlsx",
    output_path="../results/umap_prediction.pdf",
    random_state=2024,
    figsize=(12, 12),
    query_names=None,
    query_markers=None,
):
    z_trans, label, _ = dict_to_array(z_clipn, y)

    if selected_index_path is not None and os.path.exists(selected_index_path):
        selected_idx = pd.read_csv(selected_index_path, index_col=0).index
        valid_idx = [i for i in selected_idx if i < len(z_trans)]
        z_ref = z_trans[valid_idx]
        label_ref = label[valid_idx]
    else:
        z_ref = z_trans
        label_ref = label

    palette = "tab20"
    if label_map_path is not None and os.path.exists(label_map_path):
        label_color = pd.read_excel(label_map_path, header=0, index_col=None)
        if {"Name", "Color"}.issubset(label_color.columns):
            label_map = dict(zip(label_color["Name"], label_color["Color"]))
            present_labels = set(pd.Series(label_ref).map(reverse_map).dropna())
            palette = {k: v for k, v in label_map.items() if k in present_labels}

    umap_model = umap.UMAP(random_state=random_state)
    umap_model.fit(z_ref)
    embed_ref = umap_model.transform(z_ref)

    plot_pd = pd.DataFrame({"x": embed_ref[:, 0], "y": embed_ref[:, 1], "label": label_ref})
    plot_pd["label_name"] = plot_pd["label"].map(reverse_map)

    plt.figure(figsize=figsize)
    ax = sns.scatterplot(
        data=plot_pd,
        x="x",
        y="y",
        hue="label_name",
        palette=palette,
        s=50,
        alpha=0.6,
        edgecolor=None,
    )

    query_order = list(z_predict.keys())
    query_names = query_names or [f"query{i + 1}" for i in range(len(query_order))]
    query_markers = query_markers or ["x", "+", "^", "s", "D"]

    for i, qid in enumerate(query_order):
        embed_q = umap_model.transform(z_predict[qid])
        ax.scatter(
            embed_q[:, 0],
            embed_q[:, 1],
            s=40,
            c="black",
            marker=query_markers[i % len(query_markers)],
            label=query_names[i] if i < len(query_names) else f"query{i + 1}",
        )

    plt.title("Projection of New Compounds onto Reference MoA Space")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300, transparent=True)

    plt.show()

    return umap_model, plot_pd, z_ref, label_ref


def prepare_references(
    public_meta_paths,
    public_feature_paths,
    inhouse_meta_paths,
    inhouse_feature_paths,
    category_col="Compound_Category",
    min_overlap=5,
    verbose=True,
):
    public_categories = set()
    for ds in public_meta_paths:
        meta = pd.read_csv(public_meta_paths[ds])
        if category_col in meta.columns:
            public_categories.update(meta[category_col].dropna().astype(str).unique())

    inhouse_categories = set()
    for ds in inhouse_meta_paths:
        meta = pd.read_csv(inhouse_meta_paths[ds])
        if category_col in meta.columns:
            inhouse_categories.update(meta[category_col].dropna().astype(str).unique())

    overlap_categories = sorted(public_categories.intersection(inhouse_categories))

    if verbose:
        print(f"In-house/Public overlap categories: {len(overlap_categories)}")
        if len(overlap_categories) < min_overlap:
            print(f"overlap < {min_overlap}. Scenario 3 may be more appropriate.")

    meta_paths = {**public_meta_paths, **inhouse_meta_paths}
    feature_paths = {**public_feature_paths, **inhouse_feature_paths}
    dataset_ids = sorted(meta_paths.keys())

    return meta_paths, feature_paths, dataset_ids, overlap_categories

def load_datasets(dest_dir="../data"):
    dest_path = Path(dest_dir)

    if not dest_path.exists():
        dest_path.mkdir(parents=True, exist_ok=True)

        zenodo_url = "https://zenodo.org/records/13773117/files/CLIPn_zenodo.zip?download=1"
        zip_file_path = dest_path / "CLIPn_zenodo.zip"

        urllib.request.urlretrieve(zenodo_url, zip_file_path)
        
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(dest_path)
            
        os.remove(zip_file_path)

    public_dataset_ids = list(range(10))
    inhouse_dataset_ids = [10, 11, 12]
    
    public_meta_paths = {ds: str(dest_path / "CLIPn_zenodo" / "raw_profiles" / "HCS13" / f'{ds}_meta_final.csv') for ds in public_dataset_ids}
    public_feature_paths = {ds: str(dest_path / "CLIPn_zenodo" / "raw_profiles" / "HCS13" / f'{ds}_feature_final.csv') for ds in public_dataset_ids}
    
    inhouse_meta_paths = {ds: str(dest_path / "CLIPn_zenodo" / "raw_profiles" / "HCS13" / f'{ds}_meta_final.csv') for ds in inhouse_dataset_ids}
    inhouse_feature_paths = {ds: str(dest_path / "CLIPn_zenodo" / "raw_profiles" / "HCS13" / f'{ds}_feature_final.csv') for ds in inhouse_dataset_ids}

    return prepare_references(
        public_meta_paths,
        public_feature_paths,
        inhouse_meta_paths,
        inhouse_feature_paths,
    )

def prep_query(info, data, hit_col="isHit"):
    n = min(len(info), len(data))
    info, data = info.iloc[:n].reset_index(drop=True), data.iloc[:n].reset_index(drop=True)

    if hit_col in info.columns:
        keep = (info[hit_col] == 1).values
        info, data = info.loc[keep].reset_index(drop=True), data.loc[keep].reset_index(drop=True)

    return info, data


def match_encoder_key(data, encoder_dims, preset=None):
    qdim = data.shape[1]

    if preset in encoder_dims and encoder_dims[preset] == qdim:
        return preset

    candidates = [k for k, d in encoder_dims.items() if d == qdim]
    return candidates[0] if candidates else None


def prepare_scenario2_references(
    public_meta_paths,
    public_feature_paths,
    inhouse_meta_paths,
    inhouse_feature_paths,
    category_col="Compound_Category",
    min_overlap=5,
    verbose=True,
):
    public_dataset_ids = list(public_meta_paths.keys())
    inhouse_dataset_ids = list(inhouse_meta_paths.keys())

    public_categories = set()
    for ds in public_dataset_ids:
        meta = pd.read_csv(public_meta_paths[ds])
        public_categories.update(meta[category_col].dropna().astype(str).unique())

    inhouse_categories = set()
    for ds in inhouse_dataset_ids:
        meta = pd.read_csv(inhouse_meta_paths[ds])
        inhouse_categories.update(meta[category_col].dropna().astype(str).unique())

    overlap_categories = sorted(public_categories.intersection(inhouse_categories))

    if verbose:
        print(f"In-house/Public overlap categories: {len(overlap_categories)}")
        if len(overlap_categories) < min_overlap:
            print("overlap < {}. Scenario 3 may be more appropriate.".format(min_overlap))

    meta_paths = {**public_meta_paths, **inhouse_meta_paths}
    feature_paths = {**public_feature_paths, **inhouse_feature_paths}
    dataset_ids = sorted(meta_paths.keys())

    return meta_paths, feature_paths, dataset_ids, overlap_categories

def plot_moa_projection(
    z_ref, 
    label_ref, 
    z_query_dict, 
    reverse_label_map, 
    excel_color_path="./label_map.xlsx",
    save_pdf_path="../results/umap_prediction.pdf",
    random_state=2026
):
    """
    Reduce dimensionality of high-dimensional features for visualization and 
    project new compounds onto the reference MoA (Mechanism of Action) space.

    Parameters:
    -----------
    z_ref : np.ndarray
        Feature matrix of the reference dataset.
    label_ref : np.ndarray
        Numeric labels corresponding to the reference dataset.
    z_query_dict : dict
        Dictionary of query dataset features, structured as {qid: z_tensor}.
    reverse_label_map : dict
        Mapping dictionary from numeric labels to text names (reverse_map).
    excel_color_path : str, optional
        File path to the Excel file containing color mappings. Defaults to "./label_map.xlsx".
    save_pdf_path : str, optional
        File path where the generated PDF report will be saved. Defaults to "../results/umap_prediction.pdf".
    random_state : int, optional
        Random seed for ensuring UMAP reproducibility. Defaults to 2026.
    """

    label_color = pd.read_excel(excel_color_path, header=0, index_col=None)
    label_map = dict(zip(label_color["Name"], label_color["Color"]))

    umap_ = umap.UMAP(random_state=random_state)
    embed_ref = umap_.fit_transform(z_ref)

    plot_pd = pd.DataFrame({
        "x": embed_ref[:, 0],
        "y": embed_ref[:, 1],
        "label": label_ref
    })
    plot_pd["label_name"] = plot_pd["label"].map(reverse_label_map).astype(str)

    present_labels = set(plot_pd["label_name"].unique())
    if not present_labels.issubset(label_map.keys()):
        print("Warning: Excel color map is incomplete. Falling back to 'tab20'.")
        palette_use = "tab20"
    else:
        palette_use = label_map

    plt.figure(figsize=(12, 12))
    ax = sns.scatterplot(
        data=plot_pd,
        x="x", y="y",
        hue="label_name",
        palette=palette_use,
        s=40, alpha=0.65, edgecolor=None
    )

    markers = ["x", "+", "^", "s", "D", "v"]
    for i, (qid, z_q) in enumerate(z_query_dict.items()):
        print(f"Projecting query set [{qid}] onto the reference space...")
        embed_q = umap_.transform(z_q)
        ax.scatter(
            embed_q[:, 0], embed_q[:, 1],
            s=45, color="black",
            marker=markers[i % len(markers)],
            label=qid
        )

    plt.title("Projection of New Compounds onto Reference MoA Space")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    
    if save_pdf_path:
        plt.savefig(save_pdf_path, dpi=300, transparent=True)
        print(f"Figure saved to: {save_pdf_path}")
        
    plt.show()

def relabel_to_dense(y_dict):
    all_labels = np.concatenate([
        np.asarray(y_dict[k]).astype(int)
        for k in sorted(y_dict.keys())
    ])
    unique_labels = np.sort(np.unique(all_labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}

    y_dense = {
        k: np.array([label_map[int(v)] for v in np.asarray(y_dict[k])], dtype=int)
        for k in y_dict
    }

    return y_dense, label_map

def split_train_test_by_dataset(z_dict, y_dict, test_ds):
    z_train, y_train, z_test, y_test = {}, {}, {}, {}

    for ds in z_dict:
        if ds == test_ds:
            z_test[ds] = z_dict[ds]
            y_test[ds] = y_dict[ds]
        else:
            z_train[ds] = z_dict[ds]
            y_train[ds] = y_dict[ds]

    return z_train, y_train, z_test, y_test

def alignment_tvd(z_dict, y_dict, n_neighbors=100):
    Z, y_vec, dataset_id = dict_to_array(z_dict, y_dict)

    n_neighbors = min(n_neighbors, Z.shape[0] - 1)
    obs_freq =label_freq(Z, dataset_id, n=n_neighbors)
    null_freq = construct_null_label_distribution(y_vec, dataset_id)

    tvd_per_sample = 0.5 * np.abs(obs_freq - null_freq).sum(axis=1)
    tvd_mean = float(tvd_per_sample.mean())

    return tvd_mean, tvd_per_sample

def evaluate_f1_dataset_holdout(z_dict, y_dict):
    f1_scores = []

    for test_ds in sorted(z_dict.keys()):
        z_train, y_train, z_test, y_test = split_train_test_by_dataset(
            z_dict, y_dict, test_ds
        )
        f1_scores.append(
            linear_classifier_f1(z_train, y_train, z_test, y_test)
        )

    return float(np.mean(f1_scores)), np.array(f1_scores)
# %%
