"""
Annotation 20240425
use weighted sampling to solve the sample imbalance problem

Update 20231010:
Use keys in the dictionary as the index

The major innovation here is how to train the model
for each datasets = {A, B, C}
We will consider the split
{A}, {B, C}
{B}, {A, C}
{C}, {A, B}

and calculate the similarity for all of them.
In this case, we will have n similarity matrix for n datasets.
"""

from .model import *
import numpy as np
import torch
import random
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler


class CLIPn_extend(nn.Module):
    def __init__(self, X: dict, y: dict, latent_dim=10, gpu=None):
        super(CLIPn_extend, self).__init__()

        print("Running CLIPn_extend ...")

        self.n_datasets = len(X)
        self.latent_dim = latent_dim
        if gpu is None:
            use_cuda = torch.cuda.is_available()
            self.device = torch.device("cuda:0" if use_cuda else "cpu")
        else:
            self.device = torch.device(gpu)

        self.feature_dim = []
        for i in range(self.n_datasets):
            self.feature_dim.append(X[i].shape[1])

        self.model = CellCLIP(self.feature_dim, self.latent_dim, self.device)

        self.model.to(self.device)

    def fit(self, X, y, epochs=300, lr=1e-6, batch_size=256):

        dataloaders = dict()
        sample_size = []
        for i in range(self.n_datasets):
            # if sample size is smaller than batch size, tile

            feature, label = X[i].copy(), y[i].copy()
            sample_size.append(len(label))

            if feature.shape[0] < batch_size:
                num_repeats = batch_size // feature.shape[0] + 1
                feature = np.tile(feature, (num_repeats, 1))
                label = np.tile(label, num_repeats)

            label_counts = torch.bincount(torch.tensor(label))
            # Calculate class weights based on label frequencies
            class_weights = 1.0 / label_counts.float()
            # Create a list of weights for each sample in the dataset
            weights = [class_weights[lab] for lab in label]
            # Create a WeightedRandomSampler using the computed weights
            sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

            feature = torch.Tensor(feature)
            label = torch.Tensor(label)

            dataset = TensorDataset(
                feature.to(self.device), label.to(self.device)
            )  # create your dataset
            # create your dataloader
            train_dl = DataLoader(dataset, batch_size, sampler=sampler)

            dataloaders[i] = train_dl  # wrap all dataset loaders

        batch_epoch = round((max(sample_size) + 0.0) / batch_size) + 1

        losses = self.model.fit(
            dataloaders, epochs=epochs, lr=lr, batch_epoch=batch_epoch
        )
        return losses

    def predict(self, X_extend):

        data_on_device = torch.Tensor(X_extend).to(self.device)

        embed = self.model.inference(data_on_device)

        embed_off_device = embed.detach().cpu().numpy()

        return embed_off_device


class CellCLIP(nn.Module):
    def __init__(self, feature_dim, z_dim, device):
        super(CellCLIP, self).__init__()

        self.feature_dim = feature_dim
        self.z_dim = z_dim
        self.device = device
        self.dataset_num = len(feature_dim)

        # Build encoders based on number of datasets
        self.encoder_extend = Encoder(
            self.feature_dim[self.dataset_num - 1], z_dim=self.z_dim
        ).to(self.device)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07)).to(
            self.device
        )

        # self.initialize_parameters() # todo: how to efficiently optimize parameters

    def embedding(self, datasets: dict):

        # datasets: list of datasets from multiple cell lines
        embeddings = dict()
        for i in range(self.dataset_num - 1):

            embeddings[i] = datasets[i]

        z = self.encoder_extend(datasets[self.dataset_num - 1])
        # normalized features
        embeddings[self.dataset_num - 1] = z / z.norm(dim=1, keepdim=True)
        return embeddings

    def similarity(self, embedding_1, embedding_2):
        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * embedding_1 @ embedding_2.t()

        return logits

    def label_matching(self, label_1, label_2):
        # labels are in 1-d vectors
        label_consist = (label_1.unsqueeze(1) == label_2.unsqueeze(0)).float()
        # label_consist = label_consist.to(self.device)

        return label_consist

    def soft_label_CE_loss(self, logits, soft_labels):
        """
        The soft label concept is only used to formulate the loss, but our labels are actually the {0,1}
        1. transform to softmax
        2. -l*p
        :param logits: n_A x n_B matrix of similarity
        :param soft_labels: the same shape as logits with true pairs
        :return: loss
        """

        p = F.log_softmax(logits, dim=1)
        loss = -p * soft_labels

        return torch.mean(loss)

    def fit(
        self,
        train_dls,
        epochs=200,
        lr=1e-6,
        weight_decay=0,
        batch_epoch=20,
        inner_epoch=10,
    ):

        torch.cuda.empty_cache()
        losses = []

        # Define optimizers
        opt_params = self.encoder_extend.parameters()

        opt = torch.optim.Adam(
            opt_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True,
        )

        # Epoch loop over datasets
        for epoch in tqdm(range(epochs)):

            # Epoch loop over all samples
            for epoch_data in range(batch_epoch):

                # extract one batch
                x = dict()
                y = dict()

                for i in range(self.dataset_num):
                    x[i], y[i] = next(iter(train_dls[i]))

                for inner_epoch_i in range(inner_epoch):
                    loss = self.train_loss(x, y, opt)

                    losses.append(loss)

            # if epoch % print_interval == 0:
            #     print("x Epoch [{}/{}]\n\t: {:.4f}".format(epoch + 1, epochs, loss))

        return losses

    def train_loss(self, x: dict, y: dict, opt):
        embeddings = self.embedding(x)
        """
        Major modification here:
        Select each dataset as x_A iteratively
        """
        total_loss = 0.0
        select_index = self.dataset_num - 1
        # Divide into two sets
        x_A = embeddings[select_index]
        y_A = y[select_index]

        # combine the rest as one matrix
        x_B = torch.cat(
            [embeddings[i] for i in range(self.dataset_num) if i != select_index],
            dim=0,
        )
        y_B = torch.cat(
            [y[i] for i in range(self.dataset_num) if i != select_index], dim=0
        )

        # Loss
        logits = self.similarity(x_A, x_B)

        # match labels from two datasets:
        # n_A x n_B matrix, where (i,j) entry =1 represents
        # i th sample in A and j th sample in B are from the same category
        ground_truth = self.label_matching(y_A, y_B)

        # the difference between two forms is to compare logits from samples across n_A or n_B
        loss = self.soft_label_CE_loss(
            logits, ground_truth
        )  # reduction to sum means sum over all n_A x n_B positions
        # Calculate the softmax along a different dim
        loss_t = self.soft_label_CE_loss(logits.T, ground_truth.T)
        total_loss += (loss + loss_t) / 2

        # Clear autoencoder gradients
        opt.zero_grad()

        total_loss.backward()
        opt.step()

        return total_loss.item()

    def inference(self, X_extend):
        # obtain embeddings for the input

        z = self.encoder_extend(X_extend)
        embed = z / z.norm(dim=1, keepdim=True)

        return embed

def project_query_with_extension(
    clpn,
    X,
    y,
    z_clipn,
    category_map,
    query_info,
    query_data,
    query_key=None,
    label_col="Compound_Category",
    latent_dim=10,
    lr=1e-6,
    epochs=500,
    batch_size=512,
):
    encoder_dims = {k: X[k].shape[1] for k in X.keys()}
    qdim = query_data.shape[1]

    if query_key in encoder_dims and encoder_dims[query_key] == qdim:
        matched_key = query_key
    else:
        candidates = [k for k, d in encoder_dims.items() if d == qdim]
        matched_key = candidates[0] if candidates else None

    if matched_key is not None:
        return matched_key, query_info, query_data, clpn.predict({matched_key: query_data.values})[matched_key]

    if label_col not in query_info.columns:
        raise ValueError(f"`{label_col}` is required for extension encoder training.")

    y_q = query_info[label_col].astype(str).map(category_map)
    keep = y_q.notna().values

    if keep.sum() == 0:
        raise ValueError("No query categories overlap with the reference category_map.")

    query_info = query_info.loc[keep].reset_index(drop=True)
    query_data = query_data.loc[keep].reset_index(drop=True)
    y_q = y_q.loc[keep].astype(int).values

    ext_key = max(X.keys()) + 1
    X_new = {**{k: z_clipn[k] for k in X.keys()}, ext_key: query_data.values}
    y_new = {**{k: y[k] for k in y.keys()}, ext_key: y_q}

    clpn_ext = CLIPn_extend(X_new, y_new, latent_dim=latent_dim, gpu=str(clpn.device))
    clpn_ext.fit(X_new, y_new, lr=lr, epochs=epochs, batch_size=batch_size)

    return ext_key, query_info, query_data, clpn_ext.predict(query_data.values)
# def soft_label_cross_entropy(self, logits, labels):
#     """
#     This is for the soft label
#     :param logits: n_A x n_B matrix from output of neural network
#     :param labels: the same soft label with the same shape of ligits
#     :return: a cross entropy loss
#     """
#     p = F.log_softmax(logits, dim=1)
#
#     # In the case that no samples were matched [but we dont need to rebalance it, each similarity should be equally important]
#     non_zero_in_row = labels.sum(axis=1)
#     labels[non_zero_in_row > 0] = labels[non_zero_in_row > 0] / non_zero_in_row[non_zero_in_row > 0]
