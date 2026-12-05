import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from local_code.base_class.method import method


# Individual graph convolution layer
class GraphConvolution(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(input_dim, output_dim)
        )

        self.bias = nn.Parameter(
            torch.zeros(output_dim)
        )

        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):

        support = torch.mm(x, self.weight)

        output = torch.sparse.mm(adj, support)

        return output + self.bias


# Complete GCN model
class Method_GCN(method, nn.Module):

    data = None
    max_epoch = 200
    learning_rate = 0.01
    weight_decay = 5e-4

    def __init__(self, mName, mDescription,
                 input_dim, output_dim,
                 hidden_dim=16, dropout=0.5):

        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, output_dim)

        self.dropout = dropout

        self.loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

    def forward(self, x, adj):

        x = self.gc1(x, adj)

        x = F.relu(x)

        x = F.dropout(x, p=self.dropout,
                      training=self.training)

        x = self.gc2(x, adj)

        return x
    
    def fit(self, X, adj, y, idx_train, idx_val):

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        loss_function = nn.CrossEntropyLoss()

        self.loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []

        for epoch in range(self.max_epoch):

            # Training
            self.train()

            optimizer.zero_grad()

            logits = self.forward(X, adj)

            loss = loss_function(
                logits[idx_train], y[idx_train]
            )

            loss.backward()
            optimizer.step()

            # Evaluation
            self.eval()

            with torch.no_grad():

                logits = self.forward(X, adj)

                train_acc = (
                    logits[idx_train].argmax(dim=1)
                    == y[idx_train]
                ).float().mean().item()

                val_loss = loss_function(
                    logits[idx_val], y[idx_val]
                )

                val_acc = (
                    logits[idx_val].argmax(dim=1)
                    == y[idx_val]
                ).float().mean().item()

            # Store results
            self.loss_history.append(loss.item())
            self.train_acc_history.append(train_acc)
            self.val_loss_history.append(val_loss.item())
            self.val_acc_history.append(val_acc)

            print(
                f"Epoch {epoch + 1}/{self.max_epoch}: "
                f"Loss={loss.item():.4f}, "
                f"Train Accuracy={train_acc:.4f}, "
                f"Val Loss={val_loss.item():.4f}, "
                f"Val Accuracy={val_acc:.4f}"
            )

    def test(self, X, adj, idx_test):

        self.eval()

        with torch.no_grad():

            logits = self.forward(X, adj)

            predictions = logits[idx_test].argmax(dim=1)

        return predictions.cpu().numpy()

    def run(self):

        print("method running...")

        # Extract graph information
        X = self.data["graph"]["X"]
        y = self.data["graph"]["y"]
        adj = self.data["graph"]["utility"]["A"]

        # Extract dataset partitions
        idx_train = self.data["train_test_val"]["idx_train"]
        idx_val = self.data["train_test_val"]["idx_val"]
        idx_test = self.data["train_test_val"]["idx_test"]

        print("--start training...")

        self.fit(X, adj, y, idx_train, idx_val)

        print("--start testing...")

        pred_y = self.test(X, adj, idx_test)

        return {
            "pred_y": pred_y,
            "true_y": y[idx_test].cpu().numpy(),
            "train_loss": self.loss_history,
            "train_acc": self.train_acc_history,
            "val_loss": self.val_loss_history,
            "val_acc": self.val_acc_history
        }