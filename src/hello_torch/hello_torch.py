import torch


if __name__ == "__main__":

    # 数据集与数据加载
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(X_data, y_labels)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
