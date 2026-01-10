import torch
import numpy as np
import scipy.io
from collections import OrderedDict

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN(torch.nn.Module):
    def __init__(self, layers):
        super(DNN, self).__init__()
        # parameters
        self.depth = len(layers) - 1
        # set up layer order dict
        self.activation = torch.nn.Tanh
        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1])))
            layer_list.append(('activation_%d' % i, self.activation()))
        layer_list.append(('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1])))
        # deploy layers
        self.layers = torch.nn.Sequential(OrderedDict(layer_list))

    def forward(self, x):
        return self.layers(x)

def load_model(model_path, layers):
    checkpoint = torch.load(model_path, map_location=device)
    model = DNN(layers).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    return model

def predict(model, X):
    x = torch.tensor(X[:, 1:2], dtype=torch.float32, device=device)
    y = torch.tensor(X[:, 0:1], dtype=torch.float32, device=device)
    t = torch.tensor(X[:, 2:3], dtype=torch.float32, device=device)
    with torch.no_grad():
        E_pred = model(torch.cat([x, y, t], dim=1))
    return E_pred.cpu().numpy()

if __name__ == "__main__":
    layers = [3, 128, 128, 128, 128, 128, 128, 1]
    model_path = 'Results/model_20250908_123136.pth'  # 修改为你的模型路径

    data = scipy.io.loadmat('Data_THz/2d_THz_forward_single_layer.mat')
    X_mat = data['X_mat']

    X_predict = data['X_predict']

    model = load_model(model_path, layers)

    E_mat = torch.tensor(data['E_mat'], dtype=torch.float32).to(device)
    # max(abs) 归一化（保留波形对称性）
    E_max = torch.max(E_mat)
    E_min = torch.min(E_mat)

    E_max = E_max.item()
    E_min = E_min.item()


    E_pred2 = predict(model, X_predict)

    E_pred2 = E_pred2 *(E_max - E_min) + E_min

    output_data = {
        'E_predict2': E_pred2,
        'E_mat': E_mat
    }

    scipy.io.savemat('predicted_THz.mat', output_data)
    print("Prediction saved to predicted_THz.mat")
