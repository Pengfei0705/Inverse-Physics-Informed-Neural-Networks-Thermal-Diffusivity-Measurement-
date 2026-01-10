import sys
import os
from datetime import datetime
import torch
from collections import OrderedDict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import scipy.io
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
import warnings
from tqdm import tqdm

sys.path.insert(0, os.path.abspath('./Utilities'))

plt.rc('text', usetex=False)
plt.rcParams['font.family'] = 'Arial'
warnings.filterwarnings('ignore')

np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class AdaptiveTanh(torch.nn.Module):
    def __init__(self, init_a=1.0):
        super(AdaptiveTanh, self).__init__()
        self.a = torch.nn.Parameter(torch.tensor(init_a))

    def forward(self, input):
        return torch.tanh(self.a * input)

# the deep neural network
class DNN(torch.nn.Module):
    def __init__(self, layers):
        super(DNN, self).__init__()
        # parameters
        self.depth = len(layers) - 1
        # set up layer order dict
        self.activation = AdaptiveTanh
        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1])))
            layer_list.append(('activation_%d' % i, self.activation()))
        layer_list.append(('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1])))
        # deploy layers
        self.layers = torch.nn.Sequential(OrderedDict(layer_list))

    def forward(self, x):
        return self.layers(x)

# the physics-guided neural network
class PhysicsInformedNN():
    def __init__(self, layers, X_mat, U_mat, V_mat, epsilon_init):
        self.loss_history = []
        self.loss_data_history = []
        self.loss_pde_history = []
        self.iter = 0

        # mat
        self.x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        self.w = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)
        self.U = torch.tensor(U_mat).float().to(device)
        self.V = torch.tensor(V_mat).float().to(device)

        self.epsilon_r_re = torch.nn.Parameter(torch.tensor([epsilon_init[0]], dtype=torch.float32, device=device))
        self.epsilon_r_im = torch.nn.Parameter(torch.tensor([epsilon_init[1]], dtype=torch.float32, device=device))

        # deep neural networks
        self.dnn = DNN(layers).to(device)

        self.optimizer_Adam = torch.optim.Adam(list(self.dnn.parameters()) +
                                               [self.epsilon_r_re, self.epsilon_r_im], lr=1e-3)
        self.optimizer_LBFGS = torch.optim.LBFGS(list(self.dnn.parameters()) +
                                                 [self.epsilon_r_re, self.epsilon_r_im],
                                                 lr=1.0, max_iter=50000, max_eval=50000, history_size=50,
                                                 tolerance_grad=1e-5, tolerance_change=1e-9,
                                                 line_search_fn="strong_wolfe")

    def net_E(self, x, y, w):
        uv = self.dnn(torch.cat([x, y, w], dim=1))
        u, v = uv[:, 0:1], uv[:, 1:2]
        return u, v

    def net_f(self, x, y, w):
        """ The pytorch autograd version of calculating residual """
        U, V = self.net_E(x, y, w)
        U_x = torch.autograd.grad(U, x, grad_outputs=torch.ones_like(U), retain_graph=True, create_graph=True)[0]
        U_xx = torch.autograd.grad(U_x, x, grad_outputs=torch.ones_like(U_x), retain_graph=True, create_graph=True)[0]
        U_y = torch.autograd.grad(U, y, grad_outputs=torch.ones_like(U), retain_graph=True, create_graph=True)[0]
        U_yy = torch.autograd.grad(U_y, y, grad_outputs=torch.ones_like(U_y), retain_graph=True, create_graph=True)[0]

        V_x = torch.autograd.grad(V, x, grad_outputs=torch.ones_like(V), retain_graph=True, create_graph=True)[0]
        V_xx = torch.autograd.grad(V_x, x, grad_outputs=torch.ones_like(V_x), retain_graph=True, create_graph=True)[0]
        V_y = torch.autograd.grad(V, y, grad_outputs=torch.ones_like(V), retain_graph=True, create_graph=True)[0]
        V_yy = torch.autograd.grad(V_y, y, grad_outputs=torch.ones_like(V_y), retain_graph=True, create_graph=True)[0]

        eps_re = self.epsilon_r_re
        eps_im = self.epsilon_r_im
        w_sq = w ** 2

        f1 = U_xx + U_yy + w_sq * (eps_re * U - eps_im * V)
        f2 = V_xx + V_yy + w_sq * (eps_re * V + eps_im * U)
        return f1, f2

    def loss_func(self):
        U_pred, V_pred = self.net_E(self.x, self.y, self.w)
        f1_pred, f2_pred = self.net_f(self.x, self.y, self.w)

        loss_data = torch.mean((U_pred - self.U) ** 2 + (V_pred - self.V) ** 2)
        loss_pde = torch.mean(f1_pred ** 2 + f2_pred ** 2)

        loss_total = loss_data + loss_pde
        return loss_total, loss_data, loss_pde

    def save_loss(self, file_path="loss_history.txt"):
        np.savetxt(file_path, np.array(self.loss_history), fmt="%.6f")

    def train(self, nIter):
        self.dnn.train()
        for epoch in tqdm(range(nIter), desc="Adam Training"):
            self.optimizer_Adam.zero_grad()
            loss, loss_data, loss_pde = self.loss_func()
            loss.backward()
            self.optimizer_Adam.step()

            self.loss_history.append(loss.item())
            self.loss_data_history.append(loss_data.item())
            self.loss_pde_history.append(loss_pde.item())


            # **定期保存 loss**
            if epoch % 1000 == 0:
                self.save_loss()
                print(f"Epoch {epoch}: epsilon_re={self.epsilon_r_re.item():.6f}, epsilon_im={self.epsilon_r_im.item():.6f}")
                print(
                    f"Epoch {epoch}: total_loss={loss.item():.6f}, data_loss={loss_data.item():.6f}, pde_loss={loss_pde.item():.6f}")



    def train_lbfgs(self):
        self.dnn.train()

        def closure():
            self.optimizer_LBFGS.zero_grad()
            loss, loss_data, loss_pde = self.loss_func()
            loss.backward()
            return loss

        loss = self.optimizer_LBFGS.step(closure)
        self.loss_history.append(loss.item())


    def plot_loss(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, label='Loss', color='b', linewidth=2)
        plt.xlabel('Epochs', fontsize=14)
        plt.ylabel('Loss Value', fontsize=14)
        plt.title('Training Loss over Epochs', fontsize=16)
        plt.yscale('log')  # 设置对数刻度
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)  # 适用于主刻度和次刻度
        plt.legend(fontsize=14)
        plt.tight_layout()
        plt.savefig('training_loss_curve.png')
        plt.show()

    def plot_losses(self):
        plt.figure(figsize=(12, 8))
        plt.plot(self.loss_history, label='Total Loss')
        plt.plot(self.loss_data_history, label='Data Loss')
        plt.plot(self.loss_pde_history, label='PDE Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Components over Epochs')
        plt.yscale('log')
        plt.legend()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig('loss_components.png')
        plt.show()

    def predict(self, X_mat):
        x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        w = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)

        self.dnn.eval()
        U, V = self.net_E(x, y, w)
        return U.detach().cpu().numpy(), V.detach().cpu().numpy()

    def save_model(self, file_path):
        torch.save({
            'model_state_dict': self.dnn.state_dict(),
            'epsilon_r_re': self.epsilon_r_re.detach().cpu().numpy(),
            'epsilon_r_im': self.epsilon_r_im.detach().cpu().numpy()
        }, file_path)
        print(f"Model saved to {file_path}")


layers = [3, 128, 128, 128, 128, 128, 128, 2]

data = scipy.io.loadmat('Data_THz/2d_THz_freq_single_layer.mat')

X_mat = data['X_mat']
X_predict_mat = data['X_predict']
U_mat = torch.tensor(data['U_mat'], dtype=torch.float32).to(device)
V_mat = torch.tensor(data['V_mat'], dtype=torch.float32).to(device)
epsilon_init = data['epsilon']
# max(abs) 归一化（保留波形对称性）
U_max = torch.max(U_mat)
U_min = torch.min(U_mat)
U_mat = 2 * (U_mat - U_min) / (U_max - U_min) - 1
V_max = torch.max(V_mat)
V_min = torch.min(V_mat)
V_mat = 2 * (V_mat - V_min) / (V_max - V_min) - 1


ratio = 0.2
N_mat = int(ratio * X_mat.shape[0])
idx_mat = np.random.choice(X_mat.shape[0], N_mat, replace=False)
X_mat_train = X_mat[idx_mat, :]
U_mat_train = U_mat[idx_mat, :]
V_mat_train = V_mat[idx_mat, :]


# training
model = PhysicsInformedNN(
    layers,
    X_mat_train,
    U_mat_train,
    V_mat_train,
    epsilon_init
)
print("Starting Adam training...")
model.train(10000)
print("Starting LBFGS training...")
model.train_lbfgs()

model.plot_loss()
model.plot_losses()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))
