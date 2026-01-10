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
    def __init__(self, layers, X_mat, E_mat):
        self.loss_history = []
        self.loss_data_history = []
        self.loss_pde_history = []
        self.loss_lbc_history = []
        self.loss_ic_history = []
        self.iter = 0

        # mat
        self.E_mat_x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.E_mat_y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        self.E_mat_t = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)
        self.E_mat = torch.tensor(E_mat).float().to(device)


        self.log_n = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32, device=device))  # trainable
        self.log_alpha = torch.nn.Parameter(
            torch.tensor([np.log(0.01)], dtype=torch.float32, device=device))  # trainable damping

        # deep neural networks
        self.dnn = DNN(layers).to(device)

        # optimizers: using the same settings
        self.optimizer_Adam = torch.optim.Adam(list(self.dnn.parameters()) + [self.log_n, self.log_alpha], lr=1e-4)
        self.optimizer_LBFGS = torch.optim.LBFGS(
            list(self.dnn.parameters()) + [self.log_n, self.log_alpha],
            lr=1.0,
            max_iter=50000,
            max_eval=50000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"  # can be "strong_wolfe"
        )

    def net_E(self, x, y, t):
        E = self.dnn(torch.cat([x, y, t], dim=1))
        return E

    def net_f_mat(self, x, y, t):
        """ The pytorch autograd version of calculating residual """
        E = self.net_E(x, y, t)
        E_t = torch.autograd.grad(
            E, t,
            grad_outputs=torch.ones_like(E),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_tt = torch.autograd.grad(
            E_t, t,
            grad_outputs=torch.ones_like(E_t),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_y = torch.autograd.grad(
            E, y,
            grad_outputs=torch.ones_like(E),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_yy = torch.autograd.grad(
            E_y, y,
            grad_outputs=torch.ones_like(E_y),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_x = torch.autograd.grad(
            E, x,
            grad_outputs=torch.ones_like(E),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_xx = torch.autograd.grad(
            E_x, x,
            grad_outputs=torch.ones_like(E_x),
            retain_graph=True,
            create_graph=True,
        )[0]
        n = torch.exp(self.log_n)
        alpha = torch.exp(self.log_alpha)  # 阻尼系数必须为正
        c = 3
        f = E_xx + E_yy - (n**2 / c**2) * E_tt - alpha * E_t
        return f

    def save_loss(self, file_path="loss_history.txt"):
        np.savetxt(file_path, np.array(self.loss_history), fmt="%.6f")

    def train(self, nIter, lr_scheduler=True, clip_grad=True):
        self.dnn.train()
        optimizer = self.optimizer_Adam
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5000,
                                                               verbose=True) if lr_scheduler else None
        for epoch in tqdm(range(nIter), desc="Adam Training"):
            E_pred_mat = self.net_E(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            loss_data = torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_data + 1e-2 * (loss_pde)

            optimizer.zero_grad()
            loss.backward()

            if clip_grad:
                torch.nn.utils.clip_grad_norm_(self.dnn.parameters(), max_norm=1.0)

            optimizer.step()

            self.loss_history.append(loss.item())
            self.loss_data_history.append(loss_data.item())
            self.loss_pde_history.append(loss_pde.item())

            # **学习率调度**
            if scheduler:
                scheduler.step(loss)

            # **定期保存 loss**
            if epoch % 1000 == 0:
                self.save_loss()
                print(f"Epoch {epoch}: n = {torch.exp(self.log_n).item():.6f}")
                print(
                    f"Epoch {epoch}: total_loss={loss.item():.6f}, data_loss={loss_data.item():.6f}, pde_loss={loss_pde.item():.6f}")


        print("Adam training complete!")

    def train_lbfgs(self, nIter):
        self.dnn.train()

        def closure():
            self.optimizer_LBFGS.zero_grad()
            E_pred_mat = self.net_E(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            loss_data = torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_data + 1e-2 * (loss_pde)

            loss.backward()
            return loss

        for epoch in tqdm(range(nIter), desc="LBFGS Training"):
            loss = self.optimizer_LBFGS.step(closure)
            self.loss_history.append(loss.item())

            # 每 100 轮保存一次 loss
            if epoch % 100 == 0:
                self.save_loss()
                print(f"LBFGS Epoch {epoch}: Loss = {loss.item():.6f}")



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

    def predict_mat(self, X_mat):
        x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        t = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)

        self.dnn.eval()
        E = self.net_E(x, y, t)
        f = self.net_f_mat(x, y, t)
        E = E.detach().cpu().numpy()
        f = f.detach().cpu().numpy()
        return E, f

    def save_model(self, file_path):
        torch.save({
            'model_state_dict': self.dnn.state_dict(),
            'n': torch.exp(self.log_n).detach().cpu().numpy()
        }, file_path)
        print(f"Model save to {file_path}")


layers = [3, 128, 128, 128, 128, 128, 128, 1]

data = scipy.io.loadmat('Data_THz/2d_THz_forward_single_layer.mat')

X_mat = data['X_mat']
X_predict_mat = data['X_predict']
E_mat = torch.tensor(data['E_mat'], dtype=torch.float32).to(device)

ratio = 0.2
N_mat = int(ratio * X_mat.shape[0])
idx_mat = np.random.choice(X_mat.shape[0], N_mat, replace=False)
X_mat_train = X_mat[idx_mat, :]
E_mat_train = E_mat[idx_mat, :]


# training
model = PhysicsInformedNN(
    layers,
    X_mat_train,
    E_mat_train
)
print("Starting Adam training...")
model.train(10000)
print("Starting LBFGS training...")
model.train_lbfgs(500)

model.plot_loss()
model.plot_losses()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))
