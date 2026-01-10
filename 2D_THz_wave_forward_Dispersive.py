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
        self.num_osc = 3
        self.loss_history = []
        self.loss_data_history = []
        self.loss_pde_history = []
        self.iter = 0

        # mat
        self.E_mat_x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.E_mat_y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        self.E_mat_t = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)
        self.E_mat = torch.tensor(E_mat).float().to(device)


        self.log_eps_inf = torch.nn.Parameter(torch.tensor([np.log(1.0)], dtype=torch.float32, device=device))
        # Per-oscillator params: shape [num_osc]
        self.log_gamma     = torch.nn.Parameter(torch.full((num_osc,), np.log(0.02), dtype=torch.float32, device=device))
        self.log_omega0    = torch.nn.Parameter(torch.full((num_osc,), np.log(1.0),  dtype=torch.float32, device=device))
        self.log_delta_eps = torch.nn.Parameter(torch.full((num_osc,), np.log(0.1),  dtype=torch.float32, device=device))

        # deep neural networks
        self.dnn = DNN(layers).to(device)
        trainable_params = list(self.dnn.parameters()) + [
            self.log_eps_inf, self.log_gamma, self.log_omega0, self.log_delta_eps
        ]
        # optimizers: using the same settings
        self.optimizer_Adam = torch.optim.Adam(trainable_params, lr=1e-3)
        self.optimizer_LBFGS = torch.optim.LBFGS(
            trainable_params,
            lr=1.0,
            max_iter=50000,
            max_eval=50000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"  # can be "strong_wolfe"
        )
        self.eps0 = 8.854e-12
        self.mu0 = 4 * np.pi * 1e-7

    def net_EP(self, x, y, t):
        out = self.dnn(torch.cat([x, y, t], dim=1))
        E = out[:, 0:1]
        P = out[:, 1:1+self.num_osc]
        return E, P

    def net_f_mat(self, x, y, t):
        """ The pytorch autograd version of calculating residual """
        E, P_all = self.net_EP(x, y, t)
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

        eps_inf = torch.exp(self.log_eps_inf)
        gamma_v = torch.exp(self.log_gamma)
        omega0_v = torch.exp(self.log_omega0)
        delta_v = torch.exp(self.log_delta_eps)

        f_pol_list = []
        P_tt_sum = torch.zeros_like(E)  # accumulate sum_j P_{j,tt}

        for j in range(self.num_osc):
            Pj = P_all[:, j:j + 1]  # [N,1]
            Pj_t = torch.autograd.grad(Pj, t, grad_outputs=torch.ones_like(Pj), retain_graph=True, create_graph=True)[0]
            Pj_tt = \
            torch.autograd.grad(Pj_t, t, grad_outputs=torch.ones_like(Pj_t), retain_graph=True, create_graph=True)[0]

            gj = gamma_v[j]
            wj = omega0_v[j]
            dj = delta_v[j]

            f_pol_j = Pj_tt + gj * Pj_t + (wj ** 2) * Pj - self.eps0 * dj * E_tt
            f_pol_list.append(f_pol_j)
            P_tt_sum = P_tt_sum + Pj_tt

        f_pol_all = torch.cat(f_pol_list, dim=1)  # [N,M]

        f_wave = E_xx + E_yy - self.mu0 * self.eps0 * eps_inf * E_tt - self.mu0 * P_tt_sum
        return f_wave, f_pol_all

    def save_loss(self, file_path="loss_history.txt"):
        np.savetxt(file_path, np.array(self.loss_history), fmt="%.6f")

    def train(self, nIter, lr_scheduler=True, clip_grad=True, w_pde=1e-2, w_wave=0.5, w_pol=0.5):
        self.dnn.train()
        optimizer = self.optimizer_Adam
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5000,
                                                               verbose=True) if lr_scheduler else None

        for epoch in tqdm(range(nIter), desc="Adam Training"):
            E_pred, _ = self.net_EP(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            f_wave, f_pol = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            loss_data = torch.mean((self.E_mat - E_pred) ** 2)
            loss_wave = torch.mean(f_wave ** 2)
            loss_pol_each = torch.mean(f_pol ** 2, dim=0)
            loss_pol = torch.mean(loss_pol_each)
            loss_pde = w_wave * loss_wave + w_pol * loss_pol


            loss = 100 * loss_data + w_pde * loss_pde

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
                print(
                    f"Epoch {epoch}: total_loss={loss.item():.6f}, data_loss={loss_data.item():.6f}, pde_loss={loss_pde.item():.6f}")


        print("Adam training complete!")

    def train_lbfgs(self, nIter, w_pde=1e-2, w_wave=0.5, w_pol=0.5):
        self.dnn.train()

        def closure():
            self.optimizer_LBFGS.zero_grad()
            E_pred, _ = self.net_EP(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            f_wave, f_pol = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            loss_data = torch.mean((self.E_mat - E_pred) ** 2)
            loss_wave = torch.mean(f_wave ** 2)
            loss_pol_each = torch.mean(f_pol ** 2, dim=0)
            loss_pol = torch.mean(loss_pol_each)
            loss_pde = w_wave * loss_wave + w_pol * loss_pol

            loss = 100* loss_data + w_pde * loss_pde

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
        with torch.no_grad():
            E, P = self.net_EP(x, y, t)

        f_wave, f_pol = self.net_f_mat(x, y, t)
        E = E.detach().cpu().numpy()
        P = P.detach().cpu().numpy()
        f_wave = f_wave.detach().cpu().numpy()
        f_pol = f_pol.detach().cpu().numpy()

        return E, P, f_wave, f_pol

    def save_model(self, file_path):
        state = {
            'model_state_dict': self.dnn.state_dict(),
            'num_osc': self.num_osc,
            'eps_inf': torch.exp(self.log_eps_inf).detach().cpu().numpy(),
            'gamma': torch.exp(self.log_gamma).detach().cpu().numpy(),
            'omega0': torch.exp(self.log_omega0).detach().cpu().numpy(),
            'delta_eps': torch.exp(self.log_delta_eps).detach().cpu().numpy()
        }
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        torch.save(state, file_path)
        print(f"Model save to {file_path}")

num_osc = 3
layers = [3, 128, 128, 128, 128, 128, 128, 1+num_osc]

data = scipy.io.loadmat('Data_THz/2d_THz_forward_single_layer.mat')

X_mat = data['X_mat']
X_predict_mat = data['X_predict']
E_mat = torch.tensor(data['E_mat'], dtype=torch.float32).to(device)
E_max = torch.max(E_mat)
E_min = torch.min(E_mat)
# 或者也可以做 min-max 归一化：
E_mat = 2 * (E_mat - E_min) / (E_max - E_min) - 1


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
model.train(50000, w_pde=1e-2, w_wave=0.5, w_pol=0.5)
print("Starting LBFGS training...")
# model.train_lbfgs(1, w_pde=1e-2, w_wave=0.5, w_pol=0.5)

model.plot_loss()
model.plot_losses()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))
