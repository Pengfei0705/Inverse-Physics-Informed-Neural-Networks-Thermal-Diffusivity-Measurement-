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


def incident_wave_ps(t):
    a = [-2.212, 0.6971, -0.06027, -0.004621]
    b = [18.59, 19.09, 21.88, 126.5]  # 单位: ps
    c = [0.3991, 1.398, 2.4, 74.01]  # 单位: ps

    E = torch.zeros_like(t)
    for ai, bi, ci in zip(a, b, c):
        E += ai * torch.exp(-((t - bi) / ci) ** 2)
    return E

# the deep neural network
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

# the physics-guided neural network
class PhysicsInformedNN():
    def __init__(self, X_ic, X_mat, layers, ub, db, lb, rb, E_ic):
        self.loss_history = []
        self.loss_pde_history = []
        self.loss_bc_history = []
        self.loss_ic_history = []
        self.iter = 0

        # boundary conditions
        self.ub = torch.tensor(ub).float().to(device)
        self.db = torch.tensor(db).float().to(device)
        self.rb = torch.tensor(rb).float().to(device)
        self.lb = torch.tensor(lb).float().to(device)

        self.lb_x = torch.tensor(lb[:, 0:1], requires_grad=True).float().to(device)
        self.lb_t = torch.tensor(lb[:, 1:2], requires_grad=True).float().to(device)

        self.rb_x = torch.tensor(rb[:, 0:1], requires_grad=True).float().to(device)
        self.rb_t = torch.tensor(rb[:, 1:2], requires_grad=True).float().to(device)

        # ic
        self.E_ic_x = torch.tensor(X_ic[:, 0:1], requires_grad=True).float().to(device)
        self.E_ic_t = torch.tensor(X_ic[:, 1:2], requires_grad=True).float().to(device)
        self.E_ic = torch.tensor(E_ic).float().to(device)

        # X_mat
        self.E_mat_x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.E_mat_t = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)

        # deep neural networks
        self.dnn = DNN(layers).to(device)

        # optimizers: using the same settings
        self.optimizer_Adam = torch.optim.Adam(self.dnn.parameters())
        self.optimizer_LBFGS = torch.optim.LBFGS(
            self.dnn.parameters(),
            lr=1.0,
            max_iter=50000,
            max_eval=50000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"  # can be "strong_wolfe"
        )

    def net_E(self, x, t):
        E = self.dnn(torch.cat([x, t], dim=1))
        return E

    def net_f_mat(self, x, t):
        """ The pytorch autograd version of calculating residual """
        E = self.net_E(x, t)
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

        c = 3e8
        n = 1.7
        f = E_xx - n**2/c**2 * E_tt
        return f

    def loss_ic(self, x, t):
        E_pred = self.net_E(x, t)
        loss_ic = torch.mean((E_pred - self.E_ic) ** 2)
        return loss_ic

    def loss_PML_rb(self, x, t):
        E = self.net_E(x, t)
        E_x = torch.autograd.grad(
            E, x,
            grad_outputs=torch.ones_like(E),
            retain_graph=True,
            create_graph=True,
        )[0]
        E_t = torch.autograd.grad(
            E, t,
            grad_outputs=torch.ones_like(E),
            retain_graph=True,
            create_graph=True,
        )[0]
        c = 3e8  # 速度，空气中
        loss_rb = torch.mean((E_x + E_t / c) ** 2)
        return loss_rb

    def loss_scattering_lb(self, x, t):
        E = self.net_E(x, t)
        E_x = torch.autograd.grad(E, x, grad_outputs=torch.ones_like(E), retain_graph=True, create_graph=True)[0]
        E_t = torch.autograd.grad(E, t, grad_outputs=torch.ones_like(E), retain_graph=True, create_graph=True)[0]
        c = 3e8 * 1e-12  # m/ps
        E_inc = incident_wave_ps(t)  # t 的单位是 ps
        residual = E_x + E_t / c - 2 * E_inc / c
        return torch.mean(residual ** 2)

    def save_loss(self, file_path="loss_history.txt"):
        np.savetxt(file_path, np.array(self.loss_history), fmt="%.6f")

    def train(self, nIter, lr_scheduler=True, clip_grad=True):
        self.dnn.train()
        optimizer = self.optimizer_Adam
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000,
                                                               verbose=True) if lr_scheduler else None

        for epoch in tqdm(range(nIter), desc="Adam Training"):
            loss_ic = self.loss_ic(self.E_ic_x, self.E_ic_t)
            loss_bc = self.loss_scattering_lb(self.lb_x, self.lb_t) + \
                      self.loss_PML_rb(self.rb_x, self.rb_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_t)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_pde + loss_bc + loss_ic  # 增加边界条件权重
            self.loss_history.append(loss.item())
            self.loss_pde_history.append(loss_pde.item())
            self.loss_bc_history.append(loss_bc.item())
            self.loss_ic_history.append(loss_ic.item())

            optimizer.zero_grad()
            loss.backward()

            if clip_grad:
                torch.nn.utils.clip_grad_norm_(self.dnn.parameters(), max_norm=1.0)

            optimizer.step()

            # **学习率调度**
            if scheduler:
                scheduler.step(loss)

            # **定期保存 loss**
            if epoch % 1000 == 0:
                self.save_loss()
                print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

            # **提前终止（Early Stopping）**
            if epoch > 10000 and np.mean(self.loss_history[-100:]) > np.mean(self.loss_history[-200:-100]):
                print("Early stopping triggered!")
                break

        print("Adam training complete!")

    def train_lbfgs(self, nIter):
        self.dnn.train()

        def closure():
            self.optimizer_LBFGS.zero_grad()
            loss_ic = self.loss_ic(self.E_ic_x, self.E_ic_t)
            loss_bc = self.loss_scattering_lb(self.lb_x, self.lb_t) + \
                      self.loss_PML_rb(self.rb_x, self.rb_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_t)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_pde + loss_bc + loss_ic  # 增加边界条件权重
            self.loss_pde_history.append(loss_pde.item())
            self.loss_bc_history.append(loss_bc.item())
            self.loss_ic_history.append(loss_ic.item())

            loss.backward()
            return loss

        for epoch in tqdm(range(nIter), desc="LBFGS Traing"):
            loss = closure()
            self.optimizer_LBFGS.step(closure)
            self.loss_history.append(loss.item())

            # 每 100 轮保存一次 loss
            if epoch % 100 == 0:
                self.save_loss()
                print(f"LBFGS Epoch {epoch}: Loss = {loss.item():.6f}")

            # **提前终止 (Early Stopping)**
            if epoch > 500 and np.mean(self.loss_history[-50:]) > np.mean(self.loss_history[-100:-50]):
                print("Early stopping triggered in LBFGS!")
                break

    def plot_loss(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, label='Total Loss', color='b', linewidth=2)
        plt.plot(self.loss_pde_history, label='PDE Loss', color='r', linestyle='--')
        plt.plot(self.loss_bc_history, label='BC Loss', color='g', linestyle='--')
        plt.plot(self.loss_ic_history, label='IC Loss', color='m', linestyle='--')
        plt.xlabel('Epochs', fontsize=14)
        plt.ylabel('Loss Value', fontsize=14)
        plt.title('Training Loss Components over Epochs', fontsize=16)
        plt.yscale('log')  # 设置对数坐标
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig('training_loss_components.png')
        plt.show()


    def predict_mat(self, X_mat):
        x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        t = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)

        self.dnn.eval()
        E = self.net_E(x, t)
        f = self.net_f_mat(x, t)
        E = E.detach().cpu().numpy()
        f = f.detach().cpu().numpy()
        return E, f

    def save_model(self, file_path):
        torch.save({
            'model_state_dict': self.dnn.state_dict(),
        }, file_path)
        print(f"Model save to {file_path}")

layers = [2, 20, 20, 20, 20, 20, 20, 20, 20, 1]

data = scipy.io.loadmat('Data_THz/2d_THz_forward_single_layer.mat')

X_mat = data['X_mat']
E_mat = data['E_mat']
X_ic = data['X_ic']
ub = data['ub']
db = data['db']
lb = data['lb']
rb = data['rb']
E_ic = data['E_ic']
X_predict = data['X_predict']

ratio = 0.2
N_mat = int(ratio * X_mat.shape[0])
idx_mat = np.random.choice(X_mat.shape[0], N_mat, replace=False)
X_mat_train = X_mat[idx_mat, :]

# training
model = PhysicsInformedNN(
    X_ic,
    X_mat_train,
    layers,
    ub,
    db,
    lb,
    rb,
    E_ic
)
print("Starting Adam training...")
model.train(100)
print("Starting LBFGS training...")
model.train_lbfgs(100)

model.plot_loss()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))
"""
E_pred2_mat, f_pred2_mat = model.predict_mat(X_predict)

output_data = {
        'E_predict': E_pred2_mat,
        'E_mat': E_mat
}
# Save as a .mat file
scipy.io.savemat('predicted_THz.mat', output_data)
"""