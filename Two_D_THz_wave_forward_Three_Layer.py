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
    def __init__(self, X_air, X_mat, E_air, E_mat, layers, ub, db, lb, rb, E_lb):
        self.loss_history = []
        self.iter = 0

        # boundary conditions
        self.ub = torch.tensor(ub).float().to(device)
        self.db = torch.tensor(db).float().to(device)
        self.rb = torch.tensor(rb).float().to(device)
        self.lb = torch.tensor(lb).float().to(device)
        self.E_lb = torch.tensor(E_lb).float().to(device)

        self.lb_x = torch.tensor(lb[:, 0:1], requires_grad=True).float().to(device)
        self.lb_y = torch.tensor(lb[:, 1:2], requires_grad=True).float().to(device)
        self.lb_t = torch.tensor(lb[:, 2:3], requires_grad=True).float().to(device)

        self.ub_x = torch.tensor(ub[:, 0:1], requires_grad=True).float().to(device)
        self.ub_y = torch.tensor(ub[:, 1:2], requires_grad=True).float().to(device)
        self.ub_t = torch.tensor(ub[:, 2:3], requires_grad=True).float().to(device)

        self.db_x = torch.tensor(db[:, 0:1], requires_grad=True).float().to(device)
        self.db_y = torch.tensor(db[:, 1:2], requires_grad=True).float().to(device)
        self.db_t = torch.tensor(db[:, 2:3], requires_grad=True).float().to(device)

        self.rb_x = torch.tensor(rb[:, 0:1], requires_grad=True).float().to(device)
        self.rb_y = torch.tensor(rb[:, 1:2], requires_grad=True).float().to(device)
        self.rb_t = torch.tensor(rb[:, 2:3], requires_grad=True).float().to(device)

        # air
        self.E_air_x = torch.tensor(X_air[:, 0:1], requires_grad=True).float().to(device)
        self.E_air_y = torch.tensor(X_air[:, 1:2], requires_grad=True).float().to(device)
        self.E_air_t = torch.tensor(X_air[:, 2:3], requires_grad=True).float().to(device)
        self.E_air = torch.tensor(E_air).float().to(device)
        # mat
        self.E_mat_x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.E_mat_y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        self.E_mat_t = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)
        self.E_mat = torch.tensor(E_mat).float().to(device)

        # interface
        self.E_int_x = torch.tensor(X_int[:, 0:1], requires_grad=True).float().to(device)
        self.E_int_y = torch.tensor(X_int[:, 1:2], requires_grad=True).float().to(device)
        self.E_int_t = torch.tensor(X_int[:, 2:3], requires_grad=True).float().to(device)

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
        c = 3e8
        n = 1.7
        f = (E_xx + E_yy) - n**2/c**2 * E_tt
        return f

    def net_f_air(self, x, y, t):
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
        c = 3e8
        n = 1.0
        f = (E_xx + E_yy) - n**2/c**2 * E_tt
        return f

    def loss_PML_udb(self, x, y, t):
        E = self.net_E(x, y, t)
        E_y = torch.autograd.grad(
            E, y,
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
        loss_ub = torch.mean((E_y + E_t / c) ** 2)
        return loss_ub

    def loss_PML_rb(self, x, y, t):
        E = self.net_E(x, y, t)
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

    def save_loss(self, file_path="loss_history.txt"):
        np.savetxt(file_path, np.array(self.loss_history), fmt="%.6f")

    def train(self, nIter, lr_scheduler=True, clip_grad=True):
        self.dnn.train()
        optimizer = self.optimizer_Adam
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5000,
                                                               verbose=True) if lr_scheduler else None

        for epoch in tqdm(range(nIter), desc="Adam Training"):
            E_pred_air = self.net_E(self.E_air_x, self.E_air_y, self.E_air_t)
            E_pred_mat = self.net_E(self.E_mat_x, self.E_mat_y, self.E_mat_t)

            f_pred_air = self.net_f_air(self.E_air_x, self.E_air_y, self.E_air_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)

            E_left = self.net_E(self.lb_x, self.lb_y, self.lb_t)
            f_left = self.net_f_air(self.lb_x, self.lb_y, self.lb_t)
            loss_lbc = torch.mean(f_left ** 2) + torch.mean((self.E_lb - E_left) ** 2)

            loss_ubc = self.loss_PML_udb(self.ub_x, self.ub_y, self.ub_t)
            loss_dbc = self.loss_PML_udb(self.db_x, self.db_y, self.db_t)
            loss_rbc = self.loss_PML_rb(self.rb_x, self.rb_y, self.rb_t)

            loss_data = torch.mean((self.E_air - E_pred_air) ** 2) + torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_air ** 2) + torch.mean(f_pred_mat ** 2)

            # lambda_pde = min(1.0, loss_data.item() / (loss_pde.item() + 1e-6))  # 自适应调整 PDE 权重
            loss = loss_data + loss_pde + loss_lbc + loss_ubc + loss_dbc + loss_rbc  # 增加边界条件权重

            optimizer.zero_grad()
            loss.backward()

            if clip_grad:
                torch.nn.utils.clip_grad_norm_(self.dnn.parameters(), max_norm=1.0)

            optimizer.step()

            self.loss_history.append(loss.item())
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

            E_pred_air = self.net_E(self.E_air_x, self.E_air_y, self.E_air_t)
            E_pred_mat = self.net_E(self.E_mat_x, self.E_mat_y, self.E_mat_t)

            f_pred_air = self.net_f_air(self.E_air_x, self.E_air_y, self.E_air_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)

            E_left = self.net_E(self.lb_x, self.lb_y, self.lb_t)
            f_left = self.net_f_air(self.lb_x, self.lb_y, self.lb_t)
            loss_lbc = torch.mean(f_left ** 2) + torch.mean((self.E_lb - E_left) ** 2)

            loss_ubc = self.loss_PML_udb(self.ub_x, self.ub_y, self.ub_t)
            loss_dbc = self.loss_PML_udb(self.db_x, self.db_y, self.db_t)
            loss_rbc = self.loss_PML_rb(self.rb_x, self.rb_y, self.rb_t)

            loss_data = torch.mean((self.E_air - E_pred_air) ** 2) + torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_air ** 2) + torch.mean(f_pred_mat ** 2)

            # lambda_pde = min(1.0, loss_data.item() / (loss_pde.item() + 1e-6))  # 自适应调整 PDE 权重
            loss = loss_data + loss_pde + loss_lbc + loss_ubc + loss_dbc + loss_rbc  # 增加边界条件权重

            loss.backward()
            return loss

        for epoch in tqdm(range(nIter), desc="LBFGS Traing"):
            loss = self.optimizer_LBFGS.step(closure)
            self.loss_history.append(loss.item())

            # 每 100 轮保存一次 loss
            if epoch % 100 == 0:
                self.save_loss()
                print(f"LBFGS Epoch {epoch}: Loss = {loss.item():.6f}")

            # **提前终止 (Early Stopping)**
            if epoch > 500 and np.mean(self.loss_history[-50:]) > np.mean(self.loss_history[-100:-50]):
                print("Early stopping triggered in LBFGS!")
                break
                        #if epoch % 100 == 0:
             #   print(f'LBFGS It: {epoch}, Loss: {loss.item():.3e}, alpha: {torch.exp(self.log_alpha).item():.5f}')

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

    def predict_air(self, X_air):
        x = torch.tensor(X_air[:, 0:1], requires_grad=True).float().to(device)
        y = torch.tensor(X_air[:, 1:2], requires_grad=True).float().to(device)
        t = torch.tensor(X_air[:, 2:3], requires_grad=True).float().to(device)

        self.dnn.eval()
        E = self.net_E(x, y, t)
        f = self.net_f_air(x, y, t)
        E = E.detach().cpu().numpy()
        f = f.detach().cpu().numpy()
        return E, f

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
        }, file_path)
        print(f"Model save to {file_path}")


layers = [3, 20, 20, 20, 20, 20, 20, 20, 20, 1]

data = scipy.io.loadmat('Data_THz/2d_THz_1.mat')

X_air = data['X_air']
X_mat = data['X_mat']
X_int = data['X_int']
E_air = data['E_air']
E_mat = data['E_mat']
ub = data['ub']
db = data['db']
lb = data['lb']
rb = data['rb']
E_lb = data['E_lb']

X_predict_air = data['X_predict_air']
X_predict_mat = data['X_predict_mat']

ratio = 0.15
N_air = int(ratio * X_air.shape[0])
idx_air = np.random.choice(X_air.shape[0], N_air, replace=False)
X_air_train = X_air[idx_air, :]
E_air_train = E_air[idx_air, :]

N_mat = int(ratio * X_mat.shape[0])
idx_mat = np.random.choice(X_mat.shape[0], N_mat, replace=False)
X_mat_train = X_mat[idx_mat, :]
E_mat_train = E_mat[idx_mat, :]

N_ub = int(ratio * ub.shape[0])
idx_ub = np.random.choice(ub.shape[0], N_ub, replace=False)
ub_train = ub[idx_ub, :]

N_db = int(ratio * db.shape[0])
idx_db = np.random.choice(db.shape[0], N_db, replace=False)
db_train = db[idx_db, :]

N_lb = int(ratio * lb.shape[0])
idx_lb = np.random.choice(lb.shape[0], N_lb, replace=False)
lb_train = lb[idx_lb, :]

N_rb = int(ratio * rb.shape[0])
idx_rb = np.random.choice(rb.shape[0], N_rb, replace=False)
rb_train = rb[idx_rb, :]

N_E_lb = int(ratio * E_lb.shape[0])
idx_E_lb = np.random.choice(E_lb.shape[0], N_E_lb, replace=False)
E_lb_train = E_lb[idx_E_lb, :]

# training
model = PhysicsInformedNN(
    X_air_train,
    X_mat_train,
    E_air_train,
    E_mat_train,
    layers,
    ub_train,
    db_train,
    lb_train,
    rb_train,
    E_lb_train
)
print("Starting Adam training...")
model.train(10000)
print("Starting LBFGS training...")
model.train_lbfgs(500)

model.plot_loss()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))
