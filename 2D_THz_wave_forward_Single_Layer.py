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
    def __init__(self, layers, X_mat, E_mat, X_ic, E_ic, ub, E_ub, db, E_db, lb, E_lb, rb, E_rb):
        self.loss_history = []
        self.iter = 0

        # boundary conditions
        self.ub = torch.tensor(ub).float().to(device)
        self.db = torch.tensor(db).float().to(device)
        self.rb = torch.tensor(rb).float().to(device)
        self.lb = torch.tensor(lb).float().to(device)

        self.lb_x = torch.tensor(lb[:, 0:1], requires_grad=True).float().to(device)
        self.lb_y = torch.tensor(lb[:, 1:2], requires_grad=True).float().to(device)
        self.lb_t = torch.tensor(lb[:, 2:3], requires_grad=True).float().to(device)
        self.E_lb = torch.tensor(E_lb).float().to(device)

        self.ub_x = torch.tensor(ub[:, 0:1], requires_grad=True).float().to(device)
        self.ub_y = torch.tensor(ub[:, 1:2], requires_grad=True).float().to(device)
        self.ub_t = torch.tensor(ub[:, 2:3], requires_grad=True).float().to(device)
        self.E_ub = torch.tensor(E_ub).float().to(device)

        self.db_x = torch.tensor(db[:, 0:1], requires_grad=True).float().to(device)
        self.db_y = torch.tensor(db[:, 1:2], requires_grad=True).float().to(device)
        self.db_t = torch.tensor(db[:, 2:3], requires_grad=True).float().to(device)
        self.E_db = torch.tensor(E_db).float().to(device)

        self.rb_x = torch.tensor(rb[:, 0:1], requires_grad=True).float().to(device)
        self.rb_y = torch.tensor(rb[:, 1:2], requires_grad=True).float().to(device)
        self.rb_t = torch.tensor(rb[:, 2:3], requires_grad=True).float().to(device)
        self.E_rb = torch.tensor(E_rb).float().to(device)

        # mat
        self.E_mat_x = torch.tensor(X_mat[:, 0:1], requires_grad=True).float().to(device)
        self.E_mat_y = torch.tensor(X_mat[:, 1:2], requires_grad=True).float().to(device)
        self.E_mat_t = torch.tensor(X_mat[:, 2:3], requires_grad=True).float().to(device)
        self.E_mat = torch.tensor(E_mat).float().to(device)

        self.E_ic_x = torch.tensor(X_ic[:, 0:1], requires_grad=True).float().to(device)
        self.E_ic_y = torch.tensor(X_ic[:, 1:2], requires_grad=True).float().to(device)
        self.E_ic_t = torch.tensor(X_ic[:, 2:3], requires_grad=True).float().to(device)
        self.E_ic = torch.tensor(E_ic).float().to(device)

        init_n = 1.7
        self.n = torch.nn.Parameter(torch.tensor([init_n]).to(device))

        # deep neural networks
        self.dnn = DNN(layers).to(device)

        # optimizers: using the same settings
        self.optimizer_Adam = torch.optim.Adam(self.dnn.parameters(), lr=1e-4)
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

        f = (E_xx + E_yy) - self.n**2/c**2 * E_tt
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
            E_ic_pred = self.net_E(self.E_ic_x, self.E_ic_y, self.E_ic_t)
            loss_ic = torch.mean((self.E_ic - E_ic_pred) ** 2)
            E_lbc = self.net_E(self.lb_x, self.lb_y, self.lb_t)
            f_lbc = self.net_f_mat(self.lb_x, self.lb_y, self.lb_t)
            E_rbc = self.net_E(self.rb_x, self.rb_y, self.rb_t)
            f_rbc = self.net_f_mat(self.rb_x, self.rb_y, self.rb_t)
            E_ubc = self.net_E(self.ub_x, self.ub_y, self.ub_t)
            f_ubc = self.net_f_mat(self.ub_x, self.ub_y, self.ub_t)
            E_dbc = self.net_E(self.db_x, self.db_y, self.db_t)
            f_dbc = self.net_f_mat(self.db_x, self.db_y, self.db_t)
            loss_lbc = torch.mean(f_lbc ** 2) + torch.mean((self.E_lb - E_lbc) ** 2)
            loss_ubc = torch.mean(f_ubc ** 2) + torch.mean((self.E_ub - E_ubc) ** 2)
            loss_dbc = torch.mean(f_dbc ** 2) + torch.mean((self.E_db - E_dbc) ** 2)
            loss_rbc = torch.mean(f_rbc ** 2) + torch.mean((self.E_rb - E_rbc) ** 2)
            loss_data = torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_data + loss_pde + (loss_lbc + loss_ubc + loss_dbc + loss_rbc) + loss_ic  # 增加边界条件权重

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
            E_pred_mat = self.net_E(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            f_pred_mat = self.net_f_mat(self.E_mat_x, self.E_mat_y, self.E_mat_t)
            E_ic_pred = self.net_E(self.E_ic_x, self.E_ic_y, self.E_ic_t)
            loss_ic = torch.mean((self.E_ic - E_ic_pred) ** 2)
            E_lbc = self.net_E(self.lb_x, self.lb_y, self.lb_t)
            f_lbc = self.net_f_mat(self.lb_x, self.lb_y, self.lb_t)
            E_rbc = self.net_E(self.rb_x, self.rb_y, self.rb_t)
            f_rbc = self.net_f_mat(self.rb_x, self.rb_y, self.rb_t)
            E_ubc = self.net_E(self.ub_x, self.ub_y, self.ub_t)
            f_ubc = self.net_f_mat(self.ub_x, self.ub_y, self.ub_t)
            E_dbc = self.net_E(self.db_x, self.db_y, self.db_t)
            f_dbc = self.net_f_mat(self.db_x, self.db_y, self.db_t)
            loss_lbc = torch.mean(f_lbc ** 2) + torch.mean((self.E_lb - E_lbc) ** 2)
            loss_ubc = torch.mean(f_ubc ** 2) + torch.mean((self.E_ub - E_ubc) ** 2)
            loss_dbc = torch.mean(f_dbc ** 2) + torch.mean((self.E_db - E_dbc) ** 2)
            loss_rbc = torch.mean(f_rbc ** 2) + torch.mean((self.E_rb - E_rbc) ** 2)
            loss_data = torch.mean((self.E_mat - E_pred_mat) ** 2)
            loss_pde = torch.mean(f_pred_mat ** 2)
            loss = loss_data + loss_pde + (loss_lbc + loss_ubc + loss_dbc + loss_rbc) + loss_ic  # 增加边界条件权重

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
            'n': self.n.detach().cpu().numpy()
        }, file_path)
        print(f"Model save to {file_path}")


layers = [3, 50, 50, 50, 50, 50, 50, 50, 50, 1]

data = scipy.io.loadmat('Data_THz/2d_THz_forward_single_layer.mat')

X_mat = data['X_mat']
E_mat = data['E_mat']
X_ic = data['X_ic']
E_ic = data['E_ic']
ub = data['ub']
E_ub = data['E_ub']
db = data['db']
E_db = data['E_db']
lb = data['lb']
E_lb = data['E_lb']
rb = data['rb']
E_rb = data['E_rb']
X_predict_mat = data['X_predict']


E_mat = torch.tensor(E_mat, dtype=torch.float32).to(device)
"""
E_max = torch.max(E_mat)
E_min = torch.min(E_mat)
# 或者也可以做 min-max 归一化：
E_mat = 2 * (E_mat - E_min) / (E_max - E_min) - 1
E_lb = torch.tensor(E_lb, dtype=torch.float32).to(device)
E_lb = 2 * (E_lb - E_min) / (E_max - E_min) - 1
E_rb = torch.tensor(E_rb, dtype=torch.float32).to(device)
E_rb = 2 * (E_rb - E_min) / (E_max - E_min) - 1
E_db = torch.tensor(E_db, dtype=torch.float32).to(device)
E_db = 2 * (E_db - E_min) / (E_max - E_min) - 1
E_ub = torch.tensor(E_ub, dtype=torch.float32).to(device)
E_ub = 2 * (E_ub - E_min) / (E_max - E_min) - 1
"""
ratio = 0.01
N_mat = int(ratio * X_mat.shape[0])
idx_mat = np.random.choice(X_mat.shape[0], N_mat, replace=False)
X_mat_train = X_mat[idx_mat, :]
E_mat_train = E_mat[idx_mat, :]
"""
N_ic = int(ratio * X_ic.shape[0])
idx_ic = np.random.choice(X_ic.shape[0], N_ic, replace=False)
X_ic_train = X_ic[idx_ic, :]
E_ic_train = E_ic[idx_ic, :]

N_ub = int(ratio * ub.shape[0])
idx_ub = np.random.choice(ub.shape[0], N_ub, replace=False)
ub_train = ub[idx_ub, :]
E_ub_train = E_ub[idx_ub, :]

N_db = int(ratio * db.shape[0])
idx_db = np.random.choice(db.shape[0], N_db, replace=False)
db_train = db[idx_db, :]
E_db_train = E_db[idx_db, :]

N_rb = int(ratio * rb.shape[0])
idx_rb = np.random.choice(rb.shape[0], N_rb, replace=False)
rb_train = rb[idx_rb, :]
E_rb_train = E_rb[idx_rb, :]
"""

N_lb = int(ratio * lb.shape[0])
idx_lb = np.random.choice(lb.shape[0], N_lb, replace=False)
lb_train = lb[idx_lb, :]
E_lb_train = E_lb[idx_lb, :]




# training
model = PhysicsInformedNN(
    layers,
    X_mat_train,
    E_mat_train,
    lb_train,
    E_lb_train
)
print("Starting Adam training...")
model.train(15000)
print("Starting LBFGS training...")
model.train_lbfgs(1000)

model.plot_loss()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
new_file_name = f'model_{timestamp}.pth'
model.save_model(os.path.join('Results', new_file_name))

E_pred2_mat, f_pred2_mat = model.predict_mat(X_predict_mat)

output_data = {
        'E_pred2_mat': E_pred2_mat,
        'E_mat': E_mat,
        'n_learned': model.n.detach().cpu().numpy(),
}
# Save as a .mat file
scipy.io.savemat('predicted_THz.mat', output_data)