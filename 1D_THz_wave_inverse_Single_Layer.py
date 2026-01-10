import torch
import torch.nn as nn
import numpy as np
import scipy.io
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
c = 3e8  # 光速 m/s

class RefractiveIndexNet(nn.Module):
    def __init__(self, layers):
        super().__init__()
        net = []
        for i in range(len(layers) - 2):
            net.append(nn.Linear(layers[i], layers[i+1]))
            net.append(nn.Tanh())
        net.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*net)
    def forward(self, f):
        out = self.net(f)
        n_real = torch.nn.functional.softplus(out[:, 0:1]) + 1.0  # 保证 >1
        kappa = torch.nn.functional.softplus(out[:, 1:2])        # >=0
        return n_real, kappa

def transfer_function_multi_reflection(f, n, kappa, d, T0):
    """
    计算考虑多重反射的复透射率
    f: 频率 tensor (Hz)
    n, kappa: 折射率实部和虚部 tensor
    d: 样品厚度 (m) 标量
    T0: 无样品参考复透射率 tensor (complex64)
    返回：预测样品复透射率 tensor (complex64)
    """
    f = f.view(-1,1)
    omega = 2 * np.pi * f
    n_complex = n + 1j * kappa

    # 空气折射率
    n0 = 1.0 + 0j

    # 传播常数
    k = omega * n_complex / c  # 复波数

    # 反射系数 (空气-样品)
    r01 = (n0 - n_complex) / (n0 + n_complex)
    t01 = 2 * n0 / (n0 + n_complex)

    # 反射系数 (样品-空气)
    r12 = (n_complex - n0) / (n_complex + n0)

    # 多重反射传输矩阵法计算复透射率 T
    exp_term = torch.exp(-2j * k * d)  # 注意这里是-2ikd（复指数），j=sqrt(-1)

    numerator = t01 * t01 * torch.exp(-1j * k * d)
    denominator = 1 - r01 * r12 * exp_term

    T_pred = numerator / denominator

    # 归一化：相对于无样品参考透射率
    T_pred_norm = T_pred / T0

    return T_pred_norm

def loss_fn(T_pred, T_meas):
    return torch.mean(torch.abs(T_pred - T_meas)**2)

class THzPINN:
    def __init__(self, f, T0, T_meas, d, layers):
        self.f = torch.tensor(f, dtype=torch.float32).view(-1,1).to(device)
        self.T0 = torch.tensor(T0, dtype=torch.complex64).view(-1,1).to(device)
        self.T_meas = torch.tensor(T_meas, dtype=torch.complex64).view(-1,1).to(device)
        self.d = d
        self.model = RefractiveIndexNet(layers).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_list = []

    def train(self, epochs=5000):
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            n_real, kappa = self.model(self.f)
            T_pred = transfer_function_multi_reflection(self.f, n_real, kappa, self.d, self.T0)
            loss = loss_fn(T_pred, self.T_meas)
            loss.backward()
            self.optimizer.step()
            self.loss_list.append(loss.item())
            if epoch % 500 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.6e}")

    def predict(self):
        self.model.eval()
        with torch.no_grad():
            n_real, kappa = self.model(self.f)
        return self.f.cpu().numpy(), n_real.cpu().numpy(), kappa.cpu().numpy()

    def save_loss_curve(self, path="loss_curve.png"):
        plt.figure()
        plt.plot(self.loss_list)
        plt.yscale("log")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.grid(True)
        plt.savefig(path, dpi=300)
        plt.close()

# ------------- 使用示例 ----------------
if __name__ == "__main__":
    # 加载频率、无样品参考和有样品复透射光谱数据
    data = scipy.io.loadmat("thz_spectrum_data.mat")  # 需包含 'f', 'T0', 'T_sample' 三个变量
    f = data['f'].squeeze()        # 频率，单位Hz，shape (N,)
    T0 = data['T0'].squeeze()      # 无样品参考复透射率，shape (N,), complex64
    T_sample = data['T_sample'].squeeze()  # 有样品复透射率，shape (N,), complex64

    sample_thickness = 1e-3  # 样品厚度1mm

    layers = [1, 50, 50, 2]  # 输入1维频率，输出2维(n_real, kappa)

    model = THzPINN(f, T0, T_sample, sample_thickness, layers)
    model.train(epochs=5000)
    model.save_loss_curve()

    f_pred, n_pred, kappa_pred = model.predict()

    # 保存结果
    scipy.io.savemat("n_kappa_result.mat", {
        "f": f_pred,
        "n_real": n_pred,
        "kappa": kappa_pred,
        "loss": np.array(model.loss_list)
    })

    print("反演完成，结果保存在 n_kappa_result.mat，loss 曲线为 loss_curve.png")
