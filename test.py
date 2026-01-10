import torch
import matplotlib.pyplot as plt

def incident_wave_ps(t):
    a = [-2.212, 0.6971, -0.06027, -0.004621]
    b = [18.59, 19.09, 21.88, 126.5]  # 单位: ps
    c = [0.3991, 1.398, 2.4, 74.01]  # 单位: ps

    E = torch.zeros_like(t)
    for ai, bi, ci in zip(a, b, c):
        E += ai * torch.exp(-((t - bi) / ci) ** 2)


    return E

# 生成时间序列并绘制
t = torch.linspace(10, 150, 1000)  # 时间范围 [10 ps, 150 ps]
E = incident_wave_ps(t)

# 转为numpy便于绘图
t_np = t.numpy()
E_np = E.numpy()

plt.figure(figsize=(8, 4))
plt.plot(t_np, E_np, label='Normalized E(t)')
plt.xlabel('Time (ps)')
plt.ylabel('Normalized Amplitude')
plt.title('Incident Wave in Time Domain')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
