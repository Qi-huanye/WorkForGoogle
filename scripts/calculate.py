rho_ball = 7.8e3        # kg/m^3
rho_oil  = 0.9570e3     # kg/m^3
g = 9.7988              # m/s^2
s = 0.1                 # m 下落距离
D_tube = 22e-3          # m 圆筒直径

d_1 = input("请输入小球直径测量值1（mm）：")
d_1 = float(d_1) * 1e-3 - 0.0485e-3 # 转换为米
d_2 = input("请输入小球直径测量值2（mm）：")
d_2 = float(d_2) * 1e-3 # 转换为米
d = (d_1 + d_2) / 2 - 0.0485e-3    # m 小球平均直径
t = input("请输入小球下落时间（s）：")
t = float(t)

eta = (rho_ball - rho_oil) * g * d**2 * t / (18 * s * (1 + 2.4 * d / D_tube))
u_d = (((d_1 - d)**2+(d_2 - d)**2)/2)**0.5
U_d = (u_d**2 + 0.004e-3**2)**0.5
U_eta = ((rho_ball - rho_oil ) * t * g / (18 * s * (1 + 2.4 * d / D_tube)**2)) * ( 2*d + 2.4*d**2 / D_tube) * U_d
U_relative = U_eta / eta     
print(f"粘度 = {eta:.3f} Pa·s")
print(f"粘度不确定度 = {U_eta:.3f} Pa·s")
print(f"相对不确定度 = {U_relative:.3f}")