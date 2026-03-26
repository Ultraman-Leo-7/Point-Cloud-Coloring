# 相机-激光雷达彩色投影与外参微调工具

一个用于相机与 雷达 联合标定结果验证的小工具。
它可以把相机图像颜色投影到点云上，并提供交互式外参微调界面，帮助你通过观察彩色点云来修正联合标定矩阵。

## 功能特性

- 读取相机内参 `ost.yaml`
- 读取 雷达 点云 `PCD`
- 读取 `4x4` 外参矩阵并进行点云着色
- 用 `Roll / Pitch / Yaw / X / Y / Z` 六个参数交互式微调外参
- 实时预览调参后的彩色点云
- 导出调整后的点云和最终外参矩阵

## 项目文件

当前脚本默认读取这些文件名：

- `20260325.pcd`: 输入点云
- `20260325.jpg`: 输入图像
- `ost.yaml`: 相机内参
- `20260325.txt`: 初始外参矩阵
- `colored.pcd`: 导出的彩色点云
- `20260325_tuned.txt`: 调参后导出的外参矩阵

如需修改文件名，可直接编辑 `颜色.py` 顶部的配置常量。

## 环境要求

建议使用：

- Python 3.10 或 3.11

依赖：

- `numpy`
- `Pillow`
- `open3d`

可选依赖：

- `opencv-python`

说明：

- 脚本会优先使用 `Pillow` 读取图片，失败时回退到 `OpenCV`
- `tkinter` 用于调参窗口，通常是 Python 自带组件，Windows 下大多已内置
- `Open3D` 用于点云可视化；Python 3.13 对 `Open3D` 支持通常不完整，不建议使用

## 安装方法

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pillow open3d
```

如果你更想用 OpenCV 读取图片，也可以安装：

```powershell
pip install opencv-python
```

## 使用方法

在项目目录下运行：

```powershell
python .\颜色.py
```

程序默认会进入交互式调参模式，并打开两个窗口：

- Open3D 点云窗口：实时显示彩色点云
- `Extrinsic Tuner` 控制窗口：调节外参

## 交互式调参

控制窗口支持两种方式：

- 滑块：适合粗调
- 数字输入框：适合精调

可调参数：

- `Roll`
- `Pitch`
- `Yaw`
- `X`
- `Y`
- `Z`

按钮说明：

- `Reset`: 恢复到初始外参
- `Save Output`: 立即保存当前结果
- `Finish`: 结束调参

关闭调参窗口或点云窗口时，也会自动保存当前结果。

## 输出文件

运行完成后，通常会生成：

- `colored.pcd`: 当前外参对应的彩色点云
- `20260325_tuned.txt`: 当前外参对应的 `4x4` 矩阵

## 输入格式

### 相机内参

脚本从 `ost.yaml` 中读取：

```yaml
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, 0, cx,
         0, fy, cy,
         0, 0, 1]
```

### 外参矩阵

外参文件应为 `4x4` 齐次矩阵，例如：

```text
r11,r12,r13,tx
r21,r22,r23,ty
r31,r32,r33,tz
0,0,0,1
```

脚本当前按 `雷达 -> Camera` 方向使用该矩阵，即：

```text
X_cam = T * X_lidar
```

## 注意事项

- 当前投影使用的是 `camera_matrix`
- 当前脚本没有显式使用畸变参数进行去畸变
- 更适合使用已经矫正过的图像，或者畸变较小的场景
- 如果你的外参方向是 `Camera -> 雷达`，需要在脚本顶部把 `AUTO_INVERT_EXTRINSIC` 设为 `True`

## Git 忽略策略

仓库里附带了 `.gitignore`，默认会忽略：

- Python 缓存
- 虚拟环境
- 本地生成的输出文件
- 本地点云和图片数据

如果你希望把示例数据也上传到 GitHub，可以按需要删除 `.gitignore` 中对应规则。
