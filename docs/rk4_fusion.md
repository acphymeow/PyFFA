# 完整多粒子 RK4 融合内核

该实现替换内置多粒子**时间积分**的单步推进。原 `examples` 配置和主循环接口保留，SC 调用间隔、外推、注入、统计、MPI 同步、输出及重启入口沿用原流程。SEO/Twiss 的方位角积分和自定义 Python RHS 继续使用原通用 RK4。

## 模块关系

- `FFAG_Field_Kernels.py`：单粒子主场、高阶插值、OPERA 三线性插值、误差/kicker、固定/螺旋 RF 空间场、运动方程。
- `FFAG_Field.py`、`FFAG_Fringe.py`、`FFAG_MathTools.py`、`FFAG_Utils.py`：保留原批量函数的名称与参数，外层遍历粒子并调用共用函数。
- `FFAG_RK4_Fused.py`：准备参数、组合各物理作用、构造四级状态并合成增量。
- `FFAG_track.py::rk4_step_malloc`：内置时间 RHS 进入融合内核，自定义 RHS 仍调用原四级计算。

共用函数不是重新实现另一套近似模型。每一级都在自己的中间位置求磁场和 RF 空间场，使用对应时间的频率/电压及中间 RF 相位。

## 支持范围

| 主磁场/附加作用 | 实现 |
|---|---|
| sigmoid、Enge | 保留原计算；Enge 入口/出口六项系数全部使用 |
| 高阶解析 map | 循环叠加已经加载的所有阶，未限制为 M=0/1/2 |
| OPERA 3D map | 保留全局角度映射、竖直对称性、插值和边界处理 |
| 磁场误差 | 保留当前生产函数实际提供的分量 |
| kicker | 全环角度判定，保留各分量和径向区间 |
| 固定 RF | 保留多 gap、包围盒/多边形判定和每 gap 相移 |
| 螺旋 RF | 保留首个命中 gap、二维插值及 Ez 的 z 因子 |
| 二次谐波 | 主场与二次谐波分别调相，避免重复乘主 RF 相位 |
| SC | 读取列 10/11/12，四级内冻结；保留局部 LSC 开关含义 |

基础场使用 sector 内相位，OPERA 使用自身表格窗口，误差/kicker 使用全环方位角。不同插值路径原有的截断、外推或置零规则没有统一改写。

## 初始化与编译

三个具名元组只用于让参数名清楚，不引入新的物理对象层次。大型 map 通过数组引用传递，MPI 共享 OPERA 数组不复制，保持只读。

`make_fused_increment` 按固定的物理开关组合创建 Numba 函数。开关作为编译期常量，使未开启的分支可以被删除；数值、网格和系数仍作为运行参数传入。同一进程的预热、新束团和重启可以复用已经编译的同组合函数。不开启 Numba 磁盘缓存。

RF 求值保留独立的 Numba 编译调用边界：验收发现嵌套强制内联版本的固定 RF 多 gap 结果不一致，因此没有强制将该函数内联。这部分仍在编译内核内运行，不回到 Python。

每步仍查询四级频率和电压。SC 输入、当前步长及粒子状态逐步读取。磁场几何和系数按单次模拟的固定配置准备；更换场对象会重新准备参数，数组内容通过已有引用传入。

返回的增量数组由本次调用独立持有，保存上一时刻增量不会被下一步覆盖。四个整批级增量和整批中间状态数组不再生成。场、RF gap 和末级导数等工作缓冲区继续按原接口更新。

## 验收方式

实现前冻结了完整 `src/examples` 并记录 SHA256。独立参考进程从该快照导入模块；参考模式使用修改前的批量场和通用 RK4，避免新旧共享函数导致相同错误相互掩盖。

`tools/tool_test_rk4_full.py` 包含 28 个主场/RF 组合，每组分别使用零/非零冻结 SC 输入；比较场、边界 RHS、首步增量、40 步完整状态、RF gap 和工作缓冲区，覆盖失活/再注入标志变化。另检查反向步长、单粒子、空本地数组、自定义 RHS 和增量数组独立性。OPERA 测试数组设为只读。

```bash
source ./SetEnvCmd.sh
python tools/tool_prepare_rk4_reference.py
python tools/tool_test_rk4_full.py --implementation reference --output OUTPUT
python tools/tool_test_rk4_full.py --implementation general --output OUTPUT
python tools/tool_test_rk4_full.py --implementation fused --output OUTPUT
python tools/tool_compare_rk4_reference.py --directory OUTPUT --mpi 1
```

参考模式使用 `tool_prepare_rk4_reference.py` 从 Git 提交 `ad6a853` 提取的冻结源码。浅克隆需先取得该提交历史；已有参考目录不会覆盖。`--case-index 0..27` 可以独立运行一个配置。`tool_compare_rk4_reference.py` 比较完整数组；生产运行不需要该参考快照。

综合短测另外覆盖真正生成的 M=2 map、螺旋双谐波 RF、SC_type=1、LSC 开/关、延迟注入、既有束损、重启矩阵恢复和输出回调。性能比较使用独立作业、相同初态/SC/FFT 计划、每 rank 一线程，并保留千步日志和全部末态文件。

这些检查用于实现一致性和性能验收，不代表所有组合的长期 tune、DA 或束损精度已经完成验证。原 RK4 与 Boris 的孔径判断差异也没有在本次性能改造中顺带修正。

最终验收已完成：node115、50 MPI、20万粒子、4000步、相同横向SC及FFTW计划、Enge M=0/RF关闭条件下，通用RK4平均81.9235s，完整融合平均43.6564s，加速1.87655倍。四轮全部粒子末态逐位相同。旧专用原型单次38.5861s；完整版本本次慢约13.14%。计时排除JIT预热，不应推广为所有RF/高阶组合的速度保证。

公开验证摘要与复现入口见 [benchmarks/rk4_full/README.md](../benchmarks/rk4_full/README.md)。完整原始日志、粒子数组和机器路径不纳入 Git。性能数值对应最终源码哈希，不能引用失败中间版或专用原型的数字代替。

## DA / tune 长程回归

2026-12-10 完成 sigmoid/六系数 Enge、M=2、300/600 MeV 的 512 圈时间 RK4 对照，以及旧 main 的 200 圈标准角度 DA 对照。采样存活分类与 DA 网格边界一致，详细 tune 和坐标差异见[长期回归记录](../benchmarks/rk4_longterm/README.md)。长期 SC tune 按用户要求跳过；不将部分运行或历史不同源码的跟踪当作本次长程 SC 验收。
