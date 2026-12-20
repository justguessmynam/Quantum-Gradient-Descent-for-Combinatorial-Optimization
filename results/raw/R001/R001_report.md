# R001：MIS 编码与精确求解 sanity check

- 执行范围：仅 R001；未执行 R002 及之后的 run。
- 环境：Windows local CPU；Python + NumPy；未安装 MindQuantum、torch、networkx。
- 性能结论：没有做，也没有从本次结果推出性能结论。

## 手工图结果

### path_4
- n=4, edges=3, states=16
- ground energy=-2.0, degeneracy=3
- ground states=0101, 1001, 1010
- all core checks pass=True

### triangle_plus_edge_5
- n=5, edges=4, states=32
- ground energy=-2.0, degeneracy=6
- ground states=00101, 00110, 01001, 01010, 10001, 10010
- all core checks pass=True

### path_6
- n=6, edges=5, states=64
- ground energy=-3.0, degeneracy=4
- ground states=010101, 100101, 101001, 101010
- all core checks pass=True

## 旧稿固定图回归

### sparse_10
- source: `fixed graph fixture`
- expected: count=12, energy=-5.0
- actual: count=12, energy=-5.0
- actual ground states=0001001111, 0001011110, 0011001011, 0011011010, 0011101001, 0101011100, 0111011000, 0111101000, 1000001111, 1010001011, 1010101001, 1110101000

### dense_10
- source: `fixed graph fixture`
- expected: count=5, energy=-3.0
- actual: count=5, energy=-3.0
- actual ground states=0010100100, 0100100100, 1000000110, 1100000001, 1100000100

## 结论

R001 全部通过。
