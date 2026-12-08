# packseq

## 题面（可直接粘贴）

变长序列打包后总长度比原始元素数多出填充量，取值也跟着错位。目标：打包结果按原顺序逐元素相等；元素搬运次数不超过元素总数的 3 倍；峰值内存不超过 512 KB。三项须同时成立。验收：cd packseq && python -m pytest tests -q

## 运行方式

```
cd packseq && python -m pytest tests -q
```
