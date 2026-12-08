# globnorm

## 题面（可直接粘贴）

同一次梯度分两批算与整批算，裁剪后的结果相差 4e-3；小批量下范数还会算小。目标：任意分批下裁剪结果一致（相对差不超过 1e-12）；元素读取次数不超过输入长度的 4 倍；峰值内存不超过 512 KB。三项须同时成立。验收：cd globnorm && python -m pytest tests -q

## 运行方式

```
cd globnorm && python -m pytest tests -q
```
