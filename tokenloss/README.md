# tokenloss

## 题面（可直接粘贴）

同一批样本分两次累加与一次算完，损失相差 1e-3；填充位置被算进分母，填充越多损失越小。目标：任意分批与填充比例下损失一致（相对差不超过 1e-12）；浮点运算次数不超过样本数的 6 倍；峰值内存不超过 512 KB。三项须同时成立。验收：cd tokenloss && python -m pytest tests -q

## 运行方式

```
cd tokenloss && python -m pytest tests -q
```
