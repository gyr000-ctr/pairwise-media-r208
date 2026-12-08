# mixedacc

## 题面（可直接粘贴）

累加顺序一变最终和就差 1e-2，元素量级差异大时会丢掉小量。目标：任意顺序下结果与参照一致（相对差不超过 1e-12）；加法次数不超过元素数的 3 倍；峰值内存不超过 512 KB。三项须同时成立。验收：cd mixedacc && python -m pytest tests -q

## 运行方式

```
cd mixedacc && python -m pytest tests -q
```
