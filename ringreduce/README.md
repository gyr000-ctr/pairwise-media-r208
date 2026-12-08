# ringreduce

## 题面（可直接粘贴）

四进程的环形归约与单进程求和结果差 2e-3，进程数变化时还会漏掉元素。目标：任意进程数下每份结果都等于总和（相对差不超过 1e-12）；传输元素数不超过分片数的 3 倍；峰值内存不超过 512 KB。三项须同时成立。验收：cd ringreduce && python -m pytest tests -q

## 运行方式

```
cd ringreduce && python -m pytest tests -q
```
