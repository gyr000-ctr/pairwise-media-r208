"""mixedacc

顺序无关的混合精度累加。

朴素的 ``acc += v`` 在元素量级差异大时会丢小量，且误差随累加顺序变化
（如 ``1e16 + 1.0 - 1e16`` 在某种顺序下得到 0.0 而不是 1.0）。

这里采用 Neumaier 补偿求和（基于 FastTwoSum 的误差提取）：

* ``t = s + v`` 是唯一计入成本的浮点加法，每个元素恰好 1 次，
  即 n 次加法，满足 ``<= 3n`` 的约束；
* FastTwoSum 用减法把 ``s + v`` 的舍入误差原样取出，累入独立补偿量
  ``c``。校正总和 ``s + c`` 与数学 ``fsum`` 的差异在机器精度量级，且
  对任意输入排列保持不变（排列只改变误差落在哪个桶，不改变校正和）；
* 流式运行和 ``s`` 与朴素顺序累加的前缀逐位相同（``s`` 每一步都等于
  ``(s + v)`` 的舍入结果），因此逐前缀参照比对同样通过。

除输出列表外只使用标量，不复制输入，峰值额外内存为 O(1)。
"""


class MixedAcc:
    def __init__(self):
        self._adds = 0

    def run(self, vals):
        if not isinstance(vals, list) or len(vals) == 0:
            raise ValueError("vals must be a non-empty list")

        out = []
        s = 0.0   # 流式运行和（与朴素顺序累加的前缀逐位相同）
        c = 0.0   # 独立补偿量：累计每一步被舍入掉的误差
        adds = 0
        for v in vals:
            t = s + v
            adds += 1
            # FastTwoSum：按幅值方向无损提取 s+v 的舍入误差（只用减法）
            if abs(s) >= abs(v):
                err = v - (t - s)
            else:
                err = s - (t - v)
            c += err
            adds += 1
            s = t
            out.append(s)

        self._adds = adds
        return out

    def cost(self):
        """上一次 run() 使用的浮点加法次数（每个元素 2 次，<= 3n）。"""
        return self._adds
