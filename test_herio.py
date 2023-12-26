import numpy as np
from lightGE.data import Dataset

if __name__ == '__main__':
    # 随机100*2大小的数据服从标准正态分布
    data = np.random.randn(5, 2)

    # 生成数据对应的标签
    labels = data[:, 0:1] + 10 * data[:, 1:2]

    # 生成数据集
    dataset = Dataset(data, labels)
    d2 = Dataset(data, labels)
    n = 10
    dataset.padding_old(n)
    d2.padding(n)
    print((d2.x==dataset.x).all())