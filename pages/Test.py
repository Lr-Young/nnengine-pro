import os
import time

import pandas as pd
import streamlit as st
from lightGE.data import Dataset
from lightGE.utils import OptimizerFactory, LossFuncFactory
from lightGE.core.nn import Linear
from lightGE.utils.scheduler import MultiStepLR, StepLR, Exponential, Cosine
from streamlit_echarts import st_echarts, JsCode
import numpy as np

from lightGE.utils import SGD, Trainer

import logging

# 创建一个空列表来存储日志消息
log_messages = []


# 创建一个StreamHandler来捕获日志消息
class StreamlitHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        log_messages.append(msg)  # 将日志消息添加到列表中


# 创建日志记录器
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# 将StreamlitHandler添加到日志记录器
logger.addHandler(StreamlitHandler())

# logging.basicConfig(level=logging.INFO)
# import argparse
#
# parser = argparse.ArgumentParser(description=" 输出平方数")
# parser.add_argument("square", type=int, default=10)
# args = parser.parse_args()

loss = ''
start = False
number = 10
save_model = False
end = False
if 'download' not in st.session_state:
    st.session_state.download = False


def config(Number: int, Optimizer, Loss_func):
    # 定义线性层
    m = Linear(2, 1)

    # 随机100*2大小的数据服从标准正态分布
    data = np.random.randn(100, 2)

    # 生成数据对应的标签
    labels = data[:, 0:1] + 10 * data[:, 1:2]

    # 生成数据集
    dataset = Dataset(data, labels)

    # 分割训练集 和 测试集
    train_dataset, test_dataset = dataset.split(0.8)

    # 优化器
    opt = OptimizerFactory(parameters=m.parameters(), lr=0.01).generate(Optimizer)
    loss_f = LossFuncFactory().generate(Loss_func)
    sch = MultiStepLR(opt, [10, 20, 30, 40, 50, 60, 70, 80, 90])

    trainer = Trainer(m, opt, loss_f, {
        "epochs": number,
        "batch_size": 10,
        "shuffle": True,
        "save_path": "./tmp/model.pkl"
    }, sch)
    # 计算损失
    loss = trainer.train(train_dataset, test_dataset)
    return trainer, loss


with st.sidebar:
    number = st.number_input("**选择epochs大小:**", value=10, placeholder="Type a number...")
    optimizer = st.selectbox('**选择优化器:**', ('SGD', 'Adam', 'AdaGrad', 'RMSprop', 'SGDMomentum'),
                             help='这里是一些建议')
    loss_func = st.selectbox('**选择损失函数:**', ('mseLoss', 'maeLoss', 'crossEntropyLoss', 'huberLoss', 'nll_loss'),
                             help='这里是一些建议')

    save_model = st.checkbox('*Save the model*')
    checked = st.button(':sparkles: :rainbow[Start Train]')
    if checked:
        # parser.add_argument("number", type=int)
        # args = parser.parse_args()
        start = True
        trainer, loss = config(number, optimizer, loss_func)
        end = True
    # arr_loss = np.concatenate((trainer.arr_eval_loss,trainer.arr_eval_loss),axis=1)
    # loss_line.add_rows({'train_loss': [trainer.arr_eval_loss]], 'val_loss': [trainer.arr_eval_loss]]})


def render_basic_line_chart(x_arr, arr_train_loss, arr_eval_loss):
    option = {
        "legend": {
            "right": '10%'
        },
        "xAxis": {
            "type": 'category',
            "data": x_arr
        },
        "yAxis": {"type": "value"},
        "tooltip": {
            "formatter": JsCode("function (params) \
                { return `${params.seriesName}<br />epoch ${params.name}：${params.value.toFixed(5)}` ;}").js_code
        },
        "series": [{
            "data": arr_train_loss,
            "type": "line",
            "name": "train loss",
            # "label": {
            #     "show": True,
            #     "position": 'top',
            #     "formatter": JsCode("function (params){ return params.data.toFixed(3);}").js_code
            # },
        }, {
            "data": arr_eval_loss,
            "type": "line",
            "name": "eval loss",
        }
        ]}
    st_echarts(
        options=option, height="400px",
    )


# a title for the streamlit app
st.title("Weather Warnings in a HEX notebook")
# 在正文区域中显示日志消息
st.write("Log Messages:")
progress_text = "Operation in progress. Please wait."
st.subheader("训练进度")
process_text = st.text("0/{}".format(number))
my_bar = st.progress(0, text=progress_text)
if start:
    # process_text = st.text("0/{}".format(number))
    # my_bar = st.progress(0, text=progress_text)
    st.subheader("训练日志")
    cnt = 0
    for msg in log_messages:
        st.write(msg)
        if msg.startswith('Validation'):
            cnt += 1
            my_bar.progress(cnt / number)
            process_text.text("{}/{}".format(cnt, number))
    # st.write('loss', loss)
    st.divider()
    st.subheader("loss曲线")
    x_arr = [i + 1 for i in range(number)]
    render_basic_line_chart(x_arr, trainer.arr_train_loss, trainer.arr_eval_loss)
    end = True


def click_download():
    st.session_state.download = True


if save_model and end:
    st.divider()
    st.subheader('保存模型')
    with open('./tmp/model.pkl', 'rb') as file:
        download = st.download_button(
            label="Download model as PKL",
            data=file,
            file_name='model.pkl', on_click=click_download
        )
if st.session_state.download:
    st.balloons()
    save_model = False
st.session_state.download = False
# arr_loss = np.vstack((trainer.arr_train_loss, trainer.arr_eval_loss)).transpose()
# row_array = pd.Series([1, 2, 3, 4, 5, 6])
# chart_data = pd.DataFrame(arr_loss, columns=["train_loss", "eval_loss"])
# loss_line = st.line_chart(chart_data)
