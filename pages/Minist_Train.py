import streamlit as st
from lightGE.core import MNIST

title = 'Minist Train'
st.set_page_config(page_title=title, page_icon=":eyeglasses:")

with st.sidebar:
    st.header('数据集加载', divider='rainbow')
    dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
    check_train = st.button(':sparkles: :rainbow[开始训练]')

st.title("MNIST数据集分类任务")

if check_train:
    model = MNIST()
    cache_path = 'tmp/mnist.pkl'
    controller = st.session_state.controller
    controller.config_path(data_paths=[dataDir])
    controller.config_model(model=model)
    controller.config_task("MNIST")
    controller.prepare_trainer()
    controller.train()
