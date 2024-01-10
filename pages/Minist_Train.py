import pickle

import numpy as np
import streamlit as st

from lightGE.compoment.controller import Controller
from PIL import Image
from lightGE.core import Tensor, MNIST

from lightGE.compoment.dataloader import MnistDataset

title = 'Minist Train'
st.set_page_config(page_title=title, page_icon=":eyeglasses:")

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
check_predict = False
uploaded_file = None

with st.sidebar:
    tab_train, tab_eval = st.tabs(["模型训练", "模型预测"])
    with tab_train:
        st.header('数据集加载', divider='rainbow')
        dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
        check_train = st.button(':sparkles: :rainbow[开始训练]')
    with tab_eval:
        st.header("模型预测")
        model_path = st.text_input('**数据路径：**', value="tmp/mnist.pkl", placeholder="Type dataset path...",
                                   help='默认模型路径为tmp/mnist.pkl')
        uploaded_file = st.file_uploader("上传图片并预测", type=["png", "jpg", "jpeg"])
        st.session_state.uploaded_file = uploaded_file
        check_predict = st.button(':sparkles: :rainbow[开始预测]')

st.title("MNIST数据集分类任务")

if check_train:
    model = MNIST()
    controller = st.session_state.controller
    controller.config_data_path('MNIST', data_paths=[dataDir])

    controller.config_model(model=model)
    controller.prepare_trainer()
    controller.train()

if check_predict:
    controller_component = Controller()
    if model_path != 'tmp/mnist.pkl':
        [model, opt, sche] = pickle.load(open(model_path, 'rb'))
        st.session_state.model = model
        st.subheader('当前模型', divider='blue')
        with st.expander("模型结构"):
            st.code(st.session_state.model_repr)
    else:
        st.subheader('当前未选择模型，使用默认MNIST()模型', divider='blue')
        [model, opt, sche] = pickle.load(open('tmp/mnist.pkl', 'rb'))
        with st.expander("模型结构"):
            st.code(model.__repr__())
    controller_component.config_model(model=model)
    mnist_dataset = MnistDataset()
    mnist_dataset.load_data('./res/mnist/')
    train_dataset, eval_dataset = mnist_dataset.split(0.9)
    if 'uploaded_file' in st.session_state:
        uploaded_file = st.session_state.uploaded_file
        if uploaded_file.size > MAX_FILE_SIZE:
            st.error("上传的文件太大，请上传小于 5MB 的图片。")
        else:
            # 读取图片并转换为模型可以处理的格式
            image = Image.open(uploaded_file).convert('L')  # 转换为灰度图像
            image = image.resize((28, 28))  # 调整大小
            img_array = np.array(image) / 255.0  # 归一化
            col_pic, col_res = st.columns(2)
            with col_pic:
                con1 = st.container(border=True)
                with con1:
                    st.header("图片内容")
                    # 显示上传的图片
                    st.image(image, caption="上传的图片", use_column_width=True)
                # 将图片转换为模型需要的格式
            img_tensor = Tensor(img_array.reshape(1, 1, 28, 28))  # 添加额外的批处理和通道维度
            y_pred = controller_component.predict(img_tensor)
            y_pred = np.argmax(y_pred.data, axis=1)[0]
            with col_res:
                # 显示预测结果
                con2 = st.container(border=True)
                with con2:
                    st.header("预测结果")
                    st.markdown('#### **预测数字: :blue[{}]**'.format(y_pred))
