import pickle

import numpy as np
import tqdm
import streamlit as st
from PIL import Image

from lightGE.compoment.controller import Controller
from lightGE.utils.trainer_config import Trainer_Config
from lightGE.core import Tensor, MNIST
from lightGE.utils import Trainer
from lightGE.compoment.dataloader import MnistDataset

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
check_predict = False
uploaded_file = None

# -- Set page config
pagetitle = 'nnengine-Mnist'

if 'model_repr' not in st.session_state:
    st.session_state.model_repr = ''

if 'model_create_time' not in st.session_state:
    st.session_state.model_create_time = None

if 'model' not in st.session_state:
    st.session_state.model = None

st.set_page_config(page_title=pagetitle, page_icon=":eyeglasses:")

with st.sidebar:
    tab_train, tab_eval = st.tabs(["模型训练", "模型预测"])
    with tab_train:
        dataset = "MnistDataset"
        model = MNIST()

        dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
        epochs = st.number_input("**选择epochs大小:**", value=10, placeholder="Type a number...")
        batch = st.number_input("**选择batch大小:**", value=10, placeholder="Type a number...")
        optimizer = st.selectbox('**选择优化器:**', ('SGD', 'Adam', 'AdaGrad', 'RMSprop', 'SGDMomentum'))
        lr = st.number_input("**学习率：**", value=0.01)
        loss_func = st.selectbox('**选择损失函数:**',
                                 ('nll_loss', 'mseLoss', 'maeLoss', 'crossEntropyLoss', 'huberLoss'),
                                 help='这里是一些建议')
        cache_path = 'tmp/mnist.pkl'
        save_model = st.checkbox('*Save the model*')
        check_train = st.button(':sparkles: :rainbow[Start Train]')

    with tab_eval:
        st.header("模型预测")
        if st.session_state.model is None:
            st.subheader('当前未选择模型，使用默认MNIST()模型', divider='blue')
            [model, opt, sche] = pickle.load(open('tmp/mnist.pkl', 'rb'))
            st.code(model.__repr__())
        else:
            st.subheader('当前模型', divider='blue')
            st.code(st.session_state.model_repr)
            model = st.session_state.model

        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

        check_predict = st.button(':sparkles: :rainbow[开始预测]')

st.title("Minist")

if check_train:
    start = True
    controller_component = Controller()
    controller_component.config_hyper_parameters(lr=lr,
                                                 optimizer=optimizer,
                                                 loss_func=loss_func,
                                                 epochs=epochs,
                                                 batch_size=batch)
    controller_component.config_path(data_paths=[dataDir])
    controller_component.config_model(model=model)
    controller_component.config_task("MNIST")

    controller_component.train()
    end = True

if check_predict:
    controller_component = Controller()
    controller_component.config_model(model=model)
    mnist_dataset = MnistDataset()
    mnist_dataset.load_data('./res/mnist/')
    train_dataset, eval_dataset = mnist_dataset.split(0.9)
    if uploaded_file is not None:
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
                    st.markdown('**预测数字: {}**'.format(y_pred))

    # # 显示前3个图像和它们的预测
    # for i in range(3):
    #     x, y = eval_dataset[i]
    #     # 确保输入是四维的
    #     if len(x.shape) == 3:
    #         x = np.expand_dims(x, axis=0)
    #     y_pred = trainer.m(Tensor(x))
    #     y_pred = np.argmax(y_pred.data, axis=1)[0]
    #
    #     # 使用 Streamlit 的 st.image 显示图像和预测
    #     st.image(x.reshape(28, 28),use_column_width=True)
    #     st.markdown('**Predicted: {}**'.format(y_pred))
